# Unified entry point for the noise-robustness experiments: does a given
# robust direction estimator stay closer to the clean-data direction than
# plain mean-diff when the pos/neg pool is corrupted?
#
# All hyperparameters (which dataset/noise type to corrupt with, which
# estimator(s) to evaluate, anchored_shrinkage's seed-set mode, etc.) live
# in config/robustness_test/config.yaml and are loaded via Hydra -- see
# that file for the full list and defaults. Override any field from the
# command line with Hydra's `key=value` syntax (NOT argparse's `--key
# value`):
#   python robustness_test.py dataset=translation noise_type=cross_lingual estimator=cosine
#   python robustness_test.py dataset=translation noise_type=label_flip estimator=whitened_em paired=true
#   python robustness_test.py dataset=refusal noise_type=gibberish estimator=tau2 extraction=last_token
#   python robustness_test.py dataset=translation noise_type=cross_lingual 'estimator=[cosine,tau2,coord_mom]'
#     (a YAML list for `estimator` runs all of them against the same
#     corrupted pools in one pass)
#   python robustness_test.py dataset=translation noise_type=cross_lingual estimator=anchored seed_mode=oracle_clean
#   python robustness_test.py dataset=translation noise_type=cross_lingual 'estimator=[anchored,plain,cosine]' seed_mode=nearest_centroid seed_size=50
#   python robustness_test.py dataset=refusal noise_type=cross_behavior 'estimator=[plain,tau2,whitened_em,spherical_mom]'
#
# See CLAUDE.md's "Noise types" section and
# results/translation_robustness_report.md for what each noise type and
# estimator actually does and why no single estimator wins everywhere --
# this script is for running any one combination, not for re-deriving that
# conclusion.
#
# Noise types (noise_type, valid set depends on dataset):
#   label_flip      -- pos/neg rows swapped with each other (valid
#                      same-domain sample, just mislabeled)
#   cross_lingual   -- rows replaced with a third, unrelated language
#                      (Translation only)
#   gibberish       -- rows replaced with random-token-id sequences
#   cross_behavior  -- rows replaced with the OTHER behavior's real
#                      activations (Refusal/Sycophancy only -- Sycophancy
#                      rows injected into Refusal's pool and vice versa;
#                      see robustness/corruptions.py's OTHER_BEHAVIOR)
#
# Estimators (estimator, see robustness/estimators.py's ESTIMATOR_REGISTRY):
#   plain, tau2, knn, cosine, coord_mom, gmm_main_mode, anchored,
#   whitened_em, spherical_mom, huber, tukey, spectral_filter
#
# "anchored" (anchored_shrinkage_dim) needs a trusted seed set -- HOW that
# seed set is picked is itself a separate hyperparameter, seed_mode (see
# robustness/seed_sets.py's pick_seed_indices for what each mode means):
#   random           -- indices drawn uniformly at random from the
#                       (possibly corrupted) pool. "trusted" in name only.
#   oracle_clean     -- indices drawn only from rows the corruption
#                       procedure did NOT touch -- an upper bound not
#                       available in practice, for comparison.
#   nearest_centroid -- unsupervised, no-oracle: projects onto the pool's
#                       own plain DiM direction and keeps the points
#                       closest to the projection's median.
# seed_size controls how many indices per group (default 30).
#
# Paired-difference estimators (whitened_em, spherical_mom, huber, tukey,
# spectral_filter -- robustness/estimators.py's PAIRED_ESTIMATORS) need
# pos[i]/neg[i] to be a meaningful pair. Translation has this naturally
# (FLORES-200 line-aligned sentences); set paired=true to use
# paired_label_flip for label_flip noise so that pairing survives
# corruption (see robustness/corruptions.py). Refusal/Sycophancy have no
# natural pairing at all -- this script randomly pairs the corrupted pool
# (robustness/corruptions.py's random_pair) immediately before running any
# PAIRED_ESTIMATORS member on them, so the other estimators in the same
# --estimator list still see the un-reshuffled pool.
#
# Procedure, for one (dataset, noise_type, estimator) combination:
#   1. Collect activations once for the clean (uncorrupted) pos/neg pools.
#   2. Compute the "clean" direction (frac=0, plain mean-diff) -- the
#      reference everything else is measured against.
#   3. For each frac in the sweep, corrupt that fraction of the pool
#      (reusing the cached clean activations -- the model only runs once
#      regardless of how many fracs are swept) and compute the chosen
#      estimator's direction.
#   4. Report each frac's angle-to-clean.
#
# A method is "more robust" here if its angle-to-clean grows more slowly
# as frac increases -- but see results/translation_robustness_report.md's
# "Angle vs. real steering effect" section: this angle is a proxy, not a
# substitute for checking actual steering output quality.

import json
import os

import hydra
import torch
from omegaconf import DictConfig, ListConfig

from robustness.common import RESULTS_DIR, NOISE_FRACS, BEHAVIOR_MAX_EXAMPLES, angle_deg, load_model, collect_for_extraction, load_behavior_dataset
from robustness.corruptions import DATASET_FACTORIES, NOISE_TYPES_BY_DATASET, LAYER_BY_DATASET, OTHER_BEHAVIOR, corrupt, random_pair
from robustness.estimators import ESTIMATOR_REGISTRY, PAIRED_ESTIMATORS, run_estimator
from robustness.seed_sets import SEED_MODES

CONFIG_DIR = os.path.join("config", "robustness_test")


def _load_pool(dataset: str, extraction: str, max_examples, seed: int):
    """Loads the model and clean pos/neg activations for `dataset`. Returns
    (factory, model, tokenizer, layer, pos_acts, neg_acts)."""
    layer = LAYER_BY_DATASET[dataset]

    if dataset == "translation":
        model, tokenizer = load_model("mistralai/Mistral-7B-v0.1", dtype=torch.float16, device_map="cuda")
        factory = DATASET_FACTORIES[dataset](max_examples=max_examples or 400)
        pos_texts, neg_texts = factory.get("train", "pos"), factory.get("train", "neg")
        pos_acts = collect_for_extraction("mean_pool", model, tokenizer, pos_texts, layer)
        neg_acts = collect_for_extraction("mean_pool", model, tokenizer, neg_texts, layer)
        return factory, model, tokenizer, layer, pos_acts, neg_acts

    model, tokenizer = load_model("EleutherAI/gpt-neo-1.3B")
    cap = max_examples if max_examples is not None else BEHAVIOR_MAX_EXAMPLES[dataset]
    factory, pos_texts, neg_texts = load_behavior_dataset(dataset, cap, seed=seed)
    pos_acts = collect_for_extraction(extraction, model, tokenizer, pos_texts, layer)
    neg_acts = collect_for_extraction(extraction, model, tokenizer, neg_texts, layer)
    return factory, model, tokenizer, layer, pos_acts, neg_acts


def _load_cross_behavior_outliers(dataset: str, extraction: str, max_examples, seed: int, model, tokenizer, layer: int):
    """For noise_type="cross_behavior": collects the OTHER behavior's clean
    activations on the SAME already-loaded model/tokenizer (gpt-neo-1.3B,
    shared by both Refusal and Sycophancy), using its own example cap.
    Returns (other_name, outlier_pos_acts, outlier_neg_acts)."""
    other = OTHER_BEHAVIOR[dataset]
    cap = max_examples if max_examples is not None else BEHAVIOR_MAX_EXAMPLES[other]
    _, other_pos_texts, other_neg_texts = load_behavior_dataset(other, cap, seed=seed)
    outlier_pos_acts = collect_for_extraction(extraction, model, tokenizer, other_pos_texts, layer)
    outlier_neg_acts = collect_for_extraction(extraction, model, tokenizer, other_neg_texts, layer)
    print(f"  [cross_behavior] injecting from {other}: {len(other_pos_texts)} pos / {len(other_neg_texts)} neg")
    return other, outlier_pos_acts, outlier_neg_acts


def _validate(cfg: DictConfig):
    """Checks cfg against the registries that can't be expressed as a plain
    OmegaConf schema (--noise-type's valid set depends on --dataset;
    --estimator can be one name or a list). Raises ValueError with a clear
    message on anything invalid, listing the registry's valid options."""
    if cfg.dataset not in DATASET_FACTORIES:
        raise ValueError(f"dataset {cfg.dataset!r} invalid, must be one of {sorted(DATASET_FACTORIES)}")

    valid_noise_types = NOISE_TYPES_BY_DATASET[cfg.dataset]
    if cfg.noise_type not in valid_noise_types:
        raise ValueError(f"noise_type {cfg.noise_type!r} invalid for dataset {cfg.dataset!r}, must be one of {valid_noise_types}")

    estimator_names = list(cfg.estimator) if isinstance(cfg.estimator, (list, tuple, ListConfig)) else [cfg.estimator]
    for name in estimator_names:
        if name not in ESTIMATOR_REGISTRY:
            raise ValueError(f"estimator {name!r} unknown, must be one of {sorted(ESTIMATOR_REGISTRY)}")

    if cfg.seed_mode not in SEED_MODES:
        raise ValueError(f"seed_mode {cfg.seed_mode!r} invalid, must be one of {SEED_MODES}")

    return estimator_names


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig):
    estimator_names = _validate(cfg)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = cfg.out or os.path.join(RESULTS_DIR, f"robustness_{cfg.dataset}_{cfg.noise_type}.json")

    factory, model, tokenizer, layer, pos_acts, neg_acts = _load_pool(cfg.dataset, cfg.extraction, cfg.max_examples, cfg.seed)
    n_pos, n_neg = pos_acts.shape[0], neg_acts.shape[0]
    print(f"[{cfg.dataset}/{cfg.noise_type}] {n_pos} pos / {n_neg} neg examples, layer={layer}, estimators={estimator_names}")

    outlier_pos_acts = outlier_neg_acts = None
    if cfg.noise_type == "cross_behavior":
        _, outlier_pos_acts, outlier_neg_acts = _load_cross_behavior_outliers(
            cfg.dataset, cfg.extraction, cfg.max_examples, cfg.seed, model, tokenizer, layer,
        )

    clean_direction = torch.nn.functional.normalize(pos_acts.mean(dim=0) - neg_acts.mean(dim=0), dim=0)

    rows = []
    for frac in NOISE_FRACS:
        pos_noisy, neg_noisy = corrupt(
            factory, pos_acts, neg_acts, noise_type=cfg.noise_type, frac=frac, seed=cfg.seed,
            model=model, tokenizer=tokenizer, layer=layer, extraction=cfg.extraction, paired=cfg.paired,
            outlier_pos_acts=outlier_pos_acts, outlier_neg_acts=outlier_neg_acts,
        )

        # Paired-difference estimators need pos[i]/neg[i] to be a
        # meaningful pair -- random_pair it once per frac if this dataset
        # has no natural pairing (Refusal/Sycophancy; Translation's
        # FLORES-200 pairing is already meaningful, left untouched).
        pos_random_paired = neg_random_paired = None
        if cfg.dataset != "translation" and any(name in PAIRED_ESTIMATORS for name in estimator_names):
            pos_random_paired, neg_random_paired = random_pair(pos_noisy, neg_noisy, seed=cfg.seed)

        row = {"frac": frac}
        parts = []
        for name in estimator_names:
            if name in PAIRED_ESTIMATORS and pos_random_paired is not None:
                pos_in, neg_in = pos_random_paired, neg_random_paired
            else:
                pos_in, neg_in = pos_noisy, neg_noisy
            kwargs = {"seed_mode": cfg.seed_mode, "seed_size": cfg.seed_size, "frac": frac} if name == "anchored" else {}
            direction = run_estimator(name, pos_in, neg_in, cfg.seed, **kwargs)
            a = angle_deg(direction, clean_direction)
            row[f"{name}_angle_to_clean_deg"] = a
            parts.append(f"{name}={a:6.2f}deg")
        rows.append(row)
        print(f"frac={frac:.2f}  " + "  ".join(parts))

    with open(out_path, "w") as f:
        json.dump({
            "dataset": cfg.dataset, "noise_type": cfg.noise_type, "estimators": estimator_names,
            "paired": cfg.paired, "extraction": cfg.extraction, "layer": layer,
            "seed_mode": cfg.seed_mode, "seed_size": cfg.seed_size,
            "n_pos": n_pos, "n_neg": n_neg, "rows": rows,
        }, f, indent=2)
    print("saved ->", out_path)


if __name__ == "__main__":
    main()
