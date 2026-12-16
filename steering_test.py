# Unified entry point for steering comparisons: does a smaller angle-to-
# clean actually translate into better real steering behavior? Every
# robustness_test.py result only compares directions by their angle to the
# "clean" direction -- a proxy. This script takes the SAME estimator
# machinery (robustness/estimators.py's ESTIMATOR_REGISTRY,
# robustness/corruptions.py's noise-type dispatch) and actually steers
# generation with each resulting direction, so the comparison is on the
# thing that actually matters: does the direction still produce the
# intended behavior shift when steered with, at various strengths.
#
# "Which direction-estimation method(s) to steer with" is a parameter
# (estimator, same registry as robustness_test.py) instead of a fixed
# hardcoded set -- see config/steering_test/config.yaml for the full
# hyperparameter list and defaults. Override any field with Hydra's
# `key=value` syntax:
#   python steering_test.py dataset=translation noise_type=cross_lingual estimator=cosine
#   python steering_test.py dataset=refusal noise_type=gibberish 'estimator=[plain,tau2,anchored]' extraction=last_token alphas=[0,20,50,100]
#   python steering_test.py dataset=translation noise_type=none estimator=plain
#     (noise_type=none steers with the direction computed from the CLEAN
#     pool -- a no-corruption baseline for the same estimator)
#   python steering_test.py dataset=refusal noise_type=cross_behavior 'estimator=[plain,whitened_em]'
#
# Procedure:
#   1. Collect activations for the clean pos/neg pool (and, for
#      noise_type=cross_behavior, the other behavior's pool).
#   2. Corrupt the pool at `frac` with `noise_type` (skipped for
#      noise_type=none -- steers with the clean-pool direction instead).
#   3. Compute each requested estimator's direction from that pool.
#   4. Steer generation with every (direction, alpha) combination over
#      `prompts_n` held-out test-split prompts, recording the generated
#      continuation and its NLL under the unsteered model.
#
# Output JSON is keyed by PROMPT at the top level, then by estimator name,
# then by alpha (see run_steering below) -- organized for "look at how
# this one prompt behaves across every method/strength". A flat per-line
# jsonl (steering.py's SteeringRecord schema: direction_key, alpha, prompt,
# generation, continuation_nll) is ALSO written alongside it, at the same
# path with a .jsonl extension -- this is what
# test/robustness_test_steering_eval.py's fastText-LID/COMET scoring
# pipeline reads, and matches what the now-retired
# robustness_test_steering_compare*.py scripts used to produce.

import json
import os

import hydra
import torch
from omegaconf import DictConfig, ListConfig

from robustness.common import RESULTS_DIR, BEHAVIOR_MAX_EXAMPLES, angle_deg, load_model, collect_for_extraction, load_behavior_dataset
from robustness.corruptions import DATASET_FACTORIES, NOISE_TYPES_BY_DATASET, LAYER_BY_DATASET, OTHER_BEHAVIOR, corrupt, random_pair
from robustness.estimators import ESTIMATOR_REGISTRY, PAIRED_ESTIMATORS, run_estimator
from robustness.seed_sets import SEED_MODES
from steering import build_steerer, steer_generate, continuation_nll, SteeringRecord

CONFIG_DIR = os.path.join("config", "steering_test")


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
    activations on the SAME already-loaded model/tokenizer. Returns
    (other_name, outlier_pos_acts, outlier_neg_acts)."""
    other = OTHER_BEHAVIOR[dataset]
    cap = max_examples if max_examples is not None else BEHAVIOR_MAX_EXAMPLES[other]
    _, other_pos_texts, other_neg_texts = load_behavior_dataset(other, cap, seed=seed)
    outlier_pos_acts = collect_for_extraction(extraction, model, tokenizer, other_pos_texts, layer)
    outlier_neg_acts = collect_for_extraction(extraction, model, tokenizer, other_neg_texts, layer)
    print(f"  [cross_behavior] injecting from {other}: {len(other_pos_texts)} pos / {len(other_neg_texts)} neg")
    return other, outlier_pos_acts, outlier_neg_acts


def _as_list(value):
    return list(value) if isinstance(value, (list, tuple, ListConfig)) else [value]


def _validate(cfg: DictConfig):
    """Checks cfg against the registries that can't be expressed as a plain
    OmegaConf schema. Raises ValueError with a clear message on anything
    invalid, listing the registry's valid options."""
    if cfg.dataset not in DATASET_FACTORIES:
        raise ValueError(f"dataset {cfg.dataset!r} invalid, must be one of {sorted(DATASET_FACTORIES)}")

    valid_noise_types = NOISE_TYPES_BY_DATASET[cfg.dataset] + ("none",)
    if cfg.noise_type not in valid_noise_types:
        raise ValueError(f"noise_type {cfg.noise_type!r} invalid for dataset {cfg.dataset!r}, must be one of {valid_noise_types}")

    estimator_names = _as_list(cfg.estimator)
    for name in estimator_names:
        if name not in ESTIMATOR_REGISTRY:
            raise ValueError(f"estimator {name!r} unknown, must be one of {sorted(ESTIMATOR_REGISTRY)}")

    if cfg.seed_mode not in SEED_MODES:
        raise ValueError(f"seed_mode {cfg.seed_mode!r} invalid, must be one of {SEED_MODES}")

    return estimator_names


def compute_directions(cfg: DictConfig, estimator_names, factory, model, tokenizer, layer, pos_acts, neg_acts):
    """Corrupts the pool (or leaves it clean, for noise_type=none) and
    computes every requested estimator's direction from it. Returns
    {estimator_name: unit_direction_tensor}."""
    if cfg.noise_type == "none":
        pos_noisy, neg_noisy = pos_acts, neg_acts
    else:
        outlier_pos_acts = outlier_neg_acts = None
        if cfg.noise_type == "cross_behavior":
            _, outlier_pos_acts, outlier_neg_acts = _load_cross_behavior_outliers(
                cfg.dataset, cfg.extraction, cfg.max_examples, cfg.seed, model, tokenizer, layer,
            )
        pos_noisy, neg_noisy = corrupt(
            factory, pos_acts, neg_acts, noise_type=cfg.noise_type, frac=cfg.frac, seed=cfg.seed,
            model=model, tokenizer=tokenizer, layer=layer, extraction=cfg.extraction, paired=cfg.paired,
            outlier_pos_acts=outlier_pos_acts, outlier_neg_acts=outlier_neg_acts,
        )

    # Paired-difference estimators need pos[i]/neg[i] to be a meaningful
    # pair -- random_pair it once if this dataset has no natural pairing
    # (Refusal/Sycophancy; Translation's FLORES-200 pairing is already
    # meaningful, left untouched).
    pos_random_paired = neg_random_paired = None
    if cfg.dataset != "translation" and any(name in PAIRED_ESTIMATORS for name in estimator_names):
        pos_random_paired, neg_random_paired = random_pair(pos_noisy, neg_noisy, seed=cfg.seed)

    clean_direction = torch.nn.functional.normalize(pos_acts.mean(dim=0) - neg_acts.mean(dim=0), dim=0)

    directions = {}
    for name in estimator_names:
        if name in PAIRED_ESTIMATORS and pos_random_paired is not None:
            pos_in, neg_in = pos_random_paired, neg_random_paired
        else:
            pos_in, neg_in = pos_noisy, neg_noisy
        kwargs = {"seed_mode": cfg.seed_mode, "seed_size": cfg.seed_size, "frac": cfg.frac} if name == "anchored" else {}
        direction = run_estimator(name, pos_in, neg_in, cfg.seed, **kwargs)
        a = angle_deg(direction, clean_direction)
        print(f"  {name:16s} angle_to_clean={a:6.2f}deg")
        directions[name] = direction

    return directions


def run_steering(model, tokenizer, layer, directions, prompts, alphas, max_new_tokens, temperature, seed):
    """Steers generation with every (direction, alpha) combination over
    `prompts`. Returns (results, records):
      results -- PROMPT -> estimator_name -> alpha (str) -> {"generation",
        "continuation_nll"}, this script's primary (nested) output.
      records -- flat list of SteeringRecord, for the .jsonl sidecar (see
        module docstring) that downstream scoring pipelines expect.
    """
    steerer = build_steerer(model, layer=layer)

    results = {prompt: {name: {} for name in directions} for prompt in prompts}
    records = []
    for name, direction in directions.items():
        for alpha in alphas:
            for prompt in prompts:
                gen_ids = steer_generate(
                    steerer, tokenizer, prompt, direction, alpha,
                    max_new_tokens=max_new_tokens, temperature=temperature, seed=seed,
                )
                text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                nll = continuation_nll(model, tokenizer, prompt, gen_ids)
                results[prompt][name][str(alpha)] = {"generation": text, "continuation_nll": nll}
                records.append(SteeringRecord(direction_key=name, alpha=alpha, prompt=prompt, generation=text, continuation_nll=nll))
                print(f"  [{name} alpha={alpha}] nll={nll:.3f}  prompt={prompt[:40]!r}")

    return results, records


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig):
    estimator_names = _validate(cfg)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = cfg.out or os.path.join(RESULTS_DIR, f"steering_{cfg.dataset}_{cfg.noise_type}.json")

    factory, model, tokenizer, layer, pos_acts, neg_acts = _load_pool(cfg.dataset, cfg.extraction, cfg.max_examples, cfg.seed)
    n_pos, n_neg = pos_acts.shape[0], neg_acts.shape[0]
    print(f"[{cfg.dataset}/{cfg.noise_type}] {n_pos} pos / {n_neg} neg examples, layer={layer}, estimators={estimator_names}")

    directions = compute_directions(cfg, estimator_names, factory, model, tokenizer, layer, pos_acts, neg_acts)

    # `layer` above is where activations were COLLECTED (where the
    # direction's signal lives -- dataset's default, see
    # robustness/corruptions.py's LAYER_BY_DATASET). `steer_layer` is
    # where generation is STEERED, independently overridable via cfg.layer
    # (see config/steering_test/config.yaml's comment on why alpha may
    # need retuning if these differ).
    steer_layer = cfg.layer if cfg.layer is not None else layer
    if steer_layer != layer:
        print(f"steering at layer={steer_layer} (direction computed from layer={layer} activations)")

    prompts = factory.get("test", "neg")[: cfg.prompts_n]
    print(f"steering {len(prompts)} held-out prompts, alphas={list(cfg.alphas)}...")

    results, records = run_steering(
        model, tokenizer, steer_layer, directions, prompts,
        alphas=list(cfg.alphas), max_new_tokens=cfg.max_new_tokens, temperature=cfg.temperature, seed=cfg.seed,
    )

    with open(out_path, "w") as f:
        json.dump({
            "dataset": cfg.dataset, "noise_type": cfg.noise_type, "frac": cfg.frac,
            "estimators": estimator_names, "alphas": list(cfg.alphas),
            "activation_layer": layer, "steer_layer": steer_layer,
            "paired": cfg.paired, "extraction": cfg.extraction,
            "seed_mode": cfg.seed_mode, "seed_size": cfg.seed_size,
            "prompts": results,
        }, f, indent=2, ensure_ascii=False)
    print("saved ->", out_path)

    out_jsonl = os.path.splitext(out_path)[0] + ".jsonl"
    with open(out_jsonl, "w") as f:
        for r in records:
            f.write(json.dumps(vars(r), ensure_ascii=False) + "\n")
    print(f"saved {len(records)} flat records -> {out_jsonl}")


if __name__ == "__main__":
    main()
