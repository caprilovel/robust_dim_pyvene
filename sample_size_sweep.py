# Sample-size sweep: for a fixed noise fraction, how does each estimator's
# angle-to-clean-direction behave as the pool size n grows from a handful
# of examples up to the full available pool? Complements robustness_test.py
# (which fixes n and sweeps the noise fraction) -- this fixes the noise
# fraction and sweeps n instead, to see how much of each estimator's
# apparent robustness is really just "robust at small n" vs. "robust at any
# n," and whether the estimators' RELATIVE ordering (which one wins) is
# stable as n grows or only holds in a particular small-sample regime.
#
# For each (dataset, noise_frac) pair, and each sample size n in
# SAMPLE_SIZES (clipped to the pool's actual size), this:
#   1. Subsamples n pos / n neg examples from the dataset's full clean pool
#      (same subsample reused across estimators and noise fracs for a given
#      n, so curves are comparable point-to-point. Each n's own fresh
#      random subsample, not a superset of smaller n's subsample).
#   2. Corrupts noise_frac of the subsample (same noise types as
#      robustness_test.py: cross_lingual for translation, label_flip for
#      refusal/sycophancy -- see corruptions.py for why cross_behavior
#      needs an explicit "other behavior" pool, skipped here for
#      simplicity).
#   3. Computes each of ESTIMATORS's direction and its angle to the
#      CLEAN direction (plain mean-diff on the dataset's FULL uncorrupted
#      pool -- a fixed reference independent of n, so every point in a
#      curve is measured against the same target).
#
# Usage:
#   python sample_size_sweep.py                          # all datasets, all noise fracs
#   python sample_size_sweep.py --dataset translation     # just one dataset
#   python sample_size_sweep.py --noise-frac 0.2          # just one noise level
#
# Output: one JSON per (dataset, noise_frac) under
# results/sample_size_sweep/<dataset>_frac<frac>.json, each row
# {"n": ..., "plain_angle_deg": ..., "tau2_angle_deg": ..., ...}.
# Plotting is separate (plot_sample_size_sweep.py).

import argparse
import json
import os

import torch

from robustness.common import (
    RESULTS_DIR, TAU2_C, KNN_C, COSINE_C, COSINE_LAM, MOM_N_BUCKETS,
    angle_deg, load_model, collect_for_extraction, load_behavior_dataset,
)
from robustness.corruptions import DATASET_FACTORIES, LAYER_BY_DATASET
from mean_diff import robust_dim, coordinate_median_of_means_dim

SWEEP_RESULTS_DIR = os.path.join(RESULTS_DIR, "sample_size_sweep")

# Noise fractions to test, per the user's request (multiple noise levels).
NOISE_FRACS = [0.1, 0.2, 0.3, 0.4]

# Sample sizes to sweep, from very small up to "as large as the pool
# allows" -- actual max is clipped per-dataset to the collected pool size
# (400 for translation, BEHAVIOR_MAX_EXAMPLES for refusal/sycophancy).
SAMPLE_SIZES = [10, 20, 30, 50, 75, 100, 150, 200, 300, 400]

NOISE_TYPE_BY_DATASET = {
    "translation": "cross_lingual",
    "refusal": "label_flip",
    "sycophancy": "label_flip",
}

ESTIMATORS = ["plain", "tau2", "cosine", "coord_mom"]


def estimate_direction(name: str, pos: torch.Tensor, neg: torch.Tensor, seed: int) -> torch.Tensor:
    if name == "plain":
        return torch.nn.functional.normalize(pos.mean(dim=0) - neg.mean(dim=0), dim=0)
    if name == "tau2":
        mu, *_ = robust_dim(pos, neg, seed=seed, c=TAU2_C, score_mode="tau2")
        return torch.nn.functional.normalize(mu, dim=0)
    if name == "knn":
        mu, *_ = robust_dim(pos, neg, seed=seed, c=KNN_C, score_mode="knn")
        return torch.nn.functional.normalize(mu, dim=0)
    if name == "cosine":
        mu, *_ = robust_dim(pos, neg, seed=seed, c=COSINE_C, lam=COSINE_LAM, score_mode="cosine")
        return torch.nn.functional.normalize(mu, dim=0)
    if name == "coord_mom":
        return torch.nn.functional.normalize(
            coordinate_median_of_means_dim(pos, neg, n_buckets=MOM_N_BUCKETS, seed=seed), dim=0
        )
    raise ValueError(name)


def _load_full_pool(dataset: str, seed: int):
    """Loads the model once and returns (model, tokenizer, layer, factory,
    pos_acts, neg_acts) for the dataset's full clean pool, following the
    same model/extraction conventions as robustness_test.py's _load_pool."""
    layer = LAYER_BY_DATASET[dataset]

    if dataset == "translation":
        model, tokenizer = load_model("mistralai/Mistral-7B-v0.1", dtype=torch.float16, device_map="cuda")
        factory = DATASET_FACTORIES[dataset](max_examples=400)
        pos_texts, neg_texts = factory.get("train", "pos"), factory.get("train", "neg")
        pos_acts = collect_for_extraction("mean_pool", model, tokenizer, pos_texts, layer)
        neg_acts = collect_for_extraction("mean_pool", model, tokenizer, neg_texts, layer)
        return model, tokenizer, layer, factory, pos_acts, neg_acts

    model, tokenizer = load_model("EleutherAI/gpt-neo-1.3B")
    factory, pos_texts, neg_texts = load_behavior_dataset(dataset, max_examples=400, seed=seed)
    pos_acts = collect_for_extraction("last_token", model, tokenizer, pos_texts, layer)
    neg_acts = collect_for_extraction("last_token", model, tokenizer, neg_texts, layer)
    return model, tokenizer, layer, factory, pos_acts, neg_acts


def _subsample(pos_acts: torch.Tensor, neg_acts: torch.Tensor, n: int, seed: int):
    gen = torch.Generator().manual_seed(seed)
    n_pos = min(n, pos_acts.shape[0])
    n_neg = min(n, neg_acts.shape[0])
    pos_idx = torch.randperm(pos_acts.shape[0], generator=gen)[:n_pos]
    neg_idx = torch.randperm(neg_acts.shape[0], generator=gen)[:n_neg]
    return pos_acts[pos_idx], neg_acts[neg_idx]


def run_dataset(dataset: str, noise_fracs, seed: int = 0):
    print(f"=== {dataset} ===")
    model, tokenizer, layer, factory, pos_acts, neg_acts = _load_full_pool(dataset, seed)
    pool_n = min(pos_acts.shape[0], neg_acts.shape[0])
    sample_sizes = sorted({n for n in SAMPLE_SIZES if n <= pool_n} | {pool_n})
    print(f"  pool size={pool_n}, sample sizes={sample_sizes}")

    clean_direction = torch.nn.functional.normalize(pos_acts.mean(dim=0) - neg_acts.mean(dim=0), dim=0)
    noise_type = NOISE_TYPE_BY_DATASET[dataset]

    os.makedirs(SWEEP_RESULTS_DIR, exist_ok=True)

    for frac in noise_fracs:
        rows = []
        for n in sample_sizes:
            pos_sub, neg_sub = _subsample(pos_acts, neg_acts, n, seed=seed + n)
            pos_noisy, neg_noisy = factory.corrupt_activations(
                pos_sub, neg_sub, noise_type=noise_type, frac=frac, seed=seed,
                model=model, tokenizer=tokenizer, layer=layer, extraction="mean_pool",
            )
            row = {"n": n}
            parts = []
            for name in ESTIMATORS:
                direction = estimate_direction(name, pos_noisy, neg_noisy, seed)
                a = angle_deg(direction, clean_direction)
                row[f"{name}_angle_deg"] = a
                parts.append(f"{name}={a:6.2f}")
            rows.append(row)
            print(f"  frac={frac:.1f} n={n:4d}  " + "  ".join(parts))

        out_path = os.path.join(SWEEP_RESULTS_DIR, f"{dataset}_frac{frac:.1f}.json")
        with open(out_path, "w") as f:
            json.dump({
                "dataset": dataset, "noise_type": noise_type, "noise_frac": frac,
                "estimators": ESTIMATORS, "pool_n": pool_n, "rows": rows,
            }, f, indent=2)
        print(f"  saved -> {out_path}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(DATASET_FACTORIES.keys()), default=None,
                         help="defaults to translation+refusal+sycophancy")
    parser.add_argument("--noise-frac", type=float, default=None,
                         help="defaults to all of %s" % NOISE_FRACS)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    datasets = [args.dataset] if args.dataset else ["translation", "refusal", "sycophancy"]
    noise_fracs = [args.noise_frac] if args.noise_frac is not None else NOISE_FRACS

    for dataset in datasets:
        run_dataset(dataset, noise_fracs, seed=args.seed)


if __name__ == "__main__":
    main()
