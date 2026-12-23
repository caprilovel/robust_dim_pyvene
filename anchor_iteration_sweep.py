# Does seeding robust_dim's iterative reweighting from an ANCHORED
# (semi-supervised, small-trusted-seed-set) direction instead of plain
# mean-diff change how angle-to-clean evolves across iterations -- and
# does that depend on how the trusted seed set itself is chosen?
#
# For one (dataset, noise_frac) pool, runs robust_dim's reweighting loop
# T times from several different starting points:
#   "no_anchor" (baseline) -- init_mu=None, i.e. robust_dim's original
#       behavior: first round's weights are scored against plain DiM.
#   "anchor_<seed_mode>" for each seed_mode in SEED_MODES -- init_mu is
#       anchored_shrinkage_dim's direction, built from a small trusted
#       seed set picked by that seed_mode (see robustness/seed_sets.py):
#         oracle_clean       -- seed rows guaranteed untouched by
#                                corruption (upper bound, not available
#                                in practice)
#         kmeans_silhouette  -- unsupervised: KMeans(k=2) per group, keep
#                                the majority cluster's points closest to
#                                its own centroid as "trusted"
#         random             -- uniform random rows, weakest baseline
# and records angle-to-clean (plain mean-diff on the FULL uncorrupted
# pool) at every iteration 0..T (iteration 0 = the init point itself,
# before any reweighting), via robust_dim's return_history=True.
#
# Usage:
#   python anchor_iteration_sweep.py                      # refusal, frac=0.2, score_mode=tau2
#   python anchor_iteration_sweep.py --dataset sycophancy --noise-frac 0.3
#   python anchor_iteration_sweep.py --score-mode cosine   # see note below
#
# `--score-mode`: tau2 (default) scores each sample by its residual norm
# ORTHOGONAL to the current mu -- in this codebase's d~thousands/n~hundreds
# regime, that residual norm is nearly mu-INDEPENDENT (distance
# concentration), so different init_mu's collapse to nearly the same
# reweighting after round 1 regardless of how good the anchor is. cosine
# instead scores each sample by the cosine similarity between the sample's
# OWN individual mean-diff direction and mu -- a comparison of two specific
# directions, not a distance, so it does not suffer the same
# mu-insensitivity; if anchor quality is ever going to visibly change
# robust_dim's trajectory, cosine is the score_mode where that should show up.
#
# Output: results/anchor_iteration_sweep/<dataset>_frac<f>[_<score_mode>].json
# with "noisy_plain_angle_deg" (angle-to-clean of plain mean-diff on the
# CORRUPTED pool, no reweighting at all -- the reference point for "did
# reweighting even do anything") and rows {"iteration": t,
# "no_anchor_angle_deg": ..., "anchor_oracle_clean_angle_deg": ...,
# "anchor_kmeans_silhouette_angle_deg": ..., "anchor_random_angle_deg": ...}.

import argparse
import json
import os

import torch

from robustness.common import RESULTS_DIR, TAU2_C, KNN_C, COSINE_C, COSINE_LAM, angle_deg, load_model, collect_for_extraction, load_behavior_dataset
from robustness.corruptions import DATASET_FACTORIES, LAYER_BY_DATASET
from robustness.seed_sets import SEED_MODES, pick_seed_indices
from mean_diff import robust_dim, anchored_shrinkage_dim

OUT_DIR = os.path.join(RESULTS_DIR, "anchor_iteration_sweep")

NOISE_TYPE_BY_DATASET = {
    "translation": "cross_lingual",
    "refusal": "label_flip",
    "sycophancy": "label_flip",
}

# oracle_clean is the upper-bound diagnostic, kmeans_silhouette is the
# actually-deployable unsupervised choice, random is the weak baseline.
ANCHOR_SEED_MODES = ["oracle_clean", "kmeans_silhouette", "random"]
SEED_SIZE = 30
T_ITERS = 10

# robust_dim's weight-clipping ceiling `c` has its own natural scale per
# score_mode (see CLAUDE.md / mean_diff.py's robust_dim docstring) --
# reuse the same calibrated constants robustness/estimators.py uses so a
# score_mode switch here doesn't silently degenerate into uniform
# weighting (too-small c relative to the score's own 1/score scale).
SCORE_MODE_KWARGS = {
    "tau2": {"c": TAU2_C},
    "knn": {"c": KNN_C},
    "cosine": {"c": COSINE_C, "lam": COSINE_LAM},
}


def _load_full_pool(dataset: str, seed: int):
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


def run(dataset: str, noise_frac: float, seed: int = 0, T: int = T_ITERS, score_mode: str = "tau2"):
    model, tokenizer, layer, factory, pos_acts, neg_acts = _load_full_pool(dataset, seed)
    clean_direction = torch.nn.functional.normalize(pos_acts.mean(dim=0) - neg_acts.mean(dim=0), dim=0)
    noise_type = NOISE_TYPE_BY_DATASET[dataset]
    score_kwargs = SCORE_MODE_KWARGS[score_mode]

    pos_noisy, neg_noisy = factory.corrupt_activations(
        pos_acts, neg_acts, noise_type=noise_type, frac=noise_frac, seed=seed,
        model=model, tokenizer=tokenizer, layer=layer, extraction="mean_pool",
    )
    print(f"[{dataset}/frac={noise_frac}/score_mode={score_mode}] n_pos={pos_noisy.shape[0]} n_neg={neg_noisy.shape[0]}")

    # Reference point: plain mean-diff on the CORRUPTED pool itself (no
    # reweighting, no anchor at all) -- the question this whole sweep is
    # really asking is whether robust_dim's reweighted fixed point lands
    # closer to THIS (i.e. reweighting achieved nothing) or closer to the
    # clean direction (0 deg) than this noisy-plain baseline does.
    noisy_plain_direction = torch.nn.functional.normalize(pos_noisy.mean(dim=0) - neg_noisy.mean(dim=0), dim=0)
    noisy_plain_angle = angle_deg(noisy_plain_direction, clean_direction)
    print(f"  reference: noisy-pool plain DiM angle-to-clean = {noisy_plain_angle:.2f} deg")

    histories = {}  # name -> list of unit-vector mu's, length T+1

    # Baseline: no anchor, robust_dim's original init (plain DiM on the
    # corrupted pool).
    _, _, _, _, mu_hist = robust_dim(
        pos_noisy, neg_noisy, seed=seed, score_mode=score_mode, T=T, return_history=True, **score_kwargs,
    )
    histories["no_anchor"] = mu_hist

    # Anchored variants: build a trusted-seed-set direction via
    # anchored_shrinkage_dim, use it as robust_dim's init_mu.
    for seed_mode in ANCHOR_SEED_MODES:
        pos_idx, neg_idx = pick_seed_indices(
            seed_mode, pos_noisy, neg_noisy, SEED_SIZE, seed=seed, frac=noise_frac,
        )
        anchor_direction, keep = anchored_shrinkage_dim(pos_noisy, neg_noisy, pos_idx, neg_idx)
        print(f"  anchor[{seed_mode}]: keep={keep:.3f}, angle-to-clean(anchor only)={angle_deg(anchor_direction, clean_direction):.2f}")

        _, _, _, _, mu_hist = robust_dim(
            pos_noisy, neg_noisy, seed=seed, score_mode=score_mode, T=T,
            init_mu=anchor_direction, return_history=True, **score_kwargs,
        )
        histories[f"anchor_{seed_mode}"] = mu_hist

    rows = []
    for t in range(T + 1):
        row = {"iteration": t}
        parts = []
        for name, mu_hist in histories.items():
            a = angle_deg(mu_hist[t], clean_direction)
            row[f"{name}_angle_deg"] = a
            parts.append(f"{name}={a:6.2f}")
        rows.append(row)
        print(f"  iter={t:2d}  " + "  ".join(parts) + f"  [noisy_plain_ref={noisy_plain_angle:6.2f}]")

    os.makedirs(OUT_DIR, exist_ok=True)
    suffix = "" if score_mode == "tau2" else f"_{score_mode}"
    out_path = os.path.join(OUT_DIR, f"{dataset}_frac{noise_frac:.2f}{suffix}.json")
    with open(out_path, "w") as f:
        json.dump({
            "dataset": dataset, "noise_type": noise_type, "noise_frac": noise_frac,
            "score_mode": score_mode, "seed_size": SEED_SIZE, "T": T,
            "noisy_plain_angle_deg": noisy_plain_angle,
            "series": list(histories.keys()), "rows": rows,
        }, f, indent=2)
    print("saved ->", out_path)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(DATASET_FACTORIES.keys()), default="refusal")
    parser.add_argument("--noise-frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--T", type=int, default=T_ITERS)
    parser.add_argument("--score-mode", choices=list(SCORE_MODE_KWARGS.keys()), default="tau2")
    args = parser.parse_args()
    run(args.dataset, args.noise_frac, seed=args.seed, T=args.T, score_mode=args.score_mode)


if __name__ == "__main__":
    main()
