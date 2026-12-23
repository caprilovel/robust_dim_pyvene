# Grid search over growing_anchor_dim's hyperparameters (growth_per_round,
# patience, confidence_stat) to find a configuration that reliably beats
# the static (non-iterative) anchored_reweighting_dim (eq. 15) -- not just
# on a cherry-picked frac, but averaged/consistently across the noise
# range where anchor_only is non-degenerate (0.20-0.45; see
# anchored_reweighting_sweep.py's findings: frac=0.10 has anchor_only
# already noisier than plain DiM due to how strong the clean signal is
# relative to anchor variance, and frac>=0.50 the underlying signal is
# gone so no estimator recovers it).
#
# Usage:
#   python growing_anchor_grid_search.py --dataset refusal --seed-mode oracle_clean
#
# Output: results/growing_anchor_grid_search/<dataset>_<seed_mode>.json,
# a table of {config, per_frac_angle, mean_angle, win_rate_vs_static}.

import argparse
import itertools
import json
import os

import torch

from robustness.common import RESULTS_DIR, TAU2_C, COSINE_C, COSINE_LAM, angle_deg, load_model, collect_for_extraction, load_behavior_dataset
from robustness.corruptions import DATASET_FACTORIES, LAYER_BY_DATASET
from robustness.seed_sets import pick_seed_indices
from mean_diff import anchored_reweighting_dim, growing_anchor_dim

OUT_DIR = os.path.join(RESULTS_DIR, "growing_anchor_grid_search")

NOISE_TYPE_BY_DATASET = {
    "translation": "cross_lingual",
    "refusal": "label_flip",
    "sycophancy": "label_flip",
}

GRID_FRACS = [0.20, 0.30, 0.35, 0.40, 0.45]
SEED_SIZE = 30

GROWTH_PER_ROUND_GRID = [5, 10, 15]
PATIENCE_GRID = [1, 2, 3]
CONFIDENCE_STAT_GRID = ["median", "mean"]
T_MAX = 15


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


def run(dataset: str, seed_mode: str, seed: int = 0):
    model, tokenizer, layer, factory, pos_acts, neg_acts = _load_full_pool(dataset, seed)
    clean_direction = torch.nn.functional.normalize(pos_acts.mean(dim=0) - neg_acts.mean(dim=0), dim=0)
    noise_type = NOISE_TYPE_BY_DATASET[dataset]

    # Precompute, per frac: the corrupted pool, anchor indices/direction,
    # and the static eq.15 result -- shared across every grid config so
    # we don't redo this work grid_size times.
    per_frac = {}
    for frac in GRID_FRACS:
        pos_noisy, neg_noisy = factory.corrupt_activations(
            pos_acts, neg_acts, noise_type=noise_type, frac=frac, seed=seed,
            model=model, tokenizer=tokenizer, layer=layer, extraction="mean_pool",
        )
        pos_idx, neg_idx = pick_seed_indices(seed_mode, pos_noisy, neg_noisy, SEED_SIZE, seed=seed, frac=frac)
        anchor_direction = torch.nn.functional.normalize(
            pos_noisy[pos_idx].mean(dim=0) - neg_noisy[neg_idx].mean(dim=0), dim=0
        )
        anchor_only_angle = angle_deg(anchor_direction, clean_direction)
        static_direction = anchored_reweighting_dim(pos_noisy, neg_noisy, anchor_direction, lam=0.01)
        static_angle = angle_deg(static_direction, clean_direction)
        per_frac[frac] = {
            "pos_noisy": pos_noisy, "neg_noisy": neg_noisy,
            "pos_idx": pos_idx, "neg_idx": neg_idx,
            "anchor_only_angle": anchor_only_angle, "static_angle": static_angle,
        }
        print(f"frac={frac:.2f}  anchor_only={anchor_only_angle:7.2f}  static_eq15={static_angle:7.2f}")

    results = []
    grid = list(itertools.product(GROWTH_PER_ROUND_GRID, PATIENCE_GRID, CONFIDENCE_STAT_GRID))
    for growth_per_round, patience, confidence_stat in grid:
        per_frac_angle = {}
        wins = 0
        for frac in GRID_FRACS:
            d = per_frac[frac]
            mu = growing_anchor_dim(
                d["pos_noisy"], d["neg_noisy"], d["pos_idx"], d["neg_idx"],
                T=T_MAX, growth_per_round=growth_per_round, patience=patience,
                confidence_stat=confidence_stat,
            )
            angle = angle_deg(mu, clean_direction)
            per_frac_angle[frac] = angle
            if angle < d["static_angle"]:
                wins += 1
        mean_angle = sum(per_frac_angle.values()) / len(per_frac_angle)
        mean_static_angle = sum(d["static_angle"] for d in per_frac.values()) / len(per_frac)
        row = {
            "growth_per_round": growth_per_round, "patience": patience, "confidence_stat": confidence_stat,
            "per_frac_angle": per_frac_angle, "mean_angle": mean_angle,
            "win_rate_vs_static": wins / len(GRID_FRACS),
        }
        results.append(row)
        print(
            f"growth={growth_per_round:2d} patience={patience} stat={confidence_stat:6s}  "
            f"mean_angle={mean_angle:6.2f} (static mean={mean_static_angle:6.2f})  win_rate={wins}/{len(GRID_FRACS)}"
        )

    results.sort(key=lambda r: (-r["win_rate_vs_static"], r["mean_angle"]))

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{dataset}_{seed_mode}.json")
    with open(out_path, "w") as f:
        json.dump({
            "dataset": dataset, "noise_type": noise_type, "seed_mode": seed_mode,
            "seed_size": SEED_SIZE, "grid_fracs": GRID_FRACS,
            "static_angle_by_frac": {frac: per_frac[frac]["static_angle"] for frac in GRID_FRACS},
            "anchor_only_angle_by_frac": {frac: per_frac[frac]["anchor_only_angle"] for frac in GRID_FRACS},
            "results": results,
        }, f, indent=2)
    print("saved ->", out_path)
    print("\nBest config:", results[0])

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(DATASET_FACTORIES.keys()), default="refusal")
    parser.add_argument("--seed-mode", choices=["oracle_clean", "kmeans_silhouette", "random"], default="oracle_clean")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run(args.dataset, args.seed_mode, seed=args.seed)


if __name__ == "__main__":
    main()
