# Compares the paper's non-iterative "anchored reweighting" estimator
# (mean_diff.py's anchored_reweighting_dim, eq. 15 of
# ACL_2027_Efficient_Robust_DIM.pdf) against:
#   - plain mean-diff on the noisy pool (no correction at all)
#   - robust_dim's SELF-referential iterative reweighting (tau2/cosine),
#     run to convergence -- see anchor_iteration_sweep.py, which found
#     that this collapses to ~the same angle regardless of which anchor
#     direction it's initialized from. The paper's Proposition 1
#     identifies why: plugging the CURRENT estimate back into the exact
#     weighting formula every iteration is a degenerate fixed-point
#     update (any direction estimated from the data is already a fixed
#     point of it), so the anchor's influence is washed out after round 1
#     regardless of how good the anchor itself is.
# across the same noise_frac grid anchor_iteration_sweep.py used, for one
# (dataset, seed_mode) combination per run, to check whether the
# non-iterative anchored formula (whose weights come from a FIXED anchor
# direction and are never recomputed from a running estimate) actually
# tracks the clean direction better than both of the above -- i.e.
# whether it escapes the self-confirmation failure mode the iterative
# version exhibits.
#
# Usage:
#   python anchored_reweighting_sweep.py --dataset refusal --seed-mode oracle_clean
#   python anchored_reweighting_sweep.py --dataset refusal --seed-mode kmeans_silhouette
#
# Output: results/anchored_reweighting_sweep/<dataset>_<seed_mode>.json with
# rows {"noise_frac": f, "noisy_plain_angle_deg": ..., "robust_dim_tau2_angle_deg": ...,
# "robust_dim_cosine_angle_deg": ..., "anchored_reweighting_angle_deg": ...,
# "anchor_only_angle_deg": ...}.

import argparse
import json
import os

import torch

from robustness.common import RESULTS_DIR, TAU2_C, COSINE_C, COSINE_LAM, angle_deg, load_model, collect_for_extraction, load_behavior_dataset
from robustness.corruptions import DATASET_FACTORIES, LAYER_BY_DATASET
from robustness.seed_sets import pick_seed_indices
from mean_diff import robust_dim, anchored_reweighting_dim

OUT_DIR = os.path.join(RESULTS_DIR, "anchored_reweighting_sweep")

NOISE_TYPE_BY_DATASET = {
    "translation": "cross_lingual",
    "refusal": "label_flip",
    "sycophancy": "label_flip",
}

NOISE_FRACS = [0.10, 0.20, 0.30, 0.35, 0.40, 0.45, 0.50]
SEED_SIZE = 30
ANCHORED_REWEIGHTING_LAM = 0.01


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

    rows = []
    for frac in NOISE_FRACS:
        pos_noisy, neg_noisy = factory.corrupt_activations(
            pos_acts, neg_acts, noise_type=noise_type, frac=frac, seed=seed,
            model=model, tokenizer=tokenizer, layer=layer, extraction="mean_pool",
        )

        noisy_plain_direction = torch.nn.functional.normalize(
            pos_noisy.mean(dim=0) - neg_noisy.mean(dim=0), dim=0
        )
        noisy_plain_angle = angle_deg(noisy_plain_direction, clean_direction)

        tau2_mu, *_ = robust_dim(pos_noisy, neg_noisy, seed=seed, c=TAU2_C, score_mode="tau2")
        tau2_angle = angle_deg(torch.nn.functional.normalize(tau2_mu, dim=0), clean_direction)

        cosine_mu, *_ = robust_dim(pos_noisy, neg_noisy, seed=seed, c=COSINE_C, lam=COSINE_LAM, score_mode="cosine")
        cosine_angle = angle_deg(torch.nn.functional.normalize(cosine_mu, dim=0), clean_direction)

        pos_idx, neg_idx = pick_seed_indices(seed_mode, pos_noisy, neg_noisy, SEED_SIZE, seed=seed, frac=frac)
        anchor_direction = torch.nn.functional.normalize(
            pos_noisy[pos_idx].mean(dim=0) - neg_noisy[neg_idx].mean(dim=0), dim=0
        )
        anchor_only_angle = angle_deg(anchor_direction, clean_direction)

        anchored_rw_direction = anchored_reweighting_dim(
            pos_noisy, neg_noisy, anchor_direction, lam=ANCHORED_REWEIGHTING_LAM,
        )
        anchored_rw_angle = angle_deg(anchored_rw_direction, clean_direction)

        row = {
            "noise_frac": frac,
            "noisy_plain_angle_deg": noisy_plain_angle,
            "robust_dim_tau2_angle_deg": tau2_angle,
            "robust_dim_cosine_angle_deg": cosine_angle,
            "anchor_only_angle_deg": anchor_only_angle,
            "anchored_reweighting_angle_deg": anchored_rw_angle,
        }
        rows.append(row)
        print(
            f"frac={frac:.2f}  noisy_plain={noisy_plain_angle:7.2f}  "
            f"tau2={tau2_angle:7.2f}  cosine={cosine_angle:7.2f}  "
            f"anchor_only={anchor_only_angle:7.2f}  anchored_reweighting={anchored_rw_angle:7.2f}"
        )

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{dataset}_{seed_mode}.json")
    with open(out_path, "w") as f:
        json.dump({
            "dataset": dataset, "noise_type": noise_type, "seed_mode": seed_mode,
            "seed_size": SEED_SIZE, "rows": rows,
        }, f, indent=2)
    print("saved ->", out_path)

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
