# Formal QGAR (QA-Guided Anchored Reweighting, mean_diff.py's qgar_dim)
# sweep: for one (dataset, anchor seed_mode), across the standard noise
# frac grid, compares:
#   - anchor_only       -- plain DiM on just the anchor set (no reweighting)
#   - static (eq. 15)    -- anchored_reweighting_dim, zero iterations
#   - qgar               -- iterative + shrinkage-interpolated reweighting,
#                           externally stopped by a DISJOINT, independently-
#                           drawn oracle_clean QA holdout set (never used
#                           to build any candidate direction)
#
# This is experiment A of the QGAR experiment plan: turns the ad-hoc
# python -c "..." checks run earlier in this conversation into a
# reproducible script with results saved to disk, so later experiments
# (B: QA-quality sensitivity, D: random-anchor baseline, C: cross-dataset,
# E: vs. growing_anchor_dim/self_paced_dim) have a stable foundation and
# comparable numbers to build on.
#
# IMPORTANT CAVEAT (see mean_diff.py's qgar_dim module comment): the QA
# set here is drawn once per frac with a fixed offset seed (seed+1) --
# earlier testing found QA draws of the same size can vary 30-120+
# degrees in their own angle-to-clean, which can flip QGAR between
# "clearly rescues a bad anchor" and "no better than doing nothing".
# This script's numbers are therefore ONE realization, not a report of
# QGAR's typical behavior -- experiment B characterizes that variance
# properly by sweeping many independent QA draws.
#
# Usage:
#   python qgar_sweep.py --dataset refusal --seed-mode oracle_clean
#   python qgar_sweep.py --dataset refusal --seed-mode kmeans_silhouette
#   python qgar_sweep.py --dataset refusal --seed-mode random
#
# Output: results/qgar_sweep/<dataset>_<seed_mode>.json

import argparse
import json
import os

import torch

from robustness.common import RESULTS_DIR, angle_deg, load_model, collect_for_extraction, load_behavior_dataset
from robustness.corruptions import DATASET_FACTORIES, LAYER_BY_DATASET
from robustness.seed_sets import pick_seed_indices
from mean_diff import anchored_reweighting_dim, qgar_dim

OUT_DIR = os.path.join(RESULTS_DIR, "qgar_sweep")

NOISE_TYPE_BY_DATASET = {
    "translation": "cross_lingual",
    "refusal": "label_flip",
    "sycophancy": "label_flip",
}

NOISE_FRACS = [0.10, 0.20, 0.30, 0.35, 0.40, 0.45, 0.50]
SEED_SIZE = 30
QA_SIZE = 30
QGAR_T = 20
QGAR_SHRINK_STEP = 0.1
QGAR_PATIENCE = 3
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


def _draw_qa_set(pos_noisy, neg_noisy, anchor_pos_idx, anchor_neg_idx, frac, seed):
    """Draws a QA holdout set disjoint from the anchor indices, from the
    SAME oracle_clean pool (genuinely uncorrupted rows), using seed+1 as
    an arbitrary offset draw_seed -- see this script's module comment and
    qgar_dim's docstring for why this one realization isn't a reliability
    guarantee on its own."""
    anchor_pos_set, anchor_neg_set = set(anchor_pos_idx), set(anchor_neg_idx)
    qa_pos_idx, qa_neg_idx = pick_seed_indices(
        "oracle_clean", pos_noisy, neg_noisy, QA_SIZE + len(anchor_pos_set), seed=seed + 1, frac=frac,
    )
    qa_pos_idx = [i for i in qa_pos_idx if i not in anchor_pos_set][:QA_SIZE]
    qa_neg_idx = [i for i in qa_neg_idx if i not in anchor_neg_set][:QA_SIZE]
    return qa_pos_idx, qa_neg_idx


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

        pos_idx, neg_idx = pick_seed_indices(seed_mode, pos_noisy, neg_noisy, SEED_SIZE, seed=seed, frac=frac)
        anchor_direction = torch.nn.functional.normalize(
            pos_noisy[pos_idx].mean(dim=0) - neg_noisy[neg_idx].mean(dim=0), dim=0
        )
        anchor_only_angle = angle_deg(anchor_direction, clean_direction)

        static_direction = anchored_reweighting_dim(pos_noisy, neg_noisy, anchor_direction, lam=ANCHORED_REWEIGHTING_LAM)
        static_angle = angle_deg(static_direction, clean_direction)

        qa_pos_idx, qa_neg_idx = _draw_qa_set(pos_noisy, neg_noisy, pos_idx, neg_idx, frac, seed)
        qa_direction = torch.nn.functional.normalize(
            pos_noisy[qa_pos_idx].mean(dim=0) - neg_noisy[qa_neg_idx].mean(dim=0), dim=0
        )
        qa_quality_angle = angle_deg(qa_direction, clean_direction)

        qgar_direction, history = qgar_dim(
            pos_noisy, neg_noisy, pos_idx, neg_idx, qa_pos_idx, qa_neg_idx,
            T=QGAR_T, shrink_step=QGAR_SHRINK_STEP, patience=QGAR_PATIENCE,
            lam=ANCHORED_REWEIGHTING_LAM, return_history=True,
        )
        qgar_angle = angle_deg(qgar_direction, clean_direction)
        stopped_round = len(history) - 1

        row = {
            "noise_frac": frac,
            "anchor_only_angle_deg": anchor_only_angle,
            "static_eq15_angle_deg": static_angle,
            "qa_quality_angle_deg": qa_quality_angle,
            "qgar_angle_deg": qgar_angle,
            "qgar_stopped_round": stopped_round,
        }
        rows.append(row)
        print(
            f"frac={frac:.2f}  anchor_only={anchor_only_angle:7.2f}  static={static_angle:7.2f}  "
            f"qa_quality={qa_quality_angle:7.2f}  qgar={qgar_angle:7.2f} (stopped round {stopped_round})"
        )

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{dataset}_{seed_mode}.json")
    with open(out_path, "w") as f:
        json.dump({
            "dataset": dataset, "noise_type": noise_type, "seed_mode": seed_mode,
            "seed_size": SEED_SIZE, "qa_size": QA_SIZE,
            "qgar_T": QGAR_T, "qgar_shrink_step": QGAR_SHRINK_STEP, "qgar_patience": QGAR_PATIENCE,
            "rows": rows,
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
