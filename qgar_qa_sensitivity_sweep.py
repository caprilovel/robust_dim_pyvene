# Experiment B of the QGAR experiment plan: systematically characterizes
# how much QGAR's final result depends on which QA holdout draw happens
# to get used -- qgar_sweep.py (experiment A) used ONE arbitrary QA draw
# per frac (seed+1) and flagged this as a caveat, not a characterization.
# This script fixes the anchor (one oracle_clean draw, one frac) and
# sweeps N independent oracle_clean QA draws, recording
# (QA quality, QGAR result, stopped round) triples -- the question this
# answers is whether "QA quality vs. QGAR outcome" is a smooth
# relationship (so a rough quality check on the QA set would be enough
# to predict reliability) or a sharp regime change (so only a threshold
# matters), and roughly where that threshold sits for this
# dataset/noise setting.
#
# Usage:
#   python qgar_qa_sensitivity_sweep.py --dataset refusal --noise-frac 0.40 --n-draws 25
#
# Output: results/qgar_qa_sensitivity_sweep/<dataset>_frac<f>.json with
# rows {"qa_draw_seed": s, "qa_quality_angle_deg": ..., "qgar_angle_deg": ...,
# "qgar_stopped_round": ...}, plus the fixed anchor_only/static_eq15
# reference angles for this one anchor draw.

import argparse
import json
import os

import torch

from robustness.common import RESULTS_DIR, angle_deg, load_model, collect_for_extraction, load_behavior_dataset
from robustness.corruptions import DATASET_FACTORIES, LAYER_BY_DATASET
from robustness.seed_sets import pick_seed_indices
from mean_diff import anchored_reweighting_dim, qgar_dim

OUT_DIR = os.path.join(RESULTS_DIR, "qgar_qa_sensitivity_sweep")

NOISE_TYPE_BY_DATASET = {
    "translation": "cross_lingual",
    "refusal": "label_flip",
    "sycophancy": "label_flip",
}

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


def run(dataset: str, noise_frac: float, n_draws: int, anchor_seed_mode: str = "oracle_clean", seed: int = 0):
    model, tokenizer, layer, factory, pos_acts, neg_acts = _load_full_pool(dataset, seed)
    clean_direction = torch.nn.functional.normalize(pos_acts.mean(dim=0) - neg_acts.mean(dim=0), dim=0)
    noise_type = NOISE_TYPE_BY_DATASET[dataset]

    pos_noisy, neg_noisy = factory.corrupt_activations(
        pos_acts, neg_acts, noise_type=noise_type, frac=noise_frac, seed=seed,
        model=model, tokenizer=tokenizer, layer=layer, extraction="mean_pool",
    )

    # Fixed anchor, drawn once -- only the QA set varies across this sweep.
    pos_idx, neg_idx = pick_seed_indices(anchor_seed_mode, pos_noisy, neg_noisy, SEED_SIZE, seed=seed, frac=noise_frac)
    anchor_direction = torch.nn.functional.normalize(
        pos_noisy[pos_idx].mean(dim=0) - neg_noisy[neg_idx].mean(dim=0), dim=0
    )
    anchor_only_angle = angle_deg(anchor_direction, clean_direction)
    static_direction = anchored_reweighting_dim(pos_noisy, neg_noisy, anchor_direction, lam=ANCHORED_REWEIGHTING_LAM)
    static_angle = angle_deg(static_direction, clean_direction)
    print(f"[{dataset}/frac={noise_frac}] anchor_only={anchor_only_angle:.2f}  static_eq15={static_angle:.2f}")

    anchor_pos_set, anchor_neg_set = set(pos_idx), set(neg_idx)
    rows = []
    for i in range(n_draws):
        qa_draw_seed = 100 + i  # offset away from seed/seed+1 used elsewhere, avoids accidental reuse
        qa_pos_idx, qa_neg_idx = pick_seed_indices(
            "oracle_clean", pos_noisy, neg_noisy, QA_SIZE + len(anchor_pos_set), seed=qa_draw_seed, frac=noise_frac,
        )
        qa_pos_idx = [i for i in qa_pos_idx if i not in anchor_pos_set][:QA_SIZE]
        qa_neg_idx = [i for i in qa_neg_idx if i not in anchor_neg_set][:QA_SIZE]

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
            "qa_draw_seed": qa_draw_seed,
            "qa_quality_angle_deg": qa_quality_angle,
            "qgar_angle_deg": qgar_angle,
            "qgar_stopped_round": stopped_round,
            "beats_static": qgar_angle < static_angle,
        }
        rows.append(row)
        print(
            f"  draw {i:2d} (seed={qa_draw_seed})  qa_quality={qa_quality_angle:7.2f}  "
            f"qgar={qgar_angle:7.2f} (round {stopped_round:2d})  beats_static={row['beats_static']}"
        )

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{dataset}_frac{noise_frac:.2f}.json")
    with open(out_path, "w") as f:
        json.dump({
            "dataset": dataset, "noise_type": noise_type, "noise_frac": noise_frac,
            "anchor_seed_mode": anchor_seed_mode, "seed_size": SEED_SIZE, "qa_size": QA_SIZE,
            "anchor_only_angle_deg": anchor_only_angle, "static_eq15_angle_deg": static_angle,
            "n_draws": n_draws, "rows": rows,
        }, f, indent=2)
    print("saved ->", out_path)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(DATASET_FACTORIES.keys()), default="refusal")
    parser.add_argument("--noise-frac", type=float, default=0.40)
    parser.add_argument("--n-draws", type=int, default=25)
    parser.add_argument("--anchor-seed-mode", choices=["oracle_clean", "kmeans_silhouette", "random"], default="oracle_clean")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run(args.dataset, args.noise_frac, args.n_draws, anchor_seed_mode=args.anchor_seed_mode, seed=args.seed)


if __name__ == "__main__":
    main()
