# Experiment E of the QGAR experiment plan: a fair three-way comparison
# of QGAR against the two other "break the self-referential loop"
# estimators also implemented in mean_diff.py -- growing_anchor_dim
# (anchor SET only ever grows, admission scored against the current
# anchor direction) and self_paced_dim (anchor set re-ranked from the
# WHOLE pool each round, can evict). All three were run with their OWN,
# bespoke internal stopping logic in earlier testing; this script
# levels the comparison by applying the SAME external stopping rule to
# all three: run each to its max T rounds (disabling any internal
# early-stop), then pick whichever round's direction is closest to an
# independently-drawn, disjoint QA holdout set's own plain-DiM
# direction -- i.e. QGAR's stopping rule, applied uniformly, so
# differences in outcome reflect each estimator's ITERATION MECHANICS,
# not how aggressively each one's own bespoke stopping heuristic was
# tuned.
#
# Usage:
#   python qgar_vs_other_iterative_sweep.py --dataset refusal --seed-mode oracle_clean
#
# Output: results/qgar_vs_other_iterative_sweep/<dataset>_<seed_mode>.json

import argparse
import json
import os

import torch

from robustness.common import RESULTS_DIR, angle_deg, load_model, collect_for_extraction, load_behavior_dataset
from robustness.corruptions import DATASET_FACTORIES, LAYER_BY_DATASET
from robustness.seed_sets import pick_seed_indices
from mean_diff import anchored_reweighting_dim, qgar_dim, growing_anchor_dim, self_paced_dim

OUT_DIR = os.path.join(RESULTS_DIR, "qgar_vs_other_iterative_sweep")

NOISE_TYPE_BY_DATASET = {
    "translation": "cross_lingual",
    "refusal": "label_flip",
    "sycophancy": "label_flip",
}

NOISE_FRACS = [0.10, 0.20, 0.30, 0.35, 0.40, 0.45, 0.50]
SEED_SIZE = 30
QA_SIZE = 30
T_MAX = 20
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


def _qa_select(history, qa_direction):
    """Picks whichever round in `history` (a list of unit-vector
    directions, as returned by return_history=True) is closest to
    `qa_direction` -- the same external-stopping rule qgar_dim uses
    internally, applied here uniformly to any estimator's full trace."""
    best_idx, best_angle = 0, None
    for i, mu in enumerate(history):
        a = angle_deg(mu, qa_direction)
        if best_angle is None or a < best_angle:
            best_idx, best_angle = i, a
    return history[best_idx], best_idx, best_angle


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

        anchor_pos_set, anchor_neg_set = set(pos_idx), set(neg_idx)
        qa_pos_idx, qa_neg_idx = pick_seed_indices(
            "oracle_clean", pos_noisy, neg_noisy, QA_SIZE + len(anchor_pos_set), seed=seed + 1, frac=frac,
        )
        qa_pos_idx = [i for i in qa_pos_idx if i not in anchor_pos_set][:QA_SIZE]
        qa_neg_idx = [i for i in qa_neg_idx if i not in anchor_neg_set][:QA_SIZE]
        qa_direction = torch.nn.functional.normalize(
            pos_noisy[qa_pos_idx].mean(dim=0) - neg_noisy[qa_neg_idx].mean(dim=0), dim=0
        )
        qa_quality_angle = angle_deg(qa_direction, clean_direction)

        # QGAR: its own internal QA-based stopping (patience=T_MAX disables
        # early exit so it also explores the full trace, matching the others).
        _, qgar_history = qgar_dim(
            pos_noisy, neg_noisy, pos_idx, neg_idx, qa_pos_idx, qa_neg_idx,
            T=T_MAX, shrink_step=0.1, patience=T_MAX, lam=ANCHORED_REWEIGHTING_LAM, return_history=True,
        )
        qgar_dir, qgar_round, _ = _qa_select(qgar_history, qa_direction)
        qgar_angle = angle_deg(qgar_dir, clean_direction)

        # growing_anchor_dim: disable its internal confidence-based early
        # stop (patience=None) so it runs the full T rounds too.
        # growth_per_round=5 (not 10): at growth_per_round=10, 30 + 10*20
        # = 230 > this dataset's ~208-example pool, so by ~round 18 the
        # anchor set has already absorbed the ENTIRE pool and the
        # estimator degenerates into plain DiM on the full noisy pool --
        # confirmed in an earlier run of this script, where growing_anchor
        # "won" at low noise fracs for exactly this reason (full-pool
        # plain DiM on refusal/label_flip is known from sample_size_sweep.py
        # to already be decent there), not because of anything specific
        # to its growth/admission mechanics. growth_per_round=5 keeps
        # 30 + 5*20 = 130 < 208, so growth never exhausts the pool within
        # T_MAX rounds.
        _, growing_history = growing_anchor_dim(
            pos_noisy, neg_noisy, pos_idx, neg_idx, T=T_MAX, growth_per_round=5,
            patience=None, return_history=True,
        )
        growing_dir, growing_round, _ = _qa_select(growing_history, qa_direction)
        growing_angle = angle_deg(growing_dir, clean_direction)

        # self_paced_dim: no internal early stop to disable.
        _, self_paced_history = self_paced_dim(
            pos_noisy, neg_noisy, pos_idx, neg_idx, m=len(pos_idx), T=T_MAX, return_history=True,
        )
        self_paced_dir, self_paced_round, _ = _qa_select(self_paced_history, qa_direction)
        self_paced_angle = angle_deg(self_paced_dir, clean_direction)

        row = {
            "noise_frac": frac,
            "anchor_only_angle_deg": anchor_only_angle,
            "static_eq15_angle_deg": static_angle,
            "qa_quality_angle_deg": qa_quality_angle,
            "qgar_angle_deg": qgar_angle, "qgar_qa_selected_round": qgar_round,
            "growing_anchor_angle_deg": growing_angle, "growing_anchor_qa_selected_round": growing_round,
            "self_paced_angle_deg": self_paced_angle, "self_paced_qa_selected_round": self_paced_round,
        }
        rows.append(row)
        print(
            f"frac={frac:.2f}  anchor_only={anchor_only_angle:7.2f}  static={static_angle:7.2f}  qa_quality={qa_quality_angle:7.2f}\n"
            f"    qgar={qgar_angle:7.2f}(r{qgar_round:2d})  growing_anchor={growing_angle:7.2f}(r{growing_round:2d})  "
            f"self_paced={self_paced_angle:7.2f}(r{self_paced_round:2d})"
        )

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{dataset}_{seed_mode}.json")
    with open(out_path, "w") as f:
        json.dump({
            "dataset": dataset, "noise_type": noise_type, "seed_mode": seed_mode,
            "seed_size": SEED_SIZE, "qa_size": QA_SIZE, "T_max": T_MAX,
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
