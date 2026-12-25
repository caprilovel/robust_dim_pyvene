# Paper-ready plot for qgar_sweep.py's output: one figure per
# (dataset, seed_mode), x=noise frac, y=angle-to-clean, lines for
# anchor_only / static (eq.15) / qgar, plus a secondary panel showing
# QA quality (to make visible when QGAR's result should be trusted).
#
# Usage:
#   python plot_qgar_sweep.py --dataset refusal --seed-mode oracle_clean

import argparse
import json
import os

import matplotlib.pyplot as plt

from robustness.common import RESULTS_DIR

IN_DIR = os.path.join(RESULTS_DIR, "qgar_sweep")

SERIES_STYLE = {
    "anchor_only_angle_deg":  {"label": "Anchor only (DiM on seed set)", "color": "#eda100", "marker": "D"},
    "static_eq15_angle_deg":  {"label": "Static anchored reweighting (eq. 15)", "color": "#898781", "marker": "o"},
    "qgar_angle_deg":         {"label": "QGAR (iterative + QA-stopped)", "color": "#e34948", "marker": "P"},
}
SERIES_ORDER = ["anchor_only_angle_deg", "static_eq15_angle_deg", "qgar_angle_deg"]


def plot(dataset: str, seed_mode: str, out_path: str):
    in_path = os.path.join(IN_DIR, f"{dataset}_{seed_mode}.json")
    with open(in_path) as f:
        d = json.load(f)
    rows = d["rows"]
    fracs = [r["noise_frac"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 6.2), height_ratios=[3, 1.3], sharex=True)

    for key in SERIES_ORDER:
        style = SERIES_STYLE[key]
        values = [r[key] for r in rows]
        ax1.plot(fracs, values, label=style["label"], color=style["color"],
                  marker=style["marker"], markersize=6, linewidth=1.8)

    ax1.set_ylabel("angle to clean direction (deg)", fontsize=10)
    ax1.set_title(f"{dataset}, anchor seed_mode = {seed_mode}", fontsize=11)
    ax1.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    ax1.legend(fontsize=8.5, frameon=False)
    ax1.tick_params(labelsize=9)

    qa_quality = [r["qa_quality_angle_deg"] for r in rows]
    ax2.bar(fracs, qa_quality, width=0.025, color="#2a78d6", alpha=0.7)
    ax2.set_ylabel("QA set\nquality (deg)", fontsize=8.5)
    ax2.set_xlabel("noise frac", fontsize=10)
    ax2.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    ax2.tick_params(labelsize=9)
    ax2.axhline(70, color="#e34948", linewidth=1, linestyle=":", alpha=0.7)
    ax2.text(fracs[0], 72, "~70deg: QGAR reliability drops past here (see mean_diff.py)",
              fontsize=6.5, color="#e34948", va="bottom")

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path + ".pdf", bbox_inches="tight")
    fig.savefig(out_path + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved ->", out_path + ".pdf", "/", out_path + ".png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["translation", "refusal", "sycophancy"])
    parser.add_argument("--seed-mode", required=True, choices=["oracle_clean", "kmeans_silhouette", "random"])
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    out_path = args.out or os.path.join(RESULTS_DIR, "figures", f"{args.dataset}_qgar_sweep_{args.seed_mode}")
    plot(args.dataset, args.seed_mode, out_path)


if __name__ == "__main__":
    main()
