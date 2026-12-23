# Paper-ready plot for anchor_iteration_sweep.py's output: one line chart,
# x=iteration, y=angle-to-clean (deg), one line per starting point
# (no_anchor baseline vs. anchored inits from different trusted-seed-set
# strategies).
#
# Usage:
#   python plot_anchor_iteration_sweep.py --dataset refusal --noise-frac 0.2
#   python plot_anchor_iteration_sweep.py --dataset refusal --noise-frac 0.2 --score-mode cosine
#
# Reads results/anchor_iteration_sweep/<dataset>_frac<f>[_<score_mode>].json
# (score_mode suffix omitted for tau2, the default -- see
# anchor_iteration_sweep.py) and writes <out>.pdf (vector) and <out>.png
# (300dpi) to the same path.

import argparse
import json
import os

import matplotlib.pyplot as plt

from robustness.common import RESULTS_DIR

IN_DIR = os.path.join(RESULTS_DIR, "anchor_iteration_sweep")

SERIES_STYLE = {
    "no_anchor":               {"label": "No anchor (plain-DiM init)", "color": "#898781", "marker": "o", "linestyle": "--"},
    "anchor_oracle_clean":      {"label": "Anchor: oracle clean seed",  "color": "#2a78d6", "marker": "s", "linestyle": "-"},
    "anchor_kmeans_silhouette": {"label": "Anchor: KMeans+silhouette",  "color": "#1baf7a", "marker": "^", "linestyle": "-"},
    "anchor_random":            {"label": "Anchor: random seed",        "color": "#eb6834", "marker": "D", "linestyle": "-"},
}
SERIES_ORDER = ["no_anchor", "anchor_oracle_clean", "anchor_kmeans_silhouette", "anchor_random"]


def plot(dataset: str, noise_frac: float, score_mode: str, out_path: str):
    suffix = "" if score_mode == "tau2" else f"_{score_mode}"
    in_path = os.path.join(IN_DIR, f"{dataset}_frac{noise_frac:.2f}{suffix}.json")
    with open(in_path) as f:
        d = json.load(f)
    rows = d["rows"]
    iters = [r["iteration"] for r in rows]

    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    for name in SERIES_ORDER:
        if f"{name}_angle_deg" not in rows[0]:
            continue
        style = SERIES_STYLE[name]
        angles = [r[f"{name}_angle_deg"] for r in rows]
        ax.plot(iters, angles, label=style["label"], color=style["color"],
                 marker=style["marker"], linestyle=style["linestyle"],
                 markersize=5, linewidth=1.8)

    ax.set_xlabel("robust_dim iteration", fontsize=10)
    ax.set_ylabel("angle to clean direction (deg)", fontsize=10)
    ax.set_title(f"{dataset}, noise frac = {noise_frac}, score_mode = {score_mode}", fontsize=11)
    ax.set_xticks(iters)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    ax.tick_params(labelsize=9)
    ax.legend(fontsize=8.5, frameon=False)
    fig.tight_layout()

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path + ".pdf", bbox_inches="tight")
    fig.savefig(out_path + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved ->", out_path + ".pdf", "/", out_path + ".png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["translation", "refusal", "sycophancy"])
    parser.add_argument("--noise-frac", type=float, required=True)
    parser.add_argument("--score-mode", default="tau2")
    parser.add_argument("--out", default=None,
                         help="output path prefix (no extension), defaults to results/figures/<dataset>_anchor_iteration_frac<f>[_<score_mode>]")
    args = parser.parse_args()

    suffix = "" if args.score_mode == "tau2" else f"_{args.score_mode}"
    out_path = args.out or os.path.join(
        RESULTS_DIR, "figures", f"{args.dataset}_anchor_iteration_frac{args.noise_frac:.2f}{suffix}"
    )
    plot(args.dataset, args.noise_frac, args.score_mode, out_path)


if __name__ == "__main__":
    main()
