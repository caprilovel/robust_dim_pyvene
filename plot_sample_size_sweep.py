# Paper-ready plot for the sample-size sweep (sample_size_sweep.py's output):
# for one dataset, one combined figure with 4 subplots (one per noise
# fraction) AND four separate standalone figures (one per noise fraction),
# each showing all 4 estimators' angle-to-clean vs. sample size n.
#
# Usage:
#   python plot_sample_size_sweep.py --dataset refusal
#   python plot_sample_size_sweep.py --dataset translation --out results/figures/translation_sweep
#   python plot_sample_size_sweep.py --dataset refusal --no-combined   # only the 4 separate figures
#
# Reads results/sample_size_sweep/<dataset>_frac<f>.json (produced by
# sample_size_sweep.py) and writes:
#   <out>.pdf / <out>.png              -- combined 1x4 figure
#   <out>_frac<f>.pdf / <out>_frac<f>.png  -- one standalone figure per noise fraction

import argparse
import json
import os

import matplotlib.pyplot as plt

from robustness.common import RESULTS_DIR

SWEEP_RESULTS_DIR = os.path.join(RESULTS_DIR, "sample_size_sweep")
NOISE_FRACS = [0.1, 0.2, 0.3, 0.4]

ESTIMATOR_STYLE = {
    "plain":     {"label": "Plain mean-diff", "color": "#2a78d6", "marker": "o"},
    "tau2":      {"label": "robust_dim (tau2)", "color": "#eb6834", "marker": "s"},
    "cosine":    {"label": "robust_dim (cosine)", "color": "#1baf7a", "marker": "^"},
    "coord_mom": {"label": "Coord. median-of-means", "color": "#eda100", "marker": "D"},
}
ESTIMATOR_ORDER = ["plain", "tau2", "cosine", "coord_mom"]


def _load_rows(dataset: str, frac: float):
    in_path = os.path.join(SWEEP_RESULTS_DIR, f"{dataset}_frac{frac:.1f}.json")
    with open(in_path) as f:
        return json.load(f)["rows"]


def _plot_one_frac(ax, dataset: str, frac: float, title_fontsize=10):
    rows = _load_rows(dataset, frac)
    ns = [r["n"] for r in rows]
    for name in ESTIMATOR_ORDER:
        style = ESTIMATOR_STYLE[name]
        angles = [r[f"{name}_angle_deg"] for r in rows]
        ax.plot(ns, angles, label=style["label"], color=style["color"],
                 marker=style["marker"], markersize=4, linewidth=1.6)
    ax.set_xscale("log")
    ax.set_title(f"noise frac = {frac}", fontsize=title_fontsize)
    ax.set_xlabel("sample size $n$", fontsize=9)
    ax.grid(True, which="both", linestyle="--", linewidth=0.4, alpha=0.5)
    ax.tick_params(labelsize=8)


def plot_combined(dataset: str, out_path: str):
    """One figure, 1x4 subplots (one per noise fraction)."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2), sharey=False)
    for ax, frac in zip(axes, NOISE_FRACS):
        _plot_one_frac(ax, dataset, frac)

    axes[0].set_ylabel("angle to clean direction (deg)", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=9,
               bbox_to_anchor=(0.5, 1.08), frameon=False)
    fig.suptitle(f"{dataset}: angle-to-clean vs. sample size", fontsize=11, y=1.16)
    fig.tight_layout()

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path + ".pdf", bbox_inches="tight")
    fig.savefig(out_path + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved ->", out_path + ".pdf", "/", out_path + ".png")


def plot_separate(dataset: str, out_path: str):
    """Four standalone figures, one per noise fraction."""
    for frac in NOISE_FRACS:
        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        _plot_one_frac(ax, dataset, frac, title_fontsize=11)
        ax.set_ylabel("angle to clean direction (deg)", fontsize=9)
        ax.legend(fontsize=7.5, frameon=False)
        fig.tight_layout()

        frac_path = f"{out_path}_frac{frac:.1f}"
        os.makedirs(os.path.dirname(frac_path) or ".", exist_ok=True)
        fig.savefig(frac_path + ".pdf", bbox_inches="tight")
        fig.savefig(frac_path + ".png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("saved ->", frac_path + ".pdf", "/", frac_path + ".png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["translation", "refusal", "sycophancy"])
    parser.add_argument("--out", default=None,
                         help="output path prefix (no extension), defaults to results/figures/<dataset>_sample_size_sweep")
    parser.add_argument("--no-combined", action="store_true", help="skip the combined 1x4 figure")
    parser.add_argument("--no-separate", action="store_true", help="skip the 4 standalone per-frac figures")
    args = parser.parse_args()

    out_path = args.out or os.path.join(RESULTS_DIR, "figures", f"{args.dataset}_sample_size_sweep")
    if not args.no_combined:
        plot_combined(args.dataset, out_path)
    if not args.no_separate:
        plot_separate(args.dataset, out_path)


if __name__ == "__main__":
    main()
