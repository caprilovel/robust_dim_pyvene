# Paper-ready plot for anchored_reweighting_sweep.py's output: one line
# chart per (dataset, seed_mode), x=noise frac, y=angle-to-clean, lines
# for noisy plain DiM / robust_dim(tau2) converged / robust_dim(cosine)
# converged / anchor-only (DiM on just the trusted seed set) /
# anchored_reweighting (paper's eq. 15, non-iterative).
#
# Usage:
#   python plot_anchored_reweighting_sweep.py --dataset refusal --seed-mode oracle_clean
#
# Reads results/anchored_reweighting_sweep/<dataset>_<seed_mode>.json and
# writes <out>.pdf (vector) and <out>.png (300dpi).

import argparse
import json
import os

import matplotlib.pyplot as plt

from robustness.common import RESULTS_DIR

IN_DIR = os.path.join(RESULTS_DIR, "anchored_reweighting_sweep")

SERIES_STYLE = {
    "noisy_plain_angle_deg":          {"label": "Noisy plain DiM (no correction)", "color": "#898781", "marker": "o", "linestyle": "--"},
    "robust_dim_tau2_angle_deg":      {"label": "robust_dim (tau2), iterative",    "color": "#2a78d6", "marker": "s", "linestyle": "-"},
    "robust_dim_cosine_angle_deg":    {"label": "robust_dim (cosine), iterative",  "color": "#1baf7a", "marker": "^", "linestyle": "-"},
    "anchor_only_angle_deg":          {"label": "Anchor only (DiM on seed set)",   "color": "#eda100", "marker": "D", "linestyle": "--"},
    "anchored_reweighting_angle_deg": {"label": "Anchored reweighting (eq. 15)",   "color": "#e34948", "marker": "P", "linestyle": "-"},
}
SERIES_ORDER = [
    "noisy_plain_angle_deg", "robust_dim_tau2_angle_deg", "robust_dim_cosine_angle_deg",
    "anchor_only_angle_deg", "anchored_reweighting_angle_deg",
]


def plot(dataset: str, seed_mode: str, out_path: str):
    in_path = os.path.join(IN_DIR, f"{dataset}_{seed_mode}.json")
    with open(in_path) as f:
        d = json.load(f)
    rows = d["rows"]
    fracs = [r["noise_frac"] for r in rows]

    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    for key in SERIES_ORDER:
        style = SERIES_STYLE[key]
        values = [r[key] for r in rows]
        ax.plot(fracs, values, label=style["label"], color=style["color"],
                 marker=style["marker"], linestyle=style["linestyle"],
                 markersize=6, linewidth=1.8)

    ax.set_xlabel("noise frac", fontsize=10)
    ax.set_ylabel("angle to clean direction (deg)", fontsize=10)
    ax.set_title(f"{dataset}, seed_mode = {seed_mode}", fontsize=11)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    ax.legend(fontsize=8, frameon=False)
    ax.tick_params(labelsize=9)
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

    out_path = args.out or os.path.join(
        RESULTS_DIR, "figures", f"{args.dataset}_anchored_reweighting_{args.seed_mode}"
    )
    plot(args.dataset, args.seed_mode, out_path)


if __name__ == "__main__":
    main()
