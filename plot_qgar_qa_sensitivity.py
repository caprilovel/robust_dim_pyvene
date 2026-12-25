# Plot for qgar_qa_sensitivity_sweep.py's output (experiment B): scatter
# of QA set quality (x) vs. QGAR's resulting angle-to-clean (y), with
# horizontal reference lines for anchor_only and static eq.15 -- shows
# whether/where a sharp reliability threshold exists in QA quality.
#
# Usage:
#   python plot_qgar_qa_sensitivity.py --dataset refusal --noise-frac 0.40

import argparse
import json
import os

import matplotlib.pyplot as plt

from robustness.common import RESULTS_DIR

IN_DIR = os.path.join(RESULTS_DIR, "qgar_qa_sensitivity_sweep")


def plot(dataset: str, noise_frac: float, out_path: str):
    in_path = os.path.join(IN_DIR, f"{dataset}_frac{noise_frac:.2f}.json")
    with open(in_path) as f:
        d = json.load(f)
    rows = d["rows"]

    qa_quality = [r["qa_quality_angle_deg"] for r in rows]
    qgar_angle = [r["qgar_angle_deg"] for r in rows]
    colors = ["#1baf7a" if r["beats_static"] else "#e34948" for r in rows]

    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.scatter(qa_quality, qgar_angle, c=colors, s=55, zorder=3, edgecolors="white", linewidths=0.6)

    ax.axhline(d["anchor_only_angle_deg"], color="#eda100", linestyle="--", linewidth=1.5,
               label=f"anchor_only ({d['anchor_only_angle_deg']:.1f}°)")
    ax.axhline(d["static_eq15_angle_deg"], color="#898781", linestyle="--", linewidth=1.5,
               label=f"static eq.15 ({d['static_eq15_angle_deg']:.1f}°)")

    ax.set_xlabel("QA holdout set's own angle to clean direction (deg)", fontsize=10)
    ax.set_ylabel("QGAR result: angle to clean direction (deg)", fontsize=10)
    ax.set_title(f"{dataset}, frac={noise_frac} -- QGAR outcome vs. QA set quality\n"
                 f"({d['n_draws']} independent oracle_clean QA draws, fixed anchor)", fontsize=10)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    ax.tick_params(labelsize=9)

    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#1baf7a', markersize=8, label='QGAR beats static eq.15'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#e34948', markersize=8, label='QGAR does not beat static'),
        Line2D([0], [0], color='#eda100', linestyle='--', label=f"anchor_only ({d['anchor_only_angle_deg']:.1f}°)"),
        Line2D([0], [0], color='#898781', linestyle='--', label=f"static eq.15 ({d['static_eq15_angle_deg']:.1f}°)"),
    ]
    ax.legend(handles=legend_elems, fontsize=8, frameon=False, loc="upper left")

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path + ".pdf", bbox_inches="tight")
    fig.savefig(out_path + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved ->", out_path + ".pdf", "/", out_path + ".png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--noise-frac", type=float, required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out_path = args.out or os.path.join(RESULTS_DIR, "figures", f"{args.dataset}_qgar_qa_sensitivity_frac{args.noise_frac:.2f}")
    plot(args.dataset, args.noise_frac, out_path)


if __name__ == "__main__":
    main()
