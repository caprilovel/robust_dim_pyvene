# Plots results/distribution_methods_frac_sweep.json (produced by
# robustness_test.py, run per-noise-type in parallel and merged with
# test/merge_distribution_methods_sweep.py): angle to
# clean vs. corruption fraction, one subplot per noise type
# (label_flip/cross_lingual/gibberish), one line per method (plain +
# whitened_em/spherical_mom/huber/tukey/spectral_filter).

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "results")
IN_PATH = os.path.join(RESULTS_DIR, "distribution_methods_frac_sweep.json")
OUT_PATH = os.path.join(RESULTS_DIR, "distribution_methods_frac_sweep.png")

NOISE_TYPES = ["label_flip", "cross_lingual", "gibberish"]
METHODS = ["plain", "whitened_em", "spherical_mom", "huber", "tukey", "spectral_filter"]
LABELS = {
    "plain": "plain DiM", "whitened_em": "whitened EM (A)", "spherical_mom": "spherical MoM (C)",
    "huber": "Huber", "tukey": "Tukey", "spectral_filter": "spectral filter (B)",
}
COLORS = {
    "plain": "#52514e", "whitened_em": "#e34948", "spherical_mom": "#008300",
    "huber": "#2a78d6", "tukey": "#4a3aa7", "spectral_filter": "#eb6834",
}
STYLES = {
    "plain": "--", "whitened_em": "-", "spherical_mom": "-",
    "huber": "-", "tukey": "-", "spectral_filter": "-",
}


def main():
    d = json.load(open(IN_PATH))
    rows = d["rows"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=False)

    for ax, noise_type in zip(axes, NOISE_TYPES):
        subset = sorted([r for r in rows if r["noise_type"] == noise_type], key=lambda r: r["frac"])
        fracs = [r["frac"] for r in subset]
        for method in METHODS:
            ys = [r[method] for r in subset]
            lw = 1.2 if method == "plain" else 2.0
            ax.plot(fracs, ys, marker="o", markersize=4, label=LABELS[method],
                     color=COLORS[method], linestyle=STYLES[method], linewidth=lw)
        ax.set_title(noise_type)
        ax.set_xlabel("corruption fraction")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#e1e0d9", linewidth=0.6, zorder=0)

    axes[0].set_ylabel("angle to clean direction (deg)")
    axes[-1].legend(loc="upper left", frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=150)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
