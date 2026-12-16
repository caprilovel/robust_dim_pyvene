# Generates figures for the translation/cross_lingual supplementary scenario
# in /home/zhu.3723/code/code/ACL-2027-Efficient-Robust-DIM/sec/exp.tex (the
# "Anchor-set cleanliness on an out-of-scope scenario" paragraph), from this
# repo's saved results -- does not touch any GPU/model, just plots
# already-collected data from results/*.json and results/translation_steering_eval.csv.
#
# Run with: python make_paper_figures.py
# Writes PDFs directly into the paper repo's figs/ directory.

import csv
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "results")
PAPER_FIGS_DIR = "/home/zhu.3723/code/code/ACL-2027-Efficient-Robust-DIM/figs"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
})

CLEAN_COLOR = "#2a78d6"
CORRUPT_COLOR = "#e34948"


def fig_angle_comparison():
    ci = json.load(open(os.path.join(RESULTS_DIR, "anchored_shrinkage_seed_diagnostic_ci.json")))
    sweep = json.load(open(os.path.join(RESULTS_DIR, "anchored_shrinkage_seed_size_sweep.json")))
    nc_30 = next(r for r in sweep["rows"] if r.get("mode") == "nearest_centroid" and r.get("size") == 30)

    plain_angle = ci["plain_angle"]
    rows = [
        ("plain DiM", plain_angle, None, None),
        ("tau2", 59.38, None, None),
        ("cosine", 26.62, None, None),
        ("Lee--Valiant", 19.30, None, None),
        ("anchor: random", ci["random_seed"]["mean"], ci["random_seed"]["ci_lo"], ci["random_seed"]["ci_hi"]),
        ("anchor: nearest-median", nc_30["angle"], None, None),
        ("anchor: oracle-clean", ci["clean_seed"]["mean"], ci["clean_seed"]["ci_lo"], ci["clean_seed"]["ci_hi"]),
    ]
    rows.sort(key=lambda r: r[1])

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ys = list(range(len(rows)))[::-1]
    for y, (label, mean, lo, hi) in zip(ys, rows):
        color = "#4a3aa7" if "anchor" in label else "#52514e"
        if lo is not None:
            ax.plot([lo, hi], [y, y], color=color, linewidth=3, solid_capstyle="round", zorder=2)
        ax.plot([mean], [y], marker="o", markersize=6, color=color, zorder=3,
                 markeredgecolor="white", markeredgewidth=0.8)

    ax.axvline(plain_angle, color=CLEAN_COLOR, linewidth=1.2, linestyle="--", zorder=1)
    ax.text(plain_angle, len(rows) - 0.3, "plain DiM", color=CLEAN_COLOR, fontsize=7.5,
            ha="center", va="bottom")

    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel(r"angular error to clean direction ($^\circ$, $\downarrow$)")
    ax.set_xlim(0, 65)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#e1e0d9", linewidth=0.6, zorder=0)
    fig.tight_layout()

    out_path = os.path.join(PAPER_FIGS_DIR, "translation_anchor_angle_comparison.pdf")
    fig.savefig(out_path)
    print(f"wrote {out_path}")


def fig_steering_quality():
    """All eight directions actually steered (clean, plain, tau2, cosine,
    Lee--Valiant, and all three anchor seed-selection variants). The three
    anchor lines are the point of this figure: their angular error
    (Figure~\\ref{fig:translation-anchor-angle}, Table~\\ref{tab:anchor-seed-mode})
    predicted a large quality spread between them, and this confirms it
    shows up in actual generation, not just in the angle proxy."""
    csv_path = os.path.join(RESULTS_DIR, "translation_steering_eval.csv")
    rows = list(csv.DictReader(open(csv_path)))

    groups = defaultdict(list)
    for r in rows:
        groups[(r["direction_key"], float(r["alpha"]))].append(r)

    method_order = [
        "clean", "plain_noisy", "tau2_noisy", "cosine_noisy", "coord_mom_noisy",
        "anchored_random", "anchored_nearest_median", "anchored_oracle_clean",
    ]
    method_labels = {
        "clean": "clean", "plain_noisy": "plain", "tau2_noisy": "tau2",
        "cosine_noisy": "cosine", "coord_mom_noisy": "Lee--Valiant",
        "anchored_random": "anchor: random", "anchored_nearest_median": "anchor: nearest-median",
        "anchored_oracle_clean": "anchor: oracle-clean",
    }
    method_colors = {
        "clean": "#2a78d6", "plain_noisy": "#898781", "tau2_noisy": "#e34948",
        "cosine_noisy": "#898781", "coord_mom_noisy": "#898781",
        "anchored_random": "#eb6834", "anchored_nearest_median": "#9085e9", "anchored_oracle_clean": "#008300",
    }
    method_styles = {
        "clean": "-", "plain_noisy": "--", "tau2_noisy": "--", "cosine_noisy": ":", "coord_mom_noisy": "-.",
        "anchored_random": "-", "anchored_nearest_median": "-", "anchored_oracle_clean": "-",
    }
    alphas = sorted(set(float(r["alpha"]) for r in rows))

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9))

    ax = axes[0]
    all_series = {}
    for key in method_order:
        ys = [sum(rr["is_target_lang"] == "True" for rr in groups[(key, a)]) / len(groups[(key, a)]) * 100
              for a in alphas]
        all_series[key] = ys
        lw = 2.0 if key.startswith("anchored") else 1.1
        ax.plot(alphas, ys, marker="o", markersize=4, label=method_labels[key],
                 color=method_colors[key], linestyle=method_styles[key], linewidth=lw)
    ax.set_xlabel(r"steering coefficient $\alpha$")
    ax.set_ylabel("language adherence (\\%)")
    ax.set_ylim(-5, 105)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.6, zorder=0)

    # Inset zooming into alpha in [6,9], y in [83,101] -- six of the eight
    # directions crowd into this narrow band and are hard to tell apart at
    # full scale; only anchor:random (flat at 0) falls outside it.
    from mpl_toolkits.axes_grid1.inset_locator import mark_inset
    axins = ax.inset_axes([0.42, 0.06, 0.55, 0.5])
    zoom_alphas = [a for a in alphas if a >= 5.5]
    for key in method_order:
        if key == "anchored_random":
            continue
        ys = [all_series[key][alphas.index(a)] for a in zoom_alphas]
        lw = 2.2 if key.startswith("anchored") else 1.3
        axins.plot(zoom_alphas, ys, marker="o", markersize=3.5,
                    color=method_colors[key], linestyle=method_styles[key], linewidth=lw)
    axins.set_xlim(5.5, 9.5)
    axins.set_ylim(83, 101)
    axins.set_xticks([6, 8, 9])
    axins.tick_params(labelsize=6.5)
    axins.grid(axis="y", color="#e1e0d9", linewidth=0.5, zorder=0)
    for spine in axins.spines.values():
        spine.set_edgecolor("#898781")
        spine.set_linewidth(0.7)
    mark_inset(ax, axins, loc1=2, loc2=3, fc="none", ec="#898781", linewidth=0.6)

    ax = axes[1]
    for key in method_order:
        ys = [sum(float(rr["comet"]) for rr in groups[(key, a)]) / len(groups[(key, a)]) for a in alphas]
        lw = 2.0 if key.startswith("anchored") else 1.1
        ax.plot(alphas, ys, marker="o", markersize=4, label=method_labels[key],
                 color=method_colors[key], linestyle=method_styles[key], linewidth=lw)
    ax.set_xlabel(r"steering coefficient $\alpha$")
    ax.set_ylabel("mean COMET-QE")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.6, zorder=0)
    ax.legend(loc="lower left", frameon=False, ncol=1, fontsize=6)

    fig.tight_layout()
    out_path = os.path.join(PAPER_FIGS_DIR, "translation_steering_quality.pdf")
    fig.savefig(out_path)
    print(f"wrote {out_path}")


def _plot_one_projection_panel(ax, proj, is_corrupt, bins, title):
    clean_vals = [p for p, c in zip(proj, is_corrupt) if not c]
    corrupt_vals = [p for p, c in zip(proj, is_corrupt) if c]
    ax.hist(clean_vals, bins=bins, color=CLEAN_COLOR, alpha=0.75, label="clean", edgecolor="white", linewidth=0.3)
    ax.hist(corrupt_vals, bins=bins, color=CORRUPT_COLOR, alpha=0.75, label="corrupted", edgecolor="white", linewidth=0.3)
    ax.set_title(title, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_yticks([])


def fig_projection_distributions():
    """Shows, for each of the three noise types this repo studies on the
    translation task, how the TRUE clean vs. corrupted samples are actually
    distributed along the plain-DiM projection axis -- the geometric fact
    behind every diagnostic in this section (tau2's blindness to
    along-mu displacement, the nearest-median anchor heuristic, etc.):
    corruption's anomaly is a shift along this one axis, with substantial
    overlap rather than a clean separation, and the overlap's shape differs
    sharply by corruption type.
    """
    d = json.load(open(os.path.join(RESULTS_DIR, "translation_projection_distribution.json")))
    noise_types = ["label_flip", "cross_lingual", "gibberish"]
    titles = {
        "label_flip": "label flip\n(same-domain, mislabeled)",
        "cross_lingual": "cross-lingual outlier\n(3rd-language sentences)",
        "gibberish": "gibberish\n(random token ids)",
    }

    fig, axes = plt.subplots(2, 3, figsize=(6.8, 4.0), sharex=False)

    for col, noise_type in enumerate(noise_types):
        scenario = d[noise_type]
        all_vals = scenario["pos_proj"] + scenario["neg_proj"]
        bins = np.linspace(min(all_vals), max(all_vals), 40)

        _plot_one_projection_panel(axes[0, col], scenario["pos_proj"], scenario["pos_is_corrupt"], bins,
                                     f"{titles[noise_type]}\n(pos class)")
        _plot_one_projection_panel(axes[1, col], scenario["neg_proj"], scenario["neg_is_corrupt"], bins,
                                     "(neg class)")

    axes[0, 0].set_ylabel("count (pos)")
    axes[1, 0].set_ylabel("count (neg)")
    for col in range(3):
        axes[1, col].set_xlabel(r"projection onto plain-DiM axis")
    axes[0, -1].legend(loc="upper right", frameon=False, fontsize=7)

    fig.tight_layout()
    out_path = os.path.join(PAPER_FIGS_DIR, "translation_projection_distributions.pdf")
    fig.savefig(out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    os.makedirs(PAPER_FIGS_DIR, exist_ok=True)
    fig_angle_comparison()
    fig_steering_quality()
    fig_projection_distributions()
