# Plots the LLM-judge (Azure gpt-5.4-2, see judge_steering.py) french-rate
# and mean-fluency vs. steering strength for all six translation-direction
# estimators in results/steering_gibberish/translation/*_judged.json (30%
# gibberish noise, mistralai/Mistral-7B-v0.1 layer 18). Uses the
# translation rubric's own schema (is_french bool, fluency 1-5) -- distinct
# from refusal/sycophancy's (score, is_coherent) schema, so this does not
# reuse _judge_comparison_common.py's loader/plotter, only its color/label
# constants. Exploratory comparison plot, not a paper figure -- writes into
# results/, not the paper repo's figs/.
#
# Run with: python plot/plot_translation_judge_comparison.py

import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _judge_comparison_common import METHOD_ORDER, METHOD_LABELS, METHOD_COLORS, METHOD_STYLES

METHOD_MARKERS = {
    "plain_noisy": "s",
    "oracle_clean": "o",
    "cosine": "^",
    "tau2": "D",
    "median_of_means": "v",
    "anchored_shrinkage": "o",
}
# Drawn last = on top -- several methods land on nearly identical French-rate
# curves (plain/oracle_clean/cosine/median_of_means all jump 0%->100% at the
# same strength) so whichever is drawn last visually hides the rest; putting
# plain_noisy last (and giving it a bigger, distinct square marker) keeps it
# from disappearing under the others.
PLOT_ORDER = ["oracle_clean", "cosine", "median_of_means", "tau2", "anchored_shrinkage", "plain_noisy"]

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results", "steering_gibberish", "translation")
OUT_PATH = os.path.join(REPO_ROOT, "results", "translation_judge_comparison_gibberish.png")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
})


def load_raw_scores():
    """Returns {method: {strength: {"is_french": [...], "fluency": [...]}}}
    by reading every individual judged example, not just the pre-aggregated
    summary -- needed to compute a standard error per (method, strength)
    point."""
    data = {}
    for m in METHOD_ORDER:
        path = os.path.join(RESULTS_DIR, f"{m}_judged.json")
        with open(path) as f:
            d = json.load(f)
        by_strength = defaultdict(lambda: {"is_french": [], "fluency": []})
        for entry in d["prompts"]:
            for r in entry["results"]:
                by_strength[r["strength"]]["is_french"].append(int(r["judge"]["is_french"]))
                by_strength[r["strength"]]["fluency"].append(r["judge"]["fluency"])
        data[m] = by_strength
    return data


def main():
    data = load_raw_scores()
    strengths = sorted(data[METHOD_ORDER[0]].keys())
    n_per_point = len(data[METHOD_ORDER[0]][strengths[0]]["is_french"])

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))

    ax = axes[0]
    for m in PLOT_ORDER:
        scores_by_s = data[m]
        ys = [np.mean(scores_by_s[s]["is_french"]) * 100 for s in strengths]
        is_plain = m == "plain_noisy"
        ax.plot(strengths, ys, marker=METHOD_MARKERS[m], markersize=6 if is_plain else 3.5,
                 label=METHOD_LABELS[m], color=METHOD_COLORS[m], linestyle=METHOD_STYLES[m],
                 linewidth=2.2 if is_plain else 1.4, markerfacecolor="none" if is_plain else None,
                 markeredgewidth=1.6 if is_plain else 1.0, zorder=5 if is_plain else 3)
    ax.set_title("French rate")
    ax.set_xlabel(r"steering strength $\alpha$")
    ax.set_ylabel("French rate (%)")
    ax.set_ylim(-5, 105)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.6, zorder=0)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(METHOD_LABELS[m]) for m in METHOD_ORDER]
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="best", frameon=True, framealpha=0.9, edgecolor="none", fontsize=6.5, ncol=2)

    ax = axes[1]
    all_means = []
    for m in PLOT_ORDER:
        scores_by_s = data[m]
        means = [np.mean(scores_by_s[s]["fluency"]) for s in strengths]
        ns = [len(scores_by_s[s]["fluency"]) for s in strengths]
        sems = [np.std(scores_by_s[s]["fluency"], ddof=1) / np.sqrt(n) for s, n in zip(strengths, ns)]
        all_means.extend(means)
        is_plain = m == "plain_noisy"
        ax.errorbar(strengths, means, yerr=sems, marker=METHOD_MARKERS[m], markersize=6 if is_plain else 3.5,
                     label=METHOD_LABELS[m], color=METHOD_COLORS[m], linestyle=METHOD_STYLES[m],
                     linewidth=2.2 if is_plain else 1.4, capsize=2, elinewidth=0.8,
                     markerfacecolor="none" if is_plain else None, markeredgewidth=1.6 if is_plain else 1.0,
                     zorder=5 if is_plain else 3)
    ax.set_title(f"mean fluency (±1 SEM, n={n_per_point})")
    ax.set_xlabel(r"steering strength $\alpha$")
    ax.set_ylabel("fluency (1-5)")
    pad = 0.15
    ax.set_ylim(min(all_means) - pad, max(all_means) + pad)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.6, zorder=0)

    fig.suptitle("Translation steering under 30% gibberish-noise contamination\n"
                  "(LLM judge: Azure gpt-5.4-2)", fontsize=9.5)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(OUT_PATH, dpi=200)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
