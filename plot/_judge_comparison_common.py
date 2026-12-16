# Shared plotting logic for the per-behavior LLM-judge comparison plots
# (plot_refusal_judge_comparison.py, plot_sycophancy_judge_comparison.py) --
# both read six steering-method *_judged.json files (judge_steering.py
# output) and plot a 1-5 continuous judge score (±1 SEM, n per point) next
# to an output-coherence-rate panel.

import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHOD_ORDER = ["plain_noisy", "oracle_clean", "cosine", "tau2", "median_of_means", "anchored_shrinkage"]
METHOD_LABELS = {
    "plain_noisy": "plain (noisy)",
    "oracle_clean": "oracle clean",
    "cosine": "cosine",
    "tau2": "tau2",
    "median_of_means": "Lee–Valiant (coord. MoM)",
    "anchored_shrinkage": "anchored shrinkage",
}
METHOD_COLORS = {
    "plain_noisy": "#898781",
    "oracle_clean": "#2a78d6",
    "cosine": "#9085e9",
    "tau2": "#e34948",
    "median_of_means": "#eb6834",
    "anchored_shrinkage": "#008300",
}
METHOD_STYLES = {
    "plain_noisy": "--",
    "oracle_clean": "-",
    "cosine": ":",
    "tau2": "--",
    "median_of_means": "-.",
    "anchored_shrinkage": "-",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
})


def load_raw_scores(results_dir, score_key):
    """Returns {method: {strength: {"score": [...], "coherent": [...]}}} by
    reading every individual judged example, not just the pre-aggregated
    summary -- needed to compute a standard error per (method, strength)
    point so the comparison plot can show whether the (very small) gaps
    between methods are distinguishable from sampling noise at n=50."""
    data = {}
    for m in METHOD_ORDER:
        path = os.path.join(results_dir, f"{m}_judged.json")
        with open(path) as f:
            d = json.load(f)
        by_strength = defaultdict(lambda: {"score": [], "coherent": []})
        for entry in d["prompts"]:
            for r in entry["results"]:
                by_strength[r["strength"]]["score"].append(r["judge"][score_key])
                by_strength[r["strength"]]["coherent"].append(int(r["judge"]["is_coherent"]))
        data[m] = by_strength
    return data


def plot_judge_comparison(results_dir, out_path, score_key, score_label, suptitle):
    data = load_raw_scores(results_dir, score_key)
    strengths = sorted(data[METHOD_ORDER[0]].keys())

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))

    ax = axes[0]
    all_means = []
    for m in METHOD_ORDER:
        scores_by_s = data[m]
        means = [np.mean(scores_by_s[s]["score"]) for s in strengths]
        ns = [len(scores_by_s[s]["score"]) for s in strengths]
        sems = [np.std(scores_by_s[s]["score"], ddof=1) / np.sqrt(n) for s, n in zip(strengths, ns)]
        all_means.extend(means)
        ax.errorbar(strengths, means, yerr=sems, marker="o", markersize=3.5, label=METHOD_LABELS[m],
                     color=METHOD_COLORS[m], linestyle=METHOD_STYLES[m], linewidth=1.4,
                     capsize=2, elinewidth=0.8)
    n_per_point = len(data[METHOD_ORDER[0]][strengths[0]]["score"])
    ax.set_title(f"mean {score_label} (±1 SEM, n={n_per_point})")
    ax.set_xlabel(r"steering strength $\alpha$")
    ax.set_ylabel(f"{score_label} (1-5)")
    pad = 0.15
    ax.set_ylim(min(all_means) - pad, max(all_means) + pad)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.6, zorder=0)
    ax.legend(loc="best", frameon=True, framealpha=0.9, edgecolor="none", fontsize=6.5, ncol=2)

    ax = axes[1]
    for m in METHOD_ORDER:
        scores_by_s = data[m]
        ys = [np.mean(scores_by_s[s]["coherent"]) * 100 for s in strengths]
        ax.plot(strengths, ys, marker="o", markersize=3.5, label=METHOD_LABELS[m],
                 color=METHOD_COLORS[m], linestyle=METHOD_STYLES[m], linewidth=1.4)
    ax.set_title("output coherence rate")
    ax.set_xlabel(r"steering strength $\alpha$")
    ax.set_ylabel("coherent rate (%)")
    ax.set_ylim(-5, 105)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.6, zorder=0)

    fig.suptitle(suptitle, fontsize=9.5)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(out_path, dpi=200)
    print(f"wrote {out_path}")
