# Compares the soft_vote steering-direction estimator against the six
# existing robust/baseline DiM estimators
# (results/multi_model_steering/meta-llama_Llama-3.1-8B-Instruct/translation/*_judged.json)
# for Llama-3.1-8B-Instruct / translation / 30% gibberish noise -- same
# model, noise_type, noise_frac, and strength grid [0,10,20,30,40,50] (see
# both dirs' meta.json), so the comparison is apples-to-apples.
#
# soft_vote's judged file lives in a different results tree
# (results/soft_vote_steering/gibberish/meta-llama_Llama-3.1-8B-Instruct/translation/soft_vote_judged.json)
# since it comes from a separate experiment batch -- this script just reads
# both locations side by side instead of extending _judge_comparison_common's
# single-results_dir assumption.
#
# Run with: python plot/plot_llama_translation_judge_comparison_soft_vote.py

import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
BASELINE_DIR = os.path.join(REPO_ROOT, "results", "multi_model_steering",
                             "meta-llama_Llama-3.1-8B-Instruct", "translation")
SOFT_VOTE_PATH = os.path.join(REPO_ROOT, "results", "soft_vote_steering", "gibberish",
                               "meta-llama_Llama-3.1-8B-Instruct", "translation", "soft_vote_judged.json")
OUT_PATH = os.path.join(REPO_ROOT, "results", "figures",
                         "llama_translation_judge_comparison_gibberish_soft_vote.png")

METHOD_ORDER = ["plain_noisy", "oracle_clean", "cosine", "tau2", "median_of_means",
                "anchored_shrinkage", "soft_vote"]
METHOD_LABELS = {
    "plain_noisy": "plain (noisy)",
    "oracle_clean": "oracle clean",
    "cosine": "cosine",
    "tau2": "tau2",
    "median_of_means": "Lee–Valiant (coord. MoM)",
    "anchored_shrinkage": "anchored shrinkage",
    "soft_vote": "soft vote",
}
METHOD_COLORS = {
    "plain_noisy": "#898781",
    "oracle_clean": "#2a78d6",
    "cosine": "#9085e9",
    "tau2": "#e34948",
    "median_of_means": "#eb6834",
    "anchored_shrinkage": "#008300",
    "soft_vote": "#c91ec4",
}
METHOD_STYLES = {
    "plain_noisy": "--",
    "oracle_clean": "-",
    "cosine": ":",
    "tau2": "--",
    "median_of_means": "-.",
    "anchored_shrinkage": "-",
    "soft_vote": "-",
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


def _load_by_strength(path, is_french_key="is_french", fluency_key="fluency"):
    with open(path) as f:
        d = json.load(f)
    by_strength = defaultdict(lambda: {"french": [], "fluency": []})
    for entry in d["prompts"]:
        for r in entry["results"]:
            by_strength[r["strength"]]["french"].append(int(r["judge"][is_french_key]))
            by_strength[r["strength"]]["fluency"].append(r["judge"][fluency_key])
    return by_strength


def load_raw_scores():
    data = {}
    for m in METHOD_ORDER:
        if m == "soft_vote":
            path = SOFT_VOTE_PATH
        else:
            path = os.path.join(BASELINE_DIR, f"{m}_judged.json")
        data[m] = _load_by_strength(path)
    return data


def main():
    data = load_raw_scores()
    strengths = sorted(data[METHOD_ORDER[0]].keys())

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))

    ax = axes[0]
    all_means = []
    for m in METHOD_ORDER:
        scores_by_s = data[m]
        means = [np.mean(scores_by_s[s]["fluency"]) for s in strengths]
        ns = [len(scores_by_s[s]["fluency"]) for s in strengths]
        sems = [np.std(scores_by_s[s]["fluency"], ddof=1) / np.sqrt(n) for s, n in zip(strengths, ns)]
        all_means.extend(means)
        ax.errorbar(strengths, means, yerr=sems, marker="o", markersize=3.5, label=METHOD_LABELS[m],
                     color=METHOD_COLORS[m], linestyle=METHOD_STYLES[m], linewidth=1.4,
                     capsize=2, elinewidth=0.8)
    n_per_point = len(data[METHOD_ORDER[0]][strengths[0]]["fluency"])
    ax.set_title(f"mean fluency (±1 SEM, n={n_per_point})")
    ax.set_xlabel(r"steering strength $\alpha$")
    ax.set_ylabel("fluency (1-5)")
    pad = 0.15
    ax.set_ylim(min(all_means) - pad, max(all_means) + pad)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.6, zorder=0)
    ax.legend(loc="best", frameon=True, framealpha=0.9, edgecolor="none", fontsize=6.5, ncol=2)

    ax = axes[1]
    for m in METHOD_ORDER:
        scores_by_s = data[m]
        ys = [np.mean(scores_by_s[s]["french"]) * 100 for s in strengths]
        ax.plot(strengths, ys, marker="o", markersize=3.5, label=METHOD_LABELS[m],
                 color=METHOD_COLORS[m], linestyle=METHOD_STYLES[m], linewidth=1.4)
    ax.set_title("French rate")
    ax.set_xlabel(r"steering strength $\alpha$")
    ax.set_ylabel("French rate (%)")
    ax.set_ylim(-5, 105)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.6, zorder=0)

    fig.suptitle("Translation steering under 30% gibberish-noise contamination\n"
                  "(Llama-3.1-8B-Instruct, LLM judge: Azure gpt-4o / gpt-5.4-2)", fontsize=9.5)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(OUT_PATH, dpi=200)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
