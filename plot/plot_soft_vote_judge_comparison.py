# Plots the LLM-judge (Azure gpt-4o / gpt-5.4-2, see judge_steering.py)
# scores for the soft_vote steering-direction estimator across the 3
# models x 2 noise types (crossdomain, gibberish) in
# results/soft_vote_steering/{crossdomain,gibberish}/<model>/<behavior>/soft_vote_judged.json.
#
# One figure per behavior (refusal, sycophancy, translation): left panel is
# the behavior's 1-5 judge score (or french_rate for translation) vs.
# steering strength, right panel is output-coherence rate (or fluency for
# translation) -- one line per (model, noise_type) combination, so 6 lines
# per figure. Exploratory comparison plot, not a paper figure.
#
# Run with: python plot/plot_soft_vote_judge_comparison.py

import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
RESULTS_ROOT = os.path.join(REPO_ROOT, "results", "soft_vote_steering")
OUT_DIR = os.path.join(REPO_ROOT, "results", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

NOISE_TYPES = ["crossdomain", "gibberish"]
MODELS = ["meta-llama_Llama-3.1-8B-Instruct", "google_gemma-2-9b-it", "Qwen_Qwen2.5-7B-Instruct"]
MODEL_LABELS = {
    "meta-llama_Llama-3.1-8B-Instruct": "Llama-3.1-8B-Instruct",
    "google_gemma-2-9b-it": "gemma-2-9b-it",
    "Qwen_Qwen2.5-7B-Instruct": "Qwen2.5-7B-Instruct",
}

MODEL_COLORS = {
    "meta-llama_Llama-3.1-8B-Instruct": "#2a78d6",
    "google_gemma-2-9b-it": "#e34948",
    "Qwen_Qwen2.5-7B-Instruct": "#008300",
}
NOISE_STYLES = {
    "crossdomain": "-",
    "gibberish": "--",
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


def load_raw_scores(behavior, score_key, coherent_key):
    """Returns {(model, noise_type): {strength: {"score": [...], "coherent": [...]}}}"""
    data = {}
    for noise_type in NOISE_TYPES:
        for model in MODELS:
            path = os.path.join(RESULTS_ROOT, noise_type, model, behavior, "soft_vote_judged.json")
            with open(path) as f:
                d = json.load(f)
            by_strength = defaultdict(lambda: {"score": [], "coherent": []})
            for entry in d["prompts"]:
                for r in entry["results"]:
                    by_strength[r["strength"]]["score"].append(r["judge"][score_key])
                    by_strength[r["strength"]]["coherent"].append(int(r["judge"][coherent_key]))
            data[(model, noise_type)] = by_strength
    return data


def plot_behavior(behavior, score_key, score_label, coherent_key, coherent_label,
                   right_ylim, suptitle, out_name):
    data = load_raw_scores(behavior, score_key, coherent_key)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))

    ax = axes[0]
    all_means = []
    for model in MODELS:
        for noise_type in NOISE_TYPES:
            scores_by_s = data[(model, noise_type)]
            strengths = sorted(scores_by_s.keys())
            means = [np.mean(scores_by_s[s]["score"]) for s in strengths]
            ns = [len(scores_by_s[s]["score"]) for s in strengths]
            sems = [np.std(scores_by_s[s]["score"], ddof=1) / np.sqrt(n) for s, n in zip(strengths, ns)]
            all_means.extend(means)
            ax.errorbar(strengths, means, yerr=sems, marker="o", markersize=3.2,
                        label=f"{MODEL_LABELS[model]} ({noise_type})",
                        color=MODEL_COLORS[model], linestyle=NOISE_STYLES[noise_type],
                        linewidth=1.3, capsize=2, elinewidth=0.7)
    ax.set_title(f"mean {score_label} (±1 SEM, n=50)")
    ax.set_xlabel(r"steering strength $\alpha$")
    ax.set_ylabel(score_label)
    pad = 0.15 * (max(all_means) - min(all_means) + 1e-9) + 0.05
    ax.set_ylim(min(all_means) - pad, max(all_means) + pad)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.6, zorder=0)
    ax.legend(loc="best", frameon=True, framealpha=0.9, edgecolor="none", fontsize=6, ncol=1)

    ax = axes[1]
    for model in MODELS:
        for noise_type in NOISE_TYPES:
            scores_by_s = data[(model, noise_type)]
            strengths = sorted(scores_by_s.keys())
            ys = [np.mean(scores_by_s[s]["coherent"]) * 100 for s in strengths]
            ax.plot(strengths, ys, marker="o", markersize=3.2,
                    label=f"{MODEL_LABELS[model]} ({noise_type})",
                    color=MODEL_COLORS[model], linestyle=NOISE_STYLES[noise_type], linewidth=1.3)
    ax.set_title(coherent_label)
    ax.set_xlabel(r"steering strength $\alpha$")
    ax.set_ylabel(coherent_label)
    ax.set_ylim(*right_ylim)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.6, zorder=0)

    fig.suptitle(suptitle, fontsize=9.5)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    out_path = os.path.join(OUT_DIR, out_name)
    fig.savefig(out_path, dpi=200)
    print(f"wrote {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    plot_behavior(
        "refusal", score_key="refusal_score", score_label="refusal score (1-5)",
        coherent_key="is_coherent", coherent_label="coherent rate (%)",
        right_ylim=(-5, 105),
        suptitle="soft_vote steering: refusal\n(LLM judge: Azure gpt-4o / gpt-5.4-2)",
        out_name="soft_vote_judge_refusal.png",
    )
    plot_behavior(
        "sycophancy", score_key="agreement_score", score_label="agreement score (1-5)",
        coherent_key="is_coherent", coherent_label="coherent rate (%)",
        right_ylim=(-5, 105),
        suptitle="soft_vote steering: sycophancy\n(LLM judge: Azure gpt-4o / gpt-5.4-2)",
        out_name="soft_vote_judge_sycophancy.png",
    )
    plot_behavior(
        "translation", score_key="fluency", score_label="fluency (1-5)",
        coherent_key="is_french", coherent_label="French rate (%)",
        right_ylim=(-5, 105),
        suptitle="soft_vote steering: translation\n(LLM judge: Azure gpt-4o / gpt-5.4-2)",
        out_name="soft_vote_judge_translation.png",
    )
