# Compares the soft_vote steering-direction estimator against the six
# existing robust/baseline DiM estimators (plain_noisy, oracle_clean,
# cosine, tau2, median_of_means, anchored_shrinkage) across every
# (model, behavior, noise_type) combination we have soft_vote results for:
#   3 models   x  {refusal, sycophancy, translation}  x  {gibberish, crossdomain}
#
# soft_vote's judged files live under
#   results/soft_vote_steering/{gibberish,crossdomain}/<model>/<behavior>/soft_vote_judged.json
# (a separate experiment batch), while the six baselines live under
#   results/multi_model_steering[_crossdomain]/<model>/<behavior>/<method>_judged.json
# -- same model/noise_type/noise_frac/strength-grid per behavior (verified
# against each dir's meta.json), so every panel is apples-to-apples.
#
# One figure per (model, behavior, noise_type) triple, written to
# results/figures/soft_vote_vs_baselines/<noise_type>/<model>/<behavior>.png
#
# Run with: python plot/plot_soft_vote_vs_baselines_all.py

import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
OUT_ROOT = os.path.join(REPO_ROOT, "results", "figures", "soft_vote_vs_baselines")

NOISE_TYPES = {
    "gibberish": "multi_model_steering",
    "crossdomain": "multi_model_steering_crossdomain",
}
MODELS = ["meta-llama_Llama-3.1-8B-Instruct", "google_gemma-2-9b-it", "Qwen_Qwen2.5-7B-Instruct"]
MODEL_LABELS = {
    "meta-llama_Llama-3.1-8B-Instruct": "Llama-3.1-8B-Instruct",
    "google_gemma-2-9b-it": "gemma-2-9b-it",
    "Qwen_Qwen2.5-7B-Instruct": "Qwen2.5-7B-Instruct",
}
BEHAVIORS = ["refusal", "sycophancy", "translation"]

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

BEHAVIOR_SCORE_KEY = {
    "refusal": "refusal_score",
    "sycophancy": "agreement_score",
}
BEHAVIOR_SCORE_LABEL = {
    "refusal": "refusal score (1-5)",
    "sycophancy": "agreement score (1-5)",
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


def _path_for(method, noise_type, model, behavior):
    if method == "soft_vote":
        return os.path.join(REPO_ROOT, "results", "soft_vote_steering", noise_type, model, behavior,
                             "soft_vote_judged.json")
    bdir = NOISE_TYPES[noise_type]
    return os.path.join(REPO_ROOT, "results", bdir, model, behavior, f"{method}_judged.json")


def _load_by_strength(path, behavior):
    with open(path) as f:
        d = json.load(f)
    by_strength = defaultdict(lambda: {"score": [], "coherent": []})
    for entry in d["prompts"]:
        for r in entry["results"]:
            judge = r["judge"]
            if behavior == "translation":
                by_strength[r["strength"]]["score"].append(judge["fluency"])
                by_strength[r["strength"]]["coherent"].append(int(judge["is_french"]))
            else:
                score_key = BEHAVIOR_SCORE_KEY[behavior]
                by_strength[r["strength"]]["score"].append(judge[score_key])
                by_strength[r["strength"]]["coherent"].append(int(judge["is_coherent"]))
    return by_strength


def plot_one(noise_type, model, behavior):
    data = {}
    for m in METHOD_ORDER:
        path = _path_for(m, noise_type, model, behavior)
        if not os.path.exists(path):
            print(f"  skip {noise_type}/{model}/{behavior}: missing {path}")
            return
        data[m] = _load_by_strength(path, behavior)

    strengths = sorted(data[METHOD_ORDER[0]].keys())
    if behavior == "translation":
        score_label, coherent_label = "fluency (1-5)", "French rate (%)"
    else:
        score_label, coherent_label = BEHAVIOR_SCORE_LABEL[behavior], "coherent rate (%)"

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
    ax.set_ylabel(score_label)
    pad = 0.15 * (max(all_means) - min(all_means) + 1e-9) + 0.05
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
    ax.set_title(coherent_label)
    ax.set_xlabel(r"steering strength $\alpha$")
    ax.set_ylabel(coherent_label)
    ax.set_ylim(-5, 105)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.6, zorder=0)

    noise_desc = "30% gibberish-noise" if noise_type == "gibberish" else "40% cross-domain-noise"
    fig.suptitle(f"{behavior.capitalize()} steering under {noise_desc} contamination\n"
                 f"({MODEL_LABELS[model]}, LLM judge: Azure gpt-4o / gpt-5.4-2)", fontsize=9.5)
    fig.tight_layout(rect=[0, 0, 1, 0.88])

    out_dir = os.path.join(OUT_ROOT, noise_type, model)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{behavior}.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    for noise_type in NOISE_TYPES:
        for model in MODELS:
            for behavior in BEHAVIORS:
                plot_one(noise_type, model, behavior)
