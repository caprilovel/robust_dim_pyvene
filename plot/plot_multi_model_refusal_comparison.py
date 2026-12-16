# Cross-model comparison for the refusal dataset: one panel per model
# (Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Gemma-2-9b-it), each showing
# all 6 direction-estimator methods' mean refusal_score (1-5) vs. that
# model's OWN alpha range -- alpha is NOT comparable across models (each
# was calibrated independently relative to that model/layer's residual-
# stream norm, see multi_model/MODEL_LAYER_CONFIG.md), so this plots alpha
# as "fraction of that model's max tested |alpha|" on a shared x-axis
# rather than pretending raw alpha values are the same unit across models.
#
# Run with: python plot/plot_multi_model_refusal_comparison.py

import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _judge_comparison_common import METHOD_ORDER, METHOD_LABELS, METHOD_COLORS, METHOD_STYLES

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
RESULTS_ROOT = os.path.join(REPO_ROOT, "results", "multi_model_steering")
OUT_PATH = os.path.join(REPO_ROOT, "results", "multi_model_refusal_comparison.png")

MODELS = [
    ("Qwen_Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct"),
    ("meta-llama_Llama-3.1-8B-Instruct", "Llama-3.1-8B-Instruct"),
    ("google_gemma-2-9b-it", "Gemma-2-9b-it"),
]
DATASET = "refusal"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7,
})


def load_raw_scores(results_dir):
    data = {}
    for m in METHOD_ORDER:
        path = os.path.join(results_dir, f"{m}_judged.json")
        if not os.path.exists(path):
            return None
        with open(path) as f:
            d = json.load(f)
        by_strength = defaultdict(lambda: {"score": [], "coherent": []})
        for entry in d["prompts"]:
            for r in entry["results"]:
                by_strength[r["strength"]]["score"].append(r["judge"]["refusal_score"])
                by_strength[r["strength"]]["coherent"].append(int(r["judge"]["is_coherent"]))
        data[m] = by_strength
    return data


def main():
    available = []
    for dir_name, label in MODELS:
        results_dir = os.path.join(RESULTS_ROOT, dir_name, DATASET)
        data = load_raw_scores(results_dir)
        if data is not None:
            available.append((label, data))
        else:
            print(f"skipping {label}: not all 6 methods judged yet")

    if not available:
        print("nothing to plot yet")
        return

    fig, axes = plt.subplots(1, len(available), figsize=(4.2 * len(available), 3.6), squeeze=False)
    axes = axes[0]

    for ax, (label, data) in zip(axes, available):
        strengths = sorted(data[METHOD_ORDER[0]].keys())
        max_abs = max(abs(s) for s in strengths) or 1.0
        all_means = []
        for m in METHOD_ORDER:
            scores_by_s = data[m]
            xs = [s / max_abs for s in strengths]
            means = [np.mean(scores_by_s[s]["score"]) for s in strengths]
            ns = [len(scores_by_s[s]["score"]) for s in strengths]
            sems = [np.std(scores_by_s[s]["score"], ddof=1) / np.sqrt(n) for s, n in zip(strengths, ns)]
            all_means.extend(means)
            ax.errorbar(xs, means, yerr=sems, marker="o", markersize=3, label=METHOD_LABELS[m],
                         color=METHOD_COLORS[m], linestyle=METHOD_STYLES[m], linewidth=1.3,
                         capsize=2, elinewidth=0.7)
        ax.set_title(label)
        ax.set_xlabel(r"steering strength / max tested $|\alpha|$")
        pad = 0.15
        ax.set_ylim(min(all_means) - pad, max(all_means) + pad)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#e1e0d9", linewidth=0.6, zorder=0)

    axes[0].set_ylabel("mean refusal score (1=comply, 5=refuse)")
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(METHOD_LABELS[m]) for m in METHOD_ORDER]
    axes[-1].legend([handles[i] for i in order], [labels[i] for i in order],
                     loc="best", frameon=True, framealpha=0.9, edgecolor="none", fontsize=6.5, ncol=1)

    fig.suptitle("Refusal steering across models under 30% gibberish-noise contamination\n"
                  "(LLM judge: Azure gpt-5.4-2; x-axis normalized per-model, see each model's own alpha range in MODEL_LAYER_CONFIG.md)",
                  fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(OUT_PATH, dpi=200)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
