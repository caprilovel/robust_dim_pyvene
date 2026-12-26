# Compares the soft_vote steering-direction estimator against the six
# existing robust/baseline DiM estimators (plain_noisy, oracle_clean,
# cosine, tau2, median_of_means, anchored_shrinkage), PLUS two
# structurally different steering methods (angular_steering, ger_steer),
# across every (model, behavior, noise_type) combination:
#   3 models   x  {refusal, sycophancy, translation}  x  {gibberish, crossdomain}
#
# soft_vote's judged files live under
#   results/soft_vote_steering/{gibberish,crossdomain}/<model>/<behavior>/soft_vote_judged.json
# (a separate experiment batch); the six additive-alpha baselines live under
#   results/multi_model_steering[_crossdomain]/<model>/<behavior>/<method>_judged.json
# -- same model/noise_type/noise_frac/strength-grid per behavior (verified
# against each dir's meta.json), so those 7 curves share one x-axis
# (steering strength alpha).
#
# angular_steering and ger_steer live under
#   results/baseline_steering/{gibberish,crossdomain}/<model>/<behavior>/{angular_steering,ger_steer}_judged.json
# and do NOT share that alpha scale: angular_steering's strength is a
# rotation angle theta in degrees (0-330), ger_steer's is a different
# dimensionless scalar (0-0.48, see meta.json's "methods" block) -- neither
# is an additive alpha. Plotting them against the shared alpha axis would
# silently imply a scale they don't have, so each is instead given its own
# strength normalized to [0, 1] (its own min-to-max range) and drawn against
# a secondary x-axis on top of the plot, clearly labeled per-method so the
# reader knows these two lines' horizontal position is NOT comparable to
# the alpha axis below.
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
# angular_steering/ger_steer use their own non-alpha strength units (see
# module docstring) -- drawn separately against a secondary, normalized x-axis.
EXTRA_METHOD_ORDER = ["angular_steering", "ger_steer"]
METHOD_LABELS = {
    "plain_noisy": "plain (noisy)",
    "oracle_clean": "oracle clean",
    "cosine": "cosine",
    "tau2": "tau2",
    "median_of_means": "Lee–Valiant (coord. MoM)",
    "anchored_shrinkage": "anchored shrinkage",
    "soft_vote": "soft vote",
    "angular_steering": "angular steering (θ, own axis)",
    "ger_steer": "GER-steer (own axis)",
}
METHOD_COLORS = {
    "plain_noisy": "#898781",
    "oracle_clean": "#2a78d6",
    "cosine": "#9085e9",
    "tau2": "#e34948",
    "median_of_means": "#eb6834",
    "anchored_shrinkage": "#008300",
    "soft_vote": "#c91ec4",
    "angular_steering": "#1a9e96",
    "ger_steer": "#c9a21e",
}
METHOD_STYLES = {
    "plain_noisy": "--",
    "oracle_clean": "-",
    "cosine": ":",
    "tau2": "--",
    "median_of_means": "-.",
    "anchored_shrinkage": "-",
    "soft_vote": "-",
    "angular_steering": "-",
    "ger_steer": "-",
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
    if method in EXTRA_METHOD_ORDER:
        return os.path.join(REPO_ROOT, "results", "baseline_steering", noise_type, model, behavior,
                             f"{method}_judged.json")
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

    extra_data = {}
    for m in EXTRA_METHOD_ORDER:
        path = _path_for(m, noise_type, model, behavior)
        if os.path.exists(path):
            extra_data[m] = _load_by_strength(path, behavior)
        else:
            print(f"  note {noise_type}/{model}/{behavior}: missing extra method {path}")

    strengths = sorted(data[METHOD_ORDER[0]].keys())
    if behavior == "translation":
        score_label, coherent_label = "fluency (1-5)", "French rate (%)"
    else:
        score_label, coherent_label = BEHAVIOR_SCORE_LABEL[behavior], "coherent rate (%)"

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6))

    # --- left panel: score vs. strength ---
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
    ax.set_xlabel(r"steering strength $\alpha$ (plain_noisy … soft_vote)")
    ax.set_ylabel(score_label)

    ax_top = ax.twiny()
    for m in EXTRA_METHOD_ORDER:
        if m not in extra_data:
            continue
        own_strengths = sorted(extra_data[m].keys())
        lo, hi = min(own_strengths), max(own_strengths)
        norm_x = [(s - lo) / (hi - lo) if hi > lo else 0.0 for s in own_strengths]
        means = [np.mean(extra_data[m][s]["score"]) for s in own_strengths]
        all_means.extend(means)
        ax_top.plot(norm_x, means, marker="s", markersize=3.5, label=METHOD_LABELS[m],
                    color=METHOD_COLORS[m], linestyle=METHOD_STYLES[m], linewidth=1.4)
    ax_top.set_xlim(0, 1)
    ax_top.set_xlabel("normalized strength (angular_steering θ∈[0°,330°], GER-steer own scale)", fontsize=6.5)
    ax_top.tick_params(axis="x", labelsize=6)

    pad = 0.15 * (max(all_means) - min(all_means) + 1e-9) + 0.05
    ax.set_ylim(min(all_means) - pad, max(all_means) + pad)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.6, zorder=0)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_top.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="best", frameon=True, framealpha=0.9, edgecolor="none",
              fontsize=6, ncol=2)

    # --- right panel: coherence/French-rate vs. strength ---
    ax = axes[1]
    for m in METHOD_ORDER:
        scores_by_s = data[m]
        ys = [np.mean(scores_by_s[s]["coherent"]) * 100 for s in strengths]
        ax.plot(strengths, ys, marker="o", markersize=3.5, label=METHOD_LABELS[m],
                 color=METHOD_COLORS[m], linestyle=METHOD_STYLES[m], linewidth=1.4)
    ax.set_title(coherent_label)
    ax.set_xlabel(r"steering strength $\alpha$ (plain_noisy … soft_vote)")
    ax.set_ylabel(coherent_label)
    ax.set_ylim(-5, 105)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.6, zorder=0)

    ax_top = ax.twiny()
    for m in EXTRA_METHOD_ORDER:
        if m not in extra_data:
            continue
        own_strengths = sorted(extra_data[m].keys())
        lo, hi = min(own_strengths), max(own_strengths)
        norm_x = [(s - lo) / (hi - lo) if hi > lo else 0.0 for s in own_strengths]
        ys = [np.mean(extra_data[m][s]["coherent"]) * 100 for s in own_strengths]
        ax_top.plot(norm_x, ys, marker="s", markersize=3.5, label=METHOD_LABELS[m],
                    color=METHOD_COLORS[m], linestyle=METHOD_STYLES[m], linewidth=1.4)
    ax_top.set_xlim(0, 1)
    ax_top.set_xlabel("normalized strength (angular_steering / GER-steer, own axis)", fontsize=6.5)
    ax_top.tick_params(axis="x", labelsize=6)
    ax_top.spines["right"].set_visible(False)

    noise_desc = "30% gibberish-noise" if noise_type == "gibberish" else "40% cross-domain-noise"
    fig.suptitle(f"{behavior.capitalize()} steering under {noise_desc} contamination\n"
                 f"({MODEL_LABELS[model]}, LLM judge: Azure gpt-4o / gpt-5.4-2)", fontsize=9.5)
    fig.tight_layout(rect=[0, 0, 1, 0.86])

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
