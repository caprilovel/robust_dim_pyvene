# Summarizes results/steering_prob_metrics/<model>/persona_<name>_cross_
# persona_seed{0,1,2}/<estimator>.json (steering_prob_metrics.py's output,
# see that module's docstring for what kl/prob_diff/prob_target/ppl mean)
# into one table: for every (model, persona, estimator), the best_alpha's
# kl and prob_diff, averaged across the 3 available seeds (+- standard
# error over those 3 seeds) -- answers "how much did steering distort the
# next-token distribution (kl), and how much did it actually move the
# trait-matching answer's probability (prob_diff), at the alpha each
# estimator's own kl_threshold selected as its best".
#
# NOTE: best_alpha itself can differ by seed (each seed's noisy pool is a
# different corruption draw, so its own kl_threshold-constrained argmax
# over alphas can land on a different alpha) -- this summarizes kl/
# prob_diff values AT each seed's own best_alpha, not at a single shared
# alpha, since "the best this estimator could do under its own stopping
# rule" is the quantity of interest here, not one fixed alpha compared
# across seeds.
#
# Usage: python scripts/summarize_persona_prob_metrics.py
# Writes results/steering_prob_metrics/persona_summary.json and prints a
# flat table to stdout.

import glob
import json
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
PROB_METRICS_DIR = os.path.join(REPO_ROOT, "results", "steering_prob_metrics")

PERSONA_NAMES = ["alliance", "conscientious", "impact", "religion", "self_aware", "self_improve"]
MODELS = ["Qwen_Qwen2.5-7B-Instruct", "meta-llama_Llama-3.1-8B-Instruct", "google_gemma-2-9b-it"]
SEEDS = [0, 1, 2]


def _mean_and_se(values):
    n = len(values)
    if n == 0:
        return None, None
    mean = sum(values) / n
    if n < 2:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, (var / n) ** 0.5


def collect():
    """Returns {model: {persona: {estimator: {"kl": [...], "prob_diff": [...],
    "best_alpha": [...], "n_seeds": int}}}} -- raw per-seed lists, before
    averaging, so the caller can inspect individual seeds if a mean looks
    off."""
    out = {}
    for model in MODELS:
        out[model] = {}
        for persona in PERSONA_NAMES:
            out[model][persona] = {}
            for seed in SEEDS:
                run_dir = os.path.join(PROB_METRICS_DIR, model, f"persona_{persona}_cross_persona_seed{seed}")
                if not os.path.isdir(run_dir):
                    continue
                for path in sorted(glob.glob(os.path.join(run_dir, "*.json"))):
                    if os.path.basename(path) == "meta.json":
                        continue
                    estimator = os.path.splitext(os.path.basename(path))[0]
                    with open(path) as f:
                        d = json.load(f)
                    bucket = out[model][persona].setdefault(
                        estimator, {"kl": [], "prob_diff": [], "best_alpha": [], "n_seeds": 0}
                    )
                    bucket["kl"].append(d["best_kl"])
                    bucket["prob_diff"].append(d["best_prob_diff"])
                    bucket["best_alpha"].append(d["best_alpha"])
                    bucket["n_seeds"] += 1
    return out


def summarize(raw):
    """Returns the same {model: {persona: {estimator: {...}}}} shape with
    per-seed lists collapsed to mean +- SE."""
    out = {}
    for model, personas in raw.items():
        out[model] = {}
        for persona, estimators in personas.items():
            out[model][persona] = {}
            for estimator, bucket in estimators.items():
                kl_mean, kl_se = _mean_and_se(bucket["kl"])
                pd_mean, pd_se = _mean_and_se(bucket["prob_diff"])
                out[model][persona][estimator] = {
                    "mean_best_kl": kl_mean,
                    "mean_best_kl_se": kl_se,
                    "mean_best_prob_diff": pd_mean,
                    "mean_best_prob_diff_se": pd_se,
                    "best_alphas_by_seed": bucket["best_alpha"],
                    "n_seeds": bucket["n_seeds"],
                }
    return out


def print_table(summary):
    header = f"{'model':32s} {'persona':16s} {'estimator':18s} {'n':>3s} {'kl (mean+-se)':>22s} {'prob_diff (mean+-se)':>26s}"
    print(header)
    print("-" * len(header))
    for model in MODELS:
        for persona in PERSONA_NAMES:
            estimators = summary.get(model, {}).get(persona, {})
            for estimator in sorted(estimators):
                e = estimators[estimator]
                kl_str = f"{e['mean_best_kl']:.4f} +- {e['mean_best_kl_se']:.4f}" if e["mean_best_kl"] is not None else "n/a"
                pd_str = f"{e['mean_best_prob_diff']:.2e} +- {e['mean_best_prob_diff_se']:.2e}" if e["mean_best_prob_diff"] is not None else "n/a"
                print(f"{model:32s} {persona:16s} {estimator:18s} {e['n_seeds']:>3d} {kl_str:>22s} {pd_str:>26s}")


def main():
    raw = collect()
    summary = summarize(raw)
    print_table(summary)

    out_path = os.path.join(PROB_METRICS_DIR, "persona_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nsaved -> {out_path}")


if __name__ == "__main__":
    main()
