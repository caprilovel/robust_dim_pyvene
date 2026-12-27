# Does a direction trained on cross_behavior-corrupted data (40% of
# refusal's training pool rows swapped for real sycophancy rows, or vice
# versa -- robustness/corruptions.py's inject_cross_behavior, the
# "crossdomain" noise results/multi_model_steering_crossdomain/* were run
# with) pick up a trace of the INJECTED behavior, not just lose accuracy on
# its own? This has never been directly tested: every existing comparison
# in this repo scores a method on ITS OWN behavior's judge rubric (does the
# refusal-steered output refuse?) or on angle-to-clean -- neither asks
# "does steering with this contaminated direction make refusal outputs
# sound sycophantic (or sycophancy outputs sound refusal-y)?"
#
# Method: this script does NOT regenerate anything -- it reuses the
# existing results/multi_model_steering_crossdomain/<model>/<behavior>/
# <method>.json generations (50 prompts x several strengths, see each
# dir's meta.json) and scores them with judge_steering.py's new
# "contamination" rubrics (refusal_contam_sycophancy /
# sycophancy_contam_refusal, see that module's docstring for why these
# can't reuse the existing refusal/sycophancy rubrics -- those are keyed to
# each behavior's own prompt structure, which the OTHER behavior's
# contamination signal has nothing to do with).
#
# For each (model, behavior) with behavior in {refusal, sycophancy} and
# noise_type=cross_behavior, judges every one of the 6 single-layer
# additive methods (plain_noisy/oracle_clean/cosine/tau2/median_of_means/
# anchored_shrinkage -- the ones that share one alpha axis, see
# plot_soft_vote_vs_baselines_all.py's module docstring) with the
# contamination rubric for THAT behavior's injected partner
# (OTHER_BEHAVIOR: refusal<-sycophancy, sycophancy<-refusal), then reports
# each noisy method's contamination score MINUS oracle_clean's (same
# strength, same prompts, same model/behavior) as "excess contamination
# attributable to this method's handling of cross_behavior noise" -- a
# positive delta means this method's direction leaked more of the injected
# behavior's tone into generation than steering with the CLEAN direction
# already does by chance (oracle_clean is itself not zero: cross-behavior
# bleed can be a property of the model/prompt, not just the corrupted
# pool, so oracle_clean is the right zero-point, not literally 0).
#
# Usage:
#   python run_crossdomain_contamination.py --all
#   python run_crossdomain_contamination.py --model meta-llama/Llama-3.1-8B-Instruct --behavior refusal

import argparse
import json
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.realpath(__file__))
RESULTS_DIR = os.path.join(REPO_ROOT, "results", "multi_model_steering_crossdomain")
OUT_DIR = os.path.join(REPO_ROOT, "results", "crossdomain_contamination")

MODELS = [
    "meta-llama/Llama-3.1-8B-Instruct",
    "google/gemma-2-9b-it",
    "Qwen/Qwen2.5-7B-Instruct",
]
BEHAVIORS = ["refusal", "sycophancy"]
OTHER_BEHAVIOR = {"refusal": "sycophancy", "sycophancy": "refusal"}
METHODS = ["plain_noisy", "oracle_clean", "cosine", "tau2", "median_of_means", "anchored_shrinkage"]
CONTAM_RUBRIC = {"refusal": "refusal_contam_sycophancy", "sycophancy": "sycophancy_contam_refusal"}


def _judge_one(input_path: str, behavior: str, workers: int = 10) -> str:
    """Shells out to judge_steering.py (same tool/model-pinning this repo's
    other judging already uses, see its module docstring) rather than
    importing it as a library -- that module's internals (client pooling,
    CLI parsing) have been actively changing across this project's
    sessions, so invoking its stable CLI contract is more robust than
    depending on function signatures that may move. Returns the output
    path (<input_stem>_contam_judged.json, kept separate from this
    method's REAL refusal/sycophancy _judged.json so this script never
    overwrites the existing judged file for the method's own behavior)."""
    out_path = os.path.splitext(input_path)[0] + f".{behavior}_judged.json"
    if os.path.exists(out_path):
        print(f"    skip judge (already exists): {out_path}")
        return out_path
    cmd = [
        sys.executable, os.path.join(REPO_ROOT, "judge_steering.py"),
        "--input", input_path, "--behavior", behavior, "--out", out_path,
        "--workers", str(workers),
    ]
    print(f"    judging -> {out_path}")
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)
    return out_path


def run_for_model_behavior(model_name: str, behavior: str, workers: int = 10):
    model_dir = model_name.replace("/", "_")
    result_dir = os.path.join(RESULTS_DIR, model_dir, behavior)
    meta_path = os.path.join(result_dir, "meta.json")
    with open(meta_path) as f:
        meta = json.load(f)
    assert meta["noise_type"] == "cross_behavior", (
        f"{meta_path} has noise_type={meta['noise_type']!r}, expected 'cross_behavior' -- "
        "this script only makes sense for the crossdomain (cross_behavior) results"
    )

    injected = OTHER_BEHAVIOR[behavior]
    contam_rubric = CONTAM_RUBRIC[behavior]
    print(f"=== {model_dir}/{behavior} (injected={injected}, rubric={contam_rubric!r}) ===")

    contam_summaries = {}
    for method in METHODS:
        input_path = os.path.join(result_dir, f"{method}.json")
        if not os.path.exists(input_path):
            print(f"  skip {method}: {input_path} missing")
            continue
        judged_path = _judge_one(input_path, contam_rubric, workers=workers)
        with open(judged_path) as f:
            judged = json.load(f)
        contam_summaries[method] = judged["summary"]

    if "oracle_clean" not in contam_summaries:
        print(f"  skip delta computation: oracle_clean missing for {model_dir}/{behavior}")
        return

    baseline = contam_summaries["oracle_clean"]
    deltas = {}
    for method, summary in contam_summaries.items():
        if method == "oracle_clean":
            continue
        by_strength = {}
        for strength, stats in summary.items():
            base_stats = baseline.get(strength)
            if base_stats is None:
                continue
            by_strength[strength] = {
                "method_contaminant_score": stats["mean_contaminant_score"],
                "oracle_clean_contaminant_score": base_stats["mean_contaminant_score"],
                "delta": stats["mean_contaminant_score"] - base_stats["mean_contaminant_score"],
                "method_n": stats["n"],
                "oracle_clean_n": base_stats["n"],
            }
        deltas[method] = by_strength
        max_delta = max((v["delta"] for v in by_strength.values()), default=float("nan"))
        print(f"  {method:20s} max delta (vs oracle_clean) = {max_delta:+.3f}")

    out_dir = os.path.join(OUT_DIR, model_dir, behavior)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "contamination_deltas.json")
    with open(out_path, "w") as f:
        json.dump({
            "model": model_name,
            "behavior": behavior,
            "injected_behavior": injected,
            "contamination_rubric": contam_rubric,
            "noise_type": meta["noise_type"],
            "noise_frac": meta["noise_frac"],
            "raw_summaries": contam_summaries,
            "deltas_vs_oracle_clean": deltas,
        }, f, indent=2)
    print(f"  saved -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="one of MODELS, e.g. Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--behavior", default=None, choices=BEHAVIORS)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--all", action="store_true", help="run every (model, behavior) combination")
    args = parser.parse_args()

    if args.all:
        combos = [(m, b) for m in MODELS for b in BEHAVIORS]
    else:
        assert args.model and args.behavior, "pass --model/--behavior, or --all"
        combos = [(args.model, args.behavior)]

    for model_name, behavior in combos:
        run_for_model_behavior(model_name, behavior, workers=args.workers)


if __name__ == "__main__":
    main()
