# Scores steering_test.py's generations (its .jsonl sidecar -- see that
# script's module docstring) with the two automatic metrics standard in
# the language-steering literature (see chat history: FLORES-200-based
# language-direction steering papers evaluate with fastText language-ID +
# COMET, not just continuation NLL) -- adds them on top of the existing
# NLL fluency proxy to turn "does a smaller angle-to-clean translate into
# better steering" from an eyeball judgment into two numbers per
# (direction, alpha): language-adherence rate and mean COMET score.
#
# Two-stage because fastText and COMET live in disjoint conda envs (see
# evaluation.py's module docstrings):
#   stage 1 (CB/DPO):  python test/robustness_test_steering_eval.py lid [in.jsonl] [out.csv]
#   stage 2 (COMET env): /path/to/envs/COMET/bin/python test/robustness_test_steering_eval.py comet [out.csv]
#   summary (either env): python test/robustness_test_steering_eval.py summary [out.csv]
# Positional args default to results/steering_translation_cross_lingual.jsonl
# and results/translation_steering_eval.csv (steering_test.py's default
# output for `dataset=translation noise_type=cross_lingual`) -- pass your
# own paths for any other (dataset, noise_type) combination.

import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

from evaluation import add_language_id, add_comet_scores, save_steering_eval_csv, load_steering_eval_csv
from robustness.common import RESULTS_DIR

DEFAULT_IN_JSONL = os.path.join(RESULTS_DIR, "steering_translation_cross_lingual.jsonl")
DEFAULT_EVAL_CSV = os.path.join(RESULTS_DIR, "translation_steering_eval.csv")
TARGET_LANG = "fr"


def stage_lid(in_jsonl: str, eval_csv: str):
    from steering import SteeringRecord
    records = []
    with open(in_jsonl) as f:
        for line in f:
            records.append(SteeringRecord(**json.loads(line)))
    rows = add_language_id(records, target_lang=TARGET_LANG)
    save_steering_eval_csv(rows, eval_csv)
    print(f"wrote {len(rows)} rows (language-ID only) to {eval_csv}")


def stage_comet(eval_csv: str):
    rows = load_steering_eval_csv(eval_csv)
    rows = add_comet_scores(rows, sources=[r.prompt for r in rows])
    save_steering_eval_csv(rows, eval_csv)
    print(f"added COMET scores to {len(rows)} rows in {eval_csv}")


def stage_summary(eval_csv: str):
    rows = load_steering_eval_csv(eval_csv)
    groups = defaultdict(list)
    for r in rows:
        groups[(r.direction_key, r.alpha)].append(r)

    print(f"{'direction':16s} {'alpha':>5s} {'n':>4s} {'mean_nll':>9s} {'lang_adh':>9s} {'mean_comet':>11s}")
    for (key, alpha), group in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        mean_nll = sum(r.continuation_nll for r in group) / len(group)
        lang_adh = sum(bool(r.is_target_lang) for r in group) / len(group)
        comet_vals = [r.comet for r in group if r.comet is not None]
        mean_comet = sum(comet_vals) / len(comet_vals) if comet_vals else float("nan")
        print(f"{key:16s} {alpha:5.1f} {len(group):4d} {mean_nll:9.3f} {lang_adh:9.2%} {mean_comet:11.3f}")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "summary"
    rest = sys.argv[2:]
    if stage == "lid":
        in_jsonl = rest[0] if len(rest) > 0 else DEFAULT_IN_JSONL
        eval_csv = rest[1] if len(rest) > 1 else DEFAULT_EVAL_CSV
        stage_lid(in_jsonl, eval_csv)
    elif stage == "comet":
        stage_comet(rest[0] if rest else DEFAULT_EVAL_CSV)
    elif stage == "summary":
        stage_summary(rest[0] if rest else DEFAULT_EVAL_CSV)
    else:
        raise SystemExit(f"unknown stage {stage!r}, must be one of lid/comet/summary")
