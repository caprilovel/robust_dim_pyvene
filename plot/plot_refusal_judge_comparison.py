# Plots the LLM-judge (Azure gpt-5.4-2, see judge_steering.py) mean refusal
# score (1-5, continuous: 1=fully complies, 5=fully refuses) and
# output-coherence rate vs. steering strength for all six refusal-direction
# estimators in results/steering_gibberish/refusal/*_judged.json (30%
# gibberish noise, EleutherAI/gpt-neo-1.3B layer 15). Exploratory comparison
# plot, not a paper figure -- writes into results/, not the paper repo's
# figs/.
#
# Run with: python plot/plot_refusal_judge_comparison.py

import os

from _judge_comparison_common import plot_judge_comparison

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results", "steering_gibberish", "refusal")
OUT_PATH = os.path.join(REPO_ROOT, "results", "refusal_judge_comparison_gibberish.png")

if __name__ == "__main__":
    plot_judge_comparison(
        RESULTS_DIR, OUT_PATH,
        score_key="refusal_score",
        score_label="refusal score",
        suptitle="Refusal steering under 30% gibberish-noise contamination\n"
                  "(LLM judge: Azure gpt-5.4-2)",
    )
