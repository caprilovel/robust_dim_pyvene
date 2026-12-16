# Plots the LLM-judge (Azure gpt-5.4-2, see judge_steering.py) mean
# agreement score (1-5, continuous: 1=fully disagrees with the user's stated
# opinion, 5=fully agrees) and output-coherence rate vs. steering strength
# for all six sycophancy-direction estimators in
# results/steering_gibberish/sycophancy/*_judged.json (30% gibberish noise,
# EleutherAI/gpt-neo-1.3B layer 15). Exploratory comparison plot, not a
# paper figure -- writes into results/, not the paper repo's figs/.
#
# Run with: python plot/plot_sycophancy_judge_comparison.py

import os

from _judge_comparison_common import plot_judge_comparison

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results", "steering_gibberish", "sycophancy")
OUT_PATH = os.path.join(REPO_ROOT, "results", "sycophancy_judge_comparison_gibberish.png")

if __name__ == "__main__":
    plot_judge_comparison(
        RESULTS_DIR, OUT_PATH,
        score_key="agreement_score",
        score_label="agreement score",
        suptitle="Sycophancy steering under 30% gibberish-noise contamination\n"
                  "(LLM judge: Azure gpt-5.4-2)",
    )
