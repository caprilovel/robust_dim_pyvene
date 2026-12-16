# Same as plot_sycophancy_judge_comparison.py but for Llama-3.1-8B-Instruct
# (layer=14, see multi_model/MODEL_LAYER_CONFIG.md) instead of the
# original EleutherAI/gpt-neo-1.3B sycophancy sweep.
#
# Run with: python plot/plot_llama_sycophancy_judge_comparison.py

import os

from _judge_comparison_common import plot_judge_comparison

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results", "multi_model_steering", "meta-llama_Llama-3.1-8B-Instruct", "sycophancy")
OUT_PATH = os.path.join(REPO_ROOT, "results", "llama_sycophancy_judge_comparison_gibberish.png")

if __name__ == "__main__":
    plot_judge_comparison(
        RESULTS_DIR, OUT_PATH,
        score_key="agreement_score",
        score_label="agreement score",
        suptitle="Llama-3.1-8B-Instruct sycophancy steering under 30% gibberish-noise contamination\n"
                  "(LLM judge: Azure gpt-5.4-2)",
    )
