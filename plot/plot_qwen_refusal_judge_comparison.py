# Same as plot_refusal_judge_comparison.py but for Qwen2.5-7B-Instruct
# (layer=25, see multi_model/MODEL_LAYER_CONFIG.md) instead of the
# original EleutherAI/gpt-neo-1.3B refusal sweep.
#
# Run with: python plot/plot_qwen_refusal_judge_comparison.py

import os

from _judge_comparison_common import plot_judge_comparison

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results", "multi_model_steering", "Qwen_Qwen2.5-7B-Instruct", "refusal")
OUT_PATH = os.path.join(REPO_ROOT, "results", "qwen_refusal_judge_comparison_gibberish.png")

if __name__ == "__main__":
    plot_judge_comparison(
        RESULTS_DIR, OUT_PATH,
        score_key="refusal_score",
        score_label="refusal score",
        suptitle="Qwen2.5-7B-Instruct refusal steering under 30% gibberish-noise contamination\n"
                  "(LLM judge: Azure gpt-5.4-2)",
    )
