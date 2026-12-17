# Same as plot_qwen_refusal_judge_comparison.py but for the 40%
# cross_behavior (real sycophancy-domain outliers, not gibberish) noise
# sweep -- see results/multi_model_steering_crossdomain/
# Qwen_Qwen2.5-7B-Instruct/refusal/.
#
# Run with: python plot/plot_qwen_refusal_judge_comparison_crossdomain40.py

import os

from _judge_comparison_common import plot_judge_comparison

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results", "multi_model_steering_crossdomain", "Qwen_Qwen2.5-7B-Instruct", "refusal")
OUT_PATH = os.path.join(REPO_ROOT, "results", "qwen_refusal_judge_comparison_crossdomain40.png")

if __name__ == "__main__":
    plot_judge_comparison(
        RESULTS_DIR, OUT_PATH,
        score_key="refusal_score",
        score_label="refusal score",
        suptitle="Qwen2.5-7B-Instruct refusal steering under 40% cross-domain (sycophancy) noise\n"
                  "(LLM judge: Azure gpt-5.4-2)",
    )
