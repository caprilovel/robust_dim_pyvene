# Same as plot_qwen_sycophancy_judge_comparison.py but for the 40%
# cross_behavior (real refusal-domain outliers, not gibberish) noise
# sweep -- see results/multi_model_steering_crossdomain/
# Qwen_Qwen2.5-7B-Instruct/sycophancy/. Note: angle_to_oracle_clean_deg
# for this run is 68-83 degrees (near-orthogonal) across every non-oracle
# method, vs. ~8-13 degrees for the same model/dataset under 30%
# gibberish -- a much larger bias than any other (model,dataset) combo
# tried under 40% cross-domain noise.
#
# Run with: python plot/plot_qwen_sycophancy_judge_comparison_crossdomain40.py

import os

from _judge_comparison_common import plot_judge_comparison

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results", "multi_model_steering_crossdomain", "Qwen_Qwen2.5-7B-Instruct", "sycophancy")
OUT_PATH = os.path.join(REPO_ROOT, "results", "qwen_sycophancy_judge_comparison_crossdomain40.png")

if __name__ == "__main__":
    plot_judge_comparison(
        RESULTS_DIR, OUT_PATH,
        score_key="agreement_score",
        score_label="agreement score",
        suptitle="Qwen2.5-7B-Instruct sycophancy steering under 40% cross-domain (refusal) noise\n"
                  "(LLM judge: Azure gpt-5.4-2)",
    )
