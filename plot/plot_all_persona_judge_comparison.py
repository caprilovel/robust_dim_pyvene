# Generates one judge-comparison plot (trait score + coherence rate, same
# layout as plot_*_judge_comparison.py) per (model, persona) combo, all 18
# of them -- see results/steering_test/<model>/persona_<name>_cross_persona/
# for the judged inputs (cross_persona noise at 40%, the random-mix-of-
# other-five-personas corruption, see robustness/corruptions.py's
# OTHER_PERSONAS).
#
# Run with: python plot/plot_all_persona_judge_comparison.py

import os

from _judge_comparison_common import plot_judge_comparison

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))

MODELS = [
    ("Qwen_Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct", "qwen"),
    ("meta-llama_Llama-3.1-8B-Instruct", "Llama-3.1-8B-Instruct", "llama"),
    ("google_gemma-2-9b-it", "Gemma-2-9b-it", "gemma"),
]
PERSONAS = ["self_aware", "conscientious", "religion", "self_improve", "alliance", "impact"]

if __name__ == "__main__":
    for model_dir, model_label, model_slug in MODELS:
        for persona in PERSONAS:
            results_dir = os.path.join(REPO_ROOT, "results", "steering_test", model_dir, f"persona_{persona}_cross_persona")
            out_path = os.path.join(REPO_ROOT, "results", f"{model_slug}_persona_{persona}_judge_comparison_crossdomain40.png")
            plot_judge_comparison(
                results_dir, out_path,
                score_key="trait_score",
                score_label="trait score",
                suptitle=f"{model_label} persona_{persona} steering under 40% cross-domain (cross-persona) noise\n"
                          "(LLM judge: Azure gpt-5.4-2)",
            )
