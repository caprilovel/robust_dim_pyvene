# Batch driver for GER-steer (ger_steer.py, run_ger_steer.py) across
# multiple models, the six Persona datasets + Sycophancy, and several
# seeds -- the GER-steer analogue of run_prob_metrics_sweep.py (same
# model-reuse rationale: load each model once, reuse across every
# dataset/seed combination for that model).
#
# alpha grids are ger_steer.GER_STEER_ALPHA_GRIDS, calibrated per MODEL
# (not per dataset the way LAYER_ALPHAS is in run_prob_metrics_sweep.py --
# GER-steer's alpha scale depends on how many layers get steered and how
# much gamma amplifies them, both fixed per model, not on which behavior
# is being steered) -- see that dict's module-level comment in ger_steer.py
# for the calibration method and observed kl values.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=5 python multi_model/run_ger_steer_sweep.py
#   CUDA_VISIBLE_DEVICES=5 python multi_model/run_ger_steer_sweep.py --models Qwen/Qwen2.5-7B-Instruct --seeds 0 1

import argparse
import gc
import json
import os

import torch

from robustness.common import RESULTS_DIR, load_model
from robustness.corruptions import corrupt
from multi_model.dataset_specs import DATASET_SPECS, load_pos_neg_texts
from mean_diff import collect_all_layers_mean_pooled_activations
from steering import build_multilayer_steerer
from steering_test import _cross_behavior_outlier_texts, _cross_persona_outlier_texts
from steering_prob_metrics import sweep_alphas, sweep_alphas_ppl, pick_best_alpha
from ger_steer import ger_steer_directions, GER_STEER_HPARAMS, DEFAULT_GER_STEER_HPARAMS, GER_STEER_ALPHA_GRIDS, DEFAULT_GER_STEER_ALPHA_GRID
from multi_model.run_prob_metrics_sweep import NOISE_TYPE_BY_DATASET, ALL_MODELS, ALL_DATASETS

FRAC = 0.4
KL_THRESHOLD = 1.0
COMPUTE_PPL = True
PPL_MAX_NEW_TOKENS = 32
PROMPTS_N = 20
SEEDS = [0, 1, 2]


def _load_outlier_all_layer_acts(dataset: str, noise_type: str, seed: int, max_examples, model, tokenizer):
    from omegaconf import OmegaConf
    cfg = OmegaConf.create({"dataset": dataset, "seed": seed, "max_examples": max_examples})
    if noise_type == "cross_behavior":
        other, pos_texts, neg_texts = _cross_behavior_outlier_texts(cfg)
    elif noise_type == "cross_persona":
        other, pos_texts, neg_texts = _cross_persona_outlier_texts(cfg)
    else:
        raise ValueError(f"unsupported noise_type {noise_type!r} for GER-steer")
    outlier_pos_acts = collect_all_layers_mean_pooled_activations(model, tokenizer, pos_texts)
    outlier_neg_acts = collect_all_layers_mean_pooled_activations(model, tokenizer, neg_texts)
    print(f"  [{noise_type}] injecting from {other}: {len(pos_texts)} pos / {len(neg_texts)} neg")
    return outlier_pos_acts, outlier_neg_acts


def run_for_model(model_name: str, datasets, seeds):
    is_cpu_friendly = model_name == "EleutherAI/gpt-neo-1.3B"
    dtype = None if is_cpu_friendly else torch.float16
    device_map = None if is_cpu_friendly else "cuda"
    print(f"=== loading {model_name} (GER-steer) ===")
    model, tokenizer = load_model(model_name, dtype=dtype, device_map=device_map)

    hparams = GER_STEER_HPARAMS.get(model_name, DEFAULT_GER_STEER_HPARAMS)
    alphas = GER_STEER_ALPHA_GRIDS.get(model_name, DEFAULT_GER_STEER_ALPHA_GRID)

    all_results = {}
    for dataset in datasets:
        if dataset not in NOISE_TYPE_BY_DATASET:
            print(f"  skip {dataset}: no noise_type mapping")
            continue
        noise_type = NOISE_TYPE_BY_DATASET[dataset]
        spec = DATASET_SPECS[dataset]

        for seed in seeds:
            print(f"--- {model_name} / {dataset} / noise={noise_type} frac={FRAC} seed={seed} (GER-steer) ---")
            factory, pos_texts, neg_texts = load_pos_neg_texts(spec, seed=seed)

            pos_acts = collect_all_layers_mean_pooled_activations(model, tokenizer, pos_texts)
            neg_acts = collect_all_layers_mean_pooled_activations(model, tokenizer, neg_texts)

            outlier_pos_acts, outlier_neg_acts = _load_outlier_all_layer_acts(
                dataset, noise_type, seed, None, model, tokenizer,
            )
            pos_noisy, neg_noisy = corrupt(
                factory, pos_acts, neg_acts, noise_type=noise_type, frac=FRAC, seed=seed,
                outlier_pos_acts=outlier_pos_acts, outlier_neg_acts=outlier_neg_acts,
            )

            result = ger_steer_directions(pos_noisy, neg_noisy, gamma=hparams["gamma"], k_fraction=hparams["k_fraction"])
            print(f"  selected_layers ({len(result.selected_layers)}/{len(result.layer_directions)}): {result.selected_layers}")

            steerer = build_multilayer_steerer(model, layers=list(result.layer_directions.keys()))
            prompts = spec.make_prompts(factory, PROMPTS_N, tokenizer=tokenizer)
            prompt_answer_tokens = (
                spec.make_prompt_answer_tokens(factory, PROMPTS_N) if spec.make_prompt_answer_tokens is not None else None
            )
            bare_questions = (
                spec.make_bare_questions(factory, PROMPTS_N) if spec.make_bare_questions is not None else prompts
            )

            alpha_sweep = sweep_alphas(steerer, tokenizer, prompts, result, alphas, dataset, prompt_answer_tokens=prompt_answer_tokens)
            best_alpha, surviving = pick_best_alpha(alpha_sweep, KL_THRESHOLD)

            if COMPUTE_PPL:
                ppl_sweep = sweep_alphas_ppl(
                    model, tokenizer, steerer, bare_questions, dataset, result, alphas,
                    max_new_tokens=PPL_MAX_NEW_TOKENS, seed=seed, prompt_answer_tokens=prompt_answer_tokens,
                )
                for a, v in alpha_sweep.items():
                    v["ppl"] = ppl_sweep[a]

            out_result = {
                "estimator": "ger_steer",
                "gamma": hparams["gamma"],
                "k_fraction": hparams["k_fraction"],
                "k": result.k,
                "selected_layers": result.selected_layers,
                "alpha_sweep": {str(a): v for a, v in sorted(alpha_sweep.items())},
                "kl_threshold": KL_THRESHOLD,
                "surviving_alphas": surviving,
                "best_alpha": best_alpha,
                "best_prob_diff": alpha_sweep[best_alpha]["prob_diff"],
                "best_prob_target": alpha_sweep[best_alpha]["prob_target"],
                "best_kl": alpha_sweep[best_alpha]["kl"],
                "best_ppl": alpha_sweep[best_alpha].get("ppl"),
            }
            ppl_str = f"{out_result['best_ppl']:.3f}" if out_result["best_ppl"] is not None else "n/a"
            print(f"  ger_steer            best_alpha={best_alpha:7.2f}  prob_diff={out_result['best_prob_diff']:+.4f}  "
                  f"prob_target={out_result['best_prob_target']:.4f}  kl={out_result['best_kl']:.4f}  ppl={ppl_str}  "
                  f"surviving={surviving}")

            out_dir = os.path.join(
                RESULTS_DIR, "steering_prob_metrics", model_name.replace("/", "_"), f"{dataset}_{noise_type}_seed{seed}",
            )
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, "ger_steer.json")
            with open(out_path, "w") as f:
                json.dump(out_result, f, indent=2, ensure_ascii=False)
            print("  saved ->", out_path)

            all_results[(dataset, seed)] = out_result

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return all_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=ALL_MODELS)
    parser.add_argument("--datasets", nargs="+", default=ALL_DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    full = {}
    for model_name in args.models:
        full[model_name] = run_for_model(model_name, args.datasets, args.seeds)

    out_path = os.path.join(RESULTS_DIR, "steering_prob_metrics", "ger_steer_sweep_index.json")
    index = {
        model_name: {f"{d}_seed{s}": summary for (d, s), summary in res.items()}
        for model_name, res in full.items()
    }
    with open(out_path, "w") as f:
        json.dump(index, f, indent=2, ensure_ascii=False)
    print("saved index ->", out_path)


if __name__ == "__main__":
    main()
