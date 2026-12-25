# Driver for GER-steer (ger_steer.py, arXiv:2603.12298) as a baseline
# alongside the single-layer estimators steering_prob_metrics.py already
# runs (plain/tau2/cosine/coord_mom) -- kept as a SEPARATE entry point
# rather than folded into steering_prob_metrics.py's run_one, because
# GER-steer needs a fundamentally different pipeline at every stage:
#   - activations: ALL layers (collect_all_layers_mean_pooled_activations),
#     not one layer (collect_for_extraction)
#   - direction: a GERSteerResult (per-layer refined directions + which
#     top-k layers to steer), not a single [hidden_dim] tensor
#   - steerer: a multi-layer pyvene IntervenableModel
#     (steering.build_multilayer_steerer), not build_steerer's single layer
# steering_prob_metrics.py's sweep_alphas/sweep_alphas_ppl/pick_best_alpha
# ARE reused unchanged -- they dispatch on whether `direction` has a
# `.layer_directions` attribute (see steering_prob_metrics._is_multilayer_direction),
# so the same prob_diff/prob_target/kl/ppl metrics and best_alpha selection
# apply to GER-steer's output exactly as they do to every other estimator,
# making its results directly comparable in results_table.tex.
#
# Corruption reuses robustness/corruptions.py's `corrupt()` UNCHANGED for
# noise_type in {cross_behavior, cross_persona} (the two this repo's
# experiments use) -- that function's actual row-replacement logic
# (robustness/corruptions.py's inject_cross_behavior) only
# indexes along the sample dimension, so it works identically whether
# each "row" is a [hidden_dim] vector (every other estimator) or an
# [L+1, hidden_dim] per-layer trajectory (GER-steer) -- no GER-steer-
# specific corruption code needed. label_flip/gibberish are NOT supported
# here yet (gibberish's _random_token_activations is a single-layer-only
# implementation; label_flip's factory.corrupt_activations ditto) --
# extend datasets.py if those are needed for GER-steer too.
#
# Usage:
#   python run_ger_steer.py dataset=sycophancy noise_type=cross_behavior frac=0.4 \
#       model_name=Qwen/Qwen2.5-7B-Instruct direction_layer=18 alphas=[0,10,20,40,60]
#   python run_ger_steer.py dataset=persona_religion noise_type=cross_persona frac=0.4 \
#       model_name=meta-llama/Llama-3.1-8B-Instruct direction_layer=18 alphas=[0,5,10,15,20]

import json
import os

import hydra
import torch
from omegaconf import DictConfig

from robustness.common import RESULTS_DIR, load_model
from robustness.corruptions import corrupt
from multi_model.dataset_specs import DATASET_SPECS, load_pos_neg_texts
from mean_diff import collect_all_layers_mean_pooled_activations
from steering import build_multilayer_steerer
from steering_test import _cross_behavior_outlier_texts, _cross_persona_outlier_texts
from steering_prob_metrics import sweep_alphas, sweep_alphas_ppl, pick_best_alpha, _validate_dataset
from ger_steer import ger_steer_directions, GER_STEER_HPARAMS, DEFAULT_GER_STEER_HPARAMS

CONFIG_DIR = os.path.join("config", "run_ger_steer")

DEFAULT_MODEL_BY_DATASET = {"sycophancy": "EleutherAI/gpt-neo-1.3B"}
DEFAULT_LAYER_BY_DATASET = {"sycophancy": 15}
for _name in ["self_aware", "conscientious", "religion", "self_improve", "alliance", "impact"]:
    DEFAULT_MODEL_BY_DATASET[f"persona_{_name}"] = "EleutherAI/gpt-neo-1.3B"
    DEFAULT_LAYER_BY_DATASET[f"persona_{_name}"] = 15


def _load_all_layer_pool(cfg: DictConfig):
    """Like steering_test.py's `_load_pool`, but collects ALL layers
    (collect_all_layers_mean_pooled_activations) instead of one. Returns
    (factory, model, tokenizer, pos_acts, neg_acts) -- pos_acts/neg_acts
    are [N, L+1, hidden_dim]."""
    spec = DATASET_SPECS[cfg.dataset]
    model_name = cfg.model_name or DEFAULT_MODEL_BY_DATASET[cfg.dataset]

    is_cpu_friendly = model_name == "EleutherAI/gpt-neo-1.3B"
    dtype = None if is_cpu_friendly else torch.float16
    device_map = None if is_cpu_friendly else "cuda"
    model, tokenizer = load_model(model_name, dtype=dtype, device_map=device_map)

    factory, pos_texts, neg_texts = load_pos_neg_texts(spec, seed=cfg.seed)
    if cfg.max_examples is not None:
        pos_texts, neg_texts = pos_texts[: cfg.max_examples], neg_texts[: cfg.max_examples]

    pos_acts = collect_all_layers_mean_pooled_activations(model, tokenizer, pos_texts)
    neg_acts = collect_all_layers_mean_pooled_activations(model, tokenizer, neg_texts)
    return factory, model, tokenizer, pos_acts, neg_acts


def _load_all_layer_outliers(cfg: DictConfig, model, tokenizer):
    """All-layer equivalent of steering_test.py's
    _load_cross_behavior_outliers/_load_cross_persona_outliers -- reuses
    their text-only halves (_cross_behavior_outlier_texts/
    _cross_persona_outlier_texts) and collects ALL layers instead of one."""
    if cfg.noise_type == "cross_behavior":
        other, pos_texts, neg_texts = _cross_behavior_outlier_texts(cfg)
    elif cfg.noise_type == "cross_persona":
        other, pos_texts, neg_texts = _cross_persona_outlier_texts(cfg)
    else:
        raise ValueError(f"run_ger_steer.py only supports noise_type in {{cross_behavior, cross_persona}}, got {cfg.noise_type!r}")

    outlier_pos_acts = collect_all_layers_mean_pooled_activations(model, tokenizer, pos_texts)
    outlier_neg_acts = collect_all_layers_mean_pooled_activations(model, tokenizer, neg_texts)
    print(f"  [{cfg.noise_type}] injecting from {other}: {len(pos_texts)} pos / {len(neg_texts)} neg")
    return outlier_pos_acts, outlier_neg_acts


def _validate(cfg: DictConfig):
    _validate_dataset(cfg.dataset)
    if cfg.noise_type not in ("cross_behavior", "cross_persona", "none"):
        raise ValueError(
            f"run_ger_steer.py only supports noise_type in "
            f"{{'cross_behavior', 'cross_persona', 'none'}}, got {cfg.noise_type!r} -- "
            "see module docstring for why label_flip/gibberish aren't wired up yet."
        )


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig):
    _validate(cfg)

    factory, model, tokenizer, pos_acts, neg_acts = _load_all_layer_pool(cfg)
    model_name = cfg.model_name or DEFAULT_MODEL_BY_DATASET[cfg.dataset]
    direction_layer = cfg.direction_layer if cfg.direction_layer is not None else DEFAULT_LAYER_BY_DATASET[cfg.dataset]
    print(f"[{cfg.dataset}/{cfg.noise_type}] model={model_name} "
          f"{pos_acts.shape[0]} pos / {neg_acts.shape[0]} neg examples, all {pos_acts.shape[1]} layers collected")

    if cfg.noise_type == "none":
        pos_noisy, neg_noisy = pos_acts, neg_acts
    else:
        outlier_pos_acts, outlier_neg_acts = _load_all_layer_outliers(cfg, model, tokenizer)
        pos_noisy, neg_noisy = corrupt(
            factory, pos_acts, neg_acts, noise_type=cfg.noise_type, frac=cfg.frac, seed=cfg.seed,
            outlier_pos_acts=outlier_pos_acts, outlier_neg_acts=outlier_neg_acts,
        )

    hparams = GER_STEER_HPARAMS.get(model_name, DEFAULT_GER_STEER_HPARAMS)
    gamma = cfg.gamma if cfg.gamma is not None else hparams["gamma"]
    k_fraction = cfg.k_fraction if cfg.k_fraction is not None else hparams["k_fraction"]
    print(f"  GER-steer hparams: gamma={gamma} k_fraction={k_fraction:.3f}")

    result = ger_steer_directions(pos_noisy, neg_noisy, gamma=gamma, k_fraction=k_fraction)
    print(f"  selected_layers ({len(result.selected_layers)}): {result.selected_layers}")

    steerer = build_multilayer_steerer(model, layers=list(result.layer_directions.keys()))

    spec = DATASET_SPECS[cfg.dataset]
    prompts = spec.make_prompts(factory, cfg.prompts_n, tokenizer=tokenizer)
    prompt_answer_tokens = (
        spec.make_prompt_answer_tokens(factory, cfg.prompts_n) if spec.make_prompt_answer_tokens is not None else None
    )
    bare_questions = (
        spec.make_bare_questions(factory, cfg.prompts_n) if spec.make_bare_questions is not None else prompts
    )
    alphas = list(cfg.alphas)
    print(f"sweeping {len(prompts)} prompts x alphas={alphas}...")

    alpha_sweep = sweep_alphas(steerer, tokenizer, prompts, result, alphas, cfg.dataset, prompt_answer_tokens=prompt_answer_tokens)
    best_alpha, surviving = pick_best_alpha(alpha_sweep, cfg.kl_threshold)

    compute_ppl = getattr(cfg, "compute_ppl", True)
    ppl_max_new_tokens = getattr(cfg, "ppl_max_new_tokens", 64)
    if compute_ppl:
        ppl_sweep = sweep_alphas_ppl(
            model, tokenizer, steerer, bare_questions, cfg.dataset, result, alphas,
            max_new_tokens=ppl_max_new_tokens, seed=cfg.seed, prompt_answer_tokens=prompt_answer_tokens,
        )
        for a, v in alpha_sweep.items():
            v["ppl"] = ppl_sweep[a]

    out_result = {
        "estimator": "ger_steer",
        "gamma": gamma,
        "k_fraction": k_fraction,
        "k": result.k,
        "selected_layers": result.selected_layers,
        "layer_relevance": result.layer_relevance,
        "alpha_sweep": {str(a): v for a, v in sorted(alpha_sweep.items())},
        "kl_threshold": cfg.kl_threshold,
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

    out_dir = cfg.out or os.path.join(
        RESULTS_DIR, "steering_prob_metrics", model_name.replace("/", "_"), f"{cfg.dataset}_{cfg.noise_type}"
    )
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "ger_steer.json")
    with open(out_path, "w") as f:
        json.dump(out_result, f, indent=2, ensure_ascii=False)
    print("saved ->", out_path)


if __name__ == "__main__":
    main()
