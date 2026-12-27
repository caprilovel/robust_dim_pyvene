# Driver for Linear-AcT (activation_transport.py) across the same 18
# (model, behavior, noise_type) combinations the other baseline_steering
# methods (angular_steering, ger_steer) were run on -- see
# results/baseline_steering/{gibberish,crossdomain}/<model>/<behavior>/.
#
# Unlike angular_steering/ger_steer (whose original generation scripts no
# longer exist in this repo -- see steering_kl.py's module docstring),
# Linear-AcT's estimator (activation_transport.py) IS fully implemented
# here; this script is the missing driver that fits it on each setting's
# exact corrupted pool (reconstructed identically to steering_kl.py's
# compute_kl_for_dir: same seed=0, same frac/noise_type read from each
# dir's meta.json) and generates with it.
#
# Strength parameter: Linear-AcT's lambda in [0,1] is ALREADY a bounded,
# model/method-agnostic strength (0=identity, 1=full per-dimension
# transport -- see activation_transport.py's module docstring), unlike
# angular_steering's theta or ger_steer's alpha, so this script sweeps a
# fixed lambda grid directly rather than needing ger_steer's KL-calibration
# dance against the single-layer alpha methods.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=4 python run_linear_act.py --all
#   CUDA_VISIBLE_DEVICES=4 python run_linear_act.py --model meta-llama/Llama-3.1-8B-Instruct --behavior translation --noise-type gibberish

import argparse
import gc
import json
import os

import torch

from robustness.common import load_model, collect_for_extraction
from robustness.corruptions import corrupt
from multi_model.dataset_specs import DATASET_SPECS, load_pos_neg_texts
from activation_transport import linear_act_fit, build_linear_act_steerer
from steering import _tokenize_prompt

REPO_ROOT = os.path.dirname(os.path.realpath(__file__))

# (output_dir_name, default noise_type/frac if meta.json is missing -- see
# steering_kl.py's identical table; translation's crossdomain noise_type is
# "cross_lingual" not "cross_behavior", read from meta.json per-dir instead
# of hardcoded here to stay correct for that case).
NOISE_TYPE_DIRS = {
    "gibberish": "multi_model_steering",
    "crossdomain": "multi_model_steering_crossdomain",
}
MODELS = [
    "Qwen/Qwen2.5-7B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
    "google/gemma-2-9b-it",
]
BEHAVIORS = ["refusal", "sycophancy", "translation"]
LAMBDA_GRID = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
MAX_NEW_TOKENS = 64
PROMPTS_N = 50


@torch.no_grad()
def _steer_generate_no_source(steerer, tokenizer, prompt, max_new_tokens, is_chat_rendered=False):
    """Like steering.steer_generate, but for a steerer whose intervention
    is a pure function of `base` with nothing to pass as a source (e.g.
    LinearActIntervention/angular_steering's RotationIntervention,
    is_source_constant=True) -- no source_representations, no alpha to
    multiply in (the strength is already baked into the steerer at
    construction, see activation_transport.build_linear_act_steerer).
    lambda=0 steerers still go through steerer.generate rather than
    model.generate directly, since (1-0)*base + 0*transported == base
    exactly (activation_transport.py's module docstring: lambda=0 is a
    true structural no-op), so this never needs steer_generate's
    alpha==0.0 special case."""
    model = steerer.model
    inputs = _tokenize_prompt(tokenizer, prompt, is_chat_rendered=is_chat_rendered).to(model.device)
    gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    _, out = steerer.generate(base=inputs, intervene_on_prompt=False, **gen_kwargs)
    out = out[0] if isinstance(out, list) else out
    return out[0, inputs["input_ids"].shape[1]:]


def run_one(model_name: str, behavior: str, noise_type_key: str):
    out_dir_name = NOISE_TYPE_DIRS[noise_type_key]
    model_dir = model_name.replace("/", "_")
    ref_dir = os.path.join(REPO_ROOT, "results", out_dir_name, model_dir, behavior)
    with open(os.path.join(ref_dir, "meta.json")) as f:
        ref_meta = json.load(f)
    layer = ref_meta["layer"]
    noise_type = ref_meta["noise_type"]
    frac = ref_meta["noise_frac"]
    seed = ref_meta["seed"]
    assert seed == 0, f"unexpected seed {seed!r} in {ref_dir}/meta.json -- this script hardcodes seed=0 to match"

    out_dir = os.path.join(REPO_ROOT, "results", "baseline_steering", noise_type_key, model_dir, behavior)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "linear_act.json")
    if os.path.exists(out_path):
        print(f"  skip {out_path} (already exists)")
        return

    print(f"=== {model_dir}/{behavior}/{noise_type_key} (Linear-AcT) layer={layer} noise_type={noise_type} frac={frac} ===")
    spec = DATASET_SPECS[behavior]
    is_cpu_friendly = model_name == "EleutherAI/gpt-neo-1.3B"
    dtype = None if is_cpu_friendly else torch.float16
    device_map = None if is_cpu_friendly else "cuda"
    model, tokenizer = load_model(model_name, dtype=dtype, device_map=device_map)

    factory, pos_texts, neg_texts = load_pos_neg_texts(spec, seed=seed)
    pos_acts = collect_for_extraction(spec.extraction, model, tokenizer, pos_texts, layer)
    neg_acts = collect_for_extraction(spec.extraction, model, tokenizer, neg_texts, layer)

    outlier_pos_acts = outlier_neg_acts = None
    if noise_type == "cross_behavior":
        from robustness.corruptions import OTHER_BEHAVIOR
        other = OTHER_BEHAVIOR[behavior]
        other_spec = DATASET_SPECS[other]
        _, other_pos_texts, other_neg_texts = load_pos_neg_texts(other_spec, seed=seed)
        outlier_pos_acts = collect_for_extraction(other_spec.extraction, model, tokenizer, other_pos_texts, layer)
        outlier_neg_acts = collect_for_extraction(other_spec.extraction, model, tokenizer, other_neg_texts, layer)
        print(f"  [cross_behavior] injecting from {other}: {len(other_pos_texts)} pos / {len(other_neg_texts)} neg")

    pos_noisy, neg_noisy = corrupt(
        factory, pos_acts, neg_acts, noise_type=noise_type, frac=frac, seed=seed,
        model=model, tokenizer=tokenizer, layer=layer, extraction=spec.extraction,
        outlier_pos_acts=outlier_pos_acts, outlier_neg_acts=outlier_neg_acts,
    )

    params = linear_act_fit(pos_noisy, neg_noisy, direction="neg_to_pos")

    prompts = spec.make_prompts(factory, PROMPTS_N, tokenizer=tokenizer)
    is_chat_rendered = behavior.startswith("persona_") and getattr(tokenizer, "chat_template", None) is not None

    prompt_entries = []
    for prompt in prompts:
        prompt_results = []
        for lam in LAMBDA_GRID:
            steerer = build_linear_act_steerer(model, layer=layer, params=params, lam=lam)
            gen_ids = _steer_generate_no_source(steerer, tokenizer, prompt, MAX_NEW_TOKENS, is_chat_rendered=is_chat_rendered)
            text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            prompt_results.append({"strength": lam, "response": text})
        prompt_entries.append({"prompt": prompt, "results": prompt_results})
        print(f"  [{prompt[:50]!r}] done ({len(LAMBDA_GRID)} lambdas)")

    with open(out_path, "w") as f:
        json.dump(prompt_entries, f, indent=2, ensure_ascii=False)
    print(f"  saved -> {out_path}")

    meta_path = os.path.join(out_dir, "meta.json")
    existing_meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            existing_meta = json.load(f)
    existing_meta.setdefault("dataset", behavior)
    existing_meta.setdefault("model", model_name)
    existing_meta.setdefault("noise_type", noise_type)
    existing_meta.setdefault("noise_frac", frac)
    existing_meta.setdefault("seed", seed)
    existing_meta.setdefault("max_new_tokens", MAX_NEW_TOKENS)
    existing_meta.setdefault("decoding", "greedy")
    existing_meta.setdefault("prompts", f"the same {PROMPTS_N} prompts, in the same order, as the other "
                              f"methods' files in results/{out_dir_name}/{model_dir}/{behavior}")
    existing_meta.setdefault("same_setting_other_methods", f"results/{out_dir_name}/{model_dir}/{behavior}")
    existing_meta.setdefault("methods", {})
    existing_meta["methods"]["linear_act"] = {
        "method": "Linear-AcT (Linear Activation Transport, arXiv:2410.23054), activation_transport.py",
        "pooling": spec.extraction,
        "layer": layer,
        "direction": "neg_to_pos (transports neg-leaning activations toward the pos distribution, same "
                     "target as every additive estimator's +alpha*direction)",
        "steering": "activation_transport.LinearActIntervention: h' = (1-lambda)*h + lambda*(omega*h+beta), "
                     "per-dimension affine map, applied at block_output on generated tokens only",
        "strengths": LAMBDA_GRID,
        "strength_unit": "lambda in [0,1] (0=identity/unsteered, 1=full per-dimension optimal-transport map)",
    }
    with open(meta_path, "w") as f:
        json.dump(existing_meta, f, indent=2, ensure_ascii=False)
    print(f"  saved -> {meta_path}")

    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="one of MODELS, e.g. Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--behavior", default=None, choices=BEHAVIORS)
    parser.add_argument("--noise-type", default=None, choices=list(NOISE_TYPE_DIRS))
    parser.add_argument("--all", action="store_true", help="run every (model, behavior, noise_type) combination")
    args = parser.parse_args()

    if args.all:
        combos = [(m, b, nt) for m in MODELS for b in BEHAVIORS for nt in NOISE_TYPE_DIRS]
    else:
        assert args.model and args.behavior and args.noise_type, "pass --model/--behavior/--noise-type, or --all"
        combos = [(args.model, args.behavior, args.noise_type)]

    for model_name, behavior, noise_type_key in combos:
        run_one(model_name, behavior, noise_type_key)


if __name__ == "__main__":
    main()
