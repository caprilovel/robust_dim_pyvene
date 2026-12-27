# Driver for RepE's LAT estimator (mean_diff.py's lat_dim, registry key
# "lat" in robustness/estimators.py -- "Representation Engineering: A
# Top-Down Approach to AI Transparency", Zou et al. 2023, arXiv:2310.01405,
# Sec. 3.1.2 "Reading Vector" via PCA) across the same 18 (model, behavior,
# noise_type) combinations as angular_steering/ger_steer/linear_act -- see
# results/baseline_steering/{gibberish,crossdomain}/<model>/<behavior>/.
#
# Unlike Linear-AcT/angular_steering/ger_steer, RepE's LAT direction is
# structurally IDENTICAL in how it's applied to every other estimator in
# this repo (plain_noisy/oracle_clean/cosine/tau2/median_of_means/
# anchored_shrinkage): it's a single unit direction vector, steered
# additively via alpha*direction at one layer (steering.build_steerer /
# steer_generate, same mechanism, same alpha scale). The only thing that's
# different about LAT is HOW the direction is estimated (PCA on sign-
# flipped paired differences instead of a mean/robust-mean) -- see
# lat_dim's docstring. That means RepE's strengths are directly comparable
# on the SAME alpha axis as the other 6 additive methods, unlike Linear-
# AcT's lambda or angular_steering's theta -- no separate axis needed when
# plotting.
#
# "lat" is a PAIRED_ESTIMATOR (robustness/estimators.py): needs pos[i]/
# neg[i] to be a meaningful pair. steering_test.py's compute_directions
# already handles this (random_pair for non-translation datasets; FLORES-
# 200 translation pairing is already meaningful) -- this script reuses
# that function directly rather than reimplementing pairing logic.
#
# Pool reconstruction follows steering_kl.py's exact convention: same
# seed=0, same frac/noise_type/layer read from each setting's existing
# meta.json (results/multi_model_steering[_crossdomain]/<model>/<behavior>/
# meta.json), so the corrupted pool this script fits "lat" on is identical
# to what the other 6 additive methods were fit on.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=1 python run_repe.py --all
#   CUDA_VISIBLE_DEVICES=1 python run_repe.py --model meta-llama/Llama-3.1-8B-Instruct --behavior translation --noise-type gibberish

import argparse
import gc
import json
import os

import torch

from robustness.common import angle_deg, collect_for_extraction, load_model
from multi_model.dataset_specs import DATASET_SPECS, load_pos_neg_texts
from steering_test import compute_directions
from steering import build_steerer, steer_generate

REPO_ROOT = os.path.dirname(os.path.realpath(__file__))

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
MAX_NEW_TOKENS = 64


class _Cfg:
    """Minimal stand-in for steering_test.py's Hydra DictConfig -- only the
    fields _load_pool/compute_directions actually read (see steering_kl.py's
    identical pattern, which this mirrors)."""
    pass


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
    strengths = ref_meta["strengths"]
    assert seed == 0, f"unexpected seed {seed!r} in {ref_dir}/meta.json -- this script hardcodes seed=0 to match"

    out_dir = os.path.join(REPO_ROOT, "results", "baseline_steering", noise_type_key, model_dir, behavior)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "lat.json")
    if os.path.exists(out_path):
        print(f"  skip {out_path} (already exists)")
        return

    print(f"=== {model_dir}/{behavior}/{noise_type_key} (RepE/LAT) layer={layer} noise_type={noise_type} frac={frac} ===")
    spec = DATASET_SPECS[behavior]
    is_cpu_friendly = model_name == "EleutherAI/gpt-neo-1.3B"
    dtype = None if is_cpu_friendly else torch.float16
    device_map = None if is_cpu_friendly else "cuda"
    model, tokenizer = load_model(model_name, dtype=dtype, device_map=device_map)

    factory, pos_texts, neg_texts = load_pos_neg_texts(spec, seed=seed)
    pos_acts = collect_for_extraction(spec.extraction, model, tokenizer, pos_texts, layer)
    neg_acts = collect_for_extraction(spec.extraction, model, tokenizer, neg_texts, layer)

    cfg = _Cfg()
    cfg.dataset = behavior
    cfg.noise_type = noise_type
    cfg.frac = frac
    cfg.seed = seed
    cfg.max_examples = None
    cfg.paired = False
    cfg.seed_mode = "random"
    cfg.seed_size = 30

    directions, clean_direction = compute_directions(cfg, ["lat"], factory, model, tokenizer, layer, pos_acts, neg_acts)
    direction = directions["lat"]
    angle = angle_deg(direction, clean_direction)
    print(f"  lat angle_to_clean={angle:.2f}deg")

    # prompts_n isn't recorded as a plain int in meta.json (it's a free-text
    # note referencing the sibling dir) -- every existing results/*/meta.json
    # run used 50 prompts (see CLAUDE.md / each dir's own file).
    prompts = spec.make_prompts(factory, 50, tokenizer=tokenizer)
    is_chat_rendered = behavior.startswith("persona_") and getattr(tokenizer, "chat_template", None) is not None

    steerer = build_steerer(model, layer=layer)
    prompt_entries = []
    for prompt in prompts:
        prompt_results = []
        for alpha in strengths:
            gen_ids = steer_generate(
                steerer, tokenizer, prompt, direction, alpha,
                max_new_tokens=MAX_NEW_TOKENS, temperature=0.0, seed=seed,
                is_chat_rendered=is_chat_rendered,
            )
            text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            prompt_results.append({"strength": alpha, "response": text})
        prompt_entries.append({"prompt": prompt, "results": prompt_results})
        print(f"  [{prompt[:50]!r}] done ({len(strengths)} strengths)")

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
    existing_meta.setdefault("prompts", f"the same 50 prompts, in the same order, as the other "
                              f"methods' files in results/{out_dir_name}/{model_dir}/{behavior}")
    existing_meta.setdefault("same_setting_other_methods", f"results/{out_dir_name}/{model_dir}/{behavior}")
    existing_meta.setdefault("methods", {})
    existing_meta["methods"]["lat"] = {
        "method": "RepE LAT (Representation Engineering, arXiv:2310.01405, Sec. 3.1.2 'Reading Vector'), "
                  "mean_diff.py's lat_dim",
        "pooling": spec.extraction,
        "layer": layer,
        "estimator": "PCA (top principal component) of sign-flipped paired differences pos[i]-neg[i], "
                     "sign-corrected to agree with plain mean-diff's orientation",
        "steering": "pyvene AdditionIntervention on block_output, generated tokens only (steering.py) -- "
                     "SAME additive alpha*direction mechanism and alpha scale as plain_noisy/oracle_clean/"
                     "cosine/tau2/median_of_means/anchored_shrinkage in this directory",
        "strengths": strengths,
        "strength_unit": "alpha (same additive scale as the other 6 single-layer methods in this directory)",
        "angle_to_oracle_clean_deg": angle,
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
