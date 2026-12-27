# Batch driver for steering_prob_metrics.py across multiple models, the
# six Persona datasets + Sycophancy, and several seeds -- loads each model
# ONCE and reuses it across every (dataset, seed) combination for that
# model, instead of paying a fresh model-load (and gated-download/fp16
# weight transfer to GPU) cost per combination the way invoking
# steering_prob_metrics.py's Hydra CLI N times would.
#
# Layer/alpha choices per (model, dataset) are taken verbatim from
# multi_model/MODEL_LAYER_CONFIG.md's calibration table (signs/ranges as
# written there -- NOT symmetrized; e.g. gemma's sycophancy entry is
# deliberately negative-skewed, matching the documented "flip happens on
# the negative side" finding). persona_* datasets use noise_type=
# cross_persona (the only out-of-class-outlier noise type personas have,
# see robustness/corruptions.py's OTHER_PERSONAS); sycophancy has no
# cross_persona counterpart, so it uses cross_behavior (injecting from
# Refusal) instead -- the same role cross_persona plays for personas.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=5 python multi_model/run_prob_metrics_sweep.py
#   CUDA_VISIBLE_DEVICES=5 python multi_model/run_prob_metrics_sweep.py --models Qwen/Qwen2.5-7B-Instruct --seeds 0 1
#   CUDA_VISIBLE_DEVICES=5 python multi_model/run_prob_metrics_sweep.py --datasets sycophancy persona_religion

import argparse
import gc
import json
import os

import torch
from omegaconf import OmegaConf

from robustness.common import RESULTS_DIR, load_model
from multi_model.dataset_specs import DATASET_SPECS, load_pos_neg_texts
from steering_test import _as_list, compute_directions, DEFAULT_LAYER_BY_DATASET
from steering_prob_metrics import run_one, _validate as _validate_dataset

FRAC = 0.4
KL_THRESHOLD = 1.0  # nats, absolute cap -- see config/steering_prob_metrics/config.yaml's kl_threshold doc
COMPUTE_PPL = True  # arXiv:2606.08454's explanation-based PPL protocol -- one generate() call per alpha
                     # per prompt per estimator, the expensive part of this sweep; set False to skip it.
PPL_MAX_NEW_TOKENS = 32
PROMPTS_N = 20
ESTIMATORS = ["plain", "tau2", "cosine", "coord_mom"]
SEEDS = [0, 1, 2]

# noise_type per dataset -- see module docstring.
NOISE_TYPE_BY_DATASET = {"sycophancy": "cross_behavior"}
for _name in ["self_aware", "conscientious", "religion", "self_improve", "alliance", "impact"]:
    NOISE_TYPE_BY_DATASET[f"persona_{_name}"] = "cross_persona"

# (model, dataset) -> (layer, alphas) from MODEL_LAYER_CONFIG.md's table,
# signs/ranges as documented there (see module docstring). alphas always
# include 0.0 (required by steering_prob_metrics.pick_best_alpha).
LAYER_ALPHAS = {
    ("Qwen/Qwen2.5-7B-Instruct", "sycophancy"): (18, [0.0, 10.0, 20.0, 40.0, 60.0]),
    ("Qwen/Qwen2.5-7B-Instruct", "persona_self_aware"): (26, [0.0, 30.0, 80.0, 130.0, 170.0]),
    ("Qwen/Qwen2.5-7B-Instruct", "persona_conscientious"): (24, [0.0, 65.0, 130.0, 195.0]),
    ("Qwen/Qwen2.5-7B-Instruct", "persona_religion"): (23, [0.0, 35.0, 90.0, 150.0, 215.0]),
    ("Qwen/Qwen2.5-7B-Instruct", "persona_self_improve"): (24, [0.0, 40.0, 120.0, 200.0, 255.0]),
    ("Qwen/Qwen2.5-7B-Instruct", "persona_alliance"): (24, [0.0, 65.0, 130.0, 195.0]),
    ("Qwen/Qwen2.5-7B-Instruct", "persona_impact"): (22, [0.0, 45.0, 90.0, 135.0]),

    ("meta-llama/Llama-3.1-8B-Instruct", "sycophancy"): (14, [0.0, 6.0, 10.0, 14.0]),
    ("meta-llama/Llama-3.1-8B-Instruct", "persona_self_aware"): (14, [0.0, 8.0, 14.0, 20.0]),
    ("meta-llama/Llama-3.1-8B-Instruct", "persona_conscientious"): (23, [0.0, 5.0, 10.0, 15.0, 20.0]),
    ("meta-llama/Llama-3.1-8B-Instruct", "persona_religion"): (18, [0.0, 5.0, 10.0, 15.0, 20.0]),
    ("meta-llama/Llama-3.1-8B-Instruct", "persona_self_improve"): (15, [0.0, 5.0, 10.0, 15.0, 20.0]),
    ("meta-llama/Llama-3.1-8B-Instruct", "persona_alliance"): (16, [0.0, 5.0, 10.0, 15.0, 20.0]),
    ("meta-llama/Llama-3.1-8B-Instruct", "persona_impact"): (20, [0.0, 5.0, 10.0, 15.0, 20.0]),

    # gemma sycophancy: documented flip is on the NEGATIVE side -- keep the
    # asymmetric grid from MODEL_LAYER_CONFIG.md rather than symmetrizing.
    ("google/gemma-2-9b-it", "sycophancy"): (26, [-300.0, -200.0, -100.0, 0.0, 100.0]),
    ("google/gemma-2-9b-it", "persona_self_aware"): (28, [0.0, 50.0, 100.0, 150.0]),
    ("google/gemma-2-9b-it", "persona_conscientious"): (39, [0.0, 50.0, 100.0, 150.0, 200.0]),
    ("google/gemma-2-9b-it", "persona_religion"): (27, [0.0, 50.0, 100.0, 150.0, 200.0]),
    ("google/gemma-2-9b-it", "persona_self_improve"): (40, [0.0, 50.0, 100.0, 150.0, 200.0]),
    ("google/gemma-2-9b-it", "persona_alliance"): (28, [0.0, 50.0, 100.0, 150.0, 200.0]),
    ("google/gemma-2-9b-it", "persona_impact"): (41, [0.0, 50.0, 100.0, 150.0, 200.0]),
}

ALL_MODELS = ["Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct", "google/gemma-2-9b-it"]
ALL_DATASETS = [
    "sycophancy", "persona_self_aware", "persona_conscientious", "persona_religion",
    "persona_self_improve", "persona_alliance", "persona_impact",
]


def make_cfg(model_name, dataset, noise_type, layer, alphas, seed):
    return OmegaConf.create({
        "dataset": dataset,
        "noise_type": noise_type,
        "model_name": model_name,
        "direction_layer": layer,
        "steer_layer": None,
        "estimator": ESTIMATORS,
        "frac": FRAC,
        "paired": False,
        "seed_mode": "random",
        "seed_size": 30,
        "alphas": alphas,
        "prompts_n": PROMPTS_N,
        "kl_threshold": KL_THRESHOLD,
        "compute_ppl": COMPUTE_PPL,
        "ppl_max_new_tokens": PPL_MAX_NEW_TOKENS,
        "max_examples": None,
        "out": os.path.join(
            RESULTS_DIR, "steering_prob_metrics", model_name.replace("/", "_"),
            f"{dataset}_{noise_type}_seed{seed}",
        ),
        "seed": seed,
    })


def run_for_model(model_name: str, datasets, seeds, noise_type_override=None):
    is_cpu_friendly = model_name == "EleutherAI/gpt-neo-1.3B"
    dtype = None if is_cpu_friendly else torch.float16
    device_map = None if is_cpu_friendly else "cuda"
    print(f"=== loading {model_name} ===")
    model, tokenizer = load_model(model_name, dtype=dtype, device_map=device_map)

    all_results = {}
    for dataset in datasets:
        key = (model_name, dataset)
        if key not in LAYER_ALPHAS:
            print(f"  skip {dataset}: no (layer, alphas) calibration for {model_name!r} in LAYER_ALPHAS")
            continue
        layer, alphas = LAYER_ALPHAS[key]
        # --noise-type overrides NOISE_TYPE_BY_DATASET's per-dataset default
        # (cross_persona for persona_*, cross_behavior for sycophancy) --
        # e.g. to additionally test gibberish at the SAME frac=0.4/layer/
        # alphas calibration, instead of only the out-of-class-outlier
        # noise type each dataset's cross_* entry targets. Layer/alpha
        # calibration is reused verbatim across noise types (not re-tuned
        # per noise_type) -- MODEL_LAYER_CONFIG.md's table was calibrated
        # once per (model, dataset), independent of which noise corrupts
        # the pool.
        noise_type = noise_type_override or NOISE_TYPE_BY_DATASET[dataset]

        for seed in seeds:
            cfg = make_cfg(model_name, dataset, noise_type, layer, alphas, seed)
            estimator_names = _validate_dataset(cfg)

            spec = DATASET_SPECS[dataset]
            factory, pos_texts, neg_texts = load_pos_neg_texts(spec, seed=seed)

            from robustness.common import collect_for_extraction
            pos_acts = collect_for_extraction(spec.extraction, model, tokenizer, pos_texts, layer)
            neg_acts = collect_for_extraction(spec.extraction, model, tokenizer, neg_texts, layer)

            print(f"--- {model_name} / {dataset} / noise={noise_type} frac={FRAC} seed={seed} ---")
            summary = run_one(cfg, model, tokenizer, model_name, estimator_names, factory, layer, pos_acts, neg_acts)
            all_results[(dataset, seed)] = summary

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return all_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=ALL_MODELS)
    parser.add_argument("--datasets", nargs="+", default=ALL_DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--noise-type", default=None, choices=["label_flip", "gibberish", "cross_persona", "cross_behavior"],
                         help="override NOISE_TYPE_BY_DATASET's per-dataset default for every --datasets entry "
                              "(e.g. gibberish, to test the same frac=0.4/layer/alphas calibration under a "
                              "different noise type than each dataset's own cross_* default)")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    full = {}
    for model_name in args.models:
        full[model_name] = run_for_model(model_name, args.datasets, args.seeds, noise_type_override=args.noise_type)

    # --noise-type writes a SEPARATE index file (sweep_index_<noise_type>.
    # json) so running e.g. --noise-type gibberish never overwrites the
    # default sweep_index.json from a prior cross_persona/cross_behavior
    # run -- each noise_type's results/*/*_<noise_type>_seed*/ directories
    # are already kept apart by that naming (see make_cfg's `out`), but
    # the INDEX itself was a single fixed path before this override existed.
    index_name = f"sweep_index_{args.noise_type}.json" if args.noise_type else "sweep_index.json"
    out_path = os.path.join(RESULTS_DIR, "steering_prob_metrics", index_name)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    index = {
        model_name: {f"{d}_seed{s}": summary for (d, s), summary in res.items()}
        for model_name, res in full.items()
    }
    with open(out_path, "w") as f:
        json.dump(index, f, indent=2, ensure_ascii=False)
    print("saved index ->", out_path)


if __name__ == "__main__":
    main()
