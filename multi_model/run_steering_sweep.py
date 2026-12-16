# Full generation sweep for one (model, dataset, layer, alphas) combination
# -- step 3 of the multi-model pipeline (probe -> steering validation ->
# THIS). Computes all 6 direction estimators under 30% gibberish noise
# (same protocol as the original Mistral/gpt-neo steering_gibberish/
# results) and writes the exact {prompt, results: [{strength, response}]}
# schema judge_steering.py and plot/plot_*_judge_comparison.py expect, so
# a new model's results plug into the existing judge + plotting pipeline
# unchanged.
#
# Layer/alpha for each (model, dataset) are NOT re-derived here -- they
# come from multi_model/MODEL_LAYER_CONFIG.md (probe_layers.py + manual
# steering validation in probe_steering.py). Pass them explicitly via CLI.
#
# Run with (needs a GPU):
#   CUDA_VISIBLE_DEVICES=<idx> /home/zhu.3723/anaconda/envs/CB/bin/python multi_model/run_steering_sweep.py \
#       --model Qwen/Qwen2.5-7B-Instruct --dataset refusal --layer 25 \
#       --alphas -300 -200 -100 -50 0 50 100 200 300 --n-prompts 50

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

from multi_model.dataset_specs import DATASET_SPECS, load_pos_neg_texts
from multi_model.calibrate_c import calibrate_tau2_c, calibrate_cosine_c
from robustness.common import load_model, angle_deg, COSINE_LAM, MOM_N_BUCKETS
from robustness.seed_sets import pick_seed_indices
from mean_diff import (
    collect_activations, collect_mean_pooled_activations, build_collector,
    robust_dim, coordinate_median_of_means_dim, anchored_shrinkage_dim,
)
from steering import build_steerer, steer_generate

NOISE_FRAC = 0.3
GIBBERISH_LEN = 20
ANCHOR_M_PER_CLASS = 10
MAX_NEW_TOKENS = 64


def collect_for_layer(model, tokenizer, texts, layer, extraction):
    if extraction == "mean_pool":
        return collect_mean_pooled_activations(model, tokenizer, texts, layer=layer)
    collector = build_collector(model, layer=layer)
    return collect_activations(collector, tokenizer, texts, unit_location=-1)


def gibberish_activations(model, tokenizer, n, layer, extraction, seed):
    """Random-token-id sequences, same recipe as
    datasets.py's DatasetFactory._random_token_activations, reimplemented
    here since that method is private and tied to a specific factory
    instance's tokenizer vocab assumptions -- this version works for any
    model/tokenizer."""
    gen = torch.Generator().manual_seed(seed)
    vocab_size = tokenizer.vocab_size
    texts = []
    for _ in range(n):
        ids = torch.randint(0, vocab_size, (GIBBERISH_LEN,), generator=gen)
        texts.append(tokenizer.decode(ids, skip_special_tokens=True))
    return collect_for_layer(model, tokenizer, texts, layer, extraction)


def corrupt_with_gibberish(acts, gibberish_acts, frac, seed):
    n = acts.shape[0]
    n_corrupt = int(round(n * frac))
    import random
    rng = random.Random(seed)
    corrupt_idx = rng.sample(range(n), n_corrupt)
    out = acts.clone()
    gib_idx = torch.randperm(gibberish_acts.shape[0], generator=torch.Generator().manual_seed(seed))[:n_corrupt]
    out[corrupt_idx] = gibberish_acts[gib_idx]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True, choices=list(DATASET_SPECS.keys()))
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--alphas", type=float, nargs="+", required=True)
    parser.add_argument("--n-prompts", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    spec = DATASET_SPECS[args.dataset]
    out_dir = args.out_dir or os.path.join(
        os.path.dirname(os.path.dirname(os.path.realpath(__file__))),
        "results", "multi_model_steering",
        args.model.replace("/", "_"), args.dataset,
    )
    os.makedirs(out_dir, exist_ok=True)

    model, tokenizer = load_model(args.model, dtype=torch.float16, device_map="cuda")
    factory, pos_in, neg_in = load_pos_neg_texts(spec, seed=args.seed)
    n_pos, n_neg = len(pos_in), len(neg_in)
    print(f"[{args.model} / {args.dataset}] layer={args.layer} n_pos={n_pos} n_neg={n_neg} extraction={spec.extraction}")

    pos_acts = collect_for_layer(model, tokenizer, pos_in, args.layer, spec.extraction)
    neg_acts = collect_for_layer(model, tokenizer, neg_in, args.layer, spec.extraction)

    gib_pos = gibberish_activations(model, tokenizer, n_pos, args.layer, spec.extraction, seed=args.seed)
    gib_neg = gibberish_activations(model, tokenizer, n_neg, args.layer, spec.extraction, seed=args.seed + 1000)
    pos_noisy = corrupt_with_gibberish(pos_acts, gib_pos, NOISE_FRAC, seed=args.seed)
    neg_noisy = corrupt_with_gibberish(neg_acts, gib_neg, NOISE_FRAC, seed=args.seed + 1)

    clean_direction = torch.nn.functional.normalize(pos_acts.mean(dim=0) - neg_acts.mean(dim=0), dim=0)
    plain_direction = torch.nn.functional.normalize(pos_noisy.mean(dim=0) - neg_noisy.mean(dim=0), dim=0)

    # TAU2_C/COSINE_C (robustness/common.py) are calibrated for Mistral-7B/
    # gpt-neo-1.3B and silently degenerate into near-uniform weighting on
    # other models (see multi_model/calibrate_c.py's module docstring) --
    # calibrate per-model instead of reusing those constants.
    tau2_c = calibrate_tau2_c(pos_noisy, neg_noisy, seed=args.seed)
    cosine_c = calibrate_cosine_c(pos_noisy, neg_noisy, seed=args.seed)
    print(f"  calibrated c: tau2={tau2_c:.4g} cosine={cosine_c:.4g}")

    tau2_mu, w_pos, w_neg, _ = robust_dim(pos_noisy, neg_noisy, seed=args.seed, c=tau2_c, score_mode="tau2")
    tau2_direction = torch.nn.functional.normalize(tau2_mu, dim=0)
    n_eff_tau2_pos = 1.0 / (w_pos ** 2).sum().item()
    n_eff_tau2_neg = 1.0 / (w_neg ** 2).sum().item()

    cos_mu, w_pos_c, w_neg_c, _ = robust_dim(pos_noisy, neg_noisy, seed=args.seed, c=cosine_c, lam=COSINE_LAM, score_mode="cosine")
    cos_direction = torch.nn.functional.normalize(cos_mu, dim=0)
    n_eff_cos_pos = 1.0 / (w_pos_c ** 2).sum().item()
    n_eff_cos_neg = 1.0 / (w_neg_c ** 2).sum().item()

    # Near-uniform N_eff after calibration is not necessarily a bug: if the
    # tau2/cosine SCORE itself doesn't separate clean from corrupted
    # samples on this model/layer/noise-type (a real, previously-documented
    # failure mode -- see CLAUDE.md on tau2 being blind to along-mu
    # displacement), no choice of c can produce informative reweighting.
    # This print is a diagnostic to flag that case for the writeup, not
    # proof of a calibration bug.
    print(f"  tau2   N_eff: pos={n_eff_tau2_pos:.1f}/{n_pos} neg={n_eff_tau2_neg:.1f}/{n_neg}"
          f"{'  <-- near-uniform: tau2 score likely not separating clean/corrupt here' if n_eff_tau2_pos > 0.98 * n_pos else ''}")
    print(f"  cosine N_eff: pos={n_eff_cos_pos:.1f}/{n_pos} neg={n_eff_cos_neg:.1f}/{n_neg}"
          f"{'  <-- near-uniform: cosine score likely not separating clean/corrupt here' if n_eff_cos_pos > 0.98 * n_pos else ''}")

    mom_mu = coordinate_median_of_means_dim(pos_noisy, neg_noisy, n_buckets=MOM_N_BUCKETS, seed=args.seed)
    mom_direction = torch.nn.functional.normalize(mom_mu, dim=0)

    anchor_pos_idx, anchor_neg_idx = pick_seed_indices("random", pos_noisy, neg_noisy, size=ANCHOR_M_PER_CLASS, seed=args.seed)
    anchor_direction, anchor_keep = anchored_shrinkage_dim(pos_noisy, neg_noisy, anchor_pos_idx, anchor_neg_idx)

    directions = {
        "plain_noisy": plain_direction,
        "oracle_clean": clean_direction,
        "cosine": cos_direction,
        "tau2": tau2_direction,
        "median_of_means": mom_direction,
        "anchored_shrinkage": anchor_direction,
    }
    angles = {name: angle_deg(d, clean_direction) for name, d in directions.items()}
    print("  angle to clean (deg):", {k: round(v, 2) for k, v in angles.items()})

    prompts = spec.make_prompts(factory, args.n_prompts)
    print(f"  steering {len(prompts)} prompts, alphas={args.alphas}...")

    steerer = build_steerer(model, layer=args.layer)
    for name, direction in directions.items():
        out_path = os.path.join(out_dir, f"{name}.json")
        out_data = []
        for prompt in prompts:
            results = []
            for alpha in args.alphas:
                gen_ids = steer_generate(
                    steerer, tokenizer, prompt, direction, alpha,
                    max_new_tokens=args.max_new_tokens, temperature=0.0, seed=args.seed,
                )
                text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                results.append({"strength": alpha, "response": text})
            out_data.append({"prompt": prompt, "results": results})
        with open(out_path, "w") as f:
            json.dump(out_data, f, indent=2, ensure_ascii=False)
        print(f"  saved -> {out_path}")

    meta = {
        "dataset": args.dataset,
        "model": args.model,
        "layer": args.layer,
        "pooling": spec.extraction,
        "noise_type": "gibberish",
        "noise_frac": NOISE_FRAC,
        "gibberish_len": GIBBERISH_LEN,
        "seed": args.seed,
        "anchor_m_per_class": ANCHOR_M_PER_CLASS,
        "n_train_pos": n_pos,
        "n_train_neg": n_neg,
        "direction_sign_note": spec.direction_sign_note,
        "strengths": args.alphas,
        "max_new_tokens": args.max_new_tokens,
        "decoding": "greedy",
        "steering": "pyvene AdditionIntervention on block_output, generated tokens only (steering.py)",
        "angle_to_oracle_clean_deg": angles,
        "method_info": {
            "tau2": {"c": tau2_c, "n_eff_pos": n_eff_tau2_pos, "n_eff_neg": n_eff_tau2_neg, "n_pos": n_pos, "n_neg": n_neg},
            "cosine": {"c": cosine_c, "lam": COSINE_LAM, "n_eff_pos": n_eff_cos_pos, "n_eff_neg": n_eff_cos_neg, "n_pos": n_pos, "n_neg": n_neg},
            "median_of_means": {"n_buckets": MOM_N_BUCKETS},
            "anchored_shrinkage": {"keep": anchor_keep, "seed_mode": "random", "seed_size": ANCHOR_M_PER_CLASS},
        },
    }
    meta_path = os.path.join(out_dir, "meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"  saved -> {meta_path}")


if __name__ == "__main__":
    main()
