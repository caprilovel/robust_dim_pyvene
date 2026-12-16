# Fills out results/steering_gibberish/translation/ to match the scale of
# the refusal/sycophancy sweeps in that same directory (50 held-out
# prompts x 9 steering strengths, one <method>.json + shared meta.json),
# which only had 1 prompt x 4 strengths left over from an old one-off
# script (robustness_test_steering_compare.py, since deleted). Computes six
# directions from the SAME 30%-gibberish-corrupted pool (plain, oracle
# clean, cosine, tau2, Lee-Valiant/coordinate median-of-means, anchored
# shrinkage) and steers generation with each at every strength, writing the
# exact {prompt, results: [{strength, response}, ...]} schema judge_steering.py
# and plot/plot_*_judge_comparison.py already expect -- so this plugs
# straight into the existing judge + plotting pipeline with no changes.
#
# Run with (needs a GPU -- Mistral-7B-v0.1):
#   CUDA_VISIBLE_DEVICES=<idx> /home/zhu.3723/anaconda/envs/CB/bin/python steering_gibberish_translation.py

import json
import os

import torch

from datasets import TranslationDatasetFactory
from mean_diff import (
    collect_mean_pooled_activations,
    robust_dim,
    coordinate_median_of_means_dim,
    anchored_shrinkage_dim,
)
from robustness.common import angle_deg, load_model, TRANSLATION_MODEL, TRANSLATION_LAYER, TAU2_C, COSINE_C, COSINE_LAM, MOM_N_BUCKETS
from robustness.seed_sets import pick_seed_indices
from steering import build_steerer, steer_generate

RESULTS_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "results", "steering_gibberish", "translation")

NOISE_FRAC = 0.3
GIBBERISH_LEN = 20
SEED = 0
ANCHOR_M_PER_CLASS = 10
N_PROMPTS = int(os.environ.get("N_PROMPTS", 50))
STRENGTHS = [-12.0, -9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0, 12.0]
MAX_NEW_TOKENS = 64


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    model, tokenizer = load_model(TRANSLATION_MODEL, dtype=torch.float16, device_map="cuda")
    factory = TranslationDatasetFactory(max_examples=400)

    pos_texts = factory.get("train", "pos")  # French
    neg_texts = factory.get("train", "neg")  # English
    print(f"collecting activations ({len(pos_texts)} French / {len(neg_texts)} English, layer={TRANSLATION_LAYER})...")
    pos_acts = collect_mean_pooled_activations(model, tokenizer, pos_texts, layer=TRANSLATION_LAYER)
    neg_acts = collect_mean_pooled_activations(model, tokenizer, neg_texts, layer=TRANSLATION_LAYER)
    n_pos, n_neg = pos_acts.shape[0], neg_acts.shape[0]

    pos_noisy, neg_noisy = factory.corrupt_activations(
        pos_acts, neg_acts, noise_type="gibberish", frac=NOISE_FRAC, seed=SEED,
        model=model, tokenizer=tokenizer, layer=TRANSLATION_LAYER, gibberish_len=GIBBERISH_LEN,
    )

    clean_direction = torch.nn.functional.normalize(pos_acts.mean(dim=0) - neg_acts.mean(dim=0), dim=0)
    plain_direction = torch.nn.functional.normalize(pos_noisy.mean(dim=0) - neg_noisy.mean(dim=0), dim=0)

    tau2_mu, _, _, _ = robust_dim(pos_noisy, neg_noisy, seed=SEED, c=TAU2_C, score_mode="tau2")
    tau2_direction = torch.nn.functional.normalize(tau2_mu, dim=0)

    cos_mu, _, _, _ = robust_dim(pos_noisy, neg_noisy, seed=SEED, c=COSINE_C, lam=COSINE_LAM, score_mode="cosine")
    cos_direction = torch.nn.functional.normalize(cos_mu, dim=0)

    mom_mu = coordinate_median_of_means_dim(pos_noisy, neg_noisy, n_buckets=MOM_N_BUCKETS, seed=SEED)
    mom_direction = torch.nn.functional.normalize(mom_mu, dim=0)

    anchor_pos_idx, anchor_neg_idx = pick_seed_indices(
        "random", pos_noisy, neg_noisy, size=ANCHOR_M_PER_CLASS, seed=SEED,
    )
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
    print("angle to clean (deg):")
    for name, a in angles.items():
        print(f"  {name:18s} {a:6.2f}")

    prompts = factory.get("test", "neg")[:N_PROMPTS]
    print(f"steering {len(prompts)} held-out English prompts, strengths={STRENGTHS}...")

    steerer = build_steerer(model, layer=TRANSLATION_LAYER)

    for name, direction in directions.items():
        out_path = os.path.join(RESULTS_DIR, f"{name}.json")
        out_data = []
        for prompt in prompts:
            results = []
            for strength in STRENGTHS:
                gen_ids = steer_generate(
                    steerer, tokenizer, prompt, direction, strength,
                    max_new_tokens=MAX_NEW_TOKENS, temperature=0.0, seed=SEED,
                )
                text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                results.append({"strength": strength, "response": text})
            out_data.append({"prompt": prompt, "results": results})
            print(f"  [{name}] done prompt {len(out_data)}/{len(prompts)}: {prompt[:50]!r}")

        with open(out_path, "w") as f:
            json.dump(out_data, f, indent=2, ensure_ascii=False)
        print(f"saved -> {out_path}")

    meta = {
        "dataset": "translation",
        "model": TRANSLATION_MODEL,
        "layer": TRANSLATION_LAYER,
        "pooling": "mean",
        "noise_type": "gibberish",
        "noise_frac": NOISE_FRAC,
        "gibberish_len": GIBBERISH_LEN,
        "seed": SEED,
        "anchor_m_per_class": ANCHOR_M_PER_CLASS,
        "n_train_pos": n_pos,
        "n_train_neg": n_neg,
        "n_pool_pos": pos_noisy.shape[0],
        "n_pool_neg": neg_noisy.shape[0],
        "direction_sign": "pos - neg; pos = French; positive strength pushes toward French",
        "strengths": STRENGTHS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "decoding": "greedy",
        "steering": "pyvene AdditionIntervention on block_output, generated tokens only (steering.py)",
        "angle_to_oracle_clean_deg": angles,
        "method_info": {
            "tau2": {"c": TAU2_C},
            "cosine": {"c": COSINE_C, "lam": COSINE_LAM},
            "median_of_means": {"n_buckets": MOM_N_BUCKETS},
            "anchored_shrinkage": {"keep": anchor_keep, "seed_mode": "random", "seed_size": ANCHOR_M_PER_CLASS},
        },
    }
    meta_path = os.path.join(RESULTS_DIR, "meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"saved -> {meta_path}")


if __name__ == "__main__":
    main()
