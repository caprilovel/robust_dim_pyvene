# Does a smaller angle-to-clean actually translate into better real
# steering behavior? robustness_test.py only compares directions by their
# angle to the "clean" direction -- a proxy. This script takes the
# directions computed under cross_lingual-outlier contamination (plain
# mean-diff, robust_dim score_mode="tau2", and score_mode="cosine") and
# uses each one to actually steer generation, same protocol as
# examples.py's run_translation_steering, so the comparison is on the
# thing that actually matters: does the direction still make the model
# produce French when steered with it.

import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from datasets import TranslationDatasetFactory
from mean_diff import collect_mean_pooled_activations, robust_dim
from steering import compare_steering_vectors

MODEL_NAME = "mistralai/Mistral-7B-v0.1"
LAYER = 18
NOISE_FRAC = 0.3
ALPHAS = [0.0, 6.0, 8.0, 9.0]
SEED = 0
TAU2_C = 50.0
COSINE_C = 8000.0
COSINE_LAM = 0.01
RESULTS_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "results")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16, device_map="cuda")
    model.eval()

    factory = TranslationDatasetFactory(max_examples=400)
    target_sents = factory.get("train", "pos")
    source_sents = factory.get("train", "neg")
    print(f"collecting activations ({len(target_sents)} French, {len(source_sents)} English)...")

    pos_acts = collect_mean_pooled_activations(model, tokenizer, target_sents, layer=LAYER)
    neg_acts = collect_mean_pooled_activations(model, tokenizer, source_sents, layer=LAYER)

    pos_noisy, neg_noisy = factory.corrupt_activations(
        pos_acts, neg_acts, noise_type="cross_lingual", frac=NOISE_FRAC, seed=SEED,
        model=model, tokenizer=tokenizer, layer=LAYER,
    )

    clean_direction = torch.nn.functional.normalize(pos_acts.mean(dim=0) - neg_acts.mean(dim=0), dim=0)
    plain_direction = torch.nn.functional.normalize(pos_noisy.mean(dim=0) - neg_noisy.mean(dim=0), dim=0)
    tau2_mu, *_ = robust_dim(pos_noisy, neg_noisy, seed=SEED, c=TAU2_C, score_mode="tau2")
    tau2_direction = torch.nn.functional.normalize(tau2_mu, dim=0)
    cos_mu, *_ = robust_dim(pos_noisy, neg_noisy, seed=SEED, c=COSINE_C, lam=COSINE_LAM, score_mode="cosine")
    cos_direction = torch.nn.functional.normalize(cos_mu, dim=0)

    def angle_deg(u, v):
        cos = torch.clamp(u @ v, -1.0, 1.0)
        return torch.rad2deg(torch.arccos(cos)).item()

    print(f"\nangle to clean (noise_type=cross_lingual, frac={NOISE_FRAC}):")
    print(f"  plain:  {angle_deg(plain_direction, clean_direction):.2f} deg")
    print(f"  tau2:   {angle_deg(tau2_direction, clean_direction):.2f} deg")
    print(f"  cosine: {angle_deg(cos_direction, clean_direction):.2f} deg")
    print(f"  clean itself (reference, 0 by definition): 0.00 deg\n")

    prompts = ["I think the best way to spend a weekend is"]
    directions = {
        "clean": clean_direction,
        "plain_noisy": plain_direction,
        "tau2_noisy": tau2_direction,
        "cosine_noisy": cos_direction,
    }

    records = compare_steering_vectors(
        model, tokenizer,
        directions=directions,
        layer=LAYER,
        prompts=prompts,
        alphas=ALPHAS,
        max_new_tokens=32,
        out_jsonl=os.path.join(RESULTS_DIR, "translation_steering_vs_robustness_method.jsonl"),
    )
    for r in records:
        print(f"[{r.direction_key:16s} alpha={r.alpha:4.1f}] nll={r.continuation_nll:.3f}\n  {r.generation!r}\n")


if __name__ == "__main__":
    main()
