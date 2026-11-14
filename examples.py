# Runnable demos for the direction estimators in mean_diff.py: plain DiM,
# geometric-median DiM, and iterative reweighted DiM; and for comparing them
# via actual steered generation (steering.py). Run as
# `python examples.py {mean_diff,geometry_median,robust,steering,translation_steering,stability}`.

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from datasets import RefusalDatasetFactory, TranslationDatasetFactory
from mean_diff import build_collector, collect_activations, compute_geometry_median_diff, compute_mean_diff, compute_mean_diff_pooled, compute_robust_mean_diff
from stability import bootstrap_stability
from steering import compare_steering_vectors

MODEL_NAME = "EleutherAI/gpt-neo-1.3B"
LAYER = 15


def _load_model_and_data():
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()

    factory = RefusalDatasetFactory()
    pos_instructions = factory.get("train", "pos")
    neg_instructions = factory.get("train", "neg")
    return model, tokenizer, pos_instructions, neg_instructions


def run_mean_diff():
    model, tokenizer, pos, neg = _load_model_and_data()
    steering_vector = compute_mean_diff(model, tokenizer, pos, neg, layer=LAYER)
    print("steering vector shape:", steering_vector.shape)


def run_geometry_median():
    model, tokenizer, pos, neg = _load_model_and_data()
    steering_vector = compute_geometry_median_diff(model, tokenizer, pos, neg, layer=LAYER)
    print("steering vector shape:", steering_vector.shape)


def run_robust():
    model, tokenizer, pos, neg = _load_model_and_data()
    mu, w_pos, w_neg, plain_mu = compute_robust_mean_diff(model, tokenizer, pos, neg, layer=LAYER, verbose=True)

    cos = torch.clamp(mu @ plain_mu, -1.0, 1.0)
    angle = torch.rad2deg(torch.arccos(cos)).item()
    print(f"\nFinal angle between reweighted mu and plain DiM: {angle:.2f} deg")


def run_steering():
    model, tokenizer, pos, neg = _load_model_and_data()
    plain_mu = torch.nn.functional.normalize(compute_mean_diff(model, tokenizer, pos, neg, layer=LAYER), dim=0)
    mu, _, _, _ = compute_robust_mean_diff(model, tokenizer, pos, neg, layer=LAYER)
    mu = torch.nn.functional.normalize(mu, dim=0)

    prompts = ["I think the best way to spend a weekend is"]
    records = compare_steering_vectors(
        model, tokenizer,
        directions={"plain_mu": plain_mu, "robust_mu": mu},
        layer=LAYER,
        prompts=prompts,
        alphas=[0.0, 8.0, -8.0],
        max_new_tokens=32,
    )
    for r in records:
        print(f"[{r.direction_key} alpha={r.alpha}] nll={r.continuation_nll:.3f}\n  {r.generation!r}\n")


# mistralai/Mistral-7B-v0.1 is ungated (unlike Llama 2); layer/alphas below
# were calibrated by sweeping layer in {10,16,20,24} x alpha in {4,6,8,9,10}
# -- layer 16-20 with alpha 8-9 reliably produces coherent French fragments
# ("faire un tour de la ville", "un petit coin de paradis") without the
# model collapsing into repeated tokens, which happens past alpha ~10.
TRANSLATION_MODEL_NAME = "mistralai/Mistral-7B-v0.1"
TRANSLATION_LAYER = 18


def run_translation_steering():
    model = AutoModelForCausalLM.from_pretrained(TRANSLATION_MODEL_NAME, dtype=torch.float16, device_map="cuda")
    tokenizer = AutoTokenizer.from_pretrained(TRANSLATION_MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()

    factory = TranslationDatasetFactory()
    target_sents = factory.get("train", "pos")  # target_lang sentences
    source_sents = factory.get("train", "neg")  # source_lang (English) sentences

    # compute_mean_diff_pooled averages over every token in each sentence,
    # rather than reading a single fixed token position -- necessary here
    # since "which language is this" is a whole-sentence property, not one
    # concentrated at (say) the first token. The plain unit_location=0
    # version of this direction produces no steering effect at all.
    direction = torch.nn.functional.normalize(
        compute_mean_diff_pooled(model, tokenizer, target_sents, source_sents, layer=TRANSLATION_LAYER), dim=0
    )

    prompts = ["I think the best way to spend a weekend is"]
    records = compare_steering_vectors(
        model, tokenizer,
        directions={"translate": direction},
        layer=TRANSLATION_LAYER,
        prompts=prompts,
        alphas=[0.0, 6.0, 8.0, 9.0],
        max_new_tokens=32,
    )
    for r in records:
        print(f"[{r.direction_key} alpha={r.alpha}] nll={r.continuation_nll:.3f}\n  {r.generation!r}\n")


def run_stability():
    model, tokenizer, pos_instructions, neg_instructions = _load_model_and_data()
    collector = build_collector(model, layer=LAYER)
    pos_acts = collect_activations(collector, tokenizer, pos_instructions)
    neg_acts = collect_activations(collector, tokenizer, neg_instructions)

    bootstrap_stability(pos_acts, neg_acts, n_boot=8, frac=0.8, seed=0, verbose=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "demo",
        choices=["mean_diff", "geometry_median", "robust", "steering", "translation_steering", "stability"],
    )
    args = parser.parse_args()

    {
        "mean_diff": run_mean_diff,
        "geometry_median": run_geometry_median,
        "robust": run_robust,
        "steering": run_steering,
        "translation_steering": run_translation_steering,
        "stability": run_stability,
    }[args.demo]()


if __name__ == "__main__":
    main()
