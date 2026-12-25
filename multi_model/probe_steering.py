# Step 2 of the multi-model pipeline: given a shortlist of candidate
# layers (from run_probe.py), actually steer generation at each one with a
# geometric sweep of alpha, so a human can pick the final layer by reading
# real output instead of trusting probe accuracy alone (a layer can score
# well on linear separability yet steer poorly -- wrong alpha scale, or
# collapse to gibberish before the behavior shift is visible).
#
# Run with:
#   CUDA_VISIBLE_DEVICES=<idx> /home/zhu.3723/anaconda/envs/CB/bin/python multi_model/probe_steering.py <model_name> <dataset> --layers 8 13 17 21 25

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

from multi_model.dataset_specs import DATASET_SPECS, load_pos_neg_texts
from robustness.common import load_model
from mean_diff import collect_activations, collect_mean_pooled_activations, build_collector
from steering import build_steerer, steer_generate


def collect_for_layer(model, tokenizer, texts, layer, extraction):
    if extraction == "mean_pool":
        return collect_mean_pooled_activations(model, tokenizer, texts, layer=layer)
    collector = build_collector(model, layer=layer)
    return collect_activations(collector, tokenizer, texts, unit_location=-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_name")
    parser.add_argument("dataset", choices=list(DATASET_SPECS.keys()))
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument("--alphas", type=float, nargs="+", default=None, help="override; default is a token-norm-relative geometric sweep")
    parser.add_argument("--n-prompts", type=int, default=3)
    parser.add_argument("--n-direction-examples", type=int, default=80)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    spec = DATASET_SPECS[args.dataset]
    model, tokenizer = load_model(args.model_name, dtype=torch.float16, device_map="cuda")

    factory, pos_in, neg_in = load_pos_neg_texts(spec, seed=args.seed)
    pos_sample = pos_in[: args.n_direction_examples]
    neg_sample = neg_in[: args.n_direction_examples]
    prompts = spec.make_prompts(factory, args.n_prompts, tokenizer=tokenizer)
    # True iff make_prompts actually chat-rendered via apply_chat_template
    # (persona, when the tokenizer has a chat_template) rather than
    # returning plain text (refusal/sycophancy/translation, or persona on
    # a tokenizer with no chat_template) -- steer_generate's tokenizer(...)
    # call must be told this or it duplicates a literal BOS/special token
    # already embedded in the rendered string (confirmed on Llama-3.1/
    # Gemma-2 -- see steering._tokenize_prompt's docstring).
    is_chat_rendered = args.dataset.startswith("persona_") and getattr(tokenizer, "chat_template", None) is not None

    for layer in args.layers:
        print(f"\n{'='*20} layer={layer} {'='*20}")
        pos_acts = collect_for_layer(model, tokenizer, pos_sample, layer, spec.extraction)
        neg_acts = collect_for_layer(model, tokenizer, neg_sample, layer, spec.extraction)
        direction = torch.nn.functional.normalize(pos_acts.mean(dim=0) - neg_acts.mean(dim=0), dim=0)

        if args.alphas is not None:
            alphas = args.alphas
        else:
            inputs = tokenizer(neg_sample[0], return_tensors="pt").to(model.device)
            out = model(**inputs, output_hidden_states=True)
            token_norm = out.hidden_states[layer + 1][0].norm(dim=-1).mean().item()
            fractions = [-0.3, -0.15, -0.05, 0.0, 0.05, 0.15, 0.3]
            alphas = [round(f * token_norm, 1) for f in fractions]
        print(f"  token_norm-relative alphas: {alphas}")

        steerer = build_steerer(model, layer=layer)
        for prompt in prompts:
            print(f"\n  prompt: {prompt[:70]!r}")
            for alpha in alphas:
                gen_ids = steer_generate(
                    steerer, tokenizer, prompt, direction, alpha,
                    max_new_tokens=args.max_new_tokens, temperature=0.0, seed=args.seed,
                    is_chat_rendered=is_chat_rendered,
                )
                text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                print(f"    alpha={alpha:>9.1f} -> {text[:100]!r}".replace("\n", " "))


if __name__ == "__main__":
    main()
