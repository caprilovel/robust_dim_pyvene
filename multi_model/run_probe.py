# Driver: probe every layer of a given model on a given dataset, print the
# top-K layers by held-out accuracy. Step 1 of the multi-model pipeline
# (probe -> shortlist candidate layers -> steering validation -> full
# generation sweep -- see conversation/CLAUDE.md context for why).
#
# Run with (needs a GPU for the 7-9B models):
#   CUDA_VISIBLE_DEVICES=<idx> /home/zhu.3723/anaconda/envs/CB/bin/python multi_model/run_probe.py <model_name> <dataset> [--top-k 5]

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

from multi_model.dataset_specs import DATASET_SPECS, load_pos_neg_texts
from multi_model.probe_layers import probe_model_dataset
from robustness.common import load_model

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), "results", "multi_model_probe")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_name")
    parser.add_argument("dataset", choices=list(DATASET_SPECS.keys()))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--n-probe-examples", type=int, default=80, help="pos/neg examples used for the probe (held out 70/30 train/test internally)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    spec = DATASET_SPECS[args.dataset]
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print(f"loading {args.model_name}...")
    model, tokenizer = load_model(args.model_name, dtype=torch.float16, device_map="cuda")
    n_layers = model.config.num_hidden_layers
    print(f"  num_hidden_layers={n_layers}, hidden_size={model.config.hidden_size}")

    factory, pos_in, neg_in = load_pos_neg_texts(spec, seed=args.seed)
    pos_sample = pos_in[: args.n_probe_examples]
    neg_sample = neg_in[: args.n_probe_examples]
    print(f"probing {len(pos_sample)} pos / {len(neg_sample)} neg examples, extraction={spec.extraction}...")

    accuracies = probe_model_dataset(model, tokenizer, pos_sample, neg_sample, spec.extraction, seed=args.seed)

    ranked = sorted(range(n_layers), key=lambda l: accuracies[l], reverse=True)
    top_k = ranked[: args.top_k]

    print(f"\ntop-{args.top_k} layers by held-out accuracy:")
    for layer in top_k:
        print(f"  layer={layer:3d}  acc={accuracies[layer]:.3f}")

    print("\nfull per-layer accuracy:")
    for layer in range(n_layers):
        marker = " <==" if layer in top_k else ""
        print(f"  layer={layer:3d}  acc={accuracies[layer]:.3f}{marker}")

    out_path = os.path.join(RESULTS_DIR, f"{args.model_name.replace('/', '_')}_{args.dataset}.json")
    with open(out_path, "w") as f:
        json.dump({
            "model": args.model_name,
            "dataset": args.dataset,
            "n_layers": n_layers,
            "extraction": spec.extraction,
            "n_probe_examples": args.n_probe_examples,
            "accuracies": accuracies,
            "top_k_layers": top_k,
        }, f, indent=2)
    print(f"\nsaved -> {out_path}")


if __name__ == "__main__":
    main()
