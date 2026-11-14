# Noise-robustness test for the translation direction: does `robust_dim`
# (iteratively reweighted DiM, under various score_modes) or
# `coordinate_median_of_means_dim` stay closer to the clean-data direction
# than plain mean-diff when the pos/neg pool is corrupted?
#
# Noise injection lives on `TranslationDatasetFactory.corrupt_activations`
# (see datasets.py) so it's reusable outside this script; this script just
# sweeps noise fractions and compares estimators. Three noise types are
# supported via --noise-type (see results/translation_robustness_report.md
# for why the distinction matters -- a method that handles one can fail
# badly on another):
#   label_flip     -- pos/neg rows swapped with each other (the "noise" is
#                     a valid same-domain sample, just mislabeled)
#   cross_lingual  -- rows replaced with sentences in a third, unrelated
#                     language (genuine out-of-class content)
#   gibberish      -- rows replaced with random-token-id sequences
#                     (maximally out-of-distribution content)
#
# Procedure for a given noise type:
#   1. Collect mean-pooled activations once for the clean (unflipped)
#      pos/neg pools (expensive: one forward pass per sentence).
#   2. Compute the "clean" direction (frac=0) with plain mean-diff -- the
#      reference everything else is measured against.
#   3. For each frac, corrupt that fraction of the pool (reusing the
#      cached clean activations, so the model only runs once per noise
#      type regardless of how many fracs are swept).
#   4. Compute plain mean-diff, every `robust_dim` score_mode, and
#      `coordinate_median_of_means_dim` from the noisy pool, and report
#      each one's angle to the clean direction.
#
# A method is "more robust" here if its angle-to-clean grows more slowly
# as frac increases -- but see results/translation_robustness_report.md's
# "Angle vs. real steering effect" section: this angle is a proxy, not a
# substitute for checking actual steering output quality.

import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from datasets import TranslationDatasetFactory
from mean_diff import collect_mean_pooled_activations, robust_dim, coordinate_median_of_means_dim

MODEL_NAME = "mistralai/Mistral-7B-v0.1"
LAYER = 18
NOISE_FRACS = [0.0, 0.1, 0.2, 0.3, 0.4]
SEED = 0

# Every score_mode has its own natural scale for 1/score, and `c` (the
# weight-clipping ceiling) has to be set well above that scale or every
# weight gets clipped to the same ceiling value -- silently degenerating
# into uniform weighting. See results/translation_robustness_report.md's
# "Calibration" section: this was gotten wrong more than once by just
# trying the default c=5.0 from the refusal/sycophancy use case.
TAU2_C = 50.0
KNN_C = 50.0
COSINE_C = 8000.0
COSINE_LAM = 0.01
MOM_N_BUCKETS = 15

RESULTS_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "results")
OUT_FILENAME = {
    "label_flip": "translation_robustness_label_flip.json",
    "cross_lingual": "translation_robustness_cross_lingual.json",
    "gibberish": "translation_robustness_gibberish.json",
}


def _angle_deg(u: torch.Tensor, v: torch.Tensor) -> float:
    cos = torch.clamp(torch.nn.functional.normalize(u, dim=0) @ torch.nn.functional.normalize(v, dim=0), -1.0, 1.0)
    return torch.rad2deg(torch.arccos(cos)).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise-type", choices=TranslationDatasetFactory.NOISE_TYPES, required=True)
    parser.add_argument("--max-examples", type=int, default=400)
    parser.add_argument("--out", default=None, help="defaults to results/translation_robustness_<noise-type>.json")
    args = parser.parse_args()

    out_path = args.out or os.path.join(RESULTS_DIR, OUT_FILENAME[args.noise_type])
    os.makedirs(RESULTS_DIR, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16, device_map="cuda")
    model.eval()

    factory = TranslationDatasetFactory(max_examples=args.max_examples)
    target_sents = factory.get("train", "pos")
    source_sents = factory.get("train", "neg")
    n = len(target_sents)
    print(f"[{args.noise_type}] collecting activations for {n} target / {len(source_sents)} source sentences...")

    pos_acts = collect_mean_pooled_activations(model, tokenizer, target_sents, layer=LAYER)
    neg_acts = collect_mean_pooled_activations(model, tokenizer, source_sents, layer=LAYER)

    clean_direction = torch.nn.functional.normalize(pos_acts.mean(dim=0) - neg_acts.mean(dim=0), dim=0)

    rows = []
    for frac in NOISE_FRACS:
        pos_noisy, neg_noisy = factory.corrupt_activations(
            pos_acts, neg_acts, noise_type=args.noise_type, frac=frac, seed=SEED,
            model=model, tokenizer=tokenizer, layer=LAYER,
        )

        plain_direction = torch.nn.functional.normalize(pos_noisy.mean(dim=0) - neg_noisy.mean(dim=0), dim=0)
        plain_angle = _angle_deg(plain_direction, clean_direction)

        tau2_mu, tau2_w_pos, tau2_w_neg, _ = robust_dim(pos_noisy, neg_noisy, seed=SEED, c=TAU2_C)
        tau2_angle = _angle_deg(tau2_mu, clean_direction)
        tau2_n_eff_pos = 1.0 / (tau2_w_pos ** 2).sum().item()

        knn_mu, knn_w_pos, knn_w_neg, _ = robust_dim(pos_noisy, neg_noisy, seed=SEED, c=KNN_C, score_mode="knn")
        knn_angle = _angle_deg(knn_mu, clean_direction)
        knn_n_eff_pos = 1.0 / (knn_w_pos ** 2).sum().item()

        cos_mu, cos_w_pos, cos_w_neg, _ = robust_dim(pos_noisy, neg_noisy, seed=SEED, c=COSINE_C, lam=COSINE_LAM, score_mode="cosine")
        cos_angle = _angle_deg(cos_mu, clean_direction)
        cos_n_eff_pos = 1.0 / (cos_w_pos ** 2).sum().item()

        mom_dir = coordinate_median_of_means_dim(pos_noisy, neg_noisy, n_buckets=MOM_N_BUCKETS, seed=SEED)
        mom_angle = _angle_deg(mom_dir, clean_direction)

        row = {
            "frac": frac,
            "plain_angle_to_clean_deg": plain_angle,
            "robust_tau2_angle_to_clean_deg": tau2_angle,
            "robust_knn_angle_to_clean_deg": knn_angle,
            "robust_cosine_angle_to_clean_deg": cos_angle,
            "coordinate_mom_angle_to_clean_deg": mom_angle,
            "n_eff_pos_tau2": tau2_n_eff_pos,
            "n_eff_pos_knn": knn_n_eff_pos,
            "n_eff_pos_cosine": cos_n_eff_pos,
            "n_pos": n,
            "n_neg": len(source_sents),
        }
        rows.append(row)
        print(
            f"frac={frac:.2f}  plain={plain_angle:6.2f}deg  "
            f"tau2={tau2_angle:6.2f}deg  knn={knn_angle:6.2f}deg  cosine={cos_angle:6.2f}deg  coord_mom={mom_angle:6.2f}deg  "
            f"Neff_pos(tau2/knn/cosine)={tau2_n_eff_pos:.0f}/{knn_n_eff_pos:.0f}/{cos_n_eff_pos:.0f} of {n}"
        )

    with open(out_path, "w") as f:
        json.dump({"model": MODEL_NAME, "layer": LAYER, "noise_type": args.noise_type, "rows": rows}, f, indent=2)
    print("saved ->", out_path)


if __name__ == "__main__":
    main()
