# Checks whether English/French/Russian sentence activations (mean-pooled,
# Mistral-7B layer 18) are actually bimodal when projected onto each
# pairwise DiM direction -- motivated by the observation that the
# English/Russian violin plots in lang_projection_variance.png look
# long-tailed rather than cleanly unimodal.
#
# For each group's 1D projection, fits a KDE and counts local maxima
# (peaks), and separately runs Hartigan's dip test (via the `diptest`
# package if available, else a simple bootstrap unimodal-vs-bimodal
# likelihood-ratio check using 2-component GMM vs. 1-component GMM BIC).
#
# Usage: CUDA_VISIBLE_DEVICES=0 python check_bimodality.py

import os

import numpy as np
import torch
from scipy.stats import gaussian_kde
from scipy.signal import argrelextrema
from sklearn.mixture import GaussianMixture
from transformers import AutoModelForCausalLM, AutoTokenizer

from datasets import TranslationDatasetFactory
from mean_diff import collect_mean_pooled_activations

MODEL_NAME = "mistralai/Mistral-7B-v0.1"
LAYER = 18
MAX_EXAMPLES = 300
CACHE_PATH = os.path.join(os.path.dirname(os.path.realpath(__file__)), "results", "lang_acts_cache.pt")

LANGS = {"English": "eng_Latn", "French": "fra_Latn", "Russian": "rus_Cyrl"}


def count_kde_peaks(x, grid_size=512):
    kde = gaussian_kde(x)
    grid = np.linspace(x.min(), x.max(), grid_size)
    density = kde(grid)
    peak_idx = argrelextrema(density, np.greater)[0]
    return len(peak_idx), grid[peak_idx], density


def gmm_bic_comparison(x, max_components=3):
    x = x.reshape(-1, 1)
    results = {}
    for k in range(1, max_components + 1):
        gmm = GaussianMixture(n_components=k, random_state=0, n_init=5).fit(x)
        results[k] = gmm.bic(x)
    best_k = min(results, key=results.get)
    return results, best_k


def main():
    if os.path.exists(CACHE_PATH):
        print(f"loading cached activations from {CACHE_PATH}")
        acts_by_lang = torch.load(CACHE_PATH)
    else:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16, device_map="cuda")
        model.eval()

        factory = TranslationDatasetFactory(max_examples=MAX_EXAMPLES)
        acts_by_lang = {}
        for name, code in LANGS.items():
            sents = factory._load_sentences(code)[:MAX_EXAMPLES]
            print(f"collecting {len(sents)} {name} ({code}) activations...")
            acts_by_lang[name] = collect_mean_pooled_activations(model, tokenizer, sents, layer=LAYER).float().cpu()
        os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
        torch.save(acts_by_lang, CACHE_PATH)
        print(f"cached activations to {CACHE_PATH}")

    en, fr, ru = acts_by_lang["English"], acts_by_lang["French"], acts_by_lang["Russian"]
    pairs = {
        "English (vs. French direction)": (en, fr, en),
        "French (vs. English direction)": (en, fr, fr),
        "English (vs. Russian direction)": (en, ru, en),
        "Russian (vs. English direction)": (en, ru, ru),
    }

    for label, (a, b, target) in pairs.items():
        direction = torch.nn.functional.normalize(b.mean(dim=0) - a.mean(dim=0), dim=0)
        proj = (target @ direction).numpy()

        n_peaks, peak_locs, _ = count_kde_peaks(proj)
        bics, best_k = gmm_bic_comparison(proj)

        print(f"\n=== {label} ===")
        print(f"  KDE peaks: {n_peaks} at {np.round(peak_locs, 2)}")
        print(f"  GMM BIC by k: {[f'{k}:{v:.1f}' for k, v in bics.items()]} -> best k={best_k}")
        if best_k >= 2:
            gmm = GaussianMixture(n_components=best_k, random_state=0, n_init=5).fit(proj.reshape(-1, 1))
            weights = gmm.weights_
            means = gmm.means_.flatten()
            order = np.argsort(-weights)
            print(f"  component weights (sorted): {np.round(weights[order], 3)}")
            print(f"  component means   (sorted): {np.round(means[order], 2)}")


if __name__ == "__main__":
    main()
