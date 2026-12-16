# Visualizes English/French/Russian sentence representations (mean-pooled
# hidden states from mistralai/Mistral-7B-v0.1 layer 18, the same
# collect_mean_pooled_activations pipeline used by the translation
# robustness experiments) from a variance/robustness angle, using
# FLORES-200's line-aligned eng_Latn/fra_Latn/rus_Cyrl devtest files.
#
# Produces four figures in results/:
#   1. lang_feature_distribution_pca.png       -- 2D PCA scatter with 1-sigma
#      covariance ellipses per language (which group is more spread out /
#      more anisotropic).
#   2. lang_projection_variance.png            -- each point's projection
#      onto the clean English->French DiM direction, as a violin/histogram:
#      the Fisher-style discriminability ratio (mu_fr-mu_en)^2 /
#      (var_fr+var_en) along that one axis is the real "is this direction
#      robust" number -- a direction with heavy within-group variance along
#      itself is exactly the direction an outlier can most easily rotate.
#   3. lang_covariance_eigenspectrum.png        -- eigenvalues of each
#      language's within-group covariance matrix (top 50), log scale: the
#      more concentrated/anisotropic this spectrum, the less stable a plain
#      mean estimate is, independent of any injected noise (see
#      results/translation_robustness_report.md's curse-of-dimensionality
#      discussion for why this matters at d~4096/n~300).
#   4. lang_noise_variance_before_after.png     -- same projection-variance
#      view as (2), but for English vs. French only, before and after
#      injecting label_flip/cross_lingual/gibberish noise at frac=0.3 via
#      TranslationDatasetFactory.corrupt_activations -- shows how each noise
#      type inflates (or doesn't) the within-group variance along the
#      estimated direction.
#
# Usage: CUDA_VISIBLE_DEVICES=0 python plot_lang_feature_distribution.py

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from datasets import TranslationDatasetFactory
from mean_diff import collect_mean_pooled_activations

MODEL_NAME = "mistralai/Mistral-7B-v0.1"
LAYER = 18
MAX_EXAMPLES = 300
NOISE_FRAC = 0.3
SEED = 0
RESULTS_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "results")

LANGS = {
    "English": "eng_Latn",
    "French": "fra_Latn",
    "Russian": "rus_Cyrl",
}
COLORS = {"English": "#4C72B0", "French": "#DD8452", "Russian": "#55A868"}


def plot_pca_with_ellipses(acts_by_lang):
    all_acts = torch.cat([acts_by_lang[name] for name in LANGS], dim=0).float().cpu().numpy()
    labels = np.concatenate([np.full(acts_by_lang[name].shape[0], name) for name in LANGS])

    mean = all_acts.mean(axis=0, keepdims=True)
    centered = all_acts - mean
    _, S, Vt = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ Vt[:2].T
    explained = (S[:2] ** 2) / (S ** 2).sum()

    fig, ax = plt.subplots(figsize=(7, 6))
    for name in LANGS:
        mask = labels == name
        pts = coords[mask]
        ax.scatter(pts[:, 0], pts[:, 1], s=18, alpha=0.6, label=name, color=COLORS[name], edgecolors="none")

        cov = np.cov(pts.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals, eigvecs = eigvals[order], eigvecs[:, order]
        angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
        width, height = 2 * np.sqrt(eigvals)  # 1-sigma ellipse
        ell = Ellipse(pts.mean(axis=0), width, height, angle=angle,
                      facecolor="none", edgecolor=COLORS[name], linewidth=2, linestyle="--")
        ax.add_patch(ell)

    ax.set_xlabel(f"PC1 ({explained[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({explained[1]*100:.1f}% var)")
    ax.set_title(f"Mistral-7B layer {LAYER} mean-pooled activations\nEnglish vs. French vs. Russian (FLORES-200), 1-sigma ellipses")
    ax.legend(frameon=False)
    fig.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "lang_feature_distribution_pca.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


def fisher_ratio(proj_a, proj_b):
    mu_a, mu_b = proj_a.mean(), proj_b.mean()
    var_a, var_b = proj_a.var(), proj_b.var()
    return (mu_a - mu_b) ** 2 / (var_a + var_b)


def plot_projection_variance(acts_by_lang):
    en, fr, ru = acts_by_lang["English"].float(), acts_by_lang["French"].float(), acts_by_lang["Russian"].float()

    pairs = {
        "English -> French": (en, fr),
        "English -> Russian": (en, ru),
        "French -> Russian": (fr, ru),
    }

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=False)
    for ax, (title, (a, b)) in zip(axes, pairs.items()):
        direction = torch.nn.functional.normalize(b.mean(dim=0) - a.mean(dim=0), dim=0)
        proj_a = (a @ direction).numpy()
        proj_b = (b @ direction).numpy()
        ratio = fisher_ratio(proj_a, proj_b)

        name_a, name_b = title.split(" -> ")
        parts = ax.violinplot([proj_a, proj_b], showmeans=True, showextrema=True)
        for pc, color in zip(parts["bodies"], [COLORS[name_a], COLORS[name_b]]):
            pc.set_facecolor(color)
            pc.set_alpha(0.6)
        ax.set_xticks([1, 2])
        ax.set_xticklabels([name_a, name_b])
        ax.set_title(f"{title}\nFisher ratio = {ratio:.2f}")
        ax.set_ylabel("projection onto DiM direction")

    fig.suptitle("Within-group variance along each pairwise DiM direction\n(low Fisher ratio = direction is fragile -- within-group spread swamps the between-group gap)")
    fig.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "lang_projection_variance.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


def plot_covariance_eigenspectrum(acts_by_lang, top_k=50):
    fig, ax = plt.subplots(figsize=(7, 5))
    for name in LANGS:
        acts = acts_by_lang[name].float().cpu().numpy()
        centered = acts - acts.mean(axis=0, keepdims=True)
        cov = np.cov(centered.T)
        eigvals = np.linalg.eigvalsh(cov)[::-1]
        eigvals = np.clip(eigvals[:top_k], 1e-8, None)
        ax.plot(np.arange(1, len(eigvals) + 1), eigvals, label=name, color=COLORS[name], marker="o", markersize=3)

    ax.set_yscale("log")
    ax.set_xlabel("eigenvalue rank")
    ax.set_ylabel("eigenvalue (log scale)")
    ax.set_title(f"Within-group covariance eigenspectrum (top {top_k})\nmore concentrated spectrum = more anisotropic = less stable mean estimate")
    ax.legend(frameon=False)
    fig.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "lang_covariance_eigenspectrum.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


def plot_noise_variance_before_after(factory, acts_by_lang, model, tokenizer):
    en, fr = acts_by_lang["English"].float(), acts_by_lang["French"].float()
    noise_types = ["label_flip", "cross_lingual", "gibberish"]

    fig, axes = plt.subplots(1, len(noise_types) + 1, figsize=(4.5 * (len(noise_types) + 1), 4.5), sharey=False)

    def _panel(ax, pos_acts, neg_acts, title):
        direction = torch.nn.functional.normalize(pos_acts.mean(dim=0) - neg_acts.mean(dim=0), dim=0)
        proj_pos = (pos_acts @ direction).numpy()
        proj_neg = (neg_acts @ direction).numpy()
        ratio = fisher_ratio(proj_pos, proj_neg)
        parts = ax.violinplot([proj_neg, proj_pos], showmeans=True, showextrema=True)
        for pc, color in zip(parts["bodies"], [COLORS["English"], COLORS["French"]]):
            pc.set_facecolor(color)
            pc.set_alpha(0.6)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["English", "French"])
        ax.set_title(f"{title}\nFisher ratio = {ratio:.2f}")

    _panel(axes[0], fr, en, "clean (no noise)")

    for ax, noise_type in zip(axes[1:], noise_types):
        kwargs = dict(frac=NOISE_FRAC, seed=SEED)
        if noise_type in ("gibberish", "cross_lingual"):
            kwargs.update(model=model, tokenizer=tokenizer, layer=LAYER)
        device = next(model.parameters()).device
        fr_noisy, en_noisy = factory.corrupt_activations(fr.to(device), en.to(device), noise_type=noise_type, **kwargs)
        _panel(ax, fr_noisy.cpu(), en_noisy.cpu(), f"{noise_type} (frac={NOISE_FRAC})")

    axes[0].set_ylabel("projection onto DiM direction")
    fig.suptitle("English/French projection variance before vs. after injecting noise\n(does the noise type actually inflate within-group variance along the estimated direction?)")
    fig.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "lang_noise_variance_before_after.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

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
        acts_by_lang[name] = collect_mean_pooled_activations(model, tokenizer, sents, layer=LAYER).cpu()

    cache_path = os.path.join(RESULTS_DIR, "lang_acts_cache.pt")
    torch.save({name: acts.float() for name, acts in acts_by_lang.items()}, cache_path)
    print(f"cached activations to {cache_path}")

    plot_pca_with_ellipses(acts_by_lang)
    plot_projection_variance(acts_by_lang)
    plot_covariance_eigenspectrum(acts_by_lang)
    plot_noise_variance_before_after(factory, acts_by_lang, model, tokenizer)


if __name__ == "__main__":
    main()
