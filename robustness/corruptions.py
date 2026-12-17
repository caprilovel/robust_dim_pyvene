# Uniform corruption dispatch so a single driver (robustness_test.py) can
# treat "which dataset / which noise type" as CLI hyperparameters, the same
# way robustness/estimators.py's ESTIMATOR_REGISTRY does for the robust
# method. Wraps DatasetFactory.corrupt_activations (datasets.py) --
# see CLAUDE.md's "Noise types" section for what each one means and why
# they have such different implications for which estimator wins:
#   label_flip      -- pos/neg rows swapped with each other (valid
#                      same-domain sample, just mislabeled)
#   cross_lingual   -- rows replaced with a third, unrelated language
#                      (Translation only)
#   gibberish       -- rows replaced with random-token-id sequences
#   cross_behavior  -- rows replaced with the OTHER behavior's real
#                      activations (Refusal/Sycophancy only -- there is no
#                      FLORES-200-style third-language option for these,
#                      so another behavior's real data stands in for "a
#                      genuine out-of-class outlier," the same role
#                      cross_lingual plays for Translation)

import random

import torch

from datasets import TranslationDatasetFactory, RefusalDatasetFactory, SycophancyDatasetFactory, PersonaDatasetFactory
from mean_diff import paired_label_flip
from robustness.common import TRANSLATION_LAYER, BEHAVIOR_LAYER
from multi_model.dataset_specs import PERSONA_SHORT_NAMES

DATASET_FACTORIES = {
    "translation": TranslationDatasetFactory,
    "refusal": RefusalDatasetFactory,
    "sycophancy": SycophancyDatasetFactory,
}
DATASET_FACTORIES.update({f"persona_{name}": PersonaDatasetFactory for name in PERSONA_SHORT_NAMES})

# The other behavior dataset, for cross_behavior noise (Sycophancy rows
# injected into Refusal's pool, and vice versa). Personas have no natural
# 1:1 "other" pairing (six semantically unrelated traits, not two sides of
# one behavior) -- see "cross_persona" below instead, which draws from a
# RANDOM MIX of the other five rather than one fixed partner.
OTHER_BEHAVIOR = {"refusal": "sycophancy", "sycophancy": "refusal"}

# For cross_persona noise: every OTHER persona short name, keyed by one
# persona's short name -- the pool cross_persona draws its per-row outlier
# source from (see _load_cross_persona_outliers / steering_test.py).
OTHER_PERSONAS = {
    name: [other for other in PERSONA_SHORT_NAMES if other != name]
    for name in PERSONA_SHORT_NAMES
}

# Which noise types are valid for a given dataset -- cross_lingual only
# makes sense for Translation (FLORES-200's third-language sentences);
# cross_behavior only makes sense for Refusal/Sycophancy (OTHER_BEHAVIOR);
# cross_persona only makes sense for persona_* (OTHER_PERSONAS);
# label_flip/gibberish are generic (DatasetFactory.GENERIC_NOISE_TYPES) and
# available for personas too (PersonaDatasetFactory inherits them
# unchanged from the base class, same as Refusal/Sycophancy).
NOISE_TYPES_BY_DATASET = {
    "translation": TranslationDatasetFactory.NOISE_TYPES,
    "refusal": RefusalDatasetFactory.GENERIC_NOISE_TYPES + ("cross_behavior",),
    "sycophancy": SycophancyDatasetFactory.GENERIC_NOISE_TYPES + ("cross_behavior",),
}
NOISE_TYPES_BY_DATASET.update({f"persona_{name}": PersonaDatasetFactory.GENERIC_NOISE_TYPES + ("cross_persona",) for name in PERSONA_SHORT_NAMES})

LAYER_BY_DATASET = {
    "translation": TRANSLATION_LAYER,
    "refusal": BEHAVIOR_LAYER,
    "sycophancy": BEHAVIOR_LAYER,
}


def inject_cross_behavior(acts: torch.Tensor, outlier_acts: torch.Tensor, frac: float, seed: int) -> torch.Tensor:
    """Replace `frac` of `acts`' rows with rows from `outlier_acts` (the
    OTHER behavior's activations) -- same mechanics as datasets.py's
    `_corrupt_rows`, reimplemented here since that method is private to
    `DatasetFactory` and cross-behavior injection isn't one of its
    supported noise types."""
    if frac <= 0.0:
        return acts.clone()
    rng = random.Random(seed)
    n = acts.shape[0]
    n_corrupt = int(round(n * frac))
    corrupt_idx = rng.sample(range(n), n_corrupt)
    outlier_idx = rng.sample(range(outlier_acts.shape[0]), n_corrupt)
    out = acts.clone()
    out[corrupt_idx] = outlier_acts[outlier_idx]
    return out


def random_pair(pos_acts: torch.Tensor, neg_acts: torch.Tensor, seed: int):
    """Neither Refusal nor Sycophancy has natural pos[i]/neg[i] pairing
    (unlike Translation's FLORES-200 parallel corpus) -- shuffle pos and
    neg independently, then pair by index, so every paired-difference
    estimator has a d_i to work with. Adds noise the Translation
    experiments don't have (pos[i] and neg[i] aren't two sides of the same
    context), so d_i's variance -- and therefore every paired-difference
    method's effective SNR -- is expected to be worse here than on
    Translation."""
    n = min(pos_acts.shape[0], neg_acts.shape[0])
    rng = torch.Generator().manual_seed(seed)
    pos_idx = torch.randperm(pos_acts.shape[0], generator=rng)[:n]
    rng2 = torch.Generator().manual_seed(seed + 1)
    neg_idx = torch.randperm(neg_acts.shape[0], generator=rng2)[:n]
    return pos_acts[pos_idx], neg_acts[neg_idx]


def corrupt(factory, pos_acts: torch.Tensor, neg_acts: torch.Tensor, noise_type: str, frac: float, seed: int,
            model=None, tokenizer=None, layer: int = None, extraction: str = "mean_pool", paired: bool = False,
            outlier_pos_acts: torch.Tensor = None, outlier_neg_acts: torch.Tensor = None):
    """Applies `noise_type` corruption at level `frac` to (pos_acts,
    neg_acts). `paired=True` uses `paired_label_flip` instead of
    `factory.corrupt_activations(..., "label_flip")` for label_flip noise
    -- required by paired-difference estimators (whitened_em_dim and
    friends), which need pos[i]/neg[i] to stay a meaningful pair (see
    mean_diff.py's `paired_label_flip` docstring for why the generic
    row-swap corruption breaks that invariant). Only label_flip has this
    distinction -- cross_lingual/gibberish/cross_behavior already corrupt
    by row replacement, which preserves pairing either way.

    `noise_type="cross_behavior"` requires `outlier_pos_acts`/
    `outlier_neg_acts` -- the OTHER behavior's clean activations, since
    this noise type isn't something `factory.corrupt_activations` (scoped
    to one dataset) can produce on its own; `robustness_test.py` collects
    these alongside the main pool when `noise_type == "cross_behavior"`.

    `noise_type="cross_persona"` reuses this exact same `outlier_pos_acts`/
    `outlier_neg_acts` plumbing -- the caller (steering_test.py's
    `_load_cross_persona_outliers`) is responsible for pre-building those
    tensors as a RANDOM MIX across the other five personas (not one fixed
    partner, since personas have no natural 1:1 pairing -- see
    OTHER_PERSONAS). From this function's point of view cross_behavior and
    cross_persona are identical: "replace frac of my rows with rows drawn
    from whatever outlier pool the caller handed me."
    """
    if paired and noise_type == "label_flip":
        return paired_label_flip(pos_acts, neg_acts, frac=frac, seed=seed)

    if noise_type in ("cross_behavior", "cross_persona"):
        assert outlier_pos_acts is not None and outlier_neg_acts is not None, (
            f"noise_type={noise_type!r} requires outlier_pos_acts/outlier_neg_acts"
        )
        pos_noisy = inject_cross_behavior(pos_acts, outlier_pos_acts, frac=frac, seed=seed)
        neg_noisy = inject_cross_behavior(neg_acts, outlier_neg_acts, frac=frac, seed=seed + 1)
        return pos_noisy, neg_noisy

    return factory.corrupt_activations(
        pos_acts, neg_acts, noise_type=noise_type, frac=frac, seed=seed,
        model=model, tokenizer=tokenizer, layer=layer, extraction=extraction,
    )
