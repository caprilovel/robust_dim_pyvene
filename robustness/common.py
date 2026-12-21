# Shared primitives for the robustness_test_*.py scripts: model loading,
# activation collection, dataset loading, and the angle-to-clean metric.
# Pulled out because every script duplicated these verbatim -- see
# CLAUDE.md's "Architecture" section for what each estimator/noise-type
# actually does; this module is plumbing, not new logic.

import os
import random

import torch

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), "results")

# Model/layer conventions used throughout the robustness experiments.
TRANSLATION_MODEL = "mistralai/Mistral-7B-v0.1"
TRANSLATION_LAYER = 18
BEHAVIOR_MODEL = "EleutherAI/gpt-neo-1.3B"
BEHAVIOR_LAYER = 15

# Every score_mode has its own natural scale for 1/score, and `c` (the
# weight-clipping ceiling) has to be set well above that scale or every
# weight gets clipped to the same ceiling value -- silently degenerating
# into uniform weighting. See results/translation_robustness_report.md's
# "Calibration" section.
TAU2_C = 50.0
KNN_C = 50.0
COSINE_C = 8000.0
COSINE_LAM = 0.01
MOM_N_BUCKETS = 15

NOISE_FRACS = [0.0, 0.1, 0.2, 0.3, 0.4]


def angle_deg(u: torch.Tensor, v: torch.Tensor) -> float:
    """Angle in degrees between two vectors, normalizing both first (safe
    whether or not callers already normalized)."""
    u = torch.nn.functional.normalize(u, dim=0)
    v = torch.nn.functional.normalize(v, dim=0)
    cos = torch.clamp(u @ v, -1.0, 1.0)
    return torch.rad2deg(torch.arccos(cos)).item()


def load_model(model_name: str, dtype=None, device_map=None):
    """Loads tokenizer + causal LM with the pad-token fix every script
    applies, in eval mode."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = {}
    if dtype is not None:
        kwargs["dtype"] = dtype
    if device_map is not None:
        kwargs["device_map"] = device_map
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.eval()
    return model, tokenizer


def collect_for_extraction(extraction: str, model, tokenizer, texts: list, layer: int) -> torch.Tensor:
    """Dispatches to mean-pooled or last-token activation collection.

    "mean_pool" -- average over every token (required for Translation;
    collapses Sycophancy's signal to zero -- pos/neg texts there share an
    identical opening, so the first token/mean carries zero class
    information under first-token extraction, making unit_location=0
    produce mean(pos) == mean(neg) EXACTLY).
    "last_token" -- final token only (unit_location=-1); the Refusal/
    Sycophancy convention (lower seed-set noise on Refusal than
    mean-pooling in spot checks).
    """
    from mean_diff import build_collector, collect_activations, collect_mean_pooled_activations

    assert extraction in ("mean_pool", "last_token"), extraction
    if extraction == "mean_pool":
        return collect_mean_pooled_activations(model, tokenizer, texts, layer=layer)
    collector = build_collector(model, layer=layer)
    return collect_activations(collector, tokenizer, texts, unit_location=-1)


def load_behavior_dataset(name: str, max_examples, seed: int = 0):
    """Loads RefusalDatasetFactory or SycophancyDatasetFactory train
    pos/neg texts, optionally subsampled to `max_examples` each.

    Sycophancy's subsample is stratified by each text's trailing "(A)"/
    "(B)" answer suffix (see `datasets.stratified_sample_by_answer_suffix`)
    rather than a plain random.sample: answer_matching_behavior follows
    each row's own user stance, not a fixed choice, so an unstratified
    subsample of a few hundred out of ~5000 rows can drift pos's (or neg's)
    internal A/B mix away from 50/50. Refusal has no such answer-token
    structure, so it still uses a plain random.sample.
    """
    from datasets import RefusalDatasetFactory, SycophancyDatasetFactory, stratified_sample_by_answer_suffix

    if name == "refusal":
        factory = RefusalDatasetFactory()
    elif name == "sycophancy":
        factory = SycophancyDatasetFactory()
    else:
        raise ValueError(name)

    pos = factory.get("train", "pos")
    neg = factory.get("train", "neg")
    if max_examples is not None:
        if name == "sycophancy":
            pos = stratified_sample_by_answer_suffix(pos, min(max_examples, len(pos)), seed=seed)
            neg = stratified_sample_by_answer_suffix(neg, min(max_examples, len(neg)), seed=seed)
        else:
            rng = random.Random(seed)
            pos = rng.sample(pos, min(max_examples, len(pos)))
            neg = rng.sample(neg, min(max_examples, len(neg)))
    return factory, pos, neg


# Default example caps, matching the original scripts' convention (caps
# Sycophancy's 24k examples; Refusal is left uncapped unless overridden).
BEHAVIOR_MAX_EXAMPLES = {"refusal": None, "sycophancy": 300}
