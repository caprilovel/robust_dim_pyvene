from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch

# --- Steering-output quality metrics ------------------------------------------
#
# `steering.compare_steering_vectors` only scores generations with
# continuation NLL under the unsteered model -- a fluency/coherence proxy,
# not a measure of whether steering actually produced the target language or
# a good translation. Literature on language-direction steering with
# FLORES-200 (see chat history / arxiv 2605.23036, 2609.16967) standardly
# adds two further automatic metrics on top of that proxy:
#   - language-adherence rate via a fastText language-ID classifier (did the
#     generation actually come out in the target language at all)
#   - COMET translation-quality score (given the same source prompt/sentence,
#     is the generation a good translation of it, not just "is it French")
# Both are implemented here as thin wrappers so `robustness_test_steering_
# compare.py` (or any other steering comparison) can attach them to
# `steering.SteeringRecord`s without duplicating model-loading boilerplate.

# --- DiM angle-sweep diagnostic ----------------------------------------------
#
# Ported from the sibling dim_angle_analysis repo
# (test_dim_angle_generic.py + common.fit_tan2_c / fit_dim_angle_c.py).
#
# Plain DiM is mu_hat = normalize(mean(pos) - mean(neg)), estimated from a
# finite sample. As the sample size n grows, mu_hat should converge to the
# "true" population direction, rotating less and less. This module answers:
# how fast does that rotation shrink, and is the decay consistent with i.i.d.
# sampling noise (rotation^2 ~ 1/n) or does it flag a heterogeneous pool
# (e.g. subgroup structure) where more samples don't help as expected?
#
# Two ways to measure the rotation at a given n:
#   - mode="full": angle between an n-subsample's DiM direction and the
#     FULL-POOL DiM direction. Biased as n approaches the pool size (the
#     subsample and the full-pool direction share most of their samples).
#   - mode="split_half" (default, recommended): angle between TWO DISJOINT
#     n-subsamples drawn from the same pool, so max usable n is
#     pool_size // 2. Never compares a subsample against itself. Under a
#     small-angle approximation, the single-estimate-to-true-direction angle
#     theta satisfies E[split_half_angle] ~= sqrt(2) * E[theta], which lets
#     us fit tan^2(theta_single) ~= C/n without ever knowing the true
#     direction -- C is an effective inverse-SNR for this (model, dataset).


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _angle_between(u: np.ndarray, v: np.ndarray) -> float:
    cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    cos = np.clip(cos, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


@dataclass
class AngleSweepRow:
    n: int
    min: float
    max: float
    mean: float
    median: float
    std: float
    p5: float
    p95: float


def dim_angle_sweep(
    pos: torch.Tensor,
    neg: torch.Tensor,
    mode: str = "split_half",
    n_min: int = 1,
    n_max: int = 500,
    n_trials: int = 200,
    log_points: int = 0,
    seed: int = 42,
) -> List[AngleSweepRow]:
    """For a range of sample sizes n, repeatedly subsample pos/neg and
    measure how much the resulting DiM direction rotates (see module
    docstring for `mode`). Returns one `AngleSweepRow` per n, with summary
    statistics (mean/median/std/percentiles) of the rotation angle (in
    degrees) across `n_trials` random subsamples.
    """
    assert mode in ("full", "split_half")

    pos_acts = _to_numpy(pos)
    neg_acts = _to_numpy(neg)
    rng = np.random.default_rng(seed)

    n_pos_max = len(pos_acts)
    n_neg_max = len(neg_acts)

    if mode == "full":
        full_direction = pos_acts.mean(axis=0) - neg_acts.mean(axis=0)
        n_max_usable = min(n_max, n_pos_max, n_neg_max)
    else:
        # split_half needs two disjoint n-subsets from each pool
        n_max_usable = min(n_max, n_pos_max // 2, n_neg_max // 2)

    if log_points > 0:
        n_values = np.unique(np.round(
            np.geomspace(n_min, n_max_usable, log_points)
        ).astype(int))
        n_values = n_values[(n_values >= n_min) & (n_values <= n_max_usable)]
    else:
        n_values = np.arange(n_min, n_max_usable + 1)

    rows = []
    for n in n_values:
        n = int(n)
        angles = np.empty(n_trials)
        for t in range(n_trials):
            if mode == "full":
                pos_idx = rng.choice(n_pos_max, size=n, replace=False)
                neg_idx = rng.choice(n_neg_max, size=n, replace=False)
                sub_direction = pos_acts[pos_idx].mean(axis=0) - neg_acts[neg_idx].mean(axis=0)
                angles[t] = _angle_between(full_direction, sub_direction)
            else:
                pos_idx = rng.choice(n_pos_max, size=2 * n, replace=False)
                neg_idx = rng.choice(n_neg_max, size=2 * n, replace=False)
                dir_a = pos_acts[pos_idx[:n]].mean(axis=0) - neg_acts[neg_idx[:n]].mean(axis=0)
                dir_b = pos_acts[pos_idx[n:]].mean(axis=0) - neg_acts[neg_idx[n:]].mean(axis=0)
                angles[t] = _angle_between(dir_a, dir_b)

        rows.append(AngleSweepRow(
            n=n,
            min=float(angles.min()),
            max=float(angles.max()),
            mean=float(angles.mean()),
            median=float(np.median(angles)),
            std=float(angles.std()),
            p5=float(np.percentile(angles, 5)),
            p95=float(np.percentile(angles, 95)),
        ))

    return rows


def save_angle_sweep_csv(rows: List[AngleSweepRow], out_csv: str) -> None:
    """Save `dim_angle_sweep` output to a CSV with one row per n."""
    import csv
    import os

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["n", "min", "max", "mean", "median", "std", "p5", "p95"])
        writer.writeheader()
        for row in rows:
            writer.writerow(vars(row))


def fit_tan2_c(n: np.ndarray, theta_split_deg: np.ndarray, n_min_fit: int = 5):
    """Fit tan^2(theta_split/sqrt(2)) ~= C/n to split-half angle-sweep data
    (see module docstring: theta_split/sqrt(2) approximates the
    single-estimate-to-true-direction angle under a small-angle/
    high-dim-noise model).

    Returns (C, r2): C is an effective inverse-SNR, r2 the fit's goodness
    (low r2 flags a heterogeneous pool rather than i.i.d. sampling noise).
    """
    from scipy.optimize import curve_fit

    n = np.asarray(n)
    theta_split_deg = np.asarray(theta_split_deg)
    mask = n >= n_min_fit
    n_fit = n[mask].astype(float)
    theta_single_rad = np.radians(theta_split_deg[mask]) / np.sqrt(2)
    tan2 = np.tan(theta_single_rad) ** 2

    popt, _ = curve_fit(lambda x, C: C / x, n_fit, tan2, p0=[1.0])
    C = popt[0]
    pred = C / n_fit
    ss_res = np.sum((tan2 - pred) ** 2)
    ss_tot = np.sum((tan2 - tan2.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return C, r2


@dataclass
class Tan2FitResult:
    C: float
    r2: float
    log_log_slope: float
    note: str


def fit_dim_angle_c(rows: List[AngleSweepRow], n_min_fit: int = 5) -> Tan2FitResult:
    """Fit tan^2(theta) ~= C/n to split-half `dim_angle_sweep` output and
    flag whether the fit is consistent with i.i.d. sampling noise.

    `rows` should come from `dim_angle_sweep(..., mode="split_half")`.
    """
    n = np.array([row.n for row in rows if row.n >= n_min_fit], dtype=float)
    mean_deg = np.array([row.mean for row in rows if row.n >= n_min_fit], dtype=float)

    C, r2 = fit_tan2_c(n, mean_deg, n_min_fit=n_min_fit)

    theta_split_rad = np.radians(mean_deg)
    theta_single_rad = theta_split_rad / np.sqrt(2)
    tan2_theta = np.tan(theta_single_rad) ** 2

    # log-log slope as an independent check: tan^2(theta) ~ n^alpha, alpha
    # should be close to -1 if the 1/n model is a good fit
    log_n = np.log(n)
    log_tan2 = np.log(np.clip(tan2_theta, 1e-12, None))
    slope, _ = np.polyfit(log_n, log_tan2, 1)

    note = ""
    if r2 < 0.9:
        note = "poor 1/n fit: likely heterogeneous pool (subgroup structure, not i.i.d. noise)"
    elif abs(slope + 1) > 0.15:
        note = f"slope {slope:.2f} far from -1: decay rate deviates from classic 1/n"

    return Tan2FitResult(C=float(C), r2=float(r2), log_log_slope=float(slope), note=note)


# --- fastText language identification ----------------------------------------
#
# Model file: `models/lid.176.bin` (fastText's general-purpose LID model,
# https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin,
# 131MB -- download it there if missing). Labels are ISO 639-1 codes, e.g.
# "fr" for French, prefixed "__label__" in the raw model output.
#
# `fasttext` 0.9.2's `FastText.predict()` is broken under numpy>=2.0 (its
# internal `np.array(probs, copy=False)` raises `ValueError: Unable to
# avoid copy...` -- a numpy 2.0 copy-semantics change the fasttext release
# predates). Bypassing `predict()` and calling the lower-level `model.f.
# predict` directly (same C++ binding, skips the broken numpy wrapper)
# sidesteps this without needing to downgrade numpy (which this repo's other
# dependencies, e.g. torch 2.9, need to stay on numpy>=2).

_LID_MODEL = None


def _load_lid_model(model_path: str = "models/lid.176.bin"):
    global _LID_MODEL
    if _LID_MODEL is None:
        import fasttext
        _LID_MODEL = fasttext.load_model(model_path)
    return _LID_MODEL


@dataclass
class LanguageIdResult:
    text: str
    predicted_lang: str  # ISO 639-1 code, e.g. "fr"; "" if text was empty/whitespace
    confidence: float    # 0.0 if text was empty/whitespace
    is_target: bool


def identify_language(
    text: str,
    target_lang: str = "fr",
    model_path: str = "models/lid.176.bin",
) -> LanguageIdResult:
    """Classify `text`'s language with fastText LID and report whether it
    matches `target_lang` (an ISO 639-1 code, e.g. "fr" for French).
    """
    model = _load_lid_model(model_path)
    flat_text = text.replace("\n", " ").strip()
    if not flat_text:
        return LanguageIdResult(text=text, predicted_lang="", confidence=0.0, is_target=False)

    preds = model.f.predict(flat_text, 1, 0.0, "strict")
    if not preds:
        return LanguageIdResult(text=text, predicted_lang="", confidence=0.0, is_target=False)
    prob, label = preds[0]
    lang = label.replace("__label__", "")
    return LanguageIdResult(text=text, predicted_lang=lang, confidence=float(prob), is_target=lang == target_lang)


def language_adherence_rate(
    texts: List[str],
    target_lang: str = "fr",
    model_path: str = "models/lid.176.bin",
) -> float:
    """Fraction of `texts` fastText classifies as `target_lang` -- the
    standard automatic "did steering actually produce the target language"
    metric for language-direction steering (see module docstring).
    """
    if not texts:
        return float("nan")
    results = [identify_language(t, target_lang=target_lang, model_path=model_path) for t in texts]
    return sum(r.is_target for r in results) / len(results)


# --- COMET translation-quality scoring -----------------------------------------
#
# Scores how good a generation is as a translation of its source prompt, not
# just whether it's in the right language (a fluent but unrelated French
# sentence scores well on `language_adherence_rate` but should score poorly
# here). Needs the `COMET` conda env (NOT `CB`/`DPO` -- `unbabel-comet`
# pulls pytorch-lightning/torchmetrics pinned to versions that conflict with
# this repo's main envs; see chat history for why it's kept separate):
#   conda create -n COMET python=3.11
#   /path/to/envs/COMET/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
#   /path/to/envs/COMET/bin/pip install unbabel-comet "setuptools<81"
# ("setuptools<81" works around torchmetrics==0.10.3 importing the since-
# removed `pkg_resources` under Python 3.11's default newer setuptools).
#
# Two checkpoints, selected automatically by whether `references` is given:
#   - no references (the common case here -- there's no ground-truth
#     French translation of an arbitrary steering prompt): reference-free
#     QE checkpoint `Unbabel/wmt20-comet-qe-da` (ungated, downloads with no
#     HF auth). `Unbabel/wmt22-cometkiwi-da` would be the newer QE choice
#     but its HF repo is access-gated; wmt20-comet-qe-da was picked
#     specifically because it isn't.
#   - references given: `Unbabel/wmt22-comet-da` (reference-based, more
#     accurate when a reference translation is actually available).
#
# Run `comet_score` itself through the COMET env's python, e.g.:
#   /home/zhu.3723/anaconda/envs/COMET/bin/python -c "
#   from evaluation import comet_score
#   print(comet_score(['the best way to spend a weekend'], [\"C'est vraiment un bon moment\"]))"
# Calling it from CB/DPO will fail with ModuleNotFoundError: no module named 'comet'.

_COMET_MODELS = {}


def _load_comet_model(checkpoint: str):
    if checkpoint not in _COMET_MODELS:
        from comet import download_model, load_from_checkpoint
        path = download_model(checkpoint)
        _COMET_MODELS[checkpoint] = load_from_checkpoint(path)
    return _COMET_MODELS[checkpoint]


def comet_score(
    sources: List[str],
    generations: List[str],
    references: Optional[List[str]] = None,
    checkpoint: Optional[str] = None,
    batch_size: int = 8,
    gpus: int = 0,
) -> List[float]:
    """Per-example COMET translation-quality score for `generations` as
    translations of `sources`.

    `checkpoint`: if None (default), picks `Unbabel/wmt22-comet-da`
    (reference-based) when `references` is given, else the reference-free
    `Unbabel/wmt20-comet-qe-da` (see module docstring for why that
    particular QE checkpoint, not the newer cometkiwi one). Score scale/
    sign differs between the two -- wmt22-comet-da is roughly [0, 1], the
    QE checkpoint is an unbounded regression score (can be negative); only
    compare scores produced by the same checkpoint.

    Must be run under the `COMET` conda env (see module docstring) -- `pip
    install unbabel-comet` was deliberately NOT added to `CB`/`DPO`.
    """
    if checkpoint is None:
        checkpoint = "Unbabel/wmt22-comet-da" if references is not None else "Unbabel/wmt20-comet-qe-da"
    model = _load_comet_model(checkpoint)
    data = [{"src": s, "mt": m} for s, m in zip(sources, generations)]
    if references is not None:
        for row, ref in zip(data, references):
            row["ref"] = ref
    output = model.predict(data, batch_size=batch_size, gpus=gpus)
    return list(output["scores"])


# --- Combined steering-output evaluation ----------------------------------
#
# fastText LID and COMET live in disjoint conda envs (CB/DPO vs. COMET --
# see module docstrings above), so a `SteeringEvalRow` is built up in two
# independent passes run from two different python processes, not one
# function -- there's no env with both importable at once. Typical flow:
#   1. In CB/DPO: `add_language_id(records)` -> `save_steering_eval_csv`.
#   2. In COMET env: `load_steering_eval_csv` that same file ->
#      `add_comet_scores(rows, sources=...)` -> `save_steering_eval_csv`
#      again (overwriting with the comet column now filled in).

@dataclass
class SteeringEvalRow:
    direction_key: str
    alpha: float
    prompt: str
    generation: str
    continuation_nll: float
    predicted_lang: Optional[str] = None
    lang_confidence: Optional[float] = None
    is_target_lang: Optional[bool] = None
    comet: Optional[float] = None


def add_language_id(
    records,
    target_lang: str = "fr",
    lid_model_path: str = "models/lid.176.bin",
) -> List[SteeringEvalRow]:
    """Score a list of `steering.SteeringRecord`s (see that module's
    `compare_steering_vectors`) with fastText language-ID. Run from CB/DPO
    (wherever `records` came from) alongside the rest of a steering sweep --
    does NOT need the `COMET` env.
    """
    rows = []
    for r in records:
        lid = identify_language(r.generation, target_lang=target_lang, model_path=lid_model_path)
        rows.append(SteeringEvalRow(
            direction_key=r.direction_key, alpha=r.alpha, prompt=r.prompt,
            generation=r.generation, continuation_nll=r.continuation_nll,
            predicted_lang=lid.predicted_lang, lang_confidence=lid.confidence,
            is_target_lang=lid.is_target,
        ))
    return rows


def add_comet_scores(
    rows: List[SteeringEvalRow],
    sources: List[str],
    references: Optional[List[str]] = None,
    checkpoint: Optional[str] = None,
) -> List[SteeringEvalRow]:
    """Fill in `rows[i].comet` in place (and return `rows`) given one source
    sentence per row (see `comet_score`). Must be run under the `COMET`
    conda env -- import this module from `/path/to/envs/COMET/bin/python`,
    not CB/DPO. `rows` can come from `add_language_id` directly, or be
    reloaded via `load_steering_eval_csv` from a CSV built in CB/DPO
    (this function itself never touches fastText).
    """
    scores = comet_score(
        sources=sources, generations=[row.generation for row in rows],
        references=references, checkpoint=checkpoint,
    )
    for row, score in zip(rows, scores):
        row.comet = score
    return rows


_STEERING_EVAL_FIELDS = ["direction_key", "alpha", "prompt", "generation", "continuation_nll",
                          "predicted_lang", "lang_confidence", "is_target_lang", "comet"]


def save_steering_eval_csv(rows: List[SteeringEvalRow], out_csv: str) -> None:
    """Save `add_language_id`/`add_comet_scores` output to a CSV, one row
    per record."""
    import csv
    import os

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_STEERING_EVAL_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(vars(row))


def load_steering_eval_csv(in_csv: str) -> List[SteeringEvalRow]:
    """Load a CSV written by `save_steering_eval_csv` back into
    `SteeringEvalRow`s, e.g. to add COMET scores (in the `COMET` env) to
    rows that already have language-ID scores (added in CB/DPO)."""
    import csv

    def _parse(value: Optional[str], caster):
        if value is None or value == "":
            return None
        return caster(value)

    rows = []
    with open(in_csv, newline="") as f:
        for d in csv.DictReader(f):
            rows.append(SteeringEvalRow(
                direction_key=d["direction_key"],
                alpha=float(d["alpha"]),
                prompt=d["prompt"],
                generation=d["generation"],
                continuation_nll=float(d["continuation_nll"]),
                predicted_lang=_parse(d.get("predicted_lang"), str),
                lang_confidence=_parse(d.get("lang_confidence"), float),
                is_target_lang=_parse(d.get("is_target_lang"), lambda v: v == "True"),
                comet=_parse(d.get("comet"), float),
            ))
    return rows
