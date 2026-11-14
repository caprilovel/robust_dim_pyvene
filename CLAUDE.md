# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Research code for comparing robust estimators of "difference-in-means" (DiM)
steering-vector directions in LLM activation space — e.g. the refusal
direction, the sycophancy direction, a "translate into French" direction —
and for testing how robust each estimator is to noisy/corrupted training
data. Steering itself (actually generating with a direction added to the
residual stream) uses `pyvene`.

## Environment

The ambient Python environment on this machine does **not** have `pyvene`
installed, and shadows the third-party `datasets` package with this repo's
own `datasets.py` (do not `pip install` a `datasets` fix for that — it's
intentional; HuggingFace's `datasets` library is not used anywhere here).

Two conda envs have `pyvene` + a working `torch`/`transformers`/`omegaconf`
stack: `CB` and `DPO` (either works). Run everything through one of them:

```bash
/home/zhu.3723/anaconda/envs/CB/bin/python examples.py mean_diff
```

GPU-heavy runs (anything touching `mistralai/Mistral-7B-v0.1`) should pin a
specific idle GPU, since this is a shared multi-GPU node:

```bash
CUDA_VISIBLE_DEVICES=3 /home/zhu.3723/anaconda/envs/CB/bin/python examples.py translation_steering
```

Check `nvidia-smi --query-gpu=index,memory.free --format=csv` before picking
an index.

## Commands

```bash
# Direction-estimator demos (uses EleutherAI/gpt-neo-1.3B, runs on CPU fine)
python examples.py {mean_diff,geometry_median,robust,steering,translation_steering,stability}

# Robustness sweep: compare plain mean-diff vs. every robust_dim score_mode
# vs. coordinate_median_of_means_dim, across noise fractions 0.0-0.4, for
# one noise type at a time (uses mistralai/Mistral-7B-v0.1, needs a GPU)
python robustness_test.py --noise-type {label_flip,cross_lingual,gibberish} [--max-examples 400]

# Does a smaller angle-to-clean actually mean better steering? Spot-check by
# actually generating with plain/tau2/cosine directions under 30%
# cross-lingual contamination.
python robustness_test_steering_compare.py
```

There is no test suite, linter, or build step — this is exploratory
research code; `results/*.json` / `*.jsonl` are sweep outputs checked by
hand, not assertions.

## Architecture

**`datasets.py`** — `DatasetFactory` subclasses provide pos/neg (/neutral)
text pairs for a behavior, each reading a `config/datasets.yaml` section
named after the class's `CONFIG_NAME`. All three factories (`Refusal`,
`Sycophancy`, `Translation`) share the base class's train/test split and
optional `flip_frac` label-noise injection (`_flip_labels`, applied to
*text*, independent of the activation-level noise injection below).
`TranslationDatasetFactory` is pos=target-language / neg=source-language
sentences from FLORES-200 (`data/translation/flores200_dataset/`,
line-aligned parallel corpus — pos[i] and neg[i] are the same sentence),
and additionally exposes `corrupt_activations(pos_acts, neg_acts,
noise_type, frac, ...)` for injecting noise into already-collected
*activations* (not text) for the robustness experiments — see "Noise types"
below.

**`mean_diff.py`** — the core estimators, layered:
- `collect_activations` / `collect_mean_pooled_activations`: run texts
  through the model and pull out hidden states at a given layer, either at
  a single token position (`unit_location`, default 0 — fine for
  instruction-following behaviors like refusal, where the relevant signal
  concentrates early) or mean-pooled over every token (required for
  sentence-level properties like "which language is this" — the
  single-token version produces *no* steering effect at all for
  translation).
- `compute_mean_diff` / `compute_mean_diff_pooled`: plain
  `mean(pos) - mean(neg)`.
- `compute_geometry_median_diff`: same but with `pyvene.geometry_median`
  instead of the arithmetic mean.
- `robust_dim` / `compute_robust_mean_diff(_pooled)`: iteratively
  reweighted DiM. Each round, every example gets an outlier score (see
  `score_mode` below) via K-fold cross-fitting (an example's weight never
  depends on its own fold), scores are shrunk toward the fold mean by
  `gamma`, turned into weights `1/(score+lam)` clipped to `c/n`, and `mu`
  is recomputed from the reweighted means. `score_mode` options and their
  very different failure/success profiles are documented in each
  function's docstring and in `results/translation_robustness_report.md` —
  **the short version: there is no universally-best score_mode**, and `c`
  needs separate calibration per score_mode (its natural `1/score` scale
  varies by 1000x between modes; getting this wrong silently degenerates
  the whole scheme into uniform weighting — always sanity-check
  `N_eff = 1/sum(w^2)` against `n`).
- `coordinate_median_of_means_dim` / `compute_coordinate_median_of_means_dim_pooled`:
  a structurally different estimator (Lee-Valiant-style) that never
  computes a whole-vector distance at all — splits each group into random
  buckets, means each bucket, then takes the per-coordinate median across
  buckets. Beats every `robust_dim` score_mode specifically on genuine
  within-group outliers, but is the *worst* performer on label-flip noise
  (no real anomaly for it to exploit, so its lower statistical efficiency
  is pure loss). This asymmetry — no method wins on every noise type — is
  the main finding of the robustness experiments; see the report for why.

**`steering.py`** — `compare_steering_vectors` actually generates with
`alpha * direction` added to one layer's residual stream (via pyvene's
`AdditionIntervention`) and reports per-token NLL under the *unsteered*
model as a cheap fluency proxy. This is the ground truth for "does this
direction work," which does not always track the angle-to-clean-direction
proxy used in the robustness sweeps (see
`results/translation_robustness_report.md`'s "Angle vs. real steering
effect" section — a direction can have a worse angle but produce more
fluent, on-target generations, or vice versa).

**`evaluation.py`** / **`stability.py`** — diagnostics, not estimators.
`evaluation.py`'s `dim_angle_sweep` asks whether a DiM direction's
sample-to-sample rotation decays like `1/n` (i.i.d. noise) or slower
(heterogeneous pool). `stability.py`'s `bootstrap_stability` asks whether
`robust_dim`'s reweighting is *more* stable than plain DiM across bootstrap
resamples (found real structure to downweight) or *less* stable (self-
reinforced collapse onto an arbitrary fixed point — a sign not to trust the
reweighted result).

### Noise types (for robustness testing)

Three corruption models, injected via `TranslationDatasetFactory.corrupt_activations`,
with very different implications for which estimator wins:
- `label_flip` — pos/neg rows swapped with each other. The "noise" is a
  perfectly valid same-domain sample, just mislabeled — there's no real
  anomaly for an outlier-detector to find, so detector-based score_modes
  mostly do nothing or actively hurt.
- `cross_lingual` — rows replaced with FLORES-200 sentences in a third,
  unrelated language. A genuine out-of-class outlier.
- `gibberish` — rows replaced with random-token-id sequences. The most
  extreme out-of-distribution content.

Full writeup of what was tried, what worked, what didn't, and why (curse of
dimensionality in d≈4096/n≈300 regime, tau2 actively *upweighting* true
outliers, a from-scratch "anchored shrinkage" estimator using a small
trusted seed set) is in `results/translation_robustness_report.md` — read
it before adding a new score_mode or noise type, to avoid re-deriving
conclusions already established there (e.g. per-score_mode `c` calibration,
or why naive PCA-subspace / k-NN / clustering diagnostics don't separate
outliers on this activation geometry).

## Gotchas

- `collect_activations` / `collect_mean_pooled_activations` move inputs to
  `next(model.parameters()).device` — if you add a new activation-
  collection helper, do the same, or it crashes the moment the model is on
  GPU (CPU-only runs, e.g. `examples.py`'s `gpt-neo-1.3B` demos, won't
  surface this).
- Steering `alpha` has no universal scale — it's calibrated per
  model/layer against the residual stream's actual norm at that point
  (roughly 1000+ for gpt-neo-1.3B layer 15, roughly 10-30 for
  Mistral-7B-v0.1 layer 18). An alpha tuned for one model/layer will do
  nothing or blow up generation on another.
