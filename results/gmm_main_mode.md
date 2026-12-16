# GMM main-mode DiM estimator

## Motivation

Every estimator in `mean_diff.py` up to this point — plain mean-diff,
geometry median, `robust_dim`'s reweighting (`tau2`/`cosine`/`knn`
score_modes), `coordinate_median_of_means_dim`, `whitened_em_dim`,
`spherical_median_of_means_dim`, `huber_tukey_reweighted_dim`,
`spectral_filter_dim` — shares one assumption: each of `pos` and `neg` is
a single cluster (plus, at worst, some outliers/contamination around it).
A single location estimate (mean, geometric median, coordinate
median-of-means, a reweighted mean) is the right summary under that
assumption.

The question we started from: what if that assumption is itself wrong —
what if a group is a genuine mixture of two sub-populations, and we only
want the difference between the *dominant* sub-populations of `pos` and
`neg`, discarding the minor one entirely? This is the "GDA with a
bimodal class-conditional" version of difference-in-means.

## Step 1 — check whether this is real, not just a hunch

Before writing an estimator, `check_bimodality.py` checked whether the
translation task's pooled activations (Mistral-7B-v0.1 layer 18,
mean-pooled, English/French/Russian FLORES-200 sentences) actually show
this structure, by projecting each language's activations onto every
pairwise DiM direction and comparing:

- KDE peak count on the 1D projection
- GMM-BIC for k=1 vs. k=2 vs. k=3 components

Result, for all four (language, direction) pairs checked (English/French
both ways, English/Russian both ways): **BIC prefers k=2 over k=1 by
40-55 points** — strong evidence — with the minor component consistently
carrying **~24-30% of the mass**, not a thin outlier tail. The KDE peak
count agreed visually in only one of the four cases (the other three show
a single dominant peak with a long, heavy tail rather than two separated
peaks) — i.e. the bimodality is real but often not eyeball-obvious on the
1D projection; BIC is what actually caught it.

This matters because it rules out the structurally different
"pos/neg are unimodal, label_flip/cross_lingual noise added a few
outliers" framing that every noise type in
`results/translation_robustness_report.md` was built around. Here the
minor mode is part of the *clean* data's own structure, present before
any noise injection.

## Step 2 — the estimator

`gmm_main_mode_dim(pos, neg, n_components=2, pca_dim=20, seed=0)` in
`mean_diff.py`:

1. For each group independently, PCA-reduce to `pca_dim` dimensions
   (default 20). This is necessary, not optional: fitting a
   `GaussianMixture`'s full covariance directly in d≈4096 with n≈300
   per group is not identifiable — the number of covariance parameters
   vastly exceeds the sample count. 20 dimensions keeps the GMM
   well-posed at this codebase's typical sample sizes.
2. Fit a 2-component `GaussianMixture` in the reduced space.
3. Take the mean of the **higher-weight** component, project it back to
   the original `hidden_dim` space (`mean_reduced @ pca.components_ +
   pca.mean_`).
4. Direction = `main_mode_mean(pos) - main_mode_mean(neg)`.

Returns `(direction, info)`, where `info` carries both groups' component
weights — this is the diagnostic that tells you whether the bimodality
assumption actually held for a given run (see "failure mode" below).

`compute_gmm_main_mode_dim_pooled(...)` is the usual
model/tokenizer/texts-in wrapper around it, matching the convention of
`compute_coordinate_median_of_means_dim_pooled` etc.

## Results: robustness sweep, pos/neg = French/English, 30% noise

Added to `robustness_test_distribution_methods.py`'s comparison harness
(400 FLORES-200 sentence pairs, Mistral-7B-v0.1 layer 18, `frac=0.3`),
alongside the existing plain/tau2/cosine/coord_mom/huber/tukey/
spectral_filter/whitened_em/spherical_mom baselines. Metric: angle (deg)
between the noisy-data direction and the clean-data direction — smaller
is better.

| method | label_flip | cross_lingual |
|---|---|---|
| plain | 3.97° | 22.78° |
| tau2 | 5.13° | 59.38° |
| cosine | 6.25° | 26.62° |
| coord_mom | 5.45° | 19.30° |
| whitened_em | 3.21° | 22.78° |
| spherical_mom | 1.36° | 23.56° |
| huber | 2.18° | 17.97° |
| tukey | 2.00° | 17.69° |
| spectral_filter | 3.92° | 25.44° |
| **gmm_main_mode** | **27.66° (worst)** | **8.52° (best, by >9°)** |

`gmm_main_mode`'s component-weight diagnostics for each run:

| noise_type | pos_main_frac | neg_main_frac |
|---|---|---|
| label_flip | 0.70 | 0.51 |
| cross_lingual | 0.55 | 0.66 |

## Interpretation — confirms the asymmetry, from a new angle

- **`cross_lingual`** (Russian/Arabic sentences mixed into the
  French/English pools at 30%) is a genuine second sub-population by
  construction. `gmm_main_mode`'s structural assumption matches reality,
  so it wins decisively: 8.52° vs. the next-best baselines (huber/tukey)
  at ~18°. It correctly isolates and discards the foreign-language
  component as the minor mode.

- **`label_flip`** (pos/neg rows swapped with each other — same-domain,
  no real second cluster) breaks the assumption. Forced to fit 2
  components onto data that's actually unimodal, the GMM splits noise
  into two roughly-arbitrary halves. The `neg_main_frac=0.51` for this
  run is the tell: a "dominant" component that's barely a coin flip away
  from 50/50 means the split found no real structure, just partitioned
  noise — and then half the data gets thrown away based on that
  meaningless split. Result: worst of every method tested, by a wide
  margin (next-worst is cosine at 6.25°, four times better).

This reproduces, with a structurally different estimator, the same
finding that motivated `results/translation_robustness_report.md` in
the first place: **no method wins across noise types**, because
different noise types are different generative stories, and an
estimator's assumptions either match the story or actively fight it.
`gmm_main_mode` is the most extreme illustration of that pattern so far —
its best and worst results aren't close on either noise type, because
unlike the reweighting-based methods (which degrade gracefully toward
plain mean-diff when their score doesn't find anything), a hard multimodal
split has no graceful degradation: it either finds the real structure, or
it manufactures a fake 50/50 split and throws away useful data.

## When to use it

Check `info["pos_main_frac"]` / `info["neg_main_frac"]` before trusting
the result:
- Both well above 0.5 and stable across re-seeding → likely real
  structure, use the main-mode direction.
- Either close to 0.5 → the "split" is probably noise, not signal; fall
  back to `n_components=1` (equivalent to plain mean-diff) or one of the
  reweighting-based methods instead.

This also means `gmm_main_mode` is not a safe default/drop-in replacement
for `compute_mean_diff_pooled` the way some of the other methods are
(e.g. `huber_tukey_reweighted_dim`, which never did worse than plain by
much in either sweep) — it should be reached for specifically when there
is independent reason to believe the data is multimodal (as
`check_bimodality.py` established for this codebase's translation
activations), not applied blindly.
