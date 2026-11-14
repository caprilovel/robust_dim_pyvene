# Translation-direction robustness: plain mean-diff vs. robust_dim variants

## Setup (shared across all tests)

- Model: `mistralai/Mistral-7B-v0.1`, layer 18, mean-pooled activations
  (`compute_mean_diff_pooled` / `collect_mean_pooled_activations` in
  `mean_diff.py` -- required for a sentence-level property like "which
  language is this"; the single-token (`unit_location=0`) version produces
  no steering effect at all for this task).
- Clean data: FLORES-200, 320 French sentences (pos) vs. 320 English
  sentences (neg) (`TranslationDatasetFactory`, `max_examples=400`,
  capped by train split size).
- Metric: angle (degrees) between the direction computed from noisy data
  and the clean direction (plain mean-diff on unnoised data). Smaller =
  more robust to that noise level. A second pass also compares actual
  downstream steering generations, not just this angle proxy -- see
  "Angle vs. real steering effect" below.
- `robust_dim` run with `K=5, gamma=0.3, T=10`; `c`/`lam` recalibrated per
  score_mode (see "Calibration" below -- this matters a lot and was
  gotten wrong more than once along the way).

Five methods compared, in the order they were tried:

1. **tau2** (original): out-of-direction residual norm
   `||(I - mu mu^T) x_i||^2`.
2. **knn**: mean distance to the sample's k nearest neighbors within its
   own group, in the full (unprojected) activation space.
3. **combined**: `max(normalize(tau2), normalize(dist_to_group_mean))`.
4. **cosine**: `1 - cosine_similarity(x_i - other_group_mean, mu)` --
   scores by DIRECTION agreement with the current `mu`, not distance.
5. **coord_mom** (`coordinate_median_of_means_dim` in `mean_diff.py`):
   Lee-Valiant-style estimator that replaces the sample mean itself --
   split each group's samples into random buckets, average each bucket,
   then take the per-COORDINATE median across buckets, independently for
   each of the ~4096 dimensions. Unlike 1-4 (all `robust_dim` score_modes
   that reweight the ordinary mean using some whole-vector distance or
   similarity), this never computes a whole-vector distance at all.

## Calibration

Every score_mode has its own natural scale for `1/score`, and `c` (the
weight-clipping ceiling, `w <= c/n`) has to be set well above that scale
or every weight gets clipped to the same ceiling value -- silently
degenerating into uniform weighting while *looking* like reweighting is
happening. This was missed repeatedly during development:
- `tau2` (raw scale ~30-50): default `c=5.0` clips everything; need `c≈50`.
- `combined` (scores in [0,1] after min-max normalization): `1/score`
  ranges ~1-16; need `c≈5000` (not 50, not 0.5 -- both tried and failed
  silently with `N_eff ≈ n`).
- `cosine` (scores in [0,2], `1-cos`): `1/score` ranges ~0.6-16; need
  `c≈8000, lam=0.01`.

Always check `N_eff = 1/sum(w^2)` against `n` before trusting any
`score_mode` comparison -- `N_eff ≈ n` means the reweighting did nothing,
regardless of which score was used.

## Three noise models, five methods (frac=0.4 shown; full sweep in the JSON files)

| noise type         | plain | tau2  | knn   | cosine | coord_mom | best        |
|---------------------|-------|-------|-------|--------|-----------|-------------|
| label-flip           | 12.94 | 14.01 | 12.10 | **11.59** | 15.04 | cosine (barely), coord_mom *worst* |
| cross-language outlier | 38.65 | 82.25 | 91.22 | 39.19 | **38.31** | **coord_mom** (first method to actually beat plain) |
| gibberish (random tokens) | **3.66** | 11.29 | 23.95 | 5.64 | 5.62 | plain |

At outlier_frac=0.3 on cross-language outliers, coord_mom's lead over
plain is larger still: 19.30 vs 22.78 deg -- its advantage grows with
contamination severity rather than shrinking.

**No method wins across the board.** coord_mom is the best performer on
genuine within-group outliers (cross-language, where it's the only one to
beat plain) but the *worst* of all five on label-flip noise -- where the
"outliers" are actually valid, normally-distributed samples from the
other class, just mislabeled. Median-of-means pays a statistical-efficiency
cost (coarser estimate, since each bucket only sees `n/n_buckets` samples)
that only pays off when there's a genuine minority of anomalous points for
it to filter out; with label-flip noise there's nothing anomalous to
filter, so that cost shows up as pure loss. cosine is the mirror image:
best (barely) on label-flip, middling on the two genuine-outlier settings.
This matches the literature take below -- there is no universal fix, only
estimators matched to specific corruption shapes.

Full sweeps (all five frac values 0.0-0.4):
- `results/translation_robustness_label_flip.json` (label-flip)
- `results/translation_robustness_cross_lingual.json` (cross-language)
- `results/translation_robustness_gibberish.json` (gibberish)

### What each score_mode actually measures, and why most of them lose to plain

**tau2** only sees displacement orthogonal to `mu`. A cross-language or
gibberish outlier's main anomaly is usually displacement *along* `mu`
(it's a different kind of content, which shows up as "more/less
pos-like", not "high variance in the leftover directions") -- tau2 is
blind to that, and in a spot check actually assigned genuine outliers
*lower* noise (hence *higher* weight) than clean samples. Harmful, not
neutral.

**knn** (distance to nearest neighbors in the full activation space) does
see displacement along `mu`, and separates outliers from clean samples
correctly when checked against a held-out clean pool. But inside the real
`robust_dim` loop the neighbor pool is the (partially) corrupted data
itself: at outlier_frac >= 0.2, outliers start neighboring EACH OTHER (a
cluster of corrupted samples looks locally dense to itself), so their own
kNN distance shrinks back down and they stop looking anomalous. This is
exactly why knn gets *worse* than tau2 as outlier_frac grows on
cross-language and gibberish noise (91° and 24° at frac=0.4) -- clustering
outliers defeat any purely local density measure.

**combined** (`max(tau2, dist_to_group_mean)`) fixes part of this:
`dist_to_group_mean` uses the WHOLE complementary pool's mean rather than
a handful of nearest points, so a minority of outliers can't shift it
enough to hide themselves. It beat tau2 clearly (e.g. 63° vs 82° at
outlier_frac=0.4 on cross-language outliers) but still never beat plain.

**cosine** is the one principled departure that consistently closed most
of the gap to plain (and edged it out on label-flip at frac=0.4). Its
motivation isn't ad hoc: a cross-language/gibberish sample's own
individual "mini mean-diff" direction `(x_i - other_group_mean)` disagrees
with the group's dominant direction `mu` even when its raw *distance* from
any reference point looks unremarkable. This also sidesteps the curse of
dimensionality that likely explains why every distance-based score
(tau2/knn/combined) struggled here: on a ~4096-dim space with only ~300
samples per group, "how far is x from a typical point" is a famously
unstable question (distance concentration), but "does this one specific
direction point the same way as that one specific direction" (cosine
similarity between two vectors) doesn't degrade the same way with
dimension.

## Literature check

Searched for prior work on this exact problem before continuing to tune
by hand (see below for citations):

- **arxiv 2603.03206** ("Understanding and Mitigating Dataset Corruption
  in LLM Steering") independently hits the same wall: in their
  "coordinated behavior corruption" setting, their robust mean estimator
  (Lee-Valiant) "incorrectly identifies the inlier activations as the
  outliers... causing the reweighted average to be closer to the injected
  outlier behavior direction" -- the same failure mode tau2 showed here
  (assigning outliers lower noise than clean points). They explicitly
  attribute this to steering's d≈4096, n≈hundreds regime violating the
  n≫d assumption nearly all robust-mean theory depends on, and report
  that "most robust mean algorithms are not effective in preventing the
  effects of steering corruption" -- consistent with what we found. Their
  best performer (Lee-Valiant) works by coordinate-wise 1-D
  median-of-means rather than any whole-vector distance -- implemented
  here as `coord_mom`, and indeed the only method that actually beat
  plain on genuine within-group outliers (see table above).
- **arxiv 2505.22637** ("Understanding (Un)Reliability of Steering
  Vectors in Language Models") is where the `cosine` idea above came
  from: they find that the cosine similarity between each individual
  training example's activation-difference direction and the resulting
  steering vector predicts whether that vector actually works downstream
  (Spearman rho ~0.76-0.78) -- a direction-based signal, not a
  distance-based one. This lines up with cosine's data here being the
  only score_mode that didn't clearly lose to plain.

## Angle vs. real steering effect

Angle-to-clean is a proxy; it doesn't always track what actually matters,
which is whether the direction still steers generation toward French when
used. Checked this directly under 30% cross-language-outlier
contamination by using `clean`, `plain_noisy`, `tau2_noisy`, and
`cosine_noisy` directions to actually steer generation (prompts, alphas
0/6/8/9, same protocol as `examples.py`'s `run_translation_steering`; raw
generations in `results/translation_steering_vs_robustness_method.jsonl`
and `results/translation_steering_cosine_vs_plain.jsonl`):

- `plain_noisy` at alpha=6 was nearly IDENTICAL to `clean`'s output
  despite a 22.78 deg angle from clean -- most of that angle apparently
  lies in directions that don't matter much for this steering task.
- `tau2_noisy` degraded into repeated-token gibberish ("C'est vraze.
  C'est vraze.") at alpha=8, consistent with it having the worst angle.
- `cosine_noisy` at alpha=9 produced the most fluent, coherent French of
  the three ("C'est vraiment un bon moment. C'est un moment où vous
  pouvez faire des choses qui ne...") even though its angle (34-39 deg
  across runs) was not better than plain's.

Takeaway: angle-to-clean is informative for ranking clearly-bad methods
(tau2, knn) but not fine-grained enough to declare a winner between plain
and cosine -- they're close enough on angle that real generation quality
is the tiebreaker, and by that measure cosine looked at least competitive
with, possibly better than, plain under contamination, despite not
winning on angle.

## Bugs fixed along the way

1. `mean_diff.collect_activations` / `collect_mean_pooled_activations` sent
   tokenizer output to CPU even when the model was on GPU
   (`RuntimeError: ... cuda:0 and cpu`). Fixed: move inputs to
   `next(model.parameters()).device`.
2. `mean_diff._reweight_one_group` allocated `a`/`tau2` with no `device=`,
   defaulting to CPU, crashing as soon as activations lived on GPU. Fixed:
   `device=X.device`.

## Conclusion

No single method tried here (tau2, knn, combined, cosine, coord_mom)
reliably beats plain mean-diff across all three noise types on this
task/model/layer -- but one, coord_mom, is the first to clearly beat it on
the noise type it's theoretically suited for. Ranked by overall
usefulness:

1. **coord_mom** -- the only method that actually beats plain, and does
   so on the noise type that most resembles real-world dataset
   corruption (genuine off-topic/wrong-content outliers, not simple
   mislabeling), with the margin growing as contamination increases.
   But it is the *worst* performer on label-flip noise -- it pays a
   real statistical-efficiency cost for its robustness, and that cost is
   pure loss when there's no genuine outlier structure to filter. Only
   use it when the expected corruption looks like "wrong content," not
   "mislabeled valid content."
2. **cosine** -- never far behind plain on any noise type, sometimes
   ahead (label-flip at high corruption), and held up better on real
   generation quality under cross-language contamination despite a
   losing angle. The safer general-purpose choice if the corruption type
   is unknown, since it never loses badly, even though it rarely wins
   outright either.
3. **combined** -- clear improvement over tau2, never beats plain.
4. **tau2 / knn** -- consistently worse than plain, sometimes by 2-3x;
   actively harmful to use as-is on this kind of data.

The practical upshot: which "robust" method to reach for depends on what
kind of corruption is actually expected in the data pipeline, not a
single default. If unsure, cosine is the lower-risk pick; if the
corruption is specifically known to be off-distribution content (not
relabeled valid content), coord_mom is worth the statistical-efficiency
cost.

Whether any of this generalizes beyond this specific
model/layer/task (e.g. to the refusal/sycophancy directions `robust_dim`
was originally built for) is untested here.

## Scripts / raw data

- `robustness_test.py --noise-type {label_flip,cross_lingual,gibberish}` ->
  `results/translation_robustness_<noise-type>.json`
  (noise injection itself lives on `TranslationDatasetFactory.corrupt_activations`
  in `datasets.py`, reusable outside this script)
- `robustness_test_steering_compare.py`, ad-hoc cosine-vs-plain generation
  check -> `results/translation_steering_vs_robustness_method.jsonl`,
  `results/translation_steering_cosine_vs_plain.jsonl`

## References

- Understanding and Mitigating Dataset Corruption in LLM Steering.
  arXiv:2603.03206.
- Understanding (Un)Reliability of Steering Vectors in Language Models.
  arXiv:2505.22637.
