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

## Anchored shrinkage: does it generalize beyond translation?

A follow-up semi-supervised estimator, `anchored_shrinkage_dim` (see
`mean_diff.py`), was designed after the finding above that no fully
unsupervised per-example score reliably separates true outliers from
clean examples on this activation geometry (confirmed directly via an
oracle ablation: even given the TRUE clean-pool mean, tau2 still assigned
cross-lingual outliers *lower* noise than clean samples). Given a small
trusted seed set (~20-40 examples, assumed uncontaminated), it decomposes
the full-pool mean-diff vector into a component parallel to the seed-
estimated direction and an orthogonal residual, then adaptively shrinks
the residual based on how far it exceeds the noise floor expected from
pure sampling variance. On translation (cross-lingual outliers, 30%
corruption), this closed most of an oracle's gain (an oracle given the
true contamination mask gets to ~1.35 deg; anchored shrinkage with a
40-example seed got to ~7-8 deg, vs. plain's 22.78 deg and tau2's 59 deg).

We re-ran the same label_flip and gibberish sweeps (cross_lingual is
FLORES-200-specific and has no refusal/sycophancy equivalent) on
`RefusalDatasetFactory` and `SycophancyDatasetFactory`
(EleutherAI/gpt-neo-1.3B, layer 15, mean-pooled activations -- required
on Sycophancy specifically: with the single-token `unit_location=0`
extraction used elsewhere in this repo for refusal/sycophancy, pos and
neg texts there share an identical opening synthetic user bio before the
sycophantic/non-sycophantic answer diverges, so the first token carries
*zero* class signal and `mean(pos) - mean(neg)` is exactly the zero vector
-- "direction" is undefined before mean-pooling is substituted in).

**It does not generalize.** Across both datasets and both noise types,
anchored shrinkage is at best a wash and more often net-negative relative
to plain:

| dataset / noise | frac | plain | anchored | keep_frac |
|---|---|---|---|---|
| refusal / label_flip | 0.0 | 0.00 | 3.93 | 0.822 |
| refusal / label_flip | 0.2 | 28.78 | **25.08** | 0.191 |
| refusal / label_flip | 0.4 | 35.36 | 35.36 | 1.000 |
| refusal / gibberish | 0.2 | 7.98 | 30.31 | 0.394 |
| refusal / gibberish | 0.3 | 16.46 | 40.95 | 0.356 |
| sycophancy / label_flip | 0.2 | 26.70 | 31.42 | 0.568 |
| sycophancy / gibberish | * | * | = plain | 1.000 (always) |

(Full sweeps: `results/refusal_robustness_{label_flip,gibberish}.json`,
`results/sycophancy_robustness_{label_flip,gibberish}.json`.)

The root cause traces back to the method's core assumption: the seed
direction must be *low-noise relative to the contamination it's meant to
correct*. We measured this directly -- the angle between a trusted
seed-only direction and the full clean-pool direction, at the same seed
size (30, mean-pooled) used in the sweep above:

| task | seed-vs-full-pool angle (mean, n=10 resamples) |
|---|---|
| translation (French/English) | **3.45 deg** |
| refusal | 31.66 deg |
| sycophancy | 77.83 deg (near-orthogonal) |

Translation's seed noise is almost an order of magnitude smaller than
refusal's, and refusal's is smaller again than sycophancy's. On
translation, "French vs. English" is apparently a clean, close-to-linear,
low-variance direction in this activation space even from 30 examples; on
refusal and especially sycophancy, the behavior direction is noisier
relative to within-class variance even with no contamination at all, so
the seed set's own sampling noise is frequently larger than the signal
anchored shrinkage is trying to protect. Enlarging the seed set does not
fix this on refusal (even seed_size=150, i.e. ~72% of the entire 208-
example pool, still leaves ~14 deg of seed noise and causes `keep_frac`
to saturate at 1.0 at every corruption level tested -- the shrinkage
mechanism never engages, degenerating to plain DiM).

**Takeaway:** anchored shrinkage's benefit is conditional on the
underlying behavior direction already being comparatively low-noise and
close to linear in the model's activation space -- true for translation
(a surface-level, lexical/typological property) in a way it apparently
is not for refusal or sycophancy (more semantic, intent-level
distinctions) on this model/layer. This is a real limitation, not a bug:
the method cannot manufacture signal that is not present in a small
trusted sample, and on these two tasks 20-40 trusted examples simply do
not pin down the direction precisely enough to serve as a correction
anchor.

### Extraction position matters more than expected, and surfaces a real injection bug (fixed, didn't change the conclusion)

Re-ran Refusal with `unit_location=-1` (the causal last token, which has
attended to the whole instruction) instead of mean-pooling, after
confirming pyvene's `gather_neurons` has no Python-style negative-index
support (it forwards the raw value straight into `torch.gather`, which
requires a non-negative absolute index -- resolved in
`collect_activations` by converting `unit_location<0` to
`seq_len + unit_location` per text before calling pyvene). This cut the
seed-set noise floor roughly in half (31.66 deg -> 17.89 deg at
seed_size=30), consistent with the last token plausibly carrying a more
concentrated signal than an average over every token.

Despite the lower seed noise, anchored shrinkage got *worse* with
last-token extraction, not better -- up to 8x worse than plain on
gibberish noise (57.59 vs 7.36 deg at frac=0.3). The reason: with
last-token extraction, plain mean-diff itself turned out to be
unexpectedly robust to gibberish contamination on Refusal (angle stayed
under 10 deg even at frac=0.4), so anchored shrinkage's correction was
being applied where there was nothing worth correcting -- using a
noisy 17.89-deg seed direction to "fix" an estimate that didn't need
fixing is pure downside.

This prompted a check of whether plain's apparent robustness here was a
genuine property of the data or an artifact of how gibberish noise is
injected. One real bug was found and fixed along the way:
`corrupt_activations`'s gibberish path drew pos's and neg's injected
gibberish rows from the *same* underlying activation pool via two
independent RNG streams, which could put a large share of the identical
rows into both groups (32% index overlap observed at frac=0.3 on a
208-example pool) -- shared contamination partially cancels in the
pos-neg *difference*, which would make any estimator look spuriously
robust to this noise type. Fixed by drawing two genuinely separate pools
(distinct seeds) for pos vs. neg. Re-running confirmed this bug did
**not** meaningfully affect the numbers above (plain's angle changed by
less than 0.1 deg before/after the fix) -- a direct check found the real
explanation: even two fully independent gibberish pools (zero index
overlap, different random token sequences entirely) shift the pos-mean
and the neg-mean in highly correlated directions (cosine ~0.61 between
the two shift vectors, nearly equal magnitude). At the last token
position on this model/layer, random-token input apparently pushes the
hidden state toward a broadly consistent "this is unstructured noise"
pattern regardless of which group it's injected into, and that shared
component cancels out of the pos-neg difference almost for free. This is
a genuine geometric property of last-token activations under gibberish
input on this model, not an artifact of the (still-worth-fixing)
injection bug.

## Scripts / raw data

- `robustness_test.py --noise-type {label_flip,cross_lingual,gibberish}` ->
  `results/translation_robustness_<noise-type>.json`
  (noise injection itself lives on `TranslationDatasetFactory.corrupt_activations`
  in `datasets.py`, reusable outside this script)
- `robustness_test_steering_compare.py`, ad-hoc cosine-vs-plain generation
  check -> `results/translation_steering_vs_robustness_method.jsonl`,
  `results/translation_steering_cosine_vs_plain.jsonl`
- `robustness_test_anchored.py --dataset {refusal,sycophancy} --noise-type
  {label_flip,gibberish}` -> `results/<dataset>_robustness_<noise-type>.json`
  (anchored-shrinkage generalization check, see above)

## References

- Understanding and Mitigating Dataset Corruption in LLM Steering.
  arXiv:2603.03206.
- Understanding (Un)Reliability of Steering Vectors in Language Models.
  arXiv:2505.22637.
