import os
from typing import List, Optional, Tuple

import torch
import pyvene as pv
from transformers import PreTrainedModel, PreTrainedTokenizerBase


def build_collector(model: PreTrainedModel, layer: int, component: str = "block_output") -> pv.IntervenableModel:
    """Wrap `model` so that forward calls can collect activations at `layer`."""
    config = pv.IntervenableConfig(
        representations=[
            pv.RepresentationConfig(
                layer=layer,
                component=component,
                intervention_type=pv.CollectIntervention,
            )
        ]
    )
    return pv.IntervenableModel(config, model)


def collect_activations(
    collector: pv.IntervenableModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: List[str],
    unit_location: int = 0,
    save_path: Optional[str] = None,
) -> torch.Tensor:
    """Run `texts` through `collector` and return a [N, hidden_dim] tensor of
    the activations collected at `unit_location` (token index into `base`).

    If `save_path` is given, also save the returned tensor there (as a
    `torch.save`'d `.pt` file, parent directories created as needed) so the
    raw hidden states can be reused without re-running the model, e.g. for
    offline experimentation with different reweighting schemes.
    """
    device = next(collector.model.parameters()).device
    acts = []
    with torch.no_grad():
        for text in texts:
            inputs = tokenizer(text, return_tensors="pt").to(device)
            (_, collected), _ = collector(
                base=inputs,
                unit_locations={"base": unit_location},
            )
            acts.append(collected[0].reshape(-1).float())
    acts = torch.stack(acts)

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        torch.save(acts, save_path)

    return acts


def collect_mean_pooled_activations(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: List[str],
    layer: int,
    component: str = "block_output",
    save_path: Optional[str] = None,
) -> torch.Tensor:
    """Run `texts` through `model` and return a [N, hidden_dim] tensor of the
    mean-over-tokens activation at `layer` for each text.

    Unlike `collect_activations` (which reads a single token position, e.g.
    the first token), this averages over every token in the sequence --
    appropriate for sentence-level properties like "which language is this"
    where the relevant signal is spread across the whole sentence rather
    than concentrated at one position.

    `component` must be "block_output" (the only one wired up here); use
    `collect_activations` for other components.
    """
    assert component == "block_output", "only block_output is supported here"

    device = next(model.parameters()).device
    layer_module = model.model.layers[layer] if hasattr(model, "model") else model.transformer.h[layer]

    acts = []
    captured = {}

    def hook(_module, _inputs, output):
        captured["out"] = output[0] if isinstance(output, tuple) else output

    handle = layer_module.register_forward_hook(hook)
    try:
        with torch.no_grad():
            for text in texts:
                inputs = tokenizer(text, return_tensors="pt").to(device)
                model(**inputs)
                acts.append(captured["out"][0].mean(dim=0).float())
    finally:
        handle.remove()

    acts = torch.stack(acts)

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        torch.save(acts, save_path)

    return acts


def compute_mean_diff(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    pos_texts: List[str],
    neg_texts: List[str],
    layer: int,
    component: str = "block_output",
    unit_location: int = 0,
    pos_save_path: Optional[str] = None,
    neg_save_path: Optional[str] = None,
) -> torch.Tensor:
    """Compute the mean-difference steering vector between `pos_texts` and
    `neg_texts` at the given layer/component, using the activation at
    `unit_location`.

    If `pos_save_path`/`neg_save_path` are given, the raw collected
    activations are also cached there (see `collect_activations`).

    Returns a [hidden_dim] tensor: mean(pos_acts) - mean(neg_acts).
    """
    model.eval()
    collector = build_collector(model, layer=layer, component=component)

    pos_acts = collect_activations(collector, tokenizer, pos_texts, unit_location, save_path=pos_save_path)
    neg_acts = collect_activations(collector, tokenizer, neg_texts, unit_location, save_path=neg_save_path)

    return (pos_acts - neg_acts).mean(dim=0)


def compute_mean_diff_pooled(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    pos_texts: List[str],
    neg_texts: List[str],
    layer: int,
    component: str = "block_output",
    pos_save_path: Optional[str] = None,
    neg_save_path: Optional[str] = None,
) -> torch.Tensor:
    """Like `compute_mean_diff`, but averages over every token in each text
    instead of reading a single token position (see
    `collect_mean_pooled_activations`) -- use this for sentence-level
    properties (e.g. "which language is this") rather than properties
    concentrated at a fixed position.

    Returns a [hidden_dim] tensor: mean(pos_acts) - mean(neg_acts).
    """
    model.eval()

    pos_acts = collect_mean_pooled_activations(model, tokenizer, pos_texts, layer, component, save_path=pos_save_path)
    neg_acts = collect_mean_pooled_activations(model, tokenizer, neg_texts, layer, component, save_path=neg_save_path)

    return (pos_acts - neg_acts).mean(dim=0)


def compute_geometry_median_diff(
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        pos_texts: List[str],
        neg_texts: List[str],
        layer: int,
        component: str = "block_output",
        unit_location: int = 0,
        pos_save_path: Optional[str] = None,
        neg_save_path: Optional[str] = None,
)-> torch.Tensor:
    """Compute the geometric median difference steering vector between `pos_texts` and
    `neg_texts` at the given layer/component, using the activation at
    `unit_location`.

    If `pos_save_path`/`neg_save_path` are given, the raw collected
    activations are also cached there (see `collect_activations`).

    Returns a [hidden_dim] tensor: geometric_median(pos_acts) - geometric_median(neg_acts).
    """
    model.eval()
    collector = build_collector(model, layer=layer, component=component)

    pos_acts = collect_activations(collector, tokenizer, pos_texts, unit_location, save_path=pos_save_path)
    neg_acts = collect_activations(collector, tokenizer, neg_texts, unit_location, save_path=neg_save_path)

    pos_median = pv.geometry_median(pos_acts)
    neg_median = pv.geometry_median(neg_acts)

    return pos_median - neg_median


# --- Iterative reweighted DiM ------------------------------------------------
#
# Plain DiM (`compute_mean_diff` above) is mu_hat = normalize(mean(pos) -
# mean(neg)), which implicitly weights every example equally. If the pool is
# heterogeneous -- some examples point in a very different direction than the
# population mean, e.g. because they come from a different sub-behavior or
# are noisy/mislabeled -- equal weighting lets those examples drag the
# estimate around.
#
# `compute_robust_mean_diff` instead implements a soft, self-consistent
# downweighting scheme, ported from the paired/unpaired estimators in the
# sibling dim_angle_analysis repo (reweighted_dim.py /
# reweighted_dim_unpaired.py), but written for unpaired pos/neg activation
# tensors (the only shape `collect_activations` produces):
#   1. K-fold cross-fitting within each group: fold k's weights are set
#      using the direction estimated from the OTHER folds, so an example
#      never influences its own weight.
#   2. For example x_i in fold k, project onto the current direction mu:
#        a_i     = x_i . mu                    (signed alignment)
#        tau_i^2 = || (I - mu mu^T) x_i ||^2    (out-of-direction "noise")
#      Shrink tau_i^2 toward the fold's mean (single-sample variance
#      estimates are themselves noisy) and form
#        w_i = 1 / (tau_tilde_i^2 + lambda)
#      i.e. upweight examples with small out-of-direction noise; there is
#      no relu/sign-gating here (unlike the paired version) since a
#      negative a_i is meaningless for a single class's own samples around
#      their own mean -- only the noise term discriminates.
#   3. Clip weights to c/N, renormalize, recompute mu_hat from the
#      reweighted group means, repeat T times.

def _fold_assignment(n: int, K: int, generator: torch.Generator) -> torch.Tensor:
    """Randomly assign n items to K folds; returns a length-n LongTensor of fold ids."""
    idx = torch.randperm(n, generator=generator)
    fold_id = torch.empty(n, dtype=torch.long)
    for k, fold in enumerate(idx.chunk(K)):
        fold_id[fold] = k
    return fold_id


def _knn_outlier_score(X: torch.Tensor, fold_id: torch.Tensor, K: int, k_neighbors: int) -> torch.Tensor:
    """Per-example outlier score: mean distance (in the full activation
    space, NOT projected onto any direction) to its `k_neighbors` nearest
    neighbors within the group, using the other folds as the neighbor pool
    (cross-fitting, so a sample never neighbors itself).

    Unlike tau2 (residual norm after projecting out `mu`), this is
    sensitive to displacement *along* `mu` too -- see
    results/translation_robustness_report.md: tau2 could not distinguish
    a genuine cross-language outlier from clean same-language sentences
    (the outlier's projected-out residual was not anomalous), but the
    outlier's distance to its nearest neighbors in the *unprojected* space
    was ~20% larger than clean same-group samples', because the thing that
    makes it an outlier is primarily its displacement along mu itself.
    """
    n = X.shape[0]
    score = torch.empty(n, dtype=X.dtype, device=X.device)
    for k in range(K):
        mask = fold_id == k
        pool = X[~mask]
        d = torch.cdist(X[mask], pool)
        k_use = min(k_neighbors, pool.shape[0])
        knn, _ = d.topk(k_use, dim=1, largest=False)
        score[mask] = knn.mean(dim=1)
    return score


def _tau2_score(X: torch.Tensor, mu: torch.Tensor, fold_id: torch.Tensor, K: int, normalize_scale: bool) -> torch.Tensor:
    """Out-of-direction residual norm ||(I - mu mu^T) x_i||^2, K-fold cross-fit."""
    n = X.shape[0]
    score = torch.empty(n, dtype=X.dtype, device=X.device)
    for k in range(K):
        mask = fold_id == k
        Xk = X[mask]
        proj_coef = Xk @ mu
        resid = Xk - torch.outer(proj_coef, mu)
        score[mask] = (resid ** 2).sum(dim=1)
    if normalize_scale:
        total_energy = (X ** 2).sum(dim=1)
        score = score / torch.clamp(total_energy, min=1e-8)
    return score


def _cosine_agreement_score(X: torch.Tensor, other_group_mean: torch.Tensor, mu: torch.Tensor, fold_id: torch.Tensor, K: int) -> torch.Tensor:
    """Per-example outlier score based on DIRECTION, not distance: for each
    sample x_i in this group, form its own individual "mini mean-diff"
    direction (x_i - other_group_mean) and measure how well it AGREES with
    the current `mu` via cosine similarity. Returns 1 - cosine_similarity
    (so 0 = perfect agreement/low score/high weight, up to 2 = fully
    anti-aligned), K-fold cross-fit (mu is passed in already fit on other
    folds, consistent with how `_reweight_one_group` calls the other score
    functions).

    Motivation (see arxiv 2505.22637, "Understanding (Un)Reliability of
    Steering Vectors in Language Models"): that paper finds the cosine
    similarity between each individual training example's activation-
    difference direction and the resulting mean steering vector is a
    strong predictor (Spearman rho ~0.76-0.78) of whether that steering
    vector actually works downstream -- a far stronger signal than
    anything based on residual norm/distance. It's also a better fit for
    this high-dimensional, low-sample-size regime than tau2/kNN/
    Mahalanobis (see results/translation_robustness_report.md): all of
    those depend on comparing norms/distances across a ~4096-dim space,
    which is exactly where distance concentration (curse of
    dimensionality) makes "near" and "far" stop being meaningful -- cosine
    similarity between two SPECIFIC directions doesn't suffer the same
    failure mode, because it's not asking "how far is this point from a
    typical point" (ill-posed in high-D with few samples) but "does this
    one direction point the same way as that one direction" (a
    well-posed question regardless of dimension).
    """
    n = X.shape[0]
    score = torch.empty(n, dtype=X.dtype, device=X.device)
    for k in range(K):
        mask = fold_id == k
        individual_dir = X[mask] - other_group_mean
        cos = torch.nn.functional.normalize(individual_dir, dim=1) @ mu
        score[mask] = 1.0 - cos
    return score


def _dist_to_group_mean_score(X: torch.Tensor, fold_id: torch.Tensor, K: int) -> torch.Tensor:
    """Squared distance from each sample to its OWN fold's complementary
    pool mean (i.e. the group mean computed without this sample's fold,
    cross-fit like everything else). Unlike kNN-to-nearest-neighbors, a
    cluster of outliers can't "hide" each other here: a fold's mean is an
    average over every other sample in the pool, so a block of outliers
    pulls the mean only slightly (as long as they're a minority of the
    pool) rather than supplying each other as deceptively-close neighbors.
    """
    n = X.shape[0]
    score = torch.empty(n, dtype=X.dtype, device=X.device)
    for k in range(K):
        mask = fold_id == k
        pool_mean = X[~mask].mean(dim=0)
        diff = X[mask] - pool_mean
        score[mask] = (diff ** 2).sum(dim=1)
    return score


def _normalize_01(score: torch.Tensor) -> torch.Tensor:
    """Min-max normalize to [0, 1] so heterogeneous score scales can be
    combined (e.g. with max()) without one dominating purely due to units."""
    lo, hi = score.min(), score.max()
    if (hi - lo) < 1e-12:
        return torch.zeros_like(score)
    return (score - lo) / (hi - lo)


def _reweight_one_group(
    X: torch.Tensor,
    mu: torch.Tensor,
    fold_id: torch.Tensor,
    K: int,
    gamma: float,
    lam: float,
    c: float,
    normalize_scale: bool = False,
    score_mode: str = "tau2",
    k_neighbors: int = 10,
    other_group_mean: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return new weights (summing to 1) for one group's samples, given the
    current direction `mu`, using K-fold cross-fitting.

    `score_mode`:
      "tau2" (default) -- original scheme: out-of-direction residual norm
        ||(I - mu mu^T) x_i||^2. This only sees displacement orthogonal to
        `mu`; an outlier whose main anomaly is *along* `mu` (e.g. a
        different-language sentence, whose activation differs from clean
        same-group samples mostly in its projection onto the pos/neg
        direction itself) can look perfectly "clean" by this score -- see
        results/translation_robustness_report.md, where tau2 assigned
        genuine cross-language outliers *lower* noise (hence *higher*
        weight) than clean samples, making reweighting actively harmful.
      "knn" -- mean distance to the sample's k nearest neighbors within
        its own group, computed in the full (unprojected) activation
        space (see `_knn_outlier_score`). Captures displacement in any
        direction, not just orthogonal to `mu`. Works when outliers are
        rare, but degrades as the outlier fraction grows: outliers start
        neighboring EACH OTHER (a cluster of corrupted samples looks
        locally dense to itself), so their own kNN distance shrinks back
        down and they stop looking anomalous -- confirmed empirically at
        outlier_frac=0.2-0.4, where "knn" alone performed worse than tau2.
      "combined" -- max(normalize(tau2), normalize(dist_to_group_mean))
        per example. `dist_to_group_mean` (see
        `_dist_to_group_mean_score`) doesn't have the "knn" mode's
        clustering blind spot, because a fold's mean averages over the
        WHOLE complementary pool rather than a handful of nearest points
        -- a minority of outliers can't shift it enough to make
        themselves look central. Taking the max of the two
        min-max-normalized scores means an example only needs ONE of
        "far from the group mean" or "large off-mu residual" to be
        true to get downweighted, covering both the along-mu and
        orthogonal-to-mu anomaly cases that tau2 alone misses.
      "cosine" -- 1 - cosine_similarity(x_i - other_group_mean, mu) (see
        `_cosine_agreement_score`). Downweights samples whose own
        individual mean-diff-style direction disagrees with the current
        `mu`, rather than samples that are simply far from a mean/
        neighbor pool. Motivated by arxiv 2505.22637's finding that
        per-example direction agreement (not residual distance) is what
        actually predicts whether a steering vector works -- and because
        comparing two specific directions via cosine similarity doesn't
        suffer the curse-of-dimensionality breakdown that distance-based
        scores (tau2/knn/combined) hit in this ~4096-dim, few-hundred-
        sample regime. Requires `other_group_mean` (the OTHER class's
        mean, e.g. pass neg's mean when reweighting pos).

    `normalize_scale`: if True (score_mode="tau2" only), tau2 is divided
    by each sample's own ||x_i||^2 before thresholding/clipping, turning
    it into a *fraction of that sample's total energy lying off `mu`*
    rather than an absolute residual norm. (Tried as a fix for the same
    tau2 failure mode above; empirically did not help -- the outlier's
    off-mu residual was not anomalous even as a fraction of its own norm.
    Kept for reference/comparison, off by default.)
    """
    n = X.shape[0]

    if score_mode == "knn":
        score = _knn_outlier_score(X, fold_id, K, k_neighbors)
        score = score ** 2  # square distance, same units as tau2 (squared norm)
    elif score_mode == "tau2":
        score = _tau2_score(X, mu, fold_id, K, normalize_scale)
    elif score_mode == "combined":
        tau2 = _tau2_score(X, mu, fold_id, K, normalize_scale=False)
        dist_mean = _dist_to_group_mean_score(X, fold_id, K)
        score = torch.maximum(_normalize_01(tau2), _normalize_01(dist_mean))
    elif score_mode == "cosine":
        if other_group_mean is None:
            raise ValueError("score_mode='cosine' requires other_group_mean")
        score = _cosine_agreement_score(X, other_group_mean, mu, fold_id, K)
    else:
        raise ValueError(f"unknown score_mode {score_mode!r}")

    score_tilde = (1 - gamma) * score + gamma * score.mean()
    w = 1.0 / (score_tilde + lam)
    w = torch.clamp(w, min=0.0, max=c / n)
    return w / w.sum()


def robust_dim(
    pos: torch.Tensor,
    neg: torch.Tensor,
    K: int = 5,
    gamma: float = 0.3,
    lam: float = 0.01,
    c: float = 5.0,
    T: int = 10,
    seed: int = 42,
    verbose: bool = False,
    normalize_scale: bool = False,
    score_mode: str = "tau2",
    k_neighbors: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Iteratively reweighted DiM direction for unpaired pos/neg activation
    tensors (see module docstring above for the algorithm).

    `score_mode`/`k_neighbors`/`normalize_scale`: see
    `_reweight_one_group` for the outlier-score options. Defaults
    (`score_mode="tau2"`) keep existing behavior unchanged; use
    `score_mode="knn"` for outliers whose main anomaly is displacement
    along `mu` itself (e.g. cross-language/content outliers), where tau2
    fails to distinguish them from clean samples -- see
    results/translation_robustness_report.md.

    Returns (mu, w_pos, w_neg, plain_mu):
      mu       -- unit vector, the final reweighted direction
      w_pos    -- per-example weights for `pos` (sum to 1)
      w_neg    -- per-example weights for `neg` (sum to 1)
      plain_mu -- unit vector, the plain (unweighted) DiM direction, for comparison
    """
    generator = torch.Generator().manual_seed(seed)
    fold_pos = _fold_assignment(pos.shape[0], K, generator)
    fold_neg = _fold_assignment(neg.shape[0], K, generator)

    plain_mu = torch.nn.functional.normalize(pos.mean(dim=0) - neg.mean(dim=0), dim=0)
    mu = plain_mu.clone()

    w_pos = torch.full((pos.shape[0],), 1.0 / pos.shape[0], dtype=pos.dtype)
    w_neg = torch.full((neg.shape[0],), 1.0 / neg.shape[0], dtype=neg.dtype)
    mean_pos, mean_neg = pos.mean(dim=0), neg.mean(dim=0)

    for t in range(T):
        w_pos = _reweight_one_group(pos, mu, fold_pos, K, gamma, lam, c, normalize_scale=normalize_scale, score_mode=score_mode, k_neighbors=k_neighbors, other_group_mean=mean_neg)
        w_neg = _reweight_one_group(neg, mu, fold_neg, K, gamma, lam, c, normalize_scale=normalize_scale, score_mode=score_mode, k_neighbors=k_neighbors, other_group_mean=mean_pos)

        mean_pos = (w_pos[:, None] * pos).sum(dim=0)
        mean_neg = (w_neg[:, None] * neg).sum(dim=0)
        mu = torch.nn.functional.normalize(mean_pos - mean_neg, dim=0)

        if verbose:
            cos = torch.clamp(mu @ plain_mu, -1.0, 1.0)
            angle = torch.rad2deg(torch.arccos(cos)).item()
            n_eff_pos = 1.0 / (w_pos ** 2).sum().item()
            n_eff_neg = 1.0 / (w_neg ** 2).sum().item()
            print(f"  iter {t + 1}/{T}: angle-to-plain={angle:.2f} deg, "
                  f"N_eff_pos={n_eff_pos:.1f}/{pos.shape[0]}, "
                  f"N_eff_neg={n_eff_neg:.1f}/{neg.shape[0]}")

    return mu, w_pos, w_neg, plain_mu


def compute_robust_mean_diff(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    pos_texts: List[str],
    neg_texts: List[str],
    layer: int,
    component: str = "block_output",
    unit_location: int = 0,
    pos_save_path: Optional[str] = None,
    neg_save_path: Optional[str] = None,
    K: int = 5,
    gamma: float = 0.3,
    lam: float = 0.01,
    c: float = 5.0,
    T: int = 10,
    seed: int = 42,
    verbose: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collect activations for `pos_texts`/`neg_texts` and compute the
    iteratively reweighted DiM direction between them (see `robust_dim`).

    If `pos_save_path`/`neg_save_path` are given, the raw collected
    activations are also cached there (see `collect_activations`).

    Returns (mu, w_pos, w_neg, plain_mu) -- see `robust_dim`.
    """
    model.eval()
    collector = build_collector(model, layer=layer, component=component)

    pos_acts = collect_activations(collector, tokenizer, pos_texts, unit_location, save_path=pos_save_path)
    neg_acts = collect_activations(collector, tokenizer, neg_texts, unit_location, save_path=neg_save_path)

    return robust_dim(pos_acts, neg_acts, K=K, gamma=gamma, lam=lam, c=c, T=T, seed=seed, verbose=verbose)


def compute_robust_mean_diff_pooled(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    pos_texts: List[str],
    neg_texts: List[str],
    layer: int,
    component: str = "block_output",
    pos_save_path: Optional[str] = None,
    neg_save_path: Optional[str] = None,
    K: int = 5,
    gamma: float = 0.3,
    lam: float = 0.01,
    c: float = 5.0,
    T: int = 10,
    seed: int = 42,
    verbose: bool = False,
    normalize_scale: bool = False,
    score_mode: str = "tau2",
    k_neighbors: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Like `compute_robust_mean_diff`, but collects activations with
    `collect_mean_pooled_activations` (mean over every token) instead of a
    single fixed token position -- use this for sentence-level properties
    (e.g. "which language is this"), matching `compute_mean_diff_pooled`.

    `normalize_scale`/`score_mode`/`k_neighbors`: see `robust_dim`.

    Returns (mu, w_pos, w_neg, plain_mu) -- see `robust_dim`.
    """
    model.eval()

    pos_acts = collect_mean_pooled_activations(model, tokenizer, pos_texts, layer, component, save_path=pos_save_path)
    neg_acts = collect_mean_pooled_activations(model, tokenizer, neg_texts, layer, component, save_path=neg_save_path)

    return robust_dim(pos_acts, neg_acts, K=K, gamma=gamma, lam=lam, c=c, T=T, seed=seed, verbose=verbose, normalize_scale=normalize_scale, score_mode=score_mode, k_neighbors=k_neighbors)


# --- Coordinate-wise median-of-means (Lee-Valiant-style) ---------------------
#
# Every score_mode above (tau2/knn/combined/cosine) scores each example as
# a whole, using some full-vector distance or similarity, then reweights
# the ordinary mean accordingly. The dataset-corruption-in-steering
# literature (arXiv:2603.03206) reports that this family of methods
# generally struggles in the steering regime (d~4096, n~hundreds, i.e.
# d >> n), and that their best-performing baseline instead replaces the
# high-dimensional mean computation itself with coordinate-wise 1-D
# robust mean estimation (median-of-means per Lee & Valiant 2022, applied
# independently to each of the d dimensions, then reassembled into a
# vector) -- entirely avoiding whole-vector distances.
#
# median_of_means(x_1..x_n) for a single scalar coordinate: split the n
# values into `n_buckets` random buckets, take each bucket's mean, then
# take the MEDIAN of those bucket means. A 1-D outlier can corrupt at most
# the handful of buckets it lands in; as long as outliers don't make up
# more than roughly half of all buckets, the median of bucket means stays
# close to the true mean. Applying this per-coordinate sidesteps distance
# concentration entirely, since no notion of "near" or "far" in the full
# d-dimensional space is ever computed.


def _median_of_means(X: torch.Tensor, n_buckets: int, generator: torch.Generator) -> torch.Tensor:
    """Coordinate-wise median-of-means estimate of X's mean. X: [n, d].
    Returns a [d] vector. Each of the d coordinates is estimated
    independently: split the n samples into `n_buckets` random buckets,
    average each bucket, then take the per-coordinate median across
    buckets."""
    n = X.shape[0]
    n_buckets = min(n_buckets, n)
    idx = torch.randperm(n, generator=generator)
    bucket_means = torch.stack([X[chunk].mean(dim=0) for chunk in idx.chunk(n_buckets)], dim=0)
    return bucket_means.median(dim=0).values


def coordinate_median_of_means_dim(
    pos: torch.Tensor,
    neg: torch.Tensor,
    n_buckets: int = 15,
    seed: int = 42,
) -> torch.Tensor:
    """Lee-Valiant-style robust mean-diff direction: estimate mean(pos) and
    mean(neg) independently per-coordinate via median-of-means (see
    `_median_of_means`), then take their difference -- instead of the
    plain sample mean `compute_mean_diff` uses, or any of `robust_dim`'s
    whole-vector-distance-based reweighting schemes.

    `n_buckets`: number of buckets each group's samples are split into.
    More buckets -> finer-grained median (closer to the plain mean when
    there's no contamination) but each bucket mean is noisier (fewer
    samples per bucket) and a given count of outliers corrupts a larger
    fraction of buckets. Lee & Valiant's analysis suggests buckets on the
    order of log(1/delta) for confidence 1-delta; ~10-20 is a reasonable
    default for the sample sizes used in this codebase (a few hundred per
    group).

    Returns a [hidden_dim] tensor: median_of_means(pos) - median_of_means(neg).
    """
    generator = torch.Generator().manual_seed(seed)
    mean_pos = _median_of_means(pos, n_buckets, generator)
    mean_neg = _median_of_means(neg, n_buckets, generator)
    return mean_pos - mean_neg


def compute_coordinate_median_of_means_dim_pooled(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    pos_texts: List[str],
    neg_texts: List[str],
    layer: int,
    component: str = "block_output",
    pos_save_path: Optional[str] = None,
    neg_save_path: Optional[str] = None,
    n_buckets: int = 15,
    seed: int = 42,
) -> torch.Tensor:
    """Like `compute_mean_diff_pooled`, but using
    `coordinate_median_of_means_dim` instead of the plain sample mean --
    see that function's docstring.

    Returns a [hidden_dim] tensor.
    """
    model.eval()
    pos_acts = collect_mean_pooled_activations(model, tokenizer, pos_texts, layer, component, save_path=pos_save_path)
    neg_acts = collect_mean_pooled_activations(model, tokenizer, neg_texts, layer, component, save_path=neg_save_path)
    return coordinate_median_of_means_dim(pos_acts, neg_acts, n_buckets=n_buckets, seed=seed)
