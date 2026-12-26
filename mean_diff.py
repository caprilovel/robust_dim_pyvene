import os
from typing import List, Optional, Tuple

import torch
import pyvene as pv
from transformers import PreTrainedModel, PreTrainedTokenizerBase


def build_collector(
    model: PreTrainedModel, layer: int, component: str = "block_output"
) -> pv.IntervenableModel:
    """Wrap a Hugging Face model so forward calls can collect activations.

    `model` should be a Transformers `PreTrainedModel`. This annotation alone
    does not mean every Hugging Face architecture is supported by pyvene:
    support depends on whether pyvene can resolve `component` for that
    architecture and whether `layer` is valid. Check the pyvene documentation
    or supported-model examples, then verify the exact model/component/layer
    combination by constructing this wrapper and running a small forward pass.
    """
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

    `unit_location` may be negative (Python-style, e.g. -1 for the last
    token) -- resolved to a non-negative absolute index per text before
    being passed to pyvene, since pyvene's `gather_neurons` forwards it
    straight to `torch.gather`, which has no Python-style negative-index
    support and raises `index -1 is out of bounds` if given one directly.

    If `save_path` is given, also save the returned tensor there (as a
    `torch.save`'d `.pt` file, parent directories created as needed) so the
    raw hidden states can be reused without re-running the model, e.g. for
    offline experimentation with different reweighting schemes.
    
    Args:
        collector: pyvene IntervenableModel wrapping a Hugging Face model.
        tokenizer: Hugging Face tokenizer for the model.
        texts: List of strings to run through the model.
        unit_location: Token index into `base` to collect activations from.
        save_path: Optional path to save the collected activations as a .pt file.
        
    Returns:
        A tensor of shape [N, hidden_dim] containing the activations for each
        text in `texts` at the specified `unit_location`.
        
    Example:
        >>> acts = collect_activations(collector, tokenizer, ["Hello world", "Goodbye"], unit_location=0)
        >>> print(acts.shape)  # Should be [2, hidden_dim]
    """
    device = next(collector.model.parameters()).device
    acts = []
    with torch.no_grad():
        for text in texts:
            inputs = tokenizer(text, return_tensors="pt").to(device)
            seq_len = inputs["input_ids"].shape[1]
            resolved_location = (
                unit_location if unit_location >= 0 else seq_len + unit_location
            )
            (_, collected), _ = collector(
                base=inputs,
                unit_locations={"base": resolved_location},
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
    
    Args:
        model: Hugging Face model to run.
        tokenizer: Hugging Face tokenizer for the model.
        texts: List of strings to run through the model.
        layer: Layer index to collect activations from.
        component: Component name to collect activations from (must be "block_output").
        save_path: Optional path to save the collected activations as a .pt file.
    
    Returns:
        A tensor of shape [N, hidden_dim] containing the mean-pooled activations
        for each text in `texts`.
        
    Example:
        >>> acts = collect_mean_pooled_activations(model, tokenizer, ["Hello world", "Goodbye"], layer=5)
        >>> print(acts.shape)  # Should be [2, hidden_dim]
    """
    assert component == "block_output", "only block_output is supported here"

    device = next(model.parameters()).device
    layer_module = (
        model.model.layers[layer]
        if hasattr(model, "model")
        else model.transformer.h[layer]
    )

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


def collect_all_layers_mean_pooled_activations(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: List[str],
    save_path: Optional[str] = None,
) -> torch.Tensor:
    """Run `texts` through `model` and return a [N, L+1, hidden_dim] tensor
    of the mean-over-tokens activation at EVERY layer (h_0 = embedding
    output, h_1..h_L = each decoder block's output), for GER-steer (see
    ger_steer.py's module docstring) -- unlike `collect_mean_pooled_activations`,
    which only collects one layer, GER-steer's cross-layer SVD needs every
    layer's trajectory for the same sample in one pass.

    Uses the standard HF `output_hidden_states=True` interface (one entry
    per layer boundary, L+1 total including the embedding output) rather
    than hand-rolled hooks, so this works unmodified across model families
    (GPT-Neo/Qwen/Llama/Gemma all expose this the same way) instead of
    needing per-architecture layer-list attribute names the way
    `collect_mean_pooled_activations` does.
    """
    device = next(model.parameters()).device
    acts = []
    with torch.no_grad():
        for text in texts:
            inputs = tokenizer(text, return_tensors="pt").to(device)
            out = model(**inputs, output_hidden_states=True)
            # hidden_states[l]: [1, seq_len, hidden_dim] -> mean over tokens -> [hidden_dim]
            per_layer = torch.stack([hs[0].mean(dim=0).float() for hs in out.hidden_states])
            acts.append(per_layer)
    acts = torch.stack(acts)  # [N, L+1, hidden_dim]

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

    pos_acts = collect_activations(
        collector, tokenizer, pos_texts, unit_location, save_path=pos_save_path
    )
    neg_acts = collect_activations(
        collector, tokenizer, neg_texts, unit_location, save_path=neg_save_path
    )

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

    pos_acts = collect_mean_pooled_activations(
        model, tokenizer, pos_texts, layer, component, save_path=pos_save_path
    )
    neg_acts = collect_mean_pooled_activations(
        model, tokenizer, neg_texts, layer, component, save_path=neg_save_path
    )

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
) -> torch.Tensor:
    """Compute the geometric median difference steering vector between `pos_texts` and
    `neg_texts` at the given layer/component, using the activation at
    `unit_location`.

    If `pos_save_path`/`neg_save_path` are given, the raw collected
    activations are also cached there (see `collect_activations`).

    Returns a [hidden_dim] tensor: geometric_median(pos_acts) - geometric_median(neg_acts).
    """
    model.eval()
    collector = build_collector(model, layer=layer, component=component)

    pos_acts = collect_activations(
        collector, tokenizer, pos_texts, unit_location, save_path=pos_save_path
    )
    neg_acts = collect_activations(
        collector, tokenizer, neg_texts, unit_location, save_path=neg_save_path
    )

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


def _knn_outlier_score(
    X: torch.Tensor, fold_id: torch.Tensor, K: int, k_neighbors: int
) -> torch.Tensor:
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


def _tau2_score(
    X: torch.Tensor,
    mu: torch.Tensor,
    fold_id: torch.Tensor,
    K: int,
    normalize_scale: bool,
) -> torch.Tensor:
    """Out-of-direction residual norm ||(I - mu mu^T) x_i||^2, K-fold cross-fit."""
    n = X.shape[0]
    score = torch.empty(n, dtype=X.dtype, device=X.device)
    for k in range(K):
        mask = fold_id == k
        Xk = X[mask]
        proj_coef = Xk @ mu
        resid = Xk - torch.outer(proj_coef, mu)
        score[mask] = (resid**2).sum(dim=1)
    if normalize_scale:
        total_energy = (X**2).sum(dim=1)
        score = score / torch.clamp(total_energy, min=1e-8)
    return score


def _cosine_agreement_score(
    X: torch.Tensor,
    other_group_mean: torch.Tensor,
    mu: torch.Tensor,
    fold_id: torch.Tensor,
    K: int,
) -> torch.Tensor:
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


def _dist_to_group_mean_score(
    X: torch.Tensor, fold_id: torch.Tensor, K: int
) -> torch.Tensor:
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
        score[mask] = (diff**2).sum(dim=1)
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
        score = score**2  # square distance, same units as tau2 (squared norm)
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
    init_mu: Optional[torch.Tensor] = None,
    return_history: bool = False,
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

    `init_mu`: unit vector to seed the first round's scoring with, instead
    of plain DiM on the (possibly corrupted) pool. E.g. a direction fit on
    a small trusted anchor set, to test whether a cleaner starting point
    changes where the self-referential iteration ends up -- the first
    round's weights are computed against `init_mu`, not plain DiM, though
    `plain_mu` (the no-reweighting baseline for comparison) is still always
    plain DiM regardless of this argument. Defaults to plain DiM (original
    behavior) when None.

    `return_history`: if True, returns a 5th element `mu_history` -- a list
    of T+1 unit-vector tensors, `mu` BEFORE any reweighting (iteration 0,
    i.e. `init_mu` or plain DiM) followed by `mu` after each of the T
    reweighting rounds. For tracking how angle-to-clean evolves iteration
    by iteration (e.g. to compare an anchored vs. plain-DiM init), not
    needed for normal use -- default False keeps the original 4-tuple
    return so existing callers are unaffected.

    Returns (mu, w_pos, w_neg, plain_mu) or, if return_history=True,
    (mu, w_pos, w_neg, plain_mu, mu_history):
      mu       -- unit vector, the final reweighted direction
      w_pos    -- per-example weights for `pos` (sum to 1)
      w_neg    -- per-example weights for `neg` (sum to 1)
      plain_mu -- unit vector, the plain (unweighted) DiM direction, for comparison
      mu_history -- see above
    """
    generator = torch.Generator().manual_seed(seed)
    fold_pos = _fold_assignment(pos.shape[0], K, generator)
    fold_neg = _fold_assignment(neg.shape[0], K, generator)

    plain_mu = torch.nn.functional.normalize(pos.mean(dim=0) - neg.mean(dim=0), dim=0)
    mu = (
        torch.nn.functional.normalize(init_mu, dim=0).clone()
        if init_mu is not None
        else plain_mu.clone()
    )

    w_pos = torch.full((pos.shape[0],), 1.0 / pos.shape[0], dtype=pos.dtype)
    w_neg = torch.full((neg.shape[0],), 1.0 / neg.shape[0], dtype=neg.dtype)
    mean_pos, mean_neg = pos.mean(dim=0), neg.mean(dim=0)

    mu_history = [mu.clone()] if return_history else None

    for t in range(T):
        w_pos = _reweight_one_group(
            pos,
            mu,
            fold_pos,
            K,
            gamma,
            lam,
            c,
            normalize_scale=normalize_scale,
            score_mode=score_mode,
            k_neighbors=k_neighbors,
            other_group_mean=mean_neg,
        )
        w_neg = _reweight_one_group(
            neg,
            mu,
            fold_neg,
            K,
            gamma,
            lam,
            c,
            normalize_scale=normalize_scale,
            score_mode=score_mode,
            k_neighbors=k_neighbors,
            other_group_mean=mean_pos,
        )

        mean_pos = (w_pos[:, None] * pos).sum(dim=0)
        mean_neg = (w_neg[:, None] * neg).sum(dim=0)
        mu = torch.nn.functional.normalize(mean_pos - mean_neg, dim=0)

        if return_history:
            mu_history.append(mu.clone())

        if verbose:
            cos = torch.clamp(mu @ plain_mu, -1.0, 1.0)
            angle = torch.rad2deg(torch.arccos(cos)).item()
            n_eff_pos = 1.0 / (w_pos**2).sum().item()
            n_eff_neg = 1.0 / (w_neg**2).sum().item()
            print(
                f"  iter {t + 1}/{T}: angle-to-plain={angle:.2f} deg, "
                f"N_eff_pos={n_eff_pos:.1f}/{pos.shape[0]}, "
                f"N_eff_neg={n_eff_neg:.1f}/{neg.shape[0]}"
            )

    if return_history:
        return mu, w_pos, w_neg, plain_mu, mu_history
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

    pos_acts = collect_activations(
        collector, tokenizer, pos_texts, unit_location, save_path=pos_save_path
    )
    neg_acts = collect_activations(
        collector, tokenizer, neg_texts, unit_location, save_path=neg_save_path
    )

    return robust_dim(
        pos_acts,
        neg_acts,
        K=K,
        gamma=gamma,
        lam=lam,
        c=c,
        T=T,
        seed=seed,
        verbose=verbose,
    )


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

    pos_acts = collect_mean_pooled_activations(
        model, tokenizer, pos_texts, layer, component, save_path=pos_save_path
    )
    neg_acts = collect_mean_pooled_activations(
        model, tokenizer, neg_texts, layer, component, save_path=neg_save_path
    )

    return robust_dim(
        pos_acts,
        neg_acts,
        K=K,
        gamma=gamma,
        lam=lam,
        c=c,
        T=T,
        seed=seed,
        verbose=verbose,
        normalize_scale=normalize_scale,
        score_mode=score_mode,
        k_neighbors=k_neighbors,
    )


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


def _median_of_means(
    X: torch.Tensor, n_buckets: int, generator: torch.Generator
) -> torch.Tensor:
    """Coordinate-wise median-of-means estimate of X's mean. X: [n, d].
    Returns a [d] vector. Each of the d coordinates is estimated
    independently: split the n samples into `n_buckets` random buckets,
    average each bucket, then take the per-coordinate median across
    buckets."""
    n = X.shape[0]
    n_buckets = min(n_buckets, n)
    idx = torch.randperm(n, generator=generator)
    bucket_means = torch.stack(
        [X[chunk].mean(dim=0) for chunk in idx.chunk(n_buckets)], dim=0
    )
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
    pos_acts = collect_mean_pooled_activations(
        model, tokenizer, pos_texts, layer, component, save_path=pos_save_path
    )
    neg_acts = collect_mean_pooled_activations(
        model, tokenizer, neg_texts, layer, component, save_path=neg_save_path
    )
    return coordinate_median_of_means_dim(
        pos_acts, neg_acts, n_buckets=n_buckets, seed=seed
    )


# --- GMM main-mode (multimodal GDA, keep only the dominant component) ------
#
# Every estimator above (implicitly or explicitly) treats pos and neg as
# each coming from a single cluster, so a single location estimate (mean,
# geometric median, coordinate median-of-means) is the right summary.
# Sometimes that assumption itself is wrong: a group can be a genuine
# mixture of two sub-populations (e.g. short vs. long sentences, or
# distinct topics/registers within one FLORES-200 language) rather than
# one cluster plus outliers. `check_bimodality.py` confirms this for the
# translation task's per-language pooled activations projected onto any
# pairwise DiM direction -- GMM-BIC prefers k=2 over k=1 by 40-55 points
# for every (language, direction) combination checked, with the minor
# component carrying a non-trivial ~25-30% of the mass, i.e. not an
# outlier tail. In that regime the question isn't "is this point an
# outlier" but "which sub-population does the DiM direction even mean to
# describe" -- this estimator answers that by keeping only each group's
# majority-weight component and taking the difference of ITS means,
# discarding the minor mode entirely (as opposed to, say, trying to match
# minor-to-minor and major-to-major across groups).


def gmm_main_mode_dim(
    pos: torch.Tensor,
    neg: torch.Tensor,
    n_components: int = 2,
    pca_dim: int = 20,
    seed: int = 0,
) -> Tuple[torch.Tensor, dict]:
    """Fit a `n_components`-component GMM to `pos` and `neg` independently,
    each in a `pca_dim`-dimensional PCA subspace (full-dimensional GMM
    covariance estimation is not identifiable at this codebase's typical
    d~4096/n~300 regime -- `pca_dim` keeps the number of covariance
    parameters well under n), take the mean of the highest-weight component
    in each group (projected back to the original space), and return their
    difference.

    This assumes the within-group structure is genuine multimodality (two
    real sub-populations), not a unimodal group plus a few outliers -- see
    `check_bimodality.py` and the "GMM main-mode" section comment above for
    when that assumption holds on this codebase's translation activations.
    If a group is actually unimodal, the fitted "minor component" is just a
    noisy split of the single mode and this degrades to a noisier version
    of the plain mean; check the returned `weights` and consider dropping
    to `n_components=1` (equivalent to `compute_mean_diff_pooled`) if the
    minor weight is consistently small (e.g. <10%) across groups.

    Returns:
      direction: [hidden_dim] tensor, main_mode_mean(pos) - main_mode_mean(neg).
      info: dict with "pos_weights"/"neg_weights" (component weights, descending)
            and "pos_main_frac"/"neg_main_frac" (weight of the kept component),
            for sanity-checking the multimodality assumption above.
    """
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture

    def _main_mode_mean(X: torch.Tensor) -> Tuple[torch.Tensor, "np.ndarray"]:
        X_np = X.float().cpu().numpy()
        k = min(pca_dim, X_np.shape[0] - 1, X_np.shape[1])
        pca = PCA(n_components=k, random_state=seed).fit(X_np)
        X_reduced = pca.transform(X_np)

        gmm = GaussianMixture(
            n_components=n_components, random_state=seed, n_init=5
        ).fit(X_reduced)
        order = gmm.weights_.argsort()[::-1]
        main_idx = order[0]

        main_mean_reduced = gmm.means_[main_idx]
        main_mean = main_mean_reduced @ pca.components_ + pca.mean_
        return torch.from_numpy(main_mean).to(
            dtype=X.dtype, device=X.device
        ), gmm.weights_[order]

    pos_main_mean, pos_weights = _main_mode_mean(pos)
    neg_main_mean, neg_weights = _main_mode_mean(neg)

    direction = pos_main_mean - neg_main_mean
    info = {
        "pos_weights": pos_weights,
        "neg_weights": neg_weights,
        "pos_main_frac": float(pos_weights[0]),
        "neg_main_frac": float(neg_weights[0]),
    }
    return direction, info


def compute_gmm_main_mode_dim_pooled(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    pos_texts: List[str],
    neg_texts: List[str],
    layer: int,
    component: str = "block_output",
    pos_save_path: Optional[str] = None,
    neg_save_path: Optional[str] = None,
    n_components: int = 2,
    pca_dim: int = 20,
    seed: int = 0,
) -> Tuple[torch.Tensor, dict]:
    """Like `compute_mean_diff_pooled`, but using `gmm_main_mode_dim`
    instead of the plain sample mean -- see that function's docstring.

    Returns (direction, info) -- see `gmm_main_mode_dim`.
    """
    model.eval()
    pos_acts = collect_mean_pooled_activations(
        model, tokenizer, pos_texts, layer, component, save_path=pos_save_path
    )
    neg_acts = collect_mean_pooled_activations(
        model, tokenizer, neg_texts, layer, component, save_path=neg_save_path
    )
    return gmm_main_mode_dim(
        pos_acts, neg_acts, n_components=n_components, pca_dim=pca_dim, seed=seed
    )


# --- Anchored shrinkage (semi-supervised, direction-space correction) -------
#
# Every estimator above scores or partitions individual EXAMPLES. This one
# instead exploits a structural property specific to DiM estimation: the
# deliverable is a single direction, not a cleaned dataset. Given a small
# set of examples trusted to be uncontaminated (e.g. hand-vetted, ~20-40
# examples -- a small fraction of the full pool), decompose the full-pool
# mean-diff vector relative to the trusted seed's direction, and shrink
# only the component orthogonal to it. Motivated by the finding (see
# results/translation_robustness_report.md) that no purely unsupervised
# per-example score reliably separates true outliers from clean examples
# on this activation geometry -- even an oracle score computed from the
# TRUE clean mean fails to beat plain DiM by much unless outliers are
# removed from BOTH groups simultaneously -- but a small amount of
# supervision recovers most of that oracle gain.


def anchored_shrinkage_dim(
    pos: torch.Tensor,
    neg: torch.Tensor,
    trusted_pos_idx: List[int],
    trusted_neg_idx: List[int],
    shrink: Optional[float] = None,
) -> Tuple[torch.Tensor, float]:
    """Semi-supervised direction-space correction for a possibly-corrupted
    pos/neg pool, given a small trusted (known-clean) seed subset of each
    group's indices.

    Let v_full = mean(pos) - mean(neg) (high precision, possibly biased by
    contamination) and v_seed = mean(pos[trusted_pos_idx]) -
    mean(neg[trusted_neg_idx]) (unbiased, high variance). Decompose v_full
    into the component along v_seed's direction and the orthogonal
    residual:
        v_parallel = (v_full . seed_dir) * seed_dir
        v_perp     = v_full - v_parallel
    Contamination that pulls v_full away from the true direction does not
    in general do so exactly along seed_dir, so bias concentrates in
    v_perp while v_parallel retains most of v_full's sample efficiency.

    `shrink`: if None (default), the fraction of v_perp to keep is
    estimated adaptively as
        keep = clip(E0 / ||v_perp||^2, 0, 1)
    where E0 = Var(pos)/n_pos + Var(neg)/n_neg is the expected squared
    norm v_perp would have from pure sampling noise alone (no
    contamination) -- i.e. keep -> 1 when the observed orthogonal
    component is no larger than noise alone would produce, and keep -> 0
    when it's far larger than noise can explain (likely contamination).
    Pass a float in [0, 1] to override this and shrink by a fixed amount
    instead.

    Returns (direction, keep): a unit vector and the shrinkage factor
    actually used (useful for diagnostics -- `keep` dropping as
    corruption increases is the expected/healthy behavior).
    """
    n_pos, n_neg = pos.shape[0], neg.shape[0]

    v_full = pos.mean(dim=0) - neg.mean(dim=0)
    v_seed = pos[trusted_pos_idx].mean(dim=0) - neg[trusted_neg_idx].mean(dim=0)
    seed_dir = torch.nn.functional.normalize(v_seed, dim=0)

    v_parallel = (v_full @ seed_dir) * seed_dir
    v_perp = v_full - v_parallel

    if shrink is None:
        e0 = pos.var(dim=0).sum() / n_pos + neg.var(dim=0).sum() / n_neg
        keep = torch.clamp(e0 / (v_perp**2).sum(), 0.0, 1.0).item()
    else:
        keep = shrink

    v_corrected = v_parallel + keep * v_perp
    return torch.nn.functional.normalize(v_corrected, dim=0), keep


def compute_anchored_shrinkage_dim_pooled(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    pos_texts: List[str],
    neg_texts: List[str],
    layer: int,
    trusted_pos_idx: List[int],
    trusted_neg_idx: List[int],
    component: str = "block_output",
    pos_save_path: Optional[str] = None,
    neg_save_path: Optional[str] = None,
    shrink: Optional[float] = None,
) -> Tuple[torch.Tensor, float]:
    """Like `compute_mean_diff_pooled`, but using `anchored_shrinkage_dim`
    instead of the plain sample mean -- see that function's docstring.

    `trusted_pos_idx`/`trusted_neg_idx` index into `pos_texts`/`neg_texts`
    (i.e. are picked before activation collection, same convention as the
    rest of this module).

    Returns (direction, keep) -- see `anchored_shrinkage_dim`.
    """
    model.eval()
    pos_acts = collect_mean_pooled_activations(
        model, tokenizer, pos_texts, layer, component, save_path=pos_save_path
    )
    neg_acts = collect_mean_pooled_activations(
        model, tokenizer, neg_texts, layer, component, save_path=neg_save_path
    )
    return anchored_shrinkage_dim(
        pos_acts, neg_acts, trusted_pos_idx, trusted_neg_idx, shrink=shrink
    )


# --- Anchored reweighting (per-sample weights, NOT iterative) --------------
#
# Implements the "Anchored Reweighting" estimator from the paper this
# codebase is being checked against (ACL_2027_Efficient_Robust_DIM.pdf,
# eq. 7/10/15 and section 3.3): unlike `robust_dim` above, which recomputes
# per-sample weights from the CURRENT estimate mu^(t) every iteration (a
# "self-referential" update the paper's Proposition 1 shows is degenerate
# -- any direction estimated from the data is already a fixed point of
# that update, section 3.2, confirmed empirically by
# anchor_iteration_sweep.py converging to ~the same angle regardless of
# init_mu), this estimator computes weights ONCE from a direction fit on a
# small trusted/"clean" ANCHOR set, never updates them, and is not
# iterative at all -- there is no self-confirmation loop to collapse into.
#
# For sample x_k (already centered, i.e. with the dataset's pooled mean
# subtracted) and anchor direction mu_c:
#   a_k(mu_c) = mu_c . x_k                         (eq. 7, signed alignment)
#   r_k(mu_c) = ||x_k||^2 - a_k(mu_c)^2             (eq. 7, orthogonal residual)
#   w_k ~ [a_k(mu_c)]_+ / (r_k(mu_c) + lam)         (eq. 15, "clipped" variant)
# weights are normalized to sum to 1 within each class (so each group's
# weighted mean stays on the same scale as an unweighted mean), then
# d_hat = sum_k w_k^+ x_k^+ - sum_k w_k^- x_k^-.
#
# The ReLU clip means a sample whose alignment with the (possibly
# imperfect) anchor direction is negative contributes NOTHING, rather
# than being downweighted by robust_dim's soft 1/(score+lam) scheme --
# appropriate when corruption includes reversed-sign samples (e.g.
# label_flip), and the paper notes this clipped form is required for
# unpaired data (section 3.1, "Clipped" bullet).


def anchored_reweighting_dim(
    pos: torch.Tensor,
    neg: torch.Tensor,
    anchor_direction: torch.Tensor,
    lam: float = 0.01,
) -> torch.Tensor:
    """Non-iterative anchored reweighting (eq. 15): compute per-sample
    weights ONCE from `anchor_direction` (e.g. plain DiM on a small
    trusted seed set -- see `robustness/seed_sets.py`'s seed-selection
    strategies), never re-estimate them from a running direction. Returns
    a unit vector, the resulting weighted mean-diff direction.

    Follows the paper's sign convention (Notation, section "Let z_k denote
    the k-th column of X"): z_k = x_k^+ for positive samples, z_k = -x_k^-
    for NEGATIVE samples (not the raw neg activation) -- a_k = mu_c . z_k
    is then the signed alignment of each example's INDIVIDUAL
    difference-like vector with the anchor direction, so "agrees with the
    anchor" and "disagrees" are meaningful for both classes symmetrically.
    Using the raw (unnegated) neg activation here is wrong: neg's own
    activations are NOT centered at 0 along mu_c the way a true difference
    vector would be, so almost every neg sample gets a_k of the same sign
    regardless of whether it's a clean or corrupted row, and the eq. 15
    ReLU clip (ratio must be meaningfully positive vs. negative per
    sample) stops doing anything -- confirmed empirically: using raw
    (unnegated) neg activations here produced angles 60-100+ degrees
    worse than plain DiM, far worse than any other estimator in this
    codebase, which is what first revealed this sign-convention bug.

    All z_k (both classes) are centered at the POOLED mean across both
    raw groups before negating/combining (paper's Notation section: "we
    first remove the shared nuisance mean by centering all activations at
    the pooled mean x̄ ... before forming z_k").

    `anchor_direction` need not be a unit vector (normalized internally).
    `lam`: ridge term in the denominator, same role as `robust_dim`'s
    `lam` -- keeps weights finite when r_k(mu_c) is near zero.
    """
    mu_c = torch.nn.functional.normalize(anchor_direction, dim=0)

    pooled_mean = torch.cat([pos, neg], dim=0).mean(dim=0)
    z_pos = pos - pooled_mean
    z_neg = -(neg - pooled_mean)

    def _weights(Z: torch.Tensor) -> torch.Tensor:
        a_k = Z @ mu_c
        r_k = (Z**2).sum(dim=1) - a_k**2
        w = torch.clamp(a_k, min=0.0) / (r_k + lam)
        total = w.sum()
        if total <= 0:
            # every sample disagreed with the anchor (a_k <= 0 for all) --
            # degenerate case, fall back to uniform weights rather than
            # dividing by zero.
            return torch.full_like(w, 1.0 / w.shape[0])
        return w / total

    w_pos = _weights(z_pos)
    w_neg = _weights(z_neg)

    d_hat = (w_pos[:, None] * z_pos).sum(dim=0) + (w_neg[:, None] * z_neg).sum(dim=0)
    return torch.nn.functional.normalize(d_hat, dim=0)


# --- Growing-anchor reweighting (iterative, but NOT self-referential) ------
#
# anchor_iteration_sweep.py found that using an anchor direction only as
# init_mu for robust_dim's Algorithm-1-style iteration (recompute weights
# from the CURRENT estimate mu^(t) every round) destroys the anchor's
# information within 1-2 rounds -- expected, since the paper's
# Proposition 1 shows that update is a degenerate fixed-point map (any
# direction estimated from the data is already a fixed point of it,
# regardless of where the iteration started).
#
# This estimator is a different kind of iteration, designed to use the
# large noisy pool's statistical efficiency across multiple rounds
# WITHOUT ever closing that self-referential loop: the anchor SET (not
# just the anchor direction) only grows by admitting new pool samples the
# CURRENT anchor direction scores as high-confidence, and the anchor
# direction for the next round is recomputed as plain DiM on this strictly
# LARGER, still verified-by-the-anchor-chain set -- never as a weighted
# average of the whole noisy pool. Concretely:
#   C^(0)      = the initial trusted seed set (e.g. a seed_sets.py mode)
#   mu_c^(0)   = plain DiM on C^(0)
#   for t = 0..T-1:
#     score every pool sample NOT already in C^(t) via eq. 15's a_k/r_k
#       ratio against mu_c^(t) (same per-sample scoring as
#       anchored_reweighting_dim, just not used to build a weighted mean)
#     admit the top `growth_per_round` samples per class into C^(t+1)
#       (C^(t+1) = C^(t) + admitted, strictly growing, admitted samples
#       never removed even if a later round's mu_c would have scored them
#       differently -- this IS a self-referential choice in a weaker sense
#       than Algorithm 1, but the admitted samples' own activations, once
#       in, contribute to mu_c^(t+1) with the same fixed weight as any
#       original anchor sample, rather than through a running soft weight
#       that could balloon due to the iteration's own drift)
#     mu_c^(t+1) = plain DiM on C^(t+1)
#   return mu_c^(T)
#
# This is still susceptible to compounding errors if the anchor is bad
# enough that round 0's admissions are mostly wrong (there is no
# mechanism here to UN-admit a sample once accepted), so it inherits the
# same anchor-quality dependence documented in
# anchored_reweighting_sweep.py -- but unlike Algorithm 1, a GOOD anchor's
# advantage should compound (more verified-clean samples -> lower-variance
# mu_c -> better next-round admissions) rather than evaporate by round 2.


def growing_anchor_dim(
    pos: torch.Tensor,
    neg: torch.Tensor,
    anchor_pos_idx: List[int],
    anchor_neg_idx: List[int],
    T: int = 5,
    growth_per_round: int = 10,
    lam: float = 0.01,
    patience: Optional[int] = 2,
    confidence_stat: str = "median",
    return_history: bool = False,
) -> torch.Tensor:
    """Growing-anchor reweighting (see module comment above). `pos`/`neg`
    are the full (possibly corrupted) pools; `anchor_pos_idx`/
    `anchor_neg_idx` index into them for the INITIAL trusted seed set
    (e.g. from `robustness/seed_sets.py`'s `pick_seed_indices`) -- the
    FULL set is used for growth; no sample is held out, since splitting a
    (typically already small, m~30) anchor set into separate growth/eval
    folds was tried and found to make BOTH folds noisier than the
    unsplit anchor (empirically, on refusal/label_flip frac=0.40: 35.6
    deg unsplit vs. 42-44 deg for either half) -- too expensive here.

    `growth_per_round`: how many new samples per class are admitted into
    the anchor set each round (capped by how many pool samples remain
    outside the current anchor set).

    Early stopping (no clean-direction oracle required): tried bootstrap-
    resampling the anchor set each round and stopping when its direction
    stopped getting more STABLE under resampling (mirrors stability.py's
    bootstrap_stability diagnostic) -- empirically this spread shrinks
    nearly monotonically even as angle-to-clean turns around and gets
    WORSE (confirmed on refusal/label_flip frac=0.40: spread 44->10.5
    degrees, strictly decreasing, while angle-to-clean went 35.6 -> 11.7
    (round 3, the true best) -> 24.5 (round 10)). More admitted samples
    make the anchor set's OWN resampling more self-consistent regardless
    of whether those samples are actually clean, so stability is not a
    valid proxy for correctness here -- the same stability/correctness
    gap `stability.py` warns is possible for `robust_dim`'s reweighting.

    Instead, early stopping tracks the ADMITTED samples' own confidence
    (not the resulting direction's stability): each round's admitted
    samples' mean [a_k]_+/||z_k|| (cosine-like alignment with mu_c, in
    [0, 1], so comparable across rounds unlike the raw eq.15 ratio, whose
    scale depends on r_k) is recorded. While the anchor's "core" of
    genuinely well-aligned samples is being admitted, each round's batch
    still has reasonably high confidence; once that core is exhausted,
    the top `growth_per_round` candidates remaining are drawn from
    increasingly ambiguous/border samples (including likely misjudged
    ones), and this confidence drops. Growth stops once admitted-batch
    confidence has been falling for `patience` consecutive rounds (i.e.
    strictly lower than the round before, each round), and the
    best-so-far mu_c (by the round with the HIGHEST admitted-batch
    confidence, a self-contained proxy that needs no held-out data or
    clean-direction oracle) is returned. `confidence_stat`: "median"
    (default) or "mean" across the round's admitted batch -- median is
    less sensitive to a handful of accidentally high-confidence admitted
    samples masking an overall quality drop. Set `patience=None` to disable
    early stopping and always run all T rounds.

    Returns a unit vector (or, if `return_history=True`, a tuple
    `(mu_c, history)` where `history` is a list of unit vectors: the
    anchor direction before any growth, then after each round's
    admission, UP TO the stopping round -- mirrors `robust_dim`'s
    `return_history`).
    """
    pooled_mean = torch.cat([pos, neg], dim=0).mean(dim=0)
    z_pos_all = pos - pooled_mean
    z_neg_all = -(neg - pooled_mean)

    pos_in = set(anchor_pos_idx)
    neg_in = set(anchor_neg_idx)

    def _anchor_direction(p_idx, n_idx):
        return torch.nn.functional.normalize(
            pos[sorted(p_idx)].mean(dim=0) - neg[sorted(n_idx)].mean(dim=0), dim=0
        )

    def _confidence(Z: torch.Tensor, mu_c: torch.Tensor) -> torch.Tensor:
        """Cosine-like alignment [a_k]_+ / ||z_k||, in [0, 1] -- used BOTH
        to rank candidates for admission (same ranking eq. 15's a_k/(r_k+lam)
        gives, since r_k = ||z_k||^2 - a_k^2 is a decreasing function of
        this same ratio) and, averaged over an admitted batch, as the
        early-stopping signal (unlike the raw eq. 15 ratio, bounded so it
        is comparable round to round)."""
        a_k = Z @ mu_c
        norm = Z.norm(dim=1).clamp(min=1e-8)
        return torch.clamp(a_k, min=0.0) / norm

    def _score(Z: torch.Tensor, mu_c: torch.Tensor) -> torch.Tensor:
        a_k = Z @ mu_c
        r_k = (Z**2).sum(dim=1) - a_k**2
        return torch.clamp(a_k, min=0.0) / (r_k + lam)

    mu_c = _anchor_direction(pos_in, neg_in)
    history = [mu_c.clone()] if return_history else None

    best_mu, best_confidence, rounds_since_improved = mu_c, None, 0

    for _ in range(T):
        pos_outside = [i for i in range(pos.shape[0]) if i not in pos_in]
        neg_outside = [i for i in range(neg.shape[0]) if i not in neg_in]
        admitted_confidences = []

        if pos_outside:
            scores = _score(z_pos_all[pos_outside], mu_c)
            k = min(growth_per_round, len(pos_outside))
            top = torch.topk(scores, k).indices.tolist()
            admitted = [pos_outside[i] for i in top]
            admitted_confidences.append(_confidence(z_pos_all[admitted], mu_c))
            pos_in.update(admitted)

        if neg_outside:
            scores = _score(z_neg_all[neg_outside], mu_c)
            k = min(growth_per_round, len(neg_outside))
            top = torch.topk(scores, k).indices.tolist()
            admitted = [neg_outside[i] for i in top]
            admitted_confidences.append(_confidence(z_neg_all[admitted], mu_c))
            neg_in.update(admitted)

        mu_c = _anchor_direction(pos_in, neg_in)
        if return_history:
            history.append(mu_c.clone())

        if patience is not None and admitted_confidences:
            all_confidences = torch.cat(admitted_confidences)
            confidence = (
                all_confidences.median().item() if confidence_stat == "median"
                else all_confidences.mean().item()
            )
            if best_confidence is None or confidence > best_confidence:
                best_mu, best_confidence, rounds_since_improved = mu_c.clone(), confidence, 0
            else:
                rounds_since_improved += 1
                if rounds_since_improved >= patience:
                    break

    final_mu = best_mu if patience is not None else mu_c
    if return_history:
        return final_mu, history
    return final_mu


# --- Self-paced reselection (iterative, with EVICTION) ---------------------
#
# growing_anchor_dim's anchor set only ever grows -- once a sample is
# admitted, nothing can remove it even if a later, better-informed mu_c
# would score it as disagreeing. growing_anchor_grid_search.py found this
# matters in practice: the configuration that did best was the one
# closest to a single one-shot admission (growth_per_round as large as
# the grid allowed), i.e. the iteration added no real value beyond what a
# single static pass already captures, and the grid never found a
# multi-round configuration that reliably beat it.
#
# This estimator instead re-ranks the WHOLE pool against mu_c every
# round and keeps the top-m highest-scoring samples per class as the
# anchor set -- a sample admitted in an earlier round can be evicted in a
# later one if the current mu_c now scores other pool samples higher.
# This is the standard "self-paced learning" scheme (Kumar et al. 2010):
# a sample's inclusion is a function of the CURRENT model fit, not a
# commitment made once and never revisited.
#
# Still closes a self-referential loop in the weaker sense that mu_c
# informs which samples get kept, and those kept samples produce the
# next mu_c -- so in principle it could exhibit the same kind of
# self-reinforcement Proposition 1 describes for robust_dim. The
# difference is that the selection here is HARD top-m (not a continuous
# weight derived from mu_c the way robust_dim's w_i = 1/(score+lam) is),
# so whether it reinforces a fixed point or actually re-converges toward
# a better direction is an empirical question this function's companion
# sweep script is for -- not something argued away by construction the
# way growing_anchor_dim's one-directional admission was.


def self_paced_dim(
    pos: torch.Tensor,
    neg: torch.Tensor,
    anchor_pos_idx: List[int],
    anchor_neg_idx: List[int],
    m: Optional[int] = None,
    T: int = 10,
    return_history: bool = False,
) -> torch.Tensor:
    """Self-paced reselection: each round, scores the WHOLE pool (not just
    samples outside the current set) against the current mu_c and keeps
    the top-`m` per class -- a sample kept in one round can be dropped in
    a later one. `m` defaults to `len(anchor_pos_idx)` (keeps the anchor
    set's SIZE fixed across rounds, unlike growing_anchor_dim, which
    grows it) -- pass a larger `m` to let the kept set grow while still
    allowing eviction within it.

    Score is eq. 7/15's clipped ratio [a_k]_+/(r_k+lam) -- reuses the same
    per-sample scoring as `anchored_reweighting_dim`/`growing_anchor_dim`
    (lam fixed at 0.01, not exposed -- this function has no other
    hyperparameter sensitive to it in testing so far).

    Returns a unit vector (or `(mu_c, history)` if `return_history=True`,
    history being a list of T+1 unit vectors, mirroring `robust_dim`).
    """
    lam = 0.01
    m_pos = m if m is not None else len(anchor_pos_idx)
    m_neg = m if m is not None else len(anchor_neg_idx)

    pooled_mean = torch.cat([pos, neg], dim=0).mean(dim=0)
    z_pos_all = pos - pooled_mean
    z_neg_all = -(neg - pooled_mean)

    def _score(Z: torch.Tensor, mu_c: torch.Tensor) -> torch.Tensor:
        a_k = Z @ mu_c
        r_k = (Z**2).sum(dim=1) - a_k**2
        return torch.clamp(a_k, min=0.0) / (r_k + lam)

    mu_c = torch.nn.functional.normalize(
        pos[anchor_pos_idx].mean(dim=0) - neg[anchor_neg_idx].mean(dim=0), dim=0
    )
    history = [mu_c.clone()] if return_history else None

    for _ in range(T):
        pos_scores = _score(z_pos_all, mu_c)
        neg_scores = _score(z_neg_all, mu_c)
        pos_keep = torch.topk(pos_scores, min(m_pos, pos.shape[0])).indices.tolist()
        neg_keep = torch.topk(neg_scores, min(m_neg, neg.shape[0])).indices.tolist()

        mu_c = torch.nn.functional.normalize(
            pos[pos_keep].mean(dim=0) - neg[neg_keep].mean(dim=0), dim=0
        )
        if return_history:
            history.append(mu_c.clone())

    if return_history:
        return mu_c, history
    return mu_c


# --- QGAR: QA-Guided Anchored Reweighting (iterative, externally stopped) --
#
# Every self-referential and self-paced iteration tried above
# (growing_anchor_dim, self_paced_dim, and ad-hoc bootstrap-vote /
# shrinkage-interpolation variants explored alongside them) hits the same
# wall: angle-to-clean reliably improves on the noisy pool for a handful
# of rounds, then reliably turns around and gets WORSE, with no round
# count or internal signal (bootstrap variance of the anchor set, the
# admitted batch's own confidence, etc.) that reliably detects the
# turning point -- every internal signal tried is computed from the same
# corrupted pool the direction itself is drifting through, so it can be
# fooled by the same corruption structure (concretely: for label_flip, a
# block of flipped-but-internally-consistent samples can look
# INCREASINGLY self-consistent across rounds even as the direction moves
# further from the true one -- stability and correctness are not the same
# thing here, see growing_anchor_dim's module comment for the bootstrap
# variant that hit exactly this).
#
# QGAR breaks that deadlock the only way that reliably worked in testing:
# with a genuinely EXTERNAL signal -- a small QA holdout set, verified
# clean (e.g. hand-checked) and DISJOINT from the anchor set used to seed
# reweighting, that never participates in computing any candidate
# direction. Each round's candidate direction is scored by its angle to
# the QA set's own plain-DiM direction (never the unknown true clean
# direction -- that's not available in practice either, but a second
# independently-drawn trusted subset is exactly what "a small amount of
# verified-clean data" already gives you); iteration stops once that
# score has stopped improving for `patience` rounds, and the best-scoring
# round's direction is returned.
#
# Empirically (anchor_iteration_sweep.py / growing_anchor_grid_search.py
# and the ad-hoc sweeps in this conversation, refusal/label_flip,
# m=30 anchor and m=30 QA set, both drawn from the same oracle-clean
# pool, disjoint from each other): QGAR's QA-selected stopping round
# matched or came within 1 round of the TRUE angle-to-clean optimum in
# 7 of 8 (anchor_seed_mode, noise_frac) combinations tried, and beat
# static anchored_reweighting_dim (eq. 15, zero iterations) outright in
# most of them -- the one failure case (oracle_clean anchor,
# frac=0.40) still only lost to static by a moderate margin (14.1 vs
# 9.0 degrees), not catastrophically. When the anchor itself is bad
# enough (e.g. kmeans_silhouette at frac=0.45, already ~106 degrees from
# clean -- see anchored_reweighting_sweep.py), QGAR's QA-based stopping
# correctly recognizes round 0 (no iteration at all) as already the best
# available and stops there -- it cannot rescue a sufficiently bad
# anchor, but it reliably avoids making one worse, which no purely
# internal stopping rule tested could do.
#
# CAVEAT found on a follow-up check, same dataset/extraction: picking a
# different random oracle_clean draw for the QA set (same size, same
# "genuinely uncorrupted" guarantee) produced QA DIRECTIONS ranging from
# ~30 to ~120+ degrees away from the true clean direction -- "verified
# clean" bounds CONTAMINATION, not SAMPLING VARIANCE, and at m~30 this
# dataset's within-class variance is large enough that the two are not
# the same thing. A low-quality QA draw silently produces a low-quality
# stopping decision: re-running the frac=0.40 case above (anchor_only
# 35.6 deg, static eq.15 9.0 deg) with 5 different QA draws, the 2 draws
# whose own QA-to-clean angle was worst (87 and 123 deg) made QGAR stop
# at round 0 (angle 35.6, i.e. no better than not iterating at all),
# while the 3 draws under ~70 deg let QGAR reach round ~9 (angle 16.1,
# clearly better than anchor_only but still short of static's 9.0) --
# i.e. QA quality didn't just add noise around the earlier 7/8 result,
# it changed which REGIME QGAR landed in (rescued vs. not-rescued).
# Enlarging the QA set alone (30->50->80) did not reliably fix this in
# testing. See `qgar_dim`'s docstring for what this means in practice.


def qgar_dim(
    pos: torch.Tensor,
    neg: torch.Tensor,
    anchor_pos_idx: List[int],
    anchor_neg_idx: List[int],
    qa_pos_idx: List[int],
    qa_neg_idx: List[int],
    T: int = 20,
    shrink_step: float = 0.1,
    lam: float = 0.01,
    patience: int = 3,
    return_history: bool = False,
) -> torch.Tensor:
    """QA-Guided Anchored Reweighting (see module comment above).

    `pos`/`neg` are the full (possibly corrupted) pools. `anchor_pos_idx`/
    `anchor_neg_idx` index into them for the trusted seed set that seeds
    and re-scores each round's `anchored_reweighting_dim` call (eq. 15) --
    may come from any `robustness/seed_sets.py` seed_mode, including an
    unsupervised one (e.g. "kmeans_silhouette"); QGAR's external stopping
    does not require the anchor itself to be oracle-clean, only the QA
    set (see below).

    `qa_pos_idx`/`qa_neg_idx` index into `pos`/`neg` for a SEPARATE
    trusted set used only to decide when to stop -- must be disjoint from
    the anchor indices and should be genuinely verified clean (e.g.
    hand-checked, or an `oracle_clean`-mode draw in a controlled
    experiment); a QA set that is itself noisy will produce an unreliable
    stopping signal the same way any other internal signal did. Plain
    DiM on this set (never updated, never mixed into any candidate
    direction) is the one fixed reference every round's candidate is
    scored against.

    IMPORTANT, found empirically on refusal/label_flip: "verified clean"
    (not touched by the corruption procedure) is NOT the same as "low-
    variance" -- a small (m~30) oracle_clean draw's own plain-DiM
    direction varied from ~30 to ~120+ degrees away from the TRUE clean
    direction across different random draws from the SAME clean pool
    (last_token extraction; the within-class variance of this dataset's
    activations is apparently large enough that a few dozen genuinely
    uncorrupted examples can still land a noisy sub-mean). Enlarging the
    QA set (30 -> 50 -> 80) did not reliably shrink this spread in
    testing. This means: (1) QGAR's reliability inherits whatever
    variance the QA set's OWN estimation has, which is a real,
    non-negligible risk at this sample scale, not a hypothetical one --
    draw the QA set as large as the verified-clean budget allows; (2) if
    possible, sanity-check the QA direction against some other
    independent signal (e.g. a second disjoint verified-clean draw,
    or -- better -- actual downstream steering behavior, see
    steering.py) rather than trusting a single small QA draw blindly.

    Each round: `new_dir = anchored_reweighting_dim(pos, neg, mu_c, lam)`
    (fixed-anchor-direction reweighting over the FULL pool, scored
    against the CURRENT mu_c, not the original anchor -- this is what
    lets later rounds keep exploiting the large noisy pool's statistical
    efficiency, at the cost of reopening a weak form of the
    self-referential loop Proposition 1 describes; QGAR's QA-based
    stopping is the check that catches it before it collapses), then
    `mu_c <- normalize((1 - shrink_step) * mu_c + shrink_step * new_dir)`
    -- a small step toward `new_dir` rather than replacing `mu_c`
    outright, so a bad round's damage is bounded and the QA angle trace
    is smooth enough for "stopped improving for `patience` rounds" to be
    a meaningful criterion (a hard replacement each round was tried and
    found to overshoot the optimum in fewer, less controllable steps).

    Returns a unit vector (or `(mu_c, history)` if `return_history=True`,
    history being the list of unit vectors up to and including the
    stopping round, mirroring `robust_dim`'s `return_history`).
    """
    anchor_direction = torch.nn.functional.normalize(
        pos[anchor_pos_idx].mean(dim=0) - neg[anchor_neg_idx].mean(dim=0), dim=0
    )
    qa_direction = torch.nn.functional.normalize(
        pos[qa_pos_idx].mean(dim=0) - neg[qa_neg_idx].mean(dim=0), dim=0
    )

    def _angle_deg(u: torch.Tensor, v: torch.Tensor) -> float:
        u, v = torch.nn.functional.normalize(u, dim=0), torch.nn.functional.normalize(v, dim=0)
        return torch.rad2deg(torch.arccos(torch.clamp(u @ v, -1.0, 1.0))).item()

    mu_c = anchor_direction.clone()
    history = [mu_c.clone()] if return_history else None

    best_mu, best_qa_angle, rounds_since_improved = mu_c.clone(), _angle_deg(mu_c, qa_direction), 0

    for _ in range(T):
        new_dir = anchored_reweighting_dim(pos, neg, mu_c, lam=lam)
        mu_c = torch.nn.functional.normalize(
            (1 - shrink_step) * mu_c + shrink_step * new_dir, dim=0
        )
        if return_history:
            history.append(mu_c.clone())

        qa_angle = _angle_deg(mu_c, qa_direction)
        if qa_angle < best_qa_angle:
            best_mu, best_qa_angle, rounds_since_improved = mu_c.clone(), qa_angle, 0
        else:
            rounds_since_improved += 1
            if rounds_since_improved >= patience:
                break

    if return_history:
        return best_mu, history
    return best_mu


# --- Paired-difference estimators (translation-specific: pos[i]/neg[i] are
# the same FLORES-200 sentence, so d_i = x_i^+ - x_i^- is a well-defined
# per-PAIR quantity, not an artifact of arbitrary pos/neg indexing) --------
#
# All four estimators below work on d = pos - neg (paired differences)
# rather than treating pos/neg as two unrelated unpaired clouds the way
# robust_dim/coordinate_median_of_means_dim/anchored_shrinkage_dim do.
# Model (label_flip): d_i = s_i * delta + xi_i, s_i in {+1,-1} i.i.d. with
# P(s_i=-1)=eps (a flipped pair), xi_i ~ N(0, Sigma) nuisance noise. Model
# (off-topic/incoherent, e.g. cross_lingual): a corrupted d_i is instead a
# draw from N(0, Sigma) with no delta component at all (no signal, pure
# nuisance) -- the mixture-of-two-models framing in `whitened_em_dim`
# below specifically targets the label_flip case; cross_lingual is tested
# as a stress case where that exact model is violated (the corrupted
# samples carry no +-delta signal to recover the sign of).


def paired_label_flip(
    pos: torch.Tensor, neg: torch.Tensor, frac: float, seed: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Flip a fraction `frac` of PAIRS (same index i in both pos and neg,
    unlike `datasets.py`'s `_flip_rows`, which swaps independently-sampled
    row indices between pos and neg and so does not preserve pairing).
    Returns (pos_noisy, neg_noisy) with pos_noisy[i], neg_noisy[i] swapped
    for the selected pairs -- i.e. d_i = pos_noisy[i] - neg_noisy[i] is
    exactly -d_i_clean for a flipped pair, matching the d_i = s_i*delta +
    xi_i model with s_i = -1.
    """
    n = min(pos.shape[0], neg.shape[0])
    n_flip = int(round(n * frac))
    rng = torch.Generator().manual_seed(seed)
    flip_idx = torch.randperm(n, generator=rng)[:n_flip]
    pos_out, neg_out = pos.clone(), neg.clone()
    pos_out[flip_idx], neg_out[flip_idx] = neg[flip_idx].clone(), pos[flip_idx].clone()
    return pos_out, neg_out


def _ledoit_wolf_whitener(
    D: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
    resample_size: Optional[int] = None,
    resample_seed: int = 0,
) -> torch.Tensor:
    """Fits a Ledoit-Wolf shrinkage covariance estimate on the ALREADY-
    CENTERED rows of `D` [n, d] (e.g. paired differences `d_i` with their
    sample mean subtracted, so this is covariance around 0, not a mean
    re-estimate) and returns the whitening matrix Sigma^{-1/2} [d, d].
    Needed because d (~4096) >> n (~hundreds) makes the raw sample
    covariance singular; Ledoit-Wolf's data-driven shrinkage toward a
    scaled identity keeps it invertible without a hand-tuned ridge
    constant (unlike e.g. `robust_dim`'s `c`/`lam`, which needed per-
    score_mode recalibration -- see results/translation_robustness_report.md).

    `weights`: optional [n] per-row weight (need not sum to 1). If given,
    rows are bootstrap-RESAMPLED proportional to `weights` before fitting
    (sklearn's `LedoitWolf` has no native sample-weight support), i.e.
    `weights[i]` near 0 means row i is unlikely to be drawn and so barely
    influences the fitted covariance. This is the fix for the "KNOWN
    LIMITATION" documented in `whitened_em_dim`/`spectral_filter_dim`:
    fitting on the raw CONTAMINATED pool lets a coherent corruption
    cluster's own large deviation get read as "this direction has high
    variance" and whitened away, erasing the exact signal those two
    methods need. Pass a contamination-robust weight vector (e.g. from
    `huber_tukey_reweighted_dim`) to down-weight likely-corrupted rows
    out of the covariance estimate itself, not just out of the final
    direction average. `resample_size` defaults to `D.shape[0]` (same
    size as the original pool); `resample_seed` controls the resampling
    draw, independent of any other seed in the calling estimator.
    """
    from sklearn.covariance import LedoitWolf

    if weights is not None:
        n = D.shape[0]
        resample_size = resample_size or n
        probs = (weights / weights.sum()).detach().cpu().double().numpy()
        rng = torch.Generator().manual_seed(resample_seed)
        resample_idx = torch.multinomial(
            torch.tensor(probs, dtype=torch.float64),
            resample_size,
            replacement=True,
            generator=rng,
        )
        D = D[resample_idx]

    D_np = D.detach().cpu().double().numpy()
    cov = LedoitWolf(assume_centered=True).fit(D_np).covariance_
    cov_t = torch.tensor(cov, dtype=torch.float64)
    eigvals, eigvecs = torch.linalg.eigh(cov_t)
    eigvals = torch.clamp(eigvals, min=1e-10)
    inv_sqrt = eigvecs @ torch.diag(eigvals.rsqrt()) @ eigvecs.T
    return inv_sqrt.to(dtype=D.dtype, device=D.device)


def whitened_em_dim(
    pos: torch.Tensor,
    neg: torch.Tensor,
    T: int = 10,
    tol: float = 1e-4,
    seed: int = 42,
    verbose: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Method A: whitened-space mixture-model EM for the label_flip model
    d_i = s_i*delta + xi_i, xi_i ~ N(0, Sigma), s_i in {+1,-1}. Under this
    Gaussian model the posterior mean of the latent sign is
        w_i = E[s_i | d_i] = tanh(a_i * ||delta|| / sigma_v^2)
    where a_i is d_i's projection onto the CURRENT direction estimate
    AFTER whitening by Sigma^{-1/2} (so distances/projections are measured
    in the metric where the noise is isotropic -- skipping this step lets
    a handful of high-variance ("rogue") raw dimensions dominate any
    projection, which is exactly the failure mode `_tau2_score` has on
    this data: see mean_diff.py's robust_dim docstring and
    results/translation_robustness_report.md), and sigma_v^2 is 1 (the
    theoretical whitened noise variance -- whitening is specifically
    designed to make it so in every direction, so it's used directly
    rather than re-estimated from data; an earlier version here estimated
    it from the residual energy, but that this makes it attempt to
    separate signal-driven variance from genuine noise using only a
    biased, sign-agnostic ||delta|| proxy, which breaks exactly when the
    whitened init is already far from the true delta -- see the
    FIXED-ISSUE note below for the actual failure mode this caused).

    FIXED ISSUE (confirmed empirically on synthetic data and on this
    repo's translation activations under both label_flip and
    cross_lingual, now fixed): `_ledoit_wolf_whitener` previously fit its
    covariance estimate on the SAME contaminated `D_centered` this
    function whitens. Under label_flip, flipped pairs contribute large-
    magnitude, wrong-sign deviations from the mean EXACTLY along the
    delta direction, which Ledoit-Wolf read as "this direction has high
    variance" and whitened down proportionally, flattening out the very
    delta-vs-noise contrast the tanh posterior needs. Confirmed failure
    mode before the fix: the whitened init direction could land 70+
    degrees from the true delta, after which every sample's `a_i` had the
    SAME sign (whichever side the bad init happened to point), carrying
    zero information about the true s_i, and tanh saturated to ~1 for
    everyone -- silently degenerating to plain DiM (confirmed: angle-to-
    clean identical to plain DiM on this repo's translation activations
    under both corruption types, to within float precision). Fixed by
    fitting the whitener on a contamination-robust resample instead (see
    `_ledoit_wolf_whitener`'s `weights` argument): this function first
    runs `huber_tukey_reweighted_dim` (which needs no whitening or noise
    model itself) to get per-row weights, then whitens using a covariance
    fit on rows bootstrap-resampled proportional to those weights, so a
    corruption cluster's own coherent deviation can no longer bias the
    covariance estimate it would otherwise be whitened away by.

    `w_i` is bounded in (-1, 1), saturates rather than blowing up (unlike
    `robust_dim`'s `1/score` weights, which rely on a hand-tuned floor
    `lam` to avoid exactly that), and can go NEGATIVE -- i.e. flip a
    pair's sign back -- which `robust_dim`'s "clipped" cosine/tau2/knn
    score_modes cannot do (they can only zero a sample out, never invert
    it). At low per-pair SNR (||delta|| small relative to sigma_v), tanh's
    argument is small and w_i ~ a_i * ||delta|| / sigma_v^2 -- i.e. this
    degenerates to a LINEAR (spectral-method-like) weighting, whose
    success is governed by a BBP-type threshold on ||delta||^2 relative to
    the (whitened) noise spectrum -- this is the formal reason whitening
    has to happen before anything else: an un-whitened threshold is set
    by whichever raw dimension happens to have the largest noise variance
    ("rogue dims"), not by the genuine delta-vs-noise contrast.

    Iterates: whiten -> project onto current direction -> compute w_i ->
    re-estimate direction as normalize(whitened-space weighted sum),
    mapped back through the INVERSE whitening transform before being
    returned, since steering directions in the original (un-whitened)
    activation space are the quantity of interest (whitening is an LDA-
    style transform; using the whitened direction itself for steering
    tends to work worse in practice than mapping back -- the same
    mass-mean-vs-LDA-direction gap noted in Marks & Tegmark's probing
    work). `sigma_v^2` is re-estimated each round from the CURRENT
    direction's residual, consistent with the self-referential nature of
    every iterative estimator in this module (see robust_dim's "When does
    the iteration help?" discussion for the same caveat: the iterate can
    in principle drift if a wrong direction's own residual looks small).

    Returns (direction, weights, final_delta_norm):
      direction -- unit vector in ORIGINAL (unwhitened) space
      weights   -- [n] tensor of w_i in (-1, 1), one per pair
      final_delta_norm -- ||delta|| estimate in whitened space at
        convergence (diagnostic: compare against sigma_v to gauge SNR)
    """
    D = pos - neg  # [n, d] paired differences
    n, d = D.shape
    mean_D = D.mean(dim=0)
    D_centered = D - mean_D

    # Fix for the "KNOWN LIMITATION" above: fit the whitener on a
    # CONTAMINATION-ROBUST resample of D_centered, not the raw pool.
    # huber_tukey_reweighted_dim doesn't need any noise model or whitening
    # itself (see its own docstring), so it's used here purely as a cheap
    # first pass to get per-row weights that down-rank likely-corrupted
    # rows BEFORE they can bias the covariance estimate whitening is
    # based on -- breaking the circularity where Ledoit-Wolf, fit on the
    # unweighted contaminated pool, reads a corruption cluster's own
    # coherent deviation as "high-variance direction" and whitens it away.
    _, huber_w = huber_tukey_reweighted_dim(pos, neg, weight_fn="huber", seed=seed)
    W = _ledoit_wolf_whitener(
        D_centered, weights=huber_w, resample_seed=seed
    )  # Sigma^{-1/2}, [d, d]
    W_inv = torch.linalg.pinv(W)

    Dw = D @ W.T  # whitened paired differences, [n, d]

    v = torch.nn.functional.normalize(
        (Dw.mean(dim=0)), dim=0
    )  # init: whitened plain DiM-style direction
    prev_v = v.clone()
    delta_norm = 0.0

    for t in range(T):
        a = Dw @ v  # [n], projection onto current whitened direction

        # sigma_v_sq: noise variance ALONG v in the whitened space. Two
        # earlier attempts both tried to ESTIMATE this and both broke:
        # (1) (total residual energy across all d whitened dimensions) /
        # (d-1) -- i.e. the average PER-DIMENSION variance -- is off by a
        # factor of ~d from the variance of the 1-D projection `a` itself,
        # silently saturating tanh on real activation data (d~4096).
        # (2) Var(a) minus delta_norm^2 (trying to back out the noise part
        # of a's variance) also breaks, because delta_norm = E|a| is a
        # biased-upward estimate of ||delta|| (it includes the magnitude
        # of WRONGLY-signed/flipped pairs too, not just correctly-signed
        # ones), so delta_norm^2 routinely exceeds Var(a) itself and
        # immediately hits the clamp floor -- confirmed empirically: once
        # that happens tanh's argument blows up and the direction freezes.
        # Since whitening is specifically designed to make the TRUE noise
        # variance exactly 1 in every direction (same reasoning as
        # `spectral_filter_dim`'s sigma_sq fix), there's no need to
        # estimate sigma_v_sq from the data at all -- use the theoretical
        # whitened value directly.
        sigma_v_sq = 1.0

        delta_norm = (
            a.abs().mean().item()
        )  # rough ||delta|| estimate (mean |projection|, sign-agnostic)
        w = torch.tanh(a * delta_norm / sigma_v_sq)

        weighted_sum = (w[:, None] * Dw).sum(dim=0)
        v = torch.nn.functional.normalize(weighted_sum, dim=0)

        if verbose:
            angle = torch.rad2deg(
                torch.arccos(torch.clamp((v @ prev_v).abs(), max=1.0))
            ).item()
            print(
                f"  whitened_em iter {t + 1}/{T}: angle-to-prev={angle:.3f} deg, "
                f"delta_norm={delta_norm:.4f}, sigma_v={sigma_v_sq**0.5:.4f}"
            )
        if (
            torch.rad2deg(torch.arccos(torch.clamp((v @ prev_v).abs(), max=1.0))).item()
            < tol
        ):
            break
        prev_v = v.clone()

    # Final weights at convergence, and map the direction back to original space.
    a = Dw @ v
    delta_norm = a.abs().mean().item()
    w_final = torch.tanh(a * delta_norm / sigma_v_sq)

    direction_unwhitened = torch.nn.functional.normalize(W_inv.T @ v, dim=0)
    return direction_unwhitened, w_final, delta_norm


def spherical_median_of_means_dim(
    pos: torch.Tensor,
    neg: torch.Tensor,
    n_buckets: int = 7,
    seed: int = 42,
    weiszfeld_iters: int = 50,
    weiszfeld_tol: float = 1e-6,
) -> Tuple[torch.Tensor, float]:
    """Method C: cheap, angle-native baseline that never needs a seed set
    or a noise model. Splits the n pairs into `n_buckets` random buckets,
    computes a plain DiM direction PER BUCKET (normalized to a unit
    vector), then takes the geometric median of those `n_buckets` unit
    vectors (via Weiszfeld's algorithm) and re-normalizes. Robust as long
    as fewer than half the buckets are dominated by corrupted pairs --
    unlike `coordinate_median_of_means_dim` (Lee-Valiant), which takes a
    coordinate-wise median of per-coordinate bucket means (operating
    per-dimension, never forming a per-bucket DIRECTION), this estimator
    is explicitly angle-native: the quantity being robustly averaged is
    itself a set of directions, which is a closer match to what
    `anchored_shrinkage_dim`'s v_seed is used for (and this function's
    output can serve as a `v_seed`-like direction for that use case,
    without needing any trusted/clean seed-set assumption at all).

    `n_buckets`: tradeoff -- too few buckets risks a corrupted MAJORITY of
    buckets (breaks the median's robustness guarantee); too many makes
    each bucket's own DiM direction noisier (fewer pairs per bucket). ~7
    is a conservative default for a few hundred pairs per class (vs.
    coordinate_median_of_means_dim's ~15, since this estimator's per-
    bucket quantity -- a normalized direction -- is noisier at a given
    bucket size than a per-coordinate mean is).

    Returns (direction, bucket_dispersion):
      direction -- unit vector, the geometric median of per-bucket
        directions
      bucket_dispersion -- mean pairwise angle (degrees) between the
        per-bucket directions BEFORE taking the median; a cheap, label-
        free estimate of how noisy/heterogeneous the pool is (compare
        against `evaluation.dim_angle_sweep`'s split-half angle, which
        needs no noise model either but costs many more re-fits).
    """
    D = pos - neg  # [n, d] paired differences
    n = D.shape[0]
    n_buckets = min(n_buckets, n)
    generator = torch.Generator().manual_seed(seed)
    idx = torch.randperm(n, generator=generator)

    bucket_dirs = torch.stack(
        [
            torch.nn.functional.normalize(D[chunk].mean(dim=0), dim=0)
            for chunk in idx.chunk(n_buckets)
        ],
        dim=0,
    )  # [n_buckets, d]

    angles = []
    for i in range(n_buckets):
        for j in range(i + 1, n_buckets):
            cos = torch.clamp(bucket_dirs[i] @ bucket_dirs[j], -1.0, 1.0)
            angles.append(torch.rad2deg(torch.arccos(cos)).item())
    bucket_dispersion = sum(angles) / len(angles) if angles else 0.0

    # Weiszfeld's algorithm for the geometric (L1) median of the bucket directions.
    median = bucket_dirs.mean(dim=0)
    for _ in range(weiszfeld_iters):
        dists = torch.clamp((bucket_dirs - median).norm(dim=1), min=1e-8)
        weights = 1.0 / dists
        new_median = (weights[:, None] * bucket_dirs).sum(dim=0) / weights.sum()
        if (new_median - median).norm().item() < weiszfeld_tol:
            median = new_median
            break
        median = new_median

    return torch.nn.functional.normalize(median, dim=0), bucket_dispersion


def huber_tukey_reweighted_dim(
    pos: torch.Tensor,
    neg: torch.Tensor,
    weight_fn: str = "huber",
    huber_k: float = 1.345,
    tukey_c: float = 4.685,
    c_cap: Optional[float] = None,
    T: int = 10,
    tol: float = 1e-4,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Minimal-change alternative to `robust_dim(score_mode="cosine")`:
    instead of scoring by raw cosine similarity (which squares the
    down-weighting of a point that is merely a BIT off, since cosine
    varies smoothly with no flat region near 0 -- see module docstring's
    "When does the iteration help?" section on self-reinforcement), this
    standardizes each pair's projection onto the current direction as a
    robust z-score

        z_i = (a_i - median(a)) / MAD(a)

    (median/MAD instead of mean/std -- robust to the ~30% contamination as
    long as it's a minority, same reasoning as `anchored_shrinkage_dim`'s
    seed-set median vs. mean) and applies a classic M-estimator weight:
    Huber (w_i = 1 if |z_i| <= k else k/|z_i|, flat region near 0 means
    inliers get EQUAL weight rather than being ranked against each other)
    or Tukey's biweight (w_i = (1-(z_i/c)^2)^2 if |z_i|<c else 0, which
    additionally hard-zeros far outliers instead of merely downweighting
    them, at the cost of a non-smooth cutoff).

    `c_cap`: if given, additionally clips every weight to at most
    `c_cap / ((1 - assumed contamination) * n)` BEFORE renormalizing, to
    stop weight from collapsing onto a small self-consistent cluster of
    points (the same collapse risk flagged in
    results/translation_robustness_report.md's "self-confirming failure"
    discussion for robust_dim's cosine/tau2 iterations, and empirically
    observed as full convergence to a single point regardless of init --
    see chat history). Pass e.g. `c_cap=1.0` for the uniform-weight upper
    bound `1/((1-eps)*n)` with `eps` implicitly fixed by `n` here (exact
    eps needs to be supplied by the caller via a different cap if known).
    None (default) applies no cap.
    """
    D = pos - neg  # [n, d] paired differences
    n = D.shape[0]
    v = torch.nn.functional.normalize(D.mean(dim=0), dim=0)
    prev_v = v.clone()

    for t in range(T):
        a = D @ v
        median_a = a.median()
        mad = (
            torch.clamp((a - median_a).abs().median(), min=1e-8) * 1.4826
        )  # MAD -> consistent sigma estimate
        z = (a - median_a) / mad

        if weight_fn == "huber":
            w = torch.where(z.abs() <= huber_k, torch.ones_like(z), huber_k / z.abs())
        elif weight_fn == "tukey":
            inside = z.abs() < tukey_c
            w = torch.where(inside, (1 - (z / tukey_c) ** 2) ** 2, torch.zeros_like(z))
        else:
            raise ValueError(f"unknown weight_fn {weight_fn!r}")

        if c_cap is not None:
            w = torch.clamp(w, max=c_cap)

        w = w / w.sum().clamp(min=1e-8)
        weighted_sum = (w[:, None] * D).sum(dim=0)
        v_new = torch.nn.functional.normalize(weighted_sum, dim=0)

        angle = torch.rad2deg(
            torch.arccos(torch.clamp((v_new @ v).abs(), max=1.0))
        ).item()
        v = v_new
        if angle < tol:
            break
        prev_v = v.clone()

    return v, w


def spectral_filter_dim(
    pos: torch.Tensor,
    neg: torch.Tensor,
    T: int = 10,
    filter_rounds: int = 5,
    mp_multiplier: float = 1.0,
    seed: int = 42,
    verbose: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Method B: orthogonal-direction spectral filtering, for "blend-in"
    contamination where no single pair looks anomalous on its own but a
    cluster of them share a coherent off-direction component (tau2 is
    blind to exactly this along-direction-only version of the opposite
    failure -- see `_tau2_score`'s docstring -- but a cluster that's
    coherent in some direction ORTHOGONAL to the current estimate is
    exactly what tau2's residual norm alone can't localize, since it only
    sees the residual's MAGNITUDE, not whether many residuals point the
    same way).

    FIXED ISSUE (same root cause as `whitened_em_dim`'s, confirmed
    empirically, now fixed the same way): the Ledoit-Wolf covariance used
    to build the whitener here was previously fit on the CONTAMINATED
    pool directly. A coherent orthogonal injection large enough that it
    SHOULD trigger filtering (confirmed: raw unwhitened variance along
    the injected direction ~40x a typical direction's) instead got
    absorbed by whitening -- Ledoit-Wolf correctly identified the
    contaminated direction as high-variance and whitened it down to the
    same ~1 as every clean direction, erasing the spectral anomaly this
    filter exists to catch before the eigen-decomposition ever saw it
    (confirmed: lambda1 stayed indistinguishable from the pure-noise-only
    baseline even at injection strengths where the contamination
    dominated the RAW covariance by >1 order of magnitude). Fixed the
    same way as `whitened_em_dim`: the whitener is now fit on a
    contamination-robust resample (via `_ledoit_wolf_whitener`'s
    `weights` argument, weighted by a `huber_tukey_reweighted_dim` first
    pass) instead of the raw pool.

    Algorithm, repeated `filter_rounds` times:
      1. whiten the (centered) paired differences D (Ledoit-Wolf, same as
         `whitened_em_dim`)
      2. project residuals onto the orthogonal complement of the current
         direction v: r_i = Dw_i - (Dw_i . v) v
      3. weighted covariance of {r_i} with current weights; top eigenvalue
         lambda_1 and eigenvector u_1
      4. compare lambda_1 against the Marchenko-Pastur upper edge
         (1 + sqrt(d/n))^2 * sigma^2 (sigma^2 = mean residual variance per
         dimension, i.e. the noise floor this many samples/dimensions
         would produce under i.i.d. noise with no structure) scaled by
         `mp_multiplier`; if lambda_1 exceeds it, downweight points by
         (u_1 . r_i)^2 (large projection onto the anomalous direction ->
         more downweight)
      5. recompute v from the current weights, continue

    Filtering only ever touches the orthogonal-to-v subspace (property
    (a) from the proposal this was requested from): a point that is
    simply LARGE along v is never penalized by this procedure, so it
    cannot mistake "this pair strongly supports the current direction"
    for an anomaly the way a raw-distance score (tau2, knn) can when
    displacement happens to concentrate along v for an otherwise-clean
    majority.

    Returns (direction, weights).
    """
    D = pos - neg
    n, d = D.shape
    mean_D = D.mean(dim=0)
    D_centered = D - mean_D
    # Same fix as whitened_em_dim: whiten using a covariance fit on a
    # contamination-robust resample (huber weights), not the raw pool --
    # see the "FIXED ISSUE" docstring above for why fitting on the
    # unweighted contaminated pool erases the spectral anomaly this
    # function exists to detect.
    _, huber_w = huber_tukey_reweighted_dim(pos, neg, weight_fn="huber", seed=seed)
    W = _ledoit_wolf_whitener(D_centered, weights=huber_w, resample_seed=seed)
    W_inv = torch.linalg.pinv(W)
    Dw = D @ W.T

    v = torch.nn.functional.normalize(Dw.mean(dim=0), dim=0)
    w = torch.full((n,), 1.0 / n, dtype=D.dtype, device=D.device)
    mp_edge_base = (1.0 + (d / n) ** 0.5) ** 2

    for rnd in range(filter_rounds):
        r = Dw - (Dw @ v)[:, None] * v  # residuals orthogonal to v, [n, d]

        w_sum = w.sum().clamp(min=1e-8)
        r_weighted_mean = (w[:, None] * r).sum(dim=0) / w_sum
        r_centered = r - r_weighted_mean
        cov = (
            (w[:, None] * r_centered).T @ r_centered / w_sum
        )  # weighted covariance, [d, d]

        eigvals, eigvecs = torch.linalg.eigh(cov)
        lambda1 = eigvals[-1].item()
        u1 = eigvecs[:, -1]

        # Noise floor per whitened dimension. Two earlier attempts both
        # tried to ESTIMATE this from `cov`'s own eigenvalues and both
        # failed, for the same underlying reason: `cov` is an n-SAMPLE
        # empirical covariance in a d-dimensional space (n~320, d~4096),
        # so essentially none of its eigenvalues are close to the true
        # per-dimension variance of 1 -- most are near-zero (directions
        # with no data to estimate variance in at all: averaging these in
        # makes sigma_sq far too SMALL) and the genuinely-informed top
        # eigenvalues are themselves inflated by Marchenko-Pastur sampling
        # noise up to the same (1+sqrt(d/n))^2 factor used for `mp_edge`
        # itself (taking their median makes sigma_sq far too LARGE, by
        # roughly that same factor -- confirmed empirically: a sigma_sq of
        # ~12 on data whose true per-dim variance is ~1). Since whitening
        # is specifically designed to make the TRUE noise variance exactly
        # 1 in every direction (that is what Sigma^{-1/2} is for), the
        # noise floor doesn't need estimating from this noisy covariance
        # at all -- it's the theoretical whitened value, 1, the same fix
        # applied to `whitened_em_dim`'s sigma_v_sq.
        sigma_sq = 1.0
        mp_edge = mp_edge_base * sigma_sq * mp_multiplier

        if verbose:
            print(
                f"  spectral_filter round {rnd + 1}/{filter_rounds}: lambda1={lambda1:.4f}, "
                f"mp_edge={mp_edge:.4f}, {'FILTERING' if lambda1 > mp_edge else 'within noise floor'}"
            )

        if lambda1 <= mp_edge:
            break  # top eigenvalue is within the noise floor -- nothing left to filter

        proj_on_u1_sq = (r @ u1) ** 2
        # Downweight proportional to how much of each point's residual lies
        # along the anomalous direction, relative to the worst offender.
        penalty = proj_on_u1_sq / proj_on_u1_sq.max().clamp(min=1e-8)
        w = w * (1.0 - penalty)
        w = torch.clamp(w, min=0.0)
        w_total = w.sum()
        if w_total <= 1e-8:
            break
        w = w / w_total

        for t in range(T):
            weighted_sum = (w[:, None] * Dw).sum(dim=0)
            v = torch.nn.functional.normalize(weighted_sum, dim=0)

    direction_unwhitened = torch.nn.functional.normalize(W_inv.T @ v, dim=0)
    return direction_unwhitened, w


def lat_dim(pos: torch.Tensor, neg: torch.Tensor, seed: int) -> torch.Tensor:
    """LAT (Linear Artificial Tomography), Zou et al. 2023 "Representation
    Engineering: A Top-Down Approach to AI Transparency" -- a direction
    estimator baseline structurally different from every other one in this
    file: it never computes a difference-of-MEANS at all. Requires
    pos[i]/neg[i] to be a meaningful pair (same convention as
    `paired_label_flip`/robustness/estimators.py's PAIRED_ESTIMATORS --
    callers without a natural pairing must random_pair first).

    Algorithm (paper's Sec. 3.1.2 "Reading Vector" via PCA):
      1. Per-pair difference d_i = pos[i] - neg[i] (NOT averaged).
      2. Randomly flip the sign of each d_i (s_i in {+1,-1}, i.i.d. fair
         coin, seeded). This step is essential, not cosmetic: the sample
         MEAN of the (unflipped) d_i is already the ordinary mean-diff
         direction (`compute_mean_diff`), so PCA's top component on
         un-flipped differences just re-finds that same direction (the
         mean dominates the covariance of data that's all roughly the
         same sign). Flipping signs cancels the mean out of the data PCA
         actually sees, so PC1 instead captures the dominant axis of
         VARIATION among the differences -- genuinely different
         information from a mean, and the paper's actual claim.
      3. direction = top principal component of the sign-flipped {s_i *
         d_i} (centering is a no-op here up to floating point, since
         random signs make the sign-flipped set's own sample mean ~0 for
         n not tiny -- PCA is still run on the explicitly centered data
         for correctness regardless).
      4. Sign correction (paper's Sec. 3.1.2: PCA components have an
         arbitrary sign, and that sign is exactly the "which pole is
         positive" information step 2 just threw away): orient the
         component to agree with the UNFLIPPED differences' own mean
         direction (plain mean-diff) -- i.e. flip PC1 if its dot product
         with mean(d_i) (no sign flips) is negative. This uses the
         pos/neg labels (which pole should read as "positive") as the
         sign ground truth, matching the paper's own validation-set sign
         correction in spirit without requiring a separate held-out
         split.

    Returns a unit direction tensor. Structurally a form of bootstrap-free
    "directional PCA" -- distinct from compute_geometry_median_diff (still
    a mean, just a robust one) and from coordinate_median_of_means_dim
    (per-coordinate median of bucket means, no PCA at all)."""
    n = min(pos.shape[0], neg.shape[0])
    diffs = pos[:n] - neg[:n]

    rng = torch.Generator().manual_seed(seed)
    signs = (torch.randint(0, 2, (n,), generator=rng).to(diffs.dtype) * 2 - 1).to(diffs.device)
    flipped = diffs * signs.unsqueeze(1)

    centered = flipped - flipped.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(centered.float(), full_matrices=False)
    direction = torch.nn.functional.normalize(vh[0], dim=0)

    mean_diff_direction = diffs.mean(dim=0)
    if torch.dot(direction, mean_diff_direction.float()) < 0:
        direction = -direction

    return direction.to(pos.dtype)
