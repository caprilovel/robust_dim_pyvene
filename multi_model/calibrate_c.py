# tau2's weight-clipping ceiling `c` has a natural scale of 1/score, and
# `score` (out-of-direction residual norm squared, see mean_diff.py's
# _tau2_score) is in units of the activation space's own squared norm --
# which varies wildly across models (CLAUDE.md: "its natural 1/score scale
# varies by 1000x between modes" -- the same is true ACROSS MODELS for a
# fixed score_mode, not just across score_modes on one model, since
# hidden_size and typical residual-stream norm differ by model/layer).
# TAU2_C=50.0 (robustness/common.py), calibrated for Mistral-7B-v0.1 /
# gpt-neo-1.3B, silently degenerates tau2 into near-uniform weighting on
# other models (confirmed: N_eff ~= n on Qwen2.5-7B-Instruct) -- this
# module picks a per-(model,layer,pool) `c` instead of reusing that
# constant.

import torch

from mean_diff import _tau2_score, _cosine_agreement_score, _fold_assignment


def calibrate_tau2_c(pos: torch.Tensor, neg: torch.Tensor, seed: int, K: int = 5,
                      lam: float = 0.01, target_clip_frac: float = 0.1) -> float:
    """Returns a `c` such that, under the PLAIN mean-diff direction (the
    same starting point robust_dim's first round scores against), roughly
    `target_clip_frac` of pos/neg samples combined would hit the weight
    ceiling c/n -- i.e. clipping affects a believable minority of outlier-
    looking samples instead of either the whole pool (degenerate near-
    uniform weights) or none of it (c so large it never binds).

    Mechanism: w_i = 1/(score_i + lam) before clipping; the ceiling is
    c/n. Solving for the smallest c/n that would NOT clip the
    (1-target_clip_frac) quantile of unclipped weights gives
      c = n * quantile(w_unclipped, 1 - target_clip_frac)
    computed combining both groups' candidate weights (each using its own
    n in the final clip, but the quantile is taken over the pooled
    distribution so one c is shared across pos/neg as robust_dim expects).
    """
    n_pos, n_neg = pos.shape[0], neg.shape[0]
    generator = torch.Generator().manual_seed(seed)
    fold_pos = _fold_assignment(n_pos, K, generator)
    fold_neg = _fold_assignment(n_neg, K, generator)

    plain_mu = torch.nn.functional.normalize(pos.mean(dim=0) - neg.mean(dim=0), dim=0)

    score_pos = _tau2_score(pos, plain_mu, fold_pos, K, normalize_scale=False)
    score_neg = _tau2_score(neg, plain_mu, fold_neg, K, normalize_scale=False)

    w_pos_unclipped = 1.0 / (score_pos + lam)
    w_neg_unclipped = 1.0 / (score_neg + lam)

    # w_i is compared against c/n_i (n_i differs by group) -- normalize to
    # a common n=1 scale (i.e. look at w_i * n_i) before pooling quantiles,
    # so the quantile reflects "fraction of combined pool that would clip"
    # even when n_pos != n_neg.
    pooled = torch.cat([w_pos_unclipped * n_pos, w_neg_unclipped * n_neg])
    c = torch.quantile(pooled, 1.0 - target_clip_frac).item()
    return max(c, 1e-6)


def calibrate_cosine_c(pos: torch.Tensor, neg: torch.Tensor, seed: int, K: int = 5,
                        lam: float = 0.01, target_clip_frac: float = 0.1) -> float:
    """Same idea as calibrate_tau2_c but for score_mode="cosine" -- its
    score (1 - cosine similarity, see _cosine_agreement_score) is already
    model-independent in RANGE ([0, 2]), unlike tau2's residual norm, so
    COSINE_C=8000.0 degenerates less catastrophically across models than
    TAU2_C does -- but still calibrate it the same way for consistency and
    because the actual score DISTRIBUTION (not just its range) can still
    shift enough with model/layer to matter."""
    n_pos, n_neg = pos.shape[0], neg.shape[0]
    generator = torch.Generator().manual_seed(seed)
    fold_pos = _fold_assignment(n_pos, K, generator)
    fold_neg = _fold_assignment(n_neg, K, generator)

    plain_mu = torch.nn.functional.normalize(pos.mean(dim=0) - neg.mean(dim=0), dim=0)
    mean_pos, mean_neg = pos.mean(dim=0), neg.mean(dim=0)

    score_pos = _cosine_agreement_score(pos, mean_neg, plain_mu, fold_pos, K)
    score_neg = _cosine_agreement_score(neg, mean_pos, plain_mu, fold_neg, K)

    w_pos_unclipped = 1.0 / (score_pos + lam)
    w_neg_unclipped = 1.0 / (score_neg + lam)

    pooled = torch.cat([w_pos_unclipped * n_pos, w_neg_unclipped * n_neg])
    c = torch.quantile(pooled, 1.0 - target_clip_frac).item()
    return max(c, 1e-6)


def n_eff(weights: torch.Tensor) -> float:
    return 1.0 / (weights ** 2).sum().item()
