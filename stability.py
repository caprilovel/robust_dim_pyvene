from dataclasses import dataclass
from typing import List

import numpy as np
import torch

from mean_diff import robust_dim

# --- Bootstrap-resample stability diagnostic ---------------------------------
#
# Ported from the sibling dim_angle_analysis repo's diagnose_reweight_stability.py.
#
# `robust_dim`'s sign-/noise-gating in mean_diff.py is a self-consistent
# fixed-point iteration with no contraction guarantee. On a pool with real,
# systematic sub-group structure, the iteration finds and downweights that
# sub-group consistently across resamples, so the reweighted direction is
# MORE stable than plain DiM. On a pool that is actually close to i.i.d.
# (no real sub-group, just ordinary sampling noise), the same iteration can
# mistake random fluctuations for heterogeneity and self-reinforce toward an
# arbitrary fixed point that differs every time you resample, making the
# reweighted direction LESS stable than plain DiM -- a sign the resulting mu
# should not be trusted.
#
# This draws n_boot overlapping bootstrap subsamples (each a `frac` fraction
# of the pos/neg pools), runs `robust_dim` (mean_diff.py's unpaired
# reweighted DiM) on each, and reports the distribution of pairwise angles
# between the n_boot resulting directions, compared to the same thing for
# plain DiM. A reweighted/plain stability ratio >> 1 signals likely
# self-reinforced collapse; << 1 signals the reweighting is consistently
# finding real structure.


def _pairwise_angles(mus: np.ndarray) -> np.ndarray:
    angs = []
    for i in range(len(mus)):
        for j in range(i + 1, len(mus)):
            cos = np.clip(mus[i] @ mus[j], -1.0, 1.0)
            angs.append(np.degrees(np.arccos(cos)))
    return np.array(angs)


@dataclass
class StabilityResult:
    ang_rw: np.ndarray
    ang_plain: np.ndarray
    mus_rw: np.ndarray
    mus_plain: np.ndarray
    ratio: float


def bootstrap_stability(
    pos: torch.Tensor,
    neg: torch.Tensor,
    n_boot: int = 8,
    frac: float = 0.8,
    seed: int = 0,
    K: int = 5,
    gamma: float = 0.3,
    lam: float = 0.01,
    c: float = 5.0,
    T: int = 10,
    verbose: bool = False,
) -> StabilityResult:
    """Draw `n_boot` bootstrap subsamples of `pos`/`neg` (each a `frac`
    fraction of the pool, drawn without replacement), fit `robust_dim` and
    plain DiM on each, and compare the stability (pairwise-angle spread) of
    the resulting directions across resamples (see module docstring).
    """
    rng = np.random.RandomState(seed)
    n_pos_sub = int(frac * pos.shape[0])
    n_neg_sub = int(frac * neg.shape[0])

    mus_rw, mus_plain = [], []
    for b in range(n_boot):
        pos_idx = rng.choice(pos.shape[0], size=n_pos_sub, replace=False)
        neg_idx = rng.choice(neg.shape[0], size=n_neg_sub, replace=False)
        pos_b, neg_b = pos[pos_idx], neg[neg_idx]

        mu_rw, _, _, plain_mu = robust_dim(
            pos_b, neg_b, K=K, gamma=gamma, lam=lam, c=c, T=T, seed=seed + b, verbose=False
        )
        mus_rw.append(mu_rw.detach().cpu().numpy())
        mus_plain.append(plain_mu.detach().cpu().numpy())

    mus_rw = np.array(mus_rw)
    mus_plain = np.array(mus_plain)

    ang_rw = _pairwise_angles(mus_rw)
    ang_plain = _pairwise_angles(mus_plain)
    ratio = float(ang_rw.mean() / ang_plain.mean())

    if verbose:
        verdict = (
            "LIKELY COLLAPSE -- reweighting less stable than plain"
            if ratio > 1
            else "reweighting more stable than plain -- likely real structure found"
        )
        print(f"reweighted mu bootstrap pairwise angle: mean={ang_rw.mean():.2f} std={ang_rw.std():.2f} max={ang_rw.max():.2f}")
        print(f"plain mu bootstrap pairwise angle:      mean={ang_plain.mean():.2f} std={ang_plain.std():.2f} max={ang_plain.max():.2f}")
        print(f"stability ratio (reweighted/plain mean angle): {ratio:.3f}  ({verdict})")

    return StabilityResult(ang_rw=ang_rw, ang_plain=ang_plain, mus_rw=mus_rw, mus_plain=mus_plain, ratio=ratio)
