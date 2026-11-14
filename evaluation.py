from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch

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
