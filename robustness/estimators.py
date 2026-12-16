# Runs the "standard baseline set" of direction estimators (plain mean-diff,
# robust_dim's tau2/knn/cosine score_modes, coordinate_median_of_means_dim)
# against a noisy pos/neg activation pair -- this exact block was repeated
# almost verbatim across several robustness_test_*.py scripts before being
# pulled out here. See ESTIMATOR_REGISTRY below for the unified dispatch
# robustness_test.py itself uses.

import torch

from mean_diff import (
    robust_dim, coordinate_median_of_means_dim, anchored_shrinkage_dim,
    whitened_em_dim, spherical_median_of_means_dim, huber_tukey_reweighted_dim, spectral_filter_dim,
    gmm_main_mode_dim,
)
from robustness.common import TAU2_C, KNN_C, COSINE_C, COSINE_LAM, MOM_N_BUCKETS, angle_deg
from robustness.seed_sets import SEED_MODES, pick_seed_indices


def compute_baseline_directions(pos_noisy: torch.Tensor, neg_noisy: torch.Tensor, seed: int, include_knn: bool = False):
    """Returns {name: unit_direction_tensor} for plain/tau2/cosine/coord_mom
    (and optionally knn). Does not require a clean direction -- callers
    compare angles themselves."""
    directions = {}

    directions["plain"] = torch.nn.functional.normalize(pos_noisy.mean(dim=0) - neg_noisy.mean(dim=0), dim=0)

    tau2_mu, *_ = robust_dim(pos_noisy, neg_noisy, seed=seed, c=TAU2_C, score_mode="tau2")
    directions["tau2"] = torch.nn.functional.normalize(tau2_mu, dim=0)

    if include_knn:
        knn_mu, *_ = robust_dim(pos_noisy, neg_noisy, seed=seed, c=KNN_C, score_mode="knn")
        directions["knn"] = torch.nn.functional.normalize(knn_mu, dim=0)

    cos_mu, *_ = robust_dim(pos_noisy, neg_noisy, seed=seed, c=COSINE_C, lam=COSINE_LAM, score_mode="cosine")
    directions["cosine"] = torch.nn.functional.normalize(cos_mu, dim=0)

    directions["coord_mom"] = torch.nn.functional.normalize(
        coordinate_median_of_means_dim(pos_noisy, neg_noisy, n_buckets=MOM_N_BUCKETS, seed=seed), dim=0
    )
    return directions


def baseline_angles_to_clean(pos_noisy: torch.Tensor, neg_noisy: torch.Tensor, clean_direction: torch.Tensor, seed: int, include_knn: bool = False):
    """Same as compute_baseline_directions, but returns {name: angle_deg}
    plus each robust_dim score_mode's N_eff (1/sum(w^2)) for the pos group,
    matching robustness_test.py's original diagnostic output."""
    from mean_diff import robust_dim as _robust_dim

    out = {}
    plain_direction = torch.nn.functional.normalize(pos_noisy.mean(dim=0) - neg_noisy.mean(dim=0), dim=0)
    out["plain"] = angle_deg(plain_direction, clean_direction)

    tau2_mu, tau2_w_pos, _, _ = _robust_dim(pos_noisy, neg_noisy, seed=seed, c=TAU2_C)
    out["tau2"] = angle_deg(tau2_mu, clean_direction)
    out["n_eff_pos_tau2"] = 1.0 / (tau2_w_pos ** 2).sum().item()

    if include_knn:
        knn_mu, knn_w_pos, _, _ = _robust_dim(pos_noisy, neg_noisy, seed=seed, c=KNN_C, score_mode="knn")
        out["knn"] = angle_deg(knn_mu, clean_direction)
        out["n_eff_pos_knn"] = 1.0 / (knn_w_pos ** 2).sum().item()

    cos_mu, cos_w_pos, _, _ = _robust_dim(pos_noisy, neg_noisy, seed=seed, c=COSINE_C, lam=COSINE_LAM, score_mode="cosine")
    out["cosine"] = angle_deg(cos_mu, clean_direction)
    out["n_eff_pos_cosine"] = 1.0 / (cos_w_pos ** 2).sum().item()

    mom_dir = coordinate_median_of_means_dim(pos_noisy, neg_noisy, n_buckets=MOM_N_BUCKETS, seed=seed)
    out["coord_mom"] = angle_deg(mom_dir, clean_direction)
    return out


# --- Unified estimator registry --------------------------------------------
#
# Every entry maps a `--estimator` name to a callable (pos, neg, seed) ->
# unit direction tensor, so a single driver script (robustness_test.py) can
# treat "which robust method to use" as one CLI hyperparameter instead of
# hardcoding a fixed set of methods to run side by side. Paired-difference
# methods (PAIRED_ESTIMATORS below) assume pos[i]/neg[i] are already a
# meaningful pair (e.g. FLORES-200 parallel sentences, or a random pairing
# synthesized by the caller -- see robustness/corruptions.py's random_pair
# for that case) -- this registry does not pair anything itself.

# Estimators that need pos[i]/neg[i] to already be a meaningful pair.
# robustness_test.py uses this to decide whether to random_pair the pool
# first (only needed for datasets with no natural pairing, e.g.
# Refusal/Sycophancy -- Translation's FLORES-200 pairing is already
# meaningful and shouldn't be reshuffled).
PAIRED_ESTIMATORS = frozenset({"whitened_em", "spherical_mom", "huber", "tukey", "spectral_filter"})
#
# anchored_shrinkage_dim needs a trusted seed set, which it does not pick
# itself -- robustness/seed_sets.py's pick_seed_indices() owns the three
# selection strategies ("random"/"oracle_clean"/"nearest_centroid", see
# that module's docstring for what each means and why they trade off so
# differently). `anchored_estimator` below is a thin adapter: it just
# dispatches to pick_seed_indices for whichever seed_mode is requested,
# then calls anchored_shrinkage_dim with the resulting indices -- so the
# "pick anchored_shrinkage" decision and the "pick its seed set" decision
# are two independent, separately-schedulable choices instead of one
# tangled method.

def _unit(v: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(v, dim=0)


def anchored_estimator(pos: torch.Tensor, neg: torch.Tensor, seed: int, seed_mode: str = "random",
                        seed_size: int = 30, frac: float = None):
    """anchored_shrinkage_dim with its trusted seed set chosen by
    `seed_mode` (see robustness/seed_sets.py's pick_seed_indices). `frac`
    is required for seed_mode="oracle_clean" (it needs to know the
    corruption fraction to replay which indices were left untouched) --
    harmless to pass for the other two modes, where it's ignored.

    Returns just the unit direction (drops `keep`, the shrinkage factor
    anchored_shrinkage_dim also returns) -- use anchored_shrinkage_dim
    directly via pick_seed_indices if you need `keep` for diagnostics."""
    pos_idx, neg_idx = pick_seed_indices(seed_mode, pos, neg, seed_size, seed=seed, frac=frac)
    direction, _keep = anchored_shrinkage_dim(pos, neg, pos_idx, neg_idx)
    return direction


ESTIMATOR_REGISTRY = {
    "plain": lambda pos, neg, seed: _unit(pos.mean(dim=0) - neg.mean(dim=0)),
    "tau2": lambda pos, neg, seed: _unit(robust_dim(pos, neg, seed=seed, c=TAU2_C, score_mode="tau2")[0]),
    "knn": lambda pos, neg, seed: _unit(robust_dim(pos, neg, seed=seed, c=KNN_C, score_mode="knn")[0]),
    "cosine": lambda pos, neg, seed: _unit(robust_dim(pos, neg, seed=seed, c=COSINE_C, lam=COSINE_LAM, score_mode="cosine")[0]),
    "coord_mom": lambda pos, neg, seed: _unit(coordinate_median_of_means_dim(pos, neg, n_buckets=MOM_N_BUCKETS, seed=seed)),
    "gmm_main_mode": lambda pos, neg, seed: _unit(gmm_main_mode_dim(pos, neg, seed=seed)[0]),
    "whitened_em": lambda pos, neg, seed: whitened_em_dim(pos, neg, seed=seed)[0],
    "spherical_mom": lambda pos, neg, seed: spherical_median_of_means_dim(pos, neg, n_buckets=7, seed=seed)[0],
    "huber": lambda pos, neg, seed: huber_tukey_reweighted_dim(pos, neg, weight_fn="huber", seed=seed)[0],
    "tukey": lambda pos, neg, seed: huber_tukey_reweighted_dim(pos, neg, weight_fn="tukey", seed=seed)[0],
    "spectral_filter": lambda pos, neg, seed: spectral_filter_dim(pos, neg, seed=seed)[0],
    "anchored": anchored_estimator,
}


def run_estimator(name: str, pos: torch.Tensor, neg: torch.Tensor, seed: int, **kwargs) -> torch.Tensor:
    """Looks up `name` in ESTIMATOR_REGISTRY and runs it, raising a clear
    error listing valid names if `name` isn't registered. Extra `**kwargs`
    (seed_mode/seed_size/frac) are only consumed by "anchored" -- harmless
    to pass for every other estimator since none of them accept **kwargs
    (would raise TypeError if actually mismatched, not silently ignored)."""
    if name not in ESTIMATOR_REGISTRY:
        raise ValueError(f"unknown estimator {name!r}, must be one of {sorted(ESTIMATOR_REGISTRY)}")
    if name == "anchored":
        return ESTIMATOR_REGISTRY[name](pos, neg, seed, **kwargs)
    return ESTIMATOR_REGISTRY[name](pos, neg, seed)
