# The three "trusted seed set" selection strategies for anchored_shrinkage_dim
# (mean_diff.py), shared by the seed diagnostic (test/), the cosine-init
# sensitivity check (test/), and robustness_test.py/steering_test.py (both
# via robustness/estimators.py's "anchored" estimator). See
# test/robustness_test_anchored_seed_diagnostic.py's module docstring for
# the full rationale -- this module just holds the mechanics:
#
#   "random"           -- indices drawn uniformly at random from the whole
#                         (possibly corrupted) pool. "trusted" in name only.
#   "oracle_clean"     -- indices drawn only from the subset the corruption
#                         procedure did NOT touch -- an upper bound not
#                         available in practice, reproduced by replaying
#                         datasets.py's `_corrupt_rows` RNG draw.
#   "nearest_centroid" -- unsupervised, no-oracle stand-in: projects onto a
#                         direction and keeps the points closest to the
#                         projection's median.

import random

import torch


def corrupted_indices(n: int, frac: float, seed: int) -> set:
    """Reproduces exactly which indices datasets.py's `_corrupt_rows`
    replaces, given the same (n, frac, seed) -- it calls
    `random.Random(seed).sample(range(n), n_corrupt)` as its FIRST random
    draw, so replaying that one call recovers the same indices without any
    change to datasets.py."""
    rng = random.Random(seed)
    n_corrupt = int(round(n * frac))
    return set(rng.sample(range(n), n_corrupt))


def nearest_centroid_indices(X: torch.Tensor, k: int, proj_dir: torch.Tensor) -> list:
    """Projects the FULL pool `X` onto `proj_dir`, then returns the `k`
    points whose projection coefficient is closest to the projection's own
    MEDIAN (not mean -- robust to a minority of contamination, and needs no
    equal-variance assumption the way KMeans/GMM would)."""
    proj = X @ proj_dir
    median = proj.median()
    dist = (proj - median).abs()
    k = min(k, X.shape[0])
    return torch.topk(dist, k, largest=False).indices.tolist()


def random_seed_indices(n_pos: int, n_neg: int, size: int, seed: int):
    rng = random.Random(seed)
    pos_idx = rng.sample(range(n_pos), min(size, n_pos))
    neg_idx = rng.sample(range(n_neg), min(size, n_neg))
    return pos_idx, neg_idx


def oracle_clean_seed_indices(n_pos: int, n_neg: int, size: int, frac: float, corrupt_seed: int, draw_seed: int):
    """Draws `size` indices from each group's subset that `_corrupt_rows`
    did NOT replace (see `corrupted_indices`), using `draw_seed` for which
    of those clean indices get sampled."""
    pos_corrupt = corrupted_indices(n_pos, frac, corrupt_seed)
    neg_corrupt = corrupted_indices(n_neg, frac, corrupt_seed)
    pos_pool = [i for i in range(n_pos) if i not in pos_corrupt]
    neg_pool = [i for i in range(n_neg) if i not in neg_corrupt]
    rng = random.Random(draw_seed)
    pos_idx = rng.sample(pos_pool, min(size, len(pos_pool)))
    neg_idx = rng.sample(neg_pool, min(size, len(neg_pool)))
    return pos_idx, neg_idx


def seed_set_direction(pos_acts: torch.Tensor, neg_acts: torch.Tensor, pos_idx: list, neg_idx: list) -> torch.Tensor:
    """The raw (unshrunk) mean-diff direction from just the seed-set rows --
    useful as a diagnostic for how good the seed set itself is."""
    return pos_acts[pos_idx].mean(dim=0) - neg_acts[neg_idx].mean(dim=0)


# --- Unified seed-mode dispatch ---------------------------------------------
#
# Single entry point so callers (e.g. the anchored_shrinkage estimator
# adapter in robustness/estimators.py) can treat "how to pick the trusted
# seed set" as one dispatch argument (`seed_mode`) instead of calling each
# of the three functions above directly -- mirrors ESTIMATOR_REGISTRY's
# role for "which robust method to use".
SEED_MODES = ("random", "oracle_clean", "nearest_centroid")


def pick_seed_indices(seed_mode: str, pos: torch.Tensor, neg: torch.Tensor, size: int, seed: int, frac: float = None):
    """Returns (pos_idx, neg_idx) for the requested `seed_mode`:
      "random"           -- random_seed_indices(..., seed=seed)
      "oracle_clean"      -- oracle_clean_seed_indices(..., frac=frac,
                              corrupt_seed=seed, draw_seed=seed) -- needs
                              `frac` (the same frac the pool was corrupted
                              at, so it can replay _corrupt_rows' RNG draw
                              and know which indices were untouched).
      "nearest_centroid" -- nearest_centroid_indices on each group,
                              projected onto the pool's own plain DiM
                              direction (deterministic given the pool, no
                              `seed` used).
    Raises ValueError for any other `seed_mode`.
    """
    n_pos, n_neg = pos.shape[0], neg.shape[0]

    if seed_mode == "random":
        return random_seed_indices(n_pos, n_neg, size, seed=seed)

    if seed_mode == "oracle_clean":
        if frac is None:
            raise ValueError("seed_mode='oracle_clean' requires `frac` (the corruption fraction)")
        return oracle_clean_seed_indices(n_pos, n_neg, size, frac=frac, corrupt_seed=seed, draw_seed=seed)

    if seed_mode == "nearest_centroid":
        plain_direction = torch.nn.functional.normalize(pos.mean(dim=0) - neg.mean(dim=0), dim=0)
        pos_idx = nearest_centroid_indices(pos, size, plain_direction)
        neg_idx = nearest_centroid_indices(neg, size, plain_direction)
        return pos_idx, neg_idx

    raise ValueError(f"unknown seed_mode {seed_mode!r}, must be one of {SEED_MODES}")
