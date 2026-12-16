# Does seeding robust_dim(score_mode="cosine")'s first-round scoring with
# an anchor-set direction, instead of plain DiM on the corrupted pool,
# change where the self-referential iteration ends up?
#
# cosine's score is "does this sample's own individual mini-mean-diff
# direction agree with the CURRENT mu" (see mean_diff.py's
# _cosine_agreement_score docstring) -- every round after the first scores
# against whatever mu the previous round produced, so the only thing
# init_mu changes is the very first round's reference direction. If cosine
# already converges to basically the same fixed point regardless of a
# reasonable starting point, seeding it with a cleaner anchor direction
# should do little; if the self-referential dynamics are sensitive to the
# start (the "self-confirming failure" mean_diff.py's robust_dim module
# docstring and this repo's chat history both flag for the tau2/knn
# iteration), a cleaner seed could measurably help or hurt depending on
# whether cosine's fixed point near plain DiM is already a good one.
#
# Reuses the exact cross_lingual-corrupted pool and the three anchor
# seed-set variants (random, oracle_clean, nearest_median) from
# robustness_test_anchored_seed_diagnostic.py / steering_test.py's defaults.

import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

from robustness_test_anchored_seed_diagnostic import setup_pool, NOISE_FRAC, CORRUPT_SEED, ANCHOR_SEED_SIZE
from mean_diff import robust_dim
from robustness.common import COSINE_C, COSINE_LAM, angle_deg
from robustness.seed_sets import corrupted_indices, nearest_centroid_indices


def main():
    pos_noisy, neg_noisy, clean_direction, plain_direction, plain_angle = setup_pool()
    n_pos, n_neg = pos_noisy.shape[0], neg_noisy.shape[0]

    # Baseline: cosine initialized with plain DiM (the existing behavior).
    cos_mu_default, *_ = robust_dim(pos_noisy, neg_noisy, seed=CORRUPT_SEED, c=COSINE_C, lam=COSINE_LAM, score_mode="cosine")
    cos_angle_default = angle_deg(torch.nn.functional.normalize(cos_mu_default, dim=0), clean_direction)

    # Random seed set.
    rng = random.Random(CORRUPT_SEED)
    random_pos_idx = rng.sample(range(n_pos), min(ANCHOR_SEED_SIZE, n_pos))
    random_neg_idx = rng.sample(range(n_neg), min(ANCHOR_SEED_SIZE, n_neg))
    v_seed_random = pos_noisy[random_pos_idx].mean(dim=0) - neg_noisy[random_neg_idx].mean(dim=0)
    seed_angle_random = angle_deg(torch.nn.functional.normalize(v_seed_random, dim=0), clean_direction)

    # Oracle-clean seed set.
    pos_corrupt_idx = corrupted_indices(n_pos, NOISE_FRAC, CORRUPT_SEED)
    neg_corrupt_idx = corrupted_indices(n_neg, NOISE_FRAC, CORRUPT_SEED)
    oracle_pos_pool = [i for i in range(n_pos) if i not in pos_corrupt_idx]
    oracle_neg_pool = [i for i in range(n_neg) if i not in neg_corrupt_idx]
    rng2 = random.Random(CORRUPT_SEED)
    oracle_pos_idx = rng2.sample(oracle_pos_pool, min(ANCHOR_SEED_SIZE, len(oracle_pos_pool)))
    oracle_neg_idx = rng2.sample(oracle_neg_pool, min(ANCHOR_SEED_SIZE, len(oracle_neg_pool)))
    v_seed_oracle = pos_noisy[oracle_pos_idx].mean(dim=0) - neg_noisy[oracle_neg_idx].mean(dim=0)
    seed_angle_oracle = angle_deg(torch.nn.functional.normalize(v_seed_oracle, dim=0), clean_direction)

    # Nearest-median (unsupervised) seed set.
    nearest_pos_idx = nearest_centroid_indices(pos_noisy, ANCHOR_SEED_SIZE, plain_direction)
    nearest_neg_idx = nearest_centroid_indices(neg_noisy, ANCHOR_SEED_SIZE, plain_direction)
    v_seed_nearest = pos_noisy[nearest_pos_idx].mean(dim=0) - neg_noisy[nearest_neg_idx].mean(dim=0)
    seed_angle_nearest = angle_deg(torch.nn.functional.normalize(v_seed_nearest, dim=0), clean_direction)

    variants = [
        ("random", v_seed_random, seed_angle_random),
        ("oracle_clean", v_seed_oracle, seed_angle_oracle),
        ("nearest_median", v_seed_nearest, seed_angle_nearest),
    ]

    print(f"plain DiM angle:                          {plain_angle:.2f} deg")
    print(f"cosine (default init = plain DiM) angle:  {cos_angle_default:.2f} deg\n")

    final_directions = {"default (init=plain)": torch.nn.functional.normalize(cos_mu_default, dim=0)}
    for name, v_seed, seed_angle in variants:
        cos_mu_seeded, *_ = robust_dim(
            pos_noisy, neg_noisy, seed=CORRUPT_SEED, c=COSINE_C, lam=COSINE_LAM,
            score_mode="cosine", init_mu=v_seed,
        )
        cos_dir_seeded = torch.nn.functional.normalize(cos_mu_seeded, dim=0)
        final_directions[name] = cos_dir_seeded
        cos_angle_seeded = angle_deg(cos_dir_seeded, clean_direction)
        print(f"{name:16s}  seed-alone angle={seed_angle:6.2f}  "
              f"cosine(init=seed) angle={cos_angle_seeded:6.2f}  "
              f"(default cosine={cos_angle_default:.2f}, plain={plain_angle:.2f})")

    print("\npairwise angle BETWEEN the final cosine directions (not to clean) --")
    print("near 0 deg means they truly converged to the same point, not just")
    print("coincidentally the same DISTANCE from clean in different directions:")
    names = list(final_directions.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            print(f"  {a:24s} vs {b:24s}: {angle_deg(final_directions[a], final_directions[b]):.3f} deg")


if __name__ == "__main__":
    main()
