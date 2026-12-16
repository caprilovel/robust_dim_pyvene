# Diagnostic: why did anchored_shrinkage_dim (mean_diff.py) underperform
# plain mean-diff when added to a translation/cross_lingual steering
# comparison (now steering_test.py's job -- see
# results/translation_steering_eval.csv -- anchored_noisy's 0% language-
# adherence rate at every alpha)?
#
# Candidate causes, tested separately by running anchored_shrinkage_dim
# (unmodified -- including its E0 noise-floor bug, see mean_diff.py) with
# different ways of picking the "trusted" seed set, on the exact same
# cross_lingual-corrupted pool used in the steering comparison (frac=0.3):
#
#   --seed-mode random (matches robustness_test.py's/steering_test.py's
#     existing convention): 30
#     indices drawn uniformly at random from the whole (possibly corrupted)
#     pool -- "trusted" in name only, since corrupt_activations/
#     _corrupt_rows never exposes which indices it corrupted. Repeated over
#     N_TRIALS draws (the seed set itself is the only source of randomness
#     here, so this produces a distribution).
#   --seed-mode oracle_clean: 30 indices drawn only from indices
#     `_corrupt_rows` (datasets.py:140-156) did NOT replace -- reproduced
#     exactly by replaying its own `random.Random(seed).sample(range(n),
#     n_corrupt)` call (its first and only random draw per group), so this
#     needs no change to datasets.py, just knowing what it would have
#     picked. Also repeated over N_TRIALS draws (which 30 of the available
#     clean indices get drawn still varies trial to trial).
#   --seed-mode nearest_centroid: a cheap, unsupervised, no-oracle stand-in
#     for "pick samples that look clean". Projects each group's FULL pool
#     (all 320 points, no subsampling first) onto v_full = pos.mean() -
#     neg.mean() (the single scalar axis cross_lingual contamination's
#     anomaly actually lives on -- see module docstring further down for
#     why raw high-dim distance/clustering failed), then takes the 30
#     points whose projection coefficient is closest to the projection's
#     own MEDIAN (median, not mean -- robust to the ~30% contamination as
#     long as it's a minority). No clustering algorithm: median+nearest-k
#     was chosen over KMeans/GMM on this 1-D projection because the two
#     "clusters" (clean majority vs. contaminated minority) are unlikely to
#     have equal variance, which KMeans/GMM assume (well-approximated on
#     neg's projection in this pool, badly wrong on pos's -- see history in
#     chat/this file's earlier revisions) and nearest-to-median needs no
#     such assumption. This is deterministic given the pool -- no trial
#     loop, one fixed value, like plain/tau2/cosine/coord_mom.
#
# Comparing the resulting angle-to-clean distributions (with bootstrap 95%
# CIs for the two random-draw modes -- see `--ci` below) isolates whether
# the method's failure was caused by the seed set's actual (un)cleanliness,
# or by the shrinkage formula's E0 miscalibration (present in all modes --
# this script does not patch mean_diff.py).
#
# Usage:
#   python test/robustness_test_anchored_seed_diagnostic.py --seed-mode random
#   python test/robustness_test_anchored_seed_diagnostic.py --seed-mode oracle_clean
#   python test/robustness_test_anchored_seed_diagnostic.py --seed-mode nearest_centroid
#   python test/robustness_test_anchored_seed_diagnostic.py --ci   # after the two random-draw modes above
#
# --sweep-seed-size runs all three seed modes at SWEEP_SEED_SIZES (one
# model load, one activation-collection pass -- avoids re-paying the ~5min
# GPU setup cost per size) to see how the seed set's SIZE trades off
# against its cleanliness: a bigger `nearest_centroid` seed set pulls in
# more true-outlier contamination (since there are only so many genuinely
# "near centroid" clean points), while a smaller one has less contamination
# but noisier sampling statistics for both random modes' v_seed.
#   python test/robustness_test_anchored_seed_diagnostic.py --sweep-seed-size

import argparse
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

from datasets import TranslationDatasetFactory
from mean_diff import collect_mean_pooled_activations, anchored_shrinkage_dim
from robustness.common import RESULTS_DIR, TRANSLATION_MODEL, TRANSLATION_LAYER, angle_deg, load_model
from robustness.seed_sets import corrupted_indices, nearest_centroid_indices

NOISE_FRAC = 0.3
CORRUPT_SEED = 0  # matches steering_test.py's default seed, passed to corrupt_activations
ANCHOR_SEED_SIZE = 30
N_TRIALS = 200
SWEEP_SEED_SIZES = [10, 20, 30, 50, 80]
SWEEP_N_TRIALS = 50  # fewer than N_TRIALS -- 2 random modes x 5 sizes in one run; still enough for a usable CI
OUT_PATHS = {
    "random": os.path.join(RESULTS_DIR, "anchored_shrinkage_seed_diagnostic_random.json"),
    "oracle_clean": os.path.join(RESULTS_DIR, "anchored_shrinkage_seed_diagnostic_oracle_clean.json"),
    "nearest_centroid": os.path.join(RESULTS_DIR, "anchored_shrinkage_seed_diagnostic_nearest_centroid.json"),
}
CI_OUT_PATH = os.path.join(RESULTS_DIR, "anchored_shrinkage_seed_diagnostic_ci.json")
SWEEP_OUT_PATH = os.path.join(RESULTS_DIR, "anchored_shrinkage_seed_size_sweep.json")


def setup_pool():
    """Loads the model, collects clean activations, and applies the same
    cross_lingual corruption used throughout this diagnostic and
    steering_test.py's default settings. Shared by run_diagnostic and
    run_sweep so a multi-size/multi-mode sweep pays the ~5min model-load +
    activation-collection cost once, not once per (mode, size)."""
    model, tokenizer = load_model(TRANSLATION_MODEL, dtype=torch.float16, device_map="cuda")

    factory = TranslationDatasetFactory(max_examples=400)
    target_sents = factory.get("train", "pos")
    source_sents = factory.get("train", "neg")
    pos_acts = collect_mean_pooled_activations(model, tokenizer, target_sents, layer=TRANSLATION_LAYER)
    neg_acts = collect_mean_pooled_activations(model, tokenizer, source_sents, layer=TRANSLATION_LAYER)

    pos_noisy, neg_noisy = factory.corrupt_activations(
        pos_acts, neg_acts, noise_type="cross_lingual", frac=NOISE_FRAC, seed=CORRUPT_SEED,
        model=model, tokenizer=tokenizer, layer=TRANSLATION_LAYER,
    )

    clean_direction = torch.nn.functional.normalize(pos_acts.mean(dim=0) - neg_acts.mean(dim=0), dim=0)
    plain_direction = torch.nn.functional.normalize(pos_noisy.mean(dim=0) - neg_noisy.mean(dim=0), dim=0)
    plain_angle = angle_deg(plain_direction, clean_direction)
    return pos_noisy, neg_noisy, clean_direction, plain_direction, plain_angle


def run_diagnostic(seed_mode: str):
    pos_noisy, neg_noisy, clean_direction, plain_direction, plain_angle = setup_pool()
    n_pos, n_neg = pos_noisy.shape[0], neg_noisy.shape[0]
    out_path = OUT_PATHS[seed_mode]

    if seed_mode == "nearest_centroid":
        # Deterministic given the pool -- no trial loop, one fixed value.
        trusted_pos_idx = nearest_centroid_indices(pos_noisy, ANCHOR_SEED_SIZE, plain_direction)
        trusted_neg_idx = nearest_centroid_indices(neg_noisy, ANCHOR_SEED_SIZE, plain_direction)

        n_pos_corrupt_in_seed = len(corrupted_indices(n_pos, NOISE_FRAC, CORRUPT_SEED) & set(trusted_pos_idx))
        n_neg_corrupt_in_seed = len(corrupted_indices(n_neg, NOISE_FRAC, CORRUPT_SEED) & set(trusted_neg_idx))

        v_seed = pos_noisy[trusted_pos_idx].mean(dim=0) - neg_noisy[trusted_neg_idx].mean(dim=0)
        seed_angle_to_clean = angle_deg(torch.nn.functional.normalize(v_seed, dim=0), clean_direction)

        anchored_mu, keep = anchored_shrinkage_dim(pos_noisy, neg_noisy, trusted_pos_idx, trusted_neg_idx)
        anchored_angle = angle_deg(torch.nn.functional.normalize(anchored_mu, dim=0), clean_direction)

        print(f"seed set contamination: {n_pos_corrupt_in_seed}/{ANCHOR_SEED_SIZE} pos, {n_neg_corrupt_in_seed}/{ANCHOR_SEED_SIZE} neg "
              f"(of {int(round(n_pos * NOISE_FRAC))}/{n_pos} and {int(round(n_neg * NOISE_FRAC))}/{n_neg} corrupted in the full pools)")
        print(f"seed_angle={seed_angle_to_clean:.2f}deg  keep={keep:.4f}  anchored_angle={anchored_angle:.2f}deg")

        with open(out_path, "w") as f:
            json.dump({
                "seed_mode": seed_mode, "plain_angle": plain_angle,
                "n_pos": n_pos, "n_neg": n_neg, "anchor_seed_size": ANCHOR_SEED_SIZE,
                "n_pos_corrupt_in_seed": n_pos_corrupt_in_seed, "n_neg_corrupt_in_seed": n_neg_corrupt_in_seed,
                "seed_angle_to_clean": seed_angle_to_clean, "keep": keep, "anchored_angle": anchored_angle,
            }, f, indent=1)
        print(f"\nsaved to {out_path}")
        print(f"plain angle to clean: {plain_angle:.2f} deg")
        return

    if seed_mode == "oracle_clean":
        pos_corrupt_idx = corrupted_indices(n_pos, NOISE_FRAC, CORRUPT_SEED)
        neg_corrupt_idx = corrupted_indices(n_neg, NOISE_FRAC, CORRUPT_SEED)
        pos_pool = [i for i in range(n_pos) if i not in pos_corrupt_idx]
        neg_pool = [i for i in range(n_neg) if i not in neg_corrupt_idx]
        print(f"pool: n_pos={n_pos} (clean_available={len(pos_pool)}), n_neg={n_neg} (clean_available={len(neg_pool)})")
    else:
        pos_pool, neg_pool = list(range(n_pos)), list(range(n_neg))

    results = []
    for trial in range(N_TRIALS):
        rng = random.Random(trial)
        trusted_pos_idx = rng.sample(pos_pool, min(ANCHOR_SEED_SIZE, len(pos_pool)))
        trusted_neg_idx = rng.sample(neg_pool, min(ANCHOR_SEED_SIZE, len(neg_pool)))

        v_seed = pos_noisy[trusted_pos_idx].mean(dim=0) - neg_noisy[trusted_neg_idx].mean(dim=0)
        seed_angle_to_clean = angle_deg(torch.nn.functional.normalize(v_seed, dim=0), clean_direction)

        anchored_mu, keep = anchored_shrinkage_dim(pos_noisy, neg_noisy, trusted_pos_idx, trusted_neg_idx)
        anchored_angle = angle_deg(torch.nn.functional.normalize(anchored_mu, dim=0), clean_direction)

        results.append({"trial": trial, "seed_angle_to_clean": seed_angle_to_clean, "keep": keep, "anchored_angle": anchored_angle})
        print(f"trial {trial:3d}: seed_angle={seed_angle_to_clean:6.2f}deg  keep={keep:.4f}  anchored_angle={anchored_angle:6.2f}deg")

    with open(out_path, "w") as f:
        json.dump({
            "seed_mode": seed_mode, "plain_angle": plain_angle,
            "n_pos": n_pos, "n_neg": n_neg, "anchor_seed_size": ANCHOR_SEED_SIZE,
            "trials": results,
        }, f, indent=1)
    print(f"\nsaved {len(results)} trials to {out_path}")
    print(f"plain angle to clean: {plain_angle:.2f} deg")


def run_sweep():
    pos_noisy, neg_noisy, clean_direction, plain_direction, plain_angle = setup_pool()
    n_pos, n_neg = pos_noisy.shape[0], neg_noisy.shape[0]
    pos_corrupt_idx = corrupted_indices(n_pos, NOISE_FRAC, CORRUPT_SEED)
    neg_corrupt_idx = corrupted_indices(n_neg, NOISE_FRAC, CORRUPT_SEED)
    pos_clean_pool = [i for i in range(n_pos) if i not in pos_corrupt_idx]
    neg_clean_pool = [i for i in range(n_neg) if i not in neg_corrupt_idx]

    print(f"plain angle to clean: {plain_angle:.2f} deg")
    print(f"pool: n_pos={n_pos} ({len(pos_corrupt_idx)} corrupted), n_neg={n_neg} ({len(neg_corrupt_idx)} corrupted)\n")

    rows = []
    for size in SWEEP_SEED_SIZES:
        # nearest_centroid: deterministic given the pool and size
        trusted_pos_idx = nearest_centroid_indices(pos_noisy, size, plain_direction)
        trusted_neg_idx = nearest_centroid_indices(neg_noisy, size, plain_direction)
        n_pos_contam = len(pos_corrupt_idx & set(trusted_pos_idx))
        n_neg_contam = len(neg_corrupt_idx & set(trusted_neg_idx))
        mu_nc, keep_nc = anchored_shrinkage_dim(pos_noisy, neg_noisy, trusted_pos_idx, trusted_neg_idx)
        angle_nc = angle_deg(torch.nn.functional.normalize(mu_nc, dim=0), clean_direction)
        print(f"size={size:3d}  nearest_centroid: angle={angle_nc:6.2f}deg  keep={keep_nc:.4f}  "
              f"contam=pos {n_pos_contam}/{size}, neg {n_neg_contam}/{size}")

        # random / oracle_clean: distributions over SWEEP_N_TRIALS draws
        for mode, (pos_pool, neg_pool) in [
            ("random", (list(range(n_pos)), list(range(n_neg)))),
            ("oracle_clean", (pos_clean_pool, neg_clean_pool)),
        ]:
            angles = []
            for trial in range(SWEEP_N_TRIALS):
                rng = random.Random(trial)
                t_pos = rng.sample(pos_pool, min(size, len(pos_pool)))
                t_neg = rng.sample(neg_pool, min(size, len(neg_pool)))
                mu, _ = anchored_shrinkage_dim(pos_noisy, neg_noisy, t_pos, t_neg)
                angles.append(angle_deg(torch.nn.functional.normalize(mu, dim=0), clean_direction))
            mean_a, lo_a, hi_a = bootstrap_ci(angles, n_boot=2000)
            print(f"size={size:3d}  {mode:14s}: mean={mean_a:6.2f}deg  95% CI=[{lo_a:.2f}, {hi_a:.2f}]  n={len(angles)}")

            rows.append({"size": size, "mode": mode, "angles": angles, "mean": mean_a, "ci_lo": lo_a, "ci_hi": hi_a})

        rows.append({
            "size": size, "mode": "nearest_centroid", "angle": angle_nc, "keep": keep_nc,
            "n_pos_contam": n_pos_contam, "n_neg_contam": n_neg_contam,
        })
        print()

    with open(SWEEP_OUT_PATH, "w") as f:
        json.dump({"plain_angle": plain_angle, "sizes": SWEEP_SEED_SIZES, "n_trials": SWEEP_N_TRIALS, "rows": rows}, f, indent=1)
    print(f"saved sweep to {SWEEP_OUT_PATH}")


def bootstrap_ci(values, n_boot=10000, alpha=0.05, seed=0):
    import statistics as st
    rng = random.Random(seed)
    n = len(values)
    boot_means = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_boot)
    )
    lo_idx, hi_idx = int((alpha / 2) * n_boot), int((1 - alpha / 2) * n_boot)
    return st.mean(values), boot_means[lo_idx], boot_means[hi_idx]


def run_ci():
    random_data = json.load(open(OUT_PATHS["random"]))
    clean_data = json.load(open(OUT_PATHS["oracle_clean"]))

    random_angles = [t["anchored_angle"] for t in random_data["trials"]]
    clean_angles = [t["anchored_angle"] for t in clean_data["trials"]]
    plain_angle = random_data["plain_angle"]

    mean_r, lo_r, hi_r = bootstrap_ci(random_angles)
    mean_c, lo_c, hi_c = bootstrap_ci(clean_angles)

    print(f"plain (fixed, no CI):      {plain_angle:.2f} deg")
    print(f"anchored, random seed:     mean={mean_r:.2f}  95% CI=[{lo_r:.2f}, {hi_r:.2f}]  n={len(random_angles)}")
    print(f"anchored, oracle-clean seed: mean={mean_c:.2f}  95% CI=[{lo_c:.2f}, {hi_c:.2f}]  n={len(clean_angles)}")

    with open(CI_OUT_PATH, "w") as f:
        json.dump({
            "plain_angle": plain_angle,
            "random_seed": {"angles": random_angles, "mean": mean_r, "ci_lo": lo_r, "ci_hi": hi_r},
            "clean_seed": {"angles": clean_angles, "mean": mean_c, "ci_lo": lo_c, "ci_hi": hi_c},
        }, f)
    print(f"saved CI summary to {CI_OUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-mode", choices=["random", "oracle_clean", "nearest_centroid"])
    parser.add_argument("--ci", action="store_true", help="compute bootstrap CIs from both seed-mode runs' saved JSON")
    parser.add_argument("--sweep-seed-size", action="store_true", help="sweep ANCHOR_SEED_SIZE across SWEEP_SEED_SIZES for all 3 seed modes")
    args = parser.parse_args()

    if args.sweep_seed_size:
        run_sweep()
    elif args.ci:
        run_ci()
    elif args.seed_mode:
        run_diagnostic(args.seed_mode)
    else:
        parser.error("pass --seed-mode {random,oracle_clean,nearest_centroid}, --ci, or --sweep-seed-size")
