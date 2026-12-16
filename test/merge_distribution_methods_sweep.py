# Merges the three per-noise-type JSON files written by robustness_test.py
# (run once per noise type, in parallel on separate GPUs --
#   python robustness_test.py dataset=translation noise_type={type} 'estimator=[plain,whitened_em,spherical_mom,huber,tukey,spectral_filter]'
# -- each writing results/robustness_translation_{type}.json by default)
# into the single combined distribution_methods_frac_sweep.json
# plot/plot_distribution_methods_sweep.py expects: reshapes each row's
# "{method}_angle_to_clean_deg" keys (robustness_test.py's format) into
# the flat "{method}" keys the plot reads.

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

from robustness.common import RESULTS_DIR

NOISE_TYPES = ["label_flip", "cross_lingual", "gibberish"]
METHODS = ["plain", "whitened_em", "spherical_mom", "huber", "tukey", "spectral_filter"]
OUT_PATH = os.path.join(RESULTS_DIR, "distribution_methods_frac_sweep.json")


def main():
    all_rows = []
    layer = None
    for noise_type in NOISE_TYPES:
        path = os.path.join(RESULTS_DIR, f"robustness_translation_{noise_type}.json")
        d = json.load(open(path))
        layer = d["layer"]
        for row in d["rows"]:
            flat = {"noise_type": noise_type, "frac": row["frac"]}
            for method in METHODS:
                key = f"{method}_angle_to_clean_deg"
                if key in row:
                    flat[method] = row[key]
            all_rows.append(flat)
        print(f"merged {len(d['rows'])} rows from {path}")

    with open(OUT_PATH, "w") as f:
        json.dump({"model": "mistralai/Mistral-7B-v0.1", "layer": layer, "rows": all_rows}, f, indent=1)
    print(f"saved merged sweep ({len(all_rows)} rows) to {OUT_PATH}")


if __name__ == "__main__":
    main()
