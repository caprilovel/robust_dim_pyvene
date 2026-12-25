import json, os, glob
from collections import defaultdict
import statistics

ROOT = os.path.dirname(os.path.realpath(__file__))
MODELS = ["Qwen_Qwen2.5-7B-Instruct", "meta-llama_Llama-3.1-8B-Instruct", "google_gemma-2-9b-it"]
DATASETS = ["sycophancy", "persona_self_aware", "persona_conscientious", "persona_religion",
            "persona_self_improve", "persona_alliance", "persona_impact"]
ESTIMATORS = ["plain_noisy", "tau2", "cosine", "median_of_means", "ger_steer", "oracle_clean"]

data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
stale_dirs = []
# Per (model, dataset, estimator): whether ANY seed-dir contributing to
# that cell was STALE-marked. Threaded into _table_data.json itself (not
# just printed to stdout) so _gen_latex.py -- or any other downstream
# consumer -- can render a per-cell flag without a human having to recall
# a warning from a separate script's terminal output days/weeks earlier.
# A stdout-only warning is invisible the moment this script's output is
# piped to a log file or run non-interactively (exit code is always 0
# regardless), and _table_data.json is written to disk before the warning
# is even printed -- so the warning alone does not actually prevent a
# tainted table from being generated, only announces it after the fact.
stale_cells = defaultdict(lambda: defaultdict(lambda: defaultdict(bool)))

for model in MODELS:
    model_dir = os.path.join(ROOT, model)
    for d in sorted(os.listdir(model_dir)):
        dpath = os.path.join(model_dir, d)
        if not os.path.isdir(dpath) or "_seed" not in d:
            continue
        prefix, seed = d.rsplit("_seed", 1)
        # prefix is "<dataset>_<noise_type>" -- match against known datasets by prefix
        dataset = next((ds for ds in DATASETS if prefix.startswith(ds + "_")), None)
        if dataset is None:
            continue
        # A STALE.md marker (written after the persona_* answer-token /
        # chat-template bugfixes -- see that file for the full story) means
        # this directory predates the fix and its numbers are wrong for
        # roughly half of all persona prompts. Still aggregated (so a
        # partial table_data.json keeps working for non-stale entries), but
        # every cell it contributes to gets "stale": true written into
        # _table_data.json (see stale_cells above) in addition to the
        # stdout warning below.
        is_stale_dir = os.path.exists(os.path.join(dpath, "STALE.md"))
        if is_stale_dir:
            stale_dirs.append(dpath)
        for f in glob.glob(os.path.join(dpath, "*.json")):
            name = os.path.basename(f)[:-5]
            if name == "meta" or name not in ESTIMATORS:
                continue
            with open(f) as fh:
                r = json.load(fh)
            data[model][dataset][name].append((r["best_prob_diff"], r.get("best_prob_target"), r["best_kl"], r.get("best_ppl")))
            if is_stale_dir:
                stale_cells[model][dataset][name] = True

out = {}
for model in MODELS:
    out[model] = {}
    for dataset in DATASETS:
        out[model][dataset] = {}
        for est in ESTIMATORS:
            pts = data[model][dataset].get(est, [])
            if not pts:
                out[model][dataset][est] = None
                continue
            probs = [p for p, _, _, _ in pts]
            targets = [t for _, t, _, _ in pts if t is not None]
            kls = [k for _, _, k, _ in pts]
            ppls = [q for _, _, _, q in pts if q is not None]
            # PPL uses MEDIAN, not mean: a handful of (alpha, seed) combos
            # can blow up PPL to the 10^4-10^5 range even when kl stayed
            # well within kl_threshold (confirmed on Qwen/sycophancy --
            # kl~0.01-0.02 at alpha=60 across all 3 seeds, but explanation
            # PPL was ~30000x baseline on 2 of 3 seeds and ~10x on the
            # third) -- a real finding (single-step KL doesn't predict
            # multi-step generation collapse), but one that makes the MEAN
            # PPL meaningless as a "typical" value; median is robust to it.
            out[model][dataset][est] = {
                "prob_mean": statistics.mean(probs),
                "prob_std": statistics.stdev(probs) if len(probs) > 1 else 0.0,
                "prob_target_mean": statistics.mean(targets) if targets else None,
                "kl_mean": statistics.mean(kls),
                "ppl_median": statistics.median(ppls) if ppls else None,
                "ppl_max": max(ppls) if ppls else None,
                "n": len(pts),
                "stale": stale_cells[model][dataset].get(est, False),
            }

with open(os.path.join(ROOT, "_table_data.json"), "w") as f:
    json.dump(out, f, indent=2)
print("done")

if stale_dirs:
    print(f"\n{'!' * 70}")
    print(f"WARNING: {len(stale_dirs)} source dirs are marked STALE (pre-persona-bugfix,")
    print("see their STALE.md) and were included in _table_data.json anyway")
    print("(each affected cell also has \"stale\": true in _table_data.json itself):")
    for p in stale_dirs:
        print(f"  {os.path.relpath(p, ROOT)}")
    print("Re-run these under current code before using _table_data.json in any table/plot.")
    print("!" * 70)
