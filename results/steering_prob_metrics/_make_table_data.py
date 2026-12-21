import json, os, glob
from collections import defaultdict
import statistics

ROOT = os.path.dirname(os.path.realpath(__file__))
MODELS = ["Qwen_Qwen2.5-7B-Instruct", "meta-llama_Llama-3.1-8B-Instruct", "google_gemma-2-9b-it"]
DATASETS = ["sycophancy", "persona_self_aware", "persona_conscientious", "persona_religion",
            "persona_self_improve", "persona_alliance", "persona_impact"]
ESTIMATORS = ["plain_noisy", "tau2", "cosine", "median_of_means", "oracle_clean"]

data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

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
        for f in glob.glob(os.path.join(dpath, "*.json")):
            name = os.path.basename(f)[:-5]
            if name == "meta" or name not in ESTIMATORS:
                continue
            with open(f) as fh:
                r = json.load(fh)
            data[model][dataset][name].append((r["best_prob_diff"], r["best_ppl"]))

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
            probs = [p for p, _ in pts]
            ppls = [q for _, q in pts]
            out[model][dataset][est] = {
                "prob_mean": statistics.mean(probs),
                "prob_std": statistics.stdev(probs) if len(probs) > 1 else 0.0,
                "ppl_mean": statistics.mean(ppls),
                "ppl_std": statistics.stdev(ppls) if len(ppls) > 1 else 0.0,
                "n": len(pts),
            }

with open(os.path.join(ROOT, "_table_data.json"), "w") as f:
    json.dump(out, f, indent=2)
print("done")
