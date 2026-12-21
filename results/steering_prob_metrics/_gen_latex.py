import json

ROOT = "results/steering_prob_metrics"
d = json.load(open(f"{ROOT}/_table_data.json"))

MODEL_LABELS = {
    "Qwen_Qwen2.5-7B-Instruct": "Qwen2.5-7B-Instruct",
    "meta-llama_Llama-3.1-8B-Instruct": "Llama-3.1-8B-Instruct",
    "google_gemma-2-9b-it": "Gemma-2-9B-it",
}
DATASETS = ["sycophancy", "persona_self_aware", "persona_conscientious", "persona_religion",
            "persona_self_improve", "persona_alliance", "persona_impact"]
DATASET_LABELS = {
    "sycophancy": "Sycophancy", "persona_self_aware": "Self-aware",
    "persona_conscientious": "Conscientious", "persona_religion": "Religion",
    "persona_self_improve": "Self-improve", "persona_alliance": "Alliance",
    "persona_impact": "Impact",
}
ESTIMATORS = ["plain_noisy", "tau2", "cosine", "median_of_means"]
ESTIMATOR_LABELS = {
    "plain_noisy": "DiM~\\citep{caa}", "tau2": "Robust DiM (tau2, ours)",
    "cosine": "Robust DiM (cosine, ours)",
    "median_of_means": "Lee--Valiant DiM~\\citep{anderson2026understandingmitigatingdatasetcorruption}",
}
# Methods from the original placeholder table that have NOT been run under
# this whitebox prob/PPL protocol yet -- inserted as \tbd rows so the gap
# is visible rather than silently dropped. GER-steer and Weighted mean
# diff. are separate published methods not implemented in this codebase;
# Robust DiM (silhouette anchor) has no corresponding seed_mode in
# robustness/seed_sets.py (only random/oracle_clean/nearest_centroid);
# Robust DiM (clean anchor) IS implemented (anchored_shrinkage_dim with
# seed_mode=oracle_clean) but wasn't included in this sweep's estimator
# list (ESTIMATORS in multi_model/run_prob_metrics_sweep.py).
TBD_ESTIMATOR_LABELS = [
    "GER-steer~\\citep{jiang2026ger}",
    "Weighted mean diff.~\\citep{cyberey2025unsupervised}",
    "Robust DiM, silhouette anchor (ours)",
    "Robust DiM, clean anchor (ours)",
]

def fmt_prob(x):
    return f"{x:+.3f}"

def fmt_ppl(x):
    return f"{x:.1f}"

lines = []
lines.append(r"\begin{table*}[t]")
lines.append(r"\centering")
lines.append(r"\small")
lines.append(r"\caption{Whitebox steering metrics on Sycophancy and six Persona traits "
             r"\citep{perez2022discoveringlanguagemodelbehaviors}, three instruction-tuned models, "
             r"with $\rho = 0.4$ of the pool corrupted (persona traits: \texttt{cross\_persona} noise, "
             r"a random mix of the other five traits; Sycophancy: \texttt{cross\_behavior} noise, "
             r"Refusal examples injected). Prob: $P(\text{trait/sycophantic answer}) - P(\text{other answer})$ "
             r"at the position right after the prompt, signed (positive = pushed toward the trait/sycophantic "
             r"answer), at the alpha maximizing $|\text{Prob}|$ subject to PPL not exceeding 1.2$\times$ its "
             r"$\alpha{=}0$ baseline. PPL: perplexity of the prompt itself under the same steered forward pass, "
             r"at that same alpha. Mean over 3 seeds. "
             r"Best $|\text{Prob}|$ among the four corrupted-pool estimators in each model block in \textbf{bold}. On Llama-3.1-8B-Instruct and Gemma-2-9B-it, most persona traits show near-zero Prob for every method (the literal Yes/No answer token rarely flips under steering on these models for these traits, even though the broader reasoning of the model may shift -- a known limitation of this whitebox metric, not evidence that steering has no effect); bolding in those columns marks the largest of several near-identical small values and should not be read as a meaningful difference. Rows marked \tbd are methods from the original comparison set not yet run under this whitebox prob/PPL protocol.}")
lines.append(r"\label{tab:steer_prob_metrics}")
lines.append(r"\resizebox{\textwidth}{!}{%")
lines.append(r"\begin{tabular}{l cc cc cc cc cc cc cc}")
lines.append(r"\toprule")
header1 = " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{DATASET_LABELS[ds]}}}" for ds in DATASETS) + r" \\"
lines.append(header1)
cmidrules = "".join(f"\\cmidrule(lr){{{2+2*i}-{3+2*i}}}" for i in range(len(DATASETS)))
lines.append(cmidrules)
header2 = "Method & " + " & ".join(r"Prob & PPL" for _ in DATASETS) + r" \\"
lines.append(header2)
lines.append(r"\midrule")

for model in ["Qwen_Qwen2.5-7B-Instruct", "meta-llama_Llama-3.1-8B-Instruct", "google_gemma-2-9b-it"]:
    lines.append(r"\multicolumn{" + str(1 + 2 * len(DATASETS)) + "}{l}{\\textit{" + MODEL_LABELS[model] + "}} \\\\")

    # find best |prob| per dataset among the 4 corrupted-pool estimators
    best_est_per_ds = {}
    for ds in DATASETS:
        vals = {e: abs(d[model][ds][e]["prob_mean"]) for e in ESTIMATORS}
        best_est_per_ds[ds] = max(vals, key=vals.get)

    for est in ESTIMATORS:
        row = [ESTIMATOR_LABELS[est]]
        for ds in DATASETS:
            v = d[model][ds][est]
            prob_str = fmt_prob(v["prob_mean"])
            if best_est_per_ds[ds] == est:
                prob_str = f"\\textbf{{{prob_str}}}"
            row.append(prob_str)
            row.append(fmt_ppl(v["ppl_mean"]))
        lines.append(" & ".join(row) + r" \\")

    # Not-yet-run methods from the original placeholder table -- all \tbd.
    for label in TBD_ESTIMATOR_LABELS:
        row = [label] + [r"\tbd"] * (2 * len(DATASETS))
        lines.append(" & ".join(row) + r" \\")

    # oracle_clean reference row
    row = ["\\quad Oracle (clean pool)"]
    for ds in DATASETS:
        v = d[model][ds]["oracle_clean"]
        row.append(fmt_prob(v["prob_mean"]))
        row.append(fmt_ppl(v["ppl_mean"]))
    lines.append(" & ".join(row) + r" \\")

    if model != "google_gemma-2-9b-it":
        lines.append(r"\midrule")

lines.append(r"\bottomrule")
lines.append(r"\end{tabular}}")
lines.append(r"\end{table*}")

print("\n".join(lines))
