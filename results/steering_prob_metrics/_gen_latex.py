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
# Core single-layer estimators + GER-steer (arXiv:2603.12298, a separately
# published multi-layer method -- see ger_steer.py/run_ger_steer.py) all
# now have real data under the SAME whitebox prob/kl/ppl protocol.
ESTIMATORS = ["plain_noisy", "tau2", "cosine", "median_of_means", "ger_steer"]
ESTIMATOR_LABELS = {
    "plain_noisy": "DiM~\\citep{caa}", "tau2": "Robust DiM (tau2, ours)",
    "cosine": "Robust DiM (cosine, ours)",
    "median_of_means": "Lee--Valiant DiM~\\citep{anderson2026understandingmitigatingdatasetcorruption}",
    "ger_steer": "GER-steer~\\citep{jiang2026ger}",
}
# Methods from the original placeholder table that have NOT been run under
# this whitebox prob/PPL protocol yet. Weighted mean diff. is a separate
# published method not implemented in this codebase; Robust DiM
# (silhouette anchor) has no corresponding seed_mode in
# robustness/seed_sets.py (only random/oracle_clean/nearest_centroid);
# Robust DiM (clean anchor) IS implemented (anchored_shrinkage_dim with
# seed_mode=oracle_clean) but wasn't included in this sweep's estimator
# list (ESTIMATORS in multi_model/run_prob_metrics_sweep.py).
TBD_ESTIMATOR_LABELS = [
    "Weighted mean diff.~\\citep{cyberey2025unsupervised}",
    "Robust DiM, silhouette anchor (ours)",
    "Robust DiM, clean anchor (ours)",
]

def fmt_prob(v):
    """v is a _table_data.json per-estimator dict ({"prob_mean", "prob_std",
    "n", "stale", ...}), not a bare float -- prob_std was already computed
    by _make_table_data.py's statistics.stdev(probs) across seeds but
    silently dropped on the floor here before this fix (the LaTeX table
    reported point estimates only, with no indication whether a cell came
    from 3 seeds or just 1). n<2 means stdev was never defined (see
    _make_table_data.py: "stdev(probs) if len(probs) > 1 else 0.0"), so a
    bare 0.0 there would misleadingly read as "measured zero variance"
    instead of "variance unmeasured" -- flag those cells with a dagger
    instead of printing a fake +/-0.000.

    "stale" (distinct marker, an asterisk, never co-occurring in the same
    position as the dagger so the two can't be visually confused) means
    _make_table_data.py found a STALE.md marker in this cell's source
    directory -- i.e. it was produced before the persona_* answer-token /
    chat-template bugfixes and is known wrong for roughly half of all
    persona prompts (see any STALE.md for the full story). This is a
    per-cell flag threaded all the way from the result directory through
    _table_data.json specifically so a stale cell can't silently end up in
    a rendered table even if nobody reads _make_table_data.py's separate
    stdout warning."""
    s = f"{v['prob_mean']:+.3f}"
    if v.get("n", 0) > 1:
        s += f" {{\\scriptsize $\\pm${v['prob_std']:.3f}}}"
    else:
        s += r"$^{\dagger}$"
    if v.get("stale"):
        s += r"$^{*}$"
    return s

def fmt_ppl(x):
    if x is None:
        return "n/a"
    if x >= 1000:
        return f"{x:.0f}"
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
             r"answer), steered-forward-pass logits with the bias applied ONLY at that one position (matching "
             r"generation's intervene\_on\_prompt=False convention), at the alpha maximizing $|\text{Prob}|$ "
             r"subject to KL(steered $\|$ unsteered) at that position not exceeding 1.0 nat. PPL: perplexity of a "
             r"generated continuation (the steered model is teacher-forced the ground-truth answer, asked to "
             r"explain it, and generates a continuation with steering applied only to the new tokens -- "
             r"arXiv:2606.08454's protocol), scored under the PLAIN unsteered model; MEDIAN over 3 seeds (not "
             r"mean -- see note below). Prob is reported as mean $\pm$ stdev over 3 seeds "
             r"($\{0,1,2\}$, same seed used for the train/test split and the corruption draw -- "
             r"variance across seeds therefore reflects both sources jointly, not corruption "
             r"variance alone); cells marked $^{\dagger}$ have only a single seed run and report a "
             r"point estimate with NO variance information, not a measured zero. Cells marked "
             r"$^{*}$ were produced before a persona\_* prompt-format/answer-token bugfix and are "
             r"KNOWN WRONG for roughly half of their underlying prompts -- DO NOT CITE as-is; "
             r"re-run under current code before use (see the source directory's STALE.md). "
             r"GER-steer (arXiv:2603.12298) steers a top-k set of layers simultaneously "
             r"(selected by cosine similarity to its Global Evolutionary Direction) rather than one layer, so its "
             r"alpha scale is calibrated separately per model (ger\_steer.py's GER\_STEER\_ALPHA\_GRIDS) and is "
             r"not comparable in magnitude to the other rows' alpha. "
             r"Best $|\text{Prob}|$ among the corrupted-pool estimators in each model block in \textbf{bold}. On "
             r"Llama-3.1-8B-Instruct and Gemma-2-9B-it, most persona traits show near-zero Prob for every method "
             r"(the literal Yes/No answer token rarely flips under steering on these models for these traits, even "
             r"though the broader reasoning of the model may shift -- a known limitation of this whitebox metric, "
             r"not evidence that steering has no effect); bolding in those columns marks the largest of several "
             r"near-identical small values and should not be read as a meaningful difference. On Sycophancy "
             r"specifically, PPL can be enormous (orders of magnitude above baseline) on a MINORITY of seeds even "
             r"when KL stayed well within its 1.0-nat budget (confirmed: Qwen2.5-7B-Instruct's plain-DiM alpha=60 "
             r"had kl$\approx$0.01-0.02 on all 3 seeds, yet explanation-PPL was $\sim$30000$\times$ baseline on 2 "
             r"of 3 and $\sim$10$\times$ on the third) -- single-step next-token KL does not reliably predict "
             r"multi-step generation collapse; PPL is reported as a MEDIAN specifically to avoid a few such seeds "
             r"dominating the column, and should be read alongside kl (meta.json per run) rather than in place of "
             r"it. Rows marked \tbd are methods from the original comparison set not yet run under this whitebox "
             r"protocol.}")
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

    # find best |prob| per dataset among the corrupted-pool estimators
    best_est_per_ds = {}
    for ds in DATASETS:
        vals = {e: abs(d[model][ds][e]["prob_mean"]) for e in ESTIMATORS if d[model][ds].get(e) is not None}
        if vals:
            best_est_per_ds[ds] = max(vals, key=vals.get)

    for est in ESTIMATORS:
        row = [ESTIMATOR_LABELS[est]]
        for ds in DATASETS:
            v = d[model][ds].get(est)
            if v is None:
                row.append(r"\tbd")
                row.append(r"\tbd")
                continue
            prob_str = fmt_prob(v)
            if best_est_per_ds.get(ds) == est:
                prob_str = f"\\textbf{{{prob_str}}}"
            row.append(prob_str)
            row.append(fmt_ppl(v.get("ppl_median")))
        lines.append(" & ".join(row) + r" \\")

    # Not-yet-run methods from the original placeholder table -- all \tbd.
    for label in TBD_ESTIMATOR_LABELS:
        row = [label] + [r"\tbd"] * (2 * len(DATASETS))
        lines.append(" & ".join(row) + r" \\")

    # oracle_clean reference row
    row = ["\\quad Oracle (clean pool)"]
    for ds in DATASETS:
        v = d[model][ds]["oracle_clean"]
        row.append(fmt_prob(v))
        row.append(fmt_ppl(v.get("ppl_median")))
    lines.append(" & ".join(row) + r" \\")

    if model != "google_gemma-2-9b-it":
        lines.append(r"\midrule")

lines.append(r"\bottomrule")
lines.append(r"\end{tabular}}")
lines.append(r"\end{table*}")

print("\n".join(lines))
