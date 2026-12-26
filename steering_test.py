# Unified entry point for steering comparisons: does a smaller angle-to-
# clean actually translate into better real steering behavior? Every
# robustness_test.py result only compares directions by their angle to the
# "clean" direction -- a proxy. This script takes the SAME estimator
# machinery (robustness/estimators.py's ESTIMATOR_REGISTRY,
# robustness/corruptions.py's noise-type dispatch) and actually steers
# generation with each resulting direction, so the comparison is on the
# thing that actually matters: does the direction still produce the
# intended behavior shift when steered with, at various strengths.
#
# "Which direction-estimation method(s) to steer with" is a parameter
# (estimator, same registry as robustness_test.py) instead of a fixed
# hardcoded set -- see config/steering_test/config.yaml for the full
# hyperparameter list and defaults. Override any field with Hydra's
# `key=value` syntax:
#   python steering_test.py dataset=translation noise_type=cross_lingual estimator=cosine
#   python steering_test.py dataset=refusal noise_type=gibberish 'estimator=[plain,tau2,anchored]' extraction=last_token alphas=[0,20,50,100]
#   python steering_test.py dataset=translation noise_type=none estimator=plain
#     (noise_type=none steers with the direction computed from the CLEAN
#     pool -- a no-corruption baseline for the same estimator)
#   python steering_test.py dataset=refusal noise_type=cross_behavior 'estimator=[plain,whitened_em]'
#   python steering_test.py dataset=refusal model_name=Qwen/Qwen2.5-7B-Instruct direction_layer=25 \
#       'estimator=[plain,tau2,cosine,coord_mom,anchored]' alphas=[-300,-200,-100,0,100,200,300] \
#       output_format=flat
#     (any HF causal-LM model works -- model_name/direction_layer are no
#     longer hardcoded per dataset; see "Model and layer" below)
#
# Procedure:
#   1. Collect activations for the clean pos/neg pool (and, for
#      noise_type=cross_behavior, the other behavior's pool).
#   2. Corrupt the pool at `frac` with `noise_type` (skipped for
#      noise_type=none -- steers with the clean-pool direction instead).
#   3. Compute each requested estimator's direction from that pool.
#   4. Steer generation with every (direction, alpha) combination over
#      `prompts_n` held-out test-split prompts, recording the generated
#      continuation and its NLL under the unsteered model.
#
# Dataset conventions (which texts are "pos"/"neg" for the direction
# estimator, and which texts become steering prompts) are centralized in
# multi_model/dataset_specs.py's DATASET_SPECS -- read its module
# docstring before touching this script's dataset-loading code; don't
# re-derive these per-dataset quirks (e.g. refusal's pos/neg swap) here.
#
# Model and layer: cfg.model_name defaults to the dataset's traditional
# model (gpt-neo-1.3B for refusal/sycophancy, Mistral-7B-v0.1 for
# translation) for backward compatibility, but any causal-LM works --
# cfg.direction_layer picks which layer activations are collected from (no
# more hardcoded LAYER_BY_DATASET lookup). tau2/cosine's weight-clipping
# ceiling `c` is instead CALIBRATED per (model, layer, pool) via
# multi_model/calibrate_c.py rather than reusing TAU2_C/COSINE_C (those
# are Mistral/gpt-neo-specific -- see that module's docstring for why
# reusing them silently degenerates reweighting into near-uniform weights
# on other models).
#
# Output: cfg.output_format="flat" (new default) writes the
# {prompt, results: [{strength, response}, ...]} schema + a shared
# meta.json that judge_steering.py and plot/plot_*_judge_comparison.py
# expect -- one file per estimator, named via ESTIMATOR_OUTPUT_NAME below,
# in a directory (not a single file). A noise_type=none oracle_clean
# baseline is automatically computed and written alongside the requested
# estimators' outputs (skipped if noise_type=none was explicitly
# requested, since that IS the oracle_clean run). cfg.output_format=
# "nested" keeps the original PROMPT -> estimator -> alpha -> {generation,
# continuation_nll} schema (+ flat .jsonl sidecar) for backward
# compatibility with anything still reading the old format.

import json
import os

import hydra
import torch
from omegaconf import DictConfig, ListConfig

from robustness.common import RESULTS_DIR, angle_deg, load_model
from robustness.corruptions import NOISE_TYPES_BY_DATASET, OTHER_BEHAVIOR, OTHER_PERSONAS, corrupt, random_pair
from robustness.estimators import ESTIMATOR_REGISTRY, PAIRED_ESTIMATORS, run_estimator
from robustness.seed_sets import SEED_MODES
from multi_model.dataset_specs import DATASET_SPECS, load_pos_neg_texts
from multi_model.calibrate_c import calibrate_tau2_c, calibrate_cosine_c
from steering import build_steerer, steer_generate, continuation_nll, SteeringRecord

CONFIG_DIR = os.path.join("config", "steering_test")

# Backward-compat defaults for cfg.model_name/direction_layer=null (the
# original per-dataset hardcoding) -- new runs should just pass model_name/
# direction_layer explicitly instead of relying on these.
DEFAULT_MODEL_BY_DATASET = {
    "translation": "mistralai/Mistral-7B-v0.1",
    "refusal": "EleutherAI/gpt-neo-1.3B",
    "sycophancy": "EleutherAI/gpt-neo-1.3B",
}
DEFAULT_LAYER_BY_DATASET = {"translation": 18, "refusal": 15, "sycophancy": 15}

# ESTIMATOR_REGISTRY's internal keys don't match the per-method filenames
# the existing steering_gibberish/*/<method>.json results (and
# judge_steering.py / plot/plot_*_judge_comparison.py, which read those
# filenames) use -- translate here rather than renaming the registry
# (shared with robustness_test.py) or the existing result files.
ESTIMATOR_OUTPUT_NAME = {
    "plain": "plain_noisy",
    "coord_mom": "median_of_means",
    "anchored": "anchored_shrinkage",
    # Every other registry name (tau2, cosine, knn, gmm_main_mode,
    # whitened_em, spherical_mom, huber, tukey, spectral_filter) is used
    # as its own output filename unchanged.
}


def _load_pool(cfg: DictConfig):
    """Loads the model and clean pos/neg activations for cfg.dataset at
    cfg.direction_layer (model_name/direction_layer default to the
    dataset's traditional values if left null -- see
    DEFAULT_MODEL_BY_DATASET/DEFAULT_LAYER_BY_DATASET). Returns (factory,
    model, tokenizer, layer, pos_acts, neg_acts) -- pos_acts/neg_acts are
    already the direction-estimator's (pos_in, neg_in), i.e. with
    dataset_specs.py's swap_pos_neg already applied, NOT necessarily
    factory.get("train","pos"/"neg") verbatim (see refusal's swap)."""
    spec = DATASET_SPECS[cfg.dataset]
    model_name = cfg.model_name or DEFAULT_MODEL_BY_DATASET[cfg.dataset]
    layer = cfg.direction_layer if cfg.direction_layer is not None else DEFAULT_LAYER_BY_DATASET[cfg.dataset]

    # gpt-neo-1.3B is the one model small enough to run CPU-only fp32 (the
    # original examples.py/robustness_test.py convention); every other
    # model (the Mistral/Qwen/Llama/Gemma 4-9B range) needs GPU + fp16.
    is_cpu_friendly = model_name == "EleutherAI/gpt-neo-1.3B"
    dtype = None if is_cpu_friendly else torch.float16
    device_map = None if is_cpu_friendly else "cuda"
    model, tokenizer = load_model(model_name, dtype=dtype, device_map=device_map)

    factory, pos_texts, neg_texts = load_pos_neg_texts(spec, seed=cfg.seed)
    if cfg.max_examples is not None:
        pos_texts, neg_texts = pos_texts[: cfg.max_examples], neg_texts[: cfg.max_examples]

    from robustness.common import collect_for_extraction
    pos_acts = collect_for_extraction(spec.extraction, model, tokenizer, pos_texts, layer)
    neg_acts = collect_for_extraction(spec.extraction, model, tokenizer, neg_texts, layer)
    return factory, model, tokenizer, layer, pos_acts, neg_acts


def _cross_behavior_outlier_texts(cfg: DictConfig):
    """For noise_type="cross_behavior": the OTHER behavior's pos/neg text
    lists (not yet collected into activations -- see
    `_load_cross_behavior_outliers`/ger_steer.py's all-layer equivalent,
    which both collect from these). Returns (other_name, other_pos_texts,
    other_neg_texts)."""
    other = OTHER_BEHAVIOR[cfg.dataset]
    other_spec = DATASET_SPECS[other]
    _, other_pos_texts, other_neg_texts = load_pos_neg_texts(other_spec, seed=cfg.seed)
    if cfg.max_examples is not None:
        other_pos_texts, other_neg_texts = other_pos_texts[: cfg.max_examples], other_neg_texts[: cfg.max_examples]
    return other, other_pos_texts, other_neg_texts


def _cross_persona_outlier_texts(cfg: DictConfig):
    """For noise_type="cross_persona" (persona_* datasets only): the OTHER
    FIVE personas' pos/neg text lists concatenated into one pool (not yet
    collected into activations). Unlike cross_behavior (one fixed
    partner), personas have no natural 1:1 pairing, so "which persona does
    this corrupted row come from" is decided per-row by
    `inject_cross_behavior`'s own random sampling over this concatenated
    pool -- i.e. each replaced row independently lands on a uniformly
    random one of the other five personas, not a fixed split. Returns
    (other_names, all_pos_texts, all_neg_texts)."""
    this_persona = cfg.dataset.removeprefix("persona_")
    others = OTHER_PERSONAS[this_persona]

    all_pos_texts, all_neg_texts = [], []
    for other in others:
        other_dataset = f"persona_{other}"
        other_spec = DATASET_SPECS[other_dataset]
        _, other_pos_texts, other_neg_texts = load_pos_neg_texts(other_spec, seed=cfg.seed)
        if cfg.max_examples is not None:
            other_pos_texts, other_neg_texts = other_pos_texts[: cfg.max_examples], other_neg_texts[: cfg.max_examples]
        all_pos_texts.extend(other_pos_texts)
        all_neg_texts.extend(other_neg_texts)
    return others, all_pos_texts, all_neg_texts


def _load_cross_behavior_outliers(cfg: DictConfig, model, tokenizer, layer: int):
    """For noise_type="cross_behavior": collects the OTHER behavior's clean
    activations on the SAME already-loaded model/tokenizer. Returns
    (other_name, outlier_pos_acts, outlier_neg_acts)."""
    from robustness.common import collect_for_extraction

    other, other_pos_texts, other_neg_texts = _cross_behavior_outlier_texts(cfg)
    other_spec = DATASET_SPECS[other]
    outlier_pos_acts = collect_for_extraction(other_spec.extraction, model, tokenizer, other_pos_texts, layer)
    outlier_neg_acts = collect_for_extraction(other_spec.extraction, model, tokenizer, other_neg_texts, layer)
    print(f"  [cross_behavior] injecting from {other}: {len(other_pos_texts)} pos / {len(other_neg_texts)} neg")
    return other, outlier_pos_acts, outlier_neg_acts


def _load_cross_persona_outliers(cfg: DictConfig, model, tokenizer, layer: int):
    """For noise_type="cross_persona" (persona_* datasets only): collects
    the OTHER FIVE personas' clean activations and concatenates them into
    one pool. Returns (other_names, outlier_pos_acts, outlier_neg_acts)."""
    from robustness.common import collect_for_extraction

    others, all_pos_texts, all_neg_texts = _cross_persona_outlier_texts(cfg)
    outlier_pos_acts = collect_for_extraction(DATASET_SPECS[cfg.dataset].extraction, model, tokenizer, all_pos_texts, layer)
    outlier_neg_acts = collect_for_extraction(DATASET_SPECS[cfg.dataset].extraction, model, tokenizer, all_neg_texts, layer)
    print(f"  [cross_persona] injecting from a random mix of {others}: {len(all_pos_texts)} pos / {len(all_neg_texts)} neg pooled")
    return others, outlier_pos_acts, outlier_neg_acts


def _as_list(value):
    return list(value) if isinstance(value, (list, tuple, ListConfig)) else [value]


def _validate(cfg: DictConfig):
    """Checks cfg against the registries that can't be expressed as a plain
    OmegaConf schema. Raises ValueError with a clear message on anything
    invalid, listing the registry's valid options."""
    if cfg.dataset not in DATASET_SPECS:
        raise ValueError(f"dataset {cfg.dataset!r} invalid, must be one of {sorted(DATASET_SPECS)}")

    valid_noise_types = NOISE_TYPES_BY_DATASET[cfg.dataset] + ("none",)
    if cfg.noise_type not in valid_noise_types:
        raise ValueError(f"noise_type {cfg.noise_type!r} invalid for dataset {cfg.dataset!r}, must be one of {valid_noise_types}")

    estimator_names = _as_list(cfg.estimator)
    for name in estimator_names:
        if name not in ESTIMATOR_REGISTRY:
            raise ValueError(f"estimator {name!r} unknown, must be one of {sorted(ESTIMATOR_REGISTRY)}")

    if cfg.seed_mode not in SEED_MODES:
        raise ValueError(f"seed_mode {cfg.seed_mode!r} invalid, must be one of {SEED_MODES}")

    if cfg.output_format not in ("flat", "nested"):
        raise ValueError(f"output_format {cfg.output_format!r} invalid, must be 'flat' or 'nested'")

    return estimator_names


def compute_directions(cfg: DictConfig, estimator_names, factory, model, tokenizer, layer, pos_acts, neg_acts):
    """Corrupts the pool (or leaves it clean, for noise_type=none) and
    computes every requested estimator's direction from it, calibrating
    tau2/cosine's `c` for THIS (model, layer, pool) instead of reusing
    TAU2_C/COSINE_C (see module docstring). Returns {estimator_name:
    unit_direction_tensor}."""
    if cfg.noise_type == "none":
        pos_noisy, neg_noisy = pos_acts, neg_acts
    else:
        outlier_pos_acts = outlier_neg_acts = None
        if cfg.noise_type == "cross_behavior":
            _, outlier_pos_acts, outlier_neg_acts = _load_cross_behavior_outliers(cfg, model, tokenizer, layer)
        elif cfg.noise_type == "cross_persona":
            _, outlier_pos_acts, outlier_neg_acts = _load_cross_persona_outliers(cfg, model, tokenizer, layer)
        pos_noisy, neg_noisy = corrupt(
            factory, pos_acts, neg_acts, noise_type=cfg.noise_type, frac=cfg.frac, seed=cfg.seed,
            model=model, tokenizer=tokenizer, layer=layer, extraction=DATASET_SPECS[cfg.dataset].extraction, paired=cfg.paired,
            outlier_pos_acts=outlier_pos_acts, outlier_neg_acts=outlier_neg_acts,
        )

    # Paired-difference estimators need pos[i]/neg[i] to be a meaningful
    # pair -- random_pair it once if this dataset has no natural pairing
    # (Refusal/Sycophancy; Translation's FLORES-200 pairing is already
    # meaningful, left untouched).
    pos_random_paired = neg_random_paired = None
    if cfg.dataset != "translation" and any(name in PAIRED_ESTIMATORS for name in estimator_names):
        pos_random_paired, neg_random_paired = random_pair(pos_noisy, neg_noisy, seed=cfg.seed)

    clean_direction = torch.nn.functional.normalize(pos_acts.mean(dim=0) - neg_acts.mean(dim=0), dim=0)

    tau2_c = cosine_c = None
    if "tau2" in estimator_names or "cosine" in estimator_names:
        tau2_c = calibrate_tau2_c(pos_noisy, neg_noisy, seed=cfg.seed)
        cosine_c = calibrate_cosine_c(pos_noisy, neg_noisy, seed=cfg.seed)
        print(f"  calibrated c: tau2={tau2_c:.4g} cosine={cosine_c:.4g}")

    directions = {}
    for name in estimator_names:
        if name in PAIRED_ESTIMATORS and pos_random_paired is not None:
            pos_in, neg_in = pos_random_paired, neg_random_paired
        else:
            pos_in, neg_in = pos_noisy, neg_noisy

        if name == "tau2":
            from mean_diff import robust_dim
            direction = torch.nn.functional.normalize(robust_dim(pos_in, neg_in, seed=cfg.seed, c=tau2_c, score_mode="tau2")[0], dim=0)
        elif name == "cosine":
            from mean_diff import robust_dim
            from robustness.common import COSINE_LAM
            direction = torch.nn.functional.normalize(robust_dim(pos_in, neg_in, seed=cfg.seed, c=cosine_c, lam=COSINE_LAM, score_mode="cosine")[0], dim=0)
        else:
            kwargs = {"seed_mode": cfg.seed_mode, "seed_size": cfg.seed_size, "frac": cfg.frac} if name == "anchored" else {}
            direction = run_estimator(name, pos_in, neg_in, cfg.seed, **kwargs)

        a = angle_deg(direction, clean_direction)
        print(f"  {name:16s} angle_to_clean={a:6.2f}deg")
        directions[name] = direction

    return directions, clean_direction


def run_steering_nested(model, tokenizer, layer, directions, prompts, alphas, max_new_tokens, temperature, seed, is_chat_rendered=False):
    """Original nested-output steering loop (see module docstring's
    "Output" section). Returns (results, records):
      results -- PROMPT -> estimator_name -> alpha (str) -> {"generation",
        "continuation_nll"}.
      records -- flat list of SteeringRecord, for the .jsonl sidecar.

    `is_chat_rendered`: pass True iff `prompts` were produced by
    tokenizer.apply_chat_template (persona_*, when the tokenizer has a
    chat_template -- see multi_model.dataset_specs._render_persona_prompt)
    rather than plain text (every other dataset) -- otherwise
    steer_generate/continuation_nll duplicate a literal BOS/special token
    already embedded in the rendered string (see steering._tokenize_prompt's
    docstring).
    """
    steerer = build_steerer(model, layer=layer)

    results = {prompt: {name: {} for name in directions} for prompt in prompts}
    records = []
    for name, direction in directions.items():
        for alpha in alphas:
            for prompt in prompts:
                gen_ids = steer_generate(
                    steerer, tokenizer, prompt, direction, alpha,
                    max_new_tokens=max_new_tokens, temperature=temperature, seed=seed,
                    is_chat_rendered=is_chat_rendered,
                )
                text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                nll = continuation_nll(model, tokenizer, prompt, gen_ids, is_chat_rendered=is_chat_rendered)
                results[prompt][name][str(alpha)] = {"generation": text, "continuation_nll": nll}
                records.append(SteeringRecord(direction_key=name, alpha=alpha, prompt=prompt, generation=text, continuation_nll=nll))
                print(f"  [{name} alpha={alpha}] nll={nll:.3f}  prompt={prompt[:40]!r}")

    return results, records


def run_steering_flat(model, tokenizer, layer, directions, prompts, alphas, max_new_tokens, temperature, seed, is_chat_rendered=False):
    """Flat-output steering loop -- returns {estimator_name: [{"prompt":
    str, "results": [{"strength": alpha, "response": str}, ...]}, ...]},
    the schema judge_steering.py / plot/plot_*_judge_comparison.py expect
    (one list entry per prompt, matching multi_model/run_steering_sweep.py
    and the original steering_gibberish/* results' convention).

    `is_chat_rendered`: see `run_steering_nested`'s docstring."""
    steerer = build_steerer(model, layer=layer)

    out = {name: [] for name in directions}
    for name, direction in directions.items():
        for prompt in prompts:
            prompt_results = []
            for alpha in alphas:
                gen_ids = steer_generate(
                    steerer, tokenizer, prompt, direction, alpha,
                    max_new_tokens=max_new_tokens, temperature=temperature, seed=seed,
                    is_chat_rendered=is_chat_rendered,
                )
                text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                prompt_results.append({"strength": alpha, "response": text})
                print(f"  [{name} alpha={alpha}] prompt={prompt[:40]!r}")
            out[name].append({"prompt": prompt, "results": prompt_results})

    return out


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig):
    estimator_names = _validate(cfg)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    factory, model, tokenizer, layer, pos_acts, neg_acts = _load_pool(cfg)
    n_pos, n_neg = pos_acts.shape[0], neg_acts.shape[0]
    model_name = cfg.model_name or DEFAULT_MODEL_BY_DATASET[cfg.dataset]
    print(f"[{cfg.dataset}/{cfg.noise_type}] model={model_name} layer={layer} {n_pos} pos / {n_neg} neg examples, estimators={estimator_names}")

    directions, clean_direction = compute_directions(cfg, estimator_names, factory, model, tokenizer, layer, pos_acts, neg_acts)

    # Always include an oracle_clean baseline alongside the requested
    # estimators (unless this run already IS the clean baseline), so flat-
    # format output plugs straight into judge_steering.py/plot scripts
    # that expect all 6 steering_gibberish/*/<method>.json files including
    # oracle_clean.json.
    if cfg.output_format == "flat" and cfg.noise_type != "none":
        directions["__oracle_clean__"] = clean_direction

    # `layer` above is where activations were COLLECTED (where the
    # direction's signal lives). `steer_layer` is where generation is
    # STEERED, independently overridable via cfg.steer_layer (alpha may
    # need retuning if these differ -- CLAUDE.md's alpha-scale gotcha).
    steer_layer = cfg.steer_layer if cfg.steer_layer is not None else layer
    if steer_layer != layer:
        print(f"steering at layer={steer_layer} (direction computed from layer={layer} activations)")

    spec = DATASET_SPECS[cfg.dataset]
    prompts = spec.make_prompts(factory, cfg.prompts_n, tokenizer=tokenizer)
    print(f"steering {len(prompts)} prompts, alphas={list(cfg.alphas)}...")
    # Persona's make_prompts chat-renders via apply_chat_template whenever
    # the tokenizer has one; every other dataset's prompts are always
    # plain text -- steer_generate/continuation_nll must know which, or
    # they duplicate a literal BOS/special token already embedded in an
    # already-rendered string (see steering._tokenize_prompt's docstring).
    is_chat_rendered = cfg.dataset.startswith("persona_") and getattr(tokenizer, "chat_template", None) is not None

    if cfg.output_format == "nested":
        out_path = cfg.out or os.path.join(RESULTS_DIR, f"steering_{cfg.dataset}_{cfg.noise_type}.json")
        results, records = run_steering_nested(
            model, tokenizer, steer_layer, directions, prompts,
            alphas=list(cfg.alphas), max_new_tokens=cfg.max_new_tokens, temperature=cfg.temperature, seed=cfg.seed,
            is_chat_rendered=is_chat_rendered,
        )
        with open(out_path, "w") as f:
            json.dump({
                "dataset": cfg.dataset, "noise_type": cfg.noise_type, "frac": cfg.frac,
                "estimators": estimator_names, "alphas": list(cfg.alphas),
                "activation_layer": layer, "steer_layer": steer_layer,
                "paired": cfg.paired, "extraction": spec.extraction,
                "seed_mode": cfg.seed_mode, "seed_size": cfg.seed_size,
                "prompts": results,
            }, f, indent=2, ensure_ascii=False)
        print("saved ->", out_path)

        out_jsonl = os.path.splitext(out_path)[0] + ".jsonl"
        with open(out_jsonl, "w") as f:
            for r in records:
                f.write(json.dumps(vars(r), ensure_ascii=False) + "\n")
        print(f"saved {len(records)} flat records -> {out_jsonl}")
        return

    # output_format == "flat"
    out_dir = cfg.out or os.path.join(RESULTS_DIR, "steering_test", model_name.replace("/", "_"), f"{cfg.dataset}_{cfg.noise_type}")
    os.makedirs(out_dir, exist_ok=True)

    per_method = run_steering_flat(
        model, tokenizer, steer_layer, directions, prompts,
        alphas=list(cfg.alphas), max_new_tokens=cfg.max_new_tokens, temperature=cfg.temperature, seed=cfg.seed,
        is_chat_rendered=is_chat_rendered,
    )
    angles = {name: angle_deg(d, clean_direction) for name, d in directions.items()}

    for name, prompt_entries in per_method.items():
        out_name = "oracle_clean" if name == "__oracle_clean__" else ESTIMATOR_OUTPUT_NAME.get(name, name)
        out_path = os.path.join(out_dir, f"{out_name}.json")
        with open(out_path, "w") as f:
            json.dump(prompt_entries, f, indent=2, ensure_ascii=False)
        print(f"saved -> {out_path}")

    meta = {
        "dataset": cfg.dataset,
        "model": model_name,
        "layer": layer,
        "steer_layer": steer_layer,
        "pooling": spec.extraction,
        "noise_type": cfg.noise_type,
        "noise_frac": cfg.frac,
        "seed": cfg.seed,
        "direction_sign_note": spec.direction_sign_note,
        "strengths": list(cfg.alphas),
        "max_new_tokens": cfg.max_new_tokens,
        "decoding": "greedy" if cfg.temperature == 0.0 else f"sampling(temperature={cfg.temperature})",
        "steering": "pyvene AdditionIntervention on block_output, generated tokens only (steering.py)",
        "angle_to_oracle_clean_deg": {
            ("oracle_clean" if k == "__oracle_clean__" else ESTIMATOR_OUTPUT_NAME.get(k, k)): v
            for k, v in angles.items()
        },
    }
    meta_path = os.path.join(out_dir, "meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"saved -> {meta_path}")


if __name__ == "__main__":
    main()
