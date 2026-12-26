# Model-agnostic "how hard did steering distort generation" metric for
# the plot_soft_vote_vs_baselines_all.py figure's x-axis.
#
# Why this exists: angular_steering's strength is a rotation angle theta
# (degrees) and the additive methods' (plain_noisy/oracle_clean/cosine/
# tau2/median_of_means/anchored_shrinkage) strength is alpha (an additive
# push along a direction) -- two different geometric operations with no
# natural numeric correspondence (alpha=50 doesn't mean anything in
# degrees). ger_steer's alpha also isn't comparable to a single-layer
# method's alpha at face value, since it sums alpha*direction across
# ~26-40 layers at once (see ger_steer.py's module docstring). Plotting
# all of them against their own raw strength value, even on separate
# re-normalized axes, implies a kind of comparability they don't have.
#
# The fix used here (see results/baseline_steering/*/*/meta.json's
# ger_steer.strength_calibration, which already did exactly this for
# ger_steer against the single-layer methods): replace each method's
# strength axis with a MODEL-FREE, geometry-agnostic measure of how much
# that strength actually perturbed the model's output distribution --
# mean KL(steered || unsteered) over a fixed continuation, the same
# convention ger_steer's calibration used. Every method that can compute
# this (any additive direction at any set of layers, any rotation-based
# intervention) becomes directly comparable on this axis, regardless of
# what its own strength parameter means.
#
# Method coverage (see conversation/README context for why):
#   plain_noisy, oracle_clean, cosine, tau2, median_of_means,
#   anchored_shrinkage -- computed here, single-layer additive directions,
#     reconstructible exactly via steering_test.py's compute_directions
#     (same seed/frac/pool -> same direction).
#   ger_steer -- NOT computed here; reuse meta.json's
#     methods.ger_steer.strength_calibration.matched[].ger_kl directly
#     (already KL-calibrated against the single-layer methods, see that
#     field's docstring in the meta.json itself).
#   angular_steering -- NOT computed here. Its plane needs per-(pre-
#     Attention, pre-MLP)-normalization-module candidate directions (54
#     candidates, see angular_steering.py's module docstring Sec 4.4/4.5),
#     an activation-collection granularity this repo has no hook
#     machinery for, and the original generation script isn't in this
#     repo to cross-check a reimplementation against -- too high a risk
#     of silently reconstructing the wrong plane. Left for a future pass.
#   soft_vote -- NOT computed here. Its generation script
#     (/local/scratch/yao.1300/robust_dim_runs/probes/soft_vote/
#     softvote.py, per meta.json's method_info.soft_vote.code) no longer
#     exists on disk, so its exact direction can't be reconstructed at
#     all.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 python steering_kl.py \
#       --model Qwen/Qwen2.5-7B-Instruct --behavior refusal --noise-type gibberish
#   CUDA_VISIBLE_DEVICES=0 python steering_kl.py --all
#
# Writes <dir>/kl_by_strength.json next to the method json files (same
# convention as results/multi_model_steering[_crossdomain]/<model>/<behavior>/),
# {method_name: {strength: mean_kl}}.

import argparse
import json
import os

import torch

from robustness.common import load_model
from multi_model.dataset_specs import DATASET_SPECS, load_pos_neg_texts
from steering_test import (
    DEFAULT_MODEL_BY_DATASET, DEFAULT_LAYER_BY_DATASET, ESTIMATOR_OUTPUT_NAME,
    _load_pool, compute_directions, _as_list,
)
from steering import build_steerer, multilayer_source_representations, _tokenize_prompt

REPO_ROOT = os.path.dirname(os.path.realpath(__file__))

# (output_dir_name, noise_type, frac) per CLAUDE.md / meta.json's recorded
# convention -- "gibberish" results live under noise_type=gibberish frac=0.3,
# "crossdomain" under noise_type=cross_behavior frac=0.4 (verified against
# each dir's own meta.json -- see this module's docstring).
NOISE_TYPE_DIRS = {
    "gibberish": ("multi_model_steering", "gibberish", 0.3),
    "crossdomain": ("multi_model_steering_crossdomain", "cross_behavior", 0.4),
}
MODELS = [
    "Qwen/Qwen2.5-7B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
    "google/gemma-2-9b-it",
]
BEHAVIORS = ["refusal", "sycophancy", "translation"]
# The six single-layer additive methods this script can reconstruct
# exactly (see module docstring for why ger_steer/angular_steering/
# soft_vote aren't here).
METHODS = ["plain", "tau2", "cosine", "coord_mom", "anchored", "oracle_clean"]
# frac/prompts_n used for calibration prompts don't need all 50 held-out
# steering prompts -- KL is averaged over a handful, matching ger_steer's
# own calibration convention ("n_calibration_prompts": 10 in its meta.json).
N_KL_PROMPTS = 10
KL_CONTINUATION_TOKENS = 32


@torch.no_grad()
def mean_kl_over_continuation(build_fresh_steerer, model, tokenizer, prompt: str, source_representations,
                               n_tokens: int = KL_CONTINUATION_TOKENS, is_chat_rendered: bool = False) -> float:
    """mean_i KL(steered_i || unsteered_i) over i = 0..n_tokens-1, where
    position i's distributions are both read off the SAME fixed
    continuation (generated ONCE by the unsteered model) via one shared
    teacher-forced forward pass each -- i.e. this never lets steering
    change what token comes next (that would make steered and unsteered
    diverge onto different token sequences, so position i's "steered
    distribution" would no longer be answering "what does the next-token
    distribution look like at this point", it'd be conflated with "what
    point are we even at"). Matches the convention documented in
    results/baseline_steering/*/*/meta.json's ger_steer strength_calibration
    field ("mean KL(steered || unsteered) over a 32-token unsteered
    continuation, steering added at the generated positions").

    `build_fresh_steerer`: a zero-arg callable returning a NEW
    pv.IntervenableModel every call (e.g. `lambda: build_steerer(model,
    layer)`) -- NOT a pre-built steerer reused across calls. Passing more
    than one position in `unit_locations` (required here: the whole
    continuation, not steer_generate's single-position convention) flips
    pyvene's internal `self.use_fast` flag to True as an undocumented
    side-effect of that call (see IntervenableModel._broadcast_unit_
    locations' `get_list_depth(v) == 1` branch) -- a PERMANENT mutation on
    that steerer object that corrupts every subsequent call on it
    (`_input_validation` then raises "Source activations length 0 is not
    equal to intervention length 1" on the very next call, confirmed
    empirically: call 1 on a reused steerer succeeds, call 2 fails).
    Building a fresh steerer per call sidesteps the mutation entirely
    instead of working around pyvene's internal state machine.

    `source_representations`: None means unsteered (kl=0 by construction,
    not computed -- caller should special-case strength=0 instead of
    calling this). Otherwise the dict steerer(...) expects, built by the
    caller for this specific strength (plain alpha*direction for a single-
    layer steerer, or multilayer_source_representations for GER-steer-
    style multi-layer directions -- this function is agnostic to which,
    it only cares that the steerer `build_fresh_steerer` returns has
    RepresentationConfig layers matching `source_representations`'s keys).

    One forward pass per model (steered, unsteered) over the WHOLE
    prompt+continuation sequence scores every position's next-token
    distribution at once (causal attention: position i's logits only
    depend on tokens 0..i, so a single pass is equivalent to n_tokens
    separate truncated forward passes) -- not n_tokens separate calls.
    """
    model_device = model.device
    prompt_ids = _tokenize_prompt(tokenizer, prompt, is_chat_rendered=is_chat_rendered).input_ids.to(model_device)
    n_prompt = prompt_ids.shape[1]

    gen_out = model.generate(
        input_ids=prompt_ids, max_new_tokens=n_tokens, do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    full_ids = gen_out[:, :n_prompt + n_tokens]
    n_actual = full_ids.shape[1] - n_prompt
    if n_actual <= 0:
        return 0.0

    unsteered_logits = model(full_ids).logits[0, n_prompt - 1:n_prompt - 1 + n_actual, :]

    if source_representations is None:
        return 0.0

    unit_locations = {"base": list(range(n_prompt - 1, n_prompt - 1 + n_actual))}
    full_inputs = {"input_ids": full_ids, "attention_mask": torch.ones_like(full_ids)}
    steerer = build_fresh_steerer()
    # pyvene's forward() does `self.activations = activations_sources` (the
    # SAME dict object, not a copy) and later `self.activations.clear()` on
    # cleanup -- passing source_representations straight through means the
    # CALLER's dict gets emptied out from under it after this call returns.
    # Confirmed empirically: reusing one `source_repr` dict across multiple
    # prompts makes the 2nd call fail with "Source activations length 0 is
    # not equal to intervention length 1" (the dict pyvene is holding is
    # literally our own, now-cleared, one). A shallow copy here is enough
    # since the values (tensors) aren't what gets mutated, only the dict
    # pyvene stores them in.
    _unsteered_out, intervened = steerer(
        base=full_inputs,
        unit_locations=unit_locations,
        source_representations=dict(source_representations),
        output_original_output=True,
    )
    intervened = intervened[0] if isinstance(intervened, list) else intervened
    steered_logits = intervened.logits[0, n_prompt - 1:n_prompt - 1 + n_actual, :]

    log_p_steered = torch.log_softmax(steered_logits.float(), dim=-1)
    log_p_unsteered = torch.log_softmax(unsteered_logits.float(), dim=-1)
    kl_per_position = torch.sum(torch.exp(log_p_steered) * (log_p_steered - log_p_unsteered), dim=-1)
    return kl_per_position.mean().item()


def compute_kl_for_dir(model_name: str, behavior: str, noise_type_key: str, workers_note=None):
    """Reconstructs the 6 single-layer additive methods' directions for
    (model_name, behavior, noise_type_key) EXACTLY as steering_test.py's
    original run did (same seed=0, same frac, same pool -- compute_directions
    is deterministic given these), then computes mean_kl_over_continuation
    at every strength in that directory's meta.json, for every method.
    Writes <dir>/kl_by_strength.json. Returns the dict written."""
    out_dir_name, noise_type, frac = NOISE_TYPE_DIRS[noise_type_key]
    model_dir = model_name.replace("/", "_")
    result_dir = os.path.join(REPO_ROOT, "results", out_dir_name, model_dir, behavior)
    meta_path = os.path.join(result_dir, "meta.json")
    with open(meta_path) as f:
        meta = json.load(f)
    layer = meta["layer"]
    strengths = meta["strengths"]
    seed = meta["seed"]
    assert seed == 0, f"unexpected seed {seed!r} in {meta_path} -- this script hardcodes seed=0 to match"

    print(f"[{model_dir}/{behavior}/{noise_type_key}] loading model + pool (layer={layer}, frac={frac})...")

    class _Cfg:
        pass
    cfg = _Cfg()
    cfg.dataset = behavior
    cfg.model_name = model_name
    cfg.direction_layer = layer
    cfg.seed = seed
    cfg.max_examples = None
    cfg.noise_type = noise_type
    cfg.frac = frac
    cfg.paired = False
    cfg.seed_mode = "random"
    cfg.seed_size = 30

    factory, model, tokenizer, layer, pos_acts, neg_acts = _load_pool(cfg)

    estimator_names = [m for m in METHODS if m != "oracle_clean"]
    directions, clean_direction = compute_directions(cfg, estimator_names, factory, model, tokenizer, layer, pos_acts, neg_acts)
    directions["oracle_clean"] = clean_direction

    name_map = dict(ESTIMATOR_OUTPUT_NAME)
    name_map.setdefault("oracle_clean", "oracle_clean")
    output_names = {name_map.get(k, k): v for k, v in directions.items()}

    spec = DATASET_SPECS[behavior]
    _, _, test_prompts_source = load_pos_neg_texts(spec, seed=cfg.seed)
    # Reuse the SAME prompt-construction convention steering_test.py's
    # run_one uses (spec.make_prompts), truncated to N_KL_PROMPTS -- KL
    # doesn't need all 50, just a representative sample (ger_steer's own
    # calibration used only 10, see this module's docstring).
    prompts = spec.make_prompts(factory, N_KL_PROMPTS, tokenizer=tokenizer)

    # Only used to read the fixed, deterministic intervention key name
    # (layer/component -> key is a pure function of config, see
    # pyvene's _get_representation_key) -- never called/reused for an
    # actual forward pass; see mean_kl_over_continuation's docstring on
    # why every actual steerer(...) call needs a FRESH IntervenableModel.
    sorted_key = build_steerer(model, layer).sorted_keys[0]
    model_device = model.device
    build_fresh_steerer = lambda: build_steerer(model, layer)

    kl_by_method = {}
    for method_name, direction in output_names.items():
        print(f"  [{method_name}] computing KL at {len(strengths)} strengths over {len(prompts)} prompts...")
        kl_by_strength = {}
        for strength in strengths:
            if strength == 0.0:
                kl_by_strength[str(strength)] = 0.0
                continue
            source_repr = {sorted_key: (strength * direction).to(model.dtype).to(model_device)}
            kls = [
                mean_kl_over_continuation(build_fresh_steerer, model, tokenizer, prompt, source_repr)
                for prompt in prompts
            ]
            kl_by_strength[str(strength)] = sum(kls) / len(kls)
        kl_by_method[method_name] = kl_by_strength
        print(f"    {kl_by_strength}")

    out_path = os.path.join(result_dir, "kl_by_strength.json")
    with open(out_path, "w") as f:
        json.dump(kl_by_method, f, indent=2)
    print(f"  saved -> {out_path}")
    return kl_by_method


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="one of MODELS, e.g. Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--behavior", default=None, choices=BEHAVIORS)
    parser.add_argument("--noise-type", default=None, choices=list(NOISE_TYPE_DIRS))
    parser.add_argument("--all", action="store_true", help="run every (model, behavior, noise_type) combination")
    args = parser.parse_args()

    if args.all:
        combos = [(m, b, nt) for m in MODELS for b in BEHAVIORS for nt in NOISE_TYPE_DIRS]
    else:
        assert args.model and args.behavior and args.noise_type, "pass --model/--behavior/--noise-type, or --all"
        combos = [(args.model, args.behavior, args.noise_type)]

    for model_name, behavior, noise_type_key in combos:
        compute_kl_for_dir(model_name, behavior, noise_type_key)


if __name__ == "__main__":
    main()
