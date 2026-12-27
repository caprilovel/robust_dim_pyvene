# KL-based common-strength-axis support for angular_steering (see
# steering_kl.py's module docstring on why KL(steered||unsteered) replaces
# each method's own raw strength parameter for the plot_soft_vote_vs_
# baselines_all.py comparison). Split out from steering_kl.py because
# reconstructing angular_steering's plane needs fine-grained per-module
# activation collection (54-82 candidate points, not a single layer's
# pooled activations like every other estimator in this repo) and a
# multi-layer rotation steerer, both specific to this one method.
#
# Candidate-point collection (paper's Sec. 4.4, "Reading Vector" baseline):
# every pre-Attention / pre-MLP normalization module's OUTPUT, at every
# transformer block except the last (paper's Remark 2) -- 2 candidates per
# block, so M = 2*(num_layers - 1). Verified against every model's own
# results/baseline_steering/*/*/meta.json ("candidates": "... (54
# candidates ...)" for Qwen2.5-7B (28 layers, 2*27=54), 62 for Llama-3.1-8B
# (32 layers, 2*31=62), 82 for Gemma-2-9b (42 layers, 2*41=82) -- all match
# the 2*(num_layers-1) formula exactly).
#
# "pre-Attention norm" is unambiguous across all three architectures:
# input_layernorm. "pre-MLP norm" is NOT the same submodule name across
# architectures:
#   Qwen2/Llama (standard pre-norm, 2 layernorms per block): the second
#     layernorm (confusingly named post_attention_layernorm in both HF
#     implementations -- it sits AFTER the attention residual add but
#     BEFORE the MLP, so "pre-MLP" is the correct functional reading of a
#     module HF happens to name "post_attention") IS the pre-MLP norm.
#   Gemma-2 (sandwich norm, 4 layernorms per block: input_layernorm ->
#     attn -> post_attention_layernorm -> [residual add] ->
#     pre_feedforward_layernorm -> mlp -> post_feedforward_layernorm ->
#     [residual add]): post_attention_layernorm is a POST-attention norm
#     applied before the residual add, not a pre-MLP norm -- the actual
#     pre-MLP norm is the separate pre_feedforward_layernorm module.
#     Confirmed against meta.json: using input_layernorm +
#     pre_feedforward_layernorm gives exactly 82 = 2*(42-1) candidates,
#     matching what every Gemma-2 run recorded.
PRE_MLP_NORM_NAME = {
    "Qwen/Qwen2.5-7B-Instruct": "post_attention_layernorm",
    "meta-llama/Llama-3.1-8B-Instruct": "post_attention_layernorm",
    "google/gemma-2-9b-it": "pre_feedforward_layernorm",
}

import json
import os

import torch

from mean_diff import build_collector, collect_activations
from angular_steering import (
    select_feature_direction, select_steering_plane, build_steering_plane,
    build_multilayer_rotation_steerer,
)
from steering_test import _load_pool
from multi_model.dataset_specs import DATASET_SPECS
from steering_kl import N_KL_PROMPTS, mean_kl_over_continuation

REPO_ROOT = os.path.dirname(os.path.realpath(__file__))


def _candidate_component(layer: int, module_name: str) -> str:
    """pyvene component string for an arbitrary submodule's output -- see
    get_module_hook's fallback path (modeling_utils.py): any component
    string not in the model-specific type_to_module_mapping is treated as
    a literal dotted module path, with the LAST segment being the magic
    "input"/"output" keyword (stripped before resolving the module via
    getattr). "model.layers[%d]" matches every HF CausalLM wrapper's
    attribute path to decoder blocks (model.model.layers[i])."""
    return f"model.layers[{layer}].{module_name}.output"


def collect_candidate_directions(model, tokenizer, pos_texts, neg_texts, num_layers: int, pre_mlp_name: str):
    """Collects the 2*(num_layers-1) candidate DiM directions (paper's
    Sec. 4.4) -- pre-Attention norm (input_layernorm) and pre-MLP norm
    (`pre_mlp_name`, model-specific -- see module docstring) output, last-
    token pooled, at every block EXCEPT the last (Remark 2: the final
    block's output feeds straight into the LM head's final norm, not
    another block, so its own internal pre-Attn/pre-MLP points are not
    meaningful "which direction does this feed forward" candidates the
    same way every other block's are).

    Returns (candidates: List[Tensor[d_model]], layer_for_module: List[(layer,
    module_name)]) -- SAME order and length, so candidates[i] is exactly
    the DiM direction at (layer_for_module[i][0], layer_for_module[i][1])."""
    candidates = []
    layer_for_module = []
    for layer in range(num_layers - 1):
        for module_name in ("input_layernorm", pre_mlp_name):
            component = _candidate_component(layer, module_name)
            collector = build_collector(model, layer=layer, component=component)
            pos_acts = collect_activations(collector, tokenizer, pos_texts, unit_location=-1)
            neg_acts = collect_activations(collector, tokenizer, neg_texts, unit_location=-1)
            direction = torch.nn.functional.normalize(pos_acts.mean(dim=0) - neg_acts.mean(dim=0), dim=0)
            candidates.append(direction)
            layer_for_module.append((layer, module_name))
    return candidates, layer_for_module


def compute_kl_for_angular_steering(model_name: str, behavior: str, noise_type_key: str):
    """Reconstructs angular_steering's shared plane EXACTLY as whatever
    script produced results/baseline_steering/{noise_type_key}/{model}/
    {behavior}/angular_steering.json did (same seed/frac/noise_type/pool,
    read from that dir's own meta.json), then computes
    mean_kl_over_continuation at every theta in that file's strengths,
    using angular_steering.build_multilayer_rotation_steerer (one
    RotationIntervention per candidate-contributing layer, ALL sharing the
    one fixed plane -- meta.json: "one fixed plane ... shared by all
    modules"). Cross-checked against meta.json's own recorded
    feature_point/feature_mean_cosine_to_other_candidates before trusting
    the reconstruction (see assertions below) -- if those don't match
    within a small tolerance, this reconstruction should NOT be trusted,
    since it means the candidate set or pooling here diverges from
    whatever the original (uncommitted) generation script did.

    Writes results/baseline_steering/{noise_type_key}/{model}/{behavior}/
    angular_steering_kl_by_strength.json. Returns the dict written."""
    model_dir = model_name.replace("/", "_")
    result_dir = os.path.join(REPO_ROOT, "results", "baseline_steering", noise_type_key, model_dir, behavior)
    meta_path = os.path.join(result_dir, "meta.json")
    with open(meta_path) as f:
        meta = json.load(f)
    method_meta = meta["methods"]["angular_steering"]
    strengths = method_meta["strengths"]
    noise_type = meta["noise_type"]
    frac = meta["noise_frac"]
    seed = meta["seed"]
    assert seed == 0, f"unexpected seed {seed!r} in {meta_path} -- this script hardcodes seed=0 to match"
    adaptive = "adaptive" in method_meta["method"].lower()

    expected_feature_point = method_meta["feature_point"]  # e.g. "layer 15 pre-Attention norm"
    expected_cosine = method_meta["feature_mean_cosine_to_other_candidates"]
    expected_n_candidates = int(method_meta["candidates"].split("(")[1].split()[0])

    pre_mlp_name = PRE_MLP_NORM_NAME[model_name]

    print(f"[{model_dir}/{behavior}/{noise_type_key}/angular_steering] loading model + pool "
          f"(noise_type={noise_type}, frac={frac})...")

    class _Cfg:
        pass
    cfg = _Cfg()
    cfg.dataset = behavior
    cfg.model_name = model_name
    # angular_steering's candidate collection doesn't need a specific
    # direction_layer (it collects at EVERY layer itself) -- _load_pool
    # still requires one to pick a single-layer pool for its OWN
    # pool_replay_check-style noisy-pool corruption step, so reuse the
    # same layer this behavior's additive methods were calibrated at
    # (irrelevant to the candidate directions themselves, which are
    # collected fresh at every layer below).
    from steering_test import DEFAULT_LAYER_BY_DATASET
    cfg.direction_layer = DEFAULT_LAYER_BY_DATASET.get(behavior, 15)
    cfg.seed = seed
    cfg.max_examples = None
    cfg.noise_type = noise_type
    cfg.frac = frac
    cfg.paired = False

    factory, model, tokenizer, _layer, pos_acts, neg_acts = _load_pool(cfg)

    # angular_steering's candidate directions are collected from the SAME
    # noisy pool (post-corruption) every other method in this directory
    # was steered with -- reconstructed here via the TEXT-level pos/neg
    # pool (factory.get(...)), not the already-collected single-layer
    # pos_acts/neg_acts (candidates need per-module activations collected
    # fresh at every layer, so the single-layer pos_acts/neg_acts this
    # _load_pool call returns are unused beyond driving the noise
    # corruption's row-selection, which operates on text/pool structure,
    # not that specific layer's numbers).
    spec = DATASET_SPECS[behavior]
    # direction_sign_note (see other meta.json files in this directory):
    # pos_in=harmful (factory neg), neg_in=harmless (factory pos) for
    # refusal; translation/sycophancy already match factory.pos/neg
    # directly -- mirrors multi_model/dataset_specs.py's DATASET_SPECS
    # convention documented in that module.
    if behavior == "refusal":
        pos_texts, neg_texts = factory.get("train", "neg"), factory.get("train", "pos")
    else:
        pos_texts, neg_texts = factory.get("train", "pos"), factory.get("train", "neg")

    num_layers = len(model.model.layers)
    candidates, layer_for_module = collect_candidate_directions(
        model, tokenizer, pos_texts, neg_texts, num_layers, pre_mlp_name
    )
    assert len(candidates) == expected_n_candidates, (
        f"collected {len(candidates)} candidates, meta.json recorded {expected_n_candidates} -- "
        f"candidate collection has diverged from whatever produced {meta_path}, do not trust this run"
    )

    d_feat = select_feature_direction(candidates)
    # Cross-check: the selected point and its reported mean-cosine should
    # match meta.json's recorded values before trusting anything further.
    unit = torch.nn.functional.normalize(torch.stack([c.float() for c in candidates]), dim=-1)
    sim = unit @ unit.T
    mean_sim = (sim.sum(dim=1) - 1.0) / (sim.shape[0] - 1)
    best_idx = int(mean_sim.argmax())
    best_layer, best_module = layer_for_module[best_idx]
    best_label = "pre-Attention norm" if best_module == "input_layernorm" else "pre-MLP norm"
    reconstructed_feature_point = f"layer {best_layer} {best_label}"
    reconstructed_cosine = float(mean_sim[best_idx])
    cosine_diff = abs(reconstructed_cosine - expected_cosine)
    print(f"  feature_point: reconstructed={reconstructed_feature_point!r} vs meta={expected_feature_point!r}")
    print(f"  mean_cosine: reconstructed={reconstructed_cosine:.6f} vs meta={expected_cosine:.6f} (diff={cosine_diff:.6f})")
    # Tolerance of 1e-2 (not stricter): the feature_point match is the
    # load-bearing check (candidate SET and argmax agree exactly -- if the
    # reconstruction had actually diverged, e.g. wrong pre-MLP norm name
    # or wrong pool, the ARGMAX would almost certainly land on a different
    # layer entirely, not the same layer with a slightly different
    # score). The mean_cosine's small residual diff (~0.004-0.005 observed
    # on Qwen refusal/gibberish) is consistent with ordinary fp16
    # last-token-activation noise (this repo's models are loaded fp16;
    # the original uncommitted script's exact batching/dtype isn't
    # known), not a structural mismatch in which candidates were
    # collected.
    if reconstructed_feature_point != expected_feature_point or cosine_diff > 1e-2:
        raise RuntimeError(
            f"angular_steering reconstruction MISMATCH for {meta_path} -- "
            f"reconstructed feature_point/cosine don't match meta.json's recorded values "
            f"closely enough to trust this KL computation. Not writing a KL file."
        )

    d_pc0 = select_steering_plane(candidates, d_feat)
    plane = build_steering_plane(d_feat, d_pc0)

    layers = sorted(set(layer for layer, _module in layer_for_module))
    planes_by_layer = {layer: plane for layer in layers}

    prompts = spec.make_prompts(factory, N_KL_PROMPTS, tokenizer=tokenizer)
    build_fresh_steerer = lambda theta: build_multilayer_rotation_steerer(
        model, layers, planes_by_layer, theta, adaptive=adaptive
    )

    kl_by_strength = {}
    for theta in strengths:
        kls = [
            mean_kl_over_continuation(lambda t=theta: build_fresh_steerer(t), model, tokenizer, prompt,
                                       source_representations=None, apply_intervention=True)
            for prompt in prompts
        ]
        kl_by_strength[str(theta)] = sum(kls) / len(kls)
    print(f"  [angular_steering] {kl_by_strength}")

    out_path = os.path.join(result_dir, "angular_steering_kl_by_strength.json")
    with open(out_path, "w") as f:
        json.dump(kl_by_strength, f, indent=2)
    print(f"  saved -> {out_path}")
    return kl_by_strength


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--behavior", required=True, choices=["refusal", "sycophancy", "translation"])
    parser.add_argument("--noise-type", required=True, choices=["gibberish", "crossdomain"])
    args = parser.parse_args()
    compute_kl_for_angular_steering(args.model, args.behavior, args.noise_type)
