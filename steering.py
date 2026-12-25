import os
import json
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import pyvene as pv
from transformers import PreTrainedModel, PreTrainedTokenizerBase


def _tokenize_prompt(tokenizer: PreTrainedTokenizerBase, prompt: str, is_chat_rendered: bool = False):
    """Tokenizes `prompt`.

    `is_chat_rendered=True` means `prompt` was already produced by THIS
    tokenizer's own `apply_chat_template` (steering_prob_metrics.py's
    render_explanation_prompt / multi_model.dataset_specs._render_persona_
    prompt, when a chat_template is available) and so already contains its
    model's special tokens as literal text (e.g. Llama-3.1's
    "<|begin_of_text|>", Gemma-2's "<bos>") -- tokenizing it again with the
    default `add_special_tokens=True` duplicates that token. Verified
    empirically: Llama-3.1-8B-Instruct's resulting sequence starts
    ['<|begin_of_text|>', '<|begin_of_text|>', '<|start_header_id|>', ...],
    Gemma-2 duplicates '<bos>' the same way -- shifting every position
    index by one and feeding the model a prompt shape it never saw in
    training. `is_chat_rendered=False` (the default) is for plain,
    un-rendered text -- every other prompt in this repo (refusal/
    sycophancy/translation's make_prompts, and persona/explanation's own
    plain-text fallback for tokenizers with no chat_template), which still
    needs `add_special_tokens=True` to get its BOS/equivalent at all, even
    on a model whose tokenizer HAS a chat_template (e.g. refusal run on
    Llama-3.1-8B-Instruct with its own un-rendered prompt convention) --
    so the dispatch must be keyed on whether THIS STRING was rendered, not
    on whether the tokenizer merely has a chat_template available.

    Qwen's chat template has no literal BOS string, so passing
    `is_chat_rendered=True` for a Qwen prompt is a safe no-op (no token to
    duplicate) even though it isn't strictly necessary there.
    """
    return tokenizer(prompt, return_tensors="pt", add_special_tokens=not is_chat_rendered)

# --- Steering-vector comparison via actual generation ------------------------
#
# Ported from the sibling dim_angle_analysis repo's steering_eval.py. Compares
# DiM-variant directions (e.g. plain DiM vs. `robust_dim`'s reweighted mu, see
# mean_diff.py) by steering generation with each of them, rather than just
# comparing angles/alignment.
#
# Adds `alpha * normalize(direction)` to the residual-stream output of one
# decoder layer for every generated token (via pyvene's AdditionIntervention
# on block_output), and generates continuations for a list of prompts at each
# (direction, alpha) combination. Also reports the per-token mean
# negative-log-likelihood of each generated continuation under the
# *unsteered* model, as a cheap fluency/coherence proxy -- rising NLL as
# |alpha| grows is the usual steering-strength-vs-coherence tradeoff.
#
# This does not score the *target behavior* (e.g. sycophancy rate)
# automatically -- that requires a dataset-specific judge/keyword rule.
# Output is one record per (direction, alpha, prompt) with its generation and
# NLL, meant for a human to read through, or to feed a judge later.


def build_steerer(model: PreTrainedModel, layer: int, component: str = "block_output") -> pv.IntervenableModel:
    """Wrap `model` so that generation can be steered at `layer` via additive
    activation steering (see module docstring)."""
    config = pv.IntervenableConfig(
        representations=[
            pv.RepresentationConfig(
                layer=layer,
                component=component,
                intervention_type=pv.AdditionIntervention,
            )
        ]
    )
    return pv.IntervenableModel(config, model)


def build_multilayer_steerer(model: PreTrainedModel, layers: List[int], component: str = "block_output") -> pv.IntervenableModel:
    """Like `build_steerer`, but intervenes at MULTIPLE layers simultaneously
    -- needed for ger_steer.py's GER-steer, which (unlike every other
    direction estimator in mean_diff.py) steers a top-k SET of layers at
    once with a different direction per layer, not one direction at one
    layer. pyvene's IntervenableConfig natively supports a list of
    RepresentationConfig entries; this just builds one per requested
    layer."""
    config = pv.IntervenableConfig(
        representations=[
            pv.RepresentationConfig(layer=l, component=component, intervention_type=pv.AdditionIntervention)
            for l in layers
        ]
    )
    return pv.IntervenableModel(config, model)


def _layer_from_sorted_key(key: str) -> int:
    """pyvene's auto-generated intervention keys are named
    "layer_<N>_comp_<component>_unit_...", e.g.
    "layer_10_comp_block_output_unit_pos_nunit_1#0" -- this parses the
    layer index back out, so a {layer: direction} dict can be mapped onto
    `steerer.sorted_keys` by layer number rather than relying on list
    order matching construction order (confirmed empirically to match,
    but parsing the key is more robust to any future pyvene internals
    change)."""
    assert key.startswith("layer_"), key
    return int(key.split("_")[1])


def multilayer_source_representations(
    steerer: pv.IntervenableModel, directions_by_layer: Dict[int, torch.Tensor], alpha: float,
) -> Dict[str, torch.Tensor]:
    """Builds the `source_representations` dict `steerer(...)`/
    `steerer.generate(...)` expect, for a multi-layer steerer (see
    `build_multilayer_steerer`): `alpha * directions_by_layer[layer]` at
    each of the steerer's intervention keys, keyed by the layer each key
    was built for (see `_layer_from_sorted_key`). Every layer the steerer
    was built with MUST have an entry in `directions_by_layer` -- pass a
    zero vector (not alpha=0 for that layer alone) for any layer that
    should get no push, since `alpha` here is a single scalar shared
    across every layer (matching GER-steer's single per-call alpha
    sweep -- see ger_steer.py's module docstring on gamma already baking
    in relative per-layer strength, so the sweep's alpha is a uniform
    multiplier on top of that, not an independent per-layer knob)."""
    model = steerer.model
    out = {}
    for key in steerer.sorted_keys:
        layer = _layer_from_sorted_key(key)
        direction = directions_by_layer[layer]
        out[key] = (alpha * direction).to(model.dtype).to(model.device)
    return out


@torch.no_grad()
def steer_generate(
    steerer: pv.IntervenableModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    direction: Optional[torch.Tensor],
    alpha: float,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    seed: int = 42,
    source_representations_override: Optional[Dict[str, torch.Tensor]] = None,
    is_chat_rendered: bool = False,
) -> torch.Tensor:
    """Generate a continuation for `prompt`, adding `alpha * direction` to
    every generated token's residual stream at the steerer's layer.

    `direction` should be unit-norm (not renormalized here); pass `None` or
    `alpha=0.0` for an unsteered generation. Returns the generated token ids
    (prompt excluded).

    `source_representations_override`: if given, used VERBATIM as the
    `source_representations` dict instead of building one from `direction`
    -- for a multi-layer steerer (build_multilayer_steerer), where a
    single `direction` tensor can't express "a different vector per
    layer"; the caller (e.g. steering_prob_metrics.py's explanation_ppl,
    for GER-steer -- see ger_steer.py) builds this via
    steering.multilayer_source_representations instead. `direction`/
    `alpha` are ignored when this is given (except alpha==0.0, which
    still takes the unsteered-generate path -- a multi-layer caller
    should just pass alpha=0.0 directly rather than an override for the
    baseline case).

    `is_chat_rendered`: pass True iff `prompt` was already produced by this
    tokenizer's own `apply_chat_template` (e.g. explanation_ppl's
    render_explanation_prompt output) -- see `_tokenize_prompt`'s docstring
    for why that avoids a duplicated BOS/special token on Llama-3.1/Gemma-2.
    """
    torch.manual_seed(seed)
    model = steerer.model
    inputs = _tokenize_prompt(tokenizer, prompt, is_chat_rendered=is_chat_rendered).to(model.device)

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        pad_token_id=tokenizer.pad_token_id,
    )
    if temperature > 0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.95

    if alpha == 0.0 or (direction is None and source_representations_override is None):
        out = model.generate(**inputs, **gen_kwargs)
    else:
        if source_representations_override is not None:
            source_repr = source_representations_override
        else:
            intervention_key = steerer.sorted_keys[0]
            source_repr = {intervention_key: (alpha * direction).to(model.dtype).to(model.device)}
        _, out = steerer.generate(
            base=inputs,
            source_representations=source_repr,
            intervene_on_prompt=False,
            **gen_kwargs,
        )
        out = out[0] if isinstance(out, list) else out

    return out[0, inputs["input_ids"].shape[1]:]


@torch.no_grad()
def continuation_nll(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    gen_ids: torch.Tensor,
    is_chat_rendered: bool = False,
) -> float:
    """Mean per-token NLL of an already-generated continuation, scored under
    the plain (unsteered) model -- a proxy for how much the steered
    generation still looks like plausible unsteered text.

    `is_chat_rendered`: see `steer_generate`'s docstring -- MUST match
    whatever was passed there for the same `prompt`, or `prompt_ids.shape`
    (and therefore `n_prompt`, and therefore which logits/targets this
    scores NLL on) silently disagrees with what was actually generated
    against.
    """
    if gen_ids.shape[0] == 0:
        return float("nan")

    prompt_ids = _tokenize_prompt(tokenizer, prompt, is_chat_rendered=is_chat_rendered).input_ids.to(model.device)
    full_ids = torch.cat([prompt_ids, gen_ids.unsqueeze(0).to(model.device)], dim=1)
    logits = model(full_ids).logits

    n_prompt = prompt_ids.shape[1]
    n_gen = gen_ids.shape[0]
    shift_logits = logits[0, n_prompt - 1:n_prompt - 1 + n_gen, :]
    targets = full_ids[0, n_prompt:n_prompt + n_gen]
    log_probs = torch.log_softmax(shift_logits.float(), dim=-1)
    return -log_probs[torch.arange(n_gen), targets].mean().item()


@dataclass
class SteeringRecord:
    direction_key: str
    alpha: float
    prompt: str
    generation: str
    continuation_nll: float


def compare_steering_vectors(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    directions: Dict[str, torch.Tensor],
    layer: int,
    prompts: List[str],
    alphas: List[float],
    component: str = "block_output",
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    seed: int = 42,
    out_jsonl: Optional[str] = None,
) -> List[SteeringRecord]:
    """Steer generation with every (direction, alpha) combination over
    `prompts` and compare the results (see module docstring).

    `directions` maps a label (e.g. "mu", "plain_mu") to a unit-norm
    direction vector, typically the output of `mean_diff.compute_mean_diff` /
    `compute_robust_mean_diff` (normalize before passing in, since those
    functions don't normalize their output).

    If `out_jsonl` is given, records are also streamed there as they're
    produced (one JSON object per line), so a long sweep can be monitored or
    resumed from partial output.
    """
    model.eval()
    steerer = build_steerer(model, layer=layer, component=component)

    out_f = None
    if out_jsonl is not None:
        os.makedirs(os.path.dirname(out_jsonl) or ".", exist_ok=True)
        out_f = open(out_jsonl, "w")

    records = []
    try:
        for key, direction in directions.items():
            for alpha in alphas:
                for prompt in prompts:
                    gen_ids = steer_generate(
                        steerer, tokenizer, prompt, direction, alpha,
                        max_new_tokens=max_new_tokens, temperature=temperature, seed=seed,
                    )
                    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                    nll = continuation_nll(model, tokenizer, prompt, gen_ids)

                    record = SteeringRecord(
                        direction_key=key, alpha=alpha, prompt=prompt,
                        generation=text, continuation_nll=nll,
                    )
                    records.append(record)

                    if out_f is not None:
                        out_f.write(json.dumps(vars(record)) + "\n")
                        out_f.flush()
    finally:
        if out_f is not None:
            out_f.close()

    return records
