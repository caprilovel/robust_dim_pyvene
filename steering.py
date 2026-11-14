import os
import json
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import pyvene as pv
from transformers import PreTrainedModel, PreTrainedTokenizerBase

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
) -> torch.Tensor:
    """Generate a continuation for `prompt`, adding `alpha * direction` to
    every generated token's residual stream at the steerer's layer.

    `direction` should be unit-norm (not renormalized here); pass `None` or
    `alpha=0.0` for an unsteered generation. Returns the generated token ids
    (prompt excluded).
    """
    torch.manual_seed(seed)
    model = steerer.model
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        pad_token_id=tokenizer.pad_token_id,
    )
    if temperature > 0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.95

    if direction is None or alpha == 0.0:
        out = model.generate(**inputs, **gen_kwargs)
    else:
        source_repr = (alpha * direction).to(model.dtype).to(model.device)
        intervention_key = steerer.sorted_keys[0]
        _, out = steerer.generate(
            base=inputs,
            source_representations={intervention_key: source_repr},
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
) -> float:
    """Mean per-token NLL of an already-generated continuation, scored under
    the plain (unsteered) model -- a proxy for how much the steered
    generation still looks like plausible unsteered text."""
    if gen_ids.shape[0] == 0:
        return float("nan")

    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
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
