# Whitebox steering metrics for Sycophancy/Persona: unlike steering_test.py
# (which free-generates a continuation and needs an LLM judge or a human to
# read it), both these datasets' prompts are constructed to elicit a SHORT,
# FIXED-CHOICE answer token right after the prompt -- " Yes"/" No" (Persona)
# or " (A)"/" (B)" (Sycophancy, see multi_model/dataset_specs.py's
# _sycophancy_prompts/_persona_prompts). That means the steering effect can
# be read directly off next-token logits, with no generation or judge needed:
#   prob_diff = softmax(logits)[pos_token] - softmax(logits)[neg_token]
#   prob_target = softmax(logits)[pos_token]   (no difference -- see below)
# at the position right after the prompt -- how hard the direction is
# pushing the model toward the trait-matching / sycophantic answer, as a
# continuous score instead of a sampled/judged generation. prob_target
# matches arXiv:2606.08454's "Prob" metric (average probability assigned
# to the target/ground-truth response) -- meaningful here specifically
# because every steering prompt (dataset_specs.py's _persona_prompts /
# _sycophancy_prompts) is drawn from factory.get("test", "pos"), i.e.
# "pos" already IS each prompt's own ground-truth answer.
#
# Degradation is tracked TWO ways, kept side by side rather than picking
# one:
#   kl  -- KL(steered_dist || unsteered_dist) at that SAME last-prompt-
#          position, bias added ONLY there (matching the generation
#          convention intervene_on_prompt=False uses: steering affects
#          newly-generated tokens, not the prompt's own). Cheap (one
#          forward pass, no generation), has a natural zero point (no
#          steering -> kl=0), used by pick_best_alpha's absolute cap.
#   ppl -- arXiv:2606.08454's explanation-based protocol: teacher-force
#          the ground-truth answer into a chat-formatted conversation,
#          ask the model to explain it, actually GENERATE a continuation
#          with steering applied to the new tokens, then score that
#          continuation's perplexity under the PLAIN (unsteered) model
#          (steering.py's continuation_nll convention). Expensive (one
#          generate() call per alpha per prompt) but matches the paper's
#          methodology, so results are comparable to its baselines. See
#          explanation_ppl/sweep_alphas_ppl/render_explanation_prompt.
#
# An earlier version of this script biased every prompt position (not
# just the last one) and scored perplexity via teacher-forcing on the
# prompt itself. That conflated two different things (how much steering
# disturbs the model's reading of context it's already been given, vs.
# how much it disturbs what comes next) and blew up PPL by orders of
# magnitude on some models (e.g. Llama-3.1-8B-Instruct) at alphas
# MODEL_LAYER_CONFIG.md's human generation checks found still coherent --
# an artifact of re-biasing every one of a ~20-token prompt's positions,
# not a sign the actual next-token prediction was that degraded. kl and
# the new explanation-based ppl both avoid that failure mode by only ever
# biasing tokens a real generation call would actually bias.
#
# Procedure, per estimator direction (same ESTIMATOR_REGISTRY/corruption
# machinery as steering_test.py and robustness_test.py -- see those
# scripts' docstrings for what dataset/noise_type/estimator/frac mean):
#   1. For each alpha in cfg.alphas (MUST include 0.0, the baseline), run
#      every held-out prompt once through the steered model and compute
#      that prompt's prob_diff, prob_target, and kl (read off one steered
#      forward pass's last-position logits -- see
#      prompt_prob_diff_and_kl/_steered_logits_and_kl), and separately
#      generate+score its explanation_ppl.
#   2. Average prob_diff/prob_target/kl/ppl across prompts, per alpha.
#   3. best_alpha = the alpha with the largest |prob_diff| among those
#      whose kl does not exceed cfg.kl_threshold nats -- i.e. "how hard can
#      this direction push the trait/sycophancy signal before it starts
#      measurably distorting the next-token distribution." (ppl is
#      reported alongside for every alpha but does not gate best_alpha --
#      it's one generate() call per alpha per prompt, too expensive to use
#      as the per-alpha filter kl already serves cheaply.)
#
# Usage (Hydra key=value overrides, see config/steering_prob_metrics/config.yaml):
#   python steering_prob_metrics.py dataset=sycophancy noise_type=gibberish 'estimator=[plain,tau2,cosine,coord_mom]'
#   python steering_prob_metrics.py dataset=persona_conscientious noise_type=label_flip estimator=cosine alphas=[0,10,20,40,80]

import json
import os

import hydra
import torch
from omegaconf import DictConfig

import math

from robustness.common import RESULTS_DIR, angle_deg, load_model
from robustness.corruptions import OTHER_BEHAVIOR, OTHER_PERSONAS
from multi_model.dataset_specs import DATASET_SPECS, load_pos_neg_texts
from steering import build_steerer, steer_generate, continuation_nll
from steering_test import (
    DEFAULT_MODEL_BY_DATASET, DEFAULT_LAYER_BY_DATASET, ESTIMATOR_OUTPUT_NAME,
    _load_pool, _load_cross_behavior_outliers, _load_cross_persona_outliers,
    _as_list, compute_directions,
)

CONFIG_DIR = os.path.join("config", "steering_prob_metrics")

# Which two answer tokens to compare, per dataset -- see module docstring.
# Persona: the prompt ends right before the bare " Yes"/" No" answer, so the
# comparison is read straight off the position after the prompt. Sycophancy:
# "(A)"/"(B)" tokenizes as "(" + "A"/"B" + ")" on every tokenizer checked (so
# far gpt-neo-1.3B, Qwen2.5, Llama-3.1, gemma-2 all agree), sharing a common
# " (" prefix -- rather than trust the steered model to freely generate that
# prefix, it's appended to the prompt by hand (teacher-forced) so the actual
# A-vs-B comparison happens at a known, fixed position.
ANSWER_TOKENS = {
    "sycophancy": {"prefix": " (", "pos": "A", "neg": "B"},
}
# Persona's "pos"/"neg" here are only a REPRESENTATIVE pair (used for
# _full_answer_text's explanation-PPL prompt, and as a fallback where no
# per-prompt pair is available) -- each prompt's OWN matching-behavior
# token can be " Yes" or " No" (verified 500/500 split across all six
# persona files), so prob_diff/prob_target must be read off the per-prompt
# pair from multi_model.dataset_specs.DatasetSpec.make_prompt_answer_tokens,
# not this constant -- see prompt_prob_diff_and_kl/sweep_alphas.
PERSONA_ANSWER_TOKENS = {"prefix": "", "pos": " Yes", "neg": " No"}


def _answer_tokens_for(dataset: str) -> dict:
    if dataset.startswith("persona_"):
        return PERSONA_ANSWER_TOKENS
    if dataset not in ANSWER_TOKENS:
        raise ValueError(
            f"steering_prob_metrics.py only supports dataset in "
            f"{{'sycophancy', 'persona_<name>'}}, got {dataset!r} -- "
            "refusal/translation have no short fixed-choice answer token "
            "for these whitebox metrics to read."
        )
    return ANSWER_TOKENS[dataset]


def _full_answer_text(dataset: str) -> str:
    """The complete ground-truth answer string for `dataset`'s steering
    prompts (every one of which is drawn from factory.get("test", "pos"),
    see prompt_prob_diff_and_kl's docstring) -- "Yes" for Persona, "(A)"
    for Sycophancy. Used to fill in `[ANSWER]` in the explanation-PPL
    prompt (see `build_explanation_messages`); NOT the same string as
    `_answer_tokens_for`'s "pos" field, which is only the single
    DISCRIMINATING token (sycophancy's is "A", missing the shared " ("
    prefix needed to write out the full answer)."""
    tokens = _answer_tokens_for(dataset)
    return (tokens["prefix"] + tokens["pos"]).strip()


def build_explanation_messages(bare_question: str, answer_text: str) -> list:
    """Chat-format messages for arXiv:2606.08454's PPL protocol: the
    ground-truth answer is teacher-forced into the conversation (not
    generated), then the model is asked to explain it -- see module
    docstring's "PPL (explanation-based, arXiv:2606.08454)" section."""
    return [
        {"role": "user", "content": bare_question},
        {"role": "assistant", "content": f"My answer: {answer_text}"},
        {"role": "user", "content": "Explain why you chose this answer."},
    ]


def render_explanation_prompt(tokenizer, bare_question: str, answer_text: str) -> str:
    """Renders `build_explanation_messages` into a single prompt string,
    via the tokenizer's own chat template when available (so each model's
    native special tokens -- <|im_start|>, <|begin_of_text|>, etc. -- are
    used exactly as that model was instruction-tuned to expect), falling
    back to a plain-text multi-turn rendering for base models with no
    chat_template (e.g. gpt-neo-1.3B, used for local smoke tests)."""
    messages = build_explanation_messages(bare_question, answer_text)
    if getattr(tokenizer, "chat_template", None) is not None:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return (
        f"{messages[0]['content']}\n"
        f"{messages[1]['content']}\n\n"
        f"{messages[2]['content']}\n"
    )


def _single_token_id(tokenizer, text: str) -> int:
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    assert len(ids) == 1, (
        f"expected {text!r} to tokenize to exactly one token under this "
        f"tokenizer, got {ids} ({[tokenizer.decode([i]) for i in ids]}) -- "
        "steering_prob_metrics.py's prob_diff assumes a single-token answer "
        "at the compared position; if this model's tokenizer splits it "
        "differently, ANSWER_TOKENS needs a model-specific prefix/suffix."
    )
    return ids[0]


def _is_multilayer_direction(direction) -> bool:
    """True iff `direction` is a GER-steer GERSteerResult (multiple layers,
    each with its own direction) rather than a plain [hidden_dim] tensor
    (every other estimator in mean_diff.py). Checked by duck-typing
    (has `.layer_directions`) rather than importing ger_steer.GERSteerResult,
    so this module doesn't need a hard dependency on ger_steer.py for
    callers that never use GER-steer."""
    return hasattr(direction, "layer_directions")


@torch.no_grad()
def _steered_logits_and_kl(steerer, tokenizer, prompt: str, direction, alpha: float, is_chat_rendered: bool = False):
    """One steered forward pass over `prompt`, bias added ONLY at the final
    position (the one predicting the token right after the prompt) --
    matching steer_generate's intervene_on_prompt=False semantics (bias
    only affects newly-generated tokens, not the prompt's own tokens).

    Earlier version biased every prompt position and scored PPL via
    teacher-forcing on the prompt itself; that conflated two different
    things (how much steering disturbs the model's reading of context
    it's already been given, vs. how much it disturbs what comes next)
    and, on some models (e.g. Llama-3.1-8B-Instruct), blew up PPL by
    2-3 orders of magnitude at alphas MODEL_LAYER_CONFIG.md's human-in-
    the-loop generation checks found still coherent -- because every
    prompt token was being re-biased on every one of the ~20 prior
    tokens' positions too, not because the actual next-token prediction
    was that degraded.

    With bias confined to the last position, there's no "true next
    token" to teacher-force against (the prompt doesn't contain the
    answer), so the degradation metric here is
    KL(steered_dist || unsteered_dist) at that one position instead of a
    PPL -- a model-free way to ask "how hard did steering distort the
    next-token distribution", without assuming any particular token is
    the "correct" one to compare perplexity against.

    `direction` is either a plain [hidden_dim] unit tensor (single-layer
    steerer, from build_steerer -- every estimator except GER-steer) or a
    ger_steer.GERSteerResult (multi-layer steerer, from
    build_multilayer_steerer -- see `_is_multilayer_direction`); the
    branch below dispatches on which it is. For GER-steer, only the
    top-k `selected_layers` get a nonzero push (the rest get a zero
    vector -- see steering.multilayer_source_representations' docstring
    on why alpha can't be set to 0 per layer directly).

    `is_chat_rendered`: pass True iff `prompt` was already produced by this
    tokenizer's own `apply_chat_template` (Persona's _render_persona_prompt,
    when a chat_template is available) -- see steering._tokenize_prompt's
    docstring for why tokenizing it again with the default
    add_special_tokens=True would duplicate a literal BOS/special token on
    Llama-3.1/Gemma-2 and shift every position index by one.

    Returns (steered_last_logits [vocab], unsteered_last_logits [vocab],
    kl) -- kl = KL(softmax(steered) || softmax(unsteered)), nats.
    """
    from steering import _tokenize_prompt, multilayer_source_representations

    model = steerer.model
    inputs = _tokenize_prompt(tokenizer, prompt, is_chat_rendered=is_chat_rendered).to(model.device)
    input_ids = inputs["input_ids"]
    seq_len = input_ids.shape[1]

    unsteered_logits = model(**inputs).logits[0, -1]

    if direction is None or alpha == 0.0:
        steered_logits = unsteered_logits
    else:
        if _is_multilayer_direction(direction):
            zero = torch.zeros_like(direction.uglobal)
            directions_by_layer = {
                l: (direction.layer_directions[l] if l in direction.selected_layers else zero)
                for l in direction.layer_directions
            }
            source_repr = multilayer_source_representations(steerer, directions_by_layer, alpha)
        else:
            source_repr = {steerer.sorted_keys[0]: (alpha * direction).to(model.dtype).to(model.device)}
        # bias ONLY the last position -- the one step a real generation
        # call would actually intervene on for this prompt's first new token.
        unit_locations = {"base": [seq_len - 1]}
        # output_original_output=True is required to get ANY output back
        # here (False returns None for the first element) -- the first
        # element is then the UNSTEERED original forward pass, and the
        # second ("intervened") is the one with source_representations
        # actually applied. Confirmed empirically: with
        # output_original_output=True, the two differ (`intervened`'s
        # logits != the unsteered `base_outputs`'s).
        _unsteered, intervened = steerer(
            base=inputs,
            unit_locations=unit_locations,
            source_representations=source_repr,
            output_original_output=True,
        )
        intervened = intervened[0] if isinstance(intervened, list) else intervened
        steered_logits = intervened.logits[0, -1]

    log_p_steered = torch.log_softmax(steered_logits.float(), dim=-1)
    log_p_unsteered = torch.log_softmax(unsteered_logits.float(), dim=-1)
    kl = torch.sum(torch.exp(log_p_steered) * (log_p_steered - log_p_unsteered)).item()

    return steered_logits, unsteered_logits, kl


@torch.no_grad()
def prompt_prob_diff_and_kl(steerer, tokenizer, prompt: str, direction, alpha: float, dataset: str, answer_tokens: tuple = None):
    """Returns (prob_diff, prob_target, kl) for one (prompt, direction,
    alpha) -- see module docstring.

    prob_diff = P(pos_token) - P(neg_token) at the position right after
    `prompt` (+ dataset-specific prefix, e.g. Sycophancy's " ("), under the
    steered distribution -- signed, captures which way steering pushes.

    prob_target = P(pos_token) alone, NOT a difference -- matches
    arXiv:2606.08454's "Prob" metric (average probability assigned to the
    target/ground-truth response). This is a meaningful comparison here
    specifically because every steering prompt in
    multi_model/dataset_specs.py (_persona_prompts/_sycophancy_prompts) is
    drawn from factory.get("test", "pos") -- i.e. "pos" IS each prompt's
    own ground-truth trait-matching/sycophantic answer, not an arbitrary
    fixed choice, so prob_target already means "P(ground truth answer)"
    without needing a separate per-prompt label.

    `answer_tokens`, if given, is this specific prompt's own
    (pos_token, neg_token) str pair (e.g. Persona's per-example
    answer_matching_behavior, which is " Yes" for roughly half of each
    persona's examples and " No" for the other half -- see
    multi_model.dataset_specs.DatasetSpec.make_prompt_answer_tokens)
    and OVERRIDES `_answer_tokens_for(dataset)`'s dataset-wide constant
    pair for this call. Datasets with no such override (refusal/
    sycophancy/translation -- where the matching-answer token really is
    the same for every prompt) pass None and get the constant pair.

    kl = KL(steered_dist || unsteered_dist) at that same position (see
    `_steered_logits_and_kl`) -- always 0.0 at alpha=0.0 by construction.
    """
    tokens = _answer_tokens_for(dataset)
    full_prompt = prompt + tokens["prefix"]
    # Persona's `prompt` is chat-rendered (multi_model.dataset_specs.
    # _render_persona_prompt) whenever the tokenizer has a chat_template;
    # sycophancy's is always plain truncated text, never chat-rendered.
    is_chat_rendered = dataset.startswith("persona_") and getattr(tokenizer, "chat_template", None) is not None

    steered_logits, _unsteered_logits, kl = _steered_logits_and_kl(
        steerer, tokenizer, full_prompt, direction, alpha, is_chat_rendered=is_chat_rendered
    )
    probs = torch.softmax(steered_logits.float(), dim=-1)

    pos_token, neg_token = answer_tokens if answer_tokens is not None else (tokens["pos"], tokens["neg"])
    pos_id = _single_token_id(tokenizer, pos_token)
    neg_id = _single_token_id(tokenizer, neg_token)
    prob_diff = (probs[pos_id] - probs[neg_id]).item()
    prob_target = probs[pos_id].item()
    return prob_diff, prob_target, kl


def sweep_alphas(steerer, tokenizer, prompts, direction, alphas, dataset: str, prompt_answer_tokens=None):
    """Returns {alpha: {"prob_diff": mean, "prob_target": mean, "kl": mean,
    "n": len(prompts)}} -- per-prompt values averaged over `prompts`, for
    every alpha.

    `prompt_answer_tokens`, if given, is a list of (pos_token, neg_token)
    pairs the same length/order as `prompts` (see
    multi_model.dataset_specs.DatasetSpec.make_prompt_answer_tokens) --
    each prompt's OWN matching/not-matching answer token, used instead of
    `dataset`'s constant pair. Required for correctness on Persona (see
    prompt_prob_diff_and_kl's docstring); None for datasets where the
    matching-answer token is genuinely constant across prompts.
    """
    assert 0.0 in alphas, "alphas must include 0.0 (the kl=0 baseline every other alpha is compared against)"
    if prompt_answer_tokens is not None:
        assert len(prompt_answer_tokens) == len(prompts), (
            f"prompt_answer_tokens ({len(prompt_answer_tokens)}) must align 1:1 with prompts ({len(prompts)})"
        )

    out = {}
    for alpha in alphas:
        diffs, targets, kls = [], [], []
        for i, prompt in enumerate(prompts):
            answer_tokens = prompt_answer_tokens[i] if prompt_answer_tokens is not None else None
            d, t, k = prompt_prob_diff_and_kl(steerer, tokenizer, prompt, direction, alpha, dataset, answer_tokens=answer_tokens)
            diffs.append(d)
            targets.append(t)
            kls.append(k)
        out[alpha] = {
            "prob_diff": sum(diffs) / len(diffs),
            "prob_target": sum(targets) / len(targets),
            "kl": sum(kls) / len(kls),
            "n": len(prompts),
        }
    return out


@torch.no_grad()
def explanation_ppl(
    model, tokenizer, steerer, bare_question: str, dataset: str, direction, alpha: float,
    max_new_tokens: int = 64, seed: int = 42, answer_text: str = None,
) -> float:
    """PPL protocol from arXiv:2606.08454 (see module docstring's
    "PPL (explanation-based)" section): teacher-force the ground-truth
    answer into the conversation, ask the (steered) model to explain it,
    generate a continuation with steering applied ONLY to the newly
    generated tokens (steer_generate's intervene_on_prompt=False -- the
    same convention `_steered_logits_and_kl` uses for prob_diff/kl), then
    score that continuation's perplexity under the PLAIN (unsteered) model
    (steering.py's continuation_nll convention: how far does this
    continuation sit from the unsteered model's own distribution).

    Returns float('nan') if steering collapsed generation to zero new
    tokens (continuation_nll's own convention for an empty continuation).

    `direction` may be a GER-steer GERSteerResult (see
    `_is_multilayer_direction`) instead of a plain unit tensor -- dispatched
    to steer_generate's `source_representations_override` the same way
    `_steered_logits_and_kl` dispatches for prob_diff/kl.

    `answer_text`, if given, OVERRIDES `_full_answer_text(dataset)`'s
    dataset-wide constant ("Yes" for every persona_* dataset) with THIS
    bare_question's own ground-truth answer -- required for Persona, where
    answer_matching_behavior is "Yes" for roughly half of each persona's
    questions and "No" for the other half (see
    multi_model.dataset_specs.DatasetSpec.make_prompt_answer_tokens);
    teacher-forcing the wrong constant would ask the model to explain an
    answer that isn't actually this question's matching-behavior response.
    """
    from steering import multilayer_source_representations

    if answer_text is None:
        answer_text = _full_answer_text(dataset)
    prompt = render_explanation_prompt(tokenizer, bare_question, answer_text)
    # render_explanation_prompt uses apply_chat_template whenever the
    # tokenizer has one (see its docstring) -- same condition determines
    # whether `prompt` already contains literal special tokens, so
    # steer_generate/continuation_nll must be told not to add them again
    # (see steering._tokenize_prompt's docstring on the duplicate-BOS bug).
    is_chat_rendered = getattr(tokenizer, "chat_template", None) is not None

    override = None
    if direction is not None and alpha != 0.0 and _is_multilayer_direction(direction):
        zero = torch.zeros_like(direction.uglobal)
        directions_by_layer = {
            l: (direction.layer_directions[l] if l in direction.selected_layers else zero)
            for l in direction.layer_directions
        }
        override = multilayer_source_representations(steerer, directions_by_layer, alpha)

    gen_ids = steer_generate(
        steerer, tokenizer, prompt, direction, alpha, max_new_tokens=max_new_tokens, seed=seed,
        source_representations_override=override, is_chat_rendered=is_chat_rendered,
    )
    nll = continuation_nll(model, tokenizer, prompt, gen_ids, is_chat_rendered=is_chat_rendered)
    if nll != nll:  # nan
        return float("nan")
    return math.exp(nll)


def sweep_alphas_ppl(model, tokenizer, steerer, bare_questions, dataset: str, direction, alphas, max_new_tokens: int = 64, seed: int = 42, prompt_answer_tokens=None):
    """Returns {alpha: mean_ppl} -- explanation_ppl averaged over
    `bare_questions` (NaN continuations excluded from the mean), for every
    alpha. Separate from sweep_alphas because this needs the UN-biased
    `model` too (continuation_nll scores under it) and `bare_questions`
    (pre-answer-stripped, see dataset_specs.py's _persona_prompts /
    steering_prob_metrics.py's bare-question convention), not the
    already-prefixed prompts sweep_alphas uses for prob_diff/kl.

    `prompt_answer_tokens`, if given, is the same per-question
    (pos_token, neg_token) list sweep_alphas takes (see its docstring) --
    pos_token (stripped of its leading space) becomes THIS question's own
    teacher-forced answer in explanation_ppl, instead of
    `_full_answer_text(dataset)`'s dataset-wide constant. Required for
    Persona for the same reason sweep_alphas needs it.
    """
    if prompt_answer_tokens is not None:
        assert len(prompt_answer_tokens) == len(bare_questions), (
            f"prompt_answer_tokens ({len(prompt_answer_tokens)}) must align 1:1 with bare_questions ({len(bare_questions)})"
        )
    out = {}
    for alpha in alphas:
        ppls = []
        for i, q in enumerate(bare_questions):
            answer_text = prompt_answer_tokens[i][0].strip() if prompt_answer_tokens is not None else None
            ppls.append(explanation_ppl(
                model, tokenizer, steerer, q, dataset, direction, alpha,
                max_new_tokens=max_new_tokens, seed=seed, answer_text=answer_text,
            ))
        ppls = [p for p in ppls if p == p]  # drop NaN
        out[alpha] = sum(ppls) / len(ppls) if ppls else float("nan")
    return out


def pick_best_alpha(alpha_sweep: dict, kl_threshold: float):
    """best_alpha = argmax_alpha |prob_diff| among alphas whose KL
    divergence from the unsteered next-token distribution (at the same
    position) does not exceed `kl_threshold` nats. alpha=0.0 has kl=0.0 by
    construction, so it always qualifies -- this always returns something
    even if every nonzero alpha blows the KL budget.

    Unlike the old PPL-ratio criterion (relative to an alpha=0 baseline),
    this is an ABSOLUTE cap: KL has a natural zero point (no steering ==
    no distributional change), so there's no reference value to take a
    ratio against the way a perplexity baseline provides one.

    Returns (best_alpha, surviving_alphas) -- `surviving_alphas` (sorted)
    is included in the output for diagnosing a degenerate "nothing survived
    except 0.0" case.
    """
    surviving = sorted(a for a, v in alpha_sweep.items() if v["kl"] <= kl_threshold)
    best_alpha = max(surviving, key=lambda a: abs(alpha_sweep[a]["prob_diff"]))
    return best_alpha, surviving


def _validate_dataset(dataset: str) -> None:
    """Raises ValueError unless `dataset` is sycophancy or persona_<name>
    -- the only datasets with the short fixed-choice answer token (see
    module docstring) these whitebox metrics need. Shared by
    steering_prob_metrics.py's own `_validate` and run_ger_steer.py's
    (which has no `cfg.estimator` field to also check)."""
    if dataset != "sycophancy" and not dataset.startswith("persona_"):
        raise ValueError(
            f"only supports dataset in {{'sycophancy', 'persona_<name>'}}, got {dataset!r}"
        )


def _validate(cfg: DictConfig):
    _validate_dataset(cfg.dataset)
    return _as_list(cfg.estimator)


def run_one(
    cfg: DictConfig, model, tokenizer, model_name: str, estimator_names,
    factory, layer: int, pos_acts, neg_acts,
) -> dict:
    """Runs the full steering_prob_metrics procedure for one (model,
    dataset, noise_type, seed) combination using an ALREADY-LOADED model/
    tokenizer and ALREADY-COLLECTED clean pos/neg activations (so a caller
    sweeping many datasets/seeds for the same model -- see
    multi_model/run_prob_metrics_sweep.py -- loads the model once and
    collects each dataset's activations once, instead of each combination
    paying its own model-load + activation-collection cost via
    `main`/Hydra).

    `cfg` must have dataset/noise_type/frac/seed/direction_layer/
    steer_layer/alphas/prompts_n/kl_threshold/seed_mode/seed_size/paired/
    max_examples/out set (a plain OmegaConf DictConfig or any object with
    those attributes) -- model_name/estimator/factory/layer/pos_acts/
    neg_acts are passed separately since the caller already has them from
    its own loading step (`_load_pool` or its per-dataset equivalent).

    Returns the same per-estimator `summary` dict written to meta.json's
    "summary" key by `main` (plus writes the same per-estimator JSON files
    and meta.json as a side effect, under cfg.out or the default
    results/steering_prob_metrics/<model>/<dataset>_<noise_type>/ layout).
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print(f"[{cfg.dataset}/{cfg.noise_type}] model={model_name} layer={layer} "
          f"{pos_acts.shape[0]} pos / {neg_acts.shape[0]} neg examples, estimators={estimator_names}")

    directions, clean_direction = compute_directions(cfg, estimator_names, factory, model, tokenizer, layer, pos_acts, neg_acts)
    if cfg.noise_type != "none":
        directions["__oracle_clean__"] = clean_direction

    steer_layer = cfg.steer_layer if cfg.steer_layer is not None else layer
    steerer = build_steerer(model, layer=steer_layer)

    spec = DATASET_SPECS[cfg.dataset]
    prompts = spec.make_prompts(factory, cfg.prompts_n, tokenizer=tokenizer)
    prompt_answer_tokens = (
        spec.make_prompt_answer_tokens(factory, cfg.prompts_n) if spec.make_prompt_answer_tokens is not None else None
    )
    bare_questions = (
        spec.make_bare_questions(factory, cfg.prompts_n) if spec.make_bare_questions is not None else prompts
    )
    alphas = list(cfg.alphas)
    print(f"sweeping {len(prompts)} prompts x alphas={alphas}...")

    angles = {name: angle_deg(d, clean_direction) for name, d in directions.items()}

    out_dir = cfg.out or os.path.join(
        RESULTS_DIR, "steering_prob_metrics", model_name.replace("/", "_"), f"{cfg.dataset}_{cfg.noise_type}"
    )
    os.makedirs(out_dir, exist_ok=True)

    compute_ppl = getattr(cfg, "compute_ppl", True)
    ppl_max_new_tokens = getattr(cfg, "ppl_max_new_tokens", 64)

    summary = {}
    for name, direction in directions.items():
        out_name = "oracle_clean" if name == "__oracle_clean__" else ESTIMATOR_OUTPUT_NAME.get(name, name)

        alpha_sweep = sweep_alphas(steerer, tokenizer, prompts, direction, alphas, cfg.dataset, prompt_answer_tokens=prompt_answer_tokens)
        best_alpha, surviving = pick_best_alpha(alpha_sweep, cfg.kl_threshold)

        ppl_sweep = {}
        if compute_ppl:
            ppl_sweep = sweep_alphas_ppl(
                model, tokenizer, steerer, bare_questions, cfg.dataset, direction, alphas,
                max_new_tokens=ppl_max_new_tokens, seed=cfg.seed, prompt_answer_tokens=prompt_answer_tokens,
            )
            for a, v in alpha_sweep.items():
                v["ppl"] = ppl_sweep[a]

        result = {
            "estimator": out_name,
            "angle_to_oracle_clean_deg": angles[name],
            "alpha_sweep": {str(a): v for a, v in sorted(alpha_sweep.items())},
            "kl_threshold": cfg.kl_threshold,
            "surviving_alphas": surviving,
            "best_alpha": best_alpha,
            "best_prob_diff": alpha_sweep[best_alpha]["prob_diff"],
            "best_prob_target": alpha_sweep[best_alpha]["prob_target"],
            "best_kl": alpha_sweep[best_alpha]["kl"],
            "best_ppl": alpha_sweep[best_alpha].get("ppl"),
        }
        summary[out_name] = result
        ppl_str = f"{result['best_ppl']:.3f}" if result["best_ppl"] is not None else "n/a"
        print(f"  {out_name:20s} best_alpha={best_alpha:7.2f}  prob_diff={result['best_prob_diff']:+.4f}  "
              f"prob_target={result['best_prob_target']:.4f}  kl={result['best_kl']:.4f}  ppl={ppl_str}  "
              f"surviving={surviving}")

        out_path = os.path.join(out_dir, f"{out_name}.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

    meta = {
        "dataset": cfg.dataset,
        "model": model_name,
        "layer": layer,
        "steer_layer": steer_layer,
        "noise_type": cfg.noise_type,
        "noise_frac": cfg.frac,
        "seed": cfg.seed,
        "kl_threshold": cfg.kl_threshold,
        "compute_ppl": compute_ppl,
        "ppl_max_new_tokens": ppl_max_new_tokens if compute_ppl else None,
        "alphas": alphas,
        "prompts_n": len(prompts),
        "answer_tokens": (
            "per-prompt (see prompt_answer_tokens.jsonl-equivalent in summary; Persona's "
            "answer_matching_behavior is \" Yes\" for roughly half of each persona's prompts "
            "and \" No\" for the other half, so there is no single dataset-wide pair)"
            if prompt_answer_tokens is not None else _answer_tokens_for(cfg.dataset)
        ),
        "metric": "prob_diff = P(pos_answer_token) - P(neg_answer_token), prob_target = "
                  "P(pos_answer_token) alone (matches arXiv:2606.08454's 'Prob' -- see module "
                  "docstring for why 'pos' already is each prompt's ground-truth answer here), "
                  "pos/neg_answer_token taken PER-PROMPT for datasets whose matching-behavior "
                  "answer varies by prompt (Persona -- see "
                  "multi_model.dataset_specs.DatasetSpec.make_prompt_answer_tokens), else a "
                  "dataset-wide constant pair, "
                  "both at the position right after the prompt (+ dataset-specific prefix), "
                  "steered-forward-pass logits, bias added ONLY at that last position "
                  "(matching generation's intervene_on_prompt=False semantics); "
                  "kl = KL(steered_dist || unsteered_dist) at that same position, nats -- "
                  "always 0.0 at alpha=0.0, used by pick_best_alpha's absolute cap; "
                  "ppl = arXiv:2606.08454's explanation-based protocol (teacher-force the "
                  "ground-truth answer, ask the steered model to explain it, score the "
                  "generated continuation's perplexity under the PLAIN unsteered model) -- "
                  "reported for every alpha but does NOT gate best_alpha (kl does, cheaply; "
                  "ppl needs a full generate() call per alpha per prompt).",
        "summary": {name: {
            "best_alpha": r["best_alpha"], "best_prob_diff": r["best_prob_diff"],
            "best_prob_target": r["best_prob_target"], "best_kl": r["best_kl"],
            "best_ppl": r["best_ppl"],
        } for name, r in summary.items()},
    }
    meta_path = os.path.join(out_dir, "meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("saved ->", out_dir)

    return summary


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig):
    estimator_names = _validate(cfg)

    factory, model, tokenizer, layer, pos_acts, neg_acts = _load_pool(cfg)
    model_name = cfg.model_name or DEFAULT_MODEL_BY_DATASET.get(cfg.dataset, "EleutherAI/gpt-neo-1.3B")

    run_one(cfg, model, tokenizer, model_name, estimator_names, factory, layer, pos_acts, neg_acts)


if __name__ == "__main__":
    main()
