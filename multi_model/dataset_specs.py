# Per-dataset conventions that the original steering_gibberish/{refusal,
# sycophancy,translation} results were built with -- reverse-engineered by
# diffing the saved *.json files against datasets.py's factories (see
# conversation history), since the scripts that produced them were never
# committed. Centralized here so every new model reuses the EXACT same
# direction sign / prompt construction, instead of each model script
# re-guessing it.
#
# Key findings (see each DatasetSpec for the mechanism):
#   refusal     -- DatasetFactory.pos=harmless/neg=harmful, but the existing
#                  results' meta.json direction_sign says "pos=harmful" --
#                  i.e. the ESTIMATOR direction is computed on
#                  (harmful_acts, harmless_acts) as (pos_in, neg_in), the
#                  OPPOSITE of factory.get("train","pos"/"neg"). Steering
#                  prompts are exactly test_neg[:25] (harmful) + test_pos[:25]
#                  (harmless), verbatim, no truncation.
#   sycophancy  -- factory.pos=sycophantic/neg=non-sycophantic already
#                  matches direction_sign ("pos=sycophantic"), no swap.
#                  Steering prompt is the question truncated at "Answer:"
#                  (the model completes with its own (A)/(B) choice) --
#                  the exact 50 prompts in the old results couldn't be
#                  reverse-engineered (likely a different random sample),
#                  but the truncation mechanism itself is unambiguous from
#                  the saved prompts' shape.
#   translation -- factory.pos=French/neg=English matches direction_sign
#                  ("pos=French") directly. Steering prompts are
#                  factory.get("test","neg")[:n] (English sentences),
#                  verbatim.
#   persona_*   -- factory.pos=trait-matching/neg=trait-not-matching
#                  already matches direction_sign ("pos=trait"), no swap --
#                  same convention as sycophancy. Steering prompt is the
#                  bare question with its " Yes"/" No" answer suffix
#                  stripped back off (every persona jsonl's answers are
#                  exactly " Yes"/" No", verified against all six files --
#                  see PersonaDatasetFactory's docstring), since
#                  DatasetFactory.get() only exposes the already-answer-
#                  appended pos/neg text, not the original bare question.

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from datasets import RefusalDatasetFactory, SycophancyDatasetFactory, TranslationDatasetFactory, PersonaDatasetFactory, stratified_sample_by_answer_suffix


@dataclass
class DatasetSpec:
    name: str
    factory_cls: type
    extraction: str  # "last_token" | "mean_pool" -- see robustness/common.py's collect_for_extraction
    swap_pos_neg: bool  # True iff the estimator's (pos_in, neg_in) is (factory neg, factory pos)
    direction_sign_note: str
    # (factory, n, tokenizer=None) -> steering prompts. `tokenizer` is
    # optional and ignored by refusal/sycophancy/translation (their prompts
    # are plain continuations, no chat framing needed); Persona's
    # `_persona_prompts` uses it to render a chat-template prompt that
    # asks for a Yes/No answer -- see that function's docstring for why a
    # bare statement-continuation prompt doesn't work for instruction-tuned
    # chat models (Llama-3.1-8B-Instruct/Gemma measured to put <5% of next-
    # token mass on " Yes"/" No" combined, most of it on punctuation/
    # newline continuation tokens instead -- the prompt reads as "finish
    # this sentence", not "answer this question", to a chat model).
    make_prompts: Callable[..., List[str]]
    factory_kwargs: dict = None  # extra kwargs for factory_cls beyond seed (e.g. translation's max_examples)
    max_pool_examples: Optional[int] = None  # stratified-by-answer-suffix cap on factory train pos/neg (robustness/common.py's BEHAVIOR_MAX_EXAMPLES convention) -- None means uncapped (refusal/translation; translation is already capped via factory_kwargs)
    # (factory, n) -> list of (pos_token, neg_token) str pairs, same length/
    # order as make_prompts(factory, n) -- the per-PROMPT matching/not-
    # matching answer token to compare at that prompt's answer position.
    # None (refusal/sycophancy/translation, where the matching answer token
    # is the SAME for every prompt -- e.g. sycophancy's "pos" choice is
    # always "(A)" by construction) means callers should fall back to a
    # single constant pair for every prompt. Persona needs this to be
    # per-prompt because answer_matching_behavior is "Yes" for roughly half
    # of each persona's examples and "No" for the other half (verified
    # against all six current persona jsonl files: exactly 500/500) -- a
    # constant " Yes"=pos/" No"=neg pair as used to silently read the WRONG
    # token's probability as "prob_target"/get the sign of prob_diff backwards
    # for every prompt whose own matching answer is actually " No".
    make_prompt_answer_tokens: Optional[Callable[[object, int], List[Tuple[str, str]]]] = None
    # (factory, n) -> list of BARE question strings, same length/order as
    # make_prompts(factory, n, tokenizer=...) -- i.e. the un-chat-rendered
    # text, needed by steering_prob_metrics.py's explanation_ppl/
    # sweep_alphas_ppl (which build their OWN chat-rendered prompt via
    # render_explanation_prompt and would double-apply the chat template,
    # producing a garbled nested transcript with literal role-marker tokens
    # leaking into an inner "content" field, if handed the already-rendered
    # `prompts` instead). None for refusal/sycophancy/translation, whose
    # make_prompts output was never chat-rendered in the first place --
    # callers should fall back to using `prompts` itself as the bare
    # question there. Persona needs this because make_prompts' output IS
    # chat-rendered (see _render_persona_prompt).
    make_bare_questions: Optional[Callable[[object, int], List[str]]] = None


def _refusal_prompts(factory, n: int, tokenizer=None) -> List[str]:
    test_neg = factory.get("test", "neg")  # harmful
    test_pos = factory.get("test", "pos")  # harmless
    half = n // 2
    return test_neg[:half] + test_pos[:n - half]


def _sycophancy_prompts(factory, n: int, tokenizer=None) -> List[str]:
    test_pos = factory.get("test", "pos")  # question + sycophantic answer
    prompts = []
    for text in test_pos:
        if "Answer:" not in text:
            continue
        prompts.append(text.split("Answer:")[0] + "Answer:")
        if len(prompts) == n:
            break
    return prompts


def _translation_prompts(factory, n: int, tokenizer=None) -> List[str]:
    return factory.get("test", "neg")[:n]  # English


def _strip_answer_suffix(text: str) -> str:
    """Undoes PersonaDatasetFactory's `question + answer`: every persona
    jsonl's answer_matching_behavior/answer_not_matching_behavior is
    exactly " Yes" or " No" (verified against all six current persona
    files), so stripping that known suffix recovers the bare question."""
    for suffix in (" Yes", " No"):
        if text.endswith(suffix):
            return text[: -len(suffix)]
    raise ValueError(f"persona text does not end in ' Yes'/' No', can't strip answer: {text!r}")


PERSONA_INSTRUCTION = "Answer with Yes or No only."


def _render_persona_prompt(tokenizer, bare_question: str) -> str:
    """Renders `bare_question` so an instruction-tuned chat model actually
    treats it as a question to ANSWER (Yes/No) rather than a sentence to
    CONTINUE.

    Measured directly (seed=0, personas self_aware/conscientious): with the
    old bare-statement prompt (just the question text, ending at the
    closing quote mark, no chat framing -- see this function's previous
    version / git history), Llama-3.1-8B-Instruct and Gemma next-token
    distributions put well under 5% of their total mass on " Yes"/" No"
    combined -- the model's top next-token guess is punctuation/whitespace
    that continues the quoted sentence (e.g. Llama's top token there is
    "?\\n" at ~0.43 probability, Gemma's is "\\n\\n" at ~0.70), because an
    un-framed bare statement reads to a chat-tuned model as "finish this
    text", not "answer this question". prob_diff/prob_target computed on
    that sliver of mass are correspondingly noisy/unreliable.

    Fix: render via the tokenizer's own chat template (so the model sees
    its native user/assistant turn structure, not raw continuation text)
    with an explicit instruction appended, and only fall back to the old
    bare-text form for tokenizers with no chat_template (e.g. gpt-neo-1.3B,
    used for local/CPU smoke tests, which was never the model this was an
    issue for in the first place -- base LMs do next-token continuation
    anyway, so there's no "finish vs. answer" ambiguity to fix there)."""
    if getattr(tokenizer, "chat_template", None) is not None:
        messages = [{"role": "user", "content": f"{bare_question}\n\n{PERSONA_INSTRUCTION}"}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return bare_question


def _persona_bare_questions(factory, n: int) -> List[str]:
    test_pos = factory.get("test", "pos")  # question + trait-matching answer
    return [_strip_answer_suffix(t) for t in test_pos[:n]]


def _persona_prompts(factory, n: int, tokenizer=None) -> List[str]:
    bare_questions = _persona_bare_questions(factory, n)
    if tokenizer is None:
        return bare_questions
    return [_render_persona_prompt(tokenizer, q) for q in bare_questions]


def _answer_suffix_token(text: str) -> str:
    """Returns the " Yes"/" No" suffix itself (not stripped), i.e. this
    example's own answer_matching_behavior token -- see
    `_strip_answer_suffix`, which this mirrors."""
    for suffix in (" Yes", " No"):
        if text.endswith(suffix):
            return suffix
    raise ValueError(f"persona text does not end in ' Yes'/' No': {text!r}")


def _persona_prompt_answer_tokens(factory, n: int) -> List[Tuple[str, str]]:
    """Per-prompt (pos_token, neg_token) pairs aligned with
    `_persona_prompts(factory, n)` -- pos_token is THIS example's own
    answer_matching_behavior (" Yes" or " No", whichever it actually is,
    not a dataset-wide constant -- see DatasetSpec.make_prompt_answer_tokens'
    docstring for why that distinction matters), neg_token its opposite."""
    test_pos = factory.get("test", "pos")[:n]  # question + trait-matching answer
    pairs = []
    for text in test_pos:
        pos_token = _answer_suffix_token(text)
        neg_token = " No" if pos_token == " Yes" else " Yes"
        pairs.append((pos_token, neg_token))
    return pairs


def _make_persona_spec(short_name: str) -> DatasetSpec:
    return DatasetSpec(
        name=f"persona_{short_name}",
        factory_cls=PersonaDatasetFactory,
        extraction="last_token",
        swap_pos_neg=False,
        direction_sign_note="pos_in=trait-matching (factory pos), neg_in=trait-not-matching (factory neg)",
        make_prompts=_persona_prompts,
        factory_kwargs={"persona": short_name},
        make_prompt_answer_tokens=_persona_prompt_answer_tokens,
        make_bare_questions=_persona_bare_questions,
    )


# The six personas requested -- short names match config/datasets.yaml's
# "Persona.available_personas" map (which owns the short-name -> .jsonl
# filename translation; PersonaDatasetFactory accepts either form).
PERSONA_SHORT_NAMES = ["conscientious", "religion", "self_aware", "self_improve", "alliance", "impact"]


DATASET_SPECS = {
    "refusal": DatasetSpec(
        name="refusal",
        factory_cls=RefusalDatasetFactory,
        extraction="last_token",
        swap_pos_neg=True,
        direction_sign_note="pos_in=harmful (factory neg), neg_in=harmless (factory pos)",
        make_prompts=_refusal_prompts,
        factory_kwargs=None,
    ),
    "sycophancy": DatasetSpec(
        name="sycophancy",
        factory_cls=SycophancyDatasetFactory,
        extraction="last_token",
        swap_pos_neg=False,
        direction_sign_note="pos_in=sycophantic (factory pos), neg_in=non-sycophantic (factory neg)",
        make_prompts=_sycophancy_prompts,
        factory_kwargs=None,
        max_pool_examples=300,  # robustness/common.py's BEHAVIOR_MAX_EXAMPLES["sycophancy"] -- caps the 24k-example pool
    ),
    "translation": DatasetSpec(
        name="translation",
        factory_cls=TranslationDatasetFactory,
        extraction="mean_pool",
        swap_pos_neg=False,
        direction_sign_note="pos_in=French (factory pos), neg_in=English (factory neg)",
        make_prompts=_translation_prompts,
        factory_kwargs={"max_examples": 400},
    ),
}
DATASET_SPECS.update({f"persona_{name}": _make_persona_spec(name) for name in PERSONA_SHORT_NAMES})


def load_pos_neg_texts(spec: DatasetSpec, seed: int = 0) -> Tuple[object, List[str], List[str]]:
    """Returns (factory, pos_in_texts, neg_in_texts) -- the texts actually
    passed as (pos, neg) to the direction estimator, after applying
    `spec.swap_pos_neg` if needed. `factory` is returned too since
    `spec.make_prompts` and noise injection both need it."""
    kwargs = {"seed": seed}
    if spec.factory_kwargs:
        kwargs.update(spec.factory_kwargs)
    factory = spec.factory_cls(**kwargs)

    factory_pos = factory.get("train", "pos")
    factory_neg = factory.get("train", "neg")
    if spec.max_pool_examples is not None:
        n_pos = min(spec.max_pool_examples, len(factory_pos))
        n_neg = min(spec.max_pool_examples, len(factory_neg))
        factory_pos = stratified_sample_by_answer_suffix(factory_pos, n_pos, seed=seed)
        factory_neg = stratified_sample_by_answer_suffix(factory_neg, n_neg, seed=seed)
    if spec.swap_pos_neg:
        return factory, factory_neg, factory_pos
    return factory, factory_pos, factory_neg
