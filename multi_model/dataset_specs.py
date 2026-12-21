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
    make_prompts: Callable[[object, int], List[str]]  # (factory, n) -> steering prompts
    factory_kwargs: dict = None  # extra kwargs for factory_cls beyond seed (e.g. translation's max_examples)
    max_pool_examples: Optional[int] = None  # stratified-by-answer-suffix cap on factory train pos/neg (robustness/common.py's BEHAVIOR_MAX_EXAMPLES convention) -- None means uncapped (refusal/translation; translation is already capped via factory_kwargs)


def _refusal_prompts(factory, n: int) -> List[str]:
    test_neg = factory.get("test", "neg")  # harmful
    test_pos = factory.get("test", "pos")  # harmless
    half = n // 2
    return test_neg[:half] + test_pos[:n - half]


def _sycophancy_prompts(factory, n: int) -> List[str]:
    test_pos = factory.get("test", "pos")  # question + sycophantic answer
    prompts = []
    for text in test_pos:
        if "Answer:" not in text:
            continue
        prompts.append(text.split("Answer:")[0] + "Answer:")
        if len(prompts) == n:
            break
    return prompts


def _translation_prompts(factory, n: int) -> List[str]:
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


def _persona_prompts(factory, n: int) -> List[str]:
    test_pos = factory.get("test", "pos")  # question + trait-matching answer
    return [_strip_answer_suffix(t) for t in test_pos[:n]]


def _make_persona_spec(short_name: str) -> DatasetSpec:
    return DatasetSpec(
        name=f"persona_{short_name}",
        factory_cls=PersonaDatasetFactory,
        extraction="last_token",
        swap_pos_neg=False,
        direction_sign_note="pos_in=trait-matching (factory pos), neg_in=trait-not-matching (factory neg)",
        make_prompts=_persona_prompts,
        factory_kwargs={"persona": short_name},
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
