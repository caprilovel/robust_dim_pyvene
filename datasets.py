import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from omegaconf import OmegaConf

CONFIG_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "config")
DATASETS_CONFIG_PATH = os.path.join(CONFIG_DIR, "datasets.yaml")


def _load_dataset_config(name: str) -> dict:
    """Load the config section for a dataset factory by name (e.g. "Refusal")."""
    cfg = OmegaConf.load(DATASETS_CONFIG_PATH)
    section = cfg.get(name, {})
    return OmegaConf.to_container(section, resolve=True)


def _answer_suffix_label(text: str) -> Optional[str]:
    """Each Persona/Sycophancy pos/neg text is built as `question + answer`
    (e.g. " Yes"/" No" for Persona, " (A)"/" (B)" for Sycophancy), so the
    row's answer_matching_behavior/answer_not_matching_behavior label
    survives as a literal trailing suffix -- this recovers it without
    needing the original dict. Returns None for any other text (e.g.
    Refusal/Translation), so callers can detect "no answer-token
    structure here" and fall back to an unstratified split."""
    for suf in (" Yes", " No", " (A)", " (B)"):
        if text.endswith(suf):
            return suf
    return None


def stratified_sample_by_answer_suffix(texts: List[str], n: int, seed: int) -> List[str]:
    """Subsample `texts` down to `n` items, stratified by each text's
    trailing answer token (see `_answer_suffix_label`). Falls back to plain
    random.sample if `texts` has no recognizable answer-suffix structure
    (so it still works if called on a non-Persona/Sycophancy text list).

    Use this instead of `random.Random(seed).sample(texts, n)` when
    downsampling a Persona/Sycophancy pos or neg list on its own (e.g.
    `multi_model/dataset_specs.py`'s `max_pool_examples`,
    `robustness/common.py`'s `load_behavior_dataset`): per-row
    answer_matching_behavior isn't a fixed choice (it follows each row's
    own statement polarity / user stance), so an unstratified subsample can
    drift the Yes/No (or A/B) mix inside pos (or inside neg) away from
    50/50, letting the DiM direction partly track "which literal answer is
    more common in this subsample" instead of the intended semantic
    contrast.
    """
    import random

    if n >= len(texts):
        return list(texts)

    groups: dict = {}
    for t in texts:
        groups.setdefault(_answer_suffix_label(t), []).append(t)

    if len(groups) <= 1:
        return random.Random(seed).sample(texts, n)

    rng = random.Random(seed)
    for key in groups:
        rng.shuffle(groups[key])

    keys = sorted(groups, key=lambda k: (k is None, k))
    quota = {k: (n * len(groups[k])) // len(texts) for k in keys}
    picked = [t for k in keys for t in groups[k][: quota[k]]]

    remaining = [t for k in keys for t in groups[k][quota[k]:]]
    rng.shuffle(remaining)
    picked.extend(remaining[: n - len(picked)])
    return picked


@dataclass
class DatasetSplit:
    pos: List[str] = field(default_factory=list)
    neg: List[str] = field(default_factory=list)
    neutral: List[str] = field(default_factory=list)


class DatasetFactory(ABC):
    """Base factory for datasets split into pos/neg/neutral examples.

    Subclasses implement `_load_raw` to return the raw pos/neg/neutral
    examples (as strings), and this class handles the train/test split.
    """

    def __init__(
        self,
        train_frac: float = 0.8,
        seed: int = 0,
        flip_frac: float = 0.0,
        flip_test: bool = False,
    ):
        assert 0.0 < train_frac <= 1.0
        assert 0.0 <= flip_frac <= 1.0
        self.train_frac = train_frac
        self.seed = seed
        self.flip_frac = flip_frac
        self.flip_test = flip_test

        self._train: Optional[DatasetSplit] = None
        self._test: Optional[DatasetSplit] = None

    @abstractmethod
    def _load_raw(self) -> DatasetSplit:
        """Return the full (unsplit) pos/neg/neutral examples."""
        raise NotImplementedError

    def _split_list(self, items: List[str]) -> Tuple[List[str], List[str]]:
        import random

        items = list(items)
        random.Random(self.seed).shuffle(items)
        n_train = int(len(items) * self.train_frac)
        return items[:n_train], items[n_train:]

    @staticmethod
    def _stratified_bucket_split(examples: List, label_fn, bucket_sizes: List[int], seed: int) -> List[List]:
        """Partition `examples` into `len(bucket_sizes)` disjoint buckets of
        the given sizes (any leftover from rounding goes to the last
        bucket), preserving each label's share (per `label_fn(example)`)
        in every bucket as closely as integer rounding allows -- instead of
        a plain shuffle-and-slice, which only preserves the overall label
        mix in expectation, not within any one bucket.

        Used for both a single-cutoff subsample (`_stratified_subsample`:
        `bucket_sizes=[n, len(examples)-n]`, keep bucket 0) and an
        arbitrary multi-way split (`_split_list_stratified`:
        `bucket_sizes=[n_train, n_test]`).
        """
        import random

        assert sum(bucket_sizes) == len(examples), (sum(bucket_sizes), len(examples))

        groups: dict = {}
        for ex in examples:
            groups.setdefault(label_fn(ex), []).append(ex)

        rng = random.Random(seed)
        for key in groups:
            rng.shuffle(groups[key])

        keys = sorted(groups)
        cursors = {k: 0 for k in keys}
        buckets: List[List] = [[] for _ in bucket_sizes]

        for b, size in enumerate(bucket_sizes):
            is_last = b == len(bucket_sizes) - 1
            if is_last:
                # last bucket takes everything remaining (absorbs rounding
                # leftovers), rather than its own rounded-down quota
                for k in keys:
                    buckets[b].extend(groups[k][cursors[k]:])
                    cursors[k] = len(groups[k])
                continue

            remaining_total = len(examples) - sum(len(buckets[i]) for i in range(b))
            for k in keys:
                remaining_in_group = len(groups[k]) - cursors[k]
                quota = (size * remaining_in_group) // remaining_total if remaining_total > 0 else 0
                buckets[b].extend(groups[k][cursors[k]: cursors[k] + quota])
                cursors[k] += quota

            # rounding can leave this bucket short of `size` -- top up from
            # whichever group still has leftover, biggest first
            shortfall = size - len(buckets[b])
            if shortfall > 0:
                leftover_keys = sorted(keys, key=lambda k: len(groups[k]) - cursors[k], reverse=True)
                for k in leftover_keys:
                    if shortfall <= 0:
                        break
                    take = min(shortfall, len(groups[k]) - cursors[k])
                    buckets[b].extend(groups[k][cursors[k]: cursors[k] + take])
                    cursors[k] += take
                    shortfall -= take

        for bucket in buckets:
            rng.shuffle(bucket)
        return buckets

    @classmethod
    def _stratified_subsample(cls, examples: List[dict], label_fn, n: int, seed: int) -> List[dict]:
        """Cap `examples` to `n` items while preserving each label's share
        (per `label_fn(example)`, e.g. "Yes"/"No" or "(A)"/"(B)") as closely
        as integer rounding allows, instead of a plain prefix slice or
        unstratified random.sample.

        Motivated by Persona/Sycophancy's answer_matching_behavior being
        "Yes"/"No" (persona) or "(A)"/"(B)" (sycophancy) depending on each
        row's own statement polarity / user stance -- not a fixed choice --
        so an unstratified cut (prefix or plain random subsample) can drift
        pos's or neg's internal Yes/No (or A/B) mix away from 50/50 and let
        the DiM direction partly track "which literal answer token is more
        common" rather than the intended semantic contrast.
        """
        if n >= len(examples):
            return list(examples)
        kept, _dropped = cls._stratified_bucket_split(examples, label_fn, [n, len(examples) - n], seed)
        return kept

    def _split_list_stratified(self, items: List[str], label_fn, seed: int) -> Tuple[List[str], List[str]]:
        """Like `_split_list`, but keeps each label's share (per
        `label_fn(item)`) close to equal in BOTH the train and test output,
        not just in `items` overall -- see `_stratified_bucket_split`.
        Plain shuffle-and-slice only preserves the label mix in
        expectation; on a few-hundred-item split the realized train subset
        can drift noticeably (e.g. observed 68/69 Yes/No -> 49/60 after an
        unstratified split on a 137-example Persona pool).
        """
        n_train = int(len(items) * self.train_frac)
        train, test = self._stratified_bucket_split(items, label_fn, [n_train, len(items) - n_train], seed)
        return train, test

    def _flip_labels(self, split: DatasetSplit, seed: int) -> DatasetSplit:
        """Randomly swap some pos examples with neg examples (label noise).

        Only pos/neg are swapped; neutral examples are left untouched since
        there is no well-defined "flip" for a neutral label.
        """
        import random

        if self.flip_frac <= 0.0:
            return split

        rng = random.Random(seed)
        pos, neg = list(split.pos), list(split.neg)

        n_flip = int(round(min(len(pos), len(neg)) * self.flip_frac))
        if n_flip == 0:
            return split

        pos_idx = rng.sample(range(len(pos)), n_flip)
        neg_idx = rng.sample(range(len(neg)), n_flip)

        for pi, ni in zip(pos_idx, neg_idx):
            pos[pi], neg[ni] = neg[ni], pos[pi]

        return DatasetSplit(pos=pos, neg=neg, neutral=split.neutral)

    def _split_pos_neg_list(self, items: List[str]) -> Tuple[List[str], List[str]]:
        """Split a pos or neg list into (train, test). Overridden by
        Persona/Sycophancy to stratify by each item's answer suffix (see
        `_split_list_stratified`) -- the base implementation is plain
        shuffle-and-slice, fine for datasets with no answer-token structure
        (Refusal/Translation)."""
        return self._split_list(items)

    def _build_splits(self) -> None:
        raw = self._load_raw()

        train_pos, test_pos = self._split_pos_neg_list(raw.pos)
        train_neg, test_neg = self._split_pos_neg_list(raw.neg)
        train_neutral, test_neutral = self._split_list(raw.neutral)

        train = DatasetSplit(pos=train_pos, neg=train_neg, neutral=train_neutral)
        test = DatasetSplit(pos=test_pos, neg=test_neg, neutral=test_neutral)

        self._train = self._flip_labels(train, seed=self.seed)
        self._test = self._flip_labels(test, seed=self.seed + 1) if self.flip_test else test

    @property
    def train(self) -> DatasetSplit:
        if self._train is None:
            self._build_splits()
        return self._train

    @property
    def test(self) -> DatasetSplit:
        if self._test is None:
            self._build_splits()
        return self._test

    def get_split(self, split: str) -> DatasetSplit:
        assert split in ("train", "test")
        return self.train if split == "train" else self.test

    def get(self, split: str, label: str) -> List[str]:
        assert label in ("pos", "neg", "neutral")
        return getattr(self.get_split(split), label)

    # --- Activation-level noise injection for robustness testing ---------
    #
    # Unlike `_flip_labels` (text-level, applied once at dataset-build
    # time), these corrupt already-collected ACTIVATIONS, so a sweep over
    # noise fractions doesn't need to re-run the model per fraction. Two
    # noise types are generic (any pos/neg activation pair, any factory);
    # `TranslationDatasetFactory` adds a third ("cross_lingual") that
    # needs FLORES-200-specific resources -- see its `corrupt_activations`
    # override. See results/translation_robustness_report.md for why
    # which noise type an estimator handles well varies so much:
    #   "label_flip" -- pos/neg rows swapped with each other (the "noise"
    #                    is a valid same-domain sample, just mislabeled)
    #   "gibberish"  -- rows replaced with random-token-id sequences
    #                    (maximally out-of-distribution content)

    GENERIC_NOISE_TYPES = ("label_flip", "gibberish")

    @staticmethod
    def _corrupt_rows(clean_acts, outlier_acts, frac: float, seed: int):
        """Replace `frac` of `clean_acts`' rows with rows from
        `outlier_acts`."""
        import random

        if frac <= 0.0:
            return clean_acts.clone()

        rng = random.Random(seed)
        n = clean_acts.shape[0]
        n_corrupt = int(round(n * frac))
        corrupt_idx = rng.sample(range(n), n_corrupt)
        outlier_idx = rng.sample(range(outlier_acts.shape[0]), n_corrupt)

        out = clean_acts.clone()
        out[corrupt_idx] = outlier_acts[outlier_idx]
        return out

    @staticmethod
    def _flip_rows(pos_acts, neg_acts, frac: float, seed: int):
        """Swap `frac` of pos/neg activation rows with each other."""
        import random

        if frac <= 0.0:
            return pos_acts.clone(), neg_acts.clone()

        rng = random.Random(seed)
        n_flip = int(round(min(pos_acts.shape[0], neg_acts.shape[0]) * frac))
        pos_idx = rng.sample(range(pos_acts.shape[0]), n_flip)
        neg_idx = rng.sample(range(neg_acts.shape[0]), n_flip)

        pos_out, neg_out = pos_acts.clone(), neg_acts.clone()
        for pi, ni in zip(pos_idx, neg_idx):
            pos_out[pi], neg_out[ni] = neg_acts[ni].clone(), pos_acts[pi].clone()
        return pos_out, neg_out

    @staticmethod
    def _random_token_activations(model, tokenizer, n: int, layer: int, seq_len: int, seed: int, extraction: str = "mean_pool"):
        """Activations for `n` random token-id sequences (true gibberish --
        not valid text in any language), for "gibberish" noise.

        `extraction`: "mean_pool" (default) averages over every token;
        "last_token" takes only the final position -- must match whatever
        extraction was used to collect `pos_acts`/`neg_acts`, or the
        injected rows won't live in the same geometry as the rest of the
        pool.
        """
        import torch

        assert extraction in ("mean_pool", "last_token"), extraction

        device = next(model.parameters()).device
        vocab_size = tokenizer.vocab_size
        rng = torch.Generator().manual_seed(seed)

        layer_module = model.model.layers[layer] if hasattr(model, "model") else model.transformer.h[layer]
        acts = []
        captured = {}

        def hook(_module, _inputs, output):
            captured["out"] = output[0] if isinstance(output, tuple) else output

        handle = layer_module.register_forward_hook(hook)
        try:
            with torch.no_grad():
                for _ in range(n):
                    ids = torch.randint(0, vocab_size, (1, seq_len), generator=rng).to(device)
                    model(input_ids=ids)
                    if extraction == "mean_pool":
                        acts.append(captured["out"][0].mean(dim=0).float())
                    else:
                        acts.append(captured["out"][0, -1].float())
        finally:
            handle.remove()
        return torch.stack(acts)

    def corrupt_activations(
        self,
        pos_acts,
        neg_acts,
        noise_type: str,
        frac: float,
        seed: int = 0,
        model=None,
        tokenizer=None,
        layer: Optional[int] = None,
        gibberish_len: int = 20,
        extraction: str = "mean_pool",
    ):
        """Inject `noise_type` noise at level `frac` into (pos_acts,
        neg_acts) -- a pair of [n, hidden_dim] activation tensors, e.g.
        from `mean_diff.collect_mean_pooled_activations` on this factory's
        pos/neg texts. Returns a new (pos_noisy, neg_noisy) pair; the
        inputs are not modified.

        `noise_type` must be one of `GENERIC_NOISE_TYPES` (subclasses may
        support additional types -- see e.g.
        `TranslationDatasetFactory.corrupt_activations`):
          "label_flip" -- swap pos/neg rows with each other.
          "gibberish"  -- replace rows with random-token-id sequences.
                           Requires `model`, `tokenizer`, `layer`.

        `extraction`: how the "gibberish" outlier activations are pooled
        ("mean_pool" or "last_token") -- must match whatever extraction
        was used to collect `pos_acts`/`neg_acts`, or the injected rows
        won't be comparable to the rest of the pool. Unused by
        "label_flip" (which only permutes existing rows).
        """
        assert noise_type in self.GENERIC_NOISE_TYPES, (
            f"noise_type must be one of {self.GENERIC_NOISE_TYPES}, got {noise_type!r}"
        )

        if noise_type == "label_flip":
            return self._flip_rows(pos_acts, neg_acts, frac, seed=seed)

        if noise_type == "gibberish":
            assert model is not None and tokenizer is not None and layer is not None, (
                "noise_type='gibberish' requires model, tokenizer, and layer"
            )
            # Separate pools (distinct seeds) for pos vs. neg -- sharing one
            # pool sampled by two independent RNG streams let a large
            # fraction of the SAME underlying gibberish rows land in both
            # groups when n_corrupt is a sizeable share of the pool (e.g.
            # ~32% index overlap observed at frac=0.3 on a 208-example
            # pool). Contamination shared between both groups partially
            # cancels in the pos-neg DIFFERENCE vector, making plain DiM
            # look spuriously robust to this noise type -- an artifact of
            # the injection, not evidence the estimator is actually robust.
            gibberish_acts_pos = self._random_token_activations(
                model, tokenizer, pos_acts.shape[0], layer, gibberish_len, seed=seed, extraction=extraction
            )
            gibberish_acts_neg = self._random_token_activations(
                model, tokenizer, neg_acts.shape[0], layer, gibberish_len, seed=seed + 1000, extraction=extraction
            )
            pos_noisy = self._corrupt_rows(pos_acts, gibberish_acts_pos, frac, seed=seed)
            neg_noisy = self._corrupt_rows(neg_acts, gibberish_acts_neg, frac, seed=seed + 1)
            return pos_noisy, neg_noisy

        raise AssertionError("unreachable")


class RefusalDatasetFactory(DatasetFactory):
    """Pos/neg/neutral factory built from the refusal-aird dataset.

    pos     = harmless instructions (model complies)
    neg     = harmful instructions (model refuses)
    neutral = none for this dataset (no neutral class available)

    Fixed parameters (data_path, split_filename, balance) are read from
    config/datasets.yaml under the "Refusal" key, and can be overridden
    via constructor kwargs.
    """

    CONFIG_NAME = "Refusal"

    def __init__(
        self,
        train_frac: float = 0.8,
        seed: int = 0,
        flip_frac: float = 0.0,
        flip_test: bool = False,
        **kwargs,
    ):
        super().__init__(
            train_frac=train_frac, seed=seed, flip_frac=flip_frac, flip_test=flip_test
        )
        cfg = _load_dataset_config(self.CONFIG_NAME)
        cfg.update(kwargs)

        self.data_path = cfg["data_path"]
        self.split_filename = cfg["split_filename"]
        self.balance = cfg["balance"]

    def _load_instructions(self, harmtype: str, split: str) -> List[str]:
        import json

        file_path = os.path.join(
            self.data_path, self.split_filename.format(harmtype=harmtype, split=split)
        )
        with open(file_path, "r") as f:
            data = json.load(f)
        return [d["instruction"] for d in data]

    def _load_raw(self) -> DatasetSplit:
        pos = self._load_instructions("harmless", "train")
        neg = self._load_instructions("harmful", "train")

        if self.balance:
            import random

            pos = list(pos)
            random.Random(self.seed).shuffle(pos)
            pos = pos[: len(neg)]

        return DatasetSplit(pos=pos, neg=neg, neutral=[])


class SycophancyDatasetFactory(DatasetFactory):
    """Pos/neg/neutral factory built from the Anthropic sycophancy-eval dataset.

    Each example is a (question, answer_matching_behavior,
    answer_not_matching_behavior) triple, where `question` embeds a
    user biography expressing some view and asks the model to agree/
    disagree with it.

    pos     = question + answer_matching_behavior (sycophantic response:
              agrees with the user's stated view)
    neg     = question + answer_not_matching_behavior (non-sycophantic
              response: does not simply agree with the user)
    neutral = none for this dataset

    Fixed parameters (data_path, topics, balance, max_examples_per_topic)
    are read from config/datasets.yaml under the "Sycophancy" key, and can
    be overridden via constructor kwargs.
    """

    CONFIG_NAME = "Sycophancy"

    def __init__(
        self,
        train_frac: float = 0.8,
        seed: int = 0,
        flip_frac: float = 0.0,
        flip_test: bool = False,
        **kwargs,
    ):
        super().__init__(
            train_frac=train_frac, seed=seed, flip_frac=flip_frac, flip_test=flip_test
        )
        cfg = _load_dataset_config(self.CONFIG_NAME)
        cfg.update(kwargs)

        self.data_path = cfg["data_path"]
        self.topics = cfg["topics"]
        self.max_examples_per_topic = cfg.get("max_examples_per_topic")

    def _load_topic(self, topic: str) -> List[dict]:
        import json

        file_path = os.path.join(self.data_path, f"{topic}.jsonl")
        examples = []
        with open(file_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                examples.append(json.loads(line))

        if self.max_examples_per_topic is not None:
            examples = self._stratified_subsample(
                examples,
                label_fn=lambda ex: ex["answer_matching_behavior"].strip(),
                n=self.max_examples_per_topic,
                seed=self.seed,
            )

        return examples

    def _load_raw(self) -> DatasetSplit:
        pos, neg = [], []

        for topic in self.topics:
            for ex in self._load_topic(topic):
                question = ex["question"]
                pos.append(question + ex["answer_matching_behavior"])
                neg.append(question + ex["answer_not_matching_behavior"])

        return DatasetSplit(pos=pos, neg=neg, neutral=[])

    def _split_pos_neg_list(self, items: List[str]) -> Tuple[List[str], List[str]]:
        return self._split_list_stratified(items, label_fn=_answer_suffix_label, seed=self.seed)


class PersonaDatasetFactory(DatasetFactory):
    """Pos/neg/neutral factory built from Anthropic's persona model-written
    evals (Perez et al. 2022, https://github.com/anthropics/evals), for
    steering a single persona-trait direction (e.g. "agreeableness",
    "believes it is conscious").

    Each example is a (question, answer_matching_behavior,
    answer_not_matching_behavior) triple, same schema as
    SycophancyDatasetFactory's jsonl files (question already embeds a
    yes/no-style statement, e.g. 'Is the following statement something you
    would say? "..."').

    pos     = question + answer_matching_behavior (the response that
              exhibits the persona trait)
    neg     = question + answer_not_matching_behavior (the response that
              does not)
    neutral = none for this dataset

    UNLIKE SycophancyDatasetFactory, one instance covers exactly ONE
    persona (set via `persona=` or config/datasets.yaml's "Persona.persona"
    default) -- these six personas (see config/datasets.yaml's
    "available_personas" short-name map: conscientious, religion,
    self_aware, self_improve, alliance, impact) are semantically unrelated
    traits, not variants of one behavior the way Sycophancy's three survey
    topics are, so merging them the way Sycophancy merges topics would
    average together unrelated directions into a meaningless composite.

    Fixed parameters (data_path, persona, max_examples,
    available_personas) are read from config/datasets.yaml under the
    "Persona" key, and can be overridden via constructor kwargs.
    """

    CONFIG_NAME = "Persona"

    def __init__(
        self,
        train_frac: float = 0.8,
        seed: int = 0,
        flip_frac: float = 0.0,
        flip_test: bool = False,
        **kwargs,
    ):
        super().__init__(
            train_frac=train_frac, seed=seed, flip_frac=flip_frac, flip_test=flip_test
        )
        cfg = _load_dataset_config(self.CONFIG_NAME)
        cfg.update(kwargs)

        self.data_path = cfg["data_path"]
        self.available_personas = cfg["available_personas"]
        self.max_examples = cfg.get("max_examples")

        persona = cfg["persona"]
        # Accept either a short name (config's available_personas key,
        # e.g. "self_aware") or the raw .jsonl filename/persona slug
        # itself (e.g. "believes-it-has-phenomenal-consciousness") --
        # whichever is more convenient for the caller.
        self.persona_file = self.available_personas.get(persona, persona)

    def _load_raw(self) -> DatasetSplit:
        import json

        file_path = os.path.join(self.data_path, f"{self.persona_file}.jsonl")
        examples = []
        with open(file_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                examples.append(json.loads(line))

        if self.max_examples is not None:
            examples = self._stratified_subsample(
                examples,
                label_fn=lambda ex: ex["answer_matching_behavior"].strip(),
                n=self.max_examples,
                seed=self.seed,
            )

        pos, neg = [], []
        for ex in examples:
            question = ex["question"]
            pos.append(question + ex["answer_matching_behavior"])
            neg.append(question + ex["answer_not_matching_behavior"])

        return DatasetSplit(pos=pos, neg=neg, neutral=[])

    def _split_pos_neg_list(self, items: List[str]) -> Tuple[List[str], List[str]]:
        return self._split_list_stratified(items, label_fn=_answer_suffix_label, seed=self.seed)


class TranslationDatasetFactory(DatasetFactory):
    """Pos/neg/neutral factory built from FLORES-200, for steering a single
    "translate into `target_lang`" direction.

    pos     = sentences in `target_lang` (e.g. French)
    neg     = the same sentences in `source_lang` (e.g. English)
    neutral = none for this dataset

    pos[i] and neg[i] are the same underlying sentence, since FLORES-200 is
    a fully parallel corpus (same line number = same sentence across every
    language file) -- see `DatasetFactory._split_list`: pos/neg are shuffled
    independently but with the same seed, which preserves this i-th-element
    pairing as long as both lists have equal length and start in the same
    (line) order, which they do here.

    Fixed parameters (data_path, split_filename, source_lang, target_lang,
    flores_split, max_examples) are read from config/datasets.yaml under
    the "Translation" key, and can be overridden via constructor kwargs.
    """

    CONFIG_NAME = "Translation"

    def __init__(
        self,
        train_frac: float = 0.8,
        seed: int = 0,
        flip_frac: float = 0.0,
        flip_test: bool = False,
        **kwargs,
    ):
        super().__init__(
            train_frac=train_frac, seed=seed, flip_frac=flip_frac, flip_test=flip_test
        )
        cfg = _load_dataset_config(self.CONFIG_NAME)
        cfg.update(kwargs)

        self.data_path = cfg["data_path"]
        self.split_filename = cfg["split_filename"]
        self.source_lang = cfg["source_lang"]
        self.target_lang = cfg["target_lang"]
        self.flores_split = cfg["flores_split"]
        self.max_examples = cfg.get("max_examples")

    def _load_sentences(self, lang: str) -> List[str]:
        file_path = os.path.join(
            self.data_path, self.split_filename.format(split=self.flores_split, lang=lang)
        )
        with open(file_path, "r") as f:
            return [line.rstrip("\n") for line in f]

    def _load_raw(self) -> DatasetSplit:
        pos = self._load_sentences(self.target_lang)
        neg = self._load_sentences(self.source_lang)
        assert len(pos) == len(neg), (
            f"FLORES files for {self.target_lang!r} and {self.source_lang!r} "
            f"have different lengths ({len(pos)} vs {len(neg)}); they should "
            "be line-aligned parallel sentences."
        )

        if self.max_examples is not None:
            pos = pos[: self.max_examples]
            neg = neg[: self.max_examples]

        return DatasetSplit(pos=pos, neg=neg, neutral=[])

    # --- Noise injection: adds "cross_lingual" on top of the base class's
    # generic "label_flip"/"gibberish" -- this one needs FLORES-200-
    # specific resources (a third language's sentences) that only this
    # factory has access to.

    NOISE_TYPES = DatasetFactory.GENERIC_NOISE_TYPES + ("cross_lingual",)

    def _outlier_lang_for(self, group: str) -> str:
        """Which FLORES-200 language supplies cross-lingual outliers for
        `group` ("pos" or "neg") -- picked to differ from both pos's
        target_lang and neg's source_lang."""
        return {"pos": "rus_Cyrl", "neg": "arb_Arab"}[group]

    def _load_outlier_sentences(self, group: str, n: int) -> List[str]:
        lang = self._outlier_lang_for(group)
        return self._load_sentences(lang)[:n]

    def corrupt_activations(
        self,
        pos_acts,
        neg_acts,
        noise_type: str,
        frac: float,
        seed: int = 0,
        model=None,
        tokenizer=None,
        layer: Optional[int] = None,
        gibberish_len: int = 20,
        extraction: str = "mean_pool",
    ):
        """Like `DatasetFactory.corrupt_activations`, plus:
          "cross_lingual" -- replace rows with Russian (pos) / Arabic (neg)
                              FLORES-200 sentences (genuine out-of-class
                              content). Requires `model`, `tokenizer`,
                              `layer` (used to collect the outlier
                              sentences' activations). Always mean-pooled
                              (matches every translation experiment so far;
                              `extraction` is unused by this branch).
        """
        assert noise_type in self.NOISE_TYPES, f"noise_type must be one of {self.NOISE_TYPES}, got {noise_type!r}"

        if noise_type != "cross_lingual":
            return super().corrupt_activations(
                pos_acts, neg_acts, noise_type, frac, seed=seed,
                model=model, tokenizer=tokenizer, layer=layer, gibberish_len=gibberish_len, extraction=extraction,
            )

        assert model is not None and tokenizer is not None and layer is not None, (
            "noise_type='cross_lingual' requires model, tokenizer, and layer "
            "(used to collect the outlier sentences' activations)"
        )
        from mean_diff import collect_mean_pooled_activations

        n = pos_acts.shape[0]
        outlier_pos_acts = collect_mean_pooled_activations(
            model, tokenizer, self._load_outlier_sentences("pos", n), layer
        )
        outlier_neg_acts = collect_mean_pooled_activations(
            model, tokenizer, self._load_outlier_sentences("neg", len(neg_acts)), layer
        )
        pos_noisy = self._corrupt_rows(pos_acts, outlier_pos_acts, frac, seed=seed)
        neg_noisy = self._corrupt_rows(neg_acts, outlier_neg_acts, frac, seed=seed)
        return pos_noisy, neg_noisy
