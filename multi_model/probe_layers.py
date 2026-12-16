# Layer-selection probe: for a given (model, dataset), collects EVERY
# layer's hidden states in one forward pass per text (output_hidden_states=
# True), computes a plain mean-diff direction per layer on a train split,
# and reports held-out classification accuracy (pos vs. neg, by sign of the
# projection onto that layer's direction, threshold = train projection
# midpoint) -- a cheap proxy for "how linearly separable is this behavior
# at this layer," used to shortlist a handful of candidate layers before
# spending generation-time compute on steering sanity checks (see
# probe_and_select_layer.py).
#
# This does NOT replace steering validation -- a layer can score well on
# probe accuracy but steer poorly (wrong alpha scale, or collapse to
# gibberish before the behavior shift is visible) -- it only narrows
# ~30-40 layers down to a handful worth actually trying.

import random
from typing import List

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase


@torch.no_grad()
def collect_all_layers(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: List[str],
    extraction: str,
) -> torch.Tensor:
    """Returns [n_texts, n_layers, hidden_dim] (float32, CPU) -- every
    transformer block's output (hidden_states[1:], hidden_states[0] is the
    embedding layer and excluded since it precedes every block and is
    never a valid `layer` argument to pyvene's steering), pooled per
    `extraction` ("mean_pool" or "last_token", matching
    robustness/common.py's collect_for_extraction convention).
    """
    device = next(model.parameters()).device
    all_acts = []
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt").to(device)
        out = model(**inputs, output_hidden_states=True)
        # hidden_states: tuple of (n_layers+1) tensors, each [1, seq_len, hidden_dim]
        layers = out.hidden_states[1:]
        if extraction == "mean_pool":
            pooled = [h[0].mean(dim=0) for h in layers]
        elif extraction == "last_token":
            pooled = [h[0, -1] for h in layers]
        else:
            raise ValueError(extraction)
        all_acts.append(torch.stack(pooled).float().cpu())
    return torch.stack(all_acts)


def per_layer_holdout_accuracy(
    pos_acts: torch.Tensor,  # [n_pos, n_layers, hidden_dim]
    neg_acts: torch.Tensor,  # [n_neg, n_layers, hidden_dim]
    train_frac: float = 0.7,
    seed: int = 0,
) -> List[float]:
    """For each layer, fits a plain mean-diff direction on a random
    `train_frac` split of (pos_acts, neg_acts), then reports classification
    accuracy on the held-out remainder: project each held-out example onto
    the direction, threshold at the midpoint of the two train-class means'
    projections, predict pos if above. Returns one accuracy per layer."""
    n_pos, n_neg = pos_acts.shape[0], neg_acts.shape[0]
    n_layers = pos_acts.shape[1]
    rng = random.Random(seed)

    pos_idx = list(range(n_pos))
    neg_idx = list(range(n_neg))
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    n_pos_train = int(round(n_pos * train_frac))
    n_neg_train = int(round(n_neg * train_frac))
    pos_train_idx, pos_test_idx = pos_idx[:n_pos_train], pos_idx[n_pos_train:]
    neg_train_idx, neg_test_idx = neg_idx[:n_neg_train], neg_idx[n_neg_train:]

    accuracies = []
    for layer in range(n_layers):
        pos_train = pos_acts[pos_train_idx, layer]
        neg_train = neg_acts[neg_train_idx, layer]
        pos_test = pos_acts[pos_test_idx, layer]
        neg_test = neg_acts[neg_test_idx, layer]

        direction = pos_train.mean(dim=0) - neg_train.mean(dim=0)
        direction = torch.nn.functional.normalize(direction, dim=0)

        mid = 0.5 * ((pos_train @ direction).mean() + (neg_train @ direction).mean())

        pos_pred_correct = (pos_test @ direction > mid).float().sum().item()
        neg_pred_correct = (neg_test @ direction < mid).float().sum().item()
        n_test = len(pos_test_idx) + len(neg_test_idx)
        accuracies.append((pos_pred_correct + neg_pred_correct) / n_test)

    return accuracies


def probe_model_dataset(model, tokenizer, pos_texts, neg_texts, extraction, seed=0):
    """Runs the full probe: collects all-layer activations for pos_texts/
    neg_texts, then returns per-layer held-out accuracy. Returns
    (accuracies: List[float], indexed 0..n_layers-1 matching pyvene's
    `layer` convention directly)."""
    pos_acts = collect_all_layers(model, tokenizer, pos_texts, extraction)
    neg_acts = collect_all_layers(model, tokenizer, neg_texts, extraction)
    return per_layer_holdout_accuracy(pos_acts, neg_acts, seed=seed)
