# Global Evolutionary Refined Steering (GER-steer), from "Global
# Evolutionary Steering: Refining Activation Steering Control via
# Cross-Layer Consistency" (arXiv:2603.12298, Jiang, Yu, Wang & Hu).
#
# Structurally different from every estimator in mean_diff.py: those are
# all SINGLE-LAYER estimators (one pos/neg activation pair -> one direction
# at one layer). GER-steer needs EVERY layer's activation trajectory for
# the same sample pairs, and produces a refined direction PER LAYER (plus
# which top-k layers are worth steering at all) -- see
# collect_all_layers_mean_pooled_activations in mean_diff.py for the
# multi-layer collection this needs as input.
#
# Algorithm (paper's Section 3-4; equation numbers refer to the paper):
#   1. Evolutionary Velocity: for each sample x and layer l, the layer's
#      contribution to the residual stream is h_{l+1}(x) - h_l(x) (eq. in
#      S4.1) -- NOT the pos-neg difference yet, just how much layer l
#      itself changed the representation for this one sample.
#   2. Trajectory-length normalization: Z(x) = ||h_L(x) - h_0(x)||_2 + eps
#      (eq. 8) -- total embedding-to-output displacement, so layers that
#      happen to produce large updates on long/complex inputs don't
#      dominate purely due to that input's overall "distance traveled".
#   3. Normalized update: delta_l(x) = (h_{l+1}(x) - h_l(x)) / Z(x).
#   4. Per-pair semantic direction: g_{l,i} = delta_l(x_i^+) - delta_l(x_i^-)
#      (eq. 6) -- the instantaneous pos-vs-neg "evolutionary force" layer l
#      applies to pair i, in the same normalized units Z(x) puts every
#      sample on.
#   5. Unit-normalize each g_{l,i} (eq. 9) and stack every (layer, pair)
#      column into M in R^{d x NL} (eq. 10) -- a sample behaves as just
#      another "instance" alongside every layer's instances, not kept
#      separate per layer.
#   6. uglobal = top left singular vector of M (eq. 11) -- the single
#      direction every layer's every pair's semantic push agrees on most,
#      i.e. the "Global Evolutionary Direction" the paper's whole
#      perturbation-theory argument (Theorem 3.2/Corollary 3.3) is about
#      recovering from a noisy, layer-and-sample-heterogeneous pool.
#   7. Per-layer CAA direction v_raw^(l) = mean(h_l(pos)) - mean(h_l(neg))
#      (eq. 1) -- the ordinary single-layer mean-diff direction, exactly
#      what mean_diff.compute_mean_diff would give you at that layer.
#   8. Projection-based rectification (eq. 12-13): decompose v_raw^(l)
#      into its component along uglobal and the orthogonal residual, then
#      construct v_l* = normalize(v_raw^(l) + gamma * (v_raw^(l).uglobal) * uglobal)
#      -- adds an EXTRA push along uglobal, scaled by gamma and by how much
#      v_raw^(l) already agreed with uglobal (so layers whose raw direction
#      is nearly orthogonal to uglobal get almost no extra push -- the
#      paper's "natural decay" argument for why irrelevant layers are left
#      alone), leaving the orthogonal residual untouched.
#   9. Layer selection: the k layers with the LARGEST |v_raw^(l).uglobal|
#      (cosine-similarity-like relevance to uglobal) are the ones worth
#      steering at all -- the rest are left at alpha=0 (no intervention),
#      per the paper's "number of steered layers k (selected via cosine
#      similarity to uglobal)" (Section 5, Hyperparameter Sensitivity).
#
# Paper's calibrated hyperparameters (Section 5 / Appendix C): gamma=3.5
# for Qwen2.5-7B and Gemma-2-9B-it, gamma=2.5 for Llama-3.1-8B-Instruct;
# k=26 for Qwen (L=28 layers) -- i.e. roughly 0.93*L; k scaled by each
# model's depth for Llama (L=32) and Gemma (L=42) in the paper's own
# sensitivity analysis. GER_STEER_HPARAMS below carries these forward
# (k expressed as a target FRACTION of L, not a fixed count, so it
# transfers to any model depth) -- see that dict's docstring for sourcing
# notes on any entry inferred rather than read verbatim from the paper.

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch


# gamma, k_fraction (k = round(k_fraction * L)) per model, taken from the
# paper's Section 5 / Appendix C.2 ("we adopt gamma=3.5 for Qwen/Gemma and
# gamma=2.5 for Llama-3.1, k=26 (Qwen, L=28)"). k_fraction for
# Qwen2.5-7B-Instruct is read directly (26/28); Llama-3.1-8B-Instruct and
# Gemma-2-9B-it's k values are NOT given verbatim in the excerpted text --
# their k_fraction here assumes the SAME 26/28 ratio scales with model
# depth (the paper's own framing: "k values are scaled according to each
# model's depth"), not a separately-reported per-model k. Recalibrate
# against Appendix C.2's full table if exact per-model k matters more than
# this scaling assumption.
GER_STEER_HPARAMS = {
    "Qwen/Qwen2.5-7B-Instruct": {"gamma": 3.5, "k_fraction": 26 / 28},
    "meta-llama/Llama-3.1-8B-Instruct": {"gamma": 2.5, "k_fraction": 26 / 28},
    "google/gemma-2-9b-it": {"gamma": 3.5, "k_fraction": 26 / 28},
}
DEFAULT_GER_STEER_HPARAMS = {"gamma": 3.5, "k_fraction": 26 / 28}

# Alpha grids calibrated empirically (NOT from the paper, which doesn't
# report per-model alpha scales): GER-steer sums alpha*direction across
# ~26-40 layers simultaneously, so a single-layer estimator's calibrated
# alpha (MODEL_LAYER_CONFIG.md) is orders of magnitude too large here --
# confirmed on Qwen, where alpha=65 (its single-layer plain/tau2/cosine
# range) already gives kl=8.9 and ppl=2.7M (total model collapse).
# Calibration method: exponential sweep on Sycophancy (noise_type=
# cross_behavior, frac=0.4, same corruption this repo's main sweep uses)
# via run_ger_steer.py's sweep_alphas, looking for the alpha RANGE where
# kl crosses from near-0 to past kl_threshold=1.0 nats -- see each grid's
# comment for the specific kl values observed at each alpha. Always
# include 0.0 (required by sweep_alphas/pick_best_alpha).
GER_STEER_ALPHA_GRIDS = {
    # kl: 0, 0.0004, 0.022, 0.21, 3.6 (alpha=14 already kl=11.9 -- past budget)
    "Qwen/Qwen2.5-7B-Instruct": [0.0, 8.0, 10.0, 12.0, 13.0],
    # kl: 0, 0.15, 1.48, 5.15, 8.54 -- narrowest transition of the three models,
    # consistent with MODEL_LAYER_CONFIG.md's single-layer finding that Llama's
    # alpha window is the tightest of the three (+-5 to 20 vs Qwen's 65-195)
    "meta-llama/Llama-3.1-8B-Instruct": [0.0, 0.3, 0.5, 0.7, 1.0],
    # kl: 0, 0.0005, 0.0225, 1.48, 11.17
    "google/gemma-2-9b-it": [0.0, 16.0, 24.0, 32.0, 40.0],
}
DEFAULT_GER_STEER_ALPHA_GRID = [0.0, 1.0, 2.0, 4.0, 8.0]  # uncalibrated fallback for any other model


def _evolutionary_velocity(acts: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """`acts`: [N, L+1, d] (one group's all-layer mean-pooled activations,
    see collect_all_layers_mean_pooled_activations). Returns delta_l(x) =
    (h_{l+1}(x) - h_l(x)) / Z(x) for every sample and layer boundary, as
    [N, L, d] (L = acts.shape[1] - 1 layer-to-layer transitions).
    """
    n, n_layers_plus_1, d = acts.shape
    h0 = acts[:, 0, :]
    hL = acts[:, -1, :]
    z = (hL - h0).norm(dim=-1, keepdim=True) + eps  # [N, 1]

    velocity = acts[:, 1:, :] - acts[:, :-1, :]  # [N, L, d]
    return velocity / z.unsqueeze(1)  # broadcast [N,1,1] over [N,L,d]


def compute_global_evolutionary_direction(pos_acts: torch.Tensor, neg_acts: torch.Tensor) -> torch.Tensor:
    """Returns uglobal [d], the top left singular vector of the stacked,
    unit-normalized per-(layer,pair) semantic direction matrix (see module
    docstring's steps 1-6). `pos_acts`/`neg_acts`: [N, L+1, d] each, same N
    (paired samples -- same convention as mean_diff.py's paired-difference
    estimators: pos[i]/neg[i] must be a meaningful pair, e.g. random_pair'd
    if the dataset has no natural one).
    """
    assert pos_acts.shape == neg_acts.shape, (pos_acts.shape, neg_acts.shape)

    delta_pos = _evolutionary_velocity(pos_acts)  # [N, L, d]
    delta_neg = _evolutionary_velocity(neg_acts)  # [N, L, d]
    g = delta_pos - delta_neg  # [N, L, d]

    g = torch.nn.functional.normalize(g, dim=-1)  # unit-normalize each (layer, pair) column

    n, n_layers, d = g.shape
    M = g.permute(2, 1, 0).reshape(d, n_layers * n)  # [d, L*N]

    # full SVD is fine here: d is the hidden dim (~thousands), L*N is at
    # most a few thousand too -- not large enough to need truncated/
    # randomized SVD.
    U, _S, _Vh = torch.linalg.svd(M.double(), full_matrices=False)
    uglobal = U[:, 0].to(dtype=pos_acts.dtype)
    return torch.nn.functional.normalize(uglobal, dim=0)


def rectify_layer_direction(v_raw: torch.Tensor, uglobal: torch.Tensor, gamma: float) -> torch.Tensor:
    """One layer's refined direction (eq. 12-13): v* = normalize(v_raw +
    gamma * (v_raw . uglobal) * uglobal). Adds an extra push along
    uglobal, scaled by how much v_raw already agrees with it -- layers
    whose raw direction is nearly orthogonal to uglobal get almost no
    extra push, leaving the orthogonal residual untouched."""
    projection_coef = torch.dot(v_raw, uglobal)
    v_star = v_raw + gamma * projection_coef * uglobal
    return torch.nn.functional.normalize(v_star, dim=0)


@dataclass
class GERSteerResult:
    uglobal: torch.Tensor                 # [d]
    layer_directions: Dict[int, torch.Tensor]  # layer index (1..L, matching v_raw^(l)'s h_l) -> refined unit direction [d]
    layer_relevance: Dict[int, float]     # layer index -> |v_raw^(l) . uglobal| (cosine-similarity-like score used for top-k selection)
    selected_layers: List[int]            # the k layers with largest layer_relevance, sorted ascending by layer index
    gamma: float
    k: int


def ger_steer_directions(
    pos_acts: torch.Tensor, neg_acts: torch.Tensor,
    gamma: float, k_fraction: float,
) -> GERSteerResult:
    """Full GER-steer pipeline (module docstring's steps 1-9).

    `pos_acts`/`neg_acts`: [N, L+1, d] all-layer mean-pooled activations
    (collect_all_layers_mean_pooled_activations), same N (paired). Index 0
    along dim 1 is the embedding output h_0; index l (1<=l<=L) is decoder
    block l's output h_l.

    Returns a GERSteerResult whose `layer_directions`/`layer_relevance`/
    `selected_layers` are keyed by PYVENE's 0-indexed block/layer
    convention (build_steerer/build_multilayer_steerer's `layer=`, i.e.
    the same numbering mean_diff.py's collect_mean_pooled_activations
    uses) -- NOT this function's internal h_l numbering, which is
    1-indexed (h_l is pyvene layer l-1's output: pyvene layer 0 is the
    FIRST decoder block, whose output is h_1, since h_0 is the embedding
    output before any block runs). The mapping is applied once here so no
    caller needs to remember the off-by-one.

    Refined directions for EVERY layer are returned (so a caller can
    still inspect any layer), plus which top-k layers the paper's
    cosine-similarity-to-uglobal criterion selects for actual steering
    (`selected_layers`) -- apply alpha*layer_directions[l] only at those
    layers; layers not selected are left unsteered (alpha=0), per the
    module docstring's step 9.
    """
    n_layers = pos_acts.shape[1] - 1  # L (number of layer-to-layer transitions / block outputs h_1..h_L)
    k = max(1, round(k_fraction * n_layers))

    uglobal = compute_global_evolutionary_direction(pos_acts, neg_acts)

    layer_directions, layer_relevance = {}, {}
    for h_idx in range(1, n_layers + 1):  # h_1..h_L -- v_raw^(l) is CAA at layer l's OUTPUT (same convention as mean_diff.py's compute_mean_diff_pooled using block_output)
        pyvene_layer = h_idx - 1  # h_idx's producing block is pyvene's 0-indexed layer (h_idx - 1)
        v_raw = pos_acts[:, h_idx, :].mean(dim=0) - neg_acts[:, h_idx, :].mean(dim=0)
        layer_relevance[pyvene_layer] = torch.dot(v_raw, uglobal).abs().item()
        layer_directions[pyvene_layer] = rectify_layer_direction(v_raw, uglobal, gamma)

    selected_layers = sorted(
        sorted(layer_relevance, key=lambda l: layer_relevance[l], reverse=True)[:k]
    )

    return GERSteerResult(
        uglobal=uglobal, layer_directions=layer_directions, layer_relevance=layer_relevance,
        selected_layers=selected_layers, gamma=gamma, k=k,
    )
