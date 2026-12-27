# Linear-AcT (Linear Activation Transport), from "Controlling Language and
# Diffusion Models by Transporting Activations" (arXiv:2410.23054,
# Lopez-Paz et al.) -- a steering baseline structurally different from
# EVERY other method in this repo (mean_diff.py's estimators, ger_steer.py,
# angular_steering.py): those all learn/apply a single DIRECTION vector,
# either additively (h + alpha*d) or via rotation within a 2D plane. Linear-
# AcT instead learns a PER-DIMENSION affine map (one (omega_d, beta_d) pair
# per activation coordinate d) that transports the source (undesired-
# behavior) activation distribution toward the target (desired-behavior)
# distribution's marginal, coordinate by coordinate -- an approximation to
# the full (computationally intractable) multivariate optimal-transport map
# that treats each dimension's 1-D distribution independently (paper's
# Section 3, "Linear-AcT" -- see Definition 3.1 quoted in docstrings below).
#
# Algorithm (paper's Definition 3.1 -- the published equation's denominator
# is sum_i (b~^(i))^2, but that is a typo/OCR error in every secondary
# transcription checked: it fails a direct numerical check (fit on
# a~N(0,1), b~N(5,2), the published form's omega converges to
# sigma_a/sigma_b =0.5, i.e. it DEFORMS the source toward the WRONG scale,
# transported std 0.54 vs target std's actual 1.93), while the standard-
# OLS form with the denominator as sum_i (a~^(i))^2 (the only version
# consistent with minimizing sum_i (b^(i) - (omega*a^(i)+beta))^2 -- this
# IS the ordinary least-squares normal equation for regressing b on a) is
# the one that actually transports source to target (same numerical check:
# transported mean/std match the target distribution's to within sampling
# noise). Implemented here with the numerically-verified denominator, not
# the literal secondary-source transcription of the printed formula --
# anyone cross-checking against a PDF should re-derive/verify this exact
# equation against the primary source rather than trust either
# transcription at face value.
#   Given per-dimension samples A = (a^1..a^n) (source/undesired) and
#   B = (b^1..b^n) (target/desired) -- SAME n for both, NOT index-paired
#   (e.g. a^i and b^i need not come from the same prompt; what's paired is
#   RANK after sorting, the standard 1-D empirical-optimal-transport
#   construction) -- the per-dimension map is
#     T(a) := omega*a + beta
#   with
#     omega = sum_i( a~^(i) * b~^(i) ) / sum_i( (a~^(i))^2 )
#     beta  = m_b - omega * m_a
#   where m_a, m_b are the sample means, a^(i)/b^(i) are a/b SORTED in
#   increasing order, and a~^(i) = a^(i) - m_a, b~^(i) = b^(i) - m_b are
#   those sorted values recentered by their (unsorted) means. This is the
#   closed-form minimizer of sum_i (b^(i) - (omega*a^(i)+beta))^2 over
#   (omega, beta) -- i.e. ordinary least squares regression of sorted B on
#   sorted A, not a regression on the original (unsorted) pairing.
#
#   Strength control (paper's partial transport): a scalar lambda in [0,1]
#   interpolates between no intervention and the full map,
#     T(a, lambda) := (1-lambda)*a + lambda*T(a)
#   lambda=0 is an EXACT identity (no-op) -- unlike angular_steering's
#   theta=0 (a real rotation to alignment) or ger_steer's alpha=0 needing a
#   caller-side special case, this method's "unsteered" point is a true
#   structural no-op, directly comparable to the additive methods' alpha=0
#   in that one specific sense. Its lambda SCALE, however, is still not
#   comparable to alpha or theta -- see plot_soft_vote_vs_baselines_all.py's
#   module docstring on using KL(steered||unsteered) as the common x-axis
#   instead of any method's own raw strength parameter.
#
# Requires an UNPAIRED-OK, equal-size (pos, neg) sample -- unlike mean_diff.
# py's `lat_dim`, this does NOT need pos[i]/neg[i] to be a meaningful pair
# (the paper explicitly samples source/target independently; sorting only
# aligns RANKS, not original indices). If pos/neg have different counts,
# only the first min(n_pos, n_neg) of EACH (after independently sorting) are
# used -- the paper's n is a single shared sample size, not two.
#
# Applied per-layer at block_output (same intervention point as this
# repo's additive steerer -- see steering.py's build_steerer), one
# intervention per requested layer (the paper does sequential layer-by-
# layer estimation across the whole network for best fidelity, but a
# single intervened layer is a faithful, directly-comparable-to-every-
# other-method-in-this-repo instance of the same mechanism, matching how
# every additive estimator here is evaluated at one calibrated layer
# rather than network-wide).

from dataclasses import dataclass
from typing import Dict, List

import torch
import pyvene as pv


@dataclass
class LinearActParams:
    """Per-dimension (omega, beta), each a [d_model] tensor."""
    omega: torch.Tensor
    beta: torch.Tensor


def linear_act_fit(pos: torch.Tensor, neg: torch.Tensor, direction: str = "neg_to_pos") -> LinearActParams:
    """Fits Linear-AcT's per-dimension affine map (paper's Definition 3.1)
    from pos/neg activations -- NOT assumed to be index-paired (see module
    docstring); only sample SIZE needs to match, enforced here by
    truncating both to n = min(len(pos), len(neg)).

    `direction`: "neg_to_pos" (default) transports FROM the neg
    distribution TOWARD the pos distribution (A=neg, B=pos) -- matching
    this repo's convention that steering should push activations toward
    the "pos" class (e.g. refusal's pos_in=harmful, so steering transports
    harmless-leaning activations toward the harmful-behavior distribution,
    the same target every additive estimator's +alpha*direction pushes
    toward). "pos_to_neg" reverses it (A=pos, B=neg) -- the same relationship
    additive steering's negative alpha captures.

    Returns LinearActParams(omega, beta), each [d_model], fit independently
    per dimension (the "Linear" in Linear-AcT: full multivariate optimal
    transport is intractable at these dimensions, so each coordinate's 1-D
    marginal is transported independently -- paper's Section 3)."""
    n = min(pos.shape[0], neg.shape[0])
    if direction == "neg_to_pos":
        A, B = neg[:n], pos[:n]
    elif direction == "pos_to_neg":
        A, B = pos[:n], neg[:n]
    else:
        raise ValueError(f"direction must be 'neg_to_pos' or 'pos_to_neg', got {direction!r}")

    A = A.float()
    B = B.float()
    m_a = A.mean(dim=0)  # [d_model]
    m_b = B.mean(dim=0)

    A_sorted, _ = torch.sort(A, dim=0)
    B_sorted, _ = torch.sort(B, dim=0)
    A_tilde = A_sorted - m_a.unsqueeze(0)
    B_tilde = B_sorted - m_b.unsqueeze(0)

    numerator = (A_tilde * B_tilde).sum(dim=0)
    denominator = (A_tilde ** 2).sum(dim=0).clamp(min=1e-12)
    omega = numerator / denominator
    beta = m_b - omega * m_a

    return LinearActParams(omega=omega, beta=beta)


class LinearActIntervention(pv.BasisAgnosticIntervention):
    """pyvene Intervention applying Linear-AcT's per-dimension affine
    transport at strength lambda: h' = (1-lambda)*h + lambda*(omega*h +
    beta). Like angular_steering.py's RotationIntervention, this is a pure
    function of `base` and the (omega, beta, lambda) fixed at construction
    -- `forward` ignores `source` entirely, so there is nothing to pass via
    `source_representations` at call time (unlike additive steering)."""

    def __init__(self, omega: torch.Tensor, beta: torch.Tensor, lam: float, **kwargs):
        kwargs.setdefault("keep_last_dim", True)
        super().__init__(**kwargs)
        self.omega = omega
        self.beta = beta
        self.lam = lam
        # pyvene's do_intervention flattens a 3D base_representation
        # (batch, num_unit/positions, d_model) to (batch, num_unit*d_model)
        # before calling forward() UNLESS the intervention is a
        # LocalistRepresentationIntervention (e.g. AdditionIntervention --
        # unaffected) or keep_last_dim is set (modeling_utils.do_
        # intervention's "flatten"/"unflatten" branches) -- without it,
        # `omega`/`beta` ([d_model]) silently mismatch the flattened last
        # dimension (num_unit*d_model) the moment more than one position is
        # intervened on at once (e.g. mean_kl_over_continuation's whole-
        # continuation unit_locations, vs. steer_generate's single-position
        # convention where num_unit=1 made this invisible -- confirmed:
        # RuntimeError "size of tensor a (4096) must match size of tensor b
        # (131072)" with num_unit=32, 4096=hidden_size). keep_last_dim=True
        # keeps `base` as (batch, num_unit, d_model) so this per-dimension
        # affine map broadcasts against the correct (last) axis regardless
        # of how many positions are intervened on at once.
        # pyvene's serial/parallel intervention dispatch "smart-jumps" (skips
        # ever calling this intervention's setter at all) any key whose
        # `is_source_constant` is False AND that has no entry in
        # self.activations/no `sources` passed to generate()/forward() --
        # exactly our call pattern (source_representations=None, no
        # `sources`, since this intervention -- like angular_steering.py's
        # RotationIntervention -- is a pure function of `base` with nothing
        # to pass as a source at call time). Confirmed empirically: without
        # this flag, generate() with source_representations=None silently
        # never applies the intervention at ANY lambda (including lambda=1
        # with a huge beta), identical output to the unsteered model at
        # every strength -- this is NOT limited to LinearActIntervention,
        # the same smoke test reproduces on angular_steering.py's
        # RotationIntervention. Setting is_source_constant=True forces the
        # setter to run unconditionally every call, which is exactly right
        # here since the "source" is never used (forward ignores it).
        self.is_source_constant = True

    def forward(self, base, source, subspaces=None, **kwargs):
        omega = self.omega.to(base.dtype).to(base.device)
        beta = self.beta.to(base.dtype).to(base.device)
        transported = omega * base + beta
        return (1.0 - self.lam) * base + self.lam * transported

    def __str__(self):
        return f"LinearActIntervention(lambda={self.lam})"


def build_linear_act_steerer(
    model, layer: int, params: LinearActParams, lam: float, component: str = "block_output",
) -> pv.IntervenableModel:
    """Like steering.build_steerer / angular_steering.build_rotation_steerer,
    but for Linear-AcT: wraps `model` so generation at `layer` applies the
    per-dimension affine transport at strength `lam` instead of an additive
    push or a rotation."""
    intervention = LinearActIntervention(omega=params.omega, beta=params.beta, lam=lam)
    config = pv.IntervenableConfig(
        representations=[
            pv.RepresentationConfig(layer=layer, component=component, intervention=intervention)
        ]
    )
    return pv.IntervenableModel(config, model)


def build_multilayer_linear_act_steerer(
    model, layers: List[int], params_by_layer: Dict[int, LinearActParams], lam: float,
    component: str = "block_output",
) -> pv.IntervenableModel:
    """Multi-layer analogue of build_linear_act_steerer (mirrors
    angular_steering.build_multilayer_rotation_steerer) -- a SHARED lambda
    across all intervened layers, each with its own fitted (omega, beta).
    `params_by_layer` must have an entry for every layer in `layers`."""
    representations = []
    for layer in layers:
        p = params_by_layer[layer]
        intervention = LinearActIntervention(omega=p.omega, beta=p.beta, lam=lam)
        representations.append(
            pv.RepresentationConfig(layer=layer, component=component, intervention=intervention)
        )
    return pv.IntervenableModel(pv.IntervenableConfig(representations=representations), model)
