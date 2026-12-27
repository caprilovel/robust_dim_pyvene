# Angular Steering, from "Angular Steering: Behavior Control via Rotation
# in Activation Space" (arXiv:2510.26243, Vu & Nguyen, NeurIPS 2025).
#
# A different kind of baseline than everything else in this repo: every
# estimator in mean_diff.py (plain DiM, geometry-median DiM, robust_dim,
# coordinate_median_of_means_dim) answers "how do we robustly ESTIMATE the
# behavior direction d from noisy pos/neg activations", and steering.py's
# AdditionIntervention answers "how do we APPLY a direction once we have
# it" via h' = h + alpha*d. Angular Steering is a baseline for that SECOND
# question only -- it takes an already-estimated direction d (e.g. this
# repo's compute_mean_diff) and argues that ROTATING h toward/away from d
# within a fixed 2D plane is a better application mechanism than additive
# steering, because it's norm-preserving and saturates at a finite angle
# instead of blowing up the residual-stream norm as |alpha| grows (see
# steering.py's module docstring on alpha having no universal scale --
# that calibration problem is exactly what this method sidesteps).
#
# Algorithm (paper's Section 4; equation numbers refer to the paper):
#   1. Candidate direction per extraction point: ordinary DiM,
#      d_feat^i = mean(h_harmful^i) - mean(h_harmless^i), computed at the
#      *normalized* activation (post-RMSNorm, final input token) at every
#      extraction point i (2 per transformer block: pre-attn, pre-MLP) --
#      see Section 4.4. This is just mean_diff.compute_mean_diff applied
#      per-layer to normalized rather than raw activations; this module
#      does not reimplement that collection, it expects the caller to
#      supply per-layer directions however they like (e.g. via
#      mean_diff.compute_mean_diff on normalized hidden states).
#   2. Direction selection (Section 4.4): of the M candidate directions,
#      pick the one most similar (by cosine) to the others on average --
#      the paper's automatic stand-in for hand-picking a layer. See
#      `select_feature_direction`.
#   3. Steering-plane selection (Section 4.5): run PCA over the M
#      candidate directions {d_feat^i}, take the first principal
#      component d_PC0 as the plane's second axis. The plane is
#      Span(d_feat, d_PC0), fixed across every layer the intervention is
#      applied at (fixed per Section 4.1 "stability": restricting the
#      rotation to one 2D subspace, chosen once, touches only two
#      directions in activation space and leaves everything else alone --
#      the opposite of additive steering, which pushes along d_feat at
#      EVERY intervened layer and can interact with whatever else lives
#      near that direction). See `select_steering_plane`.
#   4. Orthonormal basis (Section 4.6.1): b1 = d_feat (already unit),
#      b2 = normalize(d_PC0 - (d_PC0 . b1) b1) -- Gram-Schmidt against b1.
#   5. Rotation-by-offset-angle (Eqn. 1): for the full d_model-dim space,
#      R_phi^P = I - (b1 b1^T + b2 b2^T) + [b1 b2] R_phi [b1 b2]^T, where
#      R_phi is the ordinary 2D rotation matrix. The first term is the
#      identity on the (d_model-2)-dim orthogonal complement of the plane;
#      the second term rotates only the in-plane component.
#   6. Rotation-TO-a-target-angle theta (Eqn. 2): rather than rotating by
#      a fixed offset, the useful operation is "put h at angle theta from
#      b1 within the plane", regardless of h's own current angle. Project
#      h onto the plane, measure its current angle phi via atan2, then
#      apply the *offset* rotation (theta - phi). The paper shows this
#      simplifies (since the orthogonal-complement projection term is
#      norm-preserving and cancels) to:
#        h_steered = h - proj_P(h) + |proj_P(h)| * [b1 b2] R_theta [1 0]^T
#      i.e.: strip the in-plane component, keep the orthogonal part
#      untouched, and replace the in-plane part with a vector of the same
#      magnitude sitting at angle theta from b1 in the plane.
#   7. Adaptive variant (Eqn. 3): plain Eqn. 2 rotates EVERY activation to
#      angle theta, including ones that started out anti-aligned with
#      d_feat (e.g. genuinely harmless inputs in a refusal-steering setup)
#      -- wasteful and more likely to disturb unrelated features. Adaptive
#      Angular Steering gates the rotation on sign(proj_{d_feat}(h)): only
#      activations already positively aligned with the target feature get
#      rotated; others pass through unchanged.
#        h_steered = h + mask * (|proj_P(h)| * [b1 b2] R_theta [1 0]^T - proj_P(h))
#        mask = 1 if h . d_feat > 0 else 0
#
# theta is swept continuously in the paper's experiments (0-360 degrees,
# 10-degree steps) rather than fixed -- unlike additive steering's alpha,
# theta has a UNIVERSAL interpretation independent of model/layer: theta=0
# means "fully aligned with d_feat" (strongest target-behavior push),
# theta=180 means "fully anti-aligned" (strongest suppression), so no
# per-model/layer recalibration is needed (contrast steering.py's module
# docstring on alpha's scale varying ~1000x between gpt-neo-1.3B and
# Mistral-7B-v0.1).

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
import pyvene as pv


def select_feature_direction(candidate_directions: Sequence[torch.Tensor]) -> torch.Tensor:
    """Section 4.4 "Choosing One Feature Direction": of M per-layer DiM
    candidates (each a (d_model,) tensor, any norm), pick the one with the
    highest mean cosine similarity to all the others, then unit-normalize
    it. The paper's rationale: layers where the behavior direction is a
    stable, well-separated feature tend to agree with each other, so
    agreement is a proxy for "this candidate is a good approximation of
    the true feature direction" that doesn't require hand-picking a layer
    or scoring against held-out steering success.
    """
    assert len(candidate_directions) >= 2, "need >=2 candidates to score mutual similarity"
    stacked = torch.stack([d.float() for d in candidate_directions])  # (M, d_model)
    unit = torch.nn.functional.normalize(stacked, dim=-1)
    sim = unit @ unit.T  # (M, M)
    mean_sim = (sim.sum(dim=1) - 1.0) / (sim.shape[0] - 1)  # exclude self-similarity
    best_idx = int(mean_sim.argmax())
    return torch.nn.functional.normalize(stacked[best_idx], dim=-1)


def select_steering_plane(candidate_directions: Sequence[torch.Tensor], d_feat: torch.Tensor) -> torch.Tensor:
    """Section 4.5 "Selecting the Steering Plane": PCA over the M candidate
    directions, return the first principal component d_PC0 (unit-norm) to
    use as the plane's second axis alongside d_feat. `d_feat` is accepted
    only so its sign can orient d_PC0 consistently (PCA components have an
    arbitrary sign) -- flips d_PC0 to point into the same half-space as
    d_feat if the raw PCA output disagrees, so the resulting plane doesn't
    depend on an arbitrary SVD sign convention run-to-run.
    """
    stacked = torch.stack([d.float() for d in candidate_directions])  # (M, d_model)
    centered = stacked - stacked.mean(dim=0, keepdim=True)
    # Top right singular vector of the centered data == first principal component.
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    d_pc0 = torch.nn.functional.normalize(vh[0], dim=-1)
    if torch.dot(d_pc0, d_feat.float()) < 0:
        d_pc0 = -d_pc0
    return d_pc0


@dataclass
class SteeringPlane:
    """Orthonormal basis {b1, b2} of the fixed 2D steering plane (Eqn. 1's
    [b1 b2]), plus the raw d_feat it was built from. b1 == d_feat (already
    unit-norm); b2 is d_PC0 Gram-Schmidt'd against b1 so {b1, b2} is
    orthonormal per Section 4.6.1.
    """

    d_feat: torch.Tensor
    b1: torch.Tensor
    b2: torch.Tensor


def build_steering_plane(d_feat: torch.Tensor, d_pc0: torch.Tensor) -> SteeringPlane:
    d_feat = torch.nn.functional.normalize(d_feat.float(), dim=-1)
    b1 = d_feat
    b2 = d_pc0.float() - torch.dot(d_pc0.float(), b1) * b1
    b2 = torch.nn.functional.normalize(b2, dim=-1)
    return SteeringPlane(d_feat=d_feat, b1=b1, b2=b2)


def rotate_to_angle(h: torch.Tensor, plane: SteeringPlane, theta_degrees: float, adaptive: bool = False) -> torch.Tensor:
    """Eqn. 2 (adaptive=False) / Eqn. 3 (adaptive=True): rotate `h`'s
    component within `plane` to sit at angle `theta_degrees` from `b1`,
    leaving the orthogonal complement untouched. `h` is (..., d_model);
    `theta_degrees` measured from b1 toward b2.

    This is a pure-tensor reference implementation of the intervention
    math, independent of pyvene -- see `RotationIntervention` below for
    the pyvene-pluggable wrapper used during generation.
    """
    theta = torch.deg2rad(torch.as_tensor(theta_degrees, dtype=h.dtype, device=h.device))
    b1 = plane.b1.to(h.dtype).to(h.device)
    b2 = plane.b2.to(h.dtype).to(h.device)

    proj1 = (h * b1).sum(dim=-1, keepdim=True)
    proj2 = (h * b2).sum(dim=-1, keepdim=True)
    proj_P = proj1 * b1 + proj2 * b2
    proj_P_norm = torch.linalg.norm(proj_P, dim=-1, keepdim=True)

    target_in_plane = proj_P_norm * (torch.cos(theta) * b1 + torch.sin(theta) * b2)

    if not adaptive:
        return h - proj_P + target_in_plane

    mask = (proj1 > 0).to(h.dtype)
    return h + mask * (target_in_plane - proj_P)


class RotationIntervention(pv.BasisAgnosticIntervention):
    """pyvene Intervention wrapping `rotate_to_angle` for use with
    `pv.IntervenableModel`/`steerer.generate(...)`, as a drop-in
    alternative to steering.py's AdditionIntervention. `forward` ignores
    `source` entirely -- unlike additive steering, Angular Steering is a
    pure function of `base` (the plane and theta) rather than of some
    external source representation to add in, so there is nothing to pass
    via `source_representations` at call time; theta/plane are fixed at
    construction.
    """

    def __init__(self, plane: SteeringPlane, theta_degrees: float, adaptive: bool = True, **kwargs):
        kwargs.setdefault("keep_last_dim", True)
        super().__init__(**kwargs)
        self.plane = plane
        self.theta_degrees = theta_degrees
        self.adaptive = adaptive
        # pyvene's do_intervention flattens a 3D base_representation
        # (batch, num_unit/positions, d_model) to (batch, num_unit*d_model)
        # before calling forward() UNLESS the intervention is a
        # LocalistRepresentationIntervention (e.g. AdditionIntervention --
        # unaffected) or keep_last_dim is set. rotate_to_angle's dim=-1
        # ops would silently operate on the wrong (flattened) axis instead
        # of erroring the moment more than one position is intervened on
        # at once (num_unit>1) -- unlike steer_generate's per-token
        # intervene_on_prompt=False convention, which always has num_unit=1
        # per call and so never surfaces this (confirmed:
        # activation_transport.LinearActIntervention hit the exact same
        # pyvene behavior, but DID error there since its omega/beta have a
        # fixed length that the flattened shape no longer matches --
        # RotationIntervention has no such fixed-length tensor to trip on,
        # so a multi-position caller here would get silently WRONG results,
        # not a crash). keep_last_dim=True keeps `base` as
        # (batch, num_unit, d_model) so this is correct regardless of how
        # many positions are intervened on at once -- defensive, since no
        # current caller passes num_unit>1 to this intervention, but this
        # exact failure mode is how activation_transport.py's bug was found.
        #
        # pyvene's serial/parallel intervention dispatch "smart-jumps" (never
        # calls this intervention's setter, i.e. never applies it at all)
        # any key whose is_source_constant is False when called the way
        # this module's module docstring says to (source_representations=
        # None, no `sources` -- the only sensible call for an intervention
        # that ignores `source` entirely). Confirmed empirically (see
        # activation_transport.py's LinearActIntervention, which hit the
        # identical bug): steerer.generate(base=..., source_representations
        # =None, intervene_on_prompt=False) with is_source_constant left at
        # its default False produces output IDENTICAL to the unsteered
        # model at every theta, including theta=180 (maximal
        # anti-alignment) -- the rotation is silently never applied, not a
        # subtle numerical no-op. Setting is_source_constant=True forces
        # the setter to run unconditionally every call, which is exactly
        # right here since `source` is never used (forward ignores it).
        self.is_source_constant = True

    def forward(self, base, source, subspaces=None, **kwargs):
        return rotate_to_angle(base, self.plane, self.theta_degrees, adaptive=self.adaptive)

    def __str__(self):
        return f"RotationIntervention(theta={self.theta_degrees}, adaptive={self.adaptive})"


def build_rotation_steerer(
    model, layer: int, plane: SteeringPlane, theta_degrees: float,
    adaptive: bool = True, component: str = "block_output",
) -> pv.IntervenableModel:
    """Like steering.build_steerer, but for Angular Steering: wraps `model`
    so generation at `layer` rotates activations within `plane` to
    `theta_degrees` (Eqn. 2/3) instead of adding alpha*direction.
    """
    intervention = RotationIntervention(plane=plane, theta_degrees=theta_degrees, adaptive=adaptive)
    config = pv.IntervenableConfig(
        representations=[
            pv.RepresentationConfig(layer=layer, component=component, intervention=intervention)
        ]
    )
    return pv.IntervenableModel(config, model)


def build_multilayer_rotation_steerer(
    model, layers: List[int], planes_by_layer: Dict[int, SteeringPlane], theta_degrees: float,
    adaptive: bool = True, component: str = "block_output",
) -> pv.IntervenableModel:
    """Multi-layer analogue of build_rotation_steerer (mirrors
    steering.build_multilayer_steerer). Section 5 applies Adaptive Angular
    Steering "on every normalization module before each Attention and MLP
    layer" -- i.e. a SHARED theta across all intervened layers, each with
    its own plane (since d_feat/d_PC0 are extracted per-layer, Section
    4.4). `planes_by_layer` must have an entry for every layer in `layers`.
    """
    representations = []
    for layer in layers:
        intervention = RotationIntervention(plane=planes_by_layer[layer], theta_degrees=theta_degrees, adaptive=adaptive)
        representations.append(
            pv.RepresentationConfig(layer=layer, component=component, intervention=intervention)
        )
    return pv.IntervenableModel(pv.IntervenableConfig(representations=representations), model)
