"""Small, frozen-base oracle models for GeoBind-WAM identifiability gates."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


Tensor = torch.Tensor
TYPED_RELATION_METRIC_DIM = 32
TYPED_RELATION_VALIDITY_DIM = 8


def _finite_or_zero(value: Tensor, valid: Tensor) -> Tensor:
    """Mask invalid XYZ values without allowing NaNs through multiplication."""

    if value.shape[:-1] != valid.shape or value.shape[-1] != 3:
        raise ValueError(
            "XYZ and validity shapes must be [...,3] and [...], got "
            f"{tuple(value.shape)} and {tuple(valid.shape)}."
        )
    finite = torch.isfinite(value).all(dim=-1)
    safe_valid = valid.to(device=value.device, dtype=torch.bool) & finite
    return torch.where(safe_valid[..., None], value, torch.zeros_like(value))


def build_raw_xyz_features(
    raw_xyz: Tensor,
    raw_xyz_valid: Tensor,
    *,
    workspace_scale: Tensor | float = 1.0,
) -> Tensor:
    """Build the A0 absolute-XYZ control without attention or sample LayerNorm."""

    if raw_xyz.ndim != 3 or raw_xyz.shape[-1] != 3:
        raise ValueError(f"raw_xyz must be [N,R,3], got {tuple(raw_xyz.shape)}.")
    if raw_xyz_valid.shape != raw_xyz.shape[:2]:
        raise ValueError("raw_xyz_valid must have shape [N,R].")
    scale = torch.as_tensor(
        workspace_scale, device=raw_xyz.device, dtype=raw_xyz.dtype
    )
    if scale.ndim == 0:
        scale = scale.repeat(3)
    if scale.shape != (3,) or not bool(torch.isfinite(scale).all()) or bool(
        (scale <= 0).any()
    ):
        raise ValueError("workspace_scale must be a positive scalar or XYZ triplet.")
    valid = raw_xyz_valid.to(dtype=torch.bool) & torch.isfinite(raw_xyz).all(dim=-1)
    safe = _finite_or_zero(raw_xyz, valid) / scale
    return torch.cat(
        [safe.reshape(raw_xyz.shape[0], -1), valid.float()], dim=-1
    ).float()


def build_typed_relation_features(
    *,
    eef_xyz: Tensor,
    eef_valid: Tensor,
    manipuland_xyz: Tensor,
    manipuland_valid: Tensor,
    goal_xyz: Tensor,
    goal_valid: Tensor,
    manipuland_eef_assignment: Tensor,
    manipuland_goal_assignment: Tensor,
    workspace_scale: Tensor | float = 1.0,
) -> Tensor:
    """Build A1 typed ``EEF->manipuland`` and ``manipuland->goal`` edges."""

    tensors = (eef_xyz, manipuland_xyz, goal_xyz)
    if any(value.ndim != 3 or value.shape[1:] != (2, 3) for value in tensors):
        raise ValueError("EEF, manipuland, and goal XYZ must all be [N,2,3].")
    n = eef_xyz.shape[0]
    if any(value.shape[0] != n for value in tensors):
        raise ValueError("All XYZ tensors must have the same sample count.")
    masks = (eef_valid, manipuland_valid, goal_valid)
    if any(value.shape != (n, 2) for value in masks):
        raise ValueError("EEF, manipuland, and goal validity must all be [N,2].")
    for name, assignment in (
        ("manipuland_eef_assignment", manipuland_eef_assignment),
        ("manipuland_goal_assignment", manipuland_goal_assignment),
    ):
        if assignment.shape != (n, 2, 2):
            raise ValueError(f"{name} must have shape [N,2,2].")
        if not bool(torch.isfinite(assignment.float()).all()):
            raise ValueError(f"{name} must be finite.")
    scale = torch.as_tensor(
        workspace_scale, device=eef_xyz.device, dtype=eef_xyz.dtype
    )
    if scale.ndim == 0:
        scale = scale.repeat(3)
    if scale.shape != (3,) or not bool(torch.isfinite(scale).all()) or bool(
        (scale <= 0).any()
    ):
        raise ValueError("workspace_scale must be a positive scalar or XYZ triplet.")

    eef_mask = eef_valid.bool() & torch.isfinite(eef_xyz).all(dim=-1)
    manip_mask = manipuland_valid.bool() & torch.isfinite(manipuland_xyz).all(dim=-1)
    goal_mask = goal_valid.bool() & torch.isfinite(goal_xyz).all(dim=-1)
    eef = _finite_or_zero(eef_xyz, eef_mask)
    manip = _finite_or_zero(manipuland_xyz, manip_mask)
    goal = _finite_or_zero(goal_xyz, goal_mask)

    eef_to_manip_valid = (
        manip_mask[:, :, None]
        & eef_mask[:, None, :]
        & manipuland_eef_assignment.bool()
    )
    manip_to_goal_valid = (
        manip_mask[:, :, None]
        & goal_mask[:, None, :]
        & manipuland_goal_assignment.bool()
    )
    eef_to_manip = torch.where(
        eef_to_manip_valid[..., None],
        manip[:, :, None, :] - eef[:, None, :, :],
        torch.zeros((n, 2, 2, 3), device=manip.device, dtype=manip.dtype),
    )
    manip_to_goal = torch.where(
        manip_to_goal_valid[..., None],
        goal[:, None, :, :] - manip[:, :, None, :],
        torch.zeros((n, 2, 2, 3), device=manip.device, dtype=manip.dtype),
    )
    scaled_eef_to_manip = eef_to_manip / scale
    scaled_manip_to_goal = manip_to_goal / scale
    distances = torch.cat(
        [
            torch.linalg.vector_norm(scaled_eef_to_manip, dim=-1),
            torch.linalg.vector_norm(scaled_manip_to_goal, dim=-1),
        ],
        dim=-1,
    )
    validity = torch.cat(
        [eef_to_manip_valid.float(), manip_to_goal_valid.float()], dim=-1
    )
    features = [
        scaled_eef_to_manip.reshape(n, -1),
        scaled_manip_to_goal.reshape(n, -1),
        distances.reshape(n, -1).float(),
        validity.reshape(n, -1),
    ]
    encoded = torch.cat(features, dim=-1).float()
    expected_dim = TYPED_RELATION_METRIC_DIM + TYPED_RELATION_VALIDITY_DIM
    if encoded.shape[1] != expected_dim:
        raise RuntimeError(
            f"Typed relation layout changed: {encoded.shape[1]} != {expected_dim}."
        )
    return encoded


def keep_relation_metadata_only(relation: Tensor) -> Tensor:
    """Remove metric vectors/distances while preserving edge-validity metadata."""

    expected_dim = TYPED_RELATION_METRIC_DIM + TYPED_RELATION_VALIDITY_DIM
    if relation.ndim != 2 or relation.shape[1] != expected_dim:
        raise ValueError(f"relation must have shape [N,{expected_dim}].")
    output = relation.clone()
    output[:, :TYPED_RELATION_METRIC_DIM] = 0.0
    return output


def build_role_condition_features(
    gripper_state: Tensor,
    gripper_valid: Tensor,
    phase: Tensor | None = None,
) -> Tensor:
    """Build non-geometric conditioning kept outside the relation input."""

    if gripper_state.ndim != 2 or gripper_state.shape[1] != 2:
        raise ValueError("gripper_state must have shape [N,2].")
    n = gripper_state.shape[0]
    if gripper_valid.shape != (n, 2):
        raise ValueError("gripper_valid must have shape [N,2].")
    valid = gripper_valid.bool() & torch.isfinite(gripper_state)
    features = [
        torch.where(valid, gripper_state, torch.zeros_like(gripper_state)).float(),
        valid.float(),
    ]
    if phase is not None:
        if phase.shape not in ((n,), (n, 1)):
            raise ValueError("phase must have shape [N] or [N,1].")
        features.append(
            torch.nan_to_num(
                phase.reshape(n, 1).float(), nan=0.0, posinf=0.0, neginf=0.0
            )
        )
    return torch.cat(features, dim=-1)


def build_future_relation_delta(
    current_relation: Tensor,
    future_relation: Tensor,
    future_valid: Tensor,
) -> Tensor:
    """Build the optional A3 oracle feature with an explicit validity bit."""

    if current_relation.shape != future_relation.shape:
        raise ValueError("current_relation and future_relation must match.")
    if current_relation.ndim != 2:
        raise ValueError("relation tensors must have shape [N,F].")
    if future_valid.shape not in (
        (current_relation.shape[0],),
        (current_relation.shape[0], 1),
    ):
        raise ValueError("future_valid must have shape [N] or [N,1].")
    valid = future_valid.reshape(-1, 1).bool()
    finite = torch.isfinite(future_relation).all(dim=-1, keepdim=True)
    valid = valid & finite
    delta = torch.where(
        valid,
        torch.nan_to_num(future_relation - current_relation),
        torch.zeros_like(current_relation),
    )
    return torch.cat([delta.float(), valid.float()], dim=-1)


class ConditionalRelationResidual(nn.Module):
    """Predict a relation-dependent residual with an exact null fallback."""

    def __init__(
        self,
        *,
        context_dim: int,
        relation_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        for name, value in (
            ("context_dim", context_dim),
            ("relation_dim", relation_dim),
            ("action_dim", action_dim),
            ("hidden_dim", hidden_dim),
        ):
            if int(value) <= 0:
                raise ValueError(f"{name} must be positive.")
        self.context_projection = nn.Linear(context_dim, hidden_dim, bias=True)
        self.relation_projection = nn.Linear(relation_dim, hidden_dim, bias=False)
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim, bias=False),
        )

    def _conditional(self, context: Tensor, relation: Tensor) -> Tensor:
        return self.mlp(
            self.context_projection(context)
            + self.relation_projection(relation)
        )

    def forward(self, context: Tensor, relation: Tensor) -> Tensor:
        if context.ndim != 2 or relation.ndim != 2:
            raise ValueError("context and relation must both be rank-two tensors.")
        if context.shape[0] != relation.shape[0]:
            raise ValueError("context and relation batch sizes must match.")
        factual = self._conditional(context, relation)
        null = self._conditional(context, torch.zeros_like(relation))
        return factual - null


def symmetric_fixed_context_response(
    model: nn.Module,
    context: Tensor,
    relation: Tensor,
    pair_indices: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute pair response while preventing changed-context shortcuts."""

    if context.ndim != 2 or relation.ndim != 2:
        raise ValueError("context and relation must be rank two.")
    if context.shape[0] != relation.shape[0]:
        raise ValueError("context and relation sample counts must match.")
    if pair_indices.ndim != 2 or pair_indices.shape[1] != 2:
        raise ValueError("pair_indices must have shape [P,2].")
    if pair_indices.numel() and (
        int(pair_indices.min()) < 0 or int(pair_indices.max()) >= context.shape[0]
    ):
        raise ValueError("pair_indices contains an out-of-range sample index.")
    base_rows = pair_indices[:, 0]
    intervention_rows = pair_indices[:, 1]
    context_base = context[base_rows]
    context_intervention = context[intervention_rows]
    relation_base = relation[base_rows]
    relation_intervention = relation[intervention_rows]
    response_in_base_context = model(
        context_base, relation_intervention
    ) - model(context_base, relation_base)
    response_in_intervention_context = model(
        context_intervention, relation_intervention
    ) - model(context_intervention, relation_base)
    symmetric = 0.5 * (
        response_in_base_context + response_in_intervention_context
    )
    return symmetric, response_in_base_context, response_in_intervention_context


@dataclass(frozen=True)
class ResponseMetrics:
    """Metrics for one set of expert-replanned physical pairs."""

    cosine_mean: float
    cosine_coverage: float
    element_r2: float
    magnitude_r2: float
    pair_count: int


def paired_response_metrics(
    predicted_residual: Tensor,
    target_residual: Tensor,
    pair_indices: Tensor,
    *,
    eps: float = 1e-8,
) -> ResponseMetrics:
    """Compare residual differences on ``[P,2]`` matched interventions."""

    if predicted_residual.shape != target_residual.shape:
        raise ValueError("predicted_residual and target_residual must match.")
    if predicted_residual.ndim != 2:
        raise ValueError("residual tensors must have shape [N,A].")
    if pair_indices.ndim != 2 or pair_indices.shape[1] != 2:
        raise ValueError("pair_indices must have shape [P,2].")
    if pair_indices.numel() == 0:
        return ResponseMetrics(float("nan"), 0.0, float("nan"), float("nan"), 0)
    if int(pair_indices.min()) < 0 or int(pair_indices.max()) >= predicted_residual.shape[0]:
        raise ValueError("pair_indices contains an out-of-range sample index.")
    pred_delta = (
        predicted_residual[pair_indices[:, 1]]
        - predicted_residual[pair_indices[:, 0]]
    ).float()
    target_delta = (
        target_residual[pair_indices[:, 1]]
        - target_residual[pair_indices[:, 0]]
    ).float()
    return action_response_metrics(pred_delta, target_delta, eps=eps)


def action_response_metrics(
    predicted_delta: Tensor,
    target_delta: Tensor,
    *,
    eps: float = 1e-8,
) -> ResponseMetrics:
    """Score already-computed intervention action-response vectors."""

    if predicted_delta.shape != target_delta.shape:
        raise ValueError("predicted_delta and target_delta must match.")
    if predicted_delta.ndim != 2:
        raise ValueError("response deltas must have shape [P,A].")
    if predicted_delta.shape[0] == 0:
        return ResponseMetrics(float("nan"), 0.0, float("nan"), float("nan"), 0)
    pred_delta = predicted_delta.float()
    target_delta = target_delta.float()
    pred_norm = torch.linalg.vector_norm(pred_delta, dim=-1)
    target_norm = torch.linalg.vector_norm(target_delta, dim=-1)
    valid = torch.isfinite(pred_norm) & torch.isfinite(target_norm) & (target_norm > eps)
    cosine = torch.full_like(target_norm, torch.nan)
    cosine[valid] = (
        (pred_delta[valid] * target_delta[valid]).sum(dim=-1)
        / (pred_norm[valid].clamp_min(eps) * target_norm[valid])
    )

    def _r2(prediction: Tensor, target: Tensor) -> float:
        finite = torch.isfinite(prediction) & torch.isfinite(target)
        if int(finite.sum()) < 2:
            return float("nan")
        pred_f = prediction[finite]
        target_f = target[finite]
        denominator = ((target_f - target_f.mean()) ** 2).sum()
        if float(denominator) <= eps:
            return float("nan")
        return float(1.0 - ((pred_f - target_f) ** 2).sum() / denominator)

    return ResponseMetrics(
        cosine_mean=(float(torch.nanmean(cosine)) if bool(valid.any()) else float("nan")),
        cosine_coverage=float(valid.float().mean()),
        element_r2=_r2(pred_delta.reshape(-1), target_delta.reshape(-1)),
        magnitude_r2=_r2(pred_norm, target_norm),
        pair_count=int(predicted_delta.shape[0]),
    )
