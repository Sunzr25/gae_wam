"""Opt-in GeoEffect V3 scheduling, routing, and physical-anchor utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from .geometric_effect_alignment import GeometryEffectTargets
from .geometric_effect_v2 import FastTargetGeometryEffectTeacherV2


Tensor = torch.Tensor

VALID_GEO_SCHEDULES = {
    "from_start",
    "shared_prefix_staged",
    "gradient_coupling_staged",
}
VALID_GRADIENT_ROUTING_MODES = {"full", "effect_heads_only", "late_blocks"}


@dataclass(frozen=True)
class GeoScheduleDecision:
    """Resolved GeoEffect loss and backbone-coupling schedule."""

    multiplier: float
    stage: int
    progress: float
    stage1_steps: int
    ramp_steps: int
    backbone_coupling_alpha: float = 1.0


@dataclass(frozen=True)
class SharedPrefixCheckpointSpec:
    """Full-state checkpoint contract at the shared-prefix boundary."""

    step: int
    tag: str
    kind: str = "geoeffect_v3_shared_prefix"


def _ratio_steps(total_steps: int, ratio: float) -> int:
    if int(total_steps) <= 0:
        raise ValueError("total_steps must be positive.")
    if not 0.0 <= float(ratio) <= 1.0:
        raise ValueError("schedule ratios must lie in [0,1].")
    return int(int(total_steps) * float(ratio))


def resolve_geo_schedule(
    *,
    mode: str,
    step: int,
    total_steps: Optional[int],
    stage1_ratio: float = 0.20,
    geo_ramp_ratio: float = 0.20,
    coupling_ramp_ratio: float = 0.10,
    control_after_shared_prefix: bool = False,
) -> GeoScheduleDecision:
    """Resolve the V3 shared-prefix schedule without mutating model state."""

    schedule = str(mode).strip().lower()
    if schedule not in VALID_GEO_SCHEDULES:
        raise ValueError(
            f"geo schedule must be one of {sorted(VALID_GEO_SCHEDULES)}, "
            f"got {schedule!r}."
        )
    if int(step) < 0:
        raise ValueError("step must be non-negative.")
    if schedule == "from_start":
        return GeoScheduleDecision(1.0, 0, 0.0, 0, 0, 1.0)
    if total_steps is None or int(total_steps) <= 0:
        raise ValueError(
            f"{schedule} requires a positive total_steps value."
        )

    total = int(total_steps)
    stage1_steps = _ratio_steps(total, stage1_ratio)
    progress = min(max(int(step) / float(total), 0.0), 1.0)
    if schedule == "gradient_coupling_staged":
        if not 0.0 <= float(coupling_ramp_ratio) <= 1.0:
            raise ValueError("coupling_ramp_ratio must lie in [0,1].")
        if (
            float(stage1_ratio) + float(coupling_ramp_ratio)
            > 1.0 + 1.0e-9
        ):
            raise ValueError(
                "stage1_ratio + coupling_ramp_ratio must not exceed 1.0."
            )
        ramp_steps = _ratio_steps(total, coupling_ramp_ratio)
        if bool(control_after_shared_prefix) and int(step) >= stage1_steps:
            return GeoScheduleDecision(
                0.0, 4, progress, stage1_steps, ramp_steps, 0.0
            )
        if int(step) < stage1_steps:
            return GeoScheduleDecision(
                1.0, 1, progress, stage1_steps, ramp_steps, 0.0
            )
        if ramp_steps > 0 and int(step) < stage1_steps + ramp_steps:
            alpha = (int(step) - stage1_steps) / float(ramp_steps)
            return GeoScheduleDecision(
                1.0,
                2,
                progress,
                stage1_steps,
                ramp_steps,
                min(max(alpha, 0.0), 1.0),
            )
        return GeoScheduleDecision(
            1.0, 3, progress, stage1_steps, ramp_steps, 1.0
        )

    if float(stage1_ratio) + float(geo_ramp_ratio) > 1.0 + 1.0e-9:
        raise ValueError("stage1_ratio + geo_ramp_ratio must not exceed 1.0.")
    ramp_steps = _ratio_steps(total, geo_ramp_ratio)
    if int(step) < stage1_steps:
        return GeoScheduleDecision(
            0.0, 1, progress, stage1_steps, ramp_steps, 1.0
        )
    if ramp_steps > 0 and int(step) < stage1_steps + ramp_steps:
        multiplier = (int(step) - stage1_steps) / float(ramp_steps)
        return GeoScheduleDecision(
            min(max(multiplier, 0.0), 1.0),
            2,
            progress,
            stage1_steps,
            ramp_steps,
            1.0,
        )
    return GeoScheduleDecision(
        1.0, 3, progress, stage1_steps, ramp_steps, 1.0
    )


def resolve_shared_prefix_checkpoint_spec(
    *,
    mode: str,
    total_steps: int,
    stage1_ratio: float,
    enabled: bool,
) -> Optional[SharedPrefixCheckpointSpec]:
    """Return the explicitly named V3 full-state branch checkpoint."""

    schedule = str(mode).strip().lower()
    if not bool(enabled) or schedule not in {
        "shared_prefix_staged",
        "gradient_coupling_staged",
    }:
        return None
    step = _ratio_steps(int(total_steps), float(stage1_ratio))
    if step <= 0 or step >= int(total_steps):
        raise ValueError(
            "A reusable shared prefix must end strictly inside the training horizon."
        )
    if schedule == "gradient_coupling_staged":
        return SharedPrefixCheckpointSpec(
            step=step,
            tag=f"geoeffect_v3_1_heads_prefix_step{step:06d}",
            kind="geoeffect_v3_1_heads_prefix",
        )
    return SharedPrefixCheckpointSpec(
        step=step,
        tag=f"geoeffect_v3_shared_prefix_step{step:06d}",
        kind="geoeffect_v3_shared_prefix",
    )


def couple_geometric_effect_gradient(
    value: Tensor,
    backbone_coupling_alpha: float,
) -> Tensor:
    """Keep a feature's forward value while scaling only its upstream gradient."""

    alpha = float(backbone_coupling_alpha)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("backbone_coupling_alpha must lie in [0,1].")
    detached = value.detach()
    return detached + alpha * (value - detached)


def compute_3d_informativeness(
    delta_world: Tensor,
    *,
    validity: Tensor,
    motion_scale: float,
) -> Tensor:
    """Compute a parameter-free motion signal score for each 3D anchor."""

    if delta_world.ndim != 2 or delta_world.shape[-1] != 3:
        raise ValueError("delta_world must be [B,3].")
    if validity.shape != delta_world.shape[:1]:
        raise ValueError("validity must be [B].")
    if validity.dtype != torch.bool:
        raise TypeError("validity must have dtype bool.")
    if float(motion_scale) <= 0.0:
        raise ValueError("motion_scale must be positive.")
    safe_delta = torch.nan_to_num(
        delta_world.detach().float(), nan=0.0, posinf=0.0, neginf=0.0
    )
    information = (
        safe_delta.norm(dim=-1) / float(motion_scale)
    ).clamp(0.0, 1.0)
    return information * validity.detach().float()


def route_geometric_effect_inputs(
    *,
    mode: str,
    context_tokens: Tensor,
    edit_delta_tokens: Tensor,
    action_tokens: Tensor,
    backbone_coupling_alpha: float = 1.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Route only GeoEffect gradients; main ImageWAM losses are untouched."""

    routing = str(mode).strip().lower()
    if routing not in VALID_GRADIENT_ROUTING_MODES:
        raise ValueError(
            "gradient routing mode must be one of "
            f"{sorted(VALID_GRADIENT_ROUTING_MODES)}, got {routing!r}."
        )
    if routing == "effect_heads_only":


        return tuple(
            value.detach()
            for value in (context_tokens, edit_delta_tokens, action_tokens)
        )
    elif routing != "full":
        raise NotImplementedError(
            "gradient_routing.mode=late_blocks is reserved but not activated: "
            "the current FLUX.2 MoT produces endpoint/action outputs only after "
            "the complete joint stack, so a safe explicit late-layer boundary "
            "requires an architectural split. Parameter-name matching is not used."
        )
    return tuple(
        couple_geometric_effect_gradient(
            value, backbone_coupling_alpha
        )
        for value in (context_tokens, edit_delta_tokens, action_tokens)
    )


class FastTargetGeometryEffectTeacherV3(FastTargetGeometryEffectTeacherV2):
    """Fast V2 relative translation with informative physical-anchor weights."""

    def __init__(
        self,
        *,
        informativeness_motion_scale: Optional[float] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if informativeness_motion_scale is None:


            informativeness_motion_scale = float(self.xyz_scale.float().mean())
        if float(informativeness_motion_scale) <= 0.0:
            raise ValueError("informativeness_motion_scale must be positive.")
        self.informativeness_motion_scale = float(
            informativeness_motion_scale
        )

    @torch.no_grad()
    def forward(self, **kwargs) -> GeometryEffectTargets:
        targets = super().forward(**kwargs)
        values = targets.values.clone()
        weights = targets.weights.clone()
        validity = targets.validity.clone()
        three_d = targets.three_d_slice
        row_validity = validity[:, three_d].all(dim=-1)
        delta_world = values[:, three_d] * self.xyz_scale.to(
            device=values.device, dtype=values.dtype
        )[None]
        information = compute_3d_informativeness(
            delta_world,
            validity=row_validity,
            motion_scale=self.informativeness_motion_scale,
        )
        base_anchor_weight = weights[:, three_d].mean(dim=-1)
        weights[:, three_d] = weights[:, three_d] * information[:, None]

        valid_count = row_validity.float().sum().clamp_min(1.0)
        metrics = dict(targets.metrics)
        zero = values.sum() * 0.0
        metrics.update(
            {
                "teacher_version_fast_v3": zero + 1.0,
                "3d_valid_ratio": row_validity.float().mean(),
                "3d_teacher_confidence_mean": (
                    base_anchor_weight * row_validity.float()
                ).sum()
                / valid_count,
                "3d_informativeness_mean": (
                    information * row_validity.float()
                ).sum()
                / valid_count,
                "effective_3d_anchor_weight": weights[:, three_d].sum(),
                "informativeness_motion_scale_m": zero
                + self.informativeness_motion_scale,
            }
        )
        metrics["overall_weight_sum"] = weights.sum()
        return GeometryEffectTargets(
            values=values.detach(),
            weights=weights.detach(),
            validity=validity.detach(),
            two_d_dim=targets.two_d_dim,
            metrics={name: value.detach() for name, value in metrics.items()},
        )


__all__ = [
    "FastTargetGeometryEffectTeacherV3",
    "GeoScheduleDecision",
    "SharedPrefixCheckpointSpec",
    "VALID_GEO_SCHEDULES",
    "VALID_GRADIENT_ROUTING_MODES",
    "couple_geometric_effect_gradient",
    "compute_3d_informativeness",
    "resolve_geo_schedule",
    "resolve_shared_prefix_checkpoint_spec",
    "route_geometric_effect_inputs",
]
