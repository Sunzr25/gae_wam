"""Training-only geometric effect binding for ImageWAM."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .distributed_reduction import ddp_global_weighted_mean
from .target_geometry import project_world_to_views
from .visual_hull_alignment import MaskVisualHullTeacher


Tensor = torch.Tensor


@dataclass
class GeometryEffectTargets:
    """Fixed-width target effect and confidence weights."""

    values: Tensor
    weights: Tensor
    validity: Tensor
    two_d_dim: int
    metrics: Dict[str, Tensor] = field(default_factory=dict)

    @property
    def effect_dim(self) -> int:
        return int(self.values.shape[-1])

    @property
    def three_d_slice(self) -> slice:
        return slice(self.two_d_dim, self.two_d_dim + 3)


@dataclass
class GeometricEffectOutput:
    """Predicted effects, scalar objective, and detached diagnostics."""

    edit_effect: Tensor
    action_effect: Tensor
    total_loss: Tensor
    losses: Dict[str, Tensor] = field(default_factory=dict)
    metrics: Dict[str, Tensor] = field(default_factory=dict)


def _require_shape(name: str, value: Tensor, shape: Sequence[int]) -> None:
    if tuple(value.shape) != tuple(shape):
        raise ValueError(
            f"{name} must have shape {tuple(shape)}, got {tuple(value.shape)}."
        )


def _finite_detached(name: str, value: Tensor) -> Tensor:
    detached = value.detach().float()
    if not bool(torch.isfinite(detached).all().item()):
        raise ValueError(f"{name} must contain only finite values.")
    return detached


class TargetGeometryEffectTeacher(nn.Module):
    """Measure target-object change from endpoint masks and calibration."""

    def __init__(
        self,
        *,
        max_views: int = 3,
        enable_3d: bool = True,
        xyz_scale: Sequence[float] = (0.20, 0.20, 0.20),
        min_mask_fraction: float = 1e-4,
        log_area_clip: float = 2.0,
        visual_hull_num_points: int = 8,
        visual_hull_ray_seeds: int = 16,
        visual_hull_depth_candidates: int = 64,
        visual_hull_depth_min: float = 0.10,
        visual_hull_depth_max: float = 2.00,
        visual_hull_mask_support_threshold: float = 0.10,
        visual_hull_foreground_threshold: float = 0.01,
        visual_hull_min_points_per_row: int = 2,
        visual_hull_parallax_sine_scale: float = 0.10,
        visual_hull_fallback_world_center: Sequence[float] = (0.0, 0.0, 0.5),
        three_d_cycle_consistency_scale: float = 0.0,
        three_d_cycle_min_confidence: float = 0.0,
        three_d_cycle_min_views: int = 2,
    ) -> None:
        super().__init__()
        if max_views < 1:
            raise ValueError("max_views must be positive.")
        if len(xyz_scale) != 3 or any(float(v) <= 0.0 for v in xyz_scale):
            raise ValueError("xyz_scale must contain three positive values.")
        if not 0.0 <= min_mask_fraction < 1.0:
            raise ValueError("min_mask_fraction must lie in [0,1).")
        if log_area_clip <= 0.0:
            raise ValueError("log_area_clip must be positive.")
        if three_d_cycle_consistency_scale < 0.0:
            raise ValueError(
                "three_d_cycle_consistency_scale must be non-negative."
            )
        if not 0.0 <= three_d_cycle_min_confidence <= 1.0:
            raise ValueError(
                "three_d_cycle_min_confidence must lie in [0,1]."
            )
        if three_d_cycle_min_views < 1:
            raise ValueError("three_d_cycle_min_views must be positive.")
        self.max_views = int(max_views)
        self.enable_3d = bool(enable_3d)
        self.min_mask_fraction = float(min_mask_fraction)
        self.log_area_clip = float(log_area_clip)
        self.three_d_cycle_consistency_scale = float(
            three_d_cycle_consistency_scale
        )
        self.three_d_cycle_min_confidence = float(
            three_d_cycle_min_confidence
        )
        self.three_d_cycle_min_views = int(three_d_cycle_min_views)
        self.register_buffer(
            "xyz_scale",
            torch.as_tensor(xyz_scale, dtype=torch.float32),
            persistent=False,
        )
        self.visual_hull_teacher = MaskVisualHullTeacher(
            num_points=visual_hull_num_points,
            ray_seeds=visual_hull_ray_seeds,
            depth_candidates=visual_hull_depth_candidates,
            depth_min=visual_hull_depth_min,
            depth_max=visual_hull_depth_max,
            mask_support_threshold=visual_hull_mask_support_threshold,
            foreground_threshold=visual_hull_foreground_threshold,
            min_points_per_row=visual_hull_min_points_per_row,
            parallax_sine_scale=visual_hull_parallax_sine_scale,
            fallback_world_center=visual_hull_fallback_world_center,
        )

    @property
    def two_d_dim(self) -> int:
        return 3 * self.max_views

    @property
    def effect_dim(self) -> int:
        return self.two_d_dim + 3

    def _mask_moments(
        self,
        masks: Tensor,
        mask_validity: Tensor,
        mask_confidence: Tensor,
        view_validity: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        batch, views, _, height, width = masks.shape
        safe_masks = torch.nan_to_num(
            masks.detach().float(), nan=0.0, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)
        mass = safe_masks[:, :, 0].sum(dim=(-2, -1))
        fraction = mass / float(height * width)
        xs = torch.linspace(-1.0, 1.0, width, device=masks.device)
        ys = torch.linspace(-1.0, 1.0, height, device=masks.device)
        centroid_x = (
            safe_masks[:, :, 0] * xs.view(1, 1, 1, width)
        ).sum(dim=(-2, -1)) / mass.clamp_min(1e-6)
        centroid_y = (
            safe_masks[:, :, 0] * ys.view(1, 1, height, 1)
        ).sum(dim=(-2, -1)) / mass.clamp_min(1e-6)
        log_area = fraction.clamp_min(1e-6).log()
        moments = torch.stack((centroid_x, centroid_y, log_area), dim=-1)

        eligible = (
            mask_validity.detach()
            & view_validity.detach()
            & (fraction >= self.min_mask_fraction)
        )
        confidence = torch.nan_to_num(
            mask_confidence.detach().float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)
        confidence = confidence * eligible.float()
        moments = torch.where(
            eligible[..., None], moments, torch.zeros_like(moments)
        )
        return moments, eligible, confidence

    @staticmethod
    def _weighted_centroid(output) -> tuple[Tensor, Tensor, Tensor]:
        validity = output.point_validity.detach()
        confidence = torch.nan_to_num(
            output.point_confidence.detach().float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)
        weights = validity.float() * confidence
        weight_sum = weights.sum(dim=1)
        centroid = (
            output.xyz_world.detach().float() * weights[..., None]
        ).sum(dim=1) / weight_sum[:, None].clamp_min(1e-6)
        row_valid = validity.any(dim=1) & (weight_sum > 1e-6)
        point_count = validity.float().sum(dim=1)
        mean_confidence = weight_sum / point_count.clamp_min(1.0)


        coverage = (point_count / float(validity.shape[1])).clamp(0.0, 1.0)
        row_confidence = mean_confidence * coverage.sqrt()
        centroid = torch.where(
            row_valid[:, None], centroid, torch.zeros_like(centroid)
        )
        return centroid, row_valid, row_confidence.clamp(0.0, 1.0)

    @staticmethod
    def _validate_inputs(
        *,
        current_masks: Tensor,
        endpoint_masks: Tensor,
        current_mask_validity: Tensor,
        endpoint_mask_validity: Tensor,
        current_mask_confidence: Tensor,
        endpoint_mask_confidence: Tensor,
        current_view_validity: Tensor,
        endpoint_view_validity: Tensor,
        current_intrinsics: Tensor | None,
        endpoint_intrinsics: Tensor | None,
        current_world_to_camera: Tensor | None,
        endpoint_world_to_camera: Tensor | None,
        current_image_sizes: Tensor | None,
        endpoint_image_sizes: Tensor | None,
        require_geometry: bool,
    ) -> tuple[int, int]:
        if current_masks.ndim != 5 or current_masks.shape[2] != 1:
            raise ValueError("current_masks must be [B,V,1,H,W].")
        if endpoint_masks.shape != current_masks.shape:
            raise ValueError("endpoint_masks must match current_masks.")
        batch, views = int(current_masks.shape[0]), int(current_masks.shape[1])
        expected: dict[str, tuple[int, ...]] = {
            "current_mask_validity": (batch, views),
            "endpoint_mask_validity": (batch, views),
            "current_mask_confidence": (batch, views),
            "endpoint_mask_confidence": (batch, views),
            "current_view_validity": (batch, views),
            "endpoint_view_validity": (batch, views),
        }
        if require_geometry:
            expected.update(
                {
                    "current_intrinsics": (batch, views, 3, 3),
                    "endpoint_intrinsics": (batch, views, 3, 3),
                    "current_world_to_camera": (batch, views, 4, 4),
                    "endpoint_world_to_camera": (batch, views, 4, 4),
                    "current_image_sizes": (batch, views, 2),
                    "endpoint_image_sizes": (batch, views, 2),
                }
            )
        values = locals()
        for name, shape in expected.items():
            value = values[name]
            if value is None:
                raise ValueError(f"3D effect teacher requires {name}.")
            _require_shape(name, value, shape)
            if value.device != current_masks.device:
                raise ValueError("all geometry-effect teacher inputs must share a device.")
        for name in (
            "current_mask_validity",
            "endpoint_mask_validity",
            "current_view_validity",
            "endpoint_view_validity",
        ):
            if values[name].dtype != torch.bool:
                raise TypeError(f"{name} must have dtype bool.")
        return batch, views

    @torch.no_grad()
    def forward(
        self,
        *,
        current_masks: Tensor,
        endpoint_masks: Tensor,
        current_mask_validity: Tensor,
        endpoint_mask_validity: Tensor,
        current_mask_confidence: Tensor,
        endpoint_mask_confidence: Tensor,
        current_intrinsics: Tensor | None = None,
        endpoint_intrinsics: Tensor | None = None,
        current_world_to_camera: Tensor | None = None,
        endpoint_world_to_camera: Tensor | None = None,
        current_image_sizes: Tensor | None = None,
        endpoint_image_sizes: Tensor | None = None,
        current_view_validity: Tensor | None = None,
        endpoint_view_validity: Tensor | None = None,
    ) -> GeometryEffectTargets:
        geometry_inputs = {
            "current_intrinsics": current_intrinsics,
            "endpoint_intrinsics": endpoint_intrinsics,
            "current_world_to_camera": current_world_to_camera,
            "endpoint_world_to_camera": endpoint_world_to_camera,
            "current_image_sizes": current_image_sizes,
            "endpoint_image_sizes": endpoint_image_sizes,
            "current_view_validity": current_view_validity,
            "endpoint_view_validity": endpoint_view_validity,
        }
        if self.enable_3d:
            missing = [
                name for name, value in geometry_inputs.items() if value is None
            ]
            if missing:
                raise ValueError(
                    "3D effect teacher requires calibrated views; "
                    f"missing={missing}."
                )
        else:


            if current_view_validity is None:
                current_view_validity = current_mask_validity
            if endpoint_view_validity is None:
                endpoint_view_validity = endpoint_mask_validity

        batch, views = self._validate_inputs(
            current_masks=current_masks,
            endpoint_masks=endpoint_masks,
            current_mask_validity=current_mask_validity,
            endpoint_mask_validity=endpoint_mask_validity,
            current_mask_confidence=current_mask_confidence,
            endpoint_mask_confidence=endpoint_mask_confidence,
            current_intrinsics=current_intrinsics,
            endpoint_intrinsics=endpoint_intrinsics,
            current_world_to_camera=current_world_to_camera,
            endpoint_world_to_camera=endpoint_world_to_camera,
            current_image_sizes=current_image_sizes,
            endpoint_image_sizes=endpoint_image_sizes,
            current_view_validity=current_view_validity,
            endpoint_view_validity=endpoint_view_validity,
            require_geometry=self.enable_3d,
        )
        if views > self.max_views:
            raise ValueError(
                f"received {views} views but max_views={self.max_views}."
            )

        current_moments, current_valid, current_confidence = self._mask_moments(
            current_masks,
            current_mask_validity,
            current_mask_confidence,
            current_view_validity,
        )
        endpoint_moments, endpoint_valid, endpoint_confidence = self._mask_moments(
            endpoint_masks,
            endpoint_mask_validity,
            endpoint_mask_confidence,
            endpoint_view_validity,
        )
        pair_valid = current_valid & endpoint_valid
        pair_confidence = torch.minimum(
            current_confidence, endpoint_confidence
        ) * pair_valid.float()
        delta_2d = endpoint_moments - current_moments
        delta_2d[..., 2].clamp_(
            -self.log_area_clip, self.log_area_clip
        )
        delta_2d = torch.where(
            pair_valid[..., None], delta_2d, torch.zeros_like(delta_2d)
        )

        padded_values = current_masks.new_zeros(
            batch, self.max_views, 3, dtype=torch.float32
        )
        padded_weights = current_masks.new_zeros(
            batch, self.max_views, 3, dtype=torch.float32
        )
        padded_validity = torch.zeros(
            batch,
            self.max_views,
            3,
            device=current_masks.device,
            dtype=torch.bool,
        )
        padded_values[:, :views] = delta_2d
        padded_weights[:, :views] = pair_confidence[..., None]
        padded_validity[:, :views] = pair_valid[..., None]

        values_3d = current_masks.new_zeros(batch, 3, dtype=torch.float32)
        weights_3d = current_masks.new_zeros(batch, 3, dtype=torch.float32)
        validity_3d = torch.zeros(
            batch, 3, device=current_masks.device, dtype=torch.bool
        )
        metrics: Dict[str, Tensor] = {
            "two_d_pair_valid_fraction": pair_valid.float().mean(),
            "two_d_pair_mean_confidence": pair_confidence.sum()
            / pair_valid.float().sum().clamp_min(1.0),
            "three_d_enabled": torch.tensor(
                float(self.enable_3d), device=current_masks.device
            ),
        }

        if self.enable_3d:
            current_hull = self.visual_hull_teacher(
                target_masks=current_masks,
                mask_validity=current_mask_validity,
                mask_confidence=current_mask_confidence,
                intrinsics=current_intrinsics,
                world_to_camera=current_world_to_camera,
                image_sizes=current_image_sizes,
                view_validity=current_view_validity,
            )
            endpoint_hull = self.visual_hull_teacher(
                target_masks=endpoint_masks,
                mask_validity=endpoint_mask_validity,
                mask_confidence=endpoint_mask_confidence,
                intrinsics=endpoint_intrinsics,
                world_to_camera=endpoint_world_to_camera,
                image_sizes=endpoint_image_sizes,
                view_validity=endpoint_view_validity,
            )
            current_centroid, current_row_valid, current_row_conf = (
                self._weighted_centroid(current_hull)
            )
            endpoint_centroid, endpoint_row_valid, endpoint_row_conf = (
                self._weighted_centroid(endpoint_hull)
            )
            row_valid = current_row_valid & endpoint_row_valid
            pre_cycle_row_valid = row_valid.clone()
            row_confidence = torch.minimum(
                current_row_conf, endpoint_row_conf
            ) * row_valid.float()

            cycle_enabled = self.three_d_cycle_consistency_scale > 0.0
            cycle_error = torch.zeros_like(row_confidence)
            cycle_confidence = torch.ones_like(row_confidence)
            cycle_view_count = torch.zeros_like(row_confidence)
            cycle_candidate = torch.zeros_like(row_valid)
            if cycle_enabled:
                _, current_grid, current_depth = project_world_to_views(
                    current_centroid[:, None],
                    current_intrinsics,
                    current_world_to_camera,
                    current_image_sizes,
                )
                _, endpoint_grid, endpoint_depth = project_world_to_views(
                    endpoint_centroid[:, None],
                    endpoint_intrinsics,
                    endpoint_world_to_camera,
                    endpoint_image_sizes,
                )
                projected_delta = (
                    endpoint_grid[:, :, 0] - current_grid[:, :, 0]
                )
                observed_delta = delta_2d[..., :2]
                view_error = (projected_delta - observed_delta).norm(dim=-1)
                cycle_view_valid = (
                    pair_valid
                    & torch.isfinite(view_error)
                    & (current_depth[:, :, 0] > 1.0e-2)
                    & (endpoint_depth[:, :, 0] > 1.0e-2)
                )
                cycle_view_weight = (
                    pair_confidence * cycle_view_valid.float()
                )
                cycle_weight_sum = cycle_view_weight.sum(dim=1)
                cycle_view_count = cycle_view_valid.float().sum(dim=1)
                cycle_error = (
                    view_error * cycle_view_weight
                ).sum(dim=1) / cycle_weight_sum.clamp_min(1.0e-6)
                scale = self.three_d_cycle_consistency_scale
                view_cycle_confidence = torch.exp(
                    -0.5 * (view_error / scale).square()
                )
                cycle_confidence = (
                    view_cycle_confidence * cycle_view_weight
                ).sum(dim=1) / cycle_weight_sum.clamp_min(1.0e-6)
                cycle_candidate = (
                    pre_cycle_row_valid
                    & (cycle_view_count >= self.three_d_cycle_min_views)
                    & (cycle_weight_sum > 1.0e-6)
                )
                cycle_eligible = (
                    cycle_candidate
                    & (
                        cycle_confidence
                        >= self.three_d_cycle_min_confidence
                    )
                )
                row_valid = row_valid & cycle_eligible
                row_confidence = (
                    row_confidence
                    * cycle_confidence
                    * row_valid.float()
                )

            values_3d = (
                (endpoint_centroid - current_centroid)
                / self.xyz_scale.to(device=current_masks.device)[None]
            )
            values_3d = torch.where(
                row_valid[:, None], values_3d, torch.zeros_like(values_3d)
            )
            weights_3d = row_confidence[:, None].expand(-1, 3).clone()
            validity_3d = row_valid[:, None].expand(-1, 3).clone()
            metrics["three_d_pair_valid_fraction"] = row_valid.float().mean()
            metrics["three_d_pair_mean_confidence"] = row_confidence.sum() / (
                row_valid.float().sum().clamp_min(1.0)
            )
            metrics["three_d_cycle_enabled"] = torch.tensor(
                float(cycle_enabled), device=current_masks.device
            )
            cycle_metric_valid = cycle_candidate
            metrics["three_d_cycle_error_normalized"] = (
                cycle_error * cycle_metric_valid.float()
            ).sum() / cycle_metric_valid.float().sum().clamp_min(1.0)
            metrics["three_d_cycle_mean_confidence"] = (
                cycle_confidence * cycle_metric_valid.float()
            ).sum() / cycle_metric_valid.float().sum().clamp_min(1.0)
            metrics["three_d_cycle_mean_view_count"] = (
                cycle_view_count * cycle_metric_valid.float()
            ).sum() / cycle_metric_valid.float().sum().clamp_min(1.0)
            metrics["three_d_cycle_candidate_valid_fraction"] = (
                cycle_candidate.float().mean()
            )
            metrics["three_d_cycle_retained_fraction"] = (
                row_valid.float().sum()
                / pre_cycle_row_valid.float().sum().clamp_min(1.0)
            )
            for prefix, hull in (
                ("current_hull", current_hull),
                ("endpoint_hull", endpoint_hull),
            ):
                metrics.update(
                    {
                        f"{prefix}/{name}": value
                        for name, value in hull.metrics.items()
                    }
                )
        else:
            zero = values_3d.sum()
            metrics["three_d_pair_valid_fraction"] = zero
            metrics["three_d_pair_mean_confidence"] = zero
            metrics["three_d_cycle_enabled"] = zero
            metrics["three_d_cycle_error_normalized"] = zero
            metrics["three_d_cycle_mean_confidence"] = zero
            metrics["three_d_cycle_mean_view_count"] = zero
            metrics["three_d_cycle_candidate_valid_fraction"] = zero
            metrics["three_d_cycle_retained_fraction"] = zero

        values = torch.cat((padded_values.flatten(1), values_3d), dim=-1)
        weights = torch.cat((padded_weights.flatten(1), weights_3d), dim=-1)
        validity = torch.cat(
            (padded_validity.flatten(1), validity_3d), dim=-1
        )
        if tuple(values.shape) != (batch, self.effect_dim):
            raise RuntimeError("geometry-effect teacher produced an invalid width.")
        if not bool(torch.isfinite(values).all().item()):
            raise RuntimeError("geometry-effect teacher values must be finite.")
        metrics["overall_valid_fraction"] = validity.float().mean()
        metrics["overall_weight_sum"] = weights.sum()
        return GeometryEffectTargets(
            values=values.detach(),
            weights=weights.detach(),
            validity=validity.detach(),
            two_d_dim=self.two_d_dim,
            metrics={name: value.detach() for name, value in metrics.items()},
        )


class MaskedAttentionPool(nn.Module):
    """Pool a variable-width sequence while failing closed on empty rows."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        if input_dim < 1:
            raise ValueError("input_dim must be positive.")
        self.input_dim = int(input_dim)
        self.score = nn.Linear(input_dim, 1, bias=False)

    def forward(self, tokens: Tensor, validity: Optional[Tensor] = None) -> Tensor:
        if tokens.ndim != 3 or tokens.shape[-1] != self.input_dim:
            raise ValueError(
                f"tokens must be [B,N,{self.input_dim}], got {tuple(tokens.shape)}."
            )
        if validity is None:
            validity = torch.ones(
                tokens.shape[:2], device=tokens.device, dtype=torch.bool
            )
        _require_shape("validity", validity, tokens.shape[:2])
        if validity.dtype != torch.bool:
            raise TypeError("validity must have dtype bool.")
        compute_tokens = tokens.to(dtype=self.score.weight.dtype)
        scores = self.score(compute_tokens).squeeze(-1)
        scores = scores.masked_fill(~validity, -1e4)
        attention = torch.softmax(scores, dim=1) * validity.float()
        attention = attention / attention.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return torch.einsum(
            "bn,bnd->bd", attention.to(dtype=compute_tokens.dtype), compute_tokens
        )


class ConditionalDifferenceEffectHead(nn.Module):
    """Predict an effect that is structurally required to depend on a branch."""

    def __init__(
        self,
        *,
        context_dim: int,
        condition_dim: int,
        effect_dim: int,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        for name, value in (
            ("context_dim", context_dim),
            ("condition_dim", condition_dim),
            ("effect_dim", effect_dim),
            ("hidden_dim", hidden_dim),
        ):
            if int(value) < 1:
                raise ValueError(f"{name} must be positive.")
        self.context_pool = MaskedAttentionPool(context_dim)
        self.condition_pool = MaskedAttentionPool(condition_dim)
        self.context_encoder = nn.Sequential(
            nn.LayerNorm(context_dim),
            nn.Linear(context_dim, hidden_dim),
            nn.SiLU(),
        )
        self.condition_norm = nn.LayerNorm(condition_dim)
        self.condition_projection = nn.Linear(condition_dim, hidden_dim)


        self.condition_scale_projection = nn.Linear(
            1, hidden_dim, bias=False
        )
        self.predictor = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, effect_dim),
        )

    def forward(
        self,
        *,
        context_tokens: Tensor,
        condition_tokens: Tensor,
        context_validity: Optional[Tensor] = None,
        condition_validity: Optional[Tensor] = None,
    ) -> Tensor:
        context = self.context_pool(context_tokens, context_validity)
        condition = self.condition_pool(condition_tokens, condition_validity)
        encoded_context = self.context_encoder(context)

        def _encode_condition(value: Tensor) -> Tensor:
            log_rms = torch.log1p(
                value.float().square().mean(dim=-1, keepdim=True).sqrt()
            ).to(dtype=value.dtype)
            return F.silu(
                self.condition_projection(self.condition_norm(value))
                + self.condition_scale_projection(log_rms)
            )

        encoded_condition = _encode_condition(condition)
        encoded_null = _encode_condition(torch.zeros_like(condition))
        conditional = self.predictor(
            torch.cat((encoded_context, encoded_condition), dim=-1)
        )
        null = self.predictor(
            torch.cat((encoded_context, encoded_null), dim=-1)
        )
        return conditional - null


class GeometricEffectAlignment(nn.Module):
    """Bind predicted endpoint edit and action through a shared effect."""

    def __init__(
        self,
        *,
        context_dim: int,
        edit_dim: int,
        action_dim: int,
        effect_dim: int,
        hidden_dim: int = 256,
        edit_weight: float = 1.0,
        action_weight: float = 1.0,
        agreement_weight: float = 0.5,
        shuffled_action_weight: float = 0.0,
        shuffled_action_margin: float = 0.05,
        shuffled_target_min_distance: float = 0.05,
        huber_beta: float = 0.10,
        detach_context: bool = True,
        global_reduction_enabled: bool = False,
        reliability_ema_decay: float = 0.95,
    ) -> None:
        super().__init__()
        for name, value in (
            ("edit_weight", edit_weight),
            ("action_weight", action_weight),
            ("agreement_weight", agreement_weight),
            ("shuffled_action_weight", shuffled_action_weight),
            ("shuffled_action_margin", shuffled_action_margin),
            ("shuffled_target_min_distance", shuffled_target_min_distance),
        ):
            if float(value) < 0.0:
                raise ValueError(f"{name} must be non-negative.")
        if huber_beta <= 0.0:
            raise ValueError("huber_beta must be positive.")
        if not 0.0 <= float(reliability_ema_decay) < 1.0:
            raise ValueError("reliability_ema_decay must lie in [0,1).")
        self.effect_dim = int(effect_dim)
        self.edit_head = ConditionalDifferenceEffectHead(
            context_dim=context_dim,
            condition_dim=edit_dim,
            effect_dim=effect_dim,
            hidden_dim=hidden_dim,
        )
        self.action_head = ConditionalDifferenceEffectHead(
            context_dim=context_dim,
            condition_dim=action_dim,
            effect_dim=effect_dim,
            hidden_dim=hidden_dim,
        )
        self.edit_weight = float(edit_weight)
        self.action_weight = float(action_weight)
        self.agreement_weight = float(agreement_weight)
        self.shuffled_action_weight = float(shuffled_action_weight)
        self.shuffled_action_margin = float(shuffled_action_margin)
        self.shuffled_target_min_distance = float(
            shuffled_target_min_distance
        )
        self.huber_beta = float(huber_beta)
        self.detach_context = bool(detach_context)
        self.global_reduction_enabled = bool(global_reduction_enabled)
        self.reliability_ema_decay = float(reliability_ema_decay)


        self.register_buffer(
            "edit_teacher_loss_ema",
            torch.tensor(0.0, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "action_teacher_loss_ema",
            torch.tensor(0.0, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "reliability_ema_initialized",
            torch.tensor(False, dtype=torch.bool),
            persistent=False,
        )

    def _weighted_mean(self, values: Tensor, weights: Tensor) -> Tensor:
        return ddp_global_weighted_mean(
            values.float(),
            weights.detach().float(),
            enabled=self.global_reduction_enabled,
        )

    def _element_error(self, prediction: Tensor, target: Tensor) -> Tensor:
        return F.smooth_l1_loss(
            prediction.float(),
            target.detach().float(),
            reduction="none",
            beta=self.huber_beta,
        )

    def forward_direct_alignment(
        self,
        *,
        context_tokens: Tensor,
        edit_delta_tokens: Tensor,
        action_tokens: Tensor,
        context_validity: Optional[Tensor] = None,
        edit_validity: Optional[Tensor] = None,
        action_validity: Optional[Tensor] = None,
        sample_weight: Optional[Tensor] = None,
    ) -> GeometricEffectOutput:
        """Align paired edit/action effects without any geometric teacher."""

        if context_tokens.ndim != 3 or edit_delta_tokens.ndim != 3:
            raise ValueError("context_tokens and edit_delta_tokens must be [B,N,D].")
        if action_tokens.ndim != 3:
            raise ValueError("action_tokens must be [B,H,A].")
        batch = int(context_tokens.shape[0])
        if edit_delta_tokens.shape[0] != batch or action_tokens.shape[0] != batch:
            raise ValueError("all effect branches must share a batch axis.")
        if sample_weight is None:
            sample_weight = torch.ones(
                batch, device=context_tokens.device, dtype=torch.float32
            )
        _require_shape("sample_weight", sample_weight, (batch,))
        sample_weight = torch.nan_to_num(
            sample_weight.detach().float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)
        weights = sample_weight[:, None].expand(batch, self.effect_dim)

        context_for_heads = (
            context_tokens.detach() if self.detach_context else context_tokens
        )
        edit_effect = self.edit_head(
            context_tokens=context_for_heads,
            condition_tokens=edit_delta_tokens,
            context_validity=context_validity,
            condition_validity=edit_validity,
        )
        action_effect = self.action_head(
            context_tokens=context_for_heads,
            condition_tokens=action_tokens,
            context_validity=context_validity,
            condition_validity=action_validity,
        )
        agreement_error = self._element_error(
            edit_effect, action_effect.detach()
        ) + self._element_error(action_effect, edit_effect.detach())
        agreement_error = 0.5 * agreement_error
        agreement_loss = self._weighted_mean(agreement_error, weights)
        total = self.agreement_weight * agreement_loss
        losses = {
            "direct_edit_action_agreement": agreement_loss,
            "geometric_effect_total": total,
        }
        with torch.no_grad():
            metrics: Dict[str, Tensor] = {
                "teacher_enabled": agreement_loss.detach() * 0.0,
                "weight_sum": weights.sum(),
                "valid_fraction": (weights > 0).float().mean(),
                "edit_effect_abs_mean": edit_effect.abs().mean(),
                "action_effect_abs_mean": action_effect.abs().mean(),
                "edit_effect_rms": edit_effect.float().square().mean().sqrt(),
                "action_effect_rms": action_effect.float().square().mean().sqrt(),
                "edit_action_abs_disagreement": self._weighted_mean(
                    (edit_effect - action_effect).abs(), weights
                ),
            }
            metrics.update(
                {
                    f"loss/{name}": value.detach()
                    for name, value in losses.items()
                }
            )
            if not all(
                bool(torch.isfinite(value).all().item())
                for value in metrics.values()
            ):
                raise RuntimeError("direct-alignment diagnostics must remain finite.")
        return GeometricEffectOutput(
            edit_effect=edit_effect,
            action_effect=action_effect,
            total_loss=total,
            losses=losses,
            metrics=metrics,
        )

    def forward(
        self,
        *,
        context_tokens: Tensor,
        edit_delta_tokens: Tensor,
        action_tokens: Tensor,
        targets: GeometryEffectTargets,
        context_validity: Optional[Tensor] = None,
        edit_validity: Optional[Tensor] = None,
        action_validity: Optional[Tensor] = None,
        sample_weight: Optional[Tensor] = None,
        geo_loss_mode: str = "current",
        alignment_mode: str = "current_symmetric",
    ) -> GeometricEffectOutput:
        geo_loss_mode = str(geo_loss_mode).strip().lower()
        alignment_mode = str(alignment_mode).strip().lower()
        valid_geo_loss_modes = {
            "current",
            "full_grounded_alignment",
            "shared_anchor",
        }
        valid_alignment_modes = {
            "current_symmetric",
            "none",
            "symmetric",
            "edit_to_action",
            "reliability_gated",
        }
        if geo_loss_mode not in valid_geo_loss_modes:
            raise ValueError(
                "geo_loss_mode must be one of "
                f"{sorted(valid_geo_loss_modes)}, "
                f"got {geo_loss_mode!r}."
            )
        if alignment_mode not in valid_alignment_modes:
            raise ValueError(
                "alignment_mode must be one of "
                f"{sorted(valid_alignment_modes)}, got {alignment_mode!r}."
            )
        if context_tokens.ndim != 3 or edit_delta_tokens.ndim != 3:
            raise ValueError("context_tokens and edit_delta_tokens must be [B,N,D].")
        if action_tokens.ndim != 3:
            raise ValueError("action_tokens must be [B,H,A].")
        batch = int(context_tokens.shape[0])
        if edit_delta_tokens.shape[0] != batch or action_tokens.shape[0] != batch:
            raise ValueError("all effect branches must share a batch axis.")
        _require_shape("targets.values", targets.values, (batch, self.effect_dim))
        _require_shape("targets.weights", targets.weights, (batch, self.effect_dim))
        _require_shape("targets.validity", targets.validity, (batch, self.effect_dim))
        if targets.validity.dtype != torch.bool:
            raise TypeError("targets.validity must have dtype bool.")
        target_values = _finite_detached("targets.values", targets.values)
        target_weights = torch.nan_to_num(
            targets.weights.detach().float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)
        target_weights = target_weights * targets.validity.detach().float()
        if sample_weight is None:
            sample_weight = torch.ones(
                batch, device=context_tokens.device, dtype=torch.float32
            )
        _require_shape("sample_weight", sample_weight, (batch,))
        sample_weight = torch.nan_to_num(
            sample_weight.detach().float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)
        weights = target_weights * sample_weight[:, None]

        context_for_heads = (
            context_tokens.detach() if self.detach_context else context_tokens
        )
        edit_effect = self.edit_head(
            context_tokens=context_for_heads,
            condition_tokens=edit_delta_tokens,
            context_validity=context_validity,
            condition_validity=edit_validity,
        )
        action_effect = self.action_head(
            context_tokens=context_for_heads,
            condition_tokens=action_tokens,
            context_validity=context_validity,
            condition_validity=action_validity,
        )
        edit_error = self._element_error(edit_effect, target_values)
        action_error = self._element_error(action_effect, target_values)
        agreement_error = self._element_error(
            edit_effect, action_effect.detach()
        ) + self._element_error(action_effect, edit_effect.detach())
        agreement_error = 0.5 * agreement_error
        edit_loss = self._weighted_mean(edit_error, weights)
        action_loss = self._weighted_mean(action_error, weights)
        agreement_loss = self._weighted_mean(agreement_error, weights)

        with torch.no_grad():
            if not bool(self.reliability_ema_initialized.item()):
                self.edit_teacher_loss_ema.copy_(edit_loss.detach().float())
                self.action_teacher_loss_ema.copy_(action_loss.detach().float())
                self.reliability_ema_initialized.fill_(True)
            else:
                decay = self.reliability_ema_decay
                self.edit_teacher_loss_ema.mul_(decay).add_(
                    edit_loss.detach().float(), alpha=1.0 - decay
                )
                self.action_teacher_loss_ema.mul_(decay).add_(
                    action_loss.detach().float(), alpha=1.0 - decay
                )

        if geo_loss_mode == "full_grounded_alignment":


            if alignment_mode not in {"none", "current_symmetric"}:
                raise ValueError(
                    "full_grounded_alignment already owns the pairwise term; "
                    "alignment.mode must be 'none' (or the compatibility "
                    "sentinel 'current_symmetric')."
                )
            resolved_alignment_mode = "symmetric"
        elif alignment_mode == "current_symmetric":


            resolved_alignment_mode = (
                "symmetric" if geo_loss_mode == "current" else "none"
            )
        else:
            resolved_alignment_mode = alignment_mode
        reliability_source = edit_loss.detach() * 0.0
        if resolved_alignment_mode == "none":
            optimized_alignment_loss = agreement_loss * 0.0
        elif resolved_alignment_mode == "symmetric":
            optimized_alignment_loss = agreement_loss
        elif resolved_alignment_mode == "edit_to_action":
            edit_to_action_error = self._element_error(
                action_effect, edit_effect.detach()
            )
            optimized_alignment_loss = self._weighted_mean(
                edit_to_action_error, weights
            )
            reliability_source = reliability_source + 1.0
        else:
            edit_is_more_reliable = bool(
                self.edit_teacher_loss_ema.item()
                <= self.action_teacher_loss_ema.item()
            )
            if edit_is_more_reliable:
                gated_error = self._element_error(
                    action_effect, edit_effect.detach()
                )
                reliability_source = reliability_source + 1.0
            else:
                gated_error = self._element_error(
                    edit_effect, action_effect.detach()
                )
                reliability_source = reliability_source - 1.0
            optimized_alignment_loss = self._weighted_mean(
                gated_error, weights
            )

        shuffled_loss = edit_loss * 0.0
        shuffled_error_gap = edit_loss.detach() * 0.0
        shuffle_active_fraction = edit_loss.detach() * 0.0
        if batch > 1:
            permutation = torch.roll(
                torch.arange(batch, device=action_tokens.device), shifts=1
            )
            shuffled_action = self.action_head(
                context_tokens=context_for_heads,
                condition_tokens=action_tokens[permutation],
                context_validity=context_validity,
                condition_validity=(
                    action_validity[permutation]
                    if action_validity is not None
                    else None
                ),
            )
            shuffled_error = self._element_error(
                shuffled_action, target_values
            )
            row_weight = weights.sum(dim=-1)
            correct_per_row = (action_error * weights).sum(dim=-1) / (
                row_weight.clamp_min(1e-6)
            )
            shuffled_per_row = (shuffled_error * weights).sum(dim=-1) / (
                row_weight.clamp_min(1e-6)
            )
            target_distance = (
                (target_values - target_values[permutation]).abs()
                * (target_weights * target_weights[permutation] > 0).float()
            ).sum(dim=-1)
            shuffle_valid = (
                (row_weight > 0)
                & (target_distance >= self.shuffled_target_min_distance)
            )
            shuffle_weights = shuffle_valid.float() * sample_weight
            shuffled_loss = self._weighted_mean(
                F.relu(
                    self.shuffled_action_margin
                    + correct_per_row
                    - shuffled_per_row
                ),
                shuffle_weights,
            )
            correct_mean = self._weighted_mean(
                correct_per_row.detach(), shuffle_weights
            )
            shuffled_mean = self._weighted_mean(
                shuffled_per_row.detach(), shuffle_weights
            )
            shuffled_error_gap = shuffled_mean - correct_mean
            shuffle_active_fraction = shuffle_valid.float().mean()


        total = (
            self.edit_weight * edit_loss
            + self.action_weight * action_loss
            + self.agreement_weight * optimized_alignment_loss
            + self.shuffled_action_weight * shuffled_loss
        )
        losses = {
            "edit_teacher": edit_loss,
            "action_teacher": action_loss,
            "edit_action_agreement": optimized_alignment_loss,
            "shuffled_action_ranking": shuffled_loss,
            "geometric_effect_total": total,
            "geo_edit_to_teacher": edit_loss,
            "geo_action_to_teacher": action_loss,
        }
        two_d_dim = int(targets.two_d_dim)
        if two_d_dim < 0 or two_d_dim > self.effect_dim:
            raise ValueError("targets.two_d_dim is outside the effect width.")
        edit_2d_loss = self._weighted_mean(
            edit_error[:, :two_d_dim], weights[:, :two_d_dim]
        )
        edit_3d_loss = self._weighted_mean(
            edit_error[:, two_d_dim:], weights[:, two_d_dim:]
        )
        action_2d_loss = self._weighted_mean(
            action_error[:, :two_d_dim], weights[:, :two_d_dim]
        )
        action_3d_loss = self._weighted_mean(
            action_error[:, two_d_dim:], weights[:, two_d_dim:]
        )
        losses.update(
            {
                "geo_2d_edit": edit_2d_loss,
                "geo_3d_edit": edit_3d_loss,
                "geo_2d_action": action_2d_loss,
                "geo_3d_action": action_3d_loss,
            }
        )
        with torch.no_grad():
            absolute_disagreement = (edit_effect - action_effect).abs()
            metrics: Dict[str, Tensor] = {
                "weight_sum": weights.sum(),
                "valid_fraction": (weights > 0).float().mean(),
                "edit_effect_abs_mean": edit_effect.abs().mean(),
                "action_effect_abs_mean": action_effect.abs().mean(),
                "edit_action_abs_disagreement": self._weighted_mean(
                    absolute_disagreement, weights
                ),
                "shuffled_action_error_gap": shuffled_error_gap,
                "shuffled_action_active_fraction": shuffle_active_fraction,
                "two_d_weight_sum": weights[:, :two_d_dim].sum(),
                "three_d_weight_sum": weights[:, two_d_dim:].sum(),
                "effective_weight_2d": weights[:, :two_d_dim].sum(),
                "effective_weight_3d": weights[:, two_d_dim:].sum(),
                "edit_action_disagreement_monitor": agreement_loss.detach(),
                "optimized_alignment_loss": optimized_alignment_loss.detach(),
                "reliability_edit_teacher_ema": self.edit_teacher_loss_ema.detach(),
                "reliability_action_teacher_ema": self.action_teacher_loss_ema.detach(),

                "reliability_alignment_source": reliability_source.detach(),
                "geo_loss_shared_anchor_active": edit_loss.detach()
                * 0.0
                + float(geo_loss_mode == "shared_anchor"),
                "geo_loss_full_grounded_alignment_active": edit_loss.detach()
                * 0.0
                + float(geo_loss_mode == "full_grounded_alignment"),
                "geo_edit_to_teacher": edit_loss.detach(),
                "geo_action_to_teacher": action_loss.detach(),
                "geo_2d_edit": edit_2d_loss.detach(),
                "geo_3d_edit": edit_3d_loss.detach(),
                "geo_2d_action": action_2d_loss.detach(),
                "geo_3d_action": action_3d_loss.detach(),
            }
            metrics.update(
                {
                    f"loss/{name}": value.detach()
                    for name, value in losses.items()
                }
            )
            metrics.update(
                {
                    f"teacher/{name}": value.detach()
                    for name, value in targets.metrics.items()
                }
            )


            for name in (
                "3d_valid_ratio",
                "3d_teacher_confidence_mean",
                "3d_informativeness_mean",
                "effective_3d_anchor_weight",
            ):
                if name in targets.metrics:
                    metrics[name] = targets.metrics[name].detach()
            if not all(
                bool(torch.isfinite(value).all().item())
                for value in metrics.values()
            ):
                raise RuntimeError("geometric-effect diagnostics must remain finite.")
        return GeometricEffectOutput(
            edit_effect=edit_effect,
            action_effect=action_effect,
            total_loss=total,
            losses=losses,
            metrics=metrics,
        )


__all__ = [
    "ConditionalDifferenceEffectHead",
    "GeometricEffectAlignment",
    "GeometricEffectOutput",
    "GeometryEffectTargets",
    "MaskedAttentionPool",
    "TargetGeometryEffectTeacher",
]
