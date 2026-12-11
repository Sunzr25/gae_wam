"""Opt-in GeoEffect V2 loss scheduling and fast analytic 3D teacher."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometric_effect_alignment import (
    GeometryEffectTargets,
    TargetGeometryEffectTeacher,
)
from .target_geometry import project_world_to_views
from .visual_hull_alignment import (
    MaskVisualHullTeacher,
    VisualHullTeacherOutput,
)


Tensor = torch.Tensor

VALID_GEO_LOSS_MODES = {
    "current",
    "full_grounded_alignment",
    "shared_anchor",
}
VALID_ALIGNMENT_MODES = {
    "current_symmetric",
    "none",
    "symmetric",
    "edit_to_action",
    "reliability_gated",
}
VALID_COUPLING_SCHEDULES = {"joint", "staged"}


@dataclass(frozen=True)
class CouplingDecision:
    """Resolved alignment behavior at one optimizer step."""

    alignment_mode: str
    stage: int
    progress: float


def resolve_coupling_decision(
    *,
    alignment_mode: str,
    coupling_schedule: str,
    step: int,
    total_steps: Optional[int],
    stage1_ratio: float = 0.2,
    stage2_ratio: float = 0.3,
    stage3_ratio: float = 0.5,
) -> CouplingDecision:
    """Resolve joint or staged coupling without mutating model state."""

    mode = str(alignment_mode).strip().lower()
    schedule = str(coupling_schedule).strip().lower()
    if mode not in VALID_ALIGNMENT_MODES:
        raise ValueError(
            f"alignment mode must be one of {sorted(VALID_ALIGNMENT_MODES)}, got {mode!r}."
        )
    if schedule not in VALID_COUPLING_SCHEDULES:
        raise ValueError(
            "coupling schedule must be 'joint' or 'staged', "
            f"got {schedule!r}."
        )
    if int(step) < 0:
        raise ValueError("step must be non-negative.")
    if schedule == "joint":
        return CouplingDecision(mode, 0, 0.0)

    ratios = (float(stage1_ratio), float(stage2_ratio), float(stage3_ratio))
    if any(value < 0.0 for value in ratios):
        raise ValueError("staged coupling ratios must be non-negative.")
    if abs(sum(ratios) - 1.0) > 1.0e-6:
        raise ValueError("staged coupling ratios must sum to 1.0.")
    if total_steps is None or int(total_steps) <= 0:
        raise ValueError("staged coupling requires a positive total_steps value.")
    progress = min(max((int(step) + 1) / float(total_steps), 0.0), 1.0)
    if progress <= ratios[0]:
        return CouplingDecision("none", 1, progress)
    if progress <= ratios[0] + ratios[1]:
        return CouplingDecision("edit_to_action", 2, progress)
    return CouplingDecision("reliability_gated", 3, progress)


def resolve_translation_range_from_statistics(
    *,
    statistics_path: str | Path | None,
    fallback_range_m: Sequence[float],
    scale: float = 1.25,
    minimum_m: float = 0.02,
    maximum_m: float = 0.20,
) -> tuple[float, float, float]:
    """Resolve an axis-wise search range from an existing statistics file."""

    if len(fallback_range_m) != 3:
        raise ValueError("fallback_range_m must contain three values.")
    if scale <= 0.0 or not 0.0 < minimum_m <= maximum_m:
        raise ValueError("translation range scale/bounds are invalid.")
    values = [float(value) for value in fallback_range_m]
    if statistics_path not in (None, ""):
        path = Path(statistics_path)
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        raw = payload.get("abs_p99_xyz_m", payload.get("abs_quantile_xyz_m"))
        if not isinstance(raw, list) or len(raw) != 3:
            raise ValueError(
                f"{path} must contain a three-value abs_p99_xyz_m or "
                "abs_quantile_xyz_m field."
            )
        values = [float(value) * float(scale) for value in raw]
    return tuple(
        max(float(minimum_m), min(float(maximum_m), value)) for value in values
    )


def summarize_translation_statistics(
    deltas_world: Tensor,
    *,
    validity: Optional[Tensor] = None,
    quantile: float = 0.99,
) -> dict[str, object]:
    """Summarize existing displacement labels for a future search config."""

    if deltas_world.ndim != 2 or deltas_world.shape[-1] != 3:
        raise ValueError("deltas_world must be [N,3].")
    if not 0.0 < float(quantile) <= 1.0:
        raise ValueError("quantile must lie in (0,1].")
    finite = torch.isfinite(deltas_world.detach().float()).all(dim=-1)
    if validity is not None:
        if validity.shape != finite.shape:
            raise ValueError("validity must be [N].")
        finite = finite & validity.detach().bool()
    values = deltas_world.detach().float()[finite].abs()
    if values.shape[0] == 0:
        raise ValueError("translation statistics require at least one valid row.")
    axis_quantile = torch.quantile(values, float(quantile), dim=0)
    return {
        "format": "geoeffect_translation_statistics_v1",
        "count": int(values.shape[0]),
        "quantile": float(quantile),
        "abs_quantile_xyz_m": [float(value) for value in axis_quantile],
    }


def _require_shape(name: str, value: Tensor, shape: Sequence[int]) -> None:
    if tuple(value.shape) != tuple(shape):
        raise ValueError(
            f"{name} must have shape {tuple(shape)}, got {tuple(value.shape)}."
        )


def _safe_masks(value: Tensor) -> Tensor:
    return torch.nan_to_num(
        value.detach().float(), nan=0.0, posinf=1.0, neginf=0.0
    ).clamp(0.0, 1.0)


def _uniform_point_indices(points_yx: Tensor, count: int) -> Tensor:
    """Deterministic farthest-point sampling in a binary mask plane."""

    if count <= 0 or points_yx.numel() == 0:
        return torch.empty(0, device=points_yx.device, dtype=torch.long)
    if int(points_yx.shape[0]) <= count:
        return torch.arange(points_yx.shape[0], device=points_yx.device)
    points = points_yx.float()
    scale = points.amax(dim=0).clamp_min(1.0)
    normalized = points / scale
    centroid = normalized.mean(dim=0, keepdim=True)
    first = (normalized - centroid).square().sum(dim=-1).argmin()
    selected = [first]
    minimum_distance = torch.full(
        (points.shape[0],), float("inf"), device=points.device
    )
    for _ in range(1, count):
        latest = normalized[selected[-1]]
        distance = (normalized - latest).square().sum(dim=-1)
        minimum_distance = torch.minimum(minimum_distance, distance)
        minimum_distance[torch.stack(selected)] = -1.0
        selected.append(minimum_distance.argmax())
    return torch.stack(selected)


class FastMaskVisualHullTeacherV2(MaskVisualHullTeacher):
    """Quality-anchor, spatial-ray, coarse-to-fine current-hull builder."""

    def __init__(
        self,
        *,
        num_points: int = 12,
        interior_rays: int = 24,
        boundary_rays: int = 8,
        coarse_bins: int = 64,
        fine_bins: int = 48,
        depth_min: float = 0.10,
        depth_max: float = 2.00,
        mask_support_threshold: float = 0.10,
        foreground_threshold: float = 0.01,
        min_points_per_row: int = 2,
        parallax_sine_scale: float = 0.10,
        fallback_world_center: Sequence[float] = (0.0, 0.0, 0.5),
    ) -> None:
        if interior_rays < 1 or boundary_rays < 0:
            raise ValueError("interior_rays must be positive and boundary_rays non-negative.")
        if coarse_bins < 2 or fine_bins < 2:
            raise ValueError("coarse_bins and fine_bins must both be at least two.")
        self.interior_rays = int(interior_rays)
        self.boundary_rays = int(boundary_rays)
        self.coarse_bins = int(coarse_bins)
        self.fine_bins = int(fine_bins)
        super().__init__(
            num_points=num_points,
            ray_seeds=interior_rays + boundary_rays,
            depth_candidates=coarse_bins,
            depth_min=depth_min,
            depth_max=depth_max,
            mask_support_threshold=mask_support_threshold,
            foreground_threshold=foreground_threshold,
            min_points_per_row=min_points_per_row,
            parallax_sine_scale=parallax_sine_scale,
            fallback_world_center=fallback_world_center,
        )

    def _anchor_scores(
        self,
        masks: Tensor,
        confidence: Tensor,
        eligible: Tensor,
        world_to_camera: Tensor,
    ) -> tuple[Tensor, Tensor]:
        areas = masks[:, :, 0].mean(dim=(-2, -1)).clamp_min(0.0)
        origins = self._camera_origins(world_to_camera)
        baseline = torch.cdist(origins.float(), origins.float())
        other = eligible[:, :, None] & eligible[:, None, :]
        eye = torch.eye(
            eligible.shape[1], device=eligible.device, dtype=torch.bool
        )[None]
        other = other & ~eye
        baseline_sum = (baseline * other.float()).sum(dim=-1)
        baseline_count = other.float().sum(dim=-1)
        baseline_mean = baseline_sum / baseline_count.clamp_min(1.0)
        row_max = baseline_mean.amax(dim=1, keepdim=True)
        geometry = torch.where(
            row_max > 1.0e-6,
            baseline_mean / row_max.clamp_min(1.0e-6),
            torch.ones_like(baseline_mean),
        )
        score = confidence * areas.sqrt() * geometry * eligible.float()
        return score, geometry

    def _seed_pixels(
        self,
        masks: Tensor,
        anchor_view: Tensor,
    ) -> tuple[Tensor, Tensor]:
        batch, _, _, height, width = masks.shape
        seeds = masks.new_zeros(batch, self.ray_seeds, 2)
        validity = torch.zeros(
            batch, self.ray_seeds, device=masks.device, dtype=torch.bool
        )
        for batch_index in range(batch):
            view_index = int(anchor_view[batch_index].item())
            foreground = masks[batch_index, view_index, 0] > self.foreground_threshold
            if not bool(foreground.any().item()):
                continue
            eroded = (
                -F.max_pool2d(
                    -foreground.float()[None, None], kernel_size=3, stride=1, padding=1
                )[0, 0]
                > 0.5
            )
            boundary = foreground & ~eroded
            interior = foreground & ~boundary
            interior_points = torch.nonzero(interior, as_tuple=False)
            if interior_points.numel() == 0:
                interior_points = torch.nonzero(foreground, as_tuple=False)
            boundary_points = torch.nonzero(boundary, as_tuple=False)
            if boundary_points.numel() == 0:
                boundary_points = torch.nonzero(foreground, as_tuple=False)

            interior_indices = _uniform_point_indices(
                interior_points, self.interior_rays
            )
            boundary_indices = _uniform_point_indices(
                boundary_points, self.boundary_rays
            )
            selected = []
            if interior_indices.numel():
                selected.append(interior_points[interior_indices])
            if boundary_indices.numel():
                selected.append(boundary_points[boundary_indices])
            if not selected:
                continue
            points = torch.cat(selected, dim=0)[: self.ray_seeds]
            count = int(points.shape[0])
            seeds[batch_index, :count, 0] = points[:, 1].float() / max(width - 1, 1)
            seeds[batch_index, :count, 1] = points[:, 0].float() / max(height - 1, 1)
            validity[batch_index, :count] = True
        return seeds, validity

    def _score_candidates(
        self,
        *,
        candidates: Tensor,
        seed_validity: Tensor,
        masks: Tensor,
        confidence: Tensor,
        eligible: Tensor,
        intrinsics: Tensor,
        world_to_camera: Tensor,
        image_sizes: Tensor,
        view_validity: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        batch, rays, depths, _ = candidates.shape
        views = int(masks.shape[1])
        count = rays * depths
        flat = candidates.reshape(batch, count, 3)
        _, grid, camera_depth = project_world_to_views(
            flat, intrinsics.float(), world_to_camera.float(), image_sizes.float()
        )
        visible = (
            (grid.abs() <= 1.0).all(dim=-1)
            & (camera_depth > 1.0e-2)
            & view_validity[:, :, None]
        )
        sampled = F.grid_sample(
            masks.reshape(batch * views, 1, *masks.shape[-2:]),
            grid.reshape(batch * views, count, 1, 2),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).reshape(batch, views, count)
        raw_support = sampled * visible.float()
        supported = (
            raw_support >= self.mask_support_threshold
        ) & eligible[:, :, None]
        candidate_validity = (
            seed_validity[:, :, None].expand(-1, -1, depths).reshape(batch, count)
            & (eligible.sum(dim=1, keepdim=True) >= 2)
            & (supported.sum(dim=1) >= 2)
            & torch.isfinite(flat).all(dim=-1)
        )
        weighted = raw_support * confidence[:, :, None]
        mean_support = weighted.sum(dim=1) / confidence[:, :, None].sum(
            dim=1
        ).clamp_min(1.0e-6)
        minimum_support = torch.where(
            eligible[:, :, None], raw_support, torch.ones_like(raw_support)
        ).amin(dim=1)
        score = minimum_support + 0.25 * mean_support
        return (
            score.reshape(batch, rays, depths),
            candidate_validity.reshape(batch, rays, depths),
            grid.reshape(batch, views, rays, depths, 2),
            raw_support.reshape(batch, views, rays, depths),
            camera_depth.reshape(batch, views, rays, depths),
        )

    @torch.no_grad()
    def forward(
        self,
        *,
        target_masks: Tensor,
        mask_validity: Tensor,
        mask_confidence: Tensor,
        intrinsics: Tensor,
        world_to_camera: Tensor,
        image_sizes: Tensor,
        view_validity: Tensor,
    ) -> VisualHullTeacherOutput:
        if target_masks.ndim != 5 or target_masks.shape[2] != 1:
            raise ValueError("target_masks must be [B,V,1,H,W].")
        batch, views = int(target_masks.shape[0]), int(target_masks.shape[1])
        for name, value, shape in (
            ("mask_validity", mask_validity, (batch, views)),
            ("mask_confidence", mask_confidence, (batch, views)),
            ("intrinsics", intrinsics, (batch, views, 3, 3)),
            ("world_to_camera", world_to_camera, (batch, views, 4, 4)),
            ("image_sizes", image_sizes, (batch, views, 2)),
            ("view_validity", view_validity, (batch, views)),
        ):
            _require_shape(name, value, shape)
            if value.device != target_masks.device:
                raise ValueError("all fast visual-hull inputs must share a device.")
        if mask_validity.dtype != torch.bool or view_validity.dtype != torch.bool:
            raise TypeError("mask_validity and view_validity must be bool.")

        masks = _safe_masks(target_masks)
        confidence = torch.nan_to_num(
            mask_confidence.detach().float(), nan=0.0, posinf=0.0, neginf=0.0
        ).clamp(0.0, 1.0)
        foreground = masks[:, :, 0].flatten(2).sum(dim=-1) > 1.0e-4
        eligible = foreground & mask_validity & view_validity
        confidence = confidence * eligible.float()
        anchor_score, baseline_score = self._anchor_scores(
            masks, confidence, eligible, world_to_camera
        )
        anchor_view = anchor_score.argmax(dim=1)
        seed_xy, seed_validity = self._seed_pixels(masks, anchor_view)

        batch_indices = torch.arange(batch, device=masks.device)
        anchor_sizes = image_sizes.detach().float()[batch_indices, anchor_view]
        anchor_pixels = torch.stack(
            (
                seed_xy[..., 0] * (anchor_sizes[:, None, 1] - 1.0),
                seed_xy[..., 1] * (anchor_sizes[:, None, 0] - 1.0),
            ),
            dim=-1,
        )
        homogeneous = torch.cat(
            (anchor_pixels, torch.ones_like(anchor_pixels[..., :1])), dim=-1
        )
        inverse_intrinsics = torch.linalg.inv(
            intrinsics[batch_indices, anchor_view].float()
        )
        camera_rays = torch.einsum(
            "bij,bsj->bsi", inverse_intrinsics, homogeneous
        )
        camera_to_world = torch.linalg.inv(
            world_to_camera[batch_indices, anchor_view].float()
        )

        coarse_depths = torch.linspace(
            self.depth_min,
            self.depth_max,
            self.coarse_bins,
            device=masks.device,
            dtype=torch.float32,
        )

        def world_candidates(depths: Tensor) -> Tensor:
            # ``depths`` is [D] or [B,S,D].
            if depths.ndim == 1:
                camera_points = (
                    camera_rays[:, :, None, :] * depths[None, None, :, None]
                )
            else:
                camera_points = camera_rays[:, :, None, :] * depths[..., None]
            camera_h = torch.cat(
                (camera_points, torch.ones_like(camera_points[..., :1])), dim=-1
            )
            return torch.einsum("bij,bsdj->bsdi", camera_to_world, camera_h)[..., :3]

        coarse_candidates = world_candidates(coarse_depths)
        coarse_score, coarse_valid, _, _, _ = self._score_candidates(
            candidates=coarse_candidates,
            seed_validity=seed_validity,
            masks=masks,
            confidence=confidence,
            eligible=eligible,
            intrinsics=intrinsics,
            world_to_camera=world_to_camera,
            image_sizes=image_sizes,
            view_validity=view_validity,
        )
        selectable = coarse_score.masked_fill(~coarse_valid, -1.0e4)
        coarse_index = selectable.argmax(dim=-1)
        coarse_best_valid = coarse_valid.gather(-1, coarse_index[..., None]).squeeze(-1)
        coarse_center = coarse_depths[coarse_index]
        coarse_step = (self.depth_max - self.depth_min) / float(self.coarse_bins - 1)
        fine_offsets = torch.linspace(
            -coarse_step,
            coarse_step,
            self.fine_bins,
            device=masks.device,
            dtype=torch.float32,
        )
        fine_depths = (
            coarse_center[..., None] + fine_offsets
        ).clamp(self.depth_min, self.depth_max)
        fine_candidates = world_candidates(fine_depths)
        fine_score, fine_valid, fine_grid, fine_support, _ = self._score_candidates(
            candidates=fine_candidates,
            seed_validity=seed_validity,
            masks=masks,
            confidence=confidence,
            eligible=eligible,
            intrinsics=intrinsics,
            world_to_camera=world_to_camera,
            image_sizes=image_sizes,
            view_validity=view_validity,
        )
        fine_selectable = fine_score.masked_fill(~fine_valid, -1.0e4)
        fine_index = fine_selectable.argmax(dim=-1)
        best_validity = fine_valid.gather(-1, fine_index[..., None]).squeeze(-1)
        best_validity = best_validity & coarse_best_valid
        best_score = fine_selectable.gather(-1, fine_index[..., None]).squeeze(-1)
        best_points = fine_candidates.gather(
            2, fine_index[..., None, None].expand(-1, -1, 1, 3)
        ).squeeze(2)
        best_grid = fine_grid.gather(
            3,
            fine_index[:, None, :, None, None].expand(-1, views, -1, 1, 2),
        ).squeeze(3)
        best_support = fine_support.gather(
            3,
            fine_index[:, None, :, None].expand(-1, views, -1, 1),
        ).squeeze(3)

        points = self.fallback_world_center.view(1, 1, 3).expand(
            batch, self.num_points, 3
        ).clone()
        point_validity = torch.zeros(
            batch, self.num_points, device=masks.device, dtype=torch.bool
        )
        projection_grid = torch.zeros(
            batch, views, self.num_points, 2, device=masks.device
        )
        view_support = torch.zeros(
            batch, views, self.num_points, device=masks.device
        )
        selected_score = torch.zeros(
            batch, self.num_points, device=masks.device
        )
        for batch_index in range(batch):
            available = torch.nonzero(best_validity[batch_index], as_tuple=False).flatten()
            if available.numel() == 0:
                continue
            first = available[best_score[batch_index, available].argmax()]
            chosen = [first]
            count = min(self.num_points, int(available.numel()))
            while len(chosen) < count:
                chosen_tensor = torch.stack(chosen)
                remaining = available[~torch.isin(available, chosen_tensor)]
                distance = torch.cdist(
                    best_points[batch_index, remaining].float().unsqueeze(0),
                    best_points[batch_index, chosen_tensor].float().unsqueeze(0),
                ).squeeze(0).amin(dim=-1)
                tie_break = 1.0e-4 * best_score[batch_index, remaining]
                chosen.append(remaining[(distance + tie_break).argmax()])
            chosen_tensor = torch.stack(chosen)
            count = int(chosen_tensor.numel())
            points[batch_index, :count] = best_points[batch_index, chosen_tensor]
            point_validity[batch_index, :count] = True
            projection_grid[batch_index, :, :count] = best_grid[
                batch_index, :, chosen_tensor
            ]
            view_support[batch_index, :, :count] = best_support[
                batch_index, :, chosen_tensor
            ]
            selected_score[batch_index, :count] = best_score[
                batch_index, chosen_tensor
            ]

        row_validity = point_validity.sum(dim=1) >= self.min_points_per_row
        point_validity = point_validity & row_validity[:, None]
        projected_visible = (
            (projection_grid.abs() <= 1.0).all(dim=-1)
            & (view_support >= self.mask_support_threshold)
            & eligible[:, :, None]
            & point_validity[:, None]
        )
        parallax = self._parallax_weight(points, world_to_camera, eligible)
        confidence_geomean = torch.exp(
            (confidence.clamp_min(1.0e-6).log() * eligible.float()).sum(dim=1)
            / eligible.float().sum(dim=1).clamp_min(1.0)
        )
        point_confidence = (
            selected_score.clamp(0.0, 1.0)
            * confidence_geomean[:, None]
            * parallax
            * point_validity.float()
        ).clamp(0.0, 1.0)
        valid_float = point_validity.float()
        metrics = {
            "row_valid_fraction": row_validity.float().mean(),
            "point_valid_fraction": valid_float.mean(),
            "mean_points_per_row": valid_float.sum(dim=1).mean(),
            "mean_point_confidence": point_confidence.sum()
            / valid_float.sum().clamp_min(1.0),
            "mean_view_support": (view_support * projected_visible.float()).sum()
            / projected_visible.float().sum().clamp_min(1.0),
            "mean_parallax_weight": (parallax * valid_float).sum()
            / valid_float.sum().clamp_min(1.0),
            "mean_anchor_score": anchor_score.gather(
                1, anchor_view[:, None]
            ).mean(),
            "mean_anchor_geometry": baseline_score.gather(
                1, anchor_view[:, None]
            ).mean(),
            "coarse_bins": torch.tensor(float(self.coarse_bins), device=masks.device),
            "fine_bins": torch.tensor(float(self.fine_bins), device=masks.device),
            "ray_seeds": torch.tensor(float(self.ray_seeds), device=masks.device),
        }
        return VisualHullTeacherOutput(
            xyz_world=points,
            point_validity=point_validity,
            projection_grid=projection_grid,
            view_support=view_support,
            view_validity=projected_visible,
            point_confidence=point_confidence,
            metrics={name: value.detach() for name, value in metrics.items()},
        )


@dataclass
class TemporalSelection:
    masks: Tensor
    mask_validity: Tensor
    mask_confidence: Tensor
    intrinsics: Tensor
    world_to_camera: Tensor
    image_sizes: Tensor
    view_validity: Tensor
    offsets: Tensor


def select_temporal_fallback(
    *,
    masks: Tensor,
    mask_validity: Tensor,
    mask_confidence: Tensor,
    intrinsics: Tensor,
    world_to_camera: Tensor,
    image_sizes: Tensor,
    view_validity: Tensor,
    temporal_masks: Optional[Tensor] = None,
    temporal_mask_validity: Optional[Tensor] = None,
    temporal_mask_confidence: Optional[Tensor] = None,
    temporal_intrinsics: Optional[Tensor] = None,
    temporal_world_to_camera: Optional[Tensor] = None,
    temporal_image_sizes: Optional[Tensor] = None,
    temporal_view_validity: Optional[Tensor] = None,
    temporal_offsets: Optional[Tensor] = None,
    enabled: bool = True,
    min_mask_fraction: float = 1.0e-4,
    min_confidence: float = 0.10,
    offset_decay: float = 0.90,
) -> TemporalSelection:
    """Select a nearby stored frame only when the original frame is unreliable."""

    batch, views = int(masks.shape[0]), int(masks.shape[1])
    if not enabled or temporal_masks is None:
        zero_offsets = torch.zeros(
            batch, views, device=masks.device, dtype=torch.int64
        )
        return TemporalSelection(
            masks=masks,
            mask_validity=mask_validity,
            mask_confidence=mask_confidence,
            intrinsics=intrinsics,
            world_to_camera=world_to_camera,
            image_sizes=image_sizes,
            view_validity=view_validity,
            offsets=zero_offsets,
        )
    required = {
        "temporal_mask_validity": temporal_mask_validity,
        "temporal_mask_confidence": temporal_mask_confidence,
        "temporal_intrinsics": temporal_intrinsics,
        "temporal_world_to_camera": temporal_world_to_camera,
        "temporal_image_sizes": temporal_image_sizes,
        "temporal_view_validity": temporal_view_validity,
        "temporal_offsets": temporal_offsets,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise ValueError(f"temporal fallback is missing aligned inputs: {missing}.")
    if temporal_masks.ndim != 6 or temporal_masks.shape[:2] != (batch, views):
        raise ValueError("temporal_masks must be [B,V,K,1,H,W].")
    candidates = int(temporal_masks.shape[2])
    expected = {
        "temporal_mask_validity": (batch, views, candidates),
        "temporal_mask_confidence": (batch, views, candidates),
        "temporal_intrinsics": (batch, views, candidates, 3, 3),
        "temporal_world_to_camera": (batch, views, candidates, 4, 4),
        "temporal_image_sizes": (batch, views, candidates, 2),
        "temporal_view_validity": (batch, views, candidates),
        "temporal_offsets": (batch, views, candidates),
    }
    for name, shape in expected.items():
        _require_shape(name, required[name], shape)
    if not 0.0 < offset_decay <= 1.0:
        raise ValueError("offset_decay must lie in (0,1].")

    safe = _safe_masks(temporal_masks)
    fraction = safe[:, :, :, 0].mean(dim=(-2, -1))
    confidence = torch.nan_to_num(
        temporal_mask_confidence.detach().float(), nan=0.0, posinf=0.0, neginf=0.0
    ).clamp(0.0, 1.0)
    eligible = (
        temporal_mask_validity
        & temporal_view_validity
        & (fraction >= float(min_mask_fraction))
        & (confidence >= float(min_confidence))
    )
    offsets = temporal_offsets.to(dtype=torch.int64)
    zero_candidate = offsets == 0
    if not bool(zero_candidate.any(dim=-1).all().item()):
        raise ValueError("every temporal candidate row must contain offset zero.")
    zero_index = zero_candidate.float().argmax(dim=-1)
    zero_eligible = eligible.gather(-1, zero_index[..., None]).squeeze(-1)
    priority = confidence * torch.pow(
        torch.full_like(confidence, float(offset_decay)), offsets.abs().float()
    )
    priority = priority.masked_fill(~eligible, -1.0)
    fallback_index = priority.argmax(dim=-1)
    has_fallback = eligible.any(dim=-1)
    selected_index = torch.where(
        zero_eligible,
        zero_index,
        torch.where(has_fallback, fallback_index, zero_index),
    )

    def gather(value: Tensor, trailing_dims: int) -> Tensor:
        index = selected_index
        for _ in range(trailing_dims):
            index = index.unsqueeze(-1)
        expanded = index.unsqueeze(2).expand(
            batch, views, 1, *value.shape[-trailing_dims:]
        ) if trailing_dims else selected_index.unsqueeze(-1)
        return value.gather(2, expanded).squeeze(2)

    return TemporalSelection(
        masks=gather(safe, 3),
        mask_validity=gather(temporal_mask_validity, 0),
        mask_confidence=gather(confidence, 0),
        intrinsics=gather(temporal_intrinsics, 2),
        world_to_camera=gather(temporal_world_to_camera, 2),
        image_sizes=gather(temporal_image_sizes, 1),
        view_validity=gather(temporal_view_validity, 0),
        offsets=gather(offsets, 0),
    )


def mask_distance_transform(
    masks: Tensor,
    *,
    foreground_threshold: float = 0.5,
    map_size: int = 48,
    boundary_samples: int = 256,
    max_distance: float = 0.35,
) -> Tensor:
    """Build a bounded Euclidean mask distance map on the active device."""

    if masks.ndim != 5 or masks.shape[2] != 1:
        raise ValueError("masks must be [B,V,1,H,W].")
    if map_size < 8 or boundary_samples < 8 or max_distance <= 0.0:
        raise ValueError("distance-transform resolution/settings are invalid.")
    batch, views = int(masks.shape[0]), int(masks.shape[1])
    resized = F.interpolate(
        _safe_masks(masks).flatten(0, 1),
        size=(map_size, map_size),
        mode="nearest",
    ).unflatten(0, (batch, views))
    foreground = resized[:, :, 0] >= float(foreground_threshold)
    axis = torch.linspace(-1.0, 1.0, map_size, device=masks.device)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack((xx, yy), dim=-1).reshape(-1, 2)
    output = masks.new_full(
        (batch, views, 1, map_size, map_size),
        float(max_distance),
        dtype=torch.float32,
    )
    for batch_index in range(batch):
        for view_index in range(views):
            current = foreground[batch_index, view_index]
            if not bool(current.any().item()):
                continue
            eroded = (
                -F.max_pool2d(
                    -current.float()[None, None], kernel_size=3, stride=1, padding=1
                )[0, 0]
                > 0.5
            )
            boundary = torch.nonzero(current & ~eroded, as_tuple=False)
            if boundary.numel() == 0:
                boundary = torch.nonzero(current, as_tuple=False)
            chosen = _uniform_point_indices(boundary, boundary_samples)
            boundary = boundary[chosen]
            boundary_xy = torch.stack(
                (
                    2.0 * boundary[:, 1].float() / max(map_size - 1, 1) - 1.0,
                    2.0 * boundary[:, 0].float() / max(map_size - 1, 1) - 1.0,
                ),
                dim=-1,
            )
            distance = torch.cdist(grid[None], boundary_xy[None]).squeeze(0).amin(dim=-1)
            distance = distance.reshape(map_size, map_size).clamp_max(max_distance)
            distance = torch.where(current, torch.zeros_like(distance), distance)
            output[batch_index, view_index, 0] = distance
    return output


@dataclass
class RelativeTranslationOutput:
    translation_world: Tensor
    validity: Tensor
    confidence: Tensor
    best_error: Tensor
    metrics: Dict[str, Tensor] = field(default_factory=dict)


class RelativeTranslationSearchV2(nn.Module):
    """Coarse-to-fine XYZ translation search against endpoint masks."""

    def __init__(
        self,
        *,
        search_range_m: Sequence[float] = (0.08, 0.08, 0.08),
        coarse_steps: int = 7,
        fine_steps: int = 5,
        center_weight: float = 0.2,
        max_mask_distance: float = 0.35,
        distance_map_size: int = 48,
        distance_boundary_samples: int = 256,
        min_endpoint_views: int = 2,
        max_reprojection_error: float = 0.30,
        reprojection_scale: float = 0.10,
        sharpness_scale: float = 0.02,
        view_consistency_scale: float = 0.75,
    ) -> None:
        super().__init__()
        if len(search_range_m) != 3 or any(float(v) <= 0.0 for v in search_range_m):
            raise ValueError("search_range_m must contain three positive values.")
        if coarse_steps < 3 or fine_steps < 3:
            raise ValueError("translation coarse/fine steps must be at least three.")
        if center_weight < 0.0 or max_mask_distance <= 0.0:
            raise ValueError("translation objective weights/range are invalid.")
        if min_endpoint_views < 2:
            raise ValueError("relative translation requires at least two endpoint views.")
        self.coarse_steps = int(coarse_steps)
        self.fine_steps = int(fine_steps)
        self.center_weight = float(center_weight)
        self.max_mask_distance = float(max_mask_distance)
        self.distance_map_size = int(distance_map_size)
        self.distance_boundary_samples = int(distance_boundary_samples)
        self.min_endpoint_views = int(min_endpoint_views)
        self.max_reprojection_error = float(max_reprojection_error)
        self.reprojection_scale = float(reprojection_scale)
        self.sharpness_scale = float(sharpness_scale)
        self.view_consistency_scale = float(view_consistency_scale)
        self.register_buffer(
            "search_range_m",
            torch.as_tensor(search_range_m, dtype=torch.float32),
            persistent=False,
        )

    @staticmethod
    def _translation_offsets(
        search_range: Tensor, steps: int, *, device: torch.device
    ) -> Tensor:
        axes = [
            torch.linspace(-float(value), float(value), steps, device=device)
            for value in search_range
        ]
        return torch.cartesian_prod(*axes).reshape(-1, 3).float()

    @staticmethod
    def _mask_centroid(masks: Tensor) -> Tensor:
        batch, views, _, height, width = masks.shape
        safe = _safe_masks(masks)[:, :, 0]
        mass = safe.sum(dim=(-2, -1)).clamp_min(1.0e-6)
        xs = torch.linspace(-1.0, 1.0, width, device=masks.device)
        ys = torch.linspace(-1.0, 1.0, height, device=masks.device)
        x = (safe * xs.view(1, 1, 1, width)).sum(dim=(-2, -1)) / mass
        y = (safe * ys.view(1, 1, height, 1)).sum(dim=(-2, -1)) / mass
        return torch.stack((x, y), dim=-1)

    def _evaluate(
        self,
        *,
        current_points: Tensor,
        point_validity: Tensor,
        point_weights: Tensor,
        translations: Tensor,
        distance_maps: Tensor,
        endpoint_centroid: Tensor,
        endpoint_intrinsics: Tensor,
        endpoint_world_to_camera: Tensor,
        endpoint_image_sizes: Tensor,
        endpoint_view_validity: Tensor,
        view_weights: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        batch, candidates = translations.shape[:2]
        points = int(current_points.shape[1])
        views = int(endpoint_intrinsics.shape[1])
        translated = current_points[:, None] + translations[:, :, None]
        _, grid, depth = project_world_to_views(
            translated.reshape(batch, candidates * points, 3),
            endpoint_intrinsics,
            endpoint_world_to_camera,
            endpoint_image_sizes,
        )
        grid = grid.reshape(batch, views, candidates, points, 2)
        depth = depth.reshape(batch, views, candidates, points)
        visible = (
            (grid.abs() <= 1.0).all(dim=-1)
            & (depth > 1.0e-2)
            & endpoint_view_validity[:, :, None, None]
            & point_validity[:, None, None]
        )
        sampled = F.grid_sample(
            distance_maps.reshape(
                batch * views, 1, self.distance_map_size, self.distance_map_size
            ),
            grid.reshape(batch * views, candidates * points, 1, 2),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).reshape(batch, views, candidates, points)
        sampled = torch.where(
            visible, sampled, torch.full_like(sampled, self.max_mask_distance)
        ).clamp_max(self.max_mask_distance)
        expanded_point_weights = point_weights[:, None, None]
        mask_error_per_view = (
            sampled * expanded_point_weights
        ).sum(dim=-1) / expanded_point_weights.sum(
            dim=-1
        ).clamp_min(1.0)

        visible_weights = visible.float() * expanded_point_weights
        projected_center = (grid * visible_weights[..., None]).sum(dim=-2) / visible_weights.sum(
            dim=-1, keepdim=True
        ).clamp_min(1.0)
        center_error_per_view = (
            projected_center - endpoint_centroid[:, :, None]
        ).abs().sum(dim=-1)
        enough_visible = visible.sum(dim=-1) >= 1
        center_error_per_view = torch.where(
            enough_visible,
            center_error_per_view,
            torch.full_like(center_error_per_view, self.max_mask_distance),
        )
        per_view = mask_error_per_view + self.center_weight * center_error_per_view
        weights = view_weights[:, :, None] * endpoint_view_validity[:, :, None].float()
        total = (per_view * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0e-6)
        mask_total = (mask_error_per_view * weights).sum(dim=1) / weights.sum(
            dim=1
        ).clamp_min(1.0e-6)
        return total, per_view, mask_total

    @torch.no_grad()
    def forward(
        self,
        *,
        current_points: Tensor,
        point_validity: Tensor,
        point_confidence: Tensor,
        endpoint_masks: Tensor,
        endpoint_mask_validity: Tensor,
        endpoint_mask_confidence: Tensor,
        endpoint_intrinsics: Tensor,
        endpoint_world_to_camera: Tensor,
        endpoint_image_sizes: Tensor,
        endpoint_view_validity: Tensor,
        current_mask_quality: Tensor,
        initial_translation: Optional[Tensor] = None,
        temporal_offset_penalty: Optional[Tensor] = None,
    ) -> RelativeTranslationOutput:
        if current_points.ndim != 3 or current_points.shape[-1] != 3:
            raise ValueError("current_points must be [B,N,3].")
        batch, points = int(current_points.shape[0]), int(current_points.shape[1])
        views = int(endpoint_masks.shape[1])
        _require_shape("point_validity", point_validity, (batch, points))
        _require_shape("point_confidence", point_confidence, (batch, points))
        _require_shape("endpoint_masks", endpoint_masks, (batch, views, 1, *endpoint_masks.shape[-2:]))
        _require_shape("endpoint_mask_validity", endpoint_mask_validity, (batch, views))
        _require_shape("endpoint_mask_confidence", endpoint_mask_confidence, (batch, views))
        _require_shape("endpoint_intrinsics", endpoint_intrinsics, (batch, views, 3, 3))
        _require_shape("endpoint_world_to_camera", endpoint_world_to_camera, (batch, views, 4, 4))
        _require_shape("endpoint_image_sizes", endpoint_image_sizes, (batch, views, 2))
        _require_shape("endpoint_view_validity", endpoint_view_validity, (batch, views))
        _require_shape("current_mask_quality", current_mask_quality, (batch,))
        if initial_translation is None:
            initial_translation = current_points.new_zeros(batch, 3)
        _require_shape("initial_translation", initial_translation, (batch, 3))
        if temporal_offset_penalty is None:
            temporal_offset_penalty = current_points.new_ones(batch)
        _require_shape("temporal_offset_penalty", temporal_offset_penalty, (batch,))
        safe_point_confidence = torch.nan_to_num(
            point_confidence.detach().float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)
        safe_point_weights = safe_point_confidence * point_validity.float()

        safe_endpoint = _safe_masks(endpoint_masks)
        endpoint_foreground = safe_endpoint[:, :, 0].mean(dim=(-2, -1)) > 1.0e-4
        endpoint_eligible = (
            endpoint_mask_validity & endpoint_view_validity & endpoint_foreground
        )
        endpoint_confidence = torch.nan_to_num(
            endpoint_mask_confidence.detach().float(), nan=0.0, posinf=0.0, neginf=0.0
        ).clamp(0.0, 1.0) * endpoint_eligible.float()
        distance_maps = mask_distance_transform(
            safe_endpoint,
            map_size=self.distance_map_size,
            boundary_samples=self.distance_boundary_samples,
            max_distance=self.max_mask_distance,
        )
        endpoint_centroid = self._mask_centroid(safe_endpoint)
        coarse_offsets = self._translation_offsets(
            self.search_range_m, self.coarse_steps, device=current_points.device
        )
        coarse_translations = initial_translation[:, None].float() + coarse_offsets[None]
        coarse_error, coarse_per_view, coarse_mask_error = self._evaluate(
            current_points=current_points,
            point_validity=point_validity,
            point_weights=safe_point_weights,
            translations=coarse_translations,
            distance_maps=distance_maps,
            endpoint_centroid=endpoint_centroid,
            endpoint_intrinsics=endpoint_intrinsics,
            endpoint_world_to_camera=endpoint_world_to_camera,
            endpoint_image_sizes=endpoint_image_sizes,
            endpoint_view_validity=endpoint_eligible,
            view_weights=endpoint_confidence,
        )
        coarse_best_index = coarse_error.argmin(dim=-1)
        coarse_best = coarse_translations.gather(
            1, coarse_best_index[:, None, None].expand(-1, 1, 3)
        ).squeeze(1)
        coarse_spacing = 2.0 * self.search_range_m / float(self.coarse_steps - 1)
        fine_offsets = self._translation_offsets(
            coarse_spacing, self.fine_steps, device=current_points.device
        )
        fine_translations = coarse_best[:, None] + fine_offsets[None]
        fine_error, fine_per_view, fine_mask_error = self._evaluate(
            current_points=current_points,
            point_validity=point_validity,
            point_weights=safe_point_weights,
            translations=fine_translations,
            distance_maps=distance_maps,
            endpoint_centroid=endpoint_centroid,
            endpoint_intrinsics=endpoint_intrinsics,
            endpoint_world_to_camera=endpoint_world_to_camera,
            endpoint_image_sizes=endpoint_image_sizes,
            endpoint_view_validity=endpoint_eligible,
            view_weights=endpoint_confidence,
        )
        best_index = fine_error.argmin(dim=-1)
        best_translation = fine_translations.gather(
            1, best_index[:, None, None].expand(-1, 1, 3)
        ).squeeze(1)
        best_error = fine_error.gather(1, best_index[:, None]).squeeze(1)
        best_mask_error = fine_mask_error.gather(1, best_index[:, None]).squeeze(1)

        contrast_rank = max(1, min(fine_error.shape[1], fine_error.shape[1] // 10))
        contrast_value = fine_error.kthvalue(contrast_rank, dim=-1).values
        sharpness = (
            (contrast_value - best_error) / max(self.sharpness_scale, 1.0e-6)
        ).clamp(0.0, 1.0)
        reprojection = torch.exp(
            -best_mask_error / max(self.reprojection_scale, 1.0e-6)
        ).clamp(0.0, 1.0)

        view_best_index = fine_per_view.argmin(dim=-1)
        view_best = fine_translations[:, None].expand(-1, views, -1, -1).gather(
            2, view_best_index[..., None, None].expand(-1, -1, 1, 3)
        ).squeeze(2)
        normalized_view_delta = (
            (view_best - best_translation[:, None])
            / self.search_range_m.clamp_min(1.0e-6)[None, None]
        ).norm(dim=-1)
        view_consistency = torch.exp(
            -normalized_view_delta / max(self.view_consistency_scale, 1.0e-6)
        )
        view_confidence = (
            view_consistency * endpoint_confidence
        ).sum(dim=1) / endpoint_confidence.sum(dim=1).clamp_min(1.0e-6)
        endpoint_mask_quality = endpoint_confidence.sum(dim=1) / endpoint_eligible.float().sum(
            dim=1
        ).clamp_min(1.0)
        mask_quality = torch.sqrt(
            current_mask_quality.clamp(0.0, 1.0)
            * endpoint_mask_quality.clamp(0.0, 1.0)
        )
        confidence = (
            mask_quality.clamp_min(1.0e-8)
            * reprojection.clamp_min(1.0e-8)
            * sharpness.clamp_min(1.0e-8)
            * view_confidence.clamp_min(1.0e-8)
        ).pow(0.25)
        confidence = (confidence * temporal_offset_penalty).clamp(0.0, 1.0)
        validity = (
            (point_validity.sum(dim=1) >= 2)
            & (safe_point_weights.sum(dim=1) > 1.0e-6)
            & (endpoint_eligible.sum(dim=1) >= self.min_endpoint_views)
            & torch.isfinite(best_translation).all(dim=-1)
            & (best_mask_error <= self.max_reprojection_error)
        )
        best_translation = torch.where(
            validity[:, None], best_translation, torch.zeros_like(best_translation)
        )
        confidence = confidence * validity.float()
        metrics = {
            "relative_translation_valid_fraction": validity.float().mean(),
            "relative_translation_best_error": (
                best_error * validity.float()
            ).sum() / validity.float().sum().clamp_min(1.0),
            "relative_translation_mask_error": (
                best_mask_error * validity.float()
            ).sum() / validity.float().sum().clamp_min(1.0),
            "relative_translation_mask_confidence": (
                mask_quality * validity.float()
            ).sum() / validity.float().sum().clamp_min(1.0),
            "relative_translation_reprojection_confidence": (
                reprojection * validity.float()
            ).sum() / validity.float().sum().clamp_min(1.0),
            "relative_translation_sharpness_confidence": (
                sharpness * validity.float()
            ).sum() / validity.float().sum().clamp_min(1.0),
            "relative_translation_view_confidence": (
                view_confidence * validity.float()
            ).sum() / validity.float().sum().clamp_min(1.0),
            "relative_translation_mean_confidence": confidence.sum()
            / validity.float().sum().clamp_min(1.0),
        }
        return RelativeTranslationOutput(
            translation_world=best_translation,
            validity=validity,
            confidence=confidence,
            best_error=best_error,
            metrics={name: value.detach() for name, value in metrics.items()},
        )


class FastTargetGeometryEffectTeacherV2(nn.Module):
    """2D V1 observable effect plus sparse relative-translation 3D anchor."""

    def __init__(
        self,
        *,
        max_views: int = 3,
        enable_3d: bool = True,
        xyz_scale: Sequence[float] = (0.20, 0.20, 0.20),
        min_mask_fraction: float = 1.0e-4,
        log_area_clip: float = 2.0,
        num_points: int = 12,
        interior_rays: int = 24,
        boundary_rays: int = 8,
        coarse_bins: int = 64,
        fine_bins: int = 48,
        depth_min: float = 0.10,
        depth_max: float = 2.00,
        mask_support_threshold: float = 0.10,
        foreground_threshold: float = 0.01,
        min_points_per_row: int = 2,
        parallax_sine_scale: float = 0.10,
        fallback_world_center: Sequence[float] = (0.0, 0.0, 0.5),
        temporal_fallback: bool = True,
        temporal_radius: int = 2,
        temporal_min_confidence: float = 0.10,
        temporal_offset_decay: float = 0.90,
        translation_statistics_path: str | Path | None = None,
        translation_range_m: Sequence[float] = (0.08, 0.08, 0.08),
        translation_range_scale: float = 1.25,
        translation_coarse_steps: int = 7,
        translation_fine_steps: int = 5,
        translation_center_weight: float = 0.2,
        translation_max_mask_distance: float = 0.35,
        translation_distance_map_size: int = 48,
        translation_boundary_samples: int = 256,
        translation_max_reprojection_error: float = 0.30,
    ) -> None:
        super().__init__()
        if temporal_radius < 0:
            raise ValueError("temporal_radius must be non-negative.")
        if len(xyz_scale) != 3 or any(float(v) <= 0.0 for v in xyz_scale):
            raise ValueError("xyz_scale must contain three positive values.")
        self.max_views = int(max_views)
        self.enable_3d = bool(enable_3d)
        self.min_mask_fraction = float(min_mask_fraction)
        self.temporal_fallback = bool(temporal_fallback)
        self.temporal_radius = int(temporal_radius)
        self.temporal_min_confidence = float(temporal_min_confidence)
        self.temporal_offset_decay = float(temporal_offset_decay)
        self.register_buffer(
            "xyz_scale",
            torch.as_tensor(xyz_scale, dtype=torch.float32),
            persistent=False,
        )
        self.two_d_teacher = TargetGeometryEffectTeacher(
            max_views=max_views,
            enable_3d=False,
            xyz_scale=xyz_scale,
            min_mask_fraction=min_mask_fraction,
            log_area_clip=log_area_clip,
        )
        self.current_hull_teacher = FastMaskVisualHullTeacherV2(
            num_points=num_points,
            interior_rays=interior_rays,
            boundary_rays=boundary_rays,
            coarse_bins=coarse_bins,
            fine_bins=fine_bins,
            depth_min=depth_min,
            depth_max=depth_max,
            mask_support_threshold=mask_support_threshold,
            foreground_threshold=foreground_threshold,
            min_points_per_row=min_points_per_row,
            parallax_sine_scale=parallax_sine_scale,
            fallback_world_center=fallback_world_center,
        )
        resolved_range = resolve_translation_range_from_statistics(
            statistics_path=translation_statistics_path,
            fallback_range_m=translation_range_m,
            scale=translation_range_scale,
        )
        self.translation_search = RelativeTranslationSearchV2(
            search_range_m=resolved_range,
            coarse_steps=translation_coarse_steps,
            fine_steps=translation_fine_steps,
            center_weight=translation_center_weight,
            max_mask_distance=translation_max_mask_distance,
            distance_map_size=translation_distance_map_size,
            distance_boundary_samples=translation_boundary_samples,
            max_reprojection_error=translation_max_reprojection_error,
        )

    @property
    def two_d_dim(self) -> int:
        return 3 * self.max_views

    @property
    def effect_dim(self) -> int:
        return self.two_d_dim + 3

    @staticmethod
    def _hull_row_quality(output: VisualHullTeacherOutput) -> Tensor:
        validity = output.point_validity.detach()
        confidence = torch.nan_to_num(
            output.point_confidence.detach().float(), nan=0.0, posinf=0.0, neginf=0.0
        ).clamp(0.0, 1.0)
        weight = validity.float() * confidence
        return weight.sum(dim=1) / validity.float().sum(dim=1).clamp_min(1.0)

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
        current_temporal_masks: Tensor | None = None,
        endpoint_temporal_masks: Tensor | None = None,
        current_temporal_mask_validity: Tensor | None = None,
        endpoint_temporal_mask_validity: Tensor | None = None,
        current_temporal_mask_confidence: Tensor | None = None,
        endpoint_temporal_mask_confidence: Tensor | None = None,
        current_temporal_intrinsics: Tensor | None = None,
        endpoint_temporal_intrinsics: Tensor | None = None,
        current_temporal_world_to_camera: Tensor | None = None,
        endpoint_temporal_world_to_camera: Tensor | None = None,
        current_temporal_image_sizes: Tensor | None = None,
        endpoint_temporal_image_sizes: Tensor | None = None,
        current_temporal_view_validity: Tensor | None = None,
        endpoint_temporal_view_validity: Tensor | None = None,
        current_temporal_offsets: Tensor | None = None,
        endpoint_temporal_offsets: Tensor | None = None,
        initial_translation: Tensor | None = None,
    ) -> GeometryEffectTargets:
        two_d_targets = self.two_d_teacher(
            current_masks=current_masks,
            endpoint_masks=endpoint_masks,
            current_mask_validity=current_mask_validity,
            endpoint_mask_validity=endpoint_mask_validity,
            current_mask_confidence=current_mask_confidence,
            endpoint_mask_confidence=endpoint_mask_confidence,
            current_view_validity=current_view_validity,
            endpoint_view_validity=endpoint_view_validity,
        )
        if not self.enable_3d:
            metrics = dict(two_d_targets.metrics)
            zero = two_d_targets.values.sum() * 0.0
            metrics.update(
                {
                    "teacher_version_fast_v2": zero,
                    "three_d_pair_valid_fraction": zero,
                    "three_d_pair_mean_confidence": zero,
                    "current_frame_offset": zero,
                    "endpoint_frame_offset": zero,
                }
            )
            return GeometryEffectTargets(
                values=two_d_targets.values,
                weights=two_d_targets.weights,
                validity=two_d_targets.validity,
                two_d_dim=two_d_targets.two_d_dim,
                metrics=metrics,
            )
        geometry = {
            "current_intrinsics": current_intrinsics,
            "endpoint_intrinsics": endpoint_intrinsics,
            "current_world_to_camera": current_world_to_camera,
            "endpoint_world_to_camera": endpoint_world_to_camera,
            "current_image_sizes": current_image_sizes,
            "endpoint_image_sizes": endpoint_image_sizes,
            "current_view_validity": current_view_validity,
            "endpoint_view_validity": endpoint_view_validity,
        }
        missing = [name for name, value in geometry.items() if value is None]
        if missing:
            raise ValueError(
                f"Fast 3D effect teacher requires calibrated views; missing={missing}."
            )

        current = select_temporal_fallback(
            masks=current_masks,
            mask_validity=current_mask_validity,
            mask_confidence=current_mask_confidence,
            intrinsics=current_intrinsics,
            world_to_camera=current_world_to_camera,
            image_sizes=current_image_sizes,
            view_validity=current_view_validity,
            temporal_masks=current_temporal_masks,
            temporal_mask_validity=current_temporal_mask_validity,
            temporal_mask_confidence=current_temporal_mask_confidence,
            temporal_intrinsics=current_temporal_intrinsics,
            temporal_world_to_camera=current_temporal_world_to_camera,
            temporal_image_sizes=current_temporal_image_sizes,
            temporal_view_validity=current_temporal_view_validity,
            temporal_offsets=current_temporal_offsets,
            enabled=self.temporal_fallback,
            min_mask_fraction=self.min_mask_fraction,
            min_confidence=self.temporal_min_confidence,
            offset_decay=self.temporal_offset_decay,
        )
        endpoint = select_temporal_fallback(
            masks=endpoint_masks,
            mask_validity=endpoint_mask_validity,
            mask_confidence=endpoint_mask_confidence,
            intrinsics=endpoint_intrinsics,
            world_to_camera=endpoint_world_to_camera,
            image_sizes=endpoint_image_sizes,
            view_validity=endpoint_view_validity,
            temporal_masks=endpoint_temporal_masks,
            temporal_mask_validity=endpoint_temporal_mask_validity,
            temporal_mask_confidence=endpoint_temporal_mask_confidence,
            temporal_intrinsics=endpoint_temporal_intrinsics,
            temporal_world_to_camera=endpoint_temporal_world_to_camera,
            temporal_image_sizes=endpoint_temporal_image_sizes,
            temporal_view_validity=endpoint_temporal_view_validity,
            temporal_offsets=endpoint_temporal_offsets,
            enabled=self.temporal_fallback,
            min_mask_fraction=self.min_mask_fraction,
            min_confidence=self.temporal_min_confidence,
            offset_decay=self.temporal_offset_decay,
        )
        current_hull = self.current_hull_teacher(
            target_masks=current.masks,
            mask_validity=current.mask_validity,
            mask_confidence=current.mask_confidence,
            intrinsics=current.intrinsics,
            world_to_camera=current.world_to_camera,
            image_sizes=current.image_sizes,
            view_validity=current.view_validity,
        )
        current_quality = self._hull_row_quality(current_hull)
        offset_penalty = torch.pow(
            torch.full_like(current_quality, self.temporal_offset_decay),
            0.5
            * (
                current.offsets.abs().float().mean(dim=1)
                + endpoint.offsets.abs().float().mean(dim=1)
            ),
        )
        translation = self.translation_search(
            current_points=current_hull.xyz_world,
            point_validity=current_hull.point_validity,
            point_confidence=current_hull.point_confidence,
            endpoint_masks=endpoint.masks,
            endpoint_mask_validity=endpoint.mask_validity,
            endpoint_mask_confidence=endpoint.mask_confidence,
            endpoint_intrinsics=endpoint.intrinsics,
            endpoint_world_to_camera=endpoint.world_to_camera,
            endpoint_image_sizes=endpoint.image_sizes,
            endpoint_view_validity=endpoint.view_validity,
            current_mask_quality=current_quality,
            initial_translation=initial_translation,
            temporal_offset_penalty=offset_penalty,
        )
        values = two_d_targets.values.clone()
        weights = two_d_targets.weights.clone()
        validity = two_d_targets.validity.clone()
        normalized_translation = translation.translation_world / self.xyz_scale.to(
            device=current_masks.device
        )[None]
        values[:, self.two_d_dim :] = normalized_translation
        weights[:, self.two_d_dim :] = translation.confidence[:, None].expand(-1, 3)
        validity[:, self.two_d_dim :] = translation.validity[:, None].expand(-1, 3)
        metrics = dict(two_d_targets.metrics)
        zero = values.sum() * 0.0
        metrics.update(
            {
                "teacher_version_fast_v2": zero + 1.0,
                "three_d_pair_valid_fraction": translation.validity.float().mean(),
                "three_d_pair_mean_confidence": translation.confidence.sum()
                / translation.validity.float().sum().clamp_min(1.0),
                "current_frame_offset": (
                    current.offsets.float() * current.view_validity.float()
                ).sum()
                / current.view_validity.float().sum().clamp_min(1.0),
                "endpoint_frame_offset": (
                    endpoint.offsets.float() * endpoint.view_validity.float()
                ).sum()
                / endpoint.view_validity.float().sum().clamp_min(1.0),
                "current_frame_abs_offset": (
                    current.offsets.abs().float() * current.view_validity.float()
                ).sum()
                / current.view_validity.float().sum().clamp_min(1.0),
                "endpoint_frame_abs_offset": (
                    endpoint.offsets.abs().float() * endpoint.view_validity.float()
                ).sum()
                / endpoint.view_validity.float().sum().clamp_min(1.0),
            }
        )
        metrics.update(
            {f"current_hull_v2/{name}": value for name, value in current_hull.metrics.items()}
        )
        metrics.update(translation.metrics)
        metrics["overall_valid_fraction"] = validity.float().mean()
        metrics["overall_weight_sum"] = weights.sum()
        return GeometryEffectTargets(
            values=values.detach(),
            weights=weights.detach(),
            validity=validity.detach(),
            two_d_dim=self.two_d_dim,
            metrics={name: value.detach() for name, value in metrics.items()},
        )


__all__ = [
    "CouplingDecision",
    "FastMaskVisualHullTeacherV2",
    "FastTargetGeometryEffectTeacherV2",
    "RelativeTranslationOutput",
    "RelativeTranslationSearchV2",
    "TemporalSelection",
    "VALID_ALIGNMENT_MODES",
    "VALID_COUPLING_SCHEDULES",
    "VALID_GEO_LOSS_MODES",
    "mask_distance_transform",
    "resolve_coupling_decision",
    "resolve_translation_range_from_statistics",
    "summarize_translation_statistics",
    "select_temporal_fallback",
]
