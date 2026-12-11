"""Calibration-aware metrics for multi-view image editing."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

from gae_wam.models.backbones.visual_hull_alignment import (
    MaskVisualHullTeacher,
)


Tensor = torch.Tensor


def split_mosaic_views(
    mosaic: Tensor,
    *,
    num_views: int,
    layout: str,
) -> list[Tensor]:
    """Split ``[C,H,W]`` into camera images without resizing."""

    if mosaic.ndim != 3:
        raise ValueError("mosaic must be [C,H,W].")
    if num_views < 1:
        raise ValueError("num_views must be positive.")
    _, height, width = mosaic.shape
    key = str(layout).strip().lower()
    if num_views == 1:
        return [mosaic]
    if key in {"horizontal", "libero", "libero_horizontal"}:
        if width % num_views:
            raise ValueError("horizontal mosaic width must divide num_views.")
        tile_width = width // num_views
        return [
            mosaic[:, :, index * tile_width : (index + 1) * tile_width]
            for index in range(num_views)
        ]
    if key in {"vertical", "stacked_vertical"}:
        if height % num_views:
            raise ValueError("vertical mosaic height must divide num_views.")
        tile_height = height // num_views
        return [
            mosaic[:, index * tile_height : (index + 1) * tile_height, :]
            for index in range(num_views)
        ]
    if key in {"robotwin", "robotwin_t", "compact_288x256", "legacy_384x320"}:
        if num_views != 3 or height % 3 or width % 2:
            raise ValueError("RoboTwin T mosaic requires V=3, H%3=0, W%2=0.")
        top_height = 2 * height // 3
        half_width = width // 2
        return [
            mosaic[:, :top_height, :],
            mosaic[:, top_height:, :half_width],
            mosaic[:, top_height:, half_width:],
        ]
    raise ValueError(f"Unsupported multi-view mosaic layout {layout!r}.")


def _sample_views(images: Sequence[Tensor], grid: Tensor) -> Tensor:
    if grid.ndim != 3 or grid.shape[-1] != 2:
        raise ValueError("grid must be [V,N,2].")
    if len(images) != int(grid.shape[0]):
        raise ValueError("image count and projection-grid views must match.")
    sampled = []
    for view, image in enumerate(images):
        if image.ndim != 3:
            raise ValueError("each view image must be [C,H,W].")
        value = F.grid_sample(
            image.float().unsqueeze(0),
            grid[view].float().reshape(1, -1, 1, 2),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        sampled.append(value[0, :, :, 0].transpose(0, 1))
    return torch.stack(sampled, dim=0)


def _weighted_mean(value: Tensor, weight: Tensor) -> Tensor:
    return (value * weight).sum() / weight.sum().clamp_min(1e-6)


@torch.no_grad()
def calibrated_visual_hull_edit_metrics(
    prediction_rgb: Tensor,
    target_rgb: Tensor,
    *,
    target_masks: Tensor,
    mask_validity: Tensor,
    mask_confidence: Tensor,
    intrinsics: Tensor,
    world_to_camera: Tensor,
    image_sizes: Tensor,
    view_validity: Tensor,
    layout: str,
    predicted_mask: Tensor | None = None,
    teacher: MaskVisualHullTeacher | None = None,
) -> dict[str, float | int | None]:
    """Evaluate sparse calibrated multi-view consistency for one endpoint."""

    if prediction_rgb.shape != target_rgb.shape or prediction_rgb.ndim != 3:
        raise ValueError("prediction_rgb and target_rgb must match [3,H,W].")
    if target_masks.ndim != 4 or target_masks.shape[1] != 1:
        raise ValueError("target_masks must be [V,1,H,W].")
    views = int(target_masks.shape[0])
    expected = {
        "mask_validity": (views,),
        "mask_confidence": (views,),
        "intrinsics": (views, 3, 3),
        "world_to_camera": (views, 4, 4),
        "image_sizes": (views, 2),
        "view_validity": (views,),
    }
    values = {
        "mask_validity": mask_validity,
        "mask_confidence": mask_confidence,
        "intrinsics": intrinsics,
        "world_to_camera": world_to_camera,
        "image_sizes": image_sizes,
        "view_validity": view_validity,
    }
    for name, shape in expected.items():
        if tuple(values[name].shape) != shape:
            raise ValueError(f"{name} must have shape {shape}.")
    device = prediction_rgb.device
    teacher = teacher or MaskVisualHullTeacher()
    teacher = teacher.to(device)
    hull = teacher(
        target_masks=target_masks.to(device).unsqueeze(0),
        mask_validity=mask_validity.to(device).bool().unsqueeze(0),
        mask_confidence=mask_confidence.to(device).float().unsqueeze(0),
        intrinsics=intrinsics.to(device).float().unsqueeze(0),
        world_to_camera=world_to_camera.to(device).float().unsqueeze(0),
        image_sizes=image_sizes.to(device).unsqueeze(0),
        view_validity=view_validity.to(device).bool().unsqueeze(0),
    )
    point_valid = hull.point_validity[0]
    point_count = int(point_valid.sum().item())
    result: dict[str, float | int | None] = {
        "geometry_teacher_valid": bool(point_count >= teacher.min_points_per_row),
        "geometry_teacher_points": point_count,
        "geometry_teacher_mean_confidence": (
            None
            if point_count == 0
            else float(hull.point_confidence[0, point_valid].mean().item())
        ),
        "pred_cross_view_rgb_l1": None,
        "gt_cross_view_rgb_l1": None,
        "cross_view_residual_disagreement_l1": None,
        "pred_minus_gt_cross_view_rgb_l1": None,
        "predicted_mask_probe_support": None,
        "predicted_mask_all_view_probe_support": None,
    }
    if point_count < teacher.min_points_per_row:
        return result

    predicted_views = split_mosaic_views(
        prediction_rgb, num_views=views, layout=layout
    )
    target_views = split_mosaic_views(target_rgb, num_views=views, layout=layout)
    grid = hull.projection_grid[0]
    predicted_samples = _sample_views(predicted_views, grid)
    target_samples = _sample_views(target_views, grid)
    support = hull.view_validity[0]
    confidence = hull.point_confidence[0]
    pred_pair_values = []
    target_pair_values = []
    residual_pair_values = []
    pair_weights = []
    residual = predicted_samples - target_samples
    for first in range(views):
        for second in range(first + 1, views):
            pair_valid = support[first] & support[second] & point_valid
            pair_weight = confidence * pair_valid.float()
            pred_pair_values.append(
                (predicted_samples[first] - predicted_samples[second])
                .abs()
                .mean(dim=-1)
            )
            target_pair_values.append(
                (target_samples[first] - target_samples[second])
                .abs()
                .mean(dim=-1)
            )
            residual_pair_values.append(
                (residual[first] - residual[second]).abs().mean(dim=-1)
            )
            pair_weights.append(pair_weight)
    weights = torch.stack(pair_weights)
    if bool((weights > 0).any().item()):
        pred_l1 = _weighted_mean(torch.stack(pred_pair_values), weights)
        target_l1 = _weighted_mean(torch.stack(target_pair_values), weights)
        residual_l1 = _weighted_mean(
            torch.stack(residual_pair_values), weights
        )
        result.update(
            pred_cross_view_rgb_l1=float(pred_l1.item()),
            gt_cross_view_rgb_l1=float(target_l1.item()),
            cross_view_residual_disagreement_l1=float(residual_l1.item()),
            pred_minus_gt_cross_view_rgb_l1=float((pred_l1 - target_l1).item()),
        )

    if predicted_mask is not None:
        if predicted_mask.ndim != 2 or predicted_mask.shape != prediction_rgb.shape[-2:]:
            raise ValueError("predicted_mask must match mosaic [H,W].")
        mask_views = split_mosaic_views(
            predicted_mask.float().unsqueeze(0),
            num_views=views,
            layout=layout,
        )
        sampled_mask = _sample_views(mask_views, grid)[..., 0].clamp(0.0, 1.0)
        view_weight = support.float() * confidence[None]
        result["predicted_mask_probe_support"] = float(
            _weighted_mean(sampled_mask, view_weight).item()
        )
        all_view_valid = support.all(dim=0) & point_valid
        result["predicted_mask_all_view_probe_support"] = float(
            _weighted_mean(
                sampled_mask.amin(dim=0),
                confidence * all_view_valid.float(),
            ).item()
        )
    return result


__all__ = [
    "calibrated_visual_hull_edit_metrics",
    "split_mosaic_views",
]
