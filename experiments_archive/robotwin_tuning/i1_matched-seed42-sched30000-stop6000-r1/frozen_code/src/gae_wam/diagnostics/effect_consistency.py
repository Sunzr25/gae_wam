"""Effect-space metrics shared by replay generation and offline analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from gae_wam.models.backbones.geometric_effect_alignment import (
    TargetGeometryEffectTeacher,
)


XYZ_SCALE_METERS = np.asarray([0.20, 0.20, 0.20], dtype=np.float32)


@dataclass(frozen=True)
class VisualEffect:
    values: np.ndarray
    weights: np.ndarray
    validity: np.ndarray
    two_d_dim: int
    metrics: dict[str, float]


def _as_mask_tensor(masks: np.ndarray | Sequence[np.ndarray]) -> torch.Tensor:
    value = np.asarray(masks, dtype=np.float32)
    if value.ndim != 3:
        raise ValueError(f"Expected masks [V,H,W], got {value.shape}.")
    return torch.from_numpy(value[:, None]).unsqueeze(0)


@torch.no_grad()
def visual_effect_from_masks(
    *,
    current_masks: np.ndarray,
    endpoint_masks: np.ndarray,
    current_valid: np.ndarray,
    endpoint_valid: np.ndarray,
    current_confidence: np.ndarray,
    endpoint_confidence: np.ndarray,
    intrinsics: np.ndarray,
    world_to_camera: np.ndarray,
    image_sizes: np.ndarray,
    view_valid: np.ndarray,
    max_views: int = 3,
) -> VisualEffect:
    """Compute the exact training-time 2D+3D teacher on one replay pair."""

    current = _as_mask_tensor(current_masks)
    endpoint = _as_mask_tensor(endpoint_masks)
    views = int(current.shape[1])
    teacher = TargetGeometryEffectTeacher(max_views=max_views, enable_3d=True).eval()
    kwargs = {
        "current_masks": current,
        "endpoint_masks": endpoint,
        "current_mask_validity": torch.as_tensor(current_valid, dtype=torch.bool).reshape(1, views),
        "endpoint_mask_validity": torch.as_tensor(endpoint_valid, dtype=torch.bool).reshape(1, views),
        "current_mask_confidence": torch.as_tensor(current_confidence, dtype=torch.float32).reshape(1, views),
        "endpoint_mask_confidence": torch.as_tensor(endpoint_confidence, dtype=torch.float32).reshape(1, views),
        "current_intrinsics": torch.as_tensor(intrinsics, dtype=torch.float32).unsqueeze(0),
        "endpoint_intrinsics": torch.as_tensor(intrinsics, dtype=torch.float32).unsqueeze(0),
        "current_world_to_camera": torch.as_tensor(world_to_camera, dtype=torch.float32).unsqueeze(0),
        "endpoint_world_to_camera": torch.as_tensor(world_to_camera, dtype=torch.float32).unsqueeze(0),
        "current_image_sizes": torch.as_tensor(image_sizes, dtype=torch.float32).unsqueeze(0),
        "endpoint_image_sizes": torch.as_tensor(image_sizes, dtype=torch.float32).unsqueeze(0),
        "current_view_validity": torch.as_tensor(view_valid, dtype=torch.bool).reshape(1, views),
        "endpoint_view_validity": torch.as_tensor(view_valid, dtype=torch.bool).reshape(1, views),
    }
    output = teacher(**kwargs)
    return VisualEffect(
        values=output.values[0].cpu().numpy(),
        weights=output.weights[0].cpu().numpy(),
        validity=output.validity[0].cpu().numpy(),
        two_d_dim=int(output.two_d_dim),
        metrics={key: float(value.float().item()) for key, value in output.metrics.items()},
    )


def effect_consistency_metrics(
    *,
    visual: VisualEffect,
    exec_2d: np.ndarray,
    exec_2d_validity: np.ndarray,
    object_translation_m: np.ndarray,
) -> dict[str, float | bool | list[float]]:
    """Compare visual-implied effect with the executed simulator consequence."""

    exec_2d = np.asarray(exec_2d, dtype=np.float32).reshape(-1)
    exec_2d_validity = np.asarray(exec_2d_validity, dtype=bool).reshape(-1)
    if exec_2d.size != visual.two_d_dim:
        raise ValueError(f"exec_2d has width {exec_2d.size}, expected {visual.two_d_dim}.")
    translation_m = np.asarray(object_translation_m, dtype=np.float32).reshape(3)
    exec_3d = translation_m / XYZ_SCALE_METERS

    visual_2d = visual.values[: visual.two_d_dim]
    visual_3d = visual.values[visual.two_d_dim : visual.two_d_dim + 3]
    valid_2d = visual.validity[: visual.two_d_dim] & exec_2d_validity
    valid_3d = visual.validity[visual.two_d_dim : visual.two_d_dim + 3]
    weight_2d = visual.weights[: visual.two_d_dim] * valid_2d.astype(np.float32)
    weight_3d = visual.weights[visual.two_d_dim : visual.two_d_dim + 3] * valid_3d.astype(np.float32)

    delta_2d = np.abs(visual_2d - exec_2d)
    delta_3d = np.abs(visual_3d - exec_3d)
    denom_2d = float(weight_2d.sum())
    denom_3d = float(weight_3d.sum())
    e_2d = float((delta_2d * weight_2d).sum() / denom_2d) if denom_2d > 0 else float("nan")
    e_3d = float((delta_3d * weight_3d).sum() / denom_3d) if denom_3d > 0 else float("nan")
    all_delta = np.concatenate((delta_2d, delta_3d))
    all_weight = np.concatenate((weight_2d, weight_3d))
    all_denom = float(all_weight.sum())
    combined = float((all_delta * all_weight).sum() / all_denom) if all_denom > 0 else float("nan")
    return {
        "g_visual_2d": visual_2d.tolist(),
        "g_exec_2d": exec_2d.tolist(),
        "g_visual_3d_normalized": visual_3d.tolist(),
        "g_exec_3d_normalized": exec_3d.tolist(),
        "g_exec_translation_m": translation_m.tolist(),
        "e_va_2d": e_2d,
        "e_va_3d_normalized": e_3d,
        "e_va_3d_translation_l2_m": float(
            np.linalg.norm(visual_3d * XYZ_SCALE_METERS - translation_m)
        ) if bool(valid_3d.all()) else float("nan"),
        "e_va_combined": combined,
        "effect_2d_valid": bool(denom_2d > 0),
        "effect_3d_valid": bool(denom_3d > 0),
    }


def _weighted_distance(
    left: np.ndarray,
    right: np.ndarray,
    left_validity: np.ndarray,
    right_validity: np.ndarray,
    left_weights: np.ndarray,
    right_weights: np.ndarray,
) -> float:
    valid = np.asarray(left_validity, dtype=bool) & np.asarray(
        right_validity, dtype=bool
    )
    weights = np.minimum(
        np.asarray(left_weights, dtype=np.float32),
        np.asarray(right_weights, dtype=np.float32),
    ) * valid.astype(np.float32)
    denominator = float(weights.sum())
    if denominator <= 0.0:
        return float("nan")
    difference = np.abs(
        np.asarray(left, dtype=np.float32) - np.asarray(right, dtype=np.float32)
    )
    return float((difference * weights).sum() / denominator)


def triplet_effect_metrics(
    *,
    visual: VisualEffect,
    executed: VisualEffect,
    demo: VisualEffect,
    object_translation_exec_m: np.ndarray,
    object_translation_demo_m: np.ndarray,
    three_d_confidence_min: float = 0.50,
) -> dict[str, float | bool | list[float]]:
    """Compare visual, executed-action, and demonstration consequences."""

    dim = visual.two_d_dim
    if executed.two_d_dim != dim or demo.two_d_dim != dim:
        raise ValueError("Visual, executed, and demo effects must use one 2D width.")
    slices = slice(0, dim)
    e_visual_2d = _weighted_distance(
        visual.values[slices],
        demo.values[slices],
        visual.validity[slices],
        demo.validity[slices],
        visual.weights[slices],
        demo.weights[slices],
    )
    e_action_2d = _weighted_distance(
        executed.values[slices],
        demo.values[slices],
        executed.validity[slices],
        demo.validity[slices],
        executed.weights[slices],
        demo.weights[slices],
    )
    e_closure_2d = _weighted_distance(
        visual.values[slices],
        executed.values[slices],
        visual.validity[slices],
        executed.validity[slices],
        visual.weights[slices],
        executed.weights[slices],
    )

    visual_3d = np.asarray(visual.values[dim : dim + 3], dtype=np.float32)
    visual_3d_m = visual_3d * XYZ_SCALE_METERS
    exec_m = np.asarray(object_translation_exec_m, dtype=np.float32).reshape(3)
    demo_m = np.asarray(object_translation_demo_m, dtype=np.float32).reshape(3)
    visual_valid = bool(np.asarray(visual.validity[dim : dim + 3], dtype=bool).all())
    confidence = float(visual.metrics.get("three_d_pair_mean_confidence", 0.0))
    high_confidence = bool(visual_valid and confidence >= three_d_confidence_min)

    demo_2d = np.asarray(demo.values[:dim], dtype=np.float32)
    demo_2d_valid = np.asarray(demo.validity[:dim], dtype=bool)
    demo_2d_norm = (
        float(np.linalg.norm(demo_2d[demo_2d_valid]))
        if demo_2d_valid.any()
        else float("nan")
    )
    demo_2d_nonzero = bool(np.isfinite(demo_2d_norm) and demo_2d_norm > 0.01)
    demo_3d_nonzero = bool(float(np.linalg.norm(demo_m)) > 0.002)
    return {
        "g_visual_2d": np.asarray(visual.values[:dim]).tolist(),
        "g_exec_2d": np.asarray(executed.values[:dim]).tolist(),
        "g_demo_2d": demo_2d.tolist(),
        "g_visual_3d_normalized": visual_3d.tolist(),
        "g_visual_translation_m": visual_3d_m.tolist(),
        "g_exec_translation_m": exec_m.tolist(),
        "g_demo_translation_m": demo_m.tolist(),
        "e_visual_2d": e_visual_2d,
        "e_action_2d": e_action_2d,
        "e_closure_2d": e_closure_2d,
        "e_visual_3d_l2_m": (
            float(np.linalg.norm(visual_3d_m - demo_m))
            if high_confidence
            else float("nan")
        ),
        "e_action_3d_l2_m": (
            float(np.linalg.norm(exec_m - demo_m))
            if high_confidence
            else float("nan")
        ),
        "e_closure_3d_l2_m": (
            float(np.linalg.norm(visual_3d_m - exec_m))
            if high_confidence
            else float("nan")
        ),
        "effect_2d_valid": bool(
            np.isfinite(e_visual_2d)
            and np.isfinite(e_action_2d)
            and np.isfinite(e_closure_2d)
        ),
        "effect_3d_teacher_valid": visual_valid,
        "effect_3d_teacher_confidence": confidence,
        "effect_3d_high_confidence_valid": high_confidence,
        "demo_effect_2d_norm": demo_2d_norm,
        "demo_effect_3d_norm_m": float(np.linalg.norm(demo_m)),
        "demo_effect_2d_nonzero": demo_2d_nonzero,
        "demo_effect_3d_nonzero": demo_3d_nonzero,


        "demo_effect_nonzero": demo_3d_nonzero,
    }


def image_fidelity_metrics(reference: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    reference = np.asarray(reference, dtype=np.float32)
    prediction = np.asarray(prediction, dtype=np.float32)
    if reference.shape != prediction.shape:
        raise ValueError(f"Image shape mismatch: {reference.shape} != {prediction.shape}.")
    difference = prediction - reference
    mae = float(np.mean(np.abs(difference)))
    mse = float(np.mean(np.square(difference)))
    psnr = float(10.0 * np.log10((255.0**2) / max(mse, 1e-8)))
    return {"mae": mae, "psnr": psnr}
