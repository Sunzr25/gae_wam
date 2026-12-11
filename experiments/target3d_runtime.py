"""Runtime contract and perturbation utilities for target-centric 3D inference."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch


CAMERA_NAMES_LIBERO = ("agentview", "robot0_eye_in_hand")
CAMERA_NAMES_ROBOTWIN = ("head_camera", "left_camera", "right_camera")


@dataclass(frozen=True)
class CameraGeometry:
    camera_intrinsics_cv: np.ndarray
    world_to_camera_cv: np.ndarray
    view_valid: np.ndarray
    camera_image_size: np.ndarray

    def validate(self, *, expected_views: int | None = None) -> "CameraGeometry":
        intrinsics = np.asarray(self.camera_intrinsics_cv)
        extrinsics = np.asarray(self.world_to_camera_cv)
        valid = np.asarray(self.view_valid)
        sizes = np.asarray(self.camera_image_size)
        views = int(intrinsics.shape[0]) if intrinsics.ndim >= 1 else -1
        if expected_views is not None and views != int(expected_views):
            raise ValueError(f"Expected {expected_views} camera views, got {views}.")
        if intrinsics.shape != (views, 3, 3):
            raise ValueError(f"camera_intrinsics_cv must be [C,3,3], got {intrinsics.shape}.")
        if extrinsics.shape != (views, 4, 4):
            raise ValueError(f"world_to_camera_cv must be [C,4,4], got {extrinsics.shape}.")
        if valid.shape != (views,):
            raise ValueError(f"view_valid must be [C], got {valid.shape}.")
        if sizes.shape != (views, 2):
            raise ValueError(f"camera_image_size must be [C,2], got {sizes.shape}.")
        if not np.isfinite(intrinsics).all() or not np.isfinite(extrinsics).all():
            raise ValueError("Camera calibration contains NaN or infinity.")
        if np.any(sizes <= 0):
            raise ValueError(f"camera_image_size must be positive, got {sizes.tolist()}.")
        expected_last_row = np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        if not np.allclose(extrinsics[:, 3, :], expected_last_row, atol=1e-5):
            raise ValueError("world_to_camera_cv must have homogeneous last row [0,0,0,1].")
        if not bool(valid.any()):
            raise ValueError("At least one camera view must remain valid.")
        return self

    def as_infer_kwargs(self, *, device: torch.device | str) -> dict[str, torch.Tensor]:
        self.validate()
        return {
            "camera_intrinsics_cv": torch.as_tensor(
                self.camera_intrinsics_cv, dtype=torch.float32, device=device
            ).unsqueeze(0),
            "world_to_camera_cv": torch.as_tensor(
                self.world_to_camera_cv, dtype=torch.float32, device=device
            ).unsqueeze(0),
            "view_valid": torch.as_tensor(
                self.view_valid, dtype=torch.bool, device=device
            ).unsqueeze(0),
            "camera_image_size": torch.as_tensor(
                self.camera_image_size, dtype=torch.float32, device=device
            ).unsqueeze(0),
        }


def model_uses_target3d(model: Any) -> bool:
    if not bool(getattr(model, "target_module_enabled", False)):
        return False
    config = getattr(model, "target_module_config", None)
    if isinstance(config, Mapping):
        return str(config.get("mode", "target_3d")).strip().lower() == "target_3d"
    module = getattr(model, "target_geometry_module", None)
    mode = getattr(module, "mode", "target_3d")
    return str(mode).strip().lower() == "target_3d"


def invoke_target3d_replan(
    model: Any,
    infer_kwargs: Mapping[str, Any],
    *,
    geometry: CameraGeometry,
    previous_target_state: Any,
    allow_initial_mask: bool = False,
) -> tuple[dict[str, Any], Any]:
    """Invoke one target3d replan and return the next persistent target state."""

    kwargs = dict(infer_kwargs)
    forbidden = sorted(
        key for key in kwargs if "depth" in str(key).lower() or "sam" in str(key).lower()
    )
    if forbidden:
        raise ValueError(
            f"Online depth/SAM inputs are forbidden in standard target3d inference: {forbidden}."
        )
    if (
        kwargs.get("input_mask") is not None
        or kwargs.get("initial_target_mask") is not None
    ) and not allow_initial_mask:
        raise ValueError(
            "input_mask is disabled in standard target3d inference; enable it only for a mask ablation."
        )
    kwargs.update(geometry.as_infer_kwargs(device=getattr(model, "device", "cpu")))
    kwargs["previous_target_state"] = previous_target_state
    kwargs["return_target_state"] = True
    with torch.no_grad():
        prediction = model.infer_action(**kwargs)
    if not isinstance(prediction, dict) or "target_state" not in prediction:
        raise KeyError(
            "target3d model must return target_state when return_target_state=true."
        )
    return prediction, prediction["target_state"]


def summarize_target_state(target_state: Any) -> dict[str, float]:
    """Return cheap scalar diagnostics from one target3d replan."""

    auxiliary = getattr(target_state, "auxiliary", None)
    if not isinstance(auxiliary, Mapping):
        return {}
    result: dict[str, float] = {}

    future_visibility = getattr(target_state, "future_visibility", None)
    if torch.is_tensor(future_visibility) and future_visibility.numel() > 0:
        value = future_visibility.detach().float()
        result["future_visibility_mean"] = float(value.mean().cpu())
        result["future_visibility_max"] = float(value.max().cpu())
    future_uncertainty = getattr(target_state, "future_uncertainty", None)
    if torch.is_tensor(future_uncertainty) and future_uncertainty.numel() > 0:
        value = future_uncertainty.detach().float()
        result["future_uncertainty_mean"] = float(value.mean().cpu())
        result["future_uncertainty_max"] = float(value.max().cpu())
    current_reference = getattr(target_state, "current_reference", None)
    future_reference = getattr(target_state, "future_reference", None)
    if (
        torch.is_tensor(current_reference)
        and torch.is_tensor(future_reference)
        and current_reference.shape == future_reference.shape
    ):
        displacement = (
            future_reference.detach().float()
            - current_reference.detach().float()
        ).norm(dim=-1)
        result["future_displacement_m_mean"] = float(displacement.mean().cpu())
        result["future_displacement_m_max"] = float(displacement.max().cpu())

    def add_stats(name: str, key: str, *, finite_only: bool = False) -> None:
        value = auxiliary.get(key)
        if not torch.is_tensor(value) or value.numel() == 0:
            return
        tensor = value.detach().float()
        if finite_only:
            tensor = tensor[torch.isfinite(tensor)]
            if tensor.numel() == 0:
                return
        result[f"{name}_mean"] = float(tensor.mean().cpu())
        result[f"{name}_max"] = float(tensor.max().cpu())

    add_stats("previous_weight", "temporal_previous_weight")
    add_stats(
        "reprojection_error",
        "temporal_reprojection_error",
        finite_only=True,
    )
    add_stats("temporal_drift_m", "temporal_reference_drift")
    add_stats("trust_region_ratio", "trust_region_ratio")
    add_stats("target_kv_confidence", "target_kv_confidence")
    add_stats("target_reliability_score", "target_reliability_score")
    add_stats("target_reliability_gain", "target_reliability_gain")
    add_stats("target_action_geometry_score", "target_action_geometry_score")
    add_stats("target_action_semantic_score", "target_action_semantic_score")
    add_stats("target_action_reliability_score", "target_action_reliability_score")
    add_stats("target_action_base_gate", "target_action_base_gate")
    add_stats("target_action_utility", "target_action_utility")
    add_stats("target_action_utility_gate", "target_action_utility_gate")
    add_stats("target_action_final_gate", "target_action_final_gate")
    add_stats("target_action_cap_scale", "target_action_cap_scale")
    add_stats("target_action_cap_saturated", "target_action_cap_saturated")
    add_stats("target_action_base_rms", "target_action_base_rms")
    add_stats(
        "target_action_residual_raw_rms",
        "target_action_residual_raw_rms",
    )
    add_stats(
        "target_action_residual_capped_rms",
        "target_action_residual_capped_rms",
    )
    add_stats(
        "target_action_residual_gated_rms",
        "target_action_residual_gated_rms",
    )
    add_stats(
        "target_kv_rms_before_reliability",
        "target_kv_rms_before_reliability",
    )
    add_stats(
        "target_kv_rms_after_reliability",
        "target_kv_rms_after_reliability",
    )
    add_stats(
        "target_film_rms_before_reliability",
        "target_film_rms_before_reliability",
    )
    add_stats(
        "target_film_rms_after_reliability",
        "target_film_rms_after_reliability",
    )
    for name, key in (
        ("current_triangulation_valid_fraction", "current_triangulation_valid"),
        ("previous_valid_fraction", "temporal_previous_valid"),
        ("triangulation_fallback_fraction", "triangulation_fallback"),
        (
            "target_reliability_suppressed_fraction",
            "target_reliability_suppressed",
        ),
    ):
        value = auxiliary.get(key)
        if torch.is_tensor(value) and value.numel() > 0:
            result[name] = float(value.detach().float().mean().cpu())
    return result


def aggregate_target_diagnostics(
    records: Sequence[Mapping[str, float]],
) -> dict[str, Any]:
    """Aggregate per-replan scalar diagnostics for an evaluation result."""

    keys = sorted({key for record in records for key in record})
    result: dict[str, Any] = {"replans": len(records)}
    for key in keys:
        values = np.asarray(
            [float(record[key]) for record in records if key in record],
            dtype=np.float64,
        )
        if values.size:
            result[key] = {
                "mean": float(values.mean()),
                "p50": float(np.percentile(values, 50)),
                "p95": float(np.percentile(values, 95)),
            }
    return result


def center_crop_resize_affine(
    source_size_hw: Sequence[int],
    target_size_hw: Sequence[int],
    *,
    rotate_180: bool,
) -> np.ndarray:
    """Return the pixel affine matching PIL resize + centered crop."""

    source_h, source_w = (int(value) for value in source_size_hw)
    target_h, target_w = (int(value) for value in target_size_hw)
    if min(source_h, source_w, target_h, target_w) <= 0:
        raise ValueError("Image sizes must be positive.")
    scale = max(target_w / source_w, target_h / source_h)
    resized_w = round(source_w * scale)
    resized_h = round(source_h * scale)
    left = max((resized_w - target_w) // 2, 0)
    top = max((resized_h - target_h) // 2, 0)
    resize = np.asarray(
        [[resized_w / source_w, 0.0, 0.0], [0.0, resized_h / source_h, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    crop = np.asarray([[1.0, 0.0, -left], [0.0, 1.0, -top], [0.0, 0.0, 1.0]], dtype=np.float32)
    if not rotate_180:
        return crop @ resize
    rotate = np.asarray(
        [[-1.0, 0.0, source_w - 1.0], [0.0, -1.0, source_h - 1.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return crop @ resize @ rotate


def resize_intrinsics(
    intrinsics: np.ndarray,
    source_sizes_hw: Sequence[Sequence[int]],
    target_sizes_hw: Sequence[Sequence[int]],
    *,
    rotate_180: bool = False,
    center_crop: bool = False,
) -> np.ndarray:
    matrices = np.asarray(intrinsics, dtype=np.float32)
    source = np.asarray(source_sizes_hw, dtype=np.int64)
    target = np.asarray(target_sizes_hw, dtype=np.int64)
    if matrices.ndim != 3 or matrices.shape[-2:] != (3, 3):
        raise ValueError(f"intrinsics must be [C,3,3], got {matrices.shape}.")
    if source.shape != (len(matrices), 2) or target.shape != source.shape:
        raise ValueError("source_sizes_hw and target_sizes_hw must both be [C,2].")
    output = []
    for matrix, source_hw, target_hw in zip(matrices, source, target):
        if center_crop:
            affine = center_crop_resize_affine(
                source_hw, target_hw, rotate_180=rotate_180
            )
        else:
            source_h, source_w = source_hw.tolist()
            target_h, target_w = target_hw.tolist()
            affine = np.asarray(
                [[target_w / source_w, 0.0, 0.0], [0.0, target_h / source_h, 0.0], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            )
            if rotate_180:
                rotate = np.asarray(
                    [[-1.0, 0.0, source_w - 1.0], [0.0, -1.0, source_h - 1.0], [0.0, 0.0, 1.0]],
                    dtype=np.float32,
                )
                affine = affine @ rotate
        output.append(affine @ matrix)
    return np.stack(output).astype(np.float32, copy=False)


def robotwin_geometry_from_observation(
    observation: Mapping[str, Any],
    *,
    output_sizes_hw: Sequence[Sequence[int]],
) -> CameraGeometry:
    """Read SAPIEN OpenCV calibration already exposed by RoboTwin ``get_obs``."""

    obs_data = observation.get("observation")
    if not isinstance(obs_data, Mapping):
        raise KeyError("RoboTwin observation is missing mapping key 'observation'.")
    intrinsics = []
    extrinsics = []
    source_sizes = []
    valid = []
    missing: list[str] = []
    for camera_name in CAMERA_NAMES_ROBOTWIN:
        camera = obs_data.get(camera_name)
        if not isinstance(camera, Mapping):
            missing.append(camera_name)
            continue
        if "intrinsic_cv" not in camera or "extrinsic_cv" not in camera or "rgb" not in camera:
            missing.append(camera_name)
            continue
        rgb = np.asarray(camera["rgb"])
        if rgb.ndim != 3:
            raise ValueError(f"{camera_name}.rgb must be [H,W,C], got {rgb.shape}.")
        intrinsics.append(np.asarray(camera["intrinsic_cv"], dtype=np.float32))
        extrinsic = np.asarray(camera["extrinsic_cv"], dtype=np.float32)


        if extrinsic.shape == (3, 4):
            homogeneous = np.eye(4, dtype=np.float32)
            homogeneous[:3] = extrinsic
            extrinsic = homogeneous
        elif extrinsic.shape != (4, 4):
            raise ValueError(
                f"{camera_name}.extrinsic_cv must be [3,4] or [4,4], "
                f"got {extrinsic.shape}."
            )
        extrinsics.append(extrinsic)
        source_sizes.append((int(rgb.shape[0]), int(rgb.shape[1])))
        valid.append(True)
    if missing:
        raise KeyError(
            "RoboTwin target3d requires RGB plus exact intrinsic_cv/extrinsic_cv for "
            f"{list(CAMERA_NAMES_ROBOTWIN)}; missing or incomplete: {missing}. "
            "Do not substitute identity matrices."
        )
    target_sizes = np.asarray(output_sizes_hw, dtype=np.int64)
    resized_intrinsics = resize_intrinsics(
        np.stack(intrinsics),
        source_sizes,
        target_sizes,
    )
    return CameraGeometry(
        camera_intrinsics_cv=resized_intrinsics,
        world_to_camera_cv=np.stack(extrinsics).astype(np.float32, copy=False),
        view_valid=np.asarray(valid, dtype=np.bool_),
        camera_image_size=target_sizes.astype(np.float32),
    ).validate(expected_views=3)


def robotwin_agent_positions_from_observation(
    observation: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Return current RoboTwin left/right end-effector XYZ anchors."""

    endpose = observation.get("endpose")
    if not isinstance(endpose, Mapping):
        raise KeyError(
            "RoboTwin Target3D requires get_obs()['endpose']; enable endpose in "
            "the evaluation data_type instead of estimating it from joints."
        )
    positions = []
    valid = []
    missing = []
    for key in ("left_endpose", "right_endpose"):
        if key not in endpose:
            missing.append(key)
            continue
        pose = np.asarray(endpose[key], dtype=np.float32).reshape(-1)
        if pose.size < 3:
            raise ValueError(f"RoboTwin {key} must contain at least XYZ, got {pose.shape}.")
        xyz = pose[:3]
        positions.append(xyz)
        valid.append(bool(np.isfinite(xyz).all()))
    if missing:
        raise KeyError(f"RoboTwin endpose is missing bimanual anchors: {missing}.")
    positions_array = np.stack(positions).astype(np.float32, copy=False)
    valid_array = np.asarray(valid, dtype=np.bool_)
    if not bool(valid_array.all()):
        raise ValueError("RoboTwin current end-effector positions contain NaN or infinity.")
    return positions_array, valid_array


def libero_geometry_from_sim(
    env: Any,
    *,
    source_size_hw: Sequence[int],
    output_sizes_hw: Sequence[Sequence[int]],
) -> CameraGeometry:
    """Extract exact current camera poses from a LIBERO/robosuite simulator."""

    sim = getattr(env, "sim", None)
    if sim is None or not hasattr(sim, "model") or not hasattr(sim, "data"):
        raise RuntimeError(
            "LIBERO target3d requires an environment exposing env.sim.model and "
            "env.sim.data. Calibration cannot be inferred from RGB alone."
        )
    source_h, source_w = (int(value) for value in source_size_hw)
    intrinsics = []
    extrinsics = []
    missing: list[str] = []
    cv_flip = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
    for camera_name in CAMERA_NAMES_LIBERO:
        try:
            camera_id = int(sim.model.camera_name2id(camera_name))
            fovy = float(sim.model.cam_fovy[camera_id])
            position = np.asarray(sim.data.cam_xpos[camera_id], dtype=np.float32)
            rotation_camera_to_world_mj = np.asarray(
                sim.data.cam_xmat[camera_id], dtype=np.float32
            ).reshape(3, 3)
        except Exception as exc:
            missing.append(f"{camera_name} ({exc!r})")
            continue
        focal = 0.5 * source_h / np.tan(np.deg2rad(fovy) / 2.0)
        intrinsics.append(
            np.asarray(
                [[focal, 0.0, source_w / 2.0], [0.0, focal, source_h / 2.0], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            )
        )
        camera_to_world = np.eye(4, dtype=np.float32)
        camera_to_world[:3, :3] = rotation_camera_to_world_mj @ cv_flip
        camera_to_world[:3, 3] = position
        extrinsics.append(np.linalg.inv(camera_to_world).astype(np.float32))
    if missing:
        raise RuntimeError(
            "LIBERO simulator did not expose exact calibration for all target3d "
            f"views: {missing}. Do not substitute identity matrices."
        )
    target_sizes = np.asarray(output_sizes_hw, dtype=np.int64)
    source_sizes = np.broadcast_to(
        np.asarray([source_h, source_w], dtype=np.int64), (2, 2)
    )
    transformed_intrinsics = resize_intrinsics(
        np.stack(intrinsics),
        source_sizes,
        target_sizes,
        rotate_180=True,
        center_crop=True,
    )
    return CameraGeometry(
        camera_intrinsics_cv=transformed_intrinsics,
        world_to_camera_cv=np.stack(extrinsics),
        view_valid=np.ones(2, dtype=np.bool_),
        camera_image_size=target_sizes.astype(np.float32),
    ).validate(expected_views=2)


def choose_dropped_views(
    num_views: int,
    *,
    drop_count: int,
    seed: int,
) -> tuple[int, ...]:
    if drop_count < 0 or drop_count >= num_views:
        raise ValueError(f"camera_drop_count must be in [0,{num_views - 1}], got {drop_count}.")
    if drop_count == 0:
        return ()
    rng = np.random.default_rng(int(seed))
    return tuple(sorted(int(value) for value in rng.choice(num_views, size=drop_count, replace=False)))


def perturb_geometry(
    geometry: CameraGeometry,
    *,
    dropped_views: Sequence[int] = (),
    rotation_std_deg: float = 0.0,
    translation_std_m: float = 0.0,
    intrinsics_std_fraction: float = 0.0,
    principal_point_std_px: float = 0.0,
    seed: int = 0,
) -> CameraGeometry:
    """Apply reproducible camera-drop/calibration-noise evaluation perturbations."""

    geometry.validate()
    rng = np.random.default_rng(int(seed))
    intrinsics = np.asarray(geometry.camera_intrinsics_cv, dtype=np.float32).copy()
    extrinsics = np.asarray(geometry.world_to_camera_cv, dtype=np.float32).copy()
    valid = np.asarray(geometry.view_valid, dtype=np.bool_).copy()
    for index in dropped_views:
        if not 0 <= int(index) < len(valid):
            raise IndexError(f"Dropped view index {index} is outside [0,{len(valid)}).")
        valid[int(index)] = False

    def _skew(vector: np.ndarray) -> np.ndarray:
        x, y, z = vector.tolist()
        return np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)

    for view in range(len(valid)):
        rotation_vector = rng.normal(0.0, np.deg2rad(rotation_std_deg), size=3)
        angle = float(np.linalg.norm(rotation_vector))
        if angle > 0:
            axis = rotation_vector / angle
            skew = _skew(axis)
            rotation = np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)
        else:
            rotation = np.eye(3)
        delta = np.eye(4, dtype=np.float64)
        delta[:3, :3] = rotation
        delta[:3, 3] = rng.normal(0.0, translation_std_m, size=3)
        extrinsics[view] = (delta @ extrinsics[view]).astype(np.float32)
        focal_scale = 1.0 + rng.normal(0.0, intrinsics_std_fraction, size=2)
        intrinsics[view, 0, 0] *= float(focal_scale[0])
        intrinsics[view, 1, 1] *= float(focal_scale[1])
        intrinsics[view, 0, 2] += float(rng.normal(0.0, principal_point_std_px))
        intrinsics[view, 1, 2] += float(rng.normal(0.0, principal_point_std_px))
    return CameraGeometry(
        camera_intrinsics_cv=intrinsics,
        world_to_camera_cv=extrinsics,
        view_valid=valid,
        camera_image_size=np.asarray(geometry.camera_image_size, dtype=np.float32).copy(),
    ).validate()


class ReplanLatencyTracker:
    """Collect replan latency after warmup and report P50/P95."""

    def __init__(self, *, warmup: int = 20, measure: int = 100) -> None:
        if warmup < 0 or measure <= 0:
            raise ValueError("warmup must be non-negative and measure must be positive.")
        self.warmup = int(warmup)
        self.measure = int(measure)
        self.all_seconds: list[float] = []

    def add(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("Latency must be non-negative.")
        self.all_seconds.append(float(seconds))

    @property
    def complete(self) -> bool:
        return len(self.all_seconds) >= self.warmup + self.measure

    def summary(self) -> dict[str, Any]:
        measured = self.all_seconds[self.warmup : self.warmup + self.measure]
        result: dict[str, Any] = {
            "warmup_requested": self.warmup,
            "measure_requested": self.measure,
            "total_seen": len(self.all_seconds),
            "measured": len(measured),
            "complete": self.complete,
        }
        if measured:
            array = np.asarray(measured, dtype=np.float64)
            result.update(
                {
                    "mean_ms": float(array.mean() * 1000.0),
                    "p50_ms": float(np.percentile(array, 50) * 1000.0),
                    "p95_ms": float(np.percentile(array, 95) * 1000.0),
                    "min_ms": float(array.min() * 1000.0),
                    "max_ms": float(array.max() * 1000.0),
                }
            )
        return result

    def save_json(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(self.summary(), indent=2, sort_keys=True), encoding="utf-8")


class timed_replan:
    """Small context manager useful in simulator entrypoints and mock tests."""

    def __init__(self, tracker: ReplanLatencyTracker):
        self.tracker = tracker
        self.started = 0.0

    def __enter__(self) -> "timed_replan":
        self.started = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if exc_type is None:
            self.tracker.add(time.perf_counter() - self.started)
