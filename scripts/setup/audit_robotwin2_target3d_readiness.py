#!/usr/bin/env python3
"""Fail-closed RoboTwin 2.0 readiness audit for Target3D."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import yaml


FORMAT_NAME = "robotwin_target3d_readiness_v1"
CAMERA_NAMES = ("head", "left_wrist", "right_wrist")
VIDEO_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
OBSERVATION_OFFSETS = (0, 16)
PILOT_TASKS = (
    "adjust_bottle",
    "pick_dual_bottles",
    "open_microwave",
    "handover_block",
    "stack_blocks_three",
)
PILOT_TASK_INDICES = {
    "adjust_bottle": 0,
    "handover_block": 8,
    "open_microwave": 17,
    "pick_dual_bottles": 19,
    "stack_blocks_three": 44,
}
PILOT_TARGET_ATTRIBUTES = {
    "adjust_bottle": ("bottle",),
    "pick_dual_bottles": ("bottle1", "bottle2"),
    "open_microwave": ("microwave",),
    "handover_block": ("box",),
    "stack_blocks_three": ("block1", "block2", "block3"),
}
NATIVE_MASK_SOURCE = "robotwin_simulator_native_target_actor_segmentation"
NATIVE_TARGET_POLICY = (
    "all_manipulated_task_objects_no_robot_arm_gripper_or_receptacle"
)
SAM3_MASK_SOURCE = "official_raw_hdf5_rgb_sam3_training_only"
SAM3_TARGET_POLICY = "task_relevant_objects_only_no_robot_arm_gripper"
GATES = ("collection", "pilot", "training")


class AuditError(RuntimeError):
    """A human-actionable readiness failure."""


@dataclass
class Check:
    name: str
    required_for: tuple[str, ...]
    status: str
    message: str
    details: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "required_for": list(self.required_for),
            "status": self.status,
            "message": self.message,
            "details": self.details,
        }


class Auditor:
    def __init__(self) -> None:
        self.checks: list[Check] = []

    def run(
        self,
        name: str,
        required_for: Sequence[str],
        function: Callable[[], dict[str, Any]],
    ) -> dict[str, Any] | None:
        try:
            details = function()
        except Exception as error:
            self.checks.append(
                Check(
                    name=name,
                    required_for=tuple(required_for),
                    status="fail",
                    message=f"{type(error).__name__}: {error}",
                    details={},
                )
            )
            return None
        self.checks.append(
            Check(
                name=name,
                required_for=tuple(required_for),
                status="pass",
                message="ready",
                details=details,
            )
        )
        return details


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AuditError(f"Expected a JSON object: {path}")
    return value


def _manifest_array(
    root: Path,
    manifest: dict[str, Any],
    name: str,
) -> np.ndarray:
    files = manifest.get("files")
    if not isinstance(files, dict) or name not in files:
        raise AuditError(f"Manifest is missing files.{name}: {root / 'manifest.json'}")
    resolved_root = root.resolve()
    path = (root / str(files[name])).resolve()
    try:
        path.relative_to(resolved_root)
    except ValueError as error:
        raise AuditError(f"files.{name} escapes the sidecar root: {path}") from error
    if not path.is_file():
        raise FileNotFoundError(path)
    return np.load(path, mmap_mode="r", allow_pickle=False)


def _require_equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise AuditError(f"{label}: expected {expected!r}, got {actual!r}")


def _sample_indices(length: int, maximum: int) -> np.ndarray:
    if length <= 0:
        raise AuditError("Cannot sample an empty array.")
    count = min(length, max(1, maximum))
    return np.unique(np.linspace(0, length - 1, count, dtype=np.int64))


def _clean_episode_indices(
    *, task_count: int, task_stride: int, clean_episodes_per_task: int
) -> np.ndarray:
    if task_count <= 0 or task_stride <= 0 or clean_episodes_per_task <= 0:
        raise AuditError("Task count, stride, and clean count must be positive.")
    if clean_episodes_per_task > task_stride:
        raise AuditError("clean_episodes_per_task cannot exceed task_stride.")
    return np.asarray(
        [
            task_index * task_stride + local_episode
            for task_index in range(task_count)
            for local_episode in range(clean_episodes_per_task)
        ],
        dtype=np.int64,
    )


def inspect_dataset(
    root: Path, *, expected_frames: int, expected_episodes: int
) -> dict[str, Any]:
    manifest = _read_json(root / "meta" / "info.json")
    _require_equal(manifest.get("codebase_version"), "v3.0", "LeRobot version")
    _require_equal(int(manifest.get("total_frames", -1)), expected_frames, "dataset frames")
    _require_equal(
        int(manifest.get("total_episodes", -1)), expected_episodes, "dataset episodes"
    )
    features = manifest.get("features")
    if not isinstance(features, dict):
        raise AuditError("Dataset info is missing features.")
    for key in VIDEO_KEYS:
        feature = features.get(key)
        if not isinstance(feature, dict) or feature.get("shape") != [480, 640, 3]:
            raise AuditError(f"Expected 480x640 RGB feature {key}, got {feature!r}.")
        video_root = root / "videos" / key
        if not video_root.is_dir() or not any(video_root.glob("chunk-*/*.mp4")):
            raise FileNotFoundError(f"No videos found for {key}: {video_root}")
    for key in ("action", "observation.state"):
        if features.get(key, {}).get("shape") != [14]:
            raise AuditError(f"Expected {key} shape [14].")
    episode_files = sorted((root / "meta" / "episodes").glob("**/*.parquet"))
    data_files = sorted((root / "data").glob("chunk-*/*.parquet"))
    if not episode_files or not data_files:
        raise FileNotFoundError("Dataset parquet metadata/data files are incomplete.")
    return {
        "root": str(root),
        "frames": expected_frames,
        "episodes": expected_episodes,
        "cameras": list(CAMERA_NAMES),
        "episode_parquet_files": len(episode_files),
        "data_parquet_files": len(data_files),
    }


def inspect_collection_configuration(robotwin_root: Path) -> dict[str, Any]:
    env_root = robotwin_root / "envs"
    config_root = robotwin_root / "task_config"
    target_mask_path = env_root / "target_mask.py"
    if not target_mask_path.is_file():
        raise FileNotFoundError(target_mask_path)
    spec = importlib.util.spec_from_file_location(
        "robotwin_readiness_target_mask", target_mask_path
    )
    if spec is None or spec.loader is None:
        raise AuditError(f"Cannot import target-mask resolver: {target_mask_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    mapping = getattr(module, "TASK_TARGET_ACTOR_ATTRIBUTES", None)
    if not isinstance(mapping, dict):
        raise AuditError("TASK_TARGET_ACTOR_ATTRIBUTES is missing.")
    for task in PILOT_TASKS:
        if not (env_root / f"{task}.py").is_file():
            raise FileNotFoundError(env_root / f"{task}.py")
        _require_equal(tuple(mapping.get(task, ())), PILOT_TARGET_ATTRIBUTES[task], task)

    expected_episodes = {
        "demo_clean_target_mask_pilot.yml": 1,
        "demo_clean_target_mask.yml": 50,
    }
    for filename, episodes in expected_episodes.items():
        path = config_root / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        _require_equal(config.get("episode_num"), episodes, f"{filename}.episode_num")
        _require_equal(config.get("use_seed"), True, f"{filename}.use_seed")
        cameras = config.get("camera", {})
        _require_equal(cameras.get("collect_head_camera"), True, "collect_head_camera")
        _require_equal(cameras.get("collect_wrist_camera"), True, "collect_wrist_camera")
        data_type = config.get("data_type", {})
        required = {
            "rgb": True,
            "target_actor_segmentation": True,
            "actor_segmentation": False,
            "mesh_segmentation": False,
            "depth": False,
            "pointcloud": False,
        }
        for key, expected in required.items():
            _require_equal(data_type.get(key), expected, f"{filename}.data_type.{key}")
    return {
        "pilot_tasks": list(PILOT_TASKS),
        "target_attributes": {
            key: list(value) for key, value in PILOT_TARGET_ATTRIBUTES.items()
        },
        "target_only": True,
        "native_configs": expected_episodes,
    }


def inspect_assets(robotwin_root: Path) -> dict[str, Any]:
    assets = robotwin_root / "assets"
    descriptions = robotwin_root / "description" / "objects_description"
    object_root = assets / "objects"
    embodiment = assets / "embodiments" / "aloha-agilex"
    expected_objects = sorted(
        path.name for path in descriptions.iterdir() if path.is_dir() and not path.name.startswith(".")
    ) if descriptions.is_dir() else []
    if not expected_objects:
        raise AuditError(f"No object descriptions found: {descriptions}")
    missing = []
    empty = []
    for name in expected_objects:
        path = object_root / name
        if not path.is_dir():
            missing.append(name)
        elif not any(child.is_file() for child in path.rglob("*")):
            empty.append(name)
    if missing or empty:
        raise AuditError(
            f"Incomplete RoboTwin object assets: expected={len(expected_objects)} "
            f"present={len(expected_objects) - len(missing)} "
            f"missing={missing[:12]} empty={empty[:12]}"
        )
    required_embodiment = (
        embodiment / "config.yml",
        embodiment / "urdf" / "arx5_description_isaac.urdf",
    )
    missing_embodiment = [str(path) for path in required_embodiment if not path.is_file()]
    if missing_embodiment or not any((embodiment / "meshes").glob("*")):
        raise AuditError(
            f"Incomplete aloha-agilex embodiment: missing={missing_embodiment}"
        )
    pilot_bundles = ("001_bottle", "044_microwave")
    for bundle in pilot_bundles:
        if not (object_root / bundle).is_dir():
            raise AuditError(f"Pilot asset bundle is missing: {bundle}")
    return {
        "root": str(assets),
        "expected_object_bundles": len(expected_objects),
        "present_object_bundles": len(expected_objects),
        "embodiment": "aloha-agilex",
        "pilot_object_bundles": list(pilot_bundles),
    }


def inspect_renderer(python: Path, *, timeout: int = 30) -> dict[str, Any]:
    if not python.is_file() or not os.access(python, os.X_OK):
        raise FileNotFoundError(f"RoboTwin Python is not executable: {python}")
    code = r'''
import json
import os
import re
import sapien
summary = str(sapien.render.get_device_summary())
blocks = re.split(r"(?=GPU:)", summary)
hardware = []
for block in blocks:
    if not block.strip():
        continue
    supported = re.search(r"Supported:\s*1", block) is not None
    cuda_match = re.search(r"cudaId:\s*(-?\d+)", block)
    cuda_id = int(cuda_match.group(1)) if cuda_match else -1
    ray_trace = re.search(r"rayTrace:\s*1", block) is not None
    if supported and cuda_id >= 0 and ray_trace:
        name = block.splitlines()[0].split(":", 1)[-1].strip()
        hardware.append({
            "name": name,
            "cuda_id": cuda_id,
            "ray_trace": ray_trace,
        })

# Device enumeration alone is insufficient: a CUDA-capable scheduler image
# can still omit NVIDIA's Vulkan ICD and fail only when RoboTwin constructs its
# renderer.  Exercise the same compatibility constructor and RT camera path
# used by ``Base_Task.setup_scene`` before declaring the worker ready.
from sapien.render import set_global_config
set_global_config(max_num_materials=50000, max_num_textures=50000)
engine = sapien.Engine()
renderer = sapien.SapienRenderer()
engine.set_renderer(renderer)
sapien.render.set_camera_shader_dir("rt")
sapien.render.set_ray_tracing_samples_per_pixel(1)
sapien.render.set_ray_tracing_path_depth(1)
scene = engine.create_scene(sapien.SceneConfig())
scene.set_timestep(1 / 250)
camera = scene.add_camera("geobind_preflight", 16, 16, 1.0, 0.01, 10.0)
scene.step()
scene.update_render()
camera.take_picture()
print(json.dumps({
    "sapien": getattr(sapien, "__version__", None) or str(sapien.__file__),
    "vulkan_hardware_devices": hardware,
    "renderer_constructor": "ok",
    "minimal_rt_camera_render": "ok",
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "device_summary": summary,
}))
if not hardware:
    raise SystemExit(4)
'''
    try:
        result = subprocess.run(
            [str(python), "-c", code],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as error:
        raise AuditError(f"SAPIEN/Vulkan probe timed out after {timeout}s") from error
    if result.returncode != 0:
        stderr = result.stderr.strip()[-1000:]
        raise AuditError(
            f"SAPIEN/Vulkan probe failed with exit {result.returncode}: {stderr}"
        )
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        raise AuditError("SAPIEN/Vulkan probe produced no JSON.")
    details = json.loads(lines[-1])
    details.pop("device_summary", None)
    return details


def inspect_hdf5_dependency(python: Path, *, timeout: int = 30) -> dict[str, Any]:
    if not python.is_file() or not os.access(python, os.X_OK):
        raise FileNotFoundError(f"RoboTwin Python is not executable: {python}")
    result = subprocess.run(
        [
            str(python),
            "-c",
            "import json, h5py; print(json.dumps({'h5py': h5py.__version__}))",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise AuditError(
            f"RoboTwin collection Python cannot import h5py: {result.stderr.strip()[-1000:]}"
        )
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        raise AuditError("h5py dependency probe produced no JSON.")
    return json.loads(lines[-1])


def _validate_mask_metadata(
    root: Path,
    manifest: dict[str, Any],
    *,
    expected_frames: int,
    expected_episodes: int,
    require_native: bool,
) -> None:
    _require_equal(manifest.get("format"), "packed_frames_subset_v1", "mask format")
    _require_equal(manifest.get("status"), "complete", "mask status")
    _require_equal(int(manifest.get("num_frames", -1)), expected_frames, "mask frames")
    _require_equal(
        int(manifest.get("num_episodes", -1)), expected_episodes, "mask episodes"
    )
    _require_equal(tuple(manifest.get("camera_names", ())), CAMERA_NAMES, "mask cameras")
    _require_equal(int(manifest.get("num_cameras", -1)), 3, "mask camera count")
    _require_equal(
        tuple(int(value) for value in manifest.get("observation_offsets", ())),
        OBSERVATION_OFFSETS,
        "mask observation offsets",
    )
    source = manifest.get("source")
    policy = manifest.get("target_policy")
    allowed = {(NATIVE_MASK_SOURCE, NATIVE_TARGET_POLICY)}
    if not require_native:
        allowed.add((SAM3_MASK_SOURCE, SAM3_TARGET_POLICY))
    if (source, policy) not in allowed:
        raise AuditError(
            f"Mask store is not an approved target-only source: source={source!r} "
            f"target_policy={policy!r}."
        )
    if source == NATIVE_MASK_SOURCE:
        alignment = manifest.get("rgb_alignment", {})
        if alignment.get("required") is not True:
            raise AuditError("Native masks must require same-trajectory RGB alignment.")
        if float(alignment.get("max_mae", float("inf"))) > 2.0:
            raise AuditError("Native RGB alignment max_mae must be <= 2.")
        if float(alignment.get("min_psnr", float("-inf"))) < 35.0:
            raise AuditError("Native RGB alignment min_psnr must be >= 35 dB.")


def _inspect_native_alignment_records(
    root: Path,
    *,
    expected_selected: np.ndarray,
    maximum_mae: float,
    minimum_psnr: float,
) -> dict[str, Any]:
    paths = sorted(root.glob("native_alignment_shard-*.jsonl"))
    if not paths:
        raise FileNotFoundError(
            f"Native store has no RGB alignment records: {root}/native_alignment_shard-*.jsonl"
        )
    records: list[dict[str, Any]] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise AuditError(f"Invalid JSON at {path}:{line_number}") from error
                if not isinstance(record, dict):
                    raise AuditError(f"Expected object at {path}:{line_number}")
                records.append(record)
    expected_pairs = {
        (int(episode), camera)
        for episode in expected_selected
        for camera in CAMERA_NAMES
    }
    actual_pairs = {
        (int(record.get("global_episode", -1)), str(record.get("camera", "")))
        for record in records
    }
    if len(records) != len(actual_pairs):
        raise AuditError("Native RGB alignment records contain duplicate episode/camera rows.")
    if actual_pairs != expected_pairs:
        missing = sorted(expected_pairs - actual_pairs)[:12]
        extra = sorted(actual_pairs - expected_pairs)[:12]
        raise AuditError(f"Native RGB alignment coverage differs: missing={missing} extra={extra}")
    worst_mae = 0.0
    worst_psnr = float("inf")
    for record in records:
        alignment = record.get("rgb_alignment")
        if not isinstance(alignment, dict):
            raise AuditError("Native RGB alignment record is missing rgb_alignment.")
        sampled = int(alignment.get("sampled_frames", 0))
        mae = float(alignment.get("worst_mae", float("inf")))
        psnr = float(alignment.get("worst_psnr", float("-inf")))
        if sampled <= 0 or not np.isfinite(mae):
            raise AuditError("Native RGB alignment record has invalid sample metrics.")
        if mae > maximum_mae or psnr < minimum_psnr:
            raise AuditError(
                f"Native RGB alignment failed: mae={mae:.4f}, psnr={psnr:.2f}."
            )
        worst_mae = max(worst_mae, mae)
        worst_psnr = min(worst_psnr, psnr)
    return {
        "records": len(records),
        "worst_mae": worst_mae,
        "worst_psnr": worst_psnr,
    }


def inspect_mask_store(
    root: Path,
    *,
    expected_frames: int,
    expected_episodes: int,
    expected_selected_episodes: np.ndarray,
    require_native: bool,
    min_two_view_fraction: float,
    mask_scan_frames: int,
) -> dict[str, Any]:
    manifest = _read_json(root / "manifest.json")
    _validate_mask_metadata(
        root,
        manifest,
        expected_frames=expected_frames,
        expected_episodes=expected_episodes,
        require_native=require_native,
    )
    selected = _manifest_array(root, manifest, "selected_episode_indices")
    coverage = _manifest_array(root, manifest, "episode_coverage")
    starts = _manifest_array(root, manifest, "episode_starts")
    ends = _manifest_array(root, manifest, "episode_ends")
    source_indices = _manifest_array(root, manifest, "source_frame_indices")
    stored_starts = _manifest_array(root, manifest, "selected_stored_starts")
    processed = _manifest_array(root, manifest, "processed")
    masks = _manifest_array(root, manifest, "masks")
    valid = _manifest_array(root, manifest, "valid")
    confidence = _manifest_array(root, manifest, "confidence")

    expected_selected = np.asarray(expected_selected_episodes, dtype=np.int64)
    if not np.array_equal(selected, expected_selected):
        raise AuditError(
            f"Selected mask episodes differ: expected {len(expected_selected)}, got {len(selected)}."
        )
    if coverage.shape != (expected_episodes,) or coverage.dtype != np.bool_:
        raise AuditError(f"episode_coverage must be bool [{expected_episodes}].")
    expected_coverage = np.zeros(expected_episodes, dtype=np.bool_)
    expected_coverage[expected_selected] = True
    if not np.array_equal(coverage, expected_coverage):
        raise AuditError("Mask episode_coverage is not the exact requested subset.")
    if starts.shape != (expected_episodes,) or ends.shape != (expected_episodes,):
        raise AuditError("Mask episode bounds have the wrong shape.")
    if starts.dtype.kind not in "iu" or ends.dtype.kind not in "iu":
        raise AuditError("Mask episode bounds must be integer arrays.")
    if int(starts[0]) != 0 or int(ends[-1]) != expected_frames:
        raise AuditError("Mask episode bounds do not span the dataset.")
    if np.any(ends <= starts) or not np.array_equal(starts[1:], ends[:-1]):
        raise AuditError("Mask episode bounds are not positive and contiguous.")
    lengths = ends[expected_selected] - starts[expected_selected]
    expected_stored_starts = np.concatenate(
        (np.asarray([0], dtype=np.int64), np.cumsum(lengths[:-1], dtype=np.int64))
    )
    if not np.array_equal(stored_starts, expected_stored_starts):
        raise AuditError("selected_stored_starts does not match episode lengths.")
    expected_source = np.concatenate(
        [np.arange(starts[index], ends[index], dtype=np.int64) for index in expected_selected]
    )
    if not np.array_equal(source_indices, expected_source):
        raise AuditError("source_frame_indices does not exactly map covered episodes.")
    stored_frames = len(expected_source)
    _require_equal(
        int(manifest.get("num_stored_frames", -1)), stored_frames, "stored mask frames"
    )
    _require_equal(
        int(manifest.get("num_stored_episodes", -1)),
        len(expected_selected),
        "stored mask episodes",
    )
    if processed.shape != (len(expected_selected), 3) or processed.dtype != np.bool_:
        raise AuditError("processed must be bool [stored_episode,3].")
    if not bool(processed.all()):
        raise AuditError(f"Mask store is not fully processed ({float(processed.mean()):.6f}).")
    if valid.shape != (stored_frames, 3) or valid.dtype != np.bool_:
        raise AuditError("valid must be bool [stored_frame,3].")
    if confidence.shape != valid.shape or confidence.dtype.kind != "f":
        raise AuditError("confidence must be floating point with the same shape as valid.")
    confidence_values = np.asarray(confidence)
    if not np.isfinite(confidence_values).all():
        raise AuditError("Mask confidence contains NaN or infinity.")
    if np.any(confidence_values < 0) or np.any(confidence_values > 1):
        raise AuditError("Mask confidence must be inside [0,1].")
    if np.any(confidence_values[~valid] != 0):
        raise AuditError("Invalid camera masks must have zero confidence.")
    if masks.shape[0] != stored_frames or masks.shape[1] != 3 or masks.dtype != np.uint8:
        raise AuditError("Packed masks must be uint8 [stored_frame,3,H,packed_W].")
    sample = _sample_indices(stored_frames, mask_scan_frames)
    sample_masks = np.asarray(masks[sample])
    sample_has_mask = np.any(sample_masks != 0, axis=tuple(range(2, sample_masks.ndim)))
    if not np.array_equal(sample_has_mask, np.asarray(valid[sample])):
        raise AuditError("Sampled valid flags do not match non-empty packed masks.")
    view_count = np.asarray(valid, dtype=np.int8).sum(axis=1)
    two_view_fraction = float((view_count >= 2).mean())
    if two_view_fraction < min_two_view_fraction:
        raise AuditError(
            f"Two-view mask fraction {two_view_fraction:.6f} is below "
            f"{min_two_view_fraction:.6f}."
        )
    native_alignment = None
    if manifest["source"] == NATIVE_MASK_SOURCE:
        alignment_policy = manifest["rgb_alignment"]
        native_alignment = _inspect_native_alignment_records(
            root,
            expected_selected=expected_selected,
            maximum_mae=float(alignment_policy["max_mae"]),
            minimum_psnr=float(alignment_policy["min_psnr"]),
        )
    return {
        "root": str(root),
        "source": manifest["source"],
        "target_policy": manifest["target_policy"],
        "stored_episodes": len(expected_selected),
        "stored_frames": stored_frames,
        "camera_names": list(CAMERA_NAMES),
        "observation_offsets": list(OBSERVATION_OFFSETS),
        "valid_fraction_by_camera": {
            camera: float(valid[:, index].mean())
            for index, camera in enumerate(CAMERA_NAMES)
        },
        "frame_fraction_at_least_two_views": two_view_fraction,
        "sampled_mask_frames": int(len(sample)),
        "native_rgb_alignment": native_alignment,
    }


def inspect_geometry_store(
    root: Path,
    *,
    expected_frames: int,
    expected_episodes: int,
    required_episodes: np.ndarray,
    require_exact_coverage: bool,
    matrix_scan_frames: int,
) -> dict[str, Any]:
    manifest = _read_json(root / "manifest.json")
    _require_equal(manifest.get("format"), "target_geometry_v1", "geometry format")
    _require_equal(manifest.get("status"), "complete", "geometry status")
    _require_equal(int(manifest.get("num_frames", -1)), expected_frames, "geometry frames")
    _require_equal(
        int(manifest.get("num_episodes", -1)), expected_episodes, "geometry episodes"
    )
    _require_equal(tuple(manifest.get("camera_names", ())), CAMERA_NAMES, "geometry cameras")
    _require_equal(int(manifest.get("num_cameras", -1)), 3, "geometry camera count")
    _require_equal(
        tuple(int(value) for value in manifest.get("observation_offsets", ())),
        OBSERVATION_OFFSETS,
        "geometry observation offsets",
    )
    _require_equal(
        manifest.get("coordinate_convention"),
        "opencv_x_right_y_down_z_forward",
        "geometry coordinate convention",
    )
    _require_equal(
        manifest.get("extrinsic_convention"), "world_to_camera", "extrinsic convention"
    )
    if manifest.get("contains_sensor_depth") is not False:
        raise AuditError("RoboTwin geometry must explicitly declare contains_sensor_depth=false.")

    intrinsics = _manifest_array(root, manifest, "intrinsics")
    extrinsics = _manifest_array(root, manifest, "world_to_camera")
    view_valid = _manifest_array(root, manifest, "view_valid")
    anchors = _manifest_array(root, manifest, "agent_positions_world")
    anchor_valid = _manifest_array(root, manifest, "agent_position_valid")
    starts = _manifest_array(root, manifest, "episode_starts")
    ends = _manifest_array(root, manifest, "episode_ends")
    coverage = _manifest_array(root, manifest, "episode_geometry_valid")

    if intrinsics.shape != (expected_frames, 3, 3, 3) or intrinsics.dtype != np.float32:
        raise AuditError("intrinsics must be float32 [frame,3,3,3].")
    if extrinsics.shape != (expected_frames, 3, 4, 4) or extrinsics.dtype != np.float32:
        raise AuditError("world_to_camera must be float32 [frame,3,4,4].")
    if view_valid.shape != (expected_frames, 3) or view_valid.dtype != np.bool_:
        raise AuditError("view_valid must be bool [frame,3].")
    if anchors.shape != (expected_frames, 2, 3) or anchors.dtype != np.float32:
        raise AuditError("agent_positions_world must be float32 [frame,2,3].")
    if anchor_valid.shape != (expected_frames, 2) or anchor_valid.dtype != np.bool_:
        raise AuditError("agent_position_valid must be bool [frame,2].")
    _require_equal(
        tuple(manifest.get("agent_anchor_names", ())),
        ("left_end_effector", "right_end_effector"),
        "agent anchor order",
    )
    if starts.shape != (expected_episodes,) or ends.shape != (expected_episodes,):
        raise AuditError("Geometry episode bounds have the wrong shape.")
    if coverage.shape != (expected_episodes,) or coverage.dtype != np.bool_:
        raise AuditError("episode_geometry_valid has the wrong shape or dtype.")
    if int(starts[0]) != 0 or int(ends[-1]) != expected_frames:
        raise AuditError("Geometry episode bounds do not span the dataset.")
    if np.any(ends <= starts) or not np.array_equal(starts[1:], ends[:-1]):
        raise AuditError("Geometry episode bounds are not positive and contiguous.")
    required = np.asarray(required_episodes, dtype=np.int64)
    if required.size == 0 or np.any(required < 0) or np.any(required >= expected_episodes):
        raise AuditError("Required geometry episodes are out of range.")
    if not bool(coverage[required].all()):
        missing = required[~np.asarray(coverage[required])]
        raise AuditError(f"Geometry is missing required episodes: {missing[:12].tolist()}")
    if require_exact_coverage:
        expected_coverage = np.zeros(expected_episodes, dtype=np.bool_)
        expected_coverage[required] = True
        if not np.array_equal(coverage, expected_coverage):
            raise AuditError("Geometry episode coverage is not the exact clean subset.")

    base_sample = _sample_indices(expected_frames, matrix_scan_frames)
    required_frames = np.concatenate(
        [
            np.asarray([starts[index], ends[index] - 1], dtype=np.int64)
            for index in required
        ]
    )
    sample = np.unique(np.concatenate((base_sample, required_frames)))
    sample_k = np.asarray(intrinsics[sample])
    sample_t = np.asarray(extrinsics[sample])
    sample_anchor = np.asarray(anchors[sample])
    if not (
        np.isfinite(sample_k).all()
        and np.isfinite(sample_t).all()
        and np.isfinite(sample_anchor).all()
    ):
        raise AuditError("Sampled K/T/agent anchors contain NaN or infinity.")
    if np.any(sample_k[..., 0, 0] <= 0) or np.any(sample_k[..., 1, 1] <= 0):
        raise AuditError("Sampled intrinsics contain non-positive focal lengths.")
    if not np.allclose(
        sample_k[..., 2, :], np.asarray([0, 0, 1], dtype=np.float32), atol=1e-5
    ):
        raise AuditError("Sampled intrinsics have an invalid homogeneous row.")
    if not np.allclose(
        sample_t[..., 3, :], np.asarray([0, 0, 0, 1], dtype=np.float32), atol=1e-5
    ):
        raise AuditError("Sampled world_to_camera has an invalid homogeneous row.")
    if not bool(np.asarray(view_valid).any(axis=0).all()):
        raise AuditError("At least one geometry camera is never valid.")
    if not bool(np.asarray(anchor_valid).any(axis=0).all()):
        raise AuditError("At least one bimanual anchor is never valid.")
    return {
        "root": str(root),
        "frames": expected_frames,
        "episodes": expected_episodes,
        "covered_episodes": int(coverage.sum()),
        "camera_names": list(CAMERA_NAMES),
        "observation_offsets": list(OBSERVATION_OFFSETS),
        "view_valid_fraction_by_camera": {
            camera: float(view_valid[:, index].mean())
            for index, camera in enumerate(CAMERA_NAMES)
        },
        "agent_anchor_names": ["left_end_effector", "right_end_effector"],
        "sampled_matrix_frames": int(len(sample)),
        "contains_sensor_depth": False,
    }


def inspect_sidecar_alignment(mask_root: Path, geometry_root: Path) -> dict[str, Any]:
    mask = _read_json(mask_root / "manifest.json")
    geometry = _read_json(geometry_root / "manifest.json")
    mask_coverage = _manifest_array(mask_root, mask, "episode_coverage")
    geometry_coverage = _manifest_array(
        geometry_root, geometry, "episode_geometry_valid"
    )
    if not np.array_equal(mask_coverage, geometry_coverage):
        raise AuditError("Mask and geometry episode coverage differ.")
    for name in ("episode_starts", "episode_ends"):
        if not np.array_equal(
            _manifest_array(mask_root, mask, name),
            _manifest_array(geometry_root, geometry, name),
        ):
            raise AuditError(f"Mask and geometry {name} differ.")
    _require_equal(mask.get("camera_names"), geometry.get("camera_names"), "camera order")
    _require_equal(
        mask.get("observation_offsets"),
        geometry.get("observation_offsets"),
        "observation offsets",
    )
    return {
        "covered_episodes": int(mask_coverage.sum()),
        "camera_names": list(mask["camera_names"]),
        "observation_offsets": list(mask["observation_offsets"]),
    }


def _parse_pilot_overrides(values: Iterable[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise AuditError(f"--pilot-mask-store must be TASK=PATH, got {value!r}")
        task, raw_path = value.split("=", 1)
        if task not in PILOT_TASKS:
            raise AuditError(f"Unknown pilot task {task!r}.")
        result[task] = Path(raw_path).expanduser()
    return result


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    auditor = Auditor()
    requested = tuple(dict.fromkeys(args.require))
    expected_clean = _clean_episode_indices(
        task_count=args.task_count,
        task_stride=args.task_stride,
        clean_episodes_per_task=args.clean_episodes_per_task,
    )
    if len(expected_clean) != args.expected_training_episodes:
        raise AuditError(
            "Expected training episodes disagree with task_count*clean_episodes_per_task: "
            f"{args.expected_training_episodes} != {len(expected_clean)}"
        )
    auditor.run(
        "dataset.unified_lerobot",
        ("pilot", "training"),
        lambda: inspect_dataset(
            args.dataset_root,
            expected_frames=args.expected_dataset_frames,
            expected_episodes=args.expected_dataset_episodes,
        ),
    )
    auditor.run(
        "collection.target_only_configuration",
        ("collection", "pilot"),
        lambda: inspect_collection_configuration(args.robotwin_root),
    )
    auditor.run(
        "collection.complete_assets",
        ("collection", "pilot"),
        lambda: inspect_assets(args.robotwin_root),
    )
    auditor.run(
        "collection.sapien_vulkan",
        ("collection", "pilot"),
        lambda: inspect_renderer(args.robotwin_python, timeout=args.renderer_timeout),
    )
    auditor.run(
        "collection.hdf5_writer",
        ("collection", "pilot"),
        lambda: inspect_hdf5_dependency(
            args.robotwin_python, timeout=args.renderer_timeout
        ),
    )

    auditor.run(
        "pilot.geometry",
        ("pilot",),
        lambda: inspect_geometry_store(
            args.geometry_store,
            expected_frames=args.expected_dataset_frames,
            expected_episodes=args.expected_dataset_episodes,
            required_episodes=np.asarray(
                [PILOT_TASK_INDICES[task] * args.task_stride for task in PILOT_TASKS],
                dtype=np.int64,
            ),
            require_exact_coverage=False,
            matrix_scan_frames=args.matrix_scan_frames,
        ),
    )
    try:
        pilot_overrides = _parse_pilot_overrides(args.pilot_mask_store)
    except Exception as error:
        pilot_overrides = {}
        auditor.checks.append(
            Check(
                name="pilot.path_overrides",
                required_for=("pilot",),
                status="fail",
                message=f"{type(error).__name__}: {error}",
                details={},
            )
        )
    for task in PILOT_TASKS:
        path = pilot_overrides.get(
            task,
            args.pilot_mask_root / f"robotwin_native_target_masks_{task}_pilot_v1",
        )
        episode = PILOT_TASK_INDICES[task] * args.task_stride
        auditor.run(
            f"pilot.mask.{task}",
            ("pilot",),
            lambda path=path, episode=episode: inspect_mask_store(
                path,
                expected_frames=args.expected_dataset_frames,
                expected_episodes=args.expected_dataset_episodes,
                expected_selected_episodes=np.asarray([episode], dtype=np.int64),
                require_native=True,
                min_two_view_fraction=args.min_pilot_two_view_fraction,
                mask_scan_frames=args.mask_scan_frames,
            ),
        )

    training_mask = auditor.run(
        "training.mask",
        ("training",),
        lambda: inspect_mask_store(
            args.training_mask_store,
            expected_frames=args.expected_dataset_frames,
            expected_episodes=args.expected_dataset_episodes,
            expected_selected_episodes=expected_clean,
            require_native=not args.allow_sam3_training_mask,
            min_two_view_fraction=args.min_training_two_view_fraction,
            mask_scan_frames=args.mask_scan_frames,
        ),
    )
    training_geometry = auditor.run(
        "training.geometry",
        ("training",),
        lambda: inspect_geometry_store(
            args.geometry_store,
            expected_frames=args.expected_dataset_frames,
            expected_episodes=args.expected_dataset_episodes,
            required_episodes=expected_clean,
            require_exact_coverage=True,
            matrix_scan_frames=args.matrix_scan_frames,
        ),
    )
    if training_mask is not None and training_geometry is not None:
        auditor.run(
            "training.sidecar_alignment",
            ("training",),
            lambda: inspect_sidecar_alignment(
                args.training_mask_store, args.geometry_store
            ),
        )
    else:
        auditor.checks.append(
            Check(
                name="training.sidecar_alignment",
                required_for=("training",),
                status="fail",
                message="Mask or geometry validation failed; alignment was not trusted.",
                details={},
            )
        )

    readiness = {
        gate: all(
            check.status == "pass"
            for check in auditor.checks
            if gate in check.required_for
        )
        for gate in GATES
    }
    failed_requested = [gate for gate in requested if not readiness[gate]]
    return {
        "format": FORMAT_NAME,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "ready" if not failed_requested else "not_ready",
        "exit_code": 0 if not failed_requested else 2,
        "requested_gates": list(requested),
        "readiness": readiness,
        "requirements": {
            "pilot_tasks": list(PILOT_TASKS),
            "camera_names": list(CAMERA_NAMES),
            "observation_offsets": list(OBSERVATION_OFFSETS),
            "dataset_frames": args.expected_dataset_frames,
            "dataset_episodes": args.expected_dataset_episodes,
            "training_episodes": args.expected_training_episodes,
            "native_training_masks_required": not args.allow_sam3_training_mask,
        },
        "summary": {
            "checks": len(auditor.checks),
            "passed": sum(check.status == "pass" for check in auditor.checks),
            "failed": sum(check.status == "fail" for check in auditor.checks),
            "failed_requested_gates": failed_requested,
        },
        "checks": [check.as_dict() for check in auditor.checks],
    }


def _parser() -> argparse.ArgumentParser:
    repo_root = Path(__file__).resolve().parents[2]
    data_root = Path("/data/user/gae_wam/ImageWAM/data/robotwin2.0")
    prep_root = data_root / "imagewam_prepared"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require", nargs="+", choices=GATES, default=list(GATES)
    )
    parser.add_argument(
        "--robotwin-root", type=Path, default=repo_root / "third_party" / "RoboTwin"
    )
    parser.add_argument(
        "--robotwin-python",
        type=Path,
        default=Path("/data/user/mask3dimagewam/.target3d_venv/bin/python"),
    )
    parser.add_argument("--dataset-root", type=Path, default=data_root / "robotwin_unified")
    parser.add_argument("--pilot-mask-root", type=Path, default=prep_root)
    parser.add_argument(
        "--pilot-mask-store",
        action="append",
        default=[],
        metavar="TASK=PATH",
        help="Override one auto-discovered native pilot store.",
    )
    parser.add_argument(
        "--training-mask-store",
        type=Path,
        default=prep_root / "robotwin_native_target_masks_clean_v1",
    )
    parser.add_argument(
        "--geometry-store",
        type=Path,
        default=prep_root / "robotwin_target_geometry_clean_v1",
    )
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--expected-dataset-frames", type=int, default=6_075_103)
    parser.add_argument("--expected-dataset-episodes", type=int, default=27_500)
    parser.add_argument("--expected-training-episodes", type=int, default=2_500)
    parser.add_argument("--task-count", type=int, default=50)
    parser.add_argument("--task-stride", type=int, default=550)
    parser.add_argument("--clean-episodes-per-task", type=int, default=50)
    parser.add_argument("--mask-scan-frames", type=int, default=4_096)
    parser.add_argument("--matrix-scan-frames", type=int, default=4_096)
    parser.add_argument("--min-pilot-two-view-fraction", type=float, default=0.01)
    parser.add_argument("--min-training-two-view-fraction", type=float, default=0.01)
    parser.add_argument("--renderer-timeout", type=int, default=30)
    parser.add_argument(
        "--allow-sam3-training-mask",
        action="store_true",
        help="Explicitly accept a target-only SAM3 store instead of native masks.",
    )
    return parser


def _write_json_atomic(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    for name in (
        "robotwin_root",
        "dataset_root",
        "pilot_mask_root",
        "training_mask_store",
        "geometry_store",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())


    args.robotwin_python = Path(
        os.path.abspath(args.robotwin_python.expanduser())
    )
    try:
        report = build_report(args)
    except Exception as error:
        report = {
            "format": FORMAT_NAME,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "not_ready",
            "exit_code": 2,
            "requested_gates": list(args.require),
            "readiness": {gate: False for gate in GATES},
            "summary": {
                "checks": 0,
                "passed": 0,
                "failed": 1,
                "fatal_error": f"{type(error).__name__}: {error}",
            },
            "checks": [],
        }
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    print(rendered, end="")
    if args.output_json is not None:
        _write_json_atomic(args.output_json.expanduser().resolve(), report)
    return int(report["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
