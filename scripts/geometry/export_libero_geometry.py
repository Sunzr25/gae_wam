#!/usr/bin/env python3
"""Export reproducible LIBERO camera geometry from MuJoCo truth and LeRobot EE poses."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


CAMERA_NAMES = ("agentview", "robot0_eye_in_hand")
STATE_KEY = "observation.states.ee_state"


@dataclass(frozen=True)
class LiberoCalibration:
    external_intrinsic_cv: np.ndarray
    wrist_intrinsic_cv: np.ndarray
    external_world_to_camera_cv: np.ndarray
    ee_to_wrist_camera_cv: np.ndarray
    image_sizes_hw: np.ndarray
    validation: Mapping[str, Any]

    def validate(self) -> "LiberoCalibration":
        arrays = {
            "external_intrinsic_cv": (self.external_intrinsic_cv, (3, 3)),
            "wrist_intrinsic_cv": (self.wrist_intrinsic_cv, (3, 3)),
            "external_world_to_camera_cv": (
                self.external_world_to_camera_cv,
                (4, 4),
            ),
            "ee_to_wrist_camera_cv": (self.ee_to_wrist_camera_cv, (4, 4)),
            "image_sizes_hw": (self.image_sizes_hw, (2, 2)),
        }
        for name, (value, shape) in arrays.items():
            array = np.asarray(value)
            if array.shape != shape:
                raise ValueError(f"{name} must be {shape}, got {array.shape}.")
            if not np.isfinite(array).all():
                raise ValueError(f"{name} contains NaN or infinity.")
        for name, value in (
            ("external_world_to_camera_cv", self.external_world_to_camera_cv),
            ("ee_to_wrist_camera_cv", self.ee_to_wrist_camera_cv),
        ):
            if not np.allclose(
                np.asarray(value)[3],
                np.asarray([0.0, 0.0, 0.0, 1.0]),
                atol=1e-6,
            ):
                raise ValueError(f"{name} has an invalid homogeneous last row.")
        if np.any(np.asarray(self.image_sizes_hw) <= 0):
            raise ValueError("image_sizes_hw must be positive.")
        if np.allclose(self.external_world_to_camera_cv, np.eye(4), atol=1e-6):
            raise ValueError(
                "External world_to_camera is identity; refusing a likely placeholder."
            )
        if np.allclose(self.ee_to_wrist_camera_cv, np.eye(4), atol=1e-6):
            raise ValueError(
                "EE-to-wrist-camera is identity; refusing a likely placeholder."
            )
        return self


def axis_angle_to_rotation_matrix(axis_angle: np.ndarray) -> np.ndarray:
    vectors = np.asarray(axis_angle, dtype=np.float64)
    if vectors.shape[-1] != 3:
        raise ValueError(f"axis_angle must end in 3, got {vectors.shape}.")
    flat = vectors.reshape(-1, 3)
    output = np.empty((len(flat), 3, 3), dtype=np.float64)
    identity = np.eye(3, dtype=np.float64)
    for index, vector in enumerate(flat):
        angle = float(np.linalg.norm(vector))
        if angle < 1e-10:
            skew = _skew(vector)
            output[index] = identity + skew + 0.5 * (skew @ skew)
            continue
        axis = vector / angle
        skew = _skew(axis)
        output[index] = (
            identity
            + np.sin(angle) * skew
            + (1.0 - np.cos(angle)) * (skew @ skew)
        )
    return output.reshape(vectors.shape[:-1] + (3, 3)).astype(np.float32)


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(vector, dtype=np.float64).tolist()
    return np.asarray(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]],
        dtype=np.float64,
    )


def world_to_ee_from_states(ee_states: np.ndarray) -> np.ndarray:
    """Convert LIBERO ``[xyz, axis-angle]`` observations to world-to-EE."""

    states = np.asarray(ee_states, dtype=np.float32)
    if states.ndim != 2 or states.shape[1] != 6:
        raise ValueError(f"EE states must be [F,6], got {states.shape}.")
    world_from_ee = np.broadcast_to(
        np.eye(4, dtype=np.float32), (len(states), 4, 4)
    ).copy()
    world_from_ee[:, :3, :3] = axis_angle_to_rotation_matrix(states[:, 3:6])
    world_from_ee[:, :3, 3] = states[:, :3]
    return np.linalg.inv(world_from_ee).astype(np.float32)


def quaternion_xyzw_to_rotation_matrix(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float64)
    if quaternion.shape != (4,):
        raise ValueError(f"quaternion must be [4] xyzw, got {quaternion.shape}.")
    norm = float(np.linalg.norm(quaternion))
    if norm < 1e-12:
        raise ValueError("Quaternion norm is zero.")
    x, y, z, w = (quaternion / norm).tolist()
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def world_from_ee_from_observation(observation: Mapping[str, Any]) -> np.ndarray:
    if "robot0_eef_pos" not in observation or "robot0_eef_quat" not in observation:
        raise KeyError(
            "LIBERO observation must expose robot0_eef_pos and robot0_eef_quat."
        )
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = quaternion_xyzw_to_rotation_matrix(
        observation["robot0_eef_quat"]
    )
    transform[:3, 3] = np.asarray(
        observation["robot0_eef_pos"], dtype=np.float32
    )
    return transform


def camera_truth_from_mujoco(
    sim: Any,
    camera_name: str,
    *,
    image_size_hw: Sequence[int],
    rotate_stored_rgb_180: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return K and world-to-camera in the stored RGB OpenCV frame."""

    height, width = (int(value) for value in image_size_hw)
    if height <= 0 or width <= 0:
        raise ValueError("image_size_hw must be positive.")
    try:
        camera_id = int(sim.model.camera_name2id(camera_name))
        fovy_deg = float(sim.model.cam_fovy[camera_id])
        position = np.asarray(sim.data.cam_xpos[camera_id], dtype=np.float32)
        rotation_mj_to_world = np.asarray(
            sim.data.cam_xmat[camera_id], dtype=np.float32
        ).reshape(3, 3)
    except Exception as exc:
        raise RuntimeError(
            f"MuJoCo did not expose truth calibration for camera {camera_name!r}."
        ) from exc

    focal = 0.5 * height / np.tan(np.deg2rad(fovy_deg) / 2.0)
    intrinsic = np.asarray(
        [
            [focal, 0.0, width / 2.0],
            [0.0, focal, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    camera_to_world_cv = np.eye(4, dtype=np.float32)


    camera_to_world_cv[:3, :3] = rotation_mj_to_world @ np.diag(
        [1.0, -1.0, -1.0]
    )
    camera_to_world_cv[:3, 3] = position
    world_to_camera_cv = np.linalg.inv(camera_to_world_cv).astype(np.float32)

    if rotate_stored_rgb_180:


        image_rotation = np.eye(4, dtype=np.float32)
        image_rotation[:3, :3] = np.diag([-1.0, -1.0, 1.0])
        world_to_camera_cv = image_rotation @ world_to_camera_cv
        intrinsic[0, 2] = width - 1.0 - intrinsic[0, 2]
        intrinsic[1, 2] = height - 1.0 - intrinsic[1, 2]
    return intrinsic, world_to_camera_cv


def _rotation_error_deg(left: np.ndarray, right: np.ndarray) -> float:
    relative = np.asarray(left[:3, :3]) @ np.asarray(right[:3, :3]).T
    cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.rad2deg(np.arccos(cosine)))


def _transform_errors(predicted: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    return {
        "max_abs": float(np.max(np.abs(np.asarray(predicted) - np.asarray(truth)))),
        "translation_m": float(
            np.linalg.norm(np.asarray(predicted)[:3, 3] - np.asarray(truth)[:3, 3])
        ),
        "rotation_deg": _rotation_error_deg(predicted, truth),
    }


def _reprojection_error_px(
    intrinsic: np.ndarray,
    predicted_world_to_camera: np.ndarray,
    truth_world_to_camera: np.ndarray,
) -> float:
    camera_points = np.asarray(
        [
            [-0.15, -0.10, 0.50, 1.0],
            [0.10, -0.08, 0.75, 1.0],
            [-0.05, 0.12, 1.00, 1.0],
            [0.15, 0.10, 1.25, 1.0],
        ],
        dtype=np.float32,
    )
    world_points = (
        np.linalg.inv(truth_world_to_camera) @ camera_points.T
    ).T

    def _project(transform: np.ndarray) -> np.ndarray:
        camera = (transform @ world_points.T).T[:, :3]
        homogeneous = (intrinsic @ camera.T).T
        return homogeneous[:, :2] / homogeneous[:, 2:3]

    return float(
        np.linalg.norm(
            _project(predicted_world_to_camera)
            - _project(truth_world_to_camera),
            axis=-1,
        ).max()
    )


def extract_calibration_from_env(
    env: Any,
    *,
    image_size_hw: Sequence[int],
    validation_steps: int = 8,
) -> LiberoCalibration:
    observation = env.reset()
    external_k, external_w2c = camera_truth_from_mujoco(
        env.sim, CAMERA_NAMES[0], image_size_hw=image_size_hw
    )
    wrist_k, wrist_w2c = camera_truth_from_mujoco(
        env.sim, CAMERA_NAMES[1], image_size_hw=image_size_hw
    )
    world_from_ee = world_from_ee_from_observation(observation)
    ee_to_wrist = wrist_w2c @ world_from_ee

    wrist_errors = []
    external_errors = []
    for step in range(max(1, int(validation_steps))):
        direction = 0.15 if (step // 2) % 2 == 0 else -0.15
        action = np.asarray(
            [direction, 0.05, 0.0, 0.0, 0.0, 0.0, -1.0],
            dtype=np.float32,
        )
        observation, _, _, _ = env.step(action)
        _, direct_external_w2c = camera_truth_from_mujoco(
            env.sim, CAMERA_NAMES[0], image_size_hw=image_size_hw
        )
        _, direct_wrist_w2c = camera_truth_from_mujoco(
            env.sim, CAMERA_NAMES[1], image_size_hw=image_size_hw
        )
        current_world_from_ee = world_from_ee_from_observation(observation)
        composed_wrist_w2c = ee_to_wrist @ np.linalg.inv(current_world_from_ee)
        wrist_error = _transform_errors(composed_wrist_w2c, direct_wrist_w2c)
        wrist_error["reprojection_px"] = _reprojection_error_px(
            wrist_k, composed_wrist_w2c, direct_wrist_w2c
        )
        wrist_errors.append(wrist_error)
        external_error = _transform_errors(external_w2c, direct_external_w2c)
        external_error["reprojection_px"] = _reprojection_error_px(
            external_k, external_w2c, direct_external_w2c
        )
        external_errors.append(external_error)

    validation = {
        "validation_steps": max(1, int(validation_steps)),
        "wrist_composition": {
            key: max(error[key] for error in wrist_errors)
            for key in wrist_errors[0]
        },
        "external_static": {
            key: max(error[key] for error in external_errors)
            for key in external_errors[0]
        },
    }
    calibration = LiberoCalibration(
        external_intrinsic_cv=external_k,
        wrist_intrinsic_cv=wrist_k,
        external_world_to_camera_cv=external_w2c,
        ee_to_wrist_camera_cv=ee_to_wrist.astype(np.float32),
        image_sizes_hw=np.asarray(
            [image_size_hw, image_size_hw], dtype=np.int64
        ),
        validation=validation,
    ).validate()
    if validation["wrist_composition"]["translation_m"] > 2e-4:
        raise RuntimeError(
            "Wrist calibration is not rigid across validation motion: "
            f"{validation['wrist_composition']}."
        )
    if validation["wrist_composition"]["rotation_deg"] > 0.05:
        raise RuntimeError(
            "Wrist calibration rotation is not rigid across validation motion: "
            f"{validation['wrist_composition']}."
        )
    return calibration


def create_libero_env(
    bddl_file: Path,
    *,
    image_size_hw: Sequence[int],
    seed: int,
) -> Any:
    """Lazy simulator import keeps parquet-only tests lightweight."""

    if not bddl_file.exists():
        raise FileNotFoundError(f"Calibration BDDL does not exist: {bddl_file}")
    try:
        from libero.libero.envs.env_wrapper import ControlEnv
    except Exception as exc:
        raise RuntimeError(
            "LIBERO/robosuite is required for truth calibration. Install the "
            "project simulation environment; do not replace calibration with identity."
        ) from exc
    height, width = (int(value) for value in image_size_hw)


    env = ControlEnv(
        bddl_file_name=str(bddl_file),
        use_camera_obs=False,
        has_renderer=False,
        has_offscreen_renderer=False,
        camera_heights=height,
        camera_widths=width,
    )
    env.seed(int(seed))
    return env


def calibrate_from_bddl(
    bddl_file: Path,
    *,
    image_size_hw: Sequence[int],
    seed: int = 0,
    validation_steps: int = 8,
) -> LiberoCalibration:
    env = create_libero_env(
        bddl_file, image_size_hw=image_size_hw, seed=seed
    )
    try:
        return extract_calibration_from_env(
            env,
            image_size_hw=image_size_hw,
            validation_steps=validation_steps,
        )
    finally:
        env.close()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def _episode_parquet_path(dataset_dir: Path, episode_index: int) -> Path:
    with (dataset_dir / "meta" / "info.json").open("r", encoding="utf-8") as handle:
        info = json.load(handle)
    relative = str(info["data_path"]).format(
        episode_chunk=int(episode_index) // int(info.get("chunks_size", 1000)),
        episode_index=int(episode_index),
    )
    return dataset_dir / relative


def read_lerobot_ee_states(
    dataset_dirs: Sequence[Path],
    *,
    max_episodes_per_dataset: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    try:
        import pyarrow.parquet as parquet
    except Exception as exc:
        raise RuntimeError(
            "pyarrow is required to read LeRobot parquet episodes."
        ) from exc

    all_states = []
    episode_starts = []
    episode_ends = []
    provenance = []
    frame_cursor = 0
    for dataset_order, dataset_dir in enumerate(dataset_dirs):
        dataset_dir = Path(dataset_dir).expanduser().resolve()
        episodes_path = dataset_dir / "meta" / "episodes.jsonl"
        if not episodes_path.exists():
            raise FileNotFoundError(
                f"LeRobot episodes metadata not found: {episodes_path}"
            )
        episodes = sorted(
            _read_jsonl(episodes_path), key=lambda record: int(record["episode_index"])
        )
        if max_episodes_per_dataset is not None:
            episodes = episodes[: int(max_episodes_per_dataset)]
        for record in episodes:
            episode_index = int(record["episode_index"])
            parquet_path = _episode_parquet_path(dataset_dir, episode_index)
            if not parquet_path.exists():
                raise FileNotFoundError(f"Episode parquet not found: {parquet_path}")
            table = parquet.read_table(
                parquet_path, columns=[STATE_KEY, "frame_index", "episode_index"]
            )
            states = np.asarray(table[STATE_KEY].to_pylist(), dtype=np.float32)
            frame_indices = np.asarray(
                table["frame_index"].to_numpy(), dtype=np.int64
            )
            episode_indices = np.asarray(
                table["episode_index"].to_numpy(), dtype=np.int64
            )
            if states.ndim != 2 or states.shape[1] != 6:
                raise ValueError(
                    f"{parquet_path}:{STATE_KEY} must be [F,6], got {states.shape}."
                )
            if len(states) != int(record["length"]):
                raise ValueError(
                    f"Episode length mismatch for {parquet_path}: parquet={len(states)} "
                    f"metadata={record['length']}."
                )
            if not np.array_equal(frame_indices, np.arange(len(states))):
                raise ValueError(f"frame_index is not contiguous in {parquet_path}.")
            if not np.all(episode_indices == episode_index):
                raise ValueError(f"episode_index mismatch in {parquet_path}.")
            episode_starts.append(frame_cursor)
            frame_cursor += len(states)
            episode_ends.append(frame_cursor)
            all_states.append(states)
            provenance.append(
                {
                    "dataset_order": dataset_order,
                    "dataset_dir": str(dataset_dir),
                    "episode_index": episode_index,
                    "frame_start": episode_starts[-1],
                    "frame_end": episode_ends[-1],
                    "task": list(record.get("tasks", [])),
                }
            )
    if not all_states:
        raise ValueError("No LeRobot episodes were selected.")
    return (
        np.concatenate(all_states, axis=0),
        np.asarray(episode_starts, dtype=np.int64),
        np.asarray(episode_ends, dtype=np.int64),
        provenance,
    )


def read_all_dataset_task_specs(
    dataset_dirs: Sequence[Path],
) -> list[tuple[str, str]]:
    specs = []
    for dataset_dir in dataset_dirs:
        dataset_dir = Path(dataset_dir).expanduser().resolve()
        suite = dataset_suite_from_dir(dataset_dir)
        tasks_path = dataset_dir / "meta" / "tasks.jsonl"
        if not tasks_path.exists():
            raise FileNotFoundError(f"LeRobot tasks metadata not found: {tasks_path}")
        for record in _read_jsonl(tasks_path):
            specs.append((suite, str(record["task"])))
    return sorted(set(specs))


def build_export_payload(
    calibration: LiberoCalibration,
    ee_states: np.ndarray,
    episode_starts: np.ndarray,
    episode_ends: np.ndarray,
) -> dict[str, np.ndarray]:
    calibration.validate()
    world_to_ee = world_to_ee_from_states(ee_states)
    num_frames = len(world_to_ee)
    if episode_starts.ndim != 1 or episode_ends.shape != episode_starts.shape:
        raise ValueError("Episode starts/ends must be aligned 1D arrays.")
    if (
        len(episode_starts) == 0
        or int(episode_starts[0]) != 0
        or int(episode_ends[-1]) != num_frames
        or np.any(episode_starts[1:] != episode_ends[:-1])
    ):
        raise ValueError("Episode bounds must be contiguous and cover all frames.")
    return {
        "external_intrinsic_cv": np.asarray(
            calibration.external_intrinsic_cv, dtype=np.float32
        ),
        "wrist_intrinsic_cv": np.asarray(
            calibration.wrist_intrinsic_cv, dtype=np.float32
        ),
        "external_world_to_camera_cv": np.asarray(
            calibration.external_world_to_camera_cv, dtype=np.float32
        ),
        "world_to_ee": world_to_ee,
        "ee_to_wrist_camera_cv": np.asarray(
            calibration.ee_to_wrist_camera_cv, dtype=np.float32
        ),
        "view_valid": np.ones((num_frames, 2), dtype=np.bool_),
        "episode_starts": np.asarray(episode_starts, dtype=np.int64),
        "episode_ends": np.asarray(episode_ends, dtype=np.int64),
        "image_sizes_hw": np.asarray(
            calibration.image_sizes_hw, dtype=np.int64
        ),
    }


def _normalize_task_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


def dataset_suite_from_dir(dataset_dir: str | Path) -> str:
    name = Path(dataset_dir).name
    suffix = "_no_noops_lerobot"
    if name.endswith(suffix):
        name = name[: -len(suffix)]
    if name not in {"libero_spatial", "libero_object", "libero_goal", "libero_10"}:
        raise ValueError(
            f"Cannot infer supported LIBERO suite from dataset directory {dataset_dir!r}."
        )
    return name


def resolve_task_bddl_files(
    task_specs: Iterable[tuple[str, str]],
    *,
    bddl_root: Path,
) -> dict[tuple[str, str], Path]:
    bddl_root = Path(bddl_root).expanduser().resolve()
    if not bddl_root.is_dir():
        raise FileNotFoundError(f"LIBERO BDDL root not found: {bddl_root}")
    files = sorted(bddl_root.rglob("*.bddl"))
    if not files:
        raise FileNotFoundError(f"No BDDL files found under: {bddl_root}")
    normalized_files = {
        path: _normalize_task_name(path.stem)
        for path in files
    }
    resolved = {}
    for suite_name, task_name in sorted(
        set((str(suite), str(task)) for suite, task in task_specs)
    ):
        suite_root = bddl_root / suite_name
        if not suite_root.is_dir():
            raise FileNotFoundError(
                f"BDD root is missing suite directory {suite_name}: {suite_root}"
            )
        normalized_task = _normalize_task_name(task_name)
        matches = [
            path
            for path, normalized_stem in normalized_files.items()
            if path.parent == suite_root
            and normalized_stem.endswith(normalized_task)
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one {suite_name} BDDL ending with task {task_name!r}, "
                f"found {[str(path) for path in matches]}."
            )
        resolved[(suite_name, task_name)] = matches[0]
    return resolved


def build_multitask_export_payload(
    calibrations: Mapping[Any, LiberoCalibration],
    ee_states: np.ndarray,
    episode_starts: np.ndarray,
    episode_ends: np.ndarray,
    provenance: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    if not calibrations:
        raise ValueError("At least one task calibration is required.")
    reference_task = sorted(calibrations, key=str)[0]
    reference = calibrations[reference_task].validate()
    mount_errors = {}
    intrinsic_errors = {}
    for task_key, calibration in calibrations.items():
        task_label = (
            f"{task_key[0]}::{task_key[1]}"
            if isinstance(task_key, tuple)
            else str(task_key)
        )
        calibration.validate()
        mount_errors[task_label] = _transform_errors(
            calibration.ee_to_wrist_camera_cv,
            reference.ee_to_wrist_camera_cv,
        )
        intrinsic_errors[task_label] = {
            "external_max_abs": float(
                np.max(
                    np.abs(
                        calibration.external_intrinsic_cv
                        - reference.external_intrinsic_cv
                    )
                )
            ),
            "wrist_max_abs": float(
                np.max(
                    np.abs(
                        calibration.wrist_intrinsic_cv
                        - reference.wrist_intrinsic_cv
                    )
                )
            ),
        }
    maximum_mount_translation = max(
        values["translation_m"] for values in mount_errors.values()
    )
    maximum_mount_rotation = max(
        values["rotation_deg"] for values in mount_errors.values()
    )
    if maximum_mount_translation > 2e-4 or maximum_mount_rotation > 0.05:
        raise RuntimeError(
            "EE-to-wrist calibration is not invariant across selected LIBERO tasks: "
            f"translation={maximum_mount_translation}m rotation={maximum_mount_rotation}deg."
        )

    num_frames = len(ee_states)
    external_intrinsics = np.empty((num_frames, 3, 3), dtype=np.float32)
    wrist_intrinsics = np.empty((num_frames, 3, 3), dtype=np.float32)
    external_world_to_camera = np.empty((num_frames, 4, 4), dtype=np.float32)
    covered = np.zeros(num_frames, dtype=np.bool_)
    for episode in provenance:
        tasks = list(episode.get("task", []))
        if len(tasks) != 1:
            raise ValueError(
                f"Each LIBERO episode must have exactly one task, got {tasks}."
            )
        task_name = str(tasks[0])
        suite_name = dataset_suite_from_dir(str(episode["dataset_dir"]))
        calibration_key = (
            (suite_name, task_name)
            if (suite_name, task_name) in calibrations
            else task_name
        )
        if calibration_key not in calibrations:
            raise KeyError(
                f"Missing calibration for suite/task {(suite_name, task_name)!r}."
            )
        calibration = calibrations[calibration_key]
        start, end = int(episode["frame_start"]), int(episode["frame_end"])
        if start < 0 or end > num_frames or start >= end or covered[start:end].any():
            raise ValueError(f"Invalid or overlapping episode frame range [{start},{end}).")
        external_intrinsics[start:end] = calibration.external_intrinsic_cv
        wrist_intrinsics[start:end] = calibration.wrist_intrinsic_cv
        external_world_to_camera[start:end] = (
            calibration.external_world_to_camera_cv
        )
        covered[start:end] = True
    if not covered.all():
        raise ValueError("Episode provenance did not cover every frame.")

    payload = {
        "external_intrinsic_cv": external_intrinsics,
        "wrist_intrinsic_cv": wrist_intrinsics,
        "external_world_to_camera_cv": external_world_to_camera,
        "world_to_ee": world_to_ee_from_states(ee_states),
        "ee_to_wrist_camera_cv": np.asarray(
            reference.ee_to_wrist_camera_cv, dtype=np.float32
        ),
        "view_valid": np.ones((num_frames, 2), dtype=np.bool_),
        "episode_starts": np.asarray(episode_starts, dtype=np.int64),
        "episode_ends": np.asarray(episode_ends, dtype=np.int64),
        "image_sizes_hw": np.asarray(reference.image_sizes_hw, dtype=np.int64),
    }
    external_transforms = np.stack(
        [
            calibration.external_world_to_camera_cv
            for calibration in calibrations.values()
        ]
    )
    rounded_external = np.round(external_transforms, decimals=6)
    cross_task = {
        "reference_task": str(reference_task),
        "num_tasks": len(calibrations),
        "num_unique_external_world_to_camera_1e-6": int(
            len(np.unique(rounded_external.reshape(len(rounded_external), -1), axis=0))
        ),
        "external_world_to_camera_max_abs_from_reference": float(
            np.max(np.abs(external_transforms - external_transforms[0]))
        ),
        "ee_to_wrist_max_translation_m": float(maximum_mount_translation),
        "ee_to_wrist_max_rotation_deg": float(maximum_mount_rotation),
        "intrinsics": intrinsic_errors,
        "mount_errors": mount_errors,
    }
    return payload, cross_task


def export_libero_geometry(
    *,
    dataset_dirs: Sequence[Path],
    calibration_bddl: Path | None = None,
    bddl_root: Path | None = None,
    image_size_hw: Sequence[int] = (512, 512),
    seed: int = 0,
    validation_steps: int = 8,
    max_episodes_per_dataset: int | None = None,
    calibrate_all_dataset_tasks: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    states, starts, ends, provenance = read_lerobot_ee_states(
        dataset_dirs,
        max_episodes_per_dataset=max_episodes_per_dataset,
    )
    task_specs = [
        (
            dataset_suite_from_dir(str(episode["dataset_dir"])),
            str(task),
        )
        for episode in provenance
        for task in episode.get("task", [])
    ]
    if calibrate_all_dataset_tasks:
        task_specs = sorted(
            set(task_specs).union(read_all_dataset_task_specs(dataset_dirs))
        )
    if bddl_root is not None:
        task_bddls = resolve_task_bddl_files(task_specs, bddl_root=bddl_root)
    elif calibration_bddl is not None:
        if len(set(task_specs)) != 1:
            raise ValueError(
                "--calibration-bddl is only safe for a single selected suite/task. "
                "Use --bddl-root for multi-task export."
            )
        task_bddls = {
            task_spec: Path(calibration_bddl).expanduser().resolve()
            for task_spec in sorted(set(task_specs))
        }
    else:
        raise ValueError("Either calibration_bddl or bddl_root must be provided.")
    calibrations = {}
    for task_index, (task_spec, task_bddl) in enumerate(task_bddls.items()):
        calibrations[task_spec] = calibrate_from_bddl(
            task_bddl,
            image_size_hw=image_size_hw,
            seed=seed + task_index,
            validation_steps=validation_steps,
        )
    payload, cross_task_validation = build_multitask_export_payload(
        calibrations,
        states,
        starts,
        ends,
        provenance,
    )
    wrist_world_to_camera = np.matmul(
        payload["ee_to_wrist_camera_cv"][None], payload["world_to_ee"]
    )
    report = {
        "format": "libero_geometry_export_v1",
        "coordinate_convention": {
            "world_to_camera_cv": "OpenCV x-right/y-down/z-forward, left multiplication",
            "world_to_ee": "inverse of episode T_world_ee from xyz + axis-angle",
            "stored_rgb_transform": "180-degree rotation absorbed into camera frame",
            "image_sizes_hw": "height,width",
        },
        "num_datasets": len(dataset_dirs),
        "num_episodes": len(starts),
        "num_frames": len(states),
        "num_calibrated_tasks": len(calibrations),
        "dataset_dirs": [str(Path(path).expanduser().resolve()) for path in dataset_dirs],
        "calibration_bddl_by_task": {
            f"{task_spec[0]}::{task_spec[1]}": str(path)
            for task_spec, path in task_bddls.items()
        },
        "calibration_validation": {
            f"{task_spec[0]}::{task_spec[1]}": dict(calibration.validation)
            for task_spec, calibration in calibrations.items()
        },
        "cross_task_calibration": cross_task_validation,
        "field_shapes": {
            key: list(value.shape) for key, value in payload.items()
        },
        "wrist_translation_bounds_world_to_camera_m": {
            "min": wrist_world_to_camera[:, :3, 3].min(axis=0).tolist(),
            "max": wrist_world_to_camera[:, :3, 3].max(axis=0).tolist(),
        },
        "episodes": provenance,
    }
    return payload, report


def save_export(
    payload: Mapping[str, np.ndarray],
    report: Mapping[str, Any],
    *,
    output_npz: Path,
    report_json: Path,
) -> None:
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    report_json.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_npz, **payload)
    report_json.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, nargs="+", required=True)
    calibration_source = parser.add_mutually_exclusive_group(required=True)
    calibration_source.add_argument("--calibration-bddl", type=Path)
    calibration_source.add_argument(
        "--bddl-root",
        type=Path,
        help="Recommended: resolve and calibrate every selected task separately.",
    )
    parser.add_argument("--output-npz", type=Path, required=True)
    parser.add_argument("--report-json", type=Path)
    parser.add_argument("--image-height", type=int, default=512)
    parser.add_argument("--image-width", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation-steps", type=int, default=8)
    parser.add_argument("--max-episodes-per-dataset", type=int)
    parser.add_argument(
        "--calibrate-all-dataset-tasks",
        action="store_true",
        help="Audit K/T for every task in meta/tasks.jsonl even in a limited episode dry-run.",
    )
    parser.add_argument(
        "--mujoco-gl",
        choices=("egl", "osmesa", "glfw"),
        default="egl",
        help="Set before importing LIBERO/robosuite.",
    )
    args = parser.parse_args()

    os.environ.setdefault("MUJOCO_GL", args.mujoco_gl)
    report_json = args.report_json or args.output_npz.with_suffix(".report.json")
    payload, report = export_libero_geometry(
        dataset_dirs=args.dataset_dir,
        calibration_bddl=args.calibration_bddl,
        bddl_root=args.bddl_root,
        image_size_hw=(args.image_height, args.image_width),
        seed=args.seed,
        validation_steps=args.validation_steps,
        max_episodes_per_dataset=args.max_episodes_per_dataset,
        calibrate_all_dataset_tasks=args.calibrate_all_dataset_tasks,
    )
    save_export(
        payload,
        report,
        output_npz=args.output_npz,
        report_json=report_json,
    )
    print(
        f"Wrote {report['num_frames']} frames / {report['num_episodes']} episodes "
        f"to {args.output_npz}; cross_task={report['cross_task_calibration']}"
    )


if __name__ == "__main__":
    main()
