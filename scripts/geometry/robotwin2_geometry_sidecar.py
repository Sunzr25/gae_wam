#!/usr/bin/env python3
"""Inspect RoboTwin 2.0 data and export an explicit camera-geometry sidecar."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Sequence

import numpy as np


SOURCE_FORMAT = "robotwin2_calibration_source_v1"
SIDECAR_FORMAT = "target_geometry_v1"
CAMERA_NAMES = ("head", "left_wrist", "right_wrist")
VIDEO_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
EMBEDDED_CALIBRATION_FEATURES = (
    "observation.camera_intrinsics_cv",
    "observation.world_to_camera_cv",
    "observation.camera_view_valid",
)
EPISODE_ARRAYS = (
    "intrinsic_cv",
    "world_to_camera_cv",
    "view_valid",
    "frame_index",
    "episode_index",
    "camera_names",
)


CONTRACT = {
    "format": SOURCE_FORMAT,
    "coordinate_convention": "opencv_x_right_y_down_z_forward",
    "extrinsic_convention": "world_to_camera",
    "camera_names": list(CAMERA_NAMES),
    "dataset_video_keys": list(VIDEO_KEYS),
    "image_sizes_hw": [[480, 640], [480, 640], [480, 640]],
    "num_frames": "exact LeRobot meta/info.json total_frames",
    "num_episodes": "exact LeRobot meta/info.json total_episodes",
    "episodes": [
        {
            "episode_index": 0,
            "global_start": 0,
            "global_end": "exclusive",
            "calibration_npz": "episodes/episode_000000.npz",
        }
    ],
    "episode_npz_required_arrays": {
        "intrinsic_cv": "[F,3,3,3] float32",
        "world_to_camera_cv": "[F,3,4,4] float32",
        "view_valid": "[F,3] bool",
        "frame_index": "[F] int64, exactly 0..F-1",
        "episode_index": "scalar integer matching the manifest entry",
        "camera_names": "string[3], exactly head,left_wrist,right_wrist",
    },
    "collection_source": (
        "For every recorded frame, copy intrinsic_cv and extrinsic_cv from "
        "TASK_ENV.get_obs()['observation'][head_camera|left_camera|right_camera]. "
        "Store extrinsic_cv under the unambiguous name world_to_camera_cv."
    ),
    "forbidden_fallbacks": [
        "estimated intrinsics",
        "identity extrinsics",
        "copied calibration from a different episode",
        "depth-derived camera poses",
    ],
}


@dataclass(frozen=True)
class EpisodeSource:
    episode_index: int
    global_start: int
    global_end: int
    calibration_npz: Path

    @property
    def num_frames(self) -> int:
        return self.global_end - self.global_start


@dataclass(frozen=True)
class SourceManifest:
    path: Path
    image_sizes_hw: np.ndarray
    num_frames: int
    num_episodes: int
    episodes: tuple[EpisodeSource, ...]


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required JSON file does not exist: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}, got {type(value).__name__}.")
    return value


def _dataset_info(dataset_root: str | Path) -> tuple[Path, dict[str, Any]]:
    root = Path(dataset_root)
    info_path = root / "meta" / "info.json"
    info = _read_json(info_path)
    features = info.get("features")
    if not isinstance(features, dict):
        raise ValueError(f"RoboTwin metadata is missing the features object: {info_path}")
    for key in ("total_frames", "total_episodes"):
        if key not in info:
            raise ValueError(f"RoboTwin metadata is missing {key!r}: {info_path}")
    return root, info


def _inspect_sidecar(
    sidecar_root: Path,
    *,
    expected_frames: int,
    expected_sizes_hw: Sequence[Sequence[int]],
) -> dict[str, Any]:
    manifest_path = sidecar_root / "manifest.json"
    manifest = _read_json(manifest_path)
    errors: list[str] = []
    if manifest.get("format") != SIDECAR_FORMAT:
        errors.append(
            f"format must be {SIDECAR_FORMAT!r}, got {manifest.get('format')!r}"
        )
    if manifest.get("status") != "complete":
        errors.append(f"status must be 'complete', got {manifest.get('status')!r}")
    if manifest.get("camera_names") != list(CAMERA_NAMES):
        errors.append(
            f"camera_names must be {list(CAMERA_NAMES)}, got {manifest.get('camera_names')!r}"
        )
    if int(manifest.get("num_frames", -1)) != expected_frames:
        errors.append(
            f"num_frames must match the dataset ({expected_frames}), "
            f"got {manifest.get('num_frames')!r}"
        )
    if int(manifest.get("num_cameras", -1)) != len(CAMERA_NAMES):
        errors.append(f"num_cameras must be 3, got {manifest.get('num_cameras')!r}")
    if manifest.get("image_sizes_hw") != np.asarray(expected_sizes_hw).tolist():
        errors.append(
            "image_sizes_hw must match the three source videos exactly: "
            f"{np.asarray(expected_sizes_hw).tolist()}"
        )

    files = manifest.get("files")
    if not isinstance(files, dict):
        errors.append("files must be an object")
        files = {}
    expected_arrays: dict[str, tuple[tuple[int, ...] | None, np.dtype[Any]]] = {
        "intrinsics": ((expected_frames, 3, 3, 3), np.dtype(np.float32)),
        "world_to_camera": ((expected_frames, 3, 4, 4), np.dtype(np.float32)),
        "view_valid": ((expected_frames, 3), np.dtype(np.bool_)),
        "episode_starts": (None, np.dtype(np.int64)),
        "episode_ends": (None, np.dtype(np.int64)),
    }
    loaded_bounds: dict[str, np.ndarray] = {}
    for name, (shape, dtype) in expected_arrays.items():
        relative = files.get(name)
        if not isinstance(relative, str):
            errors.append(f"files.{name} is missing")
            continue
        path = sidecar_root / relative
        if not path.exists():
            errors.append(f"files.{name} does not exist: {path}")
            continue
        try:
            array = np.load(path, mmap_mode="r", allow_pickle=False)
        except Exception as error:
            errors.append(f"files.{name} is unreadable: {error}")
            continue
        shape_invalid = (
            array.ndim != 1 or len(array) == 0
            if shape is None
            else array.shape != shape
        )
        if shape_invalid or array.dtype != dtype:
            expected_shape = "a non-empty 1D array" if shape is None else str(shape)
            errors.append(
                f"{name} must be {dtype} {expected_shape}, got {array.dtype} {array.shape}"
            )
        elif shape is None:
            loaded_bounds[name] = array
    starts = loaded_bounds.get("episode_starts")
    ends = loaded_bounds.get("episode_ends")
    if starts is not None and ends is not None:
        if (
            starts.shape != ends.shape
            or int(starts[0]) != 0
            or int(ends[-1]) != expected_frames
            or np.any(starts >= ends)
            or np.any(starts[1:] != ends[:-1])
        ):
            errors.append(
                "episode_starts/episode_ends must be aligned, contiguous, and cover all frames"
            )

    return {
        "path": str(sidecar_root),
        "present": True,
        "ready": not errors,
        "errors": errors,
    }


def inspect_robotwin2_dataset(
    dataset_root: str | Path,
    *,
    geometry_sidecar: str | Path | None = None,
) -> dict[str, Any]:
    """Return a read-only readiness report for a LeRobot RoboTwin 2.0 store."""

    root, info = _dataset_info(dataset_root)
    features = info["features"]
    missing_rgb = [key for key in VIDEO_KEYS if key not in features]
    image_sizes: list[list[int] | None] = []
    rgb_errors: list[str] = []
    for key in VIDEO_KEYS:
        feature = features.get(key)
        if not isinstance(feature, dict):
            image_sizes.append(None)
            continue
        shape = feature.get("shape")
        if not (
            isinstance(shape, list)
            and len(shape) == 3
            and all(isinstance(value, int) and value > 0 for value in shape)
        ):
            rgb_errors.append(f"{key}.shape must be [height,width,channels], got {shape!r}")
            image_sizes.append(None)
            continue
        if shape[2] != 3:
            rgb_errors.append(f"{key} must have 3 RGB channels, got shape {shape}")
        image_sizes.append([shape[0], shape[1]])

    missing_embedded = [
        key for key in EMBEDDED_CALIBRATION_FEATURES if key not in features
    ]
    rgb_ready = not missing_rgb and not rgb_errors
    sidecar_report: dict[str, Any]
    if geometry_sidecar is None:
        sidecar_report = {
            "path": None,
            "present": False,
            "ready": False,
            "errors": [
                "No geometry sidecar was provided. RGB alone is insufficient for target3d training."
            ],
        }
    elif not rgb_ready:
        sidecar_report = {
            "path": str(geometry_sidecar),
            "present": Path(geometry_sidecar).exists(),
            "ready": False,
            "errors": ["Cannot validate sidecar image sizes until all three RGB views are valid."],
        }
    else:
        sidecar_report = _inspect_sidecar(
            Path(geometry_sidecar),
            expected_frames=int(info["total_frames"]),
            expected_sizes_hw=image_sizes,  # type: ignore[arg-type]
        )

    ready = rgb_ready and sidecar_report["ready"]
    return {
        "dataset_root": str(root),
        "codebase_version": info.get("codebase_version"),
        "num_frames": int(info["total_frames"]),
        "num_episodes": int(info["total_episodes"]),
        "required_video_keys": list(VIDEO_KEYS),
        "missing_video_keys": missing_rgb,
        "image_sizes_hw": image_sizes,
        "rgb_errors": rgb_errors,
        "three_view_rgb_ready": rgb_ready,
        "embedded_calibration_fields": list(EMBEDDED_CALIBRATION_FEATURES),
        "missing_embedded_calibration_fields": missing_embedded,
        "embedded_calibration_complete": not missing_embedded,
        "geometry_sidecar": sidecar_report,
        "target3d_training_ready": ready,
        "readiness": (
            "READY"
            if ready
            else "NOT_READY: provide a validated target_geometry_v1 sidecar built "
            "from per-frame RoboTwin simulator calibration"
        ),
    }


def _require_exact_keys(value: dict[str, Any], keys: Sequence[str], *, where: str) -> None:
    missing = [key for key in keys if key not in value]
    if missing:
        raise ValueError(f"{where} is missing required fields: {missing}")


def load_source_manifest(
    source_manifest: str | Path,
    *,
    dataset_root: str | Path | None = None,
) -> SourceManifest:
    """Validate the source contract without creating any output."""

    path = Path(source_manifest)
    payload = _read_json(path)
    _require_exact_keys(
        payload,
        (
            "format",
            "coordinate_convention",
            "extrinsic_convention",
            "camera_names",
            "dataset_video_keys",
            "image_sizes_hw",
            "num_frames",
            "num_episodes",
            "episodes",
        ),
        where="RoboTwin calibration source manifest",
    )
    if payload["format"] != SOURCE_FORMAT:
        raise ValueError(f"format must be {SOURCE_FORMAT!r}, got {payload['format']!r}.")
    if payload["coordinate_convention"] != "opencv_x_right_y_down_z_forward":
        raise ValueError("coordinate_convention must be opencv_x_right_y_down_z_forward.")
    if payload["extrinsic_convention"] != "world_to_camera":
        raise ValueError(
            "extrinsic_convention must be world_to_camera; ambiguous camera poses are rejected."
        )
    if payload["camera_names"] != list(CAMERA_NAMES):
        raise ValueError(
            f"camera_names must fix the order as {list(CAMERA_NAMES)}, "
            f"got {payload['camera_names']!r}."
        )
    if payload["dataset_video_keys"] != list(VIDEO_KEYS):
        raise ValueError(
            f"dataset_video_keys must be {list(VIDEO_KEYS)}, "
            f"got {payload['dataset_video_keys']!r}."
        )

    sizes = np.asarray(payload["image_sizes_hw"])
    if sizes.shape != (3, 2) or not np.issubdtype(sizes.dtype, np.integer):
        raise ValueError(
            f"image_sizes_hw must be integer [3,2] in (height,width) order, got {sizes}."
        )
    if np.any(sizes <= 0):
        raise ValueError("image_sizes_hw entries must be positive.")
    num_frames = int(payload["num_frames"])
    num_episodes = int(payload["num_episodes"])
    if num_frames <= 0 or num_episodes <= 0:
        raise ValueError("num_frames and num_episodes must be positive.")
    raw_episodes = payload["episodes"]
    if not isinstance(raw_episodes, list) or len(raw_episodes) != num_episodes:
        raise ValueError(
            f"episodes must contain exactly num_episodes={num_episodes} entries."
        )

    episodes: list[EpisodeSource] = []
    expected_start = 0
    for expected_episode_index, entry in enumerate(raw_episodes):
        if not isinstance(entry, dict):
            raise ValueError(f"episodes[{expected_episode_index}] must be an object.")
        _require_exact_keys(
            entry,
            ("episode_index", "global_start", "global_end", "calibration_npz"),
            where=f"episodes[{expected_episode_index}]",
        )
        episode_index = int(entry["episode_index"])
        start = int(entry["global_start"])
        end = int(entry["global_end"])
        if episode_index != expected_episode_index:
            raise ValueError(
                f"episodes[{expected_episode_index}].episode_index must be "
                f"{expected_episode_index}, got {episode_index}."
            )
        if start != expected_start or end <= start:
            raise ValueError(
                "Episode bounds must be positive, contiguous, and ordered: "
                f"episode {episode_index} expected global_start={expected_start}, "
                f"got [{start},{end})."
            )
        calibration_path = (path.parent / str(entry["calibration_npz"])).resolve()
        if not calibration_path.exists():
            raise FileNotFoundError(
                f"Missing real calibration bundle for episode {episode_index}: "
                f"{calibration_path}. No K/T fallback will be generated."
            )
        episodes.append(
            EpisodeSource(
                episode_index=episode_index,
                global_start=start,
                global_end=end,
                calibration_npz=calibration_path,
            )
        )
        expected_start = end
    if expected_start != num_frames:
        raise ValueError(
            f"Episode bounds end at {expected_start}, but num_frames={num_frames}."
        )

    if dataset_root is not None:
        _, info = _dataset_info(dataset_root)
        if int(info["total_frames"]) != num_frames:
            raise ValueError(
                f"Source num_frames={num_frames} does not match dataset "
                f"total_frames={info['total_frames']}."
            )
        if int(info["total_episodes"]) != num_episodes:
            raise ValueError(
                f"Source num_episodes={num_episodes} does not match dataset "
                f"total_episodes={info['total_episodes']}."
            )
        dataset_sizes = [
            info["features"][key]["shape"][:2]
            for key in VIDEO_KEYS
            if key in info["features"]
        ]
        if len(dataset_sizes) != 3 or dataset_sizes != sizes.tolist():
            raise ValueError(
                f"Source image_sizes_hw={sizes.tolist()} does not match dataset "
                f"video sizes={dataset_sizes}."
            )

    source = SourceManifest(
        path=path.resolve(),
        image_sizes_hw=sizes.astype(np.int64),
        num_frames=num_frames,
        num_episodes=num_episodes,
        episodes=tuple(episodes),
    )
    for episode in source.episodes:
        validate_episode_bundle(episode)
    return source


def validate_episode_bundle(episode: EpisodeSource) -> None:
    """Validate one safe NPZ bundle and reject missing or ambiguous calibration."""

    try:
        payload_context = np.load(episode.calibration_npz, allow_pickle=False)
    except Exception as error:
        raise ValueError(
            f"Cannot read calibration bundle {episode.calibration_npz}: {error}"
        ) from error
    with payload_context as payload:
        missing = [name for name in EPISODE_ARRAYS if name not in payload.files]
        if missing:
            raise ValueError(
                f"Episode {episode.episode_index} calibration is missing required "
                f"arrays {missing}. No K/T fallback will be generated."
            )
        intrinsics = payload["intrinsic_cv"]
        extrinsics = payload["world_to_camera_cv"]
        view_valid = payload["view_valid"]
        frame_index = payload["frame_index"]
        episode_index = payload["episode_index"]
        camera_names = payload["camera_names"]

        expected_f = episode.num_frames
        if intrinsics.shape != (expected_f, 3, 3, 3) or intrinsics.dtype != np.float32:
            raise ValueError(
                f"Episode {episode.episode_index} intrinsic_cv must be float32 "
                f"{(expected_f, 3, 3, 3)}, got {intrinsics.dtype} {intrinsics.shape}."
            )
        if extrinsics.shape != (expected_f, 3, 4, 4) or extrinsics.dtype != np.float32:
            raise ValueError(
                f"Episode {episode.episode_index} world_to_camera_cv must be float32 "
                f"{(expected_f, 3, 4, 4)}, got {extrinsics.dtype} {extrinsics.shape}."
            )
        if view_valid.shape != (expected_f, 3) or view_valid.dtype != np.bool_:
            raise ValueError(
                f"Episode {episode.episode_index} view_valid must be bool "
                f"{(expected_f, 3)}, got {view_valid.dtype} {view_valid.shape}."
            )
        if frame_index.shape != (expected_f,) or frame_index.dtype != np.int64:
            raise ValueError(
                f"Episode {episode.episode_index} frame_index must be int64 "
                f"{(expected_f,)}, got {frame_index.dtype} {frame_index.shape}."
            )
        if not np.array_equal(frame_index, np.arange(expected_f, dtype=np.int64)):
            raise ValueError(
                f"Episode {episode.episode_index} frame_index must be exactly 0..F-1."
            )
        if episode_index.shape != () or not np.issubdtype(episode_index.dtype, np.integer):
            raise ValueError(
                f"Episode {episode.episode_index} episode_index must be a scalar integer."
            )
        if int(episode_index) != episode.episode_index:
            raise ValueError(
                f"Bundle episode_index={int(episode_index)} does not match manifest "
                f"episode {episode.episode_index}."
            )
        if camera_names.shape != (3,) or camera_names.tolist() != list(CAMERA_NAMES):
            raise ValueError(
                f"Episode {episode.episode_index} camera_names must be "
                f"{list(CAMERA_NAMES)}, got {camera_names.tolist()}."
            )
        if not np.isfinite(intrinsics).all() or not np.isfinite(extrinsics).all():
            raise ValueError(
                f"Episode {episode.episode_index} camera matrices contain NaN or infinity."
            )
        expected_k_row = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
        if not np.allclose(intrinsics[..., 2, :], expected_k_row, atol=1e-5):
            raise ValueError(
                f"Episode {episode.episode_index} intrinsic_cv must use homogeneous "
                "OpenCV matrices with last row [0,0,1]."
            )
        if np.any(intrinsics[..., 0, 0] <= 0) or np.any(intrinsics[..., 1, 1] <= 0):
            raise ValueError(
                f"Episode {episode.episode_index} intrinsic focal lengths must be positive."
            )
        expected_t_row = np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        if not np.allclose(extrinsics[..., 3, :], expected_t_row, atol=1e-5):
            raise ValueError(
                f"Episode {episode.episode_index} world_to_camera_cv must have "
                "homogeneous last row [0,0,0,1]."
            )
        rotations = extrinsics[..., :3, :3]
        gram = np.matmul(np.swapaxes(rotations, -1, -2), rotations)
        if not np.allclose(gram, np.eye(3, dtype=np.float32), atol=5e-3):
            raise ValueError(
                f"Episode {episode.episode_index} world_to_camera rotations are not orthonormal."
            )
        if not np.allclose(np.linalg.det(rotations), 1.0, atol=5e-3):
            raise ValueError(
                f"Episode {episode.episode_index} world_to_camera rotations must have determinant +1."
            )


def _copy_episode(
    episode: EpisodeSource,
    *,
    intrinsics: np.memmap,
    world_to_camera: np.memmap,
    view_valid: np.memmap,
) -> None:
    with np.load(episode.calibration_npz, allow_pickle=False) as payload:
        frame_slice = slice(episode.global_start, episode.global_end)
        intrinsics[frame_slice] = payload["intrinsic_cv"]
        world_to_camera[frame_slice] = payload["world_to_camera_cv"]
        view_valid[frame_slice] = payload["view_valid"]


def export_geometry_sidecar(
    source_manifest: str | Path,
    output_dir: str | Path,
    *,
    dataset_root: str | Path | None = None,
    observation_offsets: Sequence[int] = (0, 32),
) -> Path:
    """Preflight every source bundle, then stream it into target_geometry_v1."""

    source = load_source_manifest(source_manifest, dataset_root=dataset_root)
    offsets = tuple(int(value) for value in observation_offsets)
    if not offsets:
        raise ValueError("observation_offsets must not be empty.")
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(
            f"Refusing to overwrite geometry output, even if empty: {output}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))
    try:
        intrinsics = np.lib.format.open_memmap(
            temp / "intrinsics.npy",
            mode="w+",
            dtype=np.float32,
            shape=(source.num_frames, 3, 3, 3),
        )
        world_to_camera = np.lib.format.open_memmap(
            temp / "world_to_camera.npy",
            mode="w+",
            dtype=np.float32,
            shape=(source.num_frames, 3, 4, 4),
        )
        view_valid = np.lib.format.open_memmap(
            temp / "view_valid.npy",
            mode="w+",
            dtype=np.bool_,
            shape=(source.num_frames, 3),
        )
        for episode in source.episodes:
            _copy_episode(
                episode,
                intrinsics=intrinsics,
                world_to_camera=world_to_camera,
                view_valid=view_valid,
            )
        intrinsics.flush()
        world_to_camera.flush()
        view_valid.flush()
        del intrinsics, world_to_camera, view_valid

        starts = np.asarray(
            [episode.global_start for episode in source.episodes], dtype=np.int64
        )
        ends = np.asarray(
            [episode.global_end for episode in source.episodes], dtype=np.int64
        )
        np.save(temp / "episode_starts.npy", starts)
        np.save(temp / "episode_ends.npy", ends)
        digest = hashlib.sha256(source.path.read_bytes()).hexdigest()
        manifest = {
            "format": SIDECAR_FORMAT,
            "status": "complete",
            "coordinate_convention": "opencv_x_right_y_down_z_forward",
            "extrinsic_convention": "world_to_camera",
            "num_frames": source.num_frames,
            "num_cameras": 3,
            "num_episodes": source.num_episodes,
            "camera_names": list(CAMERA_NAMES),
            "observation_offsets": list(offsets),
            "image_sizes_hw": source.image_sizes_hw.tolist(),
            "files": {
                "intrinsics": "intrinsics.npy",
                "world_to_camera": "world_to_camera.npy",
                "view_valid": "view_valid.npy",
                "episode_starts": "episode_starts.npy",
                "episode_ends": "episode_ends.npy",
            },
            "platform": "robotwin2.0",
            "source_format": SOURCE_FORMAT,
            "source_manifest_sha256": digest,
            "source_dataset_root": None if dataset_root is None else str(Path(dataset_root)),
            "source_video_keys": list(VIDEO_KEYS),
            "contains_sensor_depth": False,
            "calibration_policy": "captured_only_no_estimation_no_identity_fallback",
        }
        (temp / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        report = _inspect_sidecar(
            temp,
            expected_frames=source.num_frames,
            expected_sizes_hw=source.image_sizes_hw,
        )
        if not report["ready"]:
            raise RuntimeError(
                "Internal sidecar validation failed: " + "; ".join(report["errors"])
            )
        os.replace(temp, output)
    except Exception:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    return output


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser(
        "inspect", help="Read only meta/info.json and an optional geometry sidecar."
    )
    inspect_parser.add_argument("--dataset-root", type=Path, required=True)
    inspect_parser.add_argument("--geometry-sidecar", type=Path)

    export_parser = subparsers.add_parser(
        "export", help="Validate captured calibration and export target_geometry_v1."
    )
    export_parser.add_argument("--source-manifest", type=Path, required=True)
    export_parser.add_argument("--dataset-root", type=Path)
    export_parser.add_argument("--output-dir", type=Path, required=True)
    export_parser.add_argument(
        "--observation-offsets", type=int, nargs="+", default=[0, 32]
    )

    subparsers.add_parser("contract", help="Print the exact captured-calibration contract.")
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.command == "contract":
        print(json.dumps(CONTRACT, indent=2))
        return 0
    if args.command == "inspect":
        report = inspect_robotwin2_dataset(
            args.dataset_root,
            geometry_sidecar=args.geometry_sidecar,
        )
        print(json.dumps(report, indent=2))
        return 0 if report["target3d_training_ready"] else 2
    output = export_geometry_sidecar(
        args.source_manifest,
        args.output_dir,
        dataset_root=args.dataset_root,
        observation_offsets=args.observation_offsets,
    )
    print(f"Wrote validated RoboTwin target geometry sidecar to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
