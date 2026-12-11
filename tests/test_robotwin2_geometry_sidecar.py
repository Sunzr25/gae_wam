from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.geometry.robotwin2_geometry_sidecar import (
    CAMERA_NAMES,
    EMBEDDED_CALIBRATION_FEATURES,
    SOURCE_FORMAT,
    VIDEO_KEYS,
    export_geometry_sidecar,
    inspect_robotwin2_dataset,
    load_source_manifest,
)


def _write_dataset_info(
    root: Path,
    *,
    num_frames: int = 5,
    num_episodes: int = 2,
    include_calibration: bool = False,
) -> None:
    features = {
        key: {"dtype": "video", "shape": [480, 640, 3]} for key in VIDEO_KEYS
    }
    if include_calibration:
        features.update(
            {
                EMBEDDED_CALIBRATION_FEATURES[0]: {
                    "dtype": "float32",
                    "shape": [3, 3, 3],
                },
                EMBEDDED_CALIBRATION_FEATURES[1]: {
                    "dtype": "float32",
                    "shape": [3, 4, 4],
                },
                EMBEDDED_CALIBRATION_FEATURES[2]: {
                    "dtype": "bool",
                    "shape": [3],
                },
            }
        )
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "total_frames": num_frames,
                "total_episodes": num_episodes,
                "features": features,
            }
        ),
        encoding="utf-8",
    )


def _write_episode_bundle(path: Path, episode_index: int, num_frames: int) -> None:
    intrinsic = np.broadcast_to(
        np.eye(3, dtype=np.float32), (num_frames, 3, 3, 3)
    ).copy()
    intrinsic[..., 0, 0] = 500.0
    intrinsic[..., 1, 1] = 510.0
    intrinsic[..., 0, 2] = 320.0
    intrinsic[..., 1, 2] = 240.0
    extrinsic = np.broadcast_to(
        np.eye(4, dtype=np.float32), (num_frames, 3, 4, 4)
    ).copy()
    extrinsic[..., 0, 3] = episode_index + np.arange(num_frames)[:, None] * 0.01
    np.savez(
        path,
        intrinsic_cv=intrinsic,
        world_to_camera_cv=extrinsic,
        view_valid=np.ones((num_frames, 3), dtype=np.bool_),
        frame_index=np.arange(num_frames, dtype=np.int64),
        episode_index=np.asarray(episode_index, dtype=np.int64),
        camera_names=np.asarray(CAMERA_NAMES),
    )


def _write_source_manifest(root: Path) -> Path:
    _write_episode_bundle(root / "ep0.npz", 0, 2)
    _write_episode_bundle(root / "ep1.npz", 1, 3)
    manifest = {
        "format": SOURCE_FORMAT,
        "coordinate_convention": "opencv_x_right_y_down_z_forward",
        "extrinsic_convention": "world_to_camera",
        "camera_names": list(CAMERA_NAMES),
        "dataset_video_keys": list(VIDEO_KEYS),
        "image_sizes_hw": [[480, 640], [480, 640], [480, 640]],
        "num_frames": 5,
        "num_episodes": 2,
        "episodes": [
            {
                "episode_index": 0,
                "global_start": 0,
                "global_end": 2,
                "calibration_npz": "ep0.npz",
            },
            {
                "episode_index": 1,
                "global_start": 2,
                "global_end": 5,
                "calibration_npz": "ep1.npz",
            },
        ],
    }
    path = root / "source.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_read_only_inspection_distinguishes_rgb_from_geometry_readiness(tmp_path: Path):
    dataset = tmp_path / "dataset"
    _write_dataset_info(dataset)
    report = inspect_robotwin2_dataset(dataset)
    assert report["three_view_rgb_ready"] is True
    assert report["embedded_calibration_complete"] is False
    assert report["missing_embedded_calibration_fields"] == list(
        EMBEDDED_CALIBRATION_FEATURES
    )
    assert report["geometry_sidecar"]["present"] is False
    assert report["target3d_training_ready"] is False


def test_export_streams_real_calibration_and_matches_dataset(tmp_path: Path):
    dataset = tmp_path / "dataset"
    _write_dataset_info(dataset)
    source = _write_source_manifest(tmp_path)
    output = tmp_path / "target_geometry_v1"
    export_geometry_sidecar(
        source,
        output,
        dataset_root=dataset,
        observation_offsets=(0, 16),
    )

    sidecar_manifest = json.loads((output / "manifest.json").read_text())
    assert sidecar_manifest["camera_names"] == list(CAMERA_NAMES)
    assert sidecar_manifest["num_frames"] == 5
    assert sidecar_manifest["contains_sensor_depth"] is False
    assert sidecar_manifest["calibration_policy"].endswith("no_identity_fallback")
    intrinsics = np.load(output / "intrinsics.npy", mmap_mode="r")
    extrinsics = np.load(output / "world_to_camera.npy", mmap_mode="r")
    assert intrinsics.shape == (5, 3, 3, 3)
    assert extrinsics.shape == (5, 3, 4, 4)
    assert extrinsics[2, 0, 0, 3] == pytest.approx(1.0)

    report = inspect_robotwin2_dataset(dataset, geometry_sidecar=output)
    assert report["geometry_sidecar"]["ready"] is True
    assert report["target3d_training_ready"] is True


def test_missing_calibration_fails_without_k_t_fallback(tmp_path: Path):
    source = _write_source_manifest(tmp_path)
    episode = tmp_path / "ep1.npz"
    with np.load(episode, allow_pickle=False) as payload:
        arrays = {name: payload[name] for name in payload.files}
    arrays.pop("world_to_camera_cv")
    np.savez(episode, **arrays)
    with pytest.raises(ValueError, match="No K/T fallback"):
        load_source_manifest(source)


def test_non_contiguous_episode_alignment_fails_preflight(tmp_path: Path):
    source = _write_source_manifest(tmp_path)
    payload = json.loads(source.read_text())
    payload["episodes"][1]["global_start"] = 3
    source.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="contiguous"):
        load_source_manifest(source)


def test_export_refuses_to_overwrite_even_empty_output(tmp_path: Path):
    source = _write_source_manifest(tmp_path)
    output = tmp_path / "existing"
    output.mkdir()
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        export_geometry_sidecar(source, output)
