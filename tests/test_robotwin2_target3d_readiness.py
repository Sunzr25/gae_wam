from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

from scripts.setup.audit_robotwin2_target3d_readiness import (
    AuditError,
    CAMERA_NAMES,
    NATIVE_MASK_SOURCE,
    NATIVE_TARGET_POLICY,
    inspect_geometry_store,
    inspect_mask_store,
    inspect_renderer,
    inspect_sidecar_alignment,
    main,
)


def test_renderer_probe_constructs_renderer_and_takes_rt_picture(monkeypatch):
    observed = {}

    class Result:
        returncode = 0
        stderr = ""
        stdout = json.dumps(
            {
                "sapien": "3.0.0b1",
                "vulkan_hardware_devices": [
                    {"name": "NVIDIA A800", "cuda_id": 0, "ray_trace": True}
                ],
                "renderer_constructor": "ok",
                "minimal_rt_camera_render": "ok",
                "cuda_visible_devices": "0",
                "device_summary": "omitted by parent",
            }
        )

    def fake_run(command, **kwargs):
        observed["command"] = command
        observed["kwargs"] = kwargs
        return Result()

    monkeypatch.setattr(
        "scripts.setup.audit_robotwin2_target3d_readiness.subprocess.run",
        fake_run,
    )
    report = inspect_renderer(Path(sys.executable), timeout=17)
    probe_code = observed["command"][2]
    assert "sapien.SapienRenderer()" in probe_code
    assert 'set_camera_shader_dir("rt")' in probe_code
    assert "camera.take_picture()" in probe_code
    assert observed["kwargs"]["timeout"] == 17
    assert report["renderer_constructor"] == "ok"
    assert report["minimal_rt_camera_render"] == "ok"
    assert "device_summary" not in report


def test_renderer_probe_fails_closed_on_constructor_error(monkeypatch):
    class Result:
        returncode = 1
        stdout = ""
        stderr = "RuntimeError: failed to find a rendering device"

    monkeypatch.setattr(
        "scripts.setup.audit_robotwin2_target3d_readiness.subprocess.run",
        lambda *_args, **_kwargs: Result(),
    )
    with pytest.raises(AuditError, match="failed to find a rendering device"):
        inspect_renderer(Path(sys.executable))


def _write_dataset(root: Path, *, frames: int = 8, episodes: int = 4) -> None:
    features = {
        key: {"dtype": "video", "shape": [480, 640, 3]}
        for key in (
            "observation.images.cam_high",
            "observation.images.cam_left_wrist",
            "observation.images.cam_right_wrist",
        )
    }
    features["action"] = {"dtype": "float32", "shape": [14]}
    features["observation.state"] = {"dtype": "float32", "shape": [14]}
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "total_frames": frames,
                "total_episodes": episodes,
                "features": features,
            }
        ),
        encoding="utf-8",
    )
    (root / "meta" / "episodes" / "chunk-000" / "file-000.parquet").touch()
    (root / "data" / "chunk-000" / "file-000.parquet").touch()
    for key in features:
        if not key.startswith("observation.images"):
            continue
        path = root / "videos" / key / "chunk-000" / "file-000.mp4"
        path.parent.mkdir(parents=True)
        path.touch()


def _episode_bounds(frames: int = 8, episodes: int = 4) -> tuple[np.ndarray, np.ndarray]:
    assert frames % episodes == 0
    length = frames // episodes
    starts = np.arange(episodes, dtype=np.int64) * length
    return starts, starts + length


def _write_mask_store(
    root: Path,
    *,
    selected: np.ndarray,
    frames: int = 8,
    episodes: int = 4,
    camera_names: tuple[str, ...] = CAMERA_NAMES,
) -> None:
    root.mkdir(parents=True)
    starts, ends = _episode_bounds(frames, episodes)
    coverage = np.zeros(episodes, dtype=np.bool_)
    coverage[selected] = True
    lengths = ends[selected] - starts[selected]
    stored_starts = np.concatenate(
        (np.asarray([0], dtype=np.int64), np.cumsum(lengths[:-1], dtype=np.int64))
    )
    source = np.concatenate(
        [np.arange(starts[index], ends[index], dtype=np.int64) for index in selected]
    )
    stored_frames = len(source)
    masks = np.ones((stored_frames, 3, 2, 1), dtype=np.uint8)
    valid = np.ones((stored_frames, 3), dtype=np.bool_)
    confidence = np.ones((stored_frames, 3), dtype=np.float16)
    arrays = {
        "masks": masks,
        "valid": valid,
        "confidence": confidence,
        "source_frame_indices": source,
        "episode_starts": starts,
        "episode_ends": ends,
        "episode_coverage": coverage,
        "selected_episode_indices": selected,
        "selected_stored_starts": stored_starts,
        "processed": np.ones((len(selected), 3), dtype=np.bool_),
    }
    files = {}
    for name, value in arrays.items():
        files[name] = f"{name}.npy"
        np.save(root / files[name], value)
    manifest = {
        "format": "packed_frames_subset_v1",
        "status": "complete",
        "platform": "robotwin2.0",
        "source": NATIVE_MASK_SOURCE,
        "target_policy": NATIVE_TARGET_POLICY,
        "rgb_alignment": {
            "required": True,
            "max_mae": 2.0,
            "min_psnr": 35.0,
        },
        "num_frames": frames,
        "num_stored_frames": stored_frames,
        "num_episodes": episodes,
        "num_stored_episodes": len(selected),
        "num_cameras": 3,
        "camera_names": list(camera_names),
        "observation_offsets": [0, 16],
        "files": files,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with (root / "native_alignment_shard-000.jsonl").open("w", encoding="utf-8") as handle:
        for episode in selected:
            for camera in CAMERA_NAMES:
                handle.write(
                    json.dumps(
                        {
                            "global_episode": int(episode),
                            "camera": camera,
                            "rgb_alignment": {
                                "sampled_frames": 3,
                                "worst_mae": 0.5,
                                "worst_psnr": 45.0,
                            },
                        }
                    )
                    + "\n"
                )


def _write_geometry_store(
    root: Path,
    *,
    covered: np.ndarray,
    frames: int = 8,
    episodes: int = 4,
) -> None:
    root.mkdir(parents=True)
    starts, ends = _episode_bounds(frames, episodes)
    intrinsic = np.broadcast_to(
        np.eye(3, dtype=np.float32), (frames, 3, 3, 3)
    ).copy()
    extrinsic = np.broadcast_to(
        np.eye(4, dtype=np.float32), (frames, 3, 4, 4)
    ).copy()
    coverage = np.zeros(episodes, dtype=np.bool_)
    coverage[covered] = True
    arrays = {
        "intrinsics": intrinsic,
        "world_to_camera": extrinsic,
        "view_valid": np.ones((frames, 3), dtype=np.bool_),
        "agent_positions_world": np.zeros((frames, 2, 3), dtype=np.float32),
        "agent_position_valid": np.ones((frames, 2), dtype=np.bool_),
        "episode_starts": starts,
        "episode_ends": ends,
        "episode_geometry_valid": coverage,
    }
    files = {}
    for name, value in arrays.items():
        files[name] = f"{name}.npy"
        np.save(root / files[name], value)
    manifest = {
        "format": "target_geometry_v1",
        "status": "complete",
        "coordinate_convention": "opencv_x_right_y_down_z_forward",
        "extrinsic_convention": "world_to_camera",
        "contains_sensor_depth": False,
        "num_frames": frames,
        "num_episodes": episodes,
        "num_cameras": 3,
        "camera_names": list(CAMERA_NAMES),
        "agent_anchor_names": ["left_end_effector", "right_end_effector"],
        "observation_offsets": [0, 16],
        "image_sizes_hw": [[480, 640], [480, 640], [480, 640]],
        "files": files,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_training_sidecars_enforce_target_only_camera_geometry_and_alignment(
    tmp_path: Path,
) -> None:
    selected = np.asarray([0, 2], dtype=np.int64)
    mask_root = tmp_path / "mask"
    geometry_root = tmp_path / "geometry"
    _write_mask_store(mask_root, selected=selected)
    _write_geometry_store(geometry_root, covered=selected)

    mask_report = inspect_mask_store(
        mask_root,
        expected_frames=8,
        expected_episodes=4,
        expected_selected_episodes=selected,
        require_native=True,
        min_two_view_fraction=1.0,
        mask_scan_frames=8,
    )
    geometry_report = inspect_geometry_store(
        geometry_root,
        expected_frames=8,
        expected_episodes=4,
        required_episodes=selected,
        require_exact_coverage=True,
        matrix_scan_frames=8,
    )
    alignment = inspect_sidecar_alignment(mask_root, geometry_root)

    assert mask_report["target_policy"] == NATIVE_TARGET_POLICY
    assert mask_report["frame_fraction_at_least_two_views"] == 1.0
    assert geometry_report["contains_sensor_depth"] is False
    assert geometry_report["agent_anchor_names"] == [
        "left_end_effector",
        "right_end_effector",
    ]
    assert alignment["covered_episodes"] == 2


def test_mask_preflight_rejects_camera_order_drift(tmp_path: Path) -> None:
    root = tmp_path / "mask"
    selected = np.asarray([0], dtype=np.int64)
    _write_mask_store(
        root,
        selected=selected,
        camera_names=("left_wrist", "head", "right_wrist"),
    )
    with pytest.raises(AuditError, match="mask cameras"):
        inspect_mask_store(
            root,
            expected_frames=8,
            expected_episodes=4,
            expected_selected_episodes=selected,
            require_native=True,
            min_two_view_fraction=0.0,
            mask_scan_frames=8,
        )


def test_mask_preflight_rejects_invalid_camera_with_nonempty_mask(tmp_path: Path) -> None:
    root = tmp_path / "mask"
    selected = np.asarray([0], dtype=np.int64)
    _write_mask_store(root, selected=selected)
    valid = np.load(root / "valid.npy")
    valid[0, 1] = False
    np.save(root / "valid.npy", valid)
    confidence = np.load(root / "confidence.npy")
    confidence[0, 1] = 0
    np.save(root / "confidence.npy", confidence)
    with pytest.raises(AuditError, match="valid flags"):
        inspect_mask_store(
            root,
            expected_frames=8,
            expected_episodes=4,
            expected_selected_episodes=selected,
            require_native=True,
            min_two_view_fraction=0.0,
            mask_scan_frames=8,
        )


def test_native_mask_preflight_requires_recorded_rgb_alignment(tmp_path: Path) -> None:
    root = tmp_path / "mask"
    selected = np.asarray([0], dtype=np.int64)
    _write_mask_store(root, selected=selected)
    (root / "native_alignment_shard-000.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="RGB alignment records"):
        inspect_mask_store(
            root,
            expected_frames=8,
            expected_episodes=4,
            expected_selected_episodes=selected,
            require_native=True,
            min_two_view_fraction=0.0,
            mask_scan_frames=8,
        )


def test_cli_writes_machine_readable_training_ready_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = tmp_path / "dataset"
    mask = tmp_path / "mask"
    geometry = tmp_path / "geometry"
    output = tmp_path / "readiness.json"
    selected = np.asarray([0, 2], dtype=np.int64)
    _write_dataset(dataset)
    _write_mask_store(mask, selected=selected)
    _write_geometry_store(geometry, covered=selected)

    exit_code = main(
        [
            "--require",
            "training",
            "--dataset-root",
            str(dataset),
            "--training-mask-store",
            str(mask),
            "--geometry-store",
            str(geometry),
            "--pilot-mask-root",
            str(tmp_path / "missing-pilots"),
            "--robotwin-root",
            str(tmp_path / "missing-robotwin"),
            "--expected-dataset-frames",
            "8",
            "--expected-dataset-episodes",
            "4",
            "--expected-training-episodes",
            "2",
            "--task-count",
            "2",
            "--task-stride",
            "2",
            "--clean-episodes-per-task",
            "1",
            "--output-json",
            str(output),
        ]
    )
    capsys.readouterr()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert exit_code == 0
    assert report["format"] == "robotwin_target3d_readiness_v1"
    assert report["status"] == "ready"
    assert report["readiness"]["training"] is True
    assert report["requirements"]["observation_offsets"] == [0, 16]


def test_cli_fails_nonzero_but_still_writes_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "failed.json"
    exit_code = main(
        [
            "--require",
            "training",
            "--dataset-root",
            str(tmp_path / "missing-dataset"),
            "--training-mask-store",
            str(tmp_path / "missing-mask"),
            "--geometry-store",
            str(tmp_path / "missing-geometry"),
            "--robotwin-root",
            str(tmp_path / "missing-robotwin"),
            "--expected-dataset-frames",
            "8",
            "--expected-dataset-episodes",
            "4",
            "--expected-training-episodes",
            "2",
            "--task-count",
            "2",
            "--task-stride",
            "2",
            "--clean-episodes-per-task",
            "1",
            "--output-json",
            str(output),
        ]
    )
    capsys.readouterr()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert exit_code == 2
    assert report["status"] == "not_ready"
    assert report["readiness"]["training"] is False
    assert "training" in report["summary"]["failed_requested_gates"]
