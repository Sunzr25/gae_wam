from __future__ import annotations

import errno
import json
import os
from pathlib import Path

import numpy as np
import pytest

from scripts.geometry.package_pseudo_depth_geometry import (
    build_plan,
    package_sidecar,
    plan_report,
)


def _write_geometry(root: Path, *, frames: int = 8, cameras: int = 2) -> Path:
    root.mkdir()
    intrinsics = np.broadcast_to(
        np.eye(3, dtype=np.float32), (frames, cameras, 3, 3)
    ).copy()
    extrinsics = np.broadcast_to(
        np.eye(4, dtype=np.float32), (frames, cameras, 4, 4)
    ).copy()
    view_valid = np.ones((frames, cameras), dtype=np.bool_)
    starts = np.asarray([0], dtype=np.int64)
    ends = np.asarray([frames], dtype=np.int64)
    values = {
        "intrinsics": intrinsics,
        "world_to_camera": extrinsics,
        "view_valid": view_valid,
        "episode_starts": starts,
        "episode_ends": ends,
    }
    for name, value in values.items():
        np.save(root / f"{name}.npy", value)
    manifest = {
        "format": "target_geometry_v1",
        "status": "complete",
        "coordinate_convention": "opencv_x_right_y_down_z_forward",
        "extrinsic_convention": "world_to_camera",
        "num_frames": frames,
        "num_cameras": cameras,
        "camera_names": [f"camera_{index}" for index in range(cameras)],
        "observation_offsets": [0, 4],
        "image_sizes_hw": [[32, 32] for _ in range(cameras)],
        "files": {name: f"{name}.npy" for name in values},
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _write_pseudo(
    root: Path,
    *,
    frames: int = 8,
    cameras: int = 2,
    stride: int = 2,
    depth_dtype=np.float16,
    training_only: bool = True,
    online_depth: bool = False,
) -> Path:
    root.mkdir()
    depth = np.zeros((frames, cameras, 3, 5), dtype=depth_dtype)
    valid = np.zeros((frames, cameras), dtype=np.bool_)
    valid[::stride] = True
    depth[valid] = np.arange(1, int(valid.sum()) + 1, dtype=np.float32)[:, None, None]
    np.save(root / "pseudo_depth.npy", depth)
    np.save(root / "pseudo_depth_valid.npy", valid)
    manifest = {
        "format": "pseudo_depth_weak_prior_v1",
        "status": "complete",
        "training_only": training_only,
        "online_inference_depth": online_depth,
        "num_frames": frames,
        "num_cameras": cameras,
        "output_size_hw": [3, 5],
        "frame_stride": stride,
        "validity_policy": "only generated stride-selected frames are valid",
        "num_valid_frames": int(valid.all(axis=1).sum()),
        "files": {
            "pseudo_depth": "pseudo_depth.npy",
            "pseudo_depth_valid": "pseudo_depth_valid.npy",
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_hardlink_package_is_atomic_and_does_not_modify_sources(tmp_path: Path):
    geometry = _write_geometry(tmp_path / "geometry")
    pseudo = _write_pseudo(tmp_path / "pseudo")
    output = tmp_path / "packaged"
    source_manifests = {
        path: path.read_bytes()
        for path in (geometry / "manifest.json", pseudo / "manifest.json")
    }

    plan = build_plan(
        geometry,
        pseudo,
        output,
        expected_frame_stride=2,
        depth_sample_frames=3,
    )
    report = plan_report(plan, "hardlink")
    assert report["training_only"] is True
    assert report["valid_frames"] == 4
    result = package_sidecar(plan, link_mode="hardlink")

    assert result == output
    assert output.is_dir()
    assert not list(tmp_path.glob(".packaged.inprogress-*"))
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["format"] == "target_geometry_v1"
    assert manifest["pseudo_depth_training_only"] is True
    assert manifest["online_inference_depth"] is False
    assert manifest["packaging"]["link_mode"] == "hardlink"
    assert manifest["pseudo_depth_source"]["valid_coverage"] == pytest.approx(0.5)
    for name in ("intrinsics", "world_to_camera", "pseudo_depth"):
        source = plan.source_files[name]
        destination = output / manifest["files"][name]
        assert os.stat(source).st_ino == os.stat(destination).st_ino
    for path, content in source_manifests.items():
        assert path.read_bytes() == content


def test_copy_mode_creates_distinct_files(tmp_path: Path):
    geometry = _write_geometry(tmp_path / "geometry")
    pseudo = _write_pseudo(tmp_path / "pseudo")
    output = tmp_path / "packaged"
    plan = build_plan(geometry, pseudo, output)
    package_sidecar(plan, link_mode="copy")
    manifest = json.loads((output / "manifest.json").read_text())
    source = plan.source_files["pseudo_depth"]
    destination = output / manifest["files"]["pseudo_depth"]
    assert os.stat(source).st_ino != os.stat(destination).st_ino
    assert np.array_equal(np.load(source), np.load(destination))


def test_rejects_frame_camera_and_dtype_mismatches(tmp_path: Path):
    geometry = _write_geometry(tmp_path / "geometry")
    wrong_frames = _write_pseudo(tmp_path / "wrong_frames", frames=10)
    with pytest.raises(ValueError, match="num_frames does not match"):
        build_plan(geometry, wrong_frames, tmp_path / "out_frames")

    wrong_dtype = _write_pseudo(
        tmp_path / "wrong_dtype", depth_dtype=np.float32
    )
    with pytest.raises(ValueError, match="must be float16"):
        build_plan(geometry, wrong_dtype, tmp_path / "out_dtype")


def test_rejects_non_training_or_online_depth(tmp_path: Path):
    geometry = _write_geometry(tmp_path / "geometry")
    pseudo = _write_pseudo(
        tmp_path / "pseudo", training_only=False, online_depth=True
    )
    with pytest.raises(ValueError, match="training_only=true"):
        build_plan(geometry, pseudo, tmp_path / "output")


def test_rejects_partial_or_incorrect_valid_coverage(tmp_path: Path):
    geometry = _write_geometry(tmp_path / "geometry")
    pseudo = _write_pseudo(tmp_path / "pseudo")
    valid = np.load(pseudo / "pseudo_depth_valid.npy")
    valid[0, 1] = False
    np.save(pseudo / "pseudo_depth_valid.npy", valid)
    with pytest.raises(ValueError, match="partially valid"):
        build_plan(geometry, pseudo, tmp_path / "partial")

    pseudo2 = _write_pseudo(tmp_path / "pseudo2")
    valid2 = np.load(pseudo2 / "pseudo_depth_valid.npy")
    valid2[1] = True
    np.save(pseudo2 / "pseudo_depth_valid.npy", valid2)
    manifest = json.loads((pseudo2 / "manifest.json").read_text())
    manifest["num_valid_frames"] = int(valid2.all(axis=1).sum())
    (pseudo2 / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="violates exact stride"):
        build_plan(geometry, pseudo2, tmp_path / "wrong_stride")


def test_hardlink_failure_is_explicit_and_cleans_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    geometry = _write_geometry(tmp_path / "geometry")
    pseudo = _write_pseudo(tmp_path / "pseudo")
    output = tmp_path / "packaged"
    plan = build_plan(geometry, pseudo, output)

    def fail_link(*args, **kwargs):
        raise OSError(errno.EXDEV, "cross-device link")

    monkeypatch.setattr(os, "link", fail_link)
    with pytest.raises(OSError, match="--link-mode copy"):
        package_sidecar(plan, link_mode="hardlink")
    assert not output.exists()
    assert not list(tmp_path.glob(".packaged.inprogress-*"))


def test_refuses_existing_or_in_place_output(tmp_path: Path):
    geometry = _write_geometry(tmp_path / "geometry")
    pseudo = _write_pseudo(tmp_path / "pseudo")
    with pytest.raises(ValueError, match="must differ"):
        build_plan(geometry, pseudo, geometry)
    output = tmp_path / "existing"
    output.mkdir()
    with pytest.raises(FileExistsError, match="overwrite"):
        build_plan(geometry, pseudo, output)
