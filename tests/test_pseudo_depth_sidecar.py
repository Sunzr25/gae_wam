from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.geometry.generate_pseudo_depth_sidecar import (
    DEFAULT_CAMERA_KEYS,
    GenerationConfig,
    generate_shard,
    generation_report,
    merge_shards,
    orient_depth_prediction,
    plan_lerobot_source,
    plan_npy_source,
    shard_indices,
    validate_local_model_path,
)


def test_relative_inverse_depth_is_oriented_like_camera_z():
    inverse_depth = np.asarray([[[[4.0, 2.0, 1.0]]]], dtype=np.float32)
    oriented = orient_depth_prediction(
        inverse_depth, depth_estimation_type="relative"
    )
    assert oriented.tolist() == [[[[-4.0, -2.0, -1.0]]]]
    assert oriented[0, 0, 0, 0] < oriented[0, 0, 0, 2]


def test_metric_depth_keeps_its_direction():
    depth = np.asarray([[[[0.5, 2.0]]]], dtype=np.float32)
    oriented = orient_depth_prediction(depth, depth_estimation_type="metric")
    assert np.array_equal(oriented, depth)


def _write_rgb(path: Path, num_frames: int = 10) -> None:
    rgb = np.zeros((num_frames, 2, 6, 8, 3), dtype=np.uint8)
    for index in range(num_frames):
        rgb[index] = index
    np.save(path, rgb)


def _predict_mean(images: np.ndarray, output_size: tuple[int, int]) -> np.ndarray:
    values = images.astype(np.float32).mean(axis=(-3, -2, -1))
    return np.broadcast_to(
        values[:, :, None, None],
        (len(images), images.shape[1], *output_size),
    ).copy()


def _config(output: Path, *, shard: int = 0, num_shards: int = 1) -> GenerationConfig:
    return GenerationConfig(
        output_dir=output,
        height=4,
        width=5,
        frame_stride=2,
        num_shards=num_shards,
        shard_index=shard,
        batch_frames=2,
    )


def _write_lerobot_fixture(root: Path) -> None:
    features = {
        key: {"dtype": "video", "shape": [6, 8, 3]}
        for key in DEFAULT_CAMERA_KEYS
    }
    info = {
        "total_episodes": 2,
        "total_frames": 7,
        "chunks_size": 1000,
        "video_path": (
            "videos/chunk-{episode_chunk:03d}/{video_key}/"
            "episode_{episode_index:06d}.mp4"
        ),
        "features": features,
    }
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (root / "meta" / "episodes.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"episode_index": 0, "length": 3}),
                json.dumps({"episode_index": 1, "length": 4}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    for episode in range(2):
        for camera in DEFAULT_CAMERA_KEYS:
            path = (
                root
                / "videos"
                / "chunk-000"
                / camera
                / f"episode_{episode:06d}.mp4"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()


def test_stride_sharding_covers_every_selected_frame_once():
    shards = [shard_indices(21, 3, index, 4) for index in range(3)]
    assert sorted(value for shard in shards for value in shard) == [0, 4, 8, 12, 16, 20]
    assert all(set(shards[left]).isdisjoint(shards[right]) for left in range(3) for right in range(left))


def test_lerobot_dry_plan_streams_episodes_without_materializing_rgb(tmp_path: Path):
    dataset = tmp_path / "dataset"
    _write_lerobot_fixture(dataset)
    plan = plan_lerobot_source(
        [dataset],
        frame_stride=2,
        num_shards=1,
        shard_index=0,
    )
    assert plan.num_frames == 7
    assert plan.num_cameras == 2
    assert plan.selected_indices.tolist() == [0, 2, 4, 6]
    report = generation_report(plan, _config(tmp_path / "output"))
    assert report["selected_rgb_images_this_shard"] == 8
    assert report["online_inference_depth"] is False


def test_missing_model_fails_before_any_download_or_output(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="will not download"):
        validate_local_model_path(tmp_path / "missing-depth-model")


def test_resume_recomputes_only_uncommitted_batch_then_atomically_publishes(tmp_path: Path):
    rgb_path = tmp_path / "rgb.npy"
    _write_rgb(rgb_path, num_frames=9)
    plan = plan_npy_source(
        rgb_path,
        frame_stride=2,
        num_shards=1,
        shard_index=0,
    )
    config = _config(tmp_path / "depth")
    calls = 0

    def fail_after_first(images: np.ndarray, output_size: tuple[int, int]) -> np.ndarray:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("synthetic interruption")
        return _predict_mean(images, output_size)

    with pytest.raises(RuntimeError, match="synthetic interruption"):
        generate_shard(plan, config, predict_depth=fail_after_first)
    work = config.output_dir / ".shard-0000.inprogress"
    assert work.is_dir()
    progress = json.loads((work / "progress.json").read_text())
    assert progress["next_position"] == 2

    final = generate_shard(plan, config, predict_depth=_predict_mean)
    assert final == config.output_dir / "shard-0000"
    assert final.is_dir()
    assert not work.exists()
    manifest = json.loads((final / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    depth = np.load(final / "pseudo_depth.npy")
    assert depth[:, 0, 0, 0].tolist() == pytest.approx([0, 2, 4, 6, 8])
    assert bool(np.load(final / "pseudo_depth_valid.npy").all())


def test_merge_marks_only_every_four_style_selected_frames_valid(tmp_path: Path):
    rgb_path = tmp_path / "rgb.npy"
    _write_rgb(rgb_path, num_frames=10)
    output = tmp_path / "depth"
    for shard in range(2):
        plan = plan_npy_source(
            rgb_path,
            frame_stride=2,
            num_shards=2,
            shard_index=shard,
        )
        generate_shard(
            plan,
            _config(output, shard=shard, num_shards=2),
            predict_depth=_predict_mean,
        )
    merged = merge_shards(output)
    valid = np.load(merged / "pseudo_depth_valid.npy")
    assert valid[:, 0].tolist() == [
        True,
        False,
        True,
        False,
        True,
        False,
        True,
        False,
        True,
        False,
    ]
    depth = np.load(merged / "pseudo_depth.npy")
    assert np.all(depth[~valid] == 0)
    manifest = json.loads((merged / "manifest.json").read_text())
    assert manifest["training_only"] is True
    assert manifest["online_inference_depth"] is False
