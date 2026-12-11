#!/usr/bin/env python3
"""Stream training-only weak pseudo-depth from LIBERO RGB."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import zip_longest
import json
import os
from pathlib import Path
import shutil
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np


SHARD_FORMAT = "pseudo_depth_shard_v2"
MERGED_FORMAT = "pseudo_depth_weak_prior_v1"
DEFAULT_CAMERA_KEYS = (
    "observation.images.image",
    "observation.images.wrist_image",
)


@dataclass(frozen=True)
class Episode:
    dataset_order: int
    episode_index: int
    global_start: int
    global_end: int
    video_paths: tuple[Path, ...]

    @property
    def length(self) -> int:
        return self.global_end - self.global_start


@dataclass(frozen=True)
class SourcePlan:
    kind: str
    num_frames: int
    num_cameras: int
    image_sizes_hw: tuple[tuple[int, int], ...]
    source_id: str
    selected_indices: np.ndarray
    rgb_npy: Path | None = None
    episodes: tuple[Episode, ...] = ()


@dataclass(frozen=True)
class GenerationConfig:
    output_dir: Path
    height: int
    width: int
    frame_stride: int
    num_shards: int
    shard_index: int
    batch_frames: int


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON file does not exist: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSONL file does not exist: {path}")
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON at {path}:{line_number}: {error}") from error
        if not isinstance(record, dict):
            raise ValueError(f"Expected a JSON object at {path}:{line_number}.")
        records.append(record)
    return records


def shard_indices(
    num_frames: int, num_shards: int, shard_index: int, stride: int
) -> list[int]:
    """Shard the *selected-frame ordinal*, avoiding the stride/modulo gcd bug."""

    if num_frames <= 0:
        raise ValueError("num_frames must be positive.")
    if num_shards <= 0 or not 0 <= shard_index < num_shards or stride <= 0:
        raise ValueError("Require num_shards>0, 0<=shard_index<num_shards and stride>0.")
    selected = range(0, num_frames, stride)
    return [
        frame_index
        for ordinal, frame_index in enumerate(selected)
        if ordinal % num_shards == shard_index
    ]


def validate_local_model_path(model_path: str | Path) -> Path:
    """Fail before source decoding or output creation when weights are absent."""

    root = Path(model_path)
    if not root.is_dir():
        raise FileNotFoundError(
            f"Local depth model directory does not exist: {root}. "
            "This script will not download weights. Use the no-pseudo smoke path."
        )
    missing = [
        name
        for name in ("config.json", "preprocessor_config.json")
        if not (root / name).is_file()
    ]
    weight_candidates = (
        list(root.glob("*.safetensors"))
        + list(root.glob("*.bin"))
        + list(root.glob("*.safetensors.index.json"))
        + list(root.glob("*.bin.index.json"))
    )
    if missing or not weight_candidates:
        details = []
        if missing:
            details.append(f"missing {missing}")
        if not weight_candidates:
            details.append("no *.safetensors/*.bin weights or index")
        raise FileNotFoundError(
            f"Local depth model is incomplete at {root}: {', '.join(details)}. "
            "No network fallback is allowed; use the no-pseudo smoke path."
        )
    return root.resolve()


def _format_video_path(
    dataset_root: Path,
    template: str,
    *,
    episode_index: int,
    chunks_size: int,
    video_key: str,
) -> Path:
    values = {
        "episode_index": episode_index,
        "episode_chunk": episode_index // chunks_size,
        "chunk_index": episode_index // chunks_size,
        "video_key": video_key,
    }
    try:
        relative = template.format(**values)
    except KeyError as error:
        raise ValueError(
            f"Unsupported placeholder {error} in video_path template {template!r}."
        ) from error
    return dataset_root / relative


def plan_lerobot_source(
    dataset_roots: Sequence[str | Path],
    *,
    camera_keys: Sequence[str] = DEFAULT_CAMERA_KEYS,
    frame_stride: int = 4,
    num_shards: int = 1,
    shard_index: int = 0,
    max_selected_frames: int | None = None,
    require_videos: bool = True,
) -> SourcePlan:
    """Validate LIBERO metadata and build a streaming per-episode schedule."""

    if len(camera_keys) != 2 or len(set(camera_keys)) != 2:
        raise ValueError("Exactly two unique LIBERO camera keys are required.")
    if frame_stride <= 0 or num_shards <= 0 or not 0 <= shard_index < num_shards:
        raise ValueError("Invalid frame stride or shard selection.")
    roots = [Path(root).resolve() for root in dataset_roots]
    if not roots:
        raise ValueError("At least one --dataset-root is required.")

    episodes: list[Episode] = []
    global_cursor = 0
    source_sizes: tuple[tuple[int, int], ...] | None = None
    source_parts: list[str] = []
    global_episode_ordinal = 0
    selected: list[int] = []
    for dataset_order, root in enumerate(roots):
        info = _read_json(root / "meta" / "info.json")
        records = sorted(
            _read_jsonl(root / "meta" / "episodes.jsonl"),
            key=lambda record: int(record["episode_index"]),
        )
        if len(records) != int(info.get("total_episodes", -1)):
            raise ValueError(
                f"{root} episode metadata count {len(records)} does not match "
                f"total_episodes={info.get('total_episodes')}."
            )
        features = info.get("features")
        if not isinstance(features, dict):
            raise ValueError(f"{root}/meta/info.json is missing features.")
        sizes: list[tuple[int, int]] = []
        for key in camera_keys:
            feature = features.get(key)
            shape = None if not isinstance(feature, dict) else feature.get("shape")
            if not (
                isinstance(shape, list)
                and len(shape) == 3
                and shape[2] == 3
                and all(isinstance(value, int) and value > 0 for value in shape)
            ):
                raise ValueError(f"{root} camera {key!r} must be RGB [H,W,3], got {shape}.")
            sizes.append((shape[0], shape[1]))
        current_sizes = tuple(sizes)
        if source_sizes is None:
            source_sizes = current_sizes
        elif current_sizes != source_sizes:
            raise ValueError(
                f"All dataset camera sizes must match: {current_sizes} != {source_sizes}."
            )
        video_template = info.get("video_path")
        chunks_size = int(info.get("chunks_size", 1000))
        if not isinstance(video_template, str):
            raise ValueError(f"{root}/meta/info.json is missing video_path.")
        dataset_frames = 0
        for expected_episode_index, record in enumerate(records):
            episode_index = int(record.get("episode_index", -1))
            length = int(record.get("length", -1))
            if episode_index != expected_episode_index or length <= 0:
                raise ValueError(
                    f"{root} episodes must be ordered, contiguous, and have positive length."
                )
            video_paths = tuple(
                _format_video_path(
                    root,
                    video_template,
                    episode_index=episode_index,
                    chunks_size=chunks_size,
                    video_key=key,
                )
                for key in camera_keys
            )
            if require_videos:
                missing = [str(path) for path in video_paths if not path.is_file()]
                if missing:
                    raise FileNotFoundError(
                        f"Episode {episode_index} is missing RGB videos: {missing}"
                    )
            start = global_cursor
            end = start + length
            if global_episode_ordinal % num_shards == shard_index:
                first = start + (-start % frame_stride)
                episode_indices = list(range(first, end, frame_stride))
                if max_selected_frames is not None:
                    remaining = max(0, max_selected_frames - len(selected))
                    episode_indices = episode_indices[:remaining]
                if episode_indices:
                    episodes.append(
                        Episode(
                            dataset_order=dataset_order,
                            episode_index=episode_index,
                            global_start=start,
                            global_end=end,
                            video_paths=video_paths,
                        )
                    )
                    selected.extend(episode_indices)
            global_cursor = end
            dataset_frames += length
            global_episode_ordinal += 1
            if max_selected_frames is not None and len(selected) >= max_selected_frames:

                pass
        if dataset_frames != int(info.get("total_frames", -1)):
            raise ValueError(
                f"{root} summed episode frames {dataset_frames} do not match "
                f"total_frames={info.get('total_frames')}."
            )
        source_parts.append(
            f"{root}:{info.get('total_frames')}:{info.get('total_episodes')}"
        )

    if source_sizes is None:
        raise ValueError("No RGB source was found.")
    if max_selected_frames is not None:
        if max_selected_frames <= 0:
            raise ValueError("max_selected_frames must be positive.")
        selected = selected[:max_selected_frames]
        selected_set = set(selected)
        episodes = [
            episode
            for episode in episodes
            if any(
                index in selected_set
                for index in range(
                    episode.global_start + (-episode.global_start % frame_stride),
                    episode.global_end,
                    frame_stride,
                )
            )
        ]
    return SourcePlan(
        kind="lerobot_videos",
        num_frames=global_cursor,
        num_cameras=len(camera_keys),
        image_sizes_hw=source_sizes,
        source_id="|".join(source_parts),
        selected_indices=np.asarray(selected, dtype=np.int64),
        episodes=tuple(episodes),
    )


def plan_npy_source(
    rgb_npy: str | Path,
    *,
    frame_stride: int,
    num_shards: int,
    shard_index: int,
    max_selected_frames: int | None = None,
) -> SourcePlan:
    path = Path(rgb_npy).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"RGB NPY does not exist: {path}")
    rgb = np.load(path, mmap_mode="r", allow_pickle=False)
    if rgb.ndim != 5 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"--rgb-npy must be uint8 [F,C,H,W,3], got {rgb.dtype} {rgb.shape}.")
    indices = shard_indices(len(rgb), num_shards, shard_index, frame_stride)
    if max_selected_frames is not None:
        if max_selected_frames <= 0:
            raise ValueError("max_selected_frames must be positive.")
        indices = indices[:max_selected_frames]
    return SourcePlan(
        kind="rgb_npy",
        num_frames=len(rgb),
        num_cameras=int(rgb.shape[1]),
        image_sizes_hw=tuple(
            (int(rgb.shape[2]), int(rgb.shape[3])) for _ in range(rgb.shape[1])
        ),
        source_id=f"{path}:{path.stat().st_size}:{path.stat().st_mtime_ns}",
        selected_indices=np.asarray(indices, dtype=np.int64),
        rgb_npy=path,
    )


def generation_report(plan: SourcePlan, config: GenerationConfig) -> dict[str, Any]:
    selected = len(plan.selected_indices)
    dense_bytes = (
        plan.num_frames
        * plan.num_cameras
        * config.height
        * config.width
        * np.dtype(np.float16).itemsize
    )
    sparse_bytes = (
        selected
        * plan.num_cameras
        * config.height
        * config.width
        * np.dtype(np.float16).itemsize
    )
    return {
        "mode": "dry_run",
        "training_only": True,
        "online_inference_depth": False,
        "source_kind": plan.kind,
        "num_frames": plan.num_frames,
        "num_cameras": plan.num_cameras,
        "frame_stride": config.frame_stride,
        "num_shards": config.num_shards,
        "shard_index": config.shard_index,
        "selected_frames_this_shard": selected,
        "selected_rgb_images_this_shard": selected * plan.num_cameras,
        "output_size_hw": [config.height, config.width],
        "sparse_shard_bytes_estimate": sparse_bytes,
        "dense_merged_bytes_estimate": dense_bytes,
        "output_dir": str(config.output_dir),
    }


def iter_npy_frames(plan: SourcePlan) -> Iterator[tuple[int, np.ndarray]]:
    if plan.rgb_npy is None:
        raise ValueError("NPY plan does not contain rgb_npy.")
    rgb = np.load(plan.rgb_npy, mmap_mode="r", allow_pickle=False)
    for frame_index in plan.selected_indices.tolist():
        yield frame_index, np.asarray(rgb[frame_index])


def _decode_episode_frames(
    episode: Episode, selected_global_indices: set[int]
) -> Iterator[tuple[int, np.ndarray]]:
    try:
        import av
    except ImportError as error:
        raise RuntimeError(
            "PyAV is required for LeRobot video streaming. Use the project training "
            "environment; do not materialize a giant RGB NPY."
        ) from error
    containers = [av.open(str(path)) for path in episode.video_paths]
    try:
        decoders = [container.decode(video=0) for container in containers]
        decoded = 0
        for local_index, frames in enumerate(zip_longest(*decoders, fillvalue=None)):
            if any(frame is None for frame in frames):
                raise ValueError(
                    f"Camera video lengths differ in episode {episode.episode_index}: "
                    f"{episode.video_paths}"
                )
            decoded += 1
            global_index = episode.global_start + local_index
            if global_index in selected_global_indices:
                images = np.stack(
                    [frame.to_ndarray(format="rgb24") for frame in frames], axis=0
                ).astype(np.uint8, copy=False)
                yield global_index, images
        if decoded != episode.length:
            raise ValueError(
                f"Decoded {decoded} frames for episode {episode.episode_index}, "
                f"metadata requires {episode.length}."
            )
    finally:
        for container in containers:
            container.close()


def iter_lerobot_frames(plan: SourcePlan) -> Iterator[tuple[int, np.ndarray]]:
    selected = set(plan.selected_indices.tolist())
    yielded = 0
    for episode in plan.episodes:
        for item in _decode_episode_frames(episode, selected):
            yielded += 1
            yield item
    if yielded != len(selected):
        raise ValueError(f"Decoded {yielded} selected frames, expected {len(selected)}.")


def _batch_frames(
    frame_iterator: Iterable[tuple[int, np.ndarray]], batch_frames: int
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    if batch_frames <= 0:
        raise ValueError("batch_frames must be positive.")
    indices: list[int] = []
    images: list[np.ndarray] = []
    for frame_index, frame_images in frame_iterator:
        indices.append(frame_index)
        images.append(frame_images)
        if len(indices) == batch_frames:
            yield np.asarray(indices, dtype=np.int64), np.stack(images)
            indices, images = [], []
    if indices:
        yield np.asarray(indices, dtype=np.int64), np.stack(images)


def _shard_paths(config: GenerationConfig) -> tuple[Path, Path]:
    name = f"shard-{config.shard_index:04d}"
    return config.output_dir / f".{name}.inprogress", config.output_dir / name


def _shard_metadata(
    plan: SourcePlan, config: GenerationConfig, *, status: str
) -> dict[str, Any]:
    return {
        "format": SHARD_FORMAT,
        "status": status,
        "training_only": True,
        "online_inference_depth": False,
        "source_kind": plan.kind,
        "source_id": plan.source_id,
        "num_frames": plan.num_frames,
        "num_cameras": plan.num_cameras,
        "image_sizes_hw": [list(value) for value in plan.image_sizes_hw],
        "output_size_hw": [config.height, config.width],
        "frame_stride": config.frame_stride,
        "num_shards": config.num_shards,
        "shard_index": config.shard_index,
        "num_selected_frames": len(plan.selected_indices),
        "files": {
            "frame_indices": "frame_indices.npy",
            "pseudo_depth": "pseudo_depth.npy",
            "pseudo_depth_valid": "pseudo_depth_valid.npy",
        },
    }


def _validate_resume(
    work_dir: Path, plan: SourcePlan, config: GenerationConfig
) -> int:
    manifest = _read_json(work_dir / "manifest.json")
    expected = _shard_metadata(plan, config, status="in_progress")
    for key in (
        "format",
        "status",
        "source_kind",
        "source_id",
        "num_frames",
        "num_cameras",
        "output_size_hw",
        "frame_stride",
        "num_shards",
        "shard_index",
        "num_selected_frames",
    ):
        if manifest.get(key) != expected[key]:
            raise ValueError(
                f"Resume metadata mismatch for {key}: "
                f"{manifest.get(key)!r} != {expected[key]!r}."
            )
    stored_indices = np.load(work_dir / "frame_indices.npy", mmap_mode="r")
    if stored_indices.dtype != np.int64 or not np.array_equal(
        stored_indices, plan.selected_indices
    ):
        raise ValueError("Resume frame_indices do not match the current schedule.")
    depth = np.load(work_dir / "pseudo_depth.npy", mmap_mode="r")
    valid = np.load(work_dir / "pseudo_depth_valid.npy", mmap_mode="r")
    expected_depth = (
        len(plan.selected_indices),
        plan.num_cameras,
        config.height,
        config.width,
    )
    if depth.shape != expected_depth or depth.dtype != np.float16:
        raise ValueError(
            f"Resume pseudo_depth must be float16 {expected_depth}, "
            f"got {depth.dtype} {depth.shape}."
        )
    if valid.shape != expected_depth[:2] or valid.dtype != np.bool_:
        raise ValueError(
            f"Resume pseudo_depth_valid must be bool {expected_depth[:2]}, "
            f"got {valid.dtype} {valid.shape}."
        )
    progress = _read_json(work_dir / "progress.json")
    next_position = int(progress.get("next_position", -1))
    if not 0 <= next_position <= len(plan.selected_indices):
        raise ValueError(f"Invalid resume next_position={next_position}.")
    return next_position


def generate_shard(
    plan: SourcePlan,
    config: GenerationConfig,
    *,
    predict_depth: Callable[[np.ndarray, tuple[int, int]], np.ndarray],
    frame_iterator: Iterable[tuple[int, np.ndarray]] | None = None,
) -> Path:
    """Generate or resume one shard, publishing it atomically when complete."""

    if len(plan.selected_indices) == 0:
        raise ValueError("This shard selected no frames.")
    if config.height <= 0 or config.width <= 0:
        raise ValueError("Output height and width must be positive.")
    work_dir, final_dir = _shard_paths(config)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    if final_dir.exists():
        manifest = _read_json(final_dir / "manifest.json")
        if manifest.get("format") == SHARD_FORMAT and manifest.get("status") == "complete":
            return final_dir
        raise FileExistsError(f"Existing final shard is not valid: {final_dir}")
    if work_dir.exists():
        next_position = _validate_resume(work_dir, plan, config)
    else:
        work_dir.mkdir()
        np.save(work_dir / "frame_indices.npy", plan.selected_indices)
        depth = np.lib.format.open_memmap(
            work_dir / "pseudo_depth.npy",
            mode="w+",
            dtype=np.float16,
            shape=(
                len(plan.selected_indices),
                plan.num_cameras,
                config.height,
                config.width,
            ),
        )
        valid = np.lib.format.open_memmap(
            work_dir / "pseudo_depth_valid.npy",
            mode="w+",
            dtype=np.bool_,
            shape=(len(plan.selected_indices), plan.num_cameras),
        )
        valid[:] = False
        depth.flush()
        valid.flush()
        del depth, valid
        _atomic_write_json(
            work_dir / "manifest.json",
            _shard_metadata(plan, config, status="in_progress"),
        )
        _atomic_write_json(
            work_dir / "progress.json",
            {"format": SHARD_FORMAT, "next_position": 0},
        )
        next_position = 0

    if next_position == len(plan.selected_indices):
        _atomic_write_json(
            work_dir / "manifest.json",
            _shard_metadata(plan, config, status="complete"),
        )
        os.replace(work_dir, final_dir)
        return final_dir

    expected_remaining = set(plan.selected_indices[next_position:].tolist())
    if frame_iterator is None:
        frame_iterator = (
            iter_npy_frames(plan)
            if plan.kind == "rgb_npy"
            else iter_lerobot_frames(plan)
        )
    remaining_iterator = (
        (index, images)
        for index, images in frame_iterator
        if int(index) in expected_remaining
    )
    depth_store = np.lib.format.open_memmap(
        work_dir / "pseudo_depth.npy", mode="r+"
    )
    valid_store = np.lib.format.open_memmap(
        work_dir / "pseudo_depth_valid.npy", mode="r+"
    )
    position = next_position
    try:
        for indices, images in _batch_frames(remaining_iterator, config.batch_frames):
            expected = plan.selected_indices[position : position + len(indices)]
            if not np.array_equal(indices, expected):
                raise ValueError(
                    f"Frame stream is out of order at output position {position}: "
                    f"{indices.tolist()} != {expected.tolist()}."
                )
            prediction = np.asarray(
                predict_depth(images, (config.height, config.width)), dtype=np.float32
            )
            expected_shape = (
                len(indices),
                plan.num_cameras,
                config.height,
                config.width,
            )
            if prediction.shape != expected_shape:
                raise ValueError(
                    f"Depth predictor returned {prediction.shape}, expected {expected_shape}."
                )
            if not np.isfinite(prediction).all():
                raise ValueError("Depth predictor returned NaN or infinity.")
            depth_store[position : position + len(indices)] = prediction.astype(np.float16)
            valid_store[position : position + len(indices)] = True
            depth_store.flush()
            valid_store.flush()
            position += len(indices)
            _atomic_write_json(
                work_dir / "progress.json",
                {"format": SHARD_FORMAT, "next_position": position},
            )
    finally:
        del depth_store, valid_store
    if position != len(plan.selected_indices):
        raise ValueError(
            f"Frame stream ended after {position} outputs; "
            f"expected {len(plan.selected_indices)}."
        )
    _atomic_write_json(
        work_dir / "manifest.json",
        _shard_metadata(plan, config, status="complete"),
    )
    os.replace(work_dir, final_dir)
    return final_dir


def merge_shards(output_dir: str | Path, *, merged_name: str = "merged") -> Path:
    """Merge complete sparse shards into dense training-only depth arrays."""

    root = Path(output_dir)
    final_dir = root / merged_name
    work_dir = root / f".{merged_name}.inprogress"
    if final_dir.exists():
        manifest = _read_json(final_dir / "manifest.json")
        if manifest.get("format") == MERGED_FORMAT and manifest.get("status") == "complete":
            return final_dir
        raise FileExistsError(f"Existing merged output is invalid: {final_dir}")
    if work_dir.exists():
        raise FileExistsError(
            f"Incomplete merge exists at {work_dir}; remove only after auditing it."
        )
    shard_dirs = sorted(path for path in root.glob("shard-*") if path.is_dir())
    if not shard_dirs:
        raise FileNotFoundError(f"No completed shard-* directories found in {root}.")
    manifests = [_read_json(path / "manifest.json") for path in shard_dirs]
    first = manifests[0]
    for path, manifest in zip(shard_dirs, manifests):
        if manifest.get("format") != SHARD_FORMAT or manifest.get("status") != "complete":
            raise ValueError(f"Shard is not complete: {path}")
        for key in (
            "source_id",
            "num_frames",
            "num_cameras",
            "output_size_hw",
            "frame_stride",
            "num_shards",
        ):
            if manifest.get(key) != first.get(key):
                raise ValueError(f"Shard metadata mismatch for {key}: {path}")
    expected_num_shards = int(first["num_shards"])
    observed_indices = sorted(int(manifest["shard_index"]) for manifest in manifests)
    if observed_indices != list(range(expected_num_shards)):
        raise ValueError(
            f"Expected completed shard indices 0..{expected_num_shards - 1}, "
            f"got {observed_indices}."
        )

    all_indices = [
        np.load(path / manifest["files"]["frame_indices"], allow_pickle=False)
        for path, manifest in zip(shard_dirs, manifests)
    ]
    concatenated = np.concatenate(all_indices)
    sorted_indices = np.sort(concatenated)
    expected_indices = np.arange(
        0, int(first["num_frames"]), int(first["frame_stride"]), dtype=np.int64
    )
    if not np.array_equal(sorted_indices, expected_indices):
        raise ValueError(
            "Completed shards do not cover every expected stride-selected frame exactly once."
        )

    num_frames = int(first["num_frames"])
    num_cameras = int(first["num_cameras"])
    height, width = (int(value) for value in first["output_size_hw"])
    work_dir.mkdir()
    try:
        depth = np.lib.format.open_memmap(
            work_dir / "pseudo_depth.npy",
            mode="w+",
            dtype=np.float16,
            shape=(num_frames, num_cameras, height, width),
        )
        valid = np.lib.format.open_memmap(
            work_dir / "pseudo_depth_valid.npy",
            mode="w+",
            dtype=np.bool_,
            shape=(num_frames, num_cameras),
        )
        depth[:] = 0
        valid[:] = False
        for path, manifest, indices in zip(shard_dirs, manifests, all_indices):
            shard_depth = np.load(
                path / manifest["files"]["pseudo_depth"], mmap_mode="r"
            )
            shard_valid = np.load(
                path / manifest["files"]["pseudo_depth_valid"], mmap_mode="r"
            )
            if shard_depth.shape != (
                len(indices),
                num_cameras,
                height,
                width,
            ):
                raise ValueError(f"Invalid pseudo_depth shape in {path}.")
            if not bool(np.asarray(shard_valid).all()):
                raise ValueError(f"Completed shard contains invalid predictions: {path}")
            depth[indices] = shard_depth
            valid[indices] = shard_valid
        depth.flush()
        valid.flush()
        del depth, valid
        merged_manifest = {
            "format": MERGED_FORMAT,
            "status": "complete",
            "training_only": True,
            "online_inference_depth": False,
            "num_frames": num_frames,
            "num_cameras": num_cameras,
            "output_size_hw": [height, width],
            "frame_stride": int(first["frame_stride"]),
            "validity_policy": "only generated stride-selected frames are valid",
            "num_valid_frames": len(expected_indices),
            "files": {
                "pseudo_depth": "pseudo_depth.npy",
                "pseudo_depth_valid": "pseudo_depth_valid.npy",
            },
        }
        _atomic_write_json(work_dir / "manifest.json", merged_manifest)
        os.replace(work_dir, final_dir)
    except Exception:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise
    return final_dir


def _load_hf_predictor(
    model_path: Path, device: str
) -> Callable[[np.ndarray, tuple[int, int]], np.ndarray]:
    try:
        import torch
        import torch.nn.functional as torch_f
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    except ImportError as error:
        raise RuntimeError(
            "Generation requires torch and transformers in the project environment."
        ) from error
    processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForDepthEstimation.from_pretrained(
        model_path, local_files_only=True
    ).to(device).eval()
    depth_estimation_type = str(
        getattr(model.config, "depth_estimation_type", "relative")
    )
    if depth_estimation_type not in {"relative", "metric"}:
        raise ValueError(
            "Depth model must declare depth_estimation_type as relative or metric, "
            f"got {depth_estimation_type!r}."
        )

    def predict(images: np.ndarray, output_size: tuple[int, int]) -> np.ndarray:
        batch, cameras = images.shape[:2]
        flattened = images.reshape(batch * cameras, *images.shape[2:])
        inputs = processor(images=list(flattened), return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        with torch.inference_mode():
            prediction = model(pixel_values=pixel_values).predicted_depth[:, None]
            prediction = torch_f.interpolate(
                prediction,
                size=output_size,
                mode="bilinear",
                align_corners=False,
            )[:, 0]
        prediction = (
            prediction.float()
            .cpu()
            .numpy()
            .reshape(batch, cameras, *output_size)
        )
        return orient_depth_prediction(
            prediction, depth_estimation_type=depth_estimation_type
        )

    return predict


def orient_depth_prediction(
    prediction: np.ndarray, *, depth_estimation_type: str
) -> np.ndarray:
    """Return a score whose numeric direction matches camera-z depth."""

    prediction = np.asarray(prediction, dtype=np.float32)
    if not np.isfinite(prediction).all():
        raise ValueError("Depth predictor returned NaN or infinity.")
    if depth_estimation_type == "relative":
        return -prediction
    if depth_estimation_type == "metric":
        return prediction
    raise ValueError(
        "depth_estimation_type must be 'relative' or 'metric', "
        f"got {depth_estimation_type!r}."
    )


def _build_generate_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("generate", help="Dry-run or generate one shard.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--rgb-npy", type=Path, help="Small/test uint8 [F,C,H,W,3].")
    source.add_argument(
        "--dataset-root",
        type=Path,
        nargs="+",
        help="Ordered LIBERO LeRobot roots; videos are decoded episode by episode.",
    )
    parser.add_argument("--camera-keys", nargs=2, default=list(DEFAULT_CAMERA_KEYS))
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--height", type=int, default=112)
    parser.add_argument("--width", type=int, default=112)
    parser.add_argument("--frame-stride", type=int, default=4)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--batch-frames", type=int, default=4)
    parser.add_argument("--max-selected-frames", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    _build_generate_parser(subparsers)
    merge_parser = subparsers.add_parser(
        "merge", help="Atomically merge all complete sparse shards."
    )
    merge_parser.add_argument("--output-dir", type=Path, required=True)
    merge_parser.add_argument("--merged-name", default="merged")
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.command == "merge":
        try:
            output = merge_shards(args.output_dir, merged_name=args.merged_name)
        except (FileNotFoundError, FileExistsError, ValueError) as error:
            raise SystemExit(f"[pseudo-depth:error] {error}") from error
        print(f"Wrote training-only merged pseudo-depth to {output}")
        return 0


    try:
        model_path = validate_local_model_path(args.model_path)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"[pseudo-depth:error] {error}") from error
    config = GenerationConfig(
        output_dir=args.output_dir.resolve(),
        height=args.height,
        width=args.width,
        frame_stride=args.frame_stride,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        batch_frames=args.batch_frames,
    )
    try:
        if args.rgb_npy is not None:
            plan = plan_npy_source(
                args.rgb_npy,
                frame_stride=args.frame_stride,
                num_shards=args.num_shards,
                shard_index=args.shard_index,
                max_selected_frames=args.max_selected_frames,
            )
        else:
            plan = plan_lerobot_source(
                args.dataset_root,
                camera_keys=args.camera_keys,
                frame_stride=args.frame_stride,
                num_shards=args.num_shards,
                shard_index=args.shard_index,
                max_selected_frames=args.max_selected_frames,
            )
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"[pseudo-depth:error] {error}") from error
    if args.dry_run:
        print(json.dumps(generation_report(plan, config), indent=2))
        return 0
    predictor = _load_hf_predictor(model_path, args.device)
    output = generate_shard(plan, config, predict_depth=predictor)
    print(f"Wrote complete training-only pseudo-depth shard to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
