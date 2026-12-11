#!/usr/bin/env python3
"""Generate target-only SAM3 masks for RoboTwin 2.0 official raw episodes."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Iterator, Sequence
import zipfile

import numpy as np

from scripts.geometry.export_robotwin2_official_raw import (
    OFFICIAL_HF_REPO_ID,
    OFFICIAL_HF_REVISION,
    OFFICIAL_TASK_NAMES,
    RAW_CAMERA_NAMES,
    _archive_relative_path,
    _download_archive,
    _episode_bounds,
    _episode_members,
    _read_info,
    _resolve_local_archive,
)
from scripts.mask.generate_libero_sam3_masks import (
    PromptCandidate,
    PromptSpec,
    annotate_video,
    build_predictor,
)


FORMAT_NAME = "packed_frames_subset_v1"
CAMERA_NAMES = ("head", "left_wrist", "right_wrist")
TASK_EPISODE_STRIDE = 550
CLEAN_EPISODES_PER_TASK = 50


TASK_OBJECT_FALLBACKS = {
    "adjust_bottle": "bottle",
    "beat_block_hammer": "hammer",
    "blocks_ranking_rgb": "colored block",
    "blocks_ranking_size": "block",
    "click_alarmclock": "alarm clock",
    "click_bell": "bell",
    "dump_bin_bigbin": "small bin",
    "grab_roller": "roller",
    "handover_block": "block",
    "handover_mic": "microphone",
    "hanging_mug": "mug",
    "lift_pot": "pot",
    "move_can_pot": "can",
    "move_pillbottle_pad": "pill bottle",
    "move_playingcard_away": "playing card",
    "move_stapler_pad": "stapler",
    "open_laptop": "laptop",
    "open_microwave": "microwave door",
    "pick_diverse_bottles": "bottle",
    "pick_dual_bottles": "bottles",
    "place_a2b_left": "object",
    "place_a2b_right": "object",
    "place_bread_basket": "bread",
    "place_bread_skillet": "bread",
    "place_burger_fries": "burger",
    "place_can_basket": "can",
    "place_cans_plasticbox": "cans",
    "place_container_plate": "container",
    "place_dual_shoes": "shoes",
    "place_empty_cup": "cup",
    "place_fan": "fan",
    "place_mouse_pad": "computer mouse",
    "place_object_basket": "object",
    "place_object_scale": "object",
    "place_object_stand": "object",
    "place_phone_stand": "phone",
    "place_shoe": "shoe",
    "press_stapler": "stapler",
    "put_bottles_dustbin": "bottles",
    "put_object_cabinet": "object",
    "rotate_qrcode": "QR code card",
    "scan_object": "object",
    "shake_bottle": "bottle",
    "shake_bottle_horizontally": "bottle",
    "stack_blocks_three": "blocks",
    "stack_blocks_two": "blocks",
    "stack_bowls_three": "bowls",
    "stack_bowls_two": "bowls",
    "stamp_seal": "stamp",
    "turn_switch": "switch",
}

MULTI_OBJECT_TASKS = {
    "pick_dual_bottles",
    "place_dual_shoes",
    "place_cans_plasticbox",
    "put_bottles_dustbin",
    "stack_blocks_three",
    "stack_blocks_two",
    "stack_bowls_three",
    "stack_bowls_two",
}


def _write_json_atomic(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _manifest_lock_path(output_dir: Path) -> Path:
    """Return a lock path whose inode survives store creation/replacement."""

    return output_dir.parent / f".{output_dir.name}.manifest.lock"


@contextmanager
def _manifest_lock(output_dir: Path) -> Iterator[None]:
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with _manifest_lock_path(output_dir).open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _update_store_manifest(
    output_dir: Path, updates: dict[str, Any]
) -> dict[str, Any]:
    """Atomically merge manifest fields under the store-wide process lock."""

    with _manifest_lock(output_dir):
        manifest_path = output_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.update(updates)
        _write_json_atomic(manifest_path, manifest)
        return manifest


def _episode_instructions(episodes_parquet: Path) -> list[str]:
    try:
        import pandas as pd
    except ImportError as error:
        raise RuntimeError("pandas/pyarrow are required for RoboTwin metadata.") from error
    table = pd.read_parquet(
        episodes_parquet,
        columns=["episode_index", "tasks"],
    ).sort_values("episode_index")
    indices = table["episode_index"].to_numpy(dtype=np.int64)
    if not np.array_equal(indices, np.arange(len(table), dtype=np.int64)):
        raise ValueError("RoboTwin episode_index must be contiguous and zero based.")
    instructions = []
    for episode_index, values in zip(indices, table["tasks"], strict=True):
        if not isinstance(values, (list, np.ndarray)) or len(values) != 1:
            raise ValueError(
                f"Episode {int(episode_index)} must have exactly one instruction, got {values!r}."
            )
        instruction = str(values[0]).strip()
        if not instruction:
            raise ValueError(f"Episode {int(episode_index)} has an empty instruction.")
        instructions.append(instruction)
    return instructions


def _find_episodes_parquet(dataset_root: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(explicit)
        return explicit
    candidates = sorted((dataset_root / "meta" / "episodes").glob("**/*.parquet"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected one meta/episodes parquet, found {len(candidates)} in {dataset_root}."
        )
    return candidates[0]


def selected_clean_episodes(
    *,
    num_tasks: int,
    one_episode_per_task: bool,
    task_indices: Sequence[int] | None,
) -> np.ndarray:
    allowed = set(range(num_tasks)) if task_indices is None else {int(v) for v in task_indices}
    if not allowed or min(allowed) < 0 or max(allowed) >= num_tasks:
        raise ValueError(f"task_indices must be inside [0,{num_tasks}), got {sorted(allowed)}.")
    per_task = 1 if one_episode_per_task else CLEAN_EPISODES_PER_TASK
    return np.asarray(
        [
            task_index * TASK_EPISODE_STRIDE + local_episode
            for task_index in sorted(allowed)
            for local_episode in range(per_task)
        ],
        dtype=np.int64,
    )


def episode_shard_index(global_episode: int, num_shards: int) -> int:
    """Assign every episode from one official task/archive to one worker."""

    if num_shards <= 0:
        raise ValueError("num_shards must be positive.")
    if global_episode < 0:
        raise ValueError("global_episode must be non-negative.")
    return (int(global_episode) // TASK_EPISODE_STRIDE) % int(num_shards)


def _source_frame_mapping(
    starts: np.ndarray,
    ends: np.ndarray,
    selected_episodes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    stored_starts = np.zeros(len(selected_episodes), dtype=np.int64)
    chunks = []
    cursor = 0
    for selected_position, episode_index in enumerate(selected_episodes):
        start = int(starts[episode_index])
        end = int(ends[episode_index])
        stored_starts[selected_position] = cursor
        chunks.append(np.arange(start, end, dtype=np.int64))
        cursor += end - start
    return np.concatenate(chunks), stored_starts


def initialize_store(
    *,
    output_dir: Path,
    dataset_root: Path,
    episodes_parquet: Path,
    selected_episodes: np.ndarray,
    height: int,
    width: int,
    observation_offsets: Sequence[int],
    overwrite: bool,
) -> dict[str, Any]:
    info = _read_info(dataset_root)
    starts, ends = _episode_bounds(dataset_root, episodes_parquet)
    source_indices, stored_starts = _source_frame_mapping(
        starts, ends, selected_episodes
    )
    episode_coverage = np.zeros(len(starts), dtype=np.bool_)
    episode_coverage[selected_episodes] = True
    manifest = {
        "format": FORMAT_NAME,
        "status": "incomplete",
        "platform": "robotwin2.0",
        "source": "official_raw_hdf5_rgb_sam3_training_only",
        "target_policy": "task_relevant_objects_only_no_robot_arm_gripper",
        "num_frames": int(info["total_frames"]),
        "num_stored_frames": int(len(source_indices)),
        "num_episodes": int(info["total_episodes"]),
        "num_stored_episodes": int(len(selected_episodes)),
        "num_cameras": len(CAMERA_NAMES),
        "camera_names": list(CAMERA_NAMES),
        "height": int(height),
        "width": int(width),
        "observation_offsets": [int(value) for value in observation_offsets],
        "files": {
            "masks": "masks.npy",
            "valid": "valid.npy",
            "confidence": "confidence.npy",
            "source_frame_indices": "source_frame_indices.npy",
            "episode_starts": "episode_starts.npy",
            "episode_ends": "episode_ends.npy",
            "episode_coverage": "episode_coverage.npy",
            "selected_episode_indices": "selected_episode_indices.npy",
            "selected_stored_starts": "selected_stored_starts.npy",
            "processed": "processed.npy",
        },
        "coverage": {
            "mode": "explicit_episode_subset",
            "selected_episodes": int(len(selected_episodes)),
            "total_episodes": int(len(starts)),
            "fraction": float(len(selected_episodes) / len(starts)),
        },
    }
    with _manifest_lock(output_dir):
        manifest_path = output_dir / "manifest.json"
        if manifest_path.exists() and not overwrite:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            immutable = (
                "format",
                "num_frames",
                "num_stored_frames",
                "num_episodes",
                "num_stored_episodes",
                "num_cameras",
                "height",
                "width",
                "observation_offsets",
            )
            mismatches = [
                key for key in immutable if existing.get(key) != manifest.get(key)
            ]
            if mismatches:
                raise ValueError(
                    f"Existing mask store is incompatible in {mismatches}: "
                    f"{manifest_path}."
                )
            existing_selected = np.load(
                output_dir / existing["files"]["selected_episode_indices"],
                allow_pickle=False,
            )
            if not np.array_equal(existing_selected, selected_episodes):
                raise ValueError("Existing mask store covers a different episode subset.")
            return existing

        if output_dir.exists():
            if not overwrite:
                raise FileExistsError(output_dir)
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True)
        (output_dir / "prompt_stats").mkdir()
        packed_width = (width + 7) // 8
        masks = np.lib.format.open_memmap(
            output_dir / "masks.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(len(source_indices), len(CAMERA_NAMES), height, packed_width),
        )
        valid = np.lib.format.open_memmap(
            output_dir / "valid.npy",
            mode="w+",
            dtype=np.bool_,
            shape=(len(source_indices), len(CAMERA_NAMES)),
        )
        confidence = np.lib.format.open_memmap(
            output_dir / "confidence.npy",
            mode="w+",
            dtype=np.float16,
            shape=(len(source_indices), len(CAMERA_NAMES)),
        )
        processed = np.lib.format.open_memmap(
            output_dir / "processed.npy",
            mode="w+",
            dtype=np.bool_,
            shape=(len(selected_episodes), len(CAMERA_NAMES)),
        )
        masks[:] = 0
        valid[:] = False
        confidence[:] = 0
        processed[:] = False
        for array in (masks, valid, confidence, processed):
            array.flush()
        del masks, valid, confidence, processed
        np.save(output_dir / "source_frame_indices.npy", source_indices)
        np.save(output_dir / "episode_starts.npy", starts.astype(np.int64))
        np.save(output_dir / "episode_ends.npy", ends.astype(np.int64))
        np.save(output_dir / "episode_coverage.npy", episode_coverage)
        np.save(output_dir / "selected_episode_indices.npy", selected_episodes)
        np.save(output_dir / "selected_stored_starts.npy", stored_starts)
        _write_json_atomic(manifest_path, manifest)
        return manifest


def _open_arrays(output_dir: Path, manifest: dict[str, Any]) -> dict[str, np.ndarray]:
    return {
        name: np.load(output_dir / relative, mmap_mode="r+", allow_pickle=False)
        for name, relative in manifest["files"].items()
        if name in {"masks", "valid", "confidence", "processed"}
    }


@contextmanager
def _raw_episode(
    archive: zipfile.ZipFile,
    member: str,
) -> Iterator[Any]:
    try:
        import h5py
    except ImportError as error:
        raise RuntimeError("h5py is required for official RoboTwin raw archives.") from error
    with archive.open(member) as handle:
        payload = io.BytesIO(handle.read())
    with h5py.File(payload, "r") as episode:
        yield episode


def _write_encoded_frames(
    episode: Any,
    *,
    camera_name: str,
    target_length: int,
    frame_dir: Path,
) -> None:
    dataset = episode[f"observation/{camera_name}/rgb"]
    raw_length = len(dataset)
    if raw_length - target_length not in (0, 1):
        raise ValueError(
            f"Raw RGB length mismatch for {camera_name}: raw={raw_length}, target={target_length}."
        )
    frame_dir.mkdir(parents=True, exist_ok=True)
    for frame_index in range(target_length):
        encoded = bytes(dataset[frame_index])
        if not encoded.startswith(b"\xff\xd8"):
            raise ValueError(
                f"Expected JPEG-encoded RoboTwin RGB at frame {frame_index}, {camera_name}."
            )
        (frame_dir / f"{frame_index:06d}.jpg").write_bytes(encoded)


def _prompt_for_episode(task_name: str, instruction: str) -> list[PromptSpec]:
    fallback = TASK_OBJECT_FALLBACKS[task_name]
    selection = "top2_motion" if task_name in MULTI_OBJECT_TASKS else "max_motion"
    min_instances = 2 if task_name in MULTI_OBJECT_TASKS else 1
    return [
        PromptSpec(
            target="manipulated_task_object",
            candidates=(
                PromptCandidate(
                    text=instruction,
                    selection=selection,
                    seed_fractions=(0.0, 0.25, 0.5, 0.75),
                ),
                PromptCandidate(
                    text=fallback,
                    selection=selection,
                    seed_fractions=(0.0, 0.25, 0.5, 0.75),
                ),
            ),
            min_instances=min_instances,
            min_valid_fraction=0.65,
        )
    ]


def _ensure_archive(
    *,
    archive_root: Path,
    task_name: str,
    download_missing: bool,
    hf_repo_id: str,
    hf_revision: str,
) -> Path:
    path = _resolve_local_archive(
        archive_root,
        task=task_name,
        variant="clean",
        count=CLEAN_EPISODES_PER_TASK,
    )
    if path.is_file():
        return path
    if not download_missing:
        raise FileNotFoundError(
            f"Missing {path}; pass --download-missing or prepare official raw archives."
        )
    _download_archive(
        path,
        repo_id=hf_repo_id,
        revision=hf_revision,
        relative_path=_archive_relative_path(
            task_name, "clean", CLEAN_EPISODES_PER_TASK
        ),
    )
    return path


def _finalize_status(output_dir: Path) -> dict[str, Any]:
    with _manifest_lock(output_dir):
        manifest_path = output_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        processed = np.load(
            output_dir / manifest["files"]["processed"],
            mmap_mode="r",
            allow_pickle=False,
        )
        complete = bool(processed.all())
        manifest["status"] = "complete" if complete else "incomplete"
        manifest["processed_episode_camera_fraction"] = float(processed.mean())
        manifest["processed_episode_camera_count"] = int(processed.sum())
        manifest["required_episode_camera_count"] = int(processed.size)
        if complete:
            valid = np.load(
                output_dir / manifest["files"]["valid"],
                mmap_mode="r",
                allow_pickle=False,
            )
            manifest["valid_fraction"] = float(valid.mean())
        _write_json_atomic(manifest_path, manifest)
        return manifest


def generate(args: argparse.Namespace) -> dict[str, Any]:
    dataset_root = args.dataset_root.resolve()
    episodes_parquet = _find_episodes_parquet(dataset_root, args.episodes_parquet)
    selected_episodes = selected_clean_episodes(
        num_tasks=len(OFFICIAL_TASK_NAMES),
        one_episode_per_task=args.one_episode_per_task,
        task_indices=args.task_indices,
    )
    manifest = initialize_store(
        output_dir=args.output_dir,
        dataset_root=dataset_root,
        episodes_parquet=episodes_parquet,
        selected_episodes=selected_episodes,
        height=args.height,
        width=args.width,
        observation_offsets=args.observation_offsets,
        overwrite=args.overwrite,
    )
    if args.initialize_only:
        return manifest
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Require num_shards > 0 and 0 <= shard_index < num_shards.")

    starts, ends = _episode_bounds(dataset_root, episodes_parquet)
    instructions = _episode_instructions(episodes_parquet)
    selected_stored_starts = np.load(
        args.output_dir / manifest["files"]["selected_stored_starts"],
        allow_pickle=False,
    )
    arrays = _open_arrays(args.output_dir, manifest)
    predictor = build_predictor(args)
    prompt_stats_path = (
        args.output_dir / "prompt_stats" / f"shard-{args.shard_index:03d}.jsonl"
    )
    processed_episodes = 0
    with prompt_stats_path.open("a", encoding="utf-8") as stats_output:
        for selected_position, global_episode in enumerate(selected_episodes):
            task_index = int(global_episode) // TASK_EPISODE_STRIDE


            if episode_shard_index(int(global_episode), args.num_shards) != args.shard_index:
                continue
            local_episode = int(global_episode) % TASK_EPISODE_STRIDE
            if local_episode >= CLEAN_EPISODES_PER_TASK:
                raise AssertionError("Clean selector produced a randomized episode.")
            task_name = OFFICIAL_TASK_NAMES[task_index]
            archive_path = _ensure_archive(
                archive_root=args.archive_root,
                task_name=task_name,
                download_missing=args.download_missing,
                hf_repo_id=args.hf_repo_id,
                hf_revision=args.hf_revision,
            )
            target_length = int(ends[global_episode] - starts[global_episode])
            stored_start = int(selected_stored_starts[selected_position])
            stored_end = stored_start + target_length
            with zipfile.ZipFile(archive_path) as archive:
                members = _episode_members(archive)
                if set(members) != set(range(CLEAN_EPISODES_PER_TASK)):
                    raise ValueError(
                        f"{archive_path} must contain episode0..episode49."
                    )
                with _raw_episode(archive, members[local_episode]) as episode:
                    for camera_index, raw_camera_name in enumerate(RAW_CAMERA_NAMES):
                        if bool(arrays["processed"][selected_position, camera_index]):
                            continue
                        with tempfile.TemporaryDirectory(
                            prefix="robotwin_sam3_frames_"
                        ) as temporary:
                            frame_dir = Path(temporary)
                            _write_encoded_frames(
                                episode,
                                camera_name=raw_camera_name,
                                target_length=target_length,
                                frame_dir=frame_dir,
                            )
                            masks, valid, confidence, stats = annotate_video(
                                predictor,
                                frame_dir,
                                _prompt_for_episode(
                                    task_name, instructions[int(global_episode)]
                                ),
                                target_length,
                                args,
                            )
                        arrays["masks"][stored_start:stored_end, camera_index] = np.packbits(
                            masks,
                            axis=-1,
                            bitorder="big",
                        )
                        arrays["valid"][stored_start:stored_end, camera_index] = valid
                        arrays["confidence"][stored_start:stored_end, camera_index] = confidence.astype(
                            np.float16
                        )
                        arrays["masks"].flush()
                        arrays["valid"].flush()
                        arrays["confidence"].flush()
                        arrays["processed"][selected_position, camera_index] = True
                        arrays["processed"].flush()
                        stats_output.write(
                            json.dumps(
                                {
                                    "global_episode": int(global_episode),
                                    "task_index": task_index,
                                    "task_name": task_name,
                                    "local_episode": local_episode,
                                    "camera": CAMERA_NAMES[camera_index],
                                    "instruction": instructions[int(global_episode)],
                                    "valid_fraction": float(valid.mean()),
                                    "prompt_stats": stats,
                                }
                            )
                            + "\n"
                        )
                        stats_output.flush()
            processed_episodes += 1
            print(
                f"[robotwin-mask] shard={args.shard_index}/{args.num_shards} "
                f"episode={int(global_episode)} task={task_name} "
                f"done={processed_episodes}",
                flush=True,
            )
            if args.max_episodes is not None and processed_episodes >= args.max_episodes:
                break
    return _finalize_status(args.output_dir)


def _parser() -> argparse.ArgumentParser:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--episodes-parquet", type=Path)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--observation-offsets", type=int, nargs="+", default=[0, 16])
    parser.add_argument("--task-index", type=int, action="append", dest="task_indices")
    parser.add_argument("--one-episode-per-task", action="store_true")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--initialize-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--download-missing", action="store_true")
    parser.add_argument("--hf-repo-id", default=OFFICIAL_HF_REPO_ID)
    parser.add_argument("--hf-revision", default=OFFICIAL_HF_REVISION)

    parser.add_argument(
        "--sam3-repo",
        type=Path,
        default=repo_root.parent / "third_party" / "sam3",
    )
    parser.add_argument("--sam-version", choices=("sam3", "sam3.1"), default="sam3.1")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-source")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--use-fa3", action="store_true")
    parser.add_argument(
        "--video-input-mode",
        choices=("direct",),
        default="direct",
        help="Raw HDF5 JPEG frames are passed directly as a frame directory.",
    )
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--min-area-ratio", type=float, default=0.0002)
    parser.add_argument("--max-area-ratio", type=float, default=0.5)
    return parser


def main() -> int:
    args = _parser().parse_args()
    args.output_dir = args.output_dir.resolve()
    args.archive_root = args.archive_root.resolve()
    args.sam3_repo = args.sam3_repo.resolve()
    if args.checkpoint is not None:
        args.checkpoint = args.checkpoint.resolve()
    manifest = generate(args)
    print(json.dumps({
        "output_dir": str(args.output_dir),
        "status": manifest["status"],
        "processed_fraction": manifest.get("processed_episode_camera_fraction", 0.0),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
