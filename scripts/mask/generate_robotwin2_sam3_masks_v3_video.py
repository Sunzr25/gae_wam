#!/usr/bin/env python3
"""Generate target-only SAM3 masks from the local RoboTwin LeRobot-v3 videos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
from typing import Any, Sequence

import numpy as np

from scripts.geometry.export_robotwin2_official_raw import OFFICIAL_TASK_NAMES
from scripts.mask.generate_robotwin2_sam3_masks import (
    CAMERA_NAMES,
    CLEAN_EPISODES_PER_TASK,
    TASK_EPISODE_STRIDE,
    _episode_instructions,
    _finalize_status,
    _find_episodes_parquet,
    _open_arrays,
    _prompt_for_episode,
    _update_store_manifest,
    episode_shard_index,
    initialize_store,
)
from scripts.mask.generate_libero_sam3_masks import annotate_video, build_predictor


RANDOMIZED_EPISODES_PER_TASK = 500
VIDEO_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)


def selected_official_episodes(
    *,
    variant: str,
    num_tasks: int,
    one_episode_per_task: bool,
    task_indices: Sequence[int] | None,
) -> np.ndarray:
    allowed = (
        set(range(num_tasks))
        if task_indices is None
        else {int(value) for value in task_indices}
    )
    if not allowed or min(allowed) < 0 or max(allowed) >= num_tasks:
        raise ValueError(
            f"task_indices must be inside [0,{num_tasks}), got {sorted(allowed)}."
        )
    if variant == "clean":
        offsets = range(1 if one_episode_per_task else CLEAN_EPISODES_PER_TASK)
    elif variant == "randomized":
        count = 1 if one_episode_per_task else RANDOMIZED_EPISODES_PER_TASK
        offsets = range(
            CLEAN_EPISODES_PER_TASK,
            CLEAN_EPISODES_PER_TASK + count,
        )
    elif variant == "full":
        if one_episode_per_task:
            raise ValueError(
                "--one-episode-per-task is ambiguous with --variant full; "
                "use --variant clean or randomized for a pilot."
            )
        offsets = range(TASK_EPISODE_STRIDE)
    else:
        raise ValueError(f"Unsupported variant: {variant!r}.")
    return np.asarray(
        [
            task_index * TASK_EPISODE_STRIDE + local_episode
            for task_index in sorted(allowed)
            for local_episode in offsets
        ],
        dtype=np.int64,
    )


def _episode_rows(episodes_parquet: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError("pyarrow is required to read RoboTwin metadata.") from error
    columns = ["episode_index", "length"]
    for key in VIDEO_KEYS:
        columns.extend(
            (
                f"videos/{key}/chunk_index",
                f"videos/{key}/file_index",
                f"videos/{key}/from_timestamp",
                f"videos/{key}/to_timestamp",
            )
        )
    rows = pq.read_table(episodes_parquet, columns=columns).to_pylist()
    rows.sort(key=lambda row: int(row["episode_index"]))
    if [int(row["episode_index"]) for row in rows] != list(range(len(rows))):
        raise ValueError("RoboTwin episode_index values must be contiguous and zero based.")
    return rows


def _video_path(dataset_root: Path, row: dict[str, Any], video_key: str) -> Path:
    chunk = int(row[f"videos/{video_key}/chunk_index"])
    file_index = int(row[f"videos/{video_key}/file_index"])
    path = (
        dataset_root
        / "videos"
        / video_key
        / f"chunk-{chunk:03d}"
        / f"file-{file_index:03d}.mp4"
    )
    if not path.is_file():
        raise FileNotFoundError(f"RoboTwin video file is missing: {path}")
    return path


def write_episode_frames(
    *,
    video_path: Path,
    from_timestamp: float,
    to_timestamp: float,
    target_length: int,
    frame_dir: Path,
) -> dict[str, float | int]:
    """Decode one exact LeRobot-v3 episode segment into a SAM3 frame directory."""

    try:
        import av
    except ImportError as error:
        raise RuntimeError("PyAV is required for RoboTwin video annotation.") from error
    from PIL import Image

    if target_length <= 0 or to_timestamp <= from_timestamp:
        raise ValueError(
            f"Invalid episode segment: length={target_length}, "
            f"timestamps=({from_timestamp}, {to_timestamp})."
        )
    frame_dir.mkdir(parents=True, exist_ok=True)
    tolerance = max(1e-4, (to_timestamp - from_timestamp) / target_length * 0.45)
    timestamps: list[float] = []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        seek_seconds = max(0.0, from_timestamp - 1.0)
        seek_pts = int(seek_seconds / float(stream.time_base))
        container.seek(seek_pts, stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            timestamp = float(frame.pts * stream.time_base)
            if timestamp < from_timestamp - tolerance:
                continue
            if timestamp >= to_timestamp - tolerance and len(timestamps) >= target_length:
                break
            if len(timestamps) >= target_length:
                break
            image = Image.fromarray(frame.to_ndarray(format="rgb24"), mode="RGB")
            image.save(
                frame_dir / f"{len(timestamps):06d}.jpg",
                format="JPEG",
                quality=95,
            )
            timestamps.append(timestamp)

    if len(timestamps) != target_length:
        raise ValueError(
            f"Decoded {len(timestamps)} frames instead of {target_length} from "
            f"{video_path} at [{from_timestamp}, {to_timestamp})."
        )
    first_error = abs(timestamps[0] - from_timestamp)
    expected_period = (to_timestamp - from_timestamp) / target_length
    gaps = np.diff(np.asarray(timestamps, dtype=np.float64))
    max_gap_error = float(np.max(np.abs(gaps - expected_period))) if len(gaps) else 0.0
    if first_error > tolerance or max_gap_error > tolerance:
        raise ValueError(
            "Decoded video timestamps do not align with the episode metadata: "
            f"first_error={first_error:.6f}, max_gap_error={max_gap_error:.6f}, "
            f"tolerance={tolerance:.6f}, video={video_path}."
        )
    return {
        "decoded_frames": len(timestamps),
        "first_timestamp": timestamps[0],
        "last_timestamp": timestamps[-1],
        "first_timestamp_error": first_error,
        "max_frame_period_error": max_gap_error,
    }


def generate(args: argparse.Namespace) -> dict[str, Any]:
    dataset_root = args.dataset_root.resolve()
    episodes_parquet = _find_episodes_parquet(dataset_root, args.episodes_parquet)
    selected_episodes = selected_official_episodes(
        variant=args.variant,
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
    manifest = _update_store_manifest(
        args.output_dir,
        {
            "source": "robotwin_lerobot_v3_video_sam3_training_only",
            "source_variant": args.variant,
            "target_policy": "task_relevant_objects_only_no_robot_arm_gripper",
            "video_alignment": "exact_episode_metadata_timestamp_and_length",
        },
    )
    if args.initialize_only:
        return manifest
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Require num_shards > 0 and 0 <= shard_index < num_shards.")

    rows = _episode_rows(episodes_parquet)
    instructions = _episode_instructions(episodes_parquet)
    selected_stored_starts = np.load(
        args.output_dir / manifest["files"]["selected_stored_starts"],
        allow_pickle=False,
    )
    arrays = _open_arrays(args.output_dir, manifest)
    predictor = build_predictor(args)
    stats_path = (
        args.output_dir / "prompt_stats" / f"shard-{args.shard_index:03d}.jsonl"
    )
    processed_episodes = 0
    with stats_path.open("a", encoding="utf-8") as stats_output:
        for selected_position, global_episode_value in enumerate(selected_episodes):
            global_episode = int(global_episode_value)
            if episode_shard_index(global_episode, args.num_shards) != args.shard_index:
                continue
            task_index = global_episode // TASK_EPISODE_STRIDE
            task_name = OFFICIAL_TASK_NAMES[task_index]
            row = rows[global_episode]
            target_length = int(row["length"])
            stored_start = int(selected_stored_starts[selected_position])
            stored_end = stored_start + target_length
            for camera_index, video_key in enumerate(VIDEO_KEYS):
                if bool(arrays["processed"][selected_position, camera_index]):
                    continue
                with tempfile.TemporaryDirectory(
                    prefix="robotwin_sam3_v3_frames_"
                ) as temporary:
                    frame_dir = Path(temporary)
                    alignment = write_episode_frames(
                        video_path=_video_path(dataset_root, row, video_key),
                        from_timestamp=float(row[f"videos/{video_key}/from_timestamp"]),
                        to_timestamp=float(row[f"videos/{video_key}/to_timestamp"]),
                        target_length=target_length,
                        frame_dir=frame_dir,
                    )
                    masks, valid, confidence, stats = annotate_video(
                        predictor,
                        frame_dir,
                        _prompt_for_episode(task_name, instructions[global_episode]),
                        target_length,
                        args,
                    )
                arrays["masks"][stored_start:stored_end, camera_index] = np.packbits(
                    masks, axis=-1, bitorder="big"
                )
                arrays["valid"][stored_start:stored_end, camera_index] = valid
                arrays["confidence"][stored_start:stored_end, camera_index] = (
                    confidence.astype(np.float16)
                )
                for name in ("masks", "valid", "confidence"):
                    arrays[name].flush()
                arrays["processed"][selected_position, camera_index] = True
                arrays["processed"].flush()
                stats_output.write(
                    json.dumps(
                        {
                            "global_episode": global_episode,
                            "task_index": task_index,
                            "task_name": task_name,
                            "local_episode": global_episode % TASK_EPISODE_STRIDE,
                            "variant": (
                                "clean"
                                if global_episode % TASK_EPISODE_STRIDE
                                < CLEAN_EPISODES_PER_TASK
                                else "randomized"
                            ),
                            "camera": CAMERA_NAMES[camera_index],
                            "instruction": instructions[global_episode],
                            "valid_fraction": float(valid.mean()),
                            "video_alignment": alignment,
                            "prompt_stats": stats,
                        }
                    )
                    + "\n"
                )
                stats_output.flush()
            processed_episodes += 1
            print(
                f"[robotwin-mask-v3] shard={args.shard_index}/{args.num_shards} "
                f"episode={global_episode} task={task_name} "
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
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=("clean", "randomized", "full"), required=True)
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
        help="Decoded episode frames are passed directly as a frame directory.",
    )
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--min-area-ratio", type=float, default=0.0002)
    parser.add_argument("--max-area-ratio", type=float, default=0.5)
    return parser


def main() -> int:
    args = _parser().parse_args()
    args.output_dir = args.output_dir.resolve()
    args.sam3_repo = args.sam3_repo.resolve()
    if args.checkpoint is not None:
        args.checkpoint = args.checkpoint.resolve()
    manifest = generate(args)
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "status": manifest["status"],
                "processed_fraction": manifest.get(
                    "processed_episode_camera_fraction", 0.0
                ),
                "valid_fraction": manifest.get("valid_fraction", 0.0),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
