#!/usr/bin/env python3
"""Export replayed RoboTwin target masks into the ImageWAM packed sidecar."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import io
import json
import math
from pathlib import Path
from typing import Any, Iterator
import zipfile

import numpy as np
from PIL import Image

from scripts.geometry.export_robotwin2_official_raw import (
    OFFICIAL_HF_REPO_ID,
    OFFICIAL_HF_REVISION,
    OFFICIAL_TASK_NAMES,
    RAW_CAMERA_NAMES,
    _archive_relative_path,
    _download_archive,
    _episode_bounds,
    _episode_members,
    _resolve_local_archive,
    lerobot_source_episode_order,
)
from scripts.mask.generate_robotwin2_sam3_masks import (
    CAMERA_NAMES,
    CLEAN_EPISODES_PER_TASK,
    TASK_EPISODE_STRIDE,
    _finalize_status,
    _find_episodes_parquet,
    _open_arrays,
    _update_store_manifest,
    episode_shard_index,
    initialize_store,
    selected_clean_episodes,
)


NATIVE_MASK_KEY = "target_mask"


@contextmanager
def _open_zip_hdf5(
    archive: zipfile.ZipFile, member: str
) -> Iterator[Any]:
    try:
        import h5py
    except ImportError as error:
        raise RuntimeError("h5py is required to export native masks.") from error
    with archive.open(member) as handle:
        payload = io.BytesIO(handle.read())
    with h5py.File(payload, "r") as episode:
        yield episode


@contextmanager
def _open_hdf5(path: Path) -> Iterator[Any]:
    try:
        import h5py
    except ImportError as error:
        raise RuntimeError("h5py is required to export native masks.") from error
    with h5py.File(path, "r") as episode:
        yield episode


def _decode_jpeg(value: Any) -> np.ndarray:
    encoded = bytes(value)
    if not encoded.startswith(b"\xff\xd8"):
        raise ValueError("Expected a JPEG-encoded RoboTwin RGB frame.")
    with Image.open(io.BytesIO(encoded)) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def rgb_alignment_metrics(reference: np.ndarray, replay: np.ndarray) -> dict[str, float]:
    """Return strict pixel metrics for one official/replayed RGB pair."""

    reference = np.asarray(reference)
    replay = np.asarray(replay)
    if reference.shape != replay.shape:
        raise ValueError(
            f"RGB shape mismatch: official={reference.shape}, replay={replay.shape}."
        )
    difference = reference.astype(np.float32) - replay.astype(np.float32)
    mae = float(np.abs(difference).mean())
    mse = float(np.square(difference).mean())
    psnr = 99.0 if mse == 0 else float(10.0 * math.log10((255.0**2) / mse))
    return {"mae": mae, "psnr": psnr}


def _alignment_frame_indices(target_length: int, count: int) -> np.ndarray:
    if target_length <= 0 or count <= 0:
        raise ValueError("target_length and alignment frame count must be positive.")
    return np.unique(
        np.linspace(0, target_length - 1, min(count, target_length), dtype=np.int64)
    )


def validate_rgb_alignment(
    official_episode: Any,
    replay_episode: Any,
    *,
    camera_name: str,
    target_length: int,
    alignment_frames: int,
    max_rgb_mae: float,
    min_rgb_psnr: float,
) -> dict[str, Any]:
    key = f"observation/{camera_name}/rgb"
    if key not in official_episode or key not in replay_episode:
        raise KeyError(f"Missing RGB dataset {key!r} during replay alignment.")
    official = official_episode[key]
    replay = replay_episode[key]
    for label, length in (("official", len(official)), ("replay", len(replay))):
        if length - target_length not in (0, 1):
            raise ValueError(
                f"{label} RGB length mismatch for {camera_name}: "
                f"raw={length}, target={target_length}."
            )
    per_frame = []
    for frame_index in _alignment_frame_indices(target_length, alignment_frames):
        metrics = rgb_alignment_metrics(
            _decode_jpeg(official[int(frame_index)]),
            _decode_jpeg(replay[int(frame_index)]),
        )
        metrics["frame"] = int(frame_index)
        per_frame.append(metrics)
    worst_mae = max(item["mae"] for item in per_frame)
    worst_psnr = min(item["psnr"] for item in per_frame)
    if worst_mae > max_rgb_mae or worst_psnr < min_rgb_psnr:
        raise ValueError(
            f"Replay RGB is not pixel aligned for {camera_name}: "
            f"worst_mae={worst_mae:.4f} (max {max_rgb_mae}), "
            f"worst_psnr={worst_psnr:.2f} (min {min_rgb_psnr}). "
            "Do not attach these masks to the released dataset."
        )
    return {
        "sampled_frames": len(per_frame),
        "worst_mae": worst_mae,
        "worst_psnr": worst_psnr,
        "per_frame": per_frame,
    }


def resize_binary_mask(mask: np.ndarray, *, height: int, width: int) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"Native target mask must be [H,W], got {mask.shape}.")
    source = Image.fromarray((mask > 0).astype(np.uint8) * 255, mode="L")
    resized = source.resize((width, height), resample=Image.Resampling.NEAREST)
    return (np.asarray(resized, dtype=np.uint8) > 0).astype(np.uint8)


def read_native_masks(
    replay_episode: Any,
    *,
    camera_name: str,
    target_length: int,
    height: int,
    width: int,
) -> np.ndarray:
    key = f"observation/{camera_name}/{NATIVE_MASK_KEY}"
    if key not in replay_episode:
        raise KeyError(
            f"Replay episode is missing {key}; collect with "
            "demo_clean_target_mask.yml."
        )
    dataset = replay_episode[key]
    if len(dataset) - target_length not in (0, 1):
        raise ValueError(
            f"Native mask length mismatch for {camera_name}: "
            f"raw={len(dataset)}, target={target_length}."
        )
    masks = np.empty((target_length, height, width), dtype=np.uint8)
    for frame_index in range(target_length):
        masks[frame_index] = resize_binary_mask(
            np.asarray(dataset[frame_index]), height=height, width=width
        )
    return masks


def _native_episode_path(
    native_root: Path,
    *,
    task_name: str,
    task_config: str,
    local_episode: int,
) -> Path:
    return (
        native_root
        / task_name
        / task_config
        / "data"
        / f"episode{local_episode}.hdf5"
    )


def _ensure_archive(
    *,
    archive_root: Path,
    task_name: str,
    download_missing: bool,
    hf_repo_id: str,
    hf_revision: str,
) -> tuple[Path, bool]:
    path = _resolve_local_archive(
        archive_root,
        task=task_name,
        variant="clean",
        count=CLEAN_EPISODES_PER_TASK,
    )
    if path.is_file():
        return path, False
    if not download_missing:
        raise FileNotFoundError(
            f"Missing {path}; prepare the archive or pass --download-missing."
        )
    _download_archive(
        path,
        repo_id=hf_repo_id,
        revision=hf_revision,
        relative_path=_archive_relative_path(
            task_name, "clean", CLEAN_EPISODES_PER_TASK
        ),
    )
    return path, True


def export(args: argparse.Namespace) -> dict[str, Any]:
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
    manifest = _update_store_manifest(
        args.output_dir,
        {
            "source": "robotwin_simulator_native_target_actor_segmentation",
            "target_policy": "all_manipulated_task_objects_no_robot_arm_gripper_or_receptacle",
            "rgb_alignment": {
                "required": True,
                "sampled_frames_per_episode_camera": args.alignment_frames,
                "max_mae": args.max_rgb_mae,
                "min_psnr": args.min_rgb_psnr,
            },
        },
    )
    if args.initialize_only:
        return manifest
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Require num_shards > 0 and 0 <= shard_index < num_shards.")

    starts, ends = _episode_bounds(dataset_root, episodes_parquet)
    stored_starts = np.load(
        args.output_dir / manifest["files"]["selected_stored_starts"],
        allow_pickle=False,
    )
    arrays = _open_arrays(args.output_dir, manifest)
    audit_path = args.output_dir / f"native_alignment_shard-{args.shard_index:03d}.jsonl"
    processed_episodes = 0
    selected_by_task: dict[int, list[tuple[int, int]]] = {}
    for selected_position, global_episode in enumerate(selected_episodes):
        task_index = int(global_episode) // TASK_EPISODE_STRIDE
        selected_by_task.setdefault(task_index, []).append(
            (selected_position, int(global_episode))
        )
    process_task_indices = (
        None
        if args.process_task_indices is None
        else {int(value) for value in args.process_task_indices}
    )
    if process_task_indices is not None and (
        not process_task_indices
        or min(process_task_indices) < 0
        or max(process_task_indices) >= len(OFFICIAL_TASK_NAMES)
    ):
        raise ValueError(
            f"process-task-index must be in [0,{len(OFFICIAL_TASK_NAMES)})."
        )

    with audit_path.open("a", encoding="utf-8") as audit_output:
        for task_index, task_episodes in sorted(selected_by_task.items()):
            if (
                process_task_indices is not None
                and task_index not in process_task_indices
            ):
                continue
            if episode_shard_index(
                task_index * TASK_EPISODE_STRIDE, args.num_shards
            ) != args.shard_index:
                continue
            task_name = OFFICIAL_TASK_NAMES[task_index]
            archive_path, downloaded = _ensure_archive(
                archive_root=args.archive_root,
                task_name=task_name,
                download_missing=args.download_missing,
                hf_repo_id=args.hf_repo_id,
                hf_revision=args.hf_revision,
            )
            try:
                with zipfile.ZipFile(archive_path) as archive:
                    members = _episode_members(archive)
                    if set(members) != set(range(CLEAN_EPISODES_PER_TASK)):
                        raise ValueError(
                            f"{archive_path} must contain episode0..episode49."
                        )
                    source_episode_order = lerobot_source_episode_order(members)
                    for selected_position, global_episode in task_episodes:
                        local_episode = global_episode % TASK_EPISODE_STRIDE
                        if not 0 <= local_episode < CLEAN_EPISODES_PER_TASK:
                            raise ValueError(
                                "Native clean-mask selection escaped the clean "
                                f"prefix: global_episode={global_episode}."
                            )
                        source_episode = source_episode_order[local_episode]
                        target_length = int(ends[global_episode] - starts[global_episode])
                        stored_start = int(stored_starts[selected_position])
                        stored_end = stored_start + target_length
                        native_path = _native_episode_path(
                            args.native_root,
                            task_name=task_name,
                            task_config=args.native_task_config,
                            local_episode=source_episode,
                        )
                        if not native_path.is_file():
                            raise FileNotFoundError(
                                f"Missing native replay episode: {native_path}"
                            )
                        with _open_zip_hdf5(
                            archive, members[source_episode]
                        ) as official_episode, _open_hdf5(native_path) as replay_episode:
                            for camera_index, raw_camera_name in enumerate(
                                RAW_CAMERA_NAMES
                            ):
                                if bool(
                                    arrays["processed"][selected_position, camera_index]
                                ):
                                    continue
                                alignment = validate_rgb_alignment(
                                    official_episode,
                                    replay_episode,
                                    camera_name=raw_camera_name,
                                    target_length=target_length,
                                    alignment_frames=args.alignment_frames,
                                    max_rgb_mae=args.max_rgb_mae,
                                    min_rgb_psnr=args.min_rgb_psnr,
                                )
                                masks = read_native_masks(
                                    replay_episode,
                                    camera_name=raw_camera_name,
                                    target_length=target_length,
                                    height=args.height,
                                    width=args.width,
                                )
                                valid = masks.reshape(target_length, -1).any(axis=1)
                                arrays["masks"][
                                    stored_start:stored_end, camera_index
                                ] = np.packbits(masks, axis=-1, bitorder="big")
                                arrays["valid"][
                                    stored_start:stored_end, camera_index
                                ] = valid
                                arrays["confidence"][
                                    stored_start:stored_end, camera_index
                                ] = valid.astype(np.float16)
                                for key in ("masks", "valid", "confidence"):
                                    arrays[key].flush()
                                arrays["processed"][
                                    selected_position, camera_index
                                ] = True
                                arrays["processed"].flush()
                                audit_output.write(
                                    json.dumps(
                                        {
                                            "global_episode": global_episode,
                                            "task_index": task_index,
                                            "task_name": task_name,
                                            "lerobot_local_episode": local_episode,
                                            "source_episode": source_episode,
                                            "episode_order": "lexicographic_source_filename",
                                            "camera": CAMERA_NAMES[camera_index],
                                            "native_hdf5": str(native_path),
                                            "valid_fraction": float(valid.mean()),
                                            "mean_area_fraction": float(masks.mean()),
                                            "rgb_alignment": alignment,
                                        }
                                    )
                                    + "\n"
                                )
                                audit_output.flush()
                        processed_episodes += 1
                        print(
                            f"[robotwin-native-mask] shard={args.shard_index}/"
                            f"{args.num_shards} task={task_name} "
                            f"episode={local_episode} done={processed_episodes}",
                            flush=True,
                        )
                        if (
                            args.max_episodes is not None
                            and processed_episodes >= args.max_episodes
                        ):
                            return _finalize_status(args.output_dir)
            finally:
                if downloaded and args.discard_downloaded:
                    archive_path.unlink(missing_ok=True)
    return _finalize_status(args.output_dir)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--episodes-parquet", type=Path)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument(
        "--native-task-config", default="demo_clean_target_mask"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--observation-offsets", type=int, nargs="+", default=[0, 16])
    parser.add_argument("--task-index", type=int, action="append", dest="task_indices")
    parser.add_argument(
        "--process-task-index",
        type=int,
        action="append",
        dest="process_task_indices",
        help=(
            "Process only these tasks while retaining the full selected-episode "
            "layout. This supports collect/export/clean one task at a time."
        ),
    )
    parser.add_argument("--one-episode-per-task", action="store_true")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--alignment-frames", type=int, default=3)
    parser.add_argument("--max-rgb-mae", type=float, default=2.0)
    parser.add_argument("--min-rgb-psnr", type=float, default=35.0)
    parser.add_argument("--initialize-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--download-missing", action="store_true")
    parser.add_argument("--discard-downloaded", action="store_true")
    parser.add_argument("--hf-repo-id", default=OFFICIAL_HF_REPO_ID)
    parser.add_argument("--hf-revision", default=OFFICIAL_HF_REVISION)
    return parser


def main() -> int:
    args = _parser().parse_args()
    args.output_dir = args.output_dir.resolve()
    args.archive_root = args.archive_root.resolve()
    args.native_root = args.native_root.resolve()
    manifest = export(args)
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
