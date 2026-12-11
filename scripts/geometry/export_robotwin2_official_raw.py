#!/usr/bin/env python3
"""Stream official RoboTwin 2.0 HDF5 archives into target_geometry_v1."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Iterable, Sequence
import zipfile

import numpy as np


CAMERA_NAMES = ("head", "left_wrist", "right_wrist")
RAW_CAMERA_NAMES = ("head_camera", "left_camera", "right_camera")
AGENT_ANCHOR_NAMES = ("left_end_effector", "right_end_effector")
OFFICIAL_TASK_NAMES = (
    "adjust_bottle",
    "beat_block_hammer",
    "blocks_ranking_rgb",
    "blocks_ranking_size",
    "click_alarmclock",
    "click_bell",
    "dump_bin_bigbin",
    "grab_roller",
    "handover_block",
    "handover_mic",
    "hanging_mug",
    "lift_pot",
    "move_can_pot",
    "move_pillbottle_pad",
    "move_playingcard_away",
    "move_stapler_pad",
    "open_laptop",
    "open_microwave",
    "pick_diverse_bottles",
    "pick_dual_bottles",
    "place_a2b_left",
    "place_a2b_right",
    "place_bread_basket",
    "place_bread_skillet",
    "place_burger_fries",
    "place_can_basket",
    "place_cans_plasticbox",
    "place_container_plate",
    "place_dual_shoes",
    "place_empty_cup",
    "place_fan",
    "place_mouse_pad",
    "place_object_basket",
    "place_object_scale",
    "place_object_stand",
    "place_phone_stand",
    "place_shoe",
    "press_stapler",
    "put_bottles_dustbin",
    "put_object_cabinet",
    "rotate_qrcode",
    "scan_object",
    "shake_bottle",
    "shake_bottle_horizontally",
    "stack_blocks_three",
    "stack_blocks_two",
    "stack_bowls_three",
    "stack_bowls_two",
    "stamp_seal",
    "turn_switch",
)
DEFAULT_VARIANTS = (("clean", 50), ("randomized", 500))
IMAGE_SIZES_HW = ((480, 640), (480, 640), (480, 640))


OFFICIAL_HF_REPO_ID = "TianxingChen/RoboTwin2.0"
OFFICIAL_HF_REVISION = "e04cff1cbafc6fdec60db9c35b476f20739289a1"


def _read_info(dataset_root: Path) -> dict[str, Any]:
    path = dataset_root / "meta" / "info.json"
    if not path.is_file():
        raise FileNotFoundError(f"RoboTwin metadata not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    for key in ("total_frames", "total_episodes"):
        if key not in payload:
            raise ValueError(f"RoboTwin info is missing {key!r}: {path}")
    return payload


def _find_episodes_parquet(dataset_root: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Episode metadata parquet not found: {explicit}")
        return explicit
    candidates = sorted((dataset_root / "meta" / "episodes").glob("**/*.parquet"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            "Expected one meta/episodes parquet in the unified dataset; found "
            f"{len(candidates)}. Re-run download_robotwin2_all_tasks.sh or pass "
            "--episodes-parquet explicitly."
        )
    return candidates[0]


def _episode_bounds(
    dataset_root: Path,
    episodes_parquet: Path | None,
) -> tuple[np.ndarray, np.ndarray]:
    try:
        import pandas as pd
    except ImportError as error:
        raise RuntimeError("pandas/pyarrow are required to read LeRobot metadata.") from error
    info = _read_info(dataset_root)
    table = pd.read_parquet(
        _find_episodes_parquet(dataset_root, episodes_parquet),
        columns=[
            "episode_index",
            "dataset_from_index",
            "dataset_to_index",
            "length",
        ],
    ).sort_values("episode_index")
    episode_index = table["episode_index"].to_numpy(dtype=np.int64)
    if not np.array_equal(episode_index, np.arange(len(table), dtype=np.int64)):
        raise ValueError("LeRobot episode_index must be contiguous and zero based.")
    starts = table["dataset_from_index"].to_numpy(dtype=np.int64)
    ends = table["dataset_to_index"].to_numpy(dtype=np.int64)
    lengths = table["length"].to_numpy(dtype=np.int64)
    if (
        len(table) != int(info["total_episodes"])
        or int(starts[0]) != 0
        or int(ends[-1]) != int(info["total_frames"])
        or np.any(ends - starts != lengths)
        or np.any(starts[1:] != ends[:-1])
    ):
        raise ValueError("LeRobot episode bounds do not exactly cover meta/info.json.")
    return starts, ends


def _archive_relative_path(task: str, variant: str, count: int) -> str:

    return f"dataset/{task}/aloha-agilex_{variant}_{count}.zip"


def _resolve_local_archive(
    archive_root: Path,
    *,
    task: str,
    variant: str,
    count: int,
) -> Path:
    filename = f"aloha-agilex_{variant}_{count}.zip"
    candidates = (
        archive_root / task / filename,
        archive_root / f"{task}_{variant}.zip",
        archive_root / filename,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def _download_archive(
    destination: Path,
    *,
    repo_id: str,
    revision: str,
    relative_path: str,
) -> None:
    """Download one archive through the resumable HF cache and install it atomically."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as error:
        raise RuntimeError(
            "huggingface_hub is required for resumable RoboTwin downloads."
        ) from error

    print(
        f"Downloading hf://datasets/{repo_id}@{revision}/{relative_path} "
        f"-> {destination}",
        flush=True,
    )
    cached = Path(
        hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
            filename=relative_path,
        )
    )
    cached_blob = cached.resolve(strict=True)
    temporary = destination.with_name(f".{destination.name}.install-{os.getpid()}")
    try:
        if temporary.exists():
            raise FileExistsError(f"Stale atomic-install file exists: {temporary}")
        try:
            os.link(cached_blob, temporary)
        except OSError:
            shutil.copyfile(cached_blob, temporary)
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _episode_members(archive: zipfile.ZipFile) -> dict[int, str]:
    result: dict[int, str] = {}
    for name in archive.namelist():
        basename = name.rsplit("/", 1)[-1]
        if not (basename.startswith("episode") and basename.endswith(".hdf5")):
            continue
        number = basename[len("episode") : -len(".hdf5")]
        if number.isdigit() and "/data/" in name:
            result[int(number)] = name
    return result


def lerobot_source_episode_order(members: dict[int, str]) -> list[int]:
    """Return the source episode order used by the public LeRobot converter."""

    return [
        episode
        for episode, _ in sorted(
            members.items(), key=lambda item: item[1]
        )
    ]


def read_official_raw_episode(
    archive: zipfile.ZipFile,
    member: str,
    *,
    target_length: int,
    output_image_sizes_hw: Sequence[Sequence[int]] = IMAGE_SIZES_HW,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read only K/T and bimanual XYZ from one compressed raw HDF5 episode."""

    try:
        import h5py
    except ImportError as error:
        raise RuntimeError("h5py is required for official RoboTwin raw archives.") from error
    with archive.open(member) as handle:
        payload = io.BytesIO(handle.read())
    with h5py.File(payload, "r") as episode:
        raw_lengths = []
        intrinsics = []
        extrinsics = []
        raw_image_sizes = []
        for camera_name in RAW_CAMERA_NAMES:
            prefix = f"observation/{camera_name}"
            for required in (
                f"{prefix}/intrinsic_cv",
                f"{prefix}/extrinsic_cv",
                f"{prefix}/rgb",
            ):
                if required not in episode:
                    raise KeyError(f"Raw RoboTwin episode is missing {required}: {member}")
            intrinsic = np.asarray(episode[f"{prefix}/intrinsic_cv"], dtype=np.float32)
            extrinsic_3x4 = np.asarray(episode[f"{prefix}/extrinsic_cv"], dtype=np.float32)
            try:
                from PIL import Image

                encoded_rgb = bytes(episode[f"{prefix}/rgb"][0])
                with Image.open(io.BytesIO(encoded_rgb)) as image:
                    raw_image_sizes.append((int(image.height), int(image.width)))
            except Exception as error:
                raise ValueError(
                    f"Cannot determine exact raw RGB size for {prefix} in {member}: {error}"
                ) from error
            raw_lengths.extend((len(intrinsic), len(extrinsic_3x4)))
            intrinsics.append(intrinsic)
            extrinsic = np.zeros((len(extrinsic_3x4), 4, 4), dtype=np.float32)
            extrinsic[:, :3] = extrinsic_3x4
            extrinsic[:, 3, 3] = 1.0
            extrinsics.append(extrinsic)
        agent_positions = []
        for key in ("endpose/left_endpose", "endpose/right_endpose"):
            if key not in episode:
                raise KeyError(f"Raw RoboTwin episode is missing {key}: {member}")
            pose = np.asarray(episode[key], dtype=np.float32)
            if pose.ndim != 2 or pose.shape[1] < 3:
                raise ValueError(f"{key} must be [F,>=3], got {pose.shape} in {member}.")
            raw_lengths.append(len(pose))
            agent_positions.append(pose[:, :3])
    if len(set(raw_lengths)) != 1:
        raise ValueError(f"Raw K/T/endpose lengths disagree in {member}: {raw_lengths}")
    raw_length = raw_lengths[0]
    if raw_length - int(target_length) not in (0, 1):
        raise ValueError(
            f"Raw/LeRobot length mismatch in {member}: raw={raw_length}, "
            f"target={target_length}; only the converter's optional final-frame "
            "drop is accepted."
        )
    intrinsics_array = np.stack(intrinsics, axis=1)[:target_length]
    output_sizes = np.asarray(output_image_sizes_hw, dtype=np.float32)
    raw_sizes = np.asarray(raw_image_sizes, dtype=np.float32)
    if output_sizes.shape != (3, 2) or raw_sizes.shape != (3, 2):
        raise ValueError("Raw/output image sizes must both be [3,2] in H,W order.")
    scale_y = output_sizes[:, 0] / raw_sizes[:, 0]
    scale_x = output_sizes[:, 1] / raw_sizes[:, 1]
    intrinsics_array[:, :, 0, :] *= scale_x[None, :, None]
    intrinsics_array[:, :, 1, :] *= scale_y[None, :, None]
    extrinsics_array = np.stack(extrinsics, axis=1)[:target_length]
    agent_array = np.stack(agent_positions, axis=1)[:target_length]
    view_valid = np.isfinite(intrinsics_array).all(axis=(-2, -1)) & np.isfinite(
        extrinsics_array
    ).all(axis=(-2, -1))
    agent_valid = np.isfinite(agent_array).all(axis=-1)
    if not bool(view_valid.all() and agent_valid.all()):
        raise ValueError(f"Official raw calibration/endpose contains non-finite values: {member}")
    expected_k_row = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    expected_t_row = np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    if not np.allclose(intrinsics_array[..., 2, :], expected_k_row, atol=1e-5):
        raise ValueError(f"Invalid OpenCV intrinsic homogeneous row in {member}.")
    if np.any(intrinsics_array[..., 0, 0] <= 0) or np.any(
        intrinsics_array[..., 1, 1] <= 0
    ):
        raise ValueError(f"Non-positive focal length in {member}.")
    if not np.allclose(extrinsics_array[..., 3, :], expected_t_row, atol=1e-5):
        raise ValueError(f"Invalid world-to-camera homogeneous row in {member}.")
    return intrinsics_array, extrinsics_array, view_valid, agent_array


def inspect_raw_archive(path: Path, *, expected_episodes: int) -> dict[str, Any]:
    with zipfile.ZipFile(path) as archive:
        members = _episode_members(archive)
        expected = set(range(expected_episodes))
        if set(members) != expected:
            missing = sorted(expected - set(members))[:10]
            extra = sorted(set(members) - expected)[:10]
            raise ValueError(
                f"Archive episode numbering mismatch: missing={missing}, extra={extra}."
            )


        first_member = members[0]
        try:
            import h5py
        except ImportError as error:
            raise RuntimeError("h5py is required for raw archive inspection.") from error
        with archive.open(first_member) as handle, h5py.File(
            io.BytesIO(handle.read()), "r"
        ) as episode:
            first_length = int(episode["observation/head_camera/intrinsic_cv"].shape[0])
        k, t, valid, agents = read_official_raw_episode(
            archive, first_member, target_length=first_length
        )
    return {
        "archive": str(path),
        "episodes": expected_episodes,
        "first_episode_frames": first_length,
        "intrinsics_shape": list(k.shape),
        "world_to_camera_shape": list(t.shape),
        "view_valid_fraction": float(valid.mean()),
        "agent_positions_shape": list(agents.shape),
        "contains_sensor_depth": False,
    }


def export_official_raw_geometry(
    *,
    dataset_root: Path,
    archive_root: Path,
    output_dir: Path,
    episodes_parquet: Path | None = None,
    task_names: Sequence[str] = OFFICIAL_TASK_NAMES,
    task_indices: Sequence[int] | None = None,
    variant_specs: Sequence[tuple[str, int]] = DEFAULT_VARIANTS,
    task_episode_stride: int | None = None,
    variant_offsets: dict[str, int] | None = None,
    observation_offsets: Sequence[int] = (0, 32),
    download_missing: bool = False,
    discard_downloaded: bool = False,
    hf_repo_id: str = OFFICIAL_HF_REPO_ID,
    hf_revision: str = OFFICIAL_HF_REVISION,
) -> Path:
    info = _read_info(dataset_root)
    starts, ends = _episode_bounds(dataset_root, episodes_parquet)
    selected_task_indices = (
        list(range(len(task_names)))
        if task_indices is None
        else sorted({int(value) for value in task_indices})
    )
    if (
        not selected_task_indices
        or selected_task_indices[0] < 0
        or selected_task_indices[-1] >= len(task_names)
    ):
        raise ValueError(
            f"task_indices must be a non-empty subset of [0,{len(task_names)}), "
            f"got {selected_task_indices}."
        )
    selected_episodes = len(selected_task_indices) * sum(
        count for _, count in variant_specs
    )
    if task_episode_stride is None:
        task_episode_stride = sum(count for _, count in variant_specs)
    if variant_offsets is None:
        cursor = 0
        variant_offsets = {}
        for variant, count in variant_specs:
            variant_offsets[variant] = cursor
            cursor += count
    expected_dataset_episodes = len(task_names) * int(task_episode_stride)
    if len(starts) != expected_dataset_episodes:
        raise ValueError(
            f"Task stride contract expects {expected_dataset_episodes} episodes, "
            f"dataset has {len(starts)}."
        )
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite geometry output: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=output_dir.parent)
    )
    total_frames = int(info["total_frames"])
    try:
        intrinsics = np.lib.format.open_memmap(
            temporary / "intrinsics.npy",
            mode="w+",
            dtype=np.float32,
            shape=(total_frames, 3, 3, 3),
        )
        world_to_camera = np.lib.format.open_memmap(
            temporary / "world_to_camera.npy",
            mode="w+",
            dtype=np.float32,
            shape=(total_frames, 3, 4, 4),
        )
        view_valid = np.lib.format.open_memmap(
            temporary / "view_valid.npy",
            mode="w+",
            dtype=np.bool_,
            shape=(total_frames, 3),
        )
        agent_positions = np.lib.format.open_memmap(
            temporary / "agent_positions_world.npy",
            mode="w+",
            dtype=np.float32,
            shape=(total_frames, 2, 3),
        )
        agent_valid = np.lib.format.open_memmap(
            temporary / "agent_position_valid.npy",
            mode="w+",
            dtype=np.bool_,
            shape=(total_frames, 2),
        )


        intrinsics[:] = 0.0
        intrinsics[..., 2, 2] = 1.0
        world_to_camera[:] = 0.0
        world_to_camera[..., 3, 3] = 1.0
        view_valid[:] = False
        agent_positions[:] = 0.0
        agent_valid[:] = False
        episode_geometry_valid = np.zeros(len(starts), dtype=np.bool_)
        source_records = []
        for task_index in selected_task_indices:
            task = task_names[task_index]
            for variant, count in variant_specs:
                if variant not in variant_offsets:
                    raise ValueError(f"Missing global episode offset for variant {variant!r}.")
                archive_path = _resolve_local_archive(
                    archive_root,
                    task=task,
                    variant=variant,
                    count=count,
                )
                downloaded_here = False
                if not archive_path.is_file():
                    if not download_missing:
                        raise FileNotFoundError(
                            f"Missing official raw archive: {archive_path}. Pass "
                            "--download-missing to stream it from Hugging Face."
                        )
                    _download_archive(
                        archive_path,
                        repo_id=hf_repo_id,
                        revision=hf_revision,
                        relative_path=_archive_relative_path(
                            task, variant, count
                        ),
                    )
                    downloaded_here = True
                print(
                    f"Processing task={task} variant={variant} archive={archive_path}",
                    flush=True,
                )
                with zipfile.ZipFile(archive_path) as archive:
                    members = _episode_members(archive)
                    if set(members) != set(range(count)):
                        raise ValueError(
                            f"{archive_path} must contain episode0..episode{count - 1}."
                        )
                    source_episode_order = lerobot_source_episode_order(members)
                    for local_episode, source_episode in enumerate(
                        source_episode_order
                    ):
                        global_episode = (
                            task_index * int(task_episode_stride)
                            + int(variant_offsets[variant])
                            + local_episode
                        )
                        start = int(starts[global_episode])
                        end = int(ends[global_episode])
                        k, t, camera_valid, anchors = read_official_raw_episode(
                            archive,
                            members[source_episode],
                            target_length=end - start,
                        )
                        frame_slice = slice(start, end)
                        intrinsics[frame_slice] = k
                        world_to_camera[frame_slice] = t
                        view_valid[frame_slice] = camera_valid
                        agent_positions[frame_slice] = anchors
                        agent_valid[frame_slice] = np.isfinite(anchors).all(axis=-1)
                        episode_geometry_valid[global_episode] = True
                source_records.append(
                    {
                        "task": task,
                        "variant": variant,
                        "episodes": count,
                        "archive_name": archive_path.name,
                        "episode_order": "lexicographic_source_filename",
                    }
                )
                if downloaded_here and discard_downloaded:
                    archive_path.unlink()
                    print(f"Released downloaded archive {archive_path}", flush=True)
        if int(episode_geometry_valid.sum()) != selected_episodes:
            raise RuntimeError(
                "Internal task-subset coverage mismatch: expected "
                f"{selected_episodes} episodes, exported "
                f"{int(episode_geometry_valid.sum())}."
            )
        for array in (
            intrinsics,
            world_to_camera,
            view_valid,
            agent_positions,
            agent_valid,
        ):
            array.flush()
        del intrinsics, world_to_camera, view_valid, agent_positions, agent_valid
        np.save(temporary / "episode_starts.npy", starts.astype(np.int64))
        np.save(temporary / "episode_ends.npy", ends.astype(np.int64))
        np.save(
            temporary / "episode_geometry_valid.npy",
            episode_geometry_valid,
        )
        source_digest = hashlib.sha256(
            json.dumps(source_records, sort_keys=True).encode("utf-8")
        ).hexdigest()
        manifest = {
            "format": "target_geometry_v1",
            "status": "complete",
            "coordinate_convention": "opencv_x_right_y_down_z_forward",
            "extrinsic_convention": "world_to_camera",
            "num_frames": total_frames,
            "num_cameras": 3,
            "num_episodes": int(info["total_episodes"]),
            "camera_names": list(CAMERA_NAMES),
            "agent_anchor_names": list(AGENT_ANCHOR_NAMES),
            "observation_offsets": [int(value) for value in observation_offsets],
            "image_sizes_hw": [list(value) for value in IMAGE_SIZES_HW],
            "files": {
                "intrinsics": "intrinsics.npy",
                "world_to_camera": "world_to_camera.npy",
                "view_valid": "view_valid.npy",
                "agent_positions_world": "agent_positions_world.npy",
                "agent_position_valid": "agent_position_valid.npy",
                "episode_starts": "episode_starts.npy",
                "episode_ends": "episode_ends.npy",
                "episode_geometry_valid": "episode_geometry_valid.npy",
            },
            "platform": "robotwin2.0",
            "source_format": "robotwin2_official_raw_hdf5_v1",
            "source_repo_id": hf_repo_id,
            "source_revision": hf_revision,
            "source_records_sha256": source_digest,
            "source_records": source_records,
            "selected_task_indices": selected_task_indices,
            "selected_task_names": [task_names[index] for index in selected_task_indices],
            "coverage": {
                "selected_episodes": int(episode_geometry_valid.sum()),
                "total_episodes": int(len(episode_geometry_valid)),
                "fraction": float(episode_geometry_valid.mean()),
                "mode": (
                    "full"
                    if bool(episode_geometry_valid.all())
                    else "explicit_partial"
                ),
            },
            "contains_sensor_depth": False,
            "episode_alignment": "lexicographic_source_filename_order",
            "frame_alignment": "take_first_lerobot_length_raw_minus_target_in_0_1",
            "calibration_policy": "official_raw_exact_no_estimation_no_identity_fallback",
        }
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )


        from gae_wam.datasets.lerobot.target_geometry import TargetGeometrySidecar

        TargetGeometrySidecar(temporary)
        os.replace(temporary, output_dir)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return output_dir


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    inspect_parser = subparsers.add_parser("inspect-archive")
    inspect_parser.add_argument("--archive", type=Path, required=True)
    inspect_parser.add_argument("--expected-episodes", type=int, required=True)

    export_parser = subparsers.add_parser("export")
    export_parser.add_argument("--dataset-root", type=Path, required=True)
    export_parser.add_argument("--episodes-parquet", type=Path)
    export_parser.add_argument("--archive-root", type=Path, required=True)
    export_parser.add_argument("--output-dir", type=Path, required=True)
    export_parser.add_argument(
        "--observation-offsets", type=int, nargs="+", default=[0, 16]
    )
    export_parser.add_argument(
        "--variants",
        choices=("clean", "full"),
        default="clean",
        help="Clean exports 2,500 covered episodes; full adds 25,000 randomized episodes.",
    )
    export_parser.add_argument(
        "--task-index",
        type=int,
        action="append",
        dest="task_indices",
        help=(
            "Export only these global RoboTwin task indices while retaining the "
            "full unified-dataset frame layout. May be repeated."
        ),
    )
    export_parser.add_argument("--download-missing", action="store_true")
    export_parser.add_argument(
        "--discard-downloaded",
        action="store_true",
        help="Delete only archives downloaded by this invocation after validation.",
    )
    export_parser.add_argument(
        "--hf-repo-id", default=OFFICIAL_HF_REPO_ID
    )
    export_parser.add_argument("--hf-revision", default=OFFICIAL_HF_REVISION)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.command == "inspect-archive":
        print(
            json.dumps(
                inspect_raw_archive(
                    args.archive, expected_episodes=args.expected_episodes
                ),
                indent=2,
            )
        )
        return 0
    selected_variants = (
        DEFAULT_VARIANTS if args.variants == "full" else (DEFAULT_VARIANTS[0],)
    )
    output = export_official_raw_geometry(
        dataset_root=args.dataset_root,
        episodes_parquet=args.episodes_parquet,
        archive_root=args.archive_root,
        output_dir=args.output_dir,
        variant_specs=selected_variants,
        task_indices=args.task_indices,
        task_episode_stride=550,
        variant_offsets={"clean": 0, "randomized": 50},
        observation_offsets=args.observation_offsets,
        download_missing=args.download_missing,
        discard_downloaded=args.discard_downloaded,
        hf_repo_id=args.hf_repo_id,
        hf_revision=args.hf_revision,
    )
    print(f"Wrote validated RoboTwin geometry sidecar to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
