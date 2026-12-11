#!/usr/bin/env python3
"""Audit a RoboTwin task's official/replayed RGB alignment without mutation."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any
import zipfile

from scripts.geometry.export_robotwin2_official_raw import (
    OFFICIAL_TASK_NAMES,
    RAW_CAMERA_NAMES,
    _episode_bounds,
    _episode_members,
    _resolve_local_archive,
    lerobot_source_episode_order,
)
from scripts.mask.export_robotwin2_native_target_masks import (
    _alignment_frame_indices,
    _decode_jpeg,
    _native_episode_path,
    _open_hdf5,
    _open_zip_hdf5,
    rgb_alignment_metrics,
)
from scripts.mask.generate_robotwin2_sam3_masks import (
    CAMERA_NAMES,
    CLEAN_EPISODES_PER_TASK,
    TASK_EPISODE_STRIDE,
    _find_episodes_parquet,
    _write_json_atomic,
)


FORMAT = "robotwin_native_rgb_alignment_task_audit_v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bound_file(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _camera_metrics(
    official_episode: Any,
    replay_episode: Any,
    *,
    raw_camera_name: str,
    camera_name: str,
    target_length: int,
    alignment_frames: int,
    max_rgb_mae: float,
    min_rgb_psnr: float,
) -> dict[str, Any]:
    key = f"observation/{raw_camera_name}/rgb"
    if key not in official_episode or key not in replay_episode:
        raise KeyError(f"Missing RGB dataset {key!r} during replay alignment")
    official = official_episode[key]
    replay = replay_episode[key]
    lengths = {"official": len(official), "replay": len(replay)}
    for label, length in lengths.items():
        if length - target_length not in (0, 1):
            raise ValueError(
                f"{label} RGB length mismatch for {raw_camera_name}: "
                f"raw={length}, target={target_length}"
            )

    per_frame: list[dict[str, Any]] = []
    for frame_index in _alignment_frame_indices(target_length, alignment_frames):
        metrics = rgb_alignment_metrics(
            _decode_jpeg(official[int(frame_index)]),
            _decode_jpeg(replay[int(frame_index)]),
        )
        per_frame.append({"frame": int(frame_index), **metrics})
    worst_mae = max(row["mae"] for row in per_frame)
    worst_psnr = min(row["psnr"] for row in per_frame)
    reasons: list[str] = []
    if worst_mae > max_rgb_mae:
        reasons.append("rgb_mae_above_threshold")
    if worst_psnr < min_rgb_psnr:
        reasons.append("rgb_psnr_below_threshold")
    return {
        "camera": camera_name,
        "raw_camera": raw_camera_name,
        "status": "FAIL" if reasons else "PASS",
        "failure_reasons": reasons,
        "lengths": lengths,
        "sampled_frames": len(per_frame),
        "worst_mae": worst_mae,
        "worst_psnr": worst_psnr,
        "per_frame": per_frame,
    }


def audit(args: argparse.Namespace) -> dict[str, Any]:
    dataset_root = args.dataset_root.resolve()
    archive_root = args.archive_root.resolve()
    native_root = args.native_root.resolve()
    if not 0 <= args.task_index < len(OFFICIAL_TASK_NAMES):
        raise ValueError(f"task-index must be in [0,{len(OFFICIAL_TASK_NAMES)})")
    task_name = OFFICIAL_TASK_NAMES[args.task_index]
    if args.task_name is not None and args.task_name != task_name:
        raise ValueError(
            f"task index/name mismatch: {args.task_index} is {task_name!r}, "
            f"not {args.task_name!r}"
        )

    episodes_parquet = _find_episodes_parquet(dataset_root, args.episodes_parquet)
    starts, ends = _episode_bounds(dataset_root, episodes_parquet)
    archive_path = _resolve_local_archive(
        archive_root,
        task=task_name,
        variant="clean",
        count=CLEAN_EPISODES_PER_TASK,
    )
    archive_binding = _bound_file(archive_path)
    replay_manifest_path = (
        native_root
        / task_name
        / args.native_task_config
        / "native_replay_manifest.json"
    )
    replay_manifest_binding = _bound_file(replay_manifest_path)

    requested = min(args.episodes, CLEAN_EPISODES_PER_TASK)
    episode_rows: list[dict[str, Any]] = []
    failure_reasons: Counter[str] = Counter()
    failed_cameras: Counter[str] = Counter()
    with zipfile.ZipFile(archive_path) as archive:
        members = _episode_members(archive)
        if set(members) != set(range(CLEAN_EPISODES_PER_TASK)):
            raise ValueError(f"{archive_path} must contain episode0..episode49")
        source_episode_order = lerobot_source_episode_order(members)
        for local_episode in range(requested):
            source_episode = source_episode_order[local_episode]
            global_episode = args.task_index * TASK_EPISODE_STRIDE + local_episode
            target_length = int(ends[global_episode] - starts[global_episode])
            native_path = _native_episode_path(
                native_root,
                task_name=task_name,
                task_config=args.native_task_config,
                local_episode=source_episode,
            )
            row: dict[str, Any] = {
                "lerobot_local_episode": local_episode,
                "global_episode": global_episode,
                "source_episode": source_episode,
                "episode_order": "lexicographic_source_filename",
                "target_length": target_length,
                "native_hdf5": str(native_path),
                "cameras": [],
            }
            try:
                if not native_path.is_file():
                    raise FileNotFoundError(native_path)
                with _open_zip_hdf5(
                    archive, members[source_episode]
                ) as official_episode, _open_hdf5(native_path) as replay_episode:
                    for raw_camera_name, camera_name in zip(
                        RAW_CAMERA_NAMES, CAMERA_NAMES, strict=True
                    ):
                        camera = _camera_metrics(
                            official_episode,
                            replay_episode,
                            raw_camera_name=raw_camera_name,
                            camera_name=camera_name,
                            target_length=target_length,
                            alignment_frames=args.alignment_frames,
                            max_rgb_mae=args.max_rgb_mae,
                            min_rgb_psnr=args.min_rgb_psnr,
                        )
                        row["cameras"].append(camera)
                        for reason in camera["failure_reasons"]:
                            failure_reasons[reason] += 1
                            failed_cameras[camera_name] += 1
                row["status"] = (
                    "PASS"
                    if all(camera["status"] == "PASS" for camera in row["cameras"])
                    else "FAIL"
                )
                row["failure_reasons"] = sorted(
                    {
                        reason
                        for camera in row["cameras"]
                        for reason in camera["failure_reasons"]
                    }
                )
            except Exception as error:
                row["status"] = "FAIL"
                row["failure_reasons"] = ["alignment_input_or_schema_failure"]
                row["exception"] = f"{type(error).__name__}: {error}"
                failure_reasons["alignment_input_or_schema_failure"] += 1
            episode_rows.append(row)

    passed = sum(row["status"] == "PASS" for row in episode_rows)
    failed = len(episode_rows) - passed
    status = "PASS" if failed == 0 and len(episode_rows) == requested else "FAIL"
    report: dict[str, Any] = {
        "format": FORMAT,
        "status": status,
        "failure_taxonomy": (
            [] if status == "PASS" else ["full_replay_rgb_alignment_failure"]
        ),
        "purpose": (
            "Preserve the complete task-level denominator before applying a "
            "preregistered GeoEffect fallback."
        ),
        "task": {"index": args.task_index, "name": task_name},
        "dataset": {
            "root": str(dataset_root),
            "episodes_parquet": str(episodes_parquet.resolve()),
            "task_stride": TASK_EPISODE_STRIDE,
            "requested_episodes": requested,
        },
        "native_replay": {
            "root": str(native_root),
            "task_config": args.native_task_config,
            "manifest": replay_manifest_binding,
        },
        "official_archive": archive_binding,
        "alignment_gate": {
            "sampled_frames_per_episode_camera": args.alignment_frames,
            "max_rgb_mae": args.max_rgb_mae,
            "min_rgb_psnr": args.min_rgb_psnr,
            "all_episode_camera_pairs_must_pass": True,
        },
        "summary": {
            "eligible_episodes": passed,
            "failed_episodes": failed,
            "total_episodes": len(episode_rows),
            "eligible_fraction": passed / len(episode_rows) if episode_rows else 0.0,
            "failure_reasons": dict(sorted(failure_reasons.items())),
            "failed_camera_occurrences": dict(sorted(failed_cameras.items())),
        },
        "episodes": episode_rows,
    }
    bound_protocols = []
    for path in args.protocol:
        bound_protocols.append(_bound_file(path.resolve()))
    if bound_protocols:
        report["bound_protocols"] = bound_protocols
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--native-task-config", default="demo_clean_target_mask")
    parser.add_argument("--task-index", type=int, required=True)
    parser.add_argument("--task-name")
    parser.add_argument("--episodes-parquet", type=Path)
    parser.add_argument("--episodes", type=int, default=CLEAN_EPISODES_PER_TASK)
    parser.add_argument("--alignment-frames", type=int, default=3)
    parser.add_argument("--max-rgb-mae", type=float, default=2.0)
    parser.add_argument("--min-rgb-psnr", type=float, default=35.0)
    parser.add_argument("--protocol", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expect-status", choices=("PASS", "FAIL"))
    return parser


def main() -> None:
    args = _parser().parse_args()
    if not 1 <= args.episodes <= CLEAN_EPISODES_PER_TASK:
        raise ValueError(f"episodes must be in [1,{CLEAN_EPISODES_PER_TASK}]")
    report = audit(args)
    _write_json_atomic(args.output, report)
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    print(f"[robotwin-rgb-alignment-audit] {report['status']} {args.output}")
    if args.expect_status is not None and report["status"] != args.expect_status:
        raise SystemExit(2)
    if args.expect_status is None and report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
