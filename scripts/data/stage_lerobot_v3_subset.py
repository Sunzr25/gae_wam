#!/usr/bin/env python3
"""Stage selected LeRobot v3 episodes and training auxiliaries locally."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


@dataclass(frozen=True)
class CopyEntry:
    source: Path
    relative_destination: Path
    size_bytes: int


def _parse_int_csv(value: str) -> list[int]:
    values = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not values or values[0] < 0:
        raise argparse.ArgumentTypeError("task indices must be non-negative integers")
    return values


def _parse_copy_tree(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("copy-tree must use LABEL=/absolute/source/path")
    label, source = value.split("=", 1)
    label = label.strip()
    relative = PurePosixPath(label)
    if not label or relative.is_absolute() or ".." in relative.parts:
        raise argparse.ArgumentTypeError(f"invalid destination label: {label!r}")
    return label, Path(source).expanduser().resolve()


def _read_episode_columns(meta_dir: Path, columns: list[str]) -> dict[str, list[Any]]:
    paths = sorted(meta_dir.glob("*/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no episode metadata parquet files under {meta_dir}")
    tables = [pq.read_table(path, columns=columns) for path in paths]
    table = tables[0] if len(tables) == 1 else pa.concat_tables(tables)
    return table.to_pydict()


def _add_entry(
    entries: dict[Path, CopyEntry], source: Path, relative_destination: Path
) -> None:
    source = source.resolve()
    if not source.is_file():
        raise FileNotFoundError(f"required staging input is missing: {source}")
    entry = CopyEntry(source, relative_destination, source.stat().st_size)
    previous = entries.get(relative_destination)
    if previous is not None and previous != entry:
        raise ValueError(f"two inputs map to {relative_destination}")
    entries[relative_destination] = entry


def _build_plan(
    dataset_source: Path,
    dataset_label: str,
    task_indices: list[int],
    period: int,
    keep_first: int,
    copy_trees: list[tuple[str, Path]],
) -> tuple[list[CopyEntry], list[int], list[str]]:
    info_path = dataset_source / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"LeRobot info.json is missing: {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if period <= 0 or keep_first <= 0 or keep_first > period:
        raise ValueError("period and keep-first do not define a valid prefix selector")

    selected_episodes = [
        task_index * period + offset
        for task_index in task_indices
        for offset in range(keep_first)
    ]
    total_episodes = int(info["total_episodes"])
    if selected_episodes[-1] >= total_episodes:
        raise ValueError(
            f"selected episode {selected_episodes[-1]} exceeds total_episodes={total_episodes}"
        )

    video_keys = sorted(
        key
        for key, feature in info["features"].items()
        if isinstance(feature, dict) and feature.get("dtype") == "video"
    )
    columns = ["episode_index", "data/chunk_index", "data/file_index"]
    for video_key in video_keys:
        columns.extend(
            [
                f"videos/{video_key}/chunk_index",
                f"videos/{video_key}/file_index",
            ]
        )
    episode_columns = _read_episode_columns(dataset_source / "meta" / "episodes", columns)
    row_by_episode: dict[int, int] = {}
    for row_index, episode_index in enumerate(episode_columns["episode_index"]):
        episode_index = int(episode_index)
        if episode_index in row_by_episode:
            raise ValueError(f"duplicate episode metadata for episode {episode_index}")
        row_by_episode[episode_index] = row_index
    missing = sorted(set(selected_episodes).difference(row_by_episode))
    if missing:
        raise ValueError(f"selected episodes missing from metadata: {missing[:10]}")

    entries: dict[Path, CopyEntry] = {}
    dataset_prefix = Path(dataset_label)
    for source in sorted((dataset_source / "meta").rglob("*")):
        if source.is_file():
            _add_entry(
                entries, source, dataset_prefix / source.relative_to(dataset_source)
            )

    data_template = str(info["data_path"])
    video_template = str(info["video_path"])
    for episode_index in selected_episodes:
        row = row_by_episode[episode_index]
        data_relative = Path(
            data_template.format(
                chunk_index=int(episode_columns["data/chunk_index"][row]),
                file_index=int(episode_columns["data/file_index"][row]),
            )
        )
        _add_entry(entries, dataset_source / data_relative, dataset_prefix / data_relative)
        for video_key in video_keys:
            video_relative = Path(
                video_template.format(
                    video_key=video_key,
                    chunk_index=int(
                        episode_columns[f"videos/{video_key}/chunk_index"][row]
                    ),
                    file_index=int(
                        episode_columns[f"videos/{video_key}/file_index"][row]
                    ),
                )
            )
            _add_entry(
                entries, dataset_source / video_relative, dataset_prefix / video_relative
            )

    for label, source_root in copy_trees:
        if not source_root.is_dir():
            raise FileNotFoundError(f"auxiliary tree is missing: {source_root}")
        for source in sorted(source_root.rglob("*")):
            if source.is_file():
                _add_entry(entries, source, Path(label) / source.relative_to(source_root))

    plan = sorted(entries.values(), key=lambda item: str(item.relative_destination))
    return plan, selected_episodes, video_keys


def _copy_atomic(entry: CopyEntry, stage_root: Path) -> tuple[bool, int]:
    destination = stage_root / entry.relative_destination
    if destination.is_file() and destination.stat().st_size == entry.size_bytes:
        return False, entry.size_bytes
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.stage-{os.getpid()}-{time.monotonic_ns()}"
    )
    try:
        shutil.copy2(entry.source, temporary)
        if temporary.stat().st_size != entry.size_bytes:
            raise OSError(f"staged size mismatch for {entry.source}")
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return True, entry.size_bytes


def _write_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-source", type=Path, required=True)
    parser.add_argument("--stage-root", type=Path, required=True)
    parser.add_argument("--dataset-label", default="robotwin_unified")
    parser.add_argument("--task-indices", type=_parse_int_csv, required=True)
    parser.add_argument("--period", type=int, required=True)
    parser.add_argument("--keep-first", type=int, required=True)
    parser.add_argument(
        "--copy-tree",
        action="append",
        type=_parse_copy_tree,
        default=[],
        metavar="LABEL=SOURCE",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    dataset_source = args.dataset_source.expanduser().resolve()
    stage_root = args.stage_root.expanduser().resolve()
    if str(stage_root) == "/" or str(stage_root).startswith("/data/"):
        raise ValueError(
            f"stage-root must be node-local and cannot be the shared /intern mount: {stage_root}"
        )
    plan, selected_episodes, video_keys = _build_plan(
        dataset_source,
        args.dataset_label,
        args.task_indices,
        args.period,
        args.keep_first,
        args.copy_tree,
    )
    total_bytes = sum(entry.size_bytes for entry in plan)
    summary = {
        "format": "imagewam_local_stage_v1",
        "status": "PLAN" if args.plan_only else "PASS",
        "dataset_source": str(dataset_source),
        "stage_root": str(stage_root),
        "selector": {
            "task_indices": args.task_indices,
            "period": args.period,
            "keep_first": args.keep_first,
        },
        "selected_episodes": len(selected_episodes),
        "episode_min": min(selected_episodes),
        "episode_max": max(selected_episodes),
        "video_keys": video_keys,
        "files": len(plan),
        "total_bytes": total_bytes,
        "total_gib": total_bytes / (1024**3),
        "copied_files": 0,
        "reused_files": 0,
    }
    if args.plan_only:
        print(json.dumps(summary, indent=2))
        return

    stage_root.mkdir(parents=True, exist_ok=True)
    bytes_to_copy = sum(
        entry.size_bytes
        for entry in plan
        if not (
            (stage_root / entry.relative_destination).is_file()
            and (stage_root / entry.relative_destination).stat().st_size
            == entry.size_bytes
        )
    )
    free_bytes = shutil.disk_usage(stage_root).free
    if free_bytes < bytes_to_copy + 1024**3:
        raise OSError(
            f"local stage needs {bytes_to_copy / 1024**3:.2f} GiB plus 1 GiB reserve; "
            f"only {free_bytes / 1024**3:.2f} GiB is free at {stage_root}"
        )

    copied_files = 0
    reused_files = 0
    copied_bytes = 0
    completed = 0
    next_report = time.monotonic() + 10.0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {executor.submit(_copy_atomic, entry, stage_root): entry for entry in plan}
        for future in as_completed(futures):
            copied, size_bytes = future.result()
            completed += 1
            if copied:
                copied_files += 1
                copied_bytes += size_bytes
            else:
                reused_files += 1
            now = time.monotonic()
            if now >= next_report:
                print(
                    f"[local-stage] files={completed}/{len(plan)} "
                    f"copied_gib={copied_bytes / 1024**3:.2f}",
                    file=sys.stderr,
                    flush=True,
                )
                next_report = now + 10.0

    for entry in plan:
        destination = stage_root / entry.relative_destination
        if not destination.is_file() or destination.stat().st_size != entry.size_bytes:
            raise OSError(f"local stage validation failed: {destination}")

    summary.update(
        {
            "completed_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "copied_files": copied_files,
            "reused_files": reused_files,
            "copied_bytes": copied_bytes,
        }
    )
    _write_atomic(stage_root / ".imagewam_stage_manifest.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
