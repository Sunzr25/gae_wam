#!/usr/bin/env python3
"""Prepare official RoboTwin clean trajectories for target-mask replay."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import zipfile

from scripts.geometry.export_robotwin2_official_raw import (
    OFFICIAL_HF_REPO_ID,
    OFFICIAL_HF_REVISION,
    OFFICIAL_TASK_NAMES,
    _archive_relative_path,
    _download_archive,
    _resolve_local_archive,
)


CLEAN_EPISODES_PER_TASK = 50


def _unique_suffix_member(
    members: list[str], suffix: str, *, archive_path: Path
) -> str:
    candidates = [name for name in members if name.rstrip("/").endswith(suffix)]
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly one *{suffix} in {archive_path}, found "
            f"{len(candidates)}. The official archive cannot be replayed exactly."
        )
    return candidates[0]


def _trajectory_members(
    members: list[str], *, archive_path: Path
) -> dict[int, str]:
    result: dict[int, str] = {}
    for name in members:
        path = PurePosixPath(name)
        if "_traj_data" not in path.parts:
            continue
        basename = path.name
        if not (basename.startswith("episode") and basename.endswith(".pkl")):
            continue
        value = basename[len("episode") : -len(".pkl")]
        if value.isdigit():
            episode = int(value)
            if episode in result:
                raise ValueError(
                    f"Duplicate trajectory for episode {episode} in {archive_path}."
                )
            result[episode] = name
    required = set(range(CLEAN_EPISODES_PER_TASK))
    if set(result) != required:
        missing = sorted(required - set(result))
        extra = sorted(set(result) - required)
        raise ValueError(
            f"{archive_path} does not contain exact _traj_data episode0..49; "
            f"missing={missing[:8]}, extra={extra[:8]}."
        )
    return result


def _copy_member_atomic(
    archive: zipfile.ZipFile, member: str, destination: Path
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + f".tmp-{os.getpid()}")
    if temporary.exists():
        raise FileExistsError(temporary)
    try:
        with archive.open(member) as source, temporary.open("xb") as output:
            shutil.copyfileobj(source, output, length=1024 * 1024)
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def prepare_task(
    *,
    archive_path: Path,
    robotwin_root: Path,
    task_name: str,
    task_config: str,
    overwrite: bool,
) -> dict[str, object]:
    destination = robotwin_root / "data" / task_name / task_config
    seed_path = destination / "seed.txt"
    trajectory_dir = destination / "_traj_data"
    manifest_path = destination / "native_replay_manifest.json"
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.namelist()
        seed_member = _unique_suffix_member(
            members, "/seed.txt", archive_path=archive_path
        )
        trajectories = _trajectory_members(members, archive_path=archive_path)
        if not overwrite:
            existing = [
                path
                for path in [seed_path, manifest_path]
                if path.exists()
            ]
            existing.extend(
                trajectory_dir / f"episode{episode}.pkl"
                for episode in range(CLEAN_EPISODES_PER_TASK)
                if (trajectory_dir / f"episode{episode}.pkl").exists()
            )
            if existing:
                raise FileExistsError(
                    "Replay destination already contains files; pass --overwrite "
                    f"only after inspecting {destination}."
                )
        _copy_member_atomic(archive, seed_member, seed_path)
        for episode, member in sorted(trajectories.items()):
            _copy_member_atomic(
                archive, member, trajectory_dir / f"episode{episode}.pkl"
            )

    seeds = seed_path.read_text(encoding="utf-8").split()
    if len(seeds) != CLEAN_EPISODES_PER_TASK or not all(
        value.lstrip("-").isdigit() for value in seeds
    ):
        raise ValueError(
            f"Expected {CLEAN_EPISODES_PER_TASK} integer seeds in {seed_path}, "
            f"found {len(seeds)}."
        )
    manifest = {
        "format": "robotwin_native_target_replay_v1",
        "task_name": task_name,
        "task_config": task_config,
        "source_archive": str(archive_path.resolve()),
        "source_archive_size": archive_path.stat().st_size,
        "num_seeds": len(seeds),
        "num_trajectories": CLEAN_EPISODES_PER_TASK,
        "rgb_alignment_required_before_sidecar_export": True,
    }
    destination.mkdir(parents=True, exist_ok=True)
    temporary = manifest_path.with_suffix(f".json.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, manifest_path)
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument(
        "--robotwin-root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "third_party" / "RoboTwin",
    )
    parser.add_argument(
        "--task-config", default="demo_clean_target_mask"
    )
    parser.add_argument("--task-index", type=int, action="append", dest="task_indices")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--download-missing", action="store_true")
    parser.add_argument("--hf-repo-id", default=OFFICIAL_HF_REPO_ID)
    parser.add_argument("--hf-revision", default=OFFICIAL_HF_REVISION)
    return parser


def main() -> int:
    args = _parser().parse_args()
    archive_root = args.archive_root.resolve()
    robotwin_root = args.robotwin_root.resolve()
    indices = (
        list(range(len(OFFICIAL_TASK_NAMES)))
        if args.task_indices is None
        else sorted(set(args.task_indices))
    )
    if not indices or min(indices) < 0 or max(indices) >= len(OFFICIAL_TASK_NAMES):
        raise ValueError(f"task-index must be in [0,{len(OFFICIAL_TASK_NAMES)}).")
    for task_index in indices:
        task_name = OFFICIAL_TASK_NAMES[task_index]
        archive_path = _resolve_local_archive(
            archive_root,
            task=task_name,
            variant="clean",
            count=CLEAN_EPISODES_PER_TASK,
        )
        if not archive_path.is_file():
            if not args.download_missing:
                raise FileNotFoundError(
                    f"Missing {archive_path}; prepare the archive or pass "
                    "--download-missing."
                )
            _download_archive(
                archive_path,
                repo_id=args.hf_repo_id,
                revision=args.hf_revision,
                relative_path=_archive_relative_path(
                    task_name, "clean", CLEAN_EPISODES_PER_TASK
                ),
            )
        result = prepare_task(
            archive_path=archive_path,
            robotwin_root=robotwin_root,
            task_name=task_name,
            task_config=args.task_config,
            overwrite=args.overwrite,
        )
        print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
