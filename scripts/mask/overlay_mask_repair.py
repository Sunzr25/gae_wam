#!/usr/bin/env python3
"""Build a complete mask store by overlaying task-complete repair episodes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np


ARRAY_NAMES = ("masks", "valid", "confidence", "processed", "area_ratio")
METADATA_NAMES = ("episode_starts", "episode_ends", "episodes")
COMPATIBILITY_KEYS = (
    "format",
    "num_frames",
    "num_cameras",
    "height",
    "width",
    "camera_keys",
    "observation_offsets",
    "dataset_roots",
    "sam_version",
    "checkpoint_sha256",
    "confidence_threshold",
    "min_area_ratio",
    "max_area_ratio",
)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_tasks(path: Path) -> list[str]:
    tasks = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not tasks or len(tasks) != len(set(tasks)):
        raise ValueError(f"Repair task list is empty or contains duplicates: {path}")
    return tasks


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def policy_snapshot(manifest: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "mask_generation_version",
        "prompt_schema_version",
        "alias_selection_policy",
        "seed_selection_policy",
        "union_policy",
    )
    return {key: manifest.get(key) for key in keys if key in manifest}


def validate_stores(
    base_root: Path,
    repair_root: Path,
    base: dict[str, Any],
    repair: dict[str, Any],
) -> None:
    if base.get("format") != "packed_frames_v1" or repair.get("format") != "packed_frames_v1":
        raise ValueError("Both stores must use packed_frames_v1.")
    if base.get("status") != "complete":
        raise ValueError(f"Base store must be complete, got {base.get('status')!r}.")
    mismatches = [key for key in COMPATIBILITY_KEYS if base.get(key) != repair.get(key)]
    if mismatches:
        raise ValueError(f"Base and repair stores are incompatible for: {mismatches}")
    for name in (*ARRAY_NAMES, *METADATA_NAMES, "prompt_stats"):
        if name not in base["files"] or name not in repair["files"]:
            raise ValueError(f"Missing required file mapping: {name}")
        if not (base_root / base["files"][name]).exists():
            raise FileNotFoundError(base_root / base["files"][name])
        if not (repair_root / repair["files"][name]).exists():
            raise FileNotFoundError(repair_root / repair["files"][name])
    for name in METADATA_NAMES:
        if (base_root / base["files"][name]).read_bytes() != (
            repair_root / repair["files"][name]
        ).read_bytes():
            raise ValueError(f"Base and repair episode metadata differ: {name}")
    for name in ARRAY_NAMES:
        base_array = np.load(base_root / base["files"][name], mmap_mode="r", allow_pickle=False)
        repair_array = np.load(
            repair_root / repair["files"][name], mmap_mode="r", allow_pickle=False
        )
        if base_array.shape != repair_array.shape or base_array.dtype != repair_array.dtype:
            raise ValueError(f"Base and repair arrays differ for {name}.")


def overlay_stores(
    base_root: Path,
    repair_root: Path,
    base_prompt_map_path: Path,
    prompt_map_path: Path,
    repair_tasks_path: Path,
    output_root: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    base_root = base_root.resolve()
    repair_root = repair_root.resolve()
    output_root = output_root.resolve()
    base_manifest_path = base_root / "manifest.json"
    repair_manifest_path = repair_root / "manifest.json"
    base = load_json(base_manifest_path)
    repair = load_json(repair_manifest_path)
    validate_stores(base_root, repair_root, base, repair)

    base_prompt_map = load_json(base_prompt_map_path.resolve())
    prompt_map = load_json(prompt_map_path.resolve())
    if set(base_prompt_map) != set(prompt_map):
        raise ValueError("Base and repaired prompt maps have different task keys.")
    changed_prompt_tasks = {
        task for task in prompt_map if base_prompt_map[task] != prompt_map[task]
    }
    repair_tasks = read_tasks(repair_tasks_path.resolve())
    repair_task_set = set(repair_tasks)
    unknown_tasks = sorted(repair_task_set - set(prompt_map))
    if unknown_tasks:
        raise ValueError(f"Unknown repair tasks: {unknown_tasks}")
    if not changed_prompt_tasks.issubset(repair_task_set):
        raise ValueError(
            "Every changed prompt task must be regenerated; missing: "
            f"{sorted(changed_prompt_tasks - repair_task_set)}"
        )

    base_files = base["files"]
    repair_files = repair["files"]
    episodes = load_jsonl(base_root / base_files["episodes"])
    starts = np.load(base_root / base_files["episode_starts"], allow_pickle=False)
    ends = np.load(base_root / base_files["episode_ends"], allow_pickle=False)
    episode_tasks = {str(value["task"]) for value in episodes}
    if missing_tasks := sorted(repair_task_set - episode_tasks):
        raise ValueError(f"Repair tasks have no episodes: {missing_tasks}")

    repair_processed = np.load(
        repair_root / repair_files["processed"], mmap_mode="r", allow_pickle=False
    )
    repaired_positions = [
        position
        for position, episode in enumerate(episodes)
        if str(episode["task"]) in repair_task_set
    ]
    for position in repaired_positions:
        start, end = int(starts[position]), int(ends[position])
        if not bool(np.asarray(repair_processed[start:end]).all()):
            episode = episodes[position]
            raise ValueError(
                "Repair store is missing a required episode-camera: "
                f"{episode['suite']} episode={episode['episode_index']} task={episode['task']!r}."
            )

    base_stats = load_json(base_root / base_files["prompt_stats"])
    repair_stats = load_json(repair_root / repair_files["prompt_stats"])
    required_stat_keys = {
        f"{episodes[position]['suite']}|{int(episodes[position]['episode_index'])}|{camera_index}"
        for position in repaired_positions
        for camera_index in range(int(base["num_cameras"]))
    }
    if missing_stats := sorted(required_stat_keys - set(repair_stats)):
        raise ValueError(f"Repair store is missing prompt stats: {missing_stats[:3]}")

    if output_root.exists():
        if not overwrite:
            raise FileExistsError(f"Output store already exists: {output_root}")
        existing_manifest = output_root / "manifest.json"
        if not existing_manifest.exists() or load_json(existing_manifest).get("format") != "packed_frames_v1":
            raise ValueError(f"Refusing to replace non-mask-store directory: {output_root}")
        shutil.rmtree(output_root)
    temporary_root = output_root.with_name(f".{output_root.name}.building-{os.getpid()}")
    if temporary_root.exists():
        shutil.rmtree(temporary_root)
    temporary_root.mkdir(parents=True)

    try:
        for name in (*ARRAY_NAMES, *METADATA_NAMES):
            shutil.copy2(base_root / base_files[name], temporary_root / base_files[name])
        destination_arrays = {
            name: np.load(
                temporary_root / base_files[name], mmap_mode="r+", allow_pickle=False
            )
            for name in ARRAY_NAMES
        }
        repair_arrays = {
            name: np.load(
                repair_root / repair_files[name], mmap_mode="r", allow_pickle=False
            )
            for name in ARRAY_NAMES
        }
        repaired_frame_camera_count = 0
        for position in repaired_positions:
            start, end = int(starts[position]), int(ends[position])
            for name in ARRAY_NAMES:
                destination_arrays[name][start:end] = repair_arrays[name][start:end]
            repaired_frame_camera_count += (end - start) * int(base["num_cameras"])
        for array in destination_arrays.values():
            array.flush()

        output_stats = dict(base_stats)
        for key in required_stat_keys:
            output_stats[key] = repair_stats[key]
        write_json(temporary_root / base_files["prompt_stats"], output_stats)
        shutil.copy2(prompt_map_path.resolve(), temporary_root / "prompt_map.json")

        processed = np.asarray(destination_arrays["processed"], dtype=np.bool_)
        valid = np.asarray(destination_arrays["valid"], dtype=np.bool_)
        if not bool(processed.all()):
            raise ValueError("Overlay output unexpectedly became incomplete.")
        provenance = {
            "format": "task_overlay_v1",
            "base_store": str(base_root),
            "base_manifest_sha256": sha256_file(base_manifest_path),
            "base_prompt_map": str(base_prompt_map_path.resolve()),
            "base_prompt_map_sha256": sha256_file(base_prompt_map_path.resolve()),
            "repair_store": str(repair_root),
            "repair_manifest_sha256": sha256_file(repair_manifest_path),
            "repair_prompt_map": str(prompt_map_path.resolve()),
            "repair_prompt_map_sha256": sha256_file(prompt_map_path.resolve()),
            "repair_tasks_file": str(repair_tasks_path.resolve()),
            "repair_tasks_sha256": sha256_file(repair_tasks_path.resolve()),
            "repair_tasks": repair_tasks,
            "changed_prompt_tasks": sorted(changed_prompt_tasks),
            "repaired_episode_count": len(repaired_positions),
            "repaired_frame_camera_count": repaired_frame_camera_count,
            "base_policy": policy_snapshot(base),
            "repair_policy": policy_snapshot(repair),
        }
        write_json(temporary_root / "provenance.json", provenance)

        manifest = dict(base)
        manifest["status"] = "complete"
        manifest["mask_generation_version"] = "v2_2_base_with_v3_task_overlay_v1"
        manifest["prompt_schema_version"] = repair.get(
            "prompt_schema_version", base.get("prompt_schema_version")
        )
        manifest["prompt_map_sha256"] = sha256_file(prompt_map_path.resolve())
        manifest["processed_fraction"] = float(processed.mean())
        manifest["valid_fraction"] = float(valid[processed].mean())
        manifest["policy_scope"] = {
            "default": policy_snapshot(base),
            "repair_tasks": policy_snapshot(repair),
        }
        manifest["repair_overlay"] = {
            "format": provenance["format"],
            "provenance_file": "provenance.json",
            "prompt_map_file": "prompt_map.json",
            "repair_task_count": len(repair_tasks),
            "repaired_episode_count": len(repaired_positions),
            "repaired_frame_camera_count": repaired_frame_camera_count,
        }
        for key in ("alias_selection_policy", "seed_selection_policy", "union_policy"):
            manifest.pop(key, None)
        write_json(temporary_root / "manifest.json", manifest)
        temporary_root.replace(output_root)
    except BaseException:
        shutil.rmtree(temporary_root, ignore_errors=True)
        raise
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-store", type=Path, required=True)
    parser.add_argument("--repair-store", type=Path, required=True)
    parser.add_argument("--base-prompt-map", type=Path, required=True)
    parser.add_argument("--prompt-map", type=Path, required=True)
    parser.add_argument("--repair-tasks", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    manifest = overlay_stores(
        args.base_store,
        args.repair_store,
        args.base_prompt_map,
        args.prompt_map,
        args.repair_tasks,
        args.output_dir,
        overwrite=args.overwrite,
    )
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "valid_fraction": manifest["valid_fraction"],
                "output_dir": str(args.output_dir.resolve()),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
