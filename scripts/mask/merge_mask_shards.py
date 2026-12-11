#!/usr/bin/env python3
"""Merge disjoint packed mask stores produced by SAM 3 episode sharding."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np


ARRAY_NAMES = ("masks", "valid", "confidence", "processed", "area_ratio")
COPY_NAMES = ("episode_starts", "episode_ends", "episodes")
IGNORED_MANIFEST_KEYS = {
    "status",
    "processed_fraction",
    "valid_fraction",
    "num_shards",
    "shard_index",
    "selected_episode_count",
    "selected_episode_camera_count",
    "selection_status",
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def comparable_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in manifest.items() if key not in IGNORED_MANIFEST_KEYS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-dir", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Merge a pilot subset while preserving unprocessed entries as incomplete.",
    )
    args = parser.parse_args()

    shard_dirs = [path.resolve() for path in args.shard_dir]
    output_dir = args.output_dir.resolve()
    manifests = [load_json(path / "manifest.json") for path in shard_dirs]
    reference = comparable_manifest(manifests[0])
    if any(comparable_manifest(manifest) != reference for manifest in manifests[1:]):
        raise ValueError("Shard manifests differ beyond shard identity and progress fields.")
    expected_num_shards = int(manifests[0]["num_shards"])
    shard_indices = [int(manifest["shard_index"]) for manifest in manifests]
    if len(manifests) != expected_num_shards or sorted(shard_indices) != list(
        range(expected_num_shards)
    ):
        raise ValueError(
            f"Expected shard indices 0..{expected_num_shards - 1}, got {sorted(shard_indices)}."
        )

    files = manifests[0]["files"]
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_paths = [output_dir / relative for relative in files.values()]
    existing_paths.append(output_dir / "manifest.json")
    if any(path.exists() for path in existing_paths) and not args.overwrite:
        raise FileExistsError(f"Output store already exists: {output_dir}")
    if args.overwrite:
        for path in existing_paths:
            if path.exists():
                path.unlink()

    for name in COPY_NAMES:
        source = shard_dirs[0] / files[name]
        if any(not source.samefile(shard_dir / files[name]) and source.read_bytes() != (shard_dir / files[name]).read_bytes() for shard_dir in shard_dirs[1:]):
            raise ValueError(f"Shard metadata differs for {name}.")
        shutil.copy2(source, output_dir / files[name])

    sources = {
        name: [
            np.load(shard_dir / files[name], mmap_mode="r", allow_pickle=False)
            for shard_dir in shard_dirs
        ]
        for name in ARRAY_NAMES
    }
    destinations = {
        name: np.lib.format.open_memmap(
            output_dir / files[name],
            mode="w+",
            dtype=arrays[0].dtype,
            shape=arrays[0].shape,
        )
        for name, arrays in sources.items()
    }
    starts = np.load(output_dir / files["episode_starts"], allow_pickle=False)
    ends = np.load(output_dir / files["episode_ends"], allow_pickle=False)
    prompt_stats: dict[str, Any] = {}

    for shard_dir, shard_sources in zip(shard_dirs, zip(*(sources[name] for name in ARRAY_NAMES))):
        arrays = dict(zip(ARRAY_NAMES, shard_sources, strict=True))
        processed = np.asarray(arrays["processed"], dtype=np.bool_)
        for start, end in zip(starts, ends, strict=True):
            start, end = int(start), int(end)
            episode_processed = processed[start:end]
            for camera_index in range(processed.shape[1]):
                camera_processed = episode_processed[:, camera_index]
                if camera_processed.any() and not camera_processed.all():
                    raise ValueError(
                        f"Partial episode-camera in {shard_dir}: {start}:{end}, camera={camera_index}."
                    )
                if not camera_processed.all():
                    continue
                if destinations["processed"][start:end, camera_index].any():
                    raise ValueError(
                        f"Duplicate episode-camera across shards: {start}:{end}, camera={camera_index}."
                    )
                for name in ARRAY_NAMES:
                    destinations[name][start:end, camera_index] = arrays[name][
                        start:end, camera_index
                    ]
        shard_stats = load_json(shard_dir / files["prompt_stats"])
        duplicate_keys = set(prompt_stats).intersection(shard_stats)
        if duplicate_keys:
            raise ValueError(f"Duplicate prompt-stat keys across shards: {sorted(duplicate_keys)[:3]}")
        prompt_stats.update(shard_stats)

    for array in destinations.values():
        array.flush()
    complete = bool(np.asarray(destinations["processed"]).all())
    if not complete and not args.allow_incomplete:
        missing = int((~np.asarray(destinations["processed"])).sum())
        raise ValueError(f"Merged store is incomplete: {missing} frame-camera entries missing.")
    write_json_atomic(output_dir / files["prompt_stats"], prompt_stats)

    manifest = dict(manifests[0])
    manifest.pop("num_shards", None)
    manifest.pop("shard_index", None)
    manifest["status"] = "complete" if complete else "incomplete"
    manifest["merged_from_num_shards"] = expected_num_shards
    processed = np.asarray(destinations["processed"], dtype=np.bool_)
    manifest["processed_fraction"] = float(processed.mean())
    manifest["valid_fraction"] = float(
        np.asarray(destinations["valid"])[processed].mean()
    )
    write_json_atomic(output_dir / "manifest.json", manifest)
    print(json.dumps({"status": manifest["status"], "output_dir": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
