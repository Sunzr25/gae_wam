#!/usr/bin/env python3
"""Summarize progress and recent errors for a sharded LIBERO SAM3 run."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np


ERROR_PATTERN = re.compile(
    r"Traceback|CUDA out of memory|RuntimeError|ValueError|FileNotFoundError|Killed|"
    r"terminate called without an active exception",
    re.IGNORECASE,
)


def recent_log_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "last_line": "", "recent_errors": []}
    with path.open("rb") as f:
        f.seek(max(path.stat().st_size - 256 * 1024, 0))
        text = f.read().decode("utf-8", errors="replace")
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text).replace("\r", "\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    errors = [line for line in lines if ERROR_PATTERN.search(line)]
    return {
        "exists": True,
        "size_mib": round(path.stat().st_size / 1024**2, 2),
        "last_line": lines[-1][-500:] if lines else "",
        "recent_errors": errors[-5:],
    }


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-episode-cameras", type=int)
    args = parser.parse_args()

    root = args.output_root.resolve()
    shard_dirs = sorted(root.glob("shard-*"))
    shard_rows: list[dict[str, Any]] = []
    completed_episode_cameras = 0
    processed_frame_cameras = 0
    recent_errors: list[dict[str, Any]] = []
    for shard_dir in shard_dirs:
        manifest = load_json(shard_dir / "manifest.json")
        files = manifest.get("files", {})
        stats = load_json(shard_dir / files.get("prompt_stats", "prompt_stats.json"))
        processed_path = shard_dir / files.get("processed", "processed.npy")
        processed_count = 0
        if processed_path.exists():
            processed_count = int(
                np.asarray(
                    np.load(processed_path, mmap_mode="r", allow_pickle=False),
                    dtype=np.bool_,
                ).sum()
            )
        log = recent_log_state(root / "logs" / f"{shard_dir.name}.log")
        row = {
            "shard": shard_dir.name,
            "status": manifest.get("status", "not_initialized"),
            "selection_status": manifest.get("selection_status"),
            "completed_episode_cameras": len(stats),
            "processed_frame_cameras": processed_count,
            "last_log_line": log["last_line"],
            "recent_error_count": len(log["recent_errors"]),
        }
        shard_rows.append(row)
        completed_episode_cameras += len(stats)
        processed_frame_cameras += processed_count
        if log["recent_errors"]:
            recent_errors.append(
                {"shard": shard_dir.name, "lines": log["recent_errors"]}
            )

    expected = args.expected_episode_cameras
    summary: dict[str, Any] = {
        "output_root": str(root),
        "shard_count": len(shard_dirs),
        "completed_episode_cameras": completed_episode_cameras,
        "processed_frame_cameras": processed_frame_cameras,
        "recent_errors": recent_errors,
        "shards": shard_rows,
    }
    if expected is not None:
        summary["expected_episode_cameras"] = expected
        summary["episode_camera_progress"] = completed_episode_cameras / max(expected, 1)
    merged_manifest = load_json(root / "merged" / "manifest.json")
    if merged_manifest:
        summary["merged"] = {
            "status": merged_manifest.get("status"),
            "processed_fraction": merged_manifest.get("processed_fraction"),
            "valid_fraction": merged_manifest.get("valid_fraction"),
        }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
