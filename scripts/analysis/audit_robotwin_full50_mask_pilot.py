#!/usr/bin/env python3
"""Summarize a one-episode-per-task RoboTwin-50 mask pilot."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from scripts.geometry.export_robotwin2_official_raw import OFFICIAL_TASK_NAMES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--variant",
        choices=("clean", "randomized"),
        default="clean",
        help="Episode prefix represented by the one-per-task pilot.",
    )
    args = parser.parse_args()
    root = args.mask_root.resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError("Pilot mask store is not complete")
    files = manifest["files"]

    def load(key: str) -> np.ndarray:
        return np.load(root / files[key], mmap_mode="r", allow_pickle=False)

    selected = np.asarray(load("selected_episode_indices"))
    episode_offset = 0 if args.variant == "clean" else 50
    expected = np.arange(50, dtype=np.int64) * 550 + episode_offset
    if not np.array_equal(selected, expected):
        raise ValueError(
            "Pilot does not contain exactly one "
            f"{args.variant} episode per task"
        )
    source = np.asarray(load("source_frame_indices"))
    valid = np.asarray(load("valid"), dtype=np.bool_)
    ends = np.asarray(load("episode_ends"))
    source_episode = np.searchsorted(ends, source, side="right")

    tasks = {}
    weak = []
    for task_index, task_name in enumerate(OFFICIAL_TASK_NAMES):
        selector = source_episode == task_index * 550 + episode_offset
        local = valid[selector]
        if len(local) == 0:
            raise ValueError(f"Pilot contains no frames for {task_name}")
        visible = local.sum(axis=1)
        row = {
            "task_index": task_index,
            "frames": int(len(local)),
            "valid_fraction_by_camera": local.mean(axis=0).astype(float).tolist(),
            "frame_fraction_at_least_one_view": float((visible >= 1).mean()),
            "frame_fraction_at_least_two_views": float((visible >= 2).mean()),
            "frame_fraction_three_views": float((visible >= 3).mean()),
        }
        tasks[task_name] = row
        if row["frame_fraction_at_least_two_views"] <= 0.0:
            weak.append(task_name)

    report = {
        "format": "robotwin_full50_mask_pilot_audit_v1",
        "status": "PASS" if not weak else "FAIL",
        "mask_root": str(root),
        "pilot_variant": args.variant,
        "task_count": 50,
        "episodes": 50,
        "tasks_with_any_two_view_support": 50 - len(weak),
        "tasks_without_two_view_support": weak,
        "tasks": tasks,
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    print(json.dumps(report, indent=2))
    if weak:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
