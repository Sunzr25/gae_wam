#!/usr/bin/env python3
"""Audit coverage and multi-view usability of a RoboTwin sparse mask store."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mask-store", type=Path, required=True)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--min-two-view-frame-fraction", type=float, default=0.0)
    return parser


def audit(root: Path) -> dict[str, object]:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "packed_frames_subset_v1":
        raise ValueError("Expected packed_frames_subset_v1.")
    valid = np.load(root / manifest["files"]["valid"], mmap_mode="r")
    confidence = np.load(root / manifest["files"]["confidence"], mmap_mode="r")
    processed = np.load(root / manifest["files"]["processed"], mmap_mode="r")
    selected = np.load(root / manifest["files"]["selected_episode_indices"])
    stored_starts = np.load(root / manifest["files"]["selected_stored_starts"])
    starts = np.load(root / manifest["files"]["episode_starts"])
    ends = np.load(root / manifest["files"]["episode_ends"])
    if valid.shape != confidence.shape:
        raise ValueError(f"valid/confidence shape mismatch: {valid.shape} != {confidence.shape}")
    if valid.shape[0] != int(manifest["num_stored_frames"]):
        raise ValueError("Stored mask row count does not match manifest.")
    view_count = np.asarray(valid, dtype=np.int8).sum(axis=1)
    episode_two_view = []
    for position, episode in enumerate(selected):
        start = int(stored_starts[position])
        length = int(ends[int(episode)] - starts[int(episode)])
        episode_two_view.append(float((view_count[start : start + length] >= 2).mean()))
    camera_names = list(manifest.get("camera_names", []))
    report: dict[str, object] = {
        "format": manifest["format"],
        "status": manifest.get("status"),
        "num_stored_episodes": int(len(selected)),
        "num_stored_frames": int(valid.shape[0]),
        "processed_fraction": float(processed.mean()),
        "valid_fraction": float(valid.mean()),
        "valid_fraction_by_camera": {
            name: float(valid[:, index].mean())
            for index, name in enumerate(camera_names)
        },
        "mean_valid_confidence_by_camera": {
            name: (
                float(np.asarray(confidence[:, index])[valid[:, index]].mean())
                if bool(valid[:, index].any())
                else 0.0
            )
            for index, name in enumerate(camera_names)
        },
        "frame_fraction_at_least_one_view": float((view_count >= 1).mean()),
        "frame_fraction_at_least_two_views": float((view_count >= 2).mean()),
        "frame_fraction_three_views": float((view_count >= 3).mean()),
        "episode_two_view_fraction_mean": float(np.mean(episode_two_view)),
        "episode_two_view_fraction_min": float(np.min(episode_two_view)),
        "episodes_with_any_two_view_frame": int(np.count_nonzero(np.asarray(episode_two_view) > 0)),
    }
    stats_files = sorted((root / "prompt_stats").glob("shard-*.jsonl"))
    records = []
    for path in stats_files:
        with path.open("r", encoding="utf-8") as handle:
            records.extend(json.loads(line) for line in handle if line.strip())
    report["prompt_stat_records"] = len(records)
    report["tasks_with_prompt_stats"] = len(
        {record["task_index"] for record in records}
    )
    report["camera_records_zero_valid"] = sum(
        float(record["valid_fraction"]) == 0.0 for record in records
    )
    return report


def main() -> int:
    args = _parser().parse_args()
    report = audit(args.mask_store)
    rendered = json.dumps(report, indent=2) + "\n"
    print(rendered, end="")
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered, encoding="utf-8")
    if args.require_complete and (
        report["status"] != "complete" or report["processed_fraction"] != 1.0
    ):
        return 2
    if (
        float(report["frame_fraction_at_least_two_views"])
        < args.min_two_view_frame_fraction
    ):
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
