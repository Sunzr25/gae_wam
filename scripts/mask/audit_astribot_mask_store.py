#!/usr/bin/env python3
"""Audit structure, coverage, temporal stability, and prompt provenance of an Astribot mask store."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _percentiles(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {"p05": 0.0, "median": 0.0, "p95": 0.0}
    return {
        "p05": float(np.percentile(values, 5)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
    }


def _load_prompt_records(root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted((root / "prompt_stats").glob("shard-*.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            records.extend(json.loads(line) for line in handle if line.strip())
    return records


def _sampled_temporal_iou(
    packed: np.ndarray,
    valid: np.ndarray,
    *,
    width: int,
    max_pairs: int,
    pair_allowed: np.ndarray | None = None,
) -> dict[str, float | int]:
    candidate_mask = valid[:-1] & valid[1:]
    if pair_allowed is not None:
        if pair_allowed.shape != candidate_mask.shape:
            raise ValueError("pair_allowed must describe every adjacent stored-frame pair.")
        candidate_mask &= pair_allowed
    candidates = np.flatnonzero(candidate_mask)
    if candidates.size > max_pairs:
        positions = np.linspace(0, candidates.size - 1, max_pairs).astype(np.int64)
        candidates = candidates[positions]
    if candidates.size == 0:
        return {"sampled_pairs": 0, "median": 0.0, "p05": 0.0, "low_iou_fraction": 0.0}
    first = np.unpackbits(
        np.asarray(packed[candidates]), axis=-1, count=width, bitorder="big"
    ).astype(bool)
    second = np.unpackbits(
        np.asarray(packed[candidates + 1]), axis=-1, count=width, bitorder="big"
    ).astype(bool)
    intersection = np.logical_and(first, second).sum(axis=(1, 2))
    union = np.logical_or(first, second).sum(axis=(1, 2))
    iou = np.divide(intersection, union, out=np.zeros_like(intersection, dtype=np.float64), where=union > 0)
    return {
        "sampled_pairs": int(candidates.size),
        "median": float(np.median(iou)),
        "p05": float(np.percentile(iou, 5)),
        "low_iou_fraction": float((iou < 0.25).mean()),
    }


def audit(root: Path, *, max_temporal_pairs: int = 20_000) -> dict[str, Any]:
    root = root.resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "packed_frames_subset_v1":
        raise ValueError("Expected packed_frames_subset_v1.")
    files = manifest["files"]
    masks = np.load(root / files["masks"], mmap_mode="r", allow_pickle=False)
    valid = np.load(root / files["valid"], mmap_mode="r", allow_pickle=False)
    confidence = np.load(root / files["confidence"], mmap_mode="r", allow_pickle=False)
    area = np.load(root / files["area_ratio"], mmap_mode="r", allow_pickle=False)
    processed = np.load(root / files["processed"], mmap_mode="r", allow_pickle=False)
    selected = np.load(root / files["selected_episode_indices"], allow_pickle=False)
    source = np.load(root / files["source_frame_indices"], mmap_mode="r", allow_pickle=False)
    starts = np.load(root / files["episode_starts"], allow_pickle=False)
    ends = np.load(root / files["episode_ends"], allow_pickle=False)
    stored_starts = np.load(root / files["selected_stored_starts"], allow_pickle=False)
    expected_masks = (
        int(manifest["num_stored_frames"]),
        int(manifest["num_cameras"]),
        int(manifest["height"]),
        (int(manifest["width"]) + 7) // 8,
    )
    if masks.dtype != np.uint8 or tuple(masks.shape) != expected_masks:
        raise ValueError(f"Mask shape/dtype mismatch: {masks.dtype} {masks.shape} != uint8 {expected_masks}.")
    if valid.shape != confidence.shape or valid.shape != area.shape or valid.shape != expected_masks[:2]:
        raise ValueError("valid/confidence/area shapes do not match the packed mask store.")
    if processed.shape != (len(selected), int(manifest["num_cameras"])):
        raise ValueError("processed shape does not match selected episodes/cameras.")
    if source.dtype != np.int64 or bool(np.any(source[1:] <= source[:-1])):
        raise ValueError("source_frame_indices must be strictly increasing int64 values.")
    if int(starts[0]) != 0 or int(ends[-1]) != int(manifest["num_frames"]):
        raise ValueError("Episode bounds do not cover the logical store.")

    camera_names = list(manifest["camera_names"])
    view_count = np.asarray(valid, dtype=np.int8).sum(axis=1)
    temporal_pair_allowed = np.zeros(max(len(source) - 1, 0), dtype=np.bool_)
    episode_two_view = []
    for position, episode_index in enumerate(selected):
        length = int(ends[int(episode_index)] - starts[int(episode_index)])
        stored_start = int(stored_starts[position])
        episode_two_view.append(float((view_count[stored_start : stored_start + length] >= 2).mean()))
        if length > 1:
            temporal_pair_allowed[stored_start : stored_start + length - 1] = True

    records = _load_prompt_records(root)
    bbox_records = [record["pnp_bbox_prior"] for record in records if record.get("pnp_bbox_prior")]
    overlap_values = [
        float(record["windowing"]["overlap_iou_median"])
        for record in records
        if record.get("windowing", {}).get("overlap_iou_median") is not None
    ]
    per_camera: dict[str, Any] = {}
    for camera_index, name in enumerate(camera_names):
        camera_valid = np.asarray(valid[:, camera_index], dtype=bool)
        per_camera[name] = {
            "valid_fraction": float(camera_valid.mean()),
            "confidence_valid": _percentiles(np.asarray(confidence[:, camera_index])[camera_valid]),
            "area_ratio_valid": _percentiles(np.asarray(area[:, camera_index])[camera_valid]),
            "temporal_iou": _sampled_temporal_iou(
                masks[:, camera_index],
                camera_valid,
                width=int(manifest["width"]),
                max_pairs=max_temporal_pairs,
                pair_allowed=temporal_pair_allowed,
            ),
        }
    return {
        "mask_store": str(root),
        "format": manifest["format"],
        "status": manifest.get("status"),
        "profile": manifest.get("profile"),
        "generation_signature": manifest.get("generation_signature"),
        "num_roots": len(manifest.get("dataset_roots", [])),
        "num_stored_episodes": int(len(selected)),
        "num_stored_frames": int(len(source)),
        "processed_fraction": float(processed.mean()),
        "valid_fraction": float(valid.mean()),
        "frame_fraction_at_least_one_view": float((view_count >= 1).mean()),
        "frame_fraction_at_least_two_views": float((view_count >= 2).mean()),
        "frame_fraction_three_views": float((view_count >= 3).mean()),
        "episode_two_view_fraction": _percentiles(np.asarray(episode_two_view)),
        "per_camera": per_camera,
        "prompt_stat_records": len(records),
        "zero_valid_camera_records": sum(
            float(record["valid_fraction"]) == 0.0
            and not bool(record.get("intentional_invalid"))
            for record in records
        ),
        "intentional_invalid_camera_records": sum(
            bool(record.get("intentional_invalid")) for record in records
        ),
        "pnp_bbox_prior_records": len(bbox_records),
        "pnp_bbox_prior_accepted": sum(bool(value.get("accepted")) for value in bbox_records),
        "window_overlap_iou_median": float(np.median(overlap_values)) if overlap_values else None,
        "camera_records": [
            {
                "root": Path(record["root"]).name,
                "episode": int(record["local_episode"]),
                "camera": record["camera"],
                "valid_fraction": float(record["valid_fraction"]),
                "confidence_median_valid": float(record["confidence_median_valid"]),
                "area_ratio_median_valid": float(record["area_ratio_median_valid"]),
                "window_count": int(record["windowing"]["window_count"]),
            }
            for record in records
        ],
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mask-store", type=Path, required=True)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--min-valid-fraction", type=float, default=0.0)
    parser.add_argument("--min-two-view-frame-fraction", type=float, default=0.0)
    parser.add_argument("--max-temporal-pairs", type=int, default=20_000)
    return parser


def main() -> int:
    args = _parser().parse_args()
    report = audit(args.mask_store, max_temporal_pairs=args.max_temporal_pairs)
    rendered = json.dumps(report, indent=2) + "\n"
    print(rendered, end="")
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered, encoding="utf-8")
    if args.require_complete and (
        report["status"] != "complete" or report["processed_fraction"] != 1.0
    ):
        return 2
    if float(report["valid_fraction"]) < args.min_valid_fraction:
        return 3
    if float(report["frame_fraction_at_least_two_views"]) < args.min_two_view_frame_fraction:
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
