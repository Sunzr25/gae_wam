#!/usr/bin/env python3
"""Audit coverage and endpoint usability of a packed Mask-ImageWAM store."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _load(root: Path, files: dict[str, str], name: str) -> np.ndarray:
    path = root / files[name]
    if not path.exists():
        raise FileNotFoundError(path)
    return np.load(path, mmap_mode="r", allow_pickle=False)


def _quantiles(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {key: 0.0 for key in ("p00", "p05", "p50", "p95", "p100")}
    result = np.quantile(values.astype(np.float32), [0.0, 0.05, 0.5, 0.95, 1.0])
    return {
        key: float(value)
        for key, value in zip(("p00", "p05", "p50", "p95", "p100"), result)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--min-valid-fraction", type=float, default=0.85)
    parser.add_argument(
        "--min-endpoint-pair-valid-fraction",
        type=float,
        help="Complete-store endpoint gate; defaults to --min-valid-fraction.",
    )
    args = parser.parse_args()

    root = args.store.resolve()
    with (root / "manifest.json").open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("format") != "packed_frames_v1":
        raise ValueError(f"Unsupported store format: {manifest.get('format')!r}")
    if args.require_complete and manifest.get("status") != "complete":
        raise RuntimeError(f"Mask store status is {manifest.get('status')!r}, expected complete.")

    files = manifest["files"]
    processed = _load(root, files, "processed")
    valid = _load(root, files, "valid")
    confidence = _load(root, files, "confidence")
    area_ratio = _load(root, files, "area_ratio")
    episode_starts = _load(root, files, "episode_starts")
    episode_ends = _load(root, files, "episode_ends")
    with (root / files["episodes"]).open("r", encoding="utf-8") as f:
        episodes = [json.loads(line) for line in f if line.strip()]
    if len(episodes) != len(episode_starts):
        raise ValueError(
            f"Episode metadata count mismatch: {len(episodes)} != {len(episode_starts)}"
        )
    offsets = tuple(int(value) for value in manifest["observation_offsets"])
    prompt_stats_path = root / files.get("prompt_stats", "prompt_stats.json")
    if prompt_stats_path.exists():
        with prompt_stats_path.open("r", encoding="utf-8") as f:
            prompt_stats = json.load(f)
    else:
        prompt_stats = {}

    processed_array = np.asarray(processed, dtype=np.bool_)
    valid_array = np.asarray(valid, dtype=np.bool_)
    observed_valid = valid_array & processed_array
    endpoint_total = 0
    endpoint_valid = 0
    processed_episode_count = 0
    complete_processed_episode_count = 0
    low_quality_episodes: list[dict[str, Any]] = []
    low_quality_prompts: list[dict[str, Any]] = []
    low_quality_camera_prompts: list[dict[str, Any]] = []
    missing_prompt_stats_count = 0
    processed_episodes: list[dict[str, Any]] = []
    for episode_index, (start, end) in enumerate(zip(episode_starts, episode_ends)):
        start, end = int(start), int(end)
        episode_processed = processed_array[start:end]
        if not episode_processed.any():
            continue
        processed_episode_count += 1
        is_complete = bool(episode_processed.all())
        complete_processed_episode_count += int(is_complete)
        source_indices = np.arange(start, end, dtype=np.int64)
        target_indices = np.stack(
            [np.clip(source_indices + offset, start, end - 1) for offset in offsets],
            axis=1,
        )
        pair_valid = valid_array[target_indices].any(axis=2).all(axis=1)
        pair_processed = processed_array[target_indices].all(axis=(1, 2))
        pair_valid = pair_valid[pair_processed]
        endpoint_total += int(pair_valid.size)
        endpoint_valid += int(pair_valid.sum())
        fraction = float(pair_valid.mean()) if pair_valid.size else 0.0
        metadata = episodes[episode_index]
        camera_fractions = {
            camera_name: float(
                observed_valid[start:end, camera_index].sum()
                / max(int(episode_processed[:, camera_index].sum()), 1)
            )
            for camera_index, camera_name in enumerate(manifest["camera_keys"])
        }
        episode_report = {
            "episode_position": episode_index,
            "suite": metadata["suite"],
            "episode_index": int(metadata["episode_index"]),
            "task": metadata["task"],
            "start": start,
            "end": end,
            "complete": is_complete,
            "endpoint_valid_fraction": fraction,
            "camera_valid_fraction": camera_fractions,
            "prompt_stats": {},
        }
        for camera_index, camera_name in enumerate(manifest["camera_keys"]):
            stats_key = f"{metadata['suite']}|{int(metadata['episode_index'])}|{camera_index}"
            camera_prompt_stats = prompt_stats.get(stats_key)
            if camera_prompt_stats is None:
                missing_prompt_stats_count += 1
                episode_report["prompt_stats"][camera_name] = None
                continue
            prompt_values = camera_prompt_stats.get("prompts", [])
            episode_report["prompt_stats"][camera_name] = prompt_values
            for prompt_index, value in enumerate(prompt_values):
                min_instances = int(value.get("min_instances", 1))
                required_fraction = value.get("min_valid_fraction")
                required_fraction = (
                    args.min_valid_fraction
                    if required_fraction is None
                    else float(required_fraction)
                )
                selected_count = int(
                    value.get(
                        "selected_object_count",
                        int(float(value["valid_frame_fraction"]) > 0),
                    )
                )
                if (
                    float(value["valid_frame_fraction"]) < required_fraction
                    or selected_count < min_instances
                ):
                    low_quality_camera_prompts.append(
                        {
                            "episode_position": episode_index,
                            "suite": metadata["suite"],
                            "episode_index": int(metadata["episode_index"]),
                            "task": metadata["task"],
                            "camera": camera_name,
                            "prompt_index": prompt_index,
                            **value,
                        }
                    )
        prompt_slots: dict[int, dict[str, dict[str, Any]]] = {}
        for camera_name, values in episode_report["prompt_stats"].items():
            if values is None:
                continue
            for prompt_index, value in enumerate(values):
                prompt_slots.setdefault(prompt_index, {})[camera_name] = value
        for prompt_index, camera_values in sorted(prompt_slots.items()):
            best_fraction = max(
                float(value["valid_frame_fraction"]) for value in camera_values.values()
            )
            camera_success = {
                camera_name: (
                    float(value["valid_frame_fraction"])
                    >= (
                        args.min_valid_fraction
                        if value.get("min_valid_fraction") is None
                        else float(value["min_valid_fraction"])
                    )
                    and int(
                        value.get(
                            "selected_object_count",
                            int(float(value["valid_frame_fraction"]) > 0),
                        )
                    )
                    >= int(value.get("min_instances", 1))
                )
                for camera_name, value in camera_values.items()
            }
            if not any(camera_success.values()):
                low_quality_prompts.append(
                    {
                        "episode_position": episode_index,
                        "suite": metadata["suite"],
                        "episode_index": int(metadata["episode_index"]),
                        "task": metadata["task"],
                        "prompt_index": prompt_index,
                        "best_camera_valid_fraction": best_fraction,
                        "camera_success": camera_success,
                        "cameras": camera_values,
                    }
                )
        processed_episodes.append(episode_report)
        if fraction < args.min_valid_fraction:
            low_quality_episodes.append(episode_report)

    camera_names = list(manifest["camera_keys"])
    report: dict[str, Any] = {
        "format": manifest["format"],
        "status": manifest["status"],
        "num_frames": int(manifest["num_frames"]),
        "num_episodes": int(len(episode_starts)),
        "processed_episode_count": processed_episode_count,
        "complete_processed_episode_count": complete_processed_episode_count,
        "processed_fraction": float(processed_array.mean()),
        "valid_fraction_processed": float(
            observed_valid.sum() / max(int(processed_array.sum()), 1)
        ),
        "endpoint_pair_valid_fraction": float(endpoint_valid / max(endpoint_total, 1)),
        "confidence_quantiles_valid": _quantiles(np.asarray(confidence)[observed_valid]),
        "area_ratio_quantiles_valid": _quantiles(np.asarray(area_ratio)[observed_valid]),
        "low_quality_episode_count": len(low_quality_episodes),
        "low_quality_episodes": low_quality_episodes[:100],
        "missing_prompt_stats_count": missing_prompt_stats_count,
        "low_quality_prompt_count": len(low_quality_prompts),
        "low_quality_prompts": low_quality_prompts[:200],
        "low_quality_camera_prompt_count": len(low_quality_camera_prompts),
        "low_quality_camera_prompts": low_quality_camera_prompts[:400],
        "processed_episodes": processed_episodes,
        "cameras": {},
    }
    for camera_index, camera_name in enumerate(camera_names):
        camera_processed = processed_array[:, camera_index]
        camera_valid = observed_valid[:, camera_index]
        report["cameras"][camera_name] = {
            "processed_fraction": float(camera_processed.mean()),
            "valid_fraction_processed": float(
                camera_valid.sum() / max(int(camera_processed.sum()), 1)
            ),
            "confidence_quantiles_valid": _quantiles(
                np.asarray(confidence)[:, camera_index][camera_valid]
            ),
            "area_ratio_quantiles_valid": _quantiles(
                np.asarray(area_ratio)[:, camera_index][camera_valid]
            ),
        }

    serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
    print(serialized, end="")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    endpoint_threshold = (
        args.min_valid_fraction
        if args.min_endpoint_pair_valid_fraction is None
        else args.min_endpoint_pair_valid_fraction
    )
    if report["status"] == "complete" and report["endpoint_pair_valid_fraction"] < endpoint_threshold:
        raise SystemExit(
            f"Endpoint valid fraction {report['endpoint_pair_valid_fraction']:.4f} is below "
            f"{endpoint_threshold:.4f}."
        )
    if report["status"] == "complete" and (
        report["missing_prompt_stats_count"] or report["low_quality_prompt_count"]
    ):
        raise SystemExit(
            "Complete mask store failed per-prompt coverage: "
            f"missing={report['missing_prompt_stats_count']}, "
            f"low_quality={report['low_quality_prompt_count']}."
        )


if __name__ == "__main__":
    main()
