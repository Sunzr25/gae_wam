#!/usr/bin/env python3
"""Prepare a local RoboTwin 2.0 LeRobot-v3 dataset for ImageWAM training."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"
EXPECTED_CAMERAS = {
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
}


def _atomic_json_dump(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _load_episode_rows(dataset_root: Path) -> list[dict[str, Any]]:
    paths = sorted((dataset_root / "meta" / "episodes").glob("chunk-*/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No episode metadata found under {dataset_root / 'meta' / 'episodes'}")
    rows: list[dict[str, Any]] = []
    columns = ["episode_index", "dataset_from_index", "dataset_to_index", "tasks", "length"]
    for path in paths:
        rows.extend(pq.read_table(path, columns=columns).to_pylist())
    rows.sort(key=lambda row: int(row["episode_index"]))
    return rows


def _validate_dataset(dataset_root: Path, info: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    if str(info.get("codebase_version")) != "v3.0":
        raise ValueError(f"Expected LeRobot v3.0, got {info.get('codebase_version')!r}")
    if int(info.get("total_episodes", -1)) != len(rows):
        raise ValueError(
            f"Episode metadata mismatch: info={info.get('total_episodes')} rows={len(rows)}"
        )
    if [int(row["episode_index"]) for row in rows] != list(range(len(rows))):
        raise ValueError("RoboTwin episode_index values must be contiguous and zero-based.")
    if int(rows[-1]["dataset_to_index"]) != int(info.get("total_frames", -1)):
        raise ValueError(
            f"Frame metadata mismatch: episodes end at {rows[-1]['dataset_to_index']}, "
            f"info says {info.get('total_frames')}"
        )
    features = info.get("features", {})
    missing_cameras = sorted(EXPECTED_CAMERAS.difference(features))
    if missing_cameras:
        raise ValueError(f"Missing RoboTwin camera features: {missing_cameras}")
    for key in ("action", "observation.state"):
        shape = features.get(key, {}).get("shape")
        if shape != [14]:
            raise ValueError(f"Expected {key} shape [14], got {shape}")
    data_files = sorted((dataset_root / "data").glob("chunk-*/*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"No frame parquet files found under {dataset_root / 'data'}")
    for camera in EXPECTED_CAMERAS:
        if not any((dataset_root / "videos" / camera).glob("chunk-*/*.mp4")):
            raise FileNotFoundError(f"No videos found for {camera}")


def _select_protocol_episodes(
    rows: list[dict[str, Any]],
    protocol: str,
    period: int,
    clean_per_task: int,
) -> list[int]:
    if protocol == "full":
        return [int(row["episode_index"]) for row in rows]
    if len(rows) % period:
        raise ValueError(f"Episode count {len(rows)} is not divisible by period={period}")
    selected = [
        int(row["episode_index"])
        for row in rows
        if int(row["episode_index"]) % period < clean_per_task
    ]
    expected = (len(rows) // period) * clean_per_task
    if len(selected) != expected:
        raise ValueError(f"Expected {expected} clean episodes, got {len(selected)}")
    return selected


def _split_episodes(
    selected: list[int],
    val_proportion: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    shuffled = list(selected)
    np.random.default_rng(seed).shuffle(shuffled)
    split_idx = int(len(shuffled) * (1.0 - val_proportion))
    return shuffled[:split_idx], shuffled[split_idx:]


def _field_stats(values: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "min": values.min(axis=0),
        "max": values.max(axis=0),
        "mean": values.mean(axis=0),
        "var": values.var(axis=0, ddof=1),
        "q01": np.quantile(values, 0.01, axis=0),
        "q99": np.quantile(values, 0.99, axis=0),
    }


def _aggregate_episode_stats(records: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    if not records:
        raise ValueError("No episode statistics were collected.")
    means = np.stack([record["mean"] for record in records]).astype(np.float64)
    variances = np.stack([record["var"] for record in records]).astype(np.float64)
    stepwise_mean = means.mean(axis=0)
    stepwise_std = np.sqrt(
        np.maximum((variances + (means - stepwise_mean) ** 2).mean(axis=0), 0.0)
    )
    global_mean = means.mean(axis=tuple(range(means.ndim - 1)))
    global_std = np.sqrt(
        np.maximum(
            (variances + (means - global_mean) ** 2).mean(
                axis=tuple(range(means.ndim - 1))
            ),
            0.0,
        )
    )
    stepwise_min = np.stack([record["min"] for record in records]).min(axis=0)
    stepwise_max = np.stack([record["max"] for record in records]).max(axis=0)
    stepwise_q01 = np.stack([record["q01"] for record in records]).min(axis=0)
    stepwise_q99 = np.stack([record["q99"] for record in records]).max(axis=0)
    return {
        "stepwise_min": stepwise_min.tolist(),
        "stepwise_max": stepwise_max.tolist(),
        "global_min": stepwise_min.min(axis=tuple(range(stepwise_min.ndim - 1))).tolist(),
        "global_max": stepwise_max.max(axis=tuple(range(stepwise_max.ndim - 1))).tolist(),
        "stepwise_q01": stepwise_q01.tolist(),
        "stepwise_q99": stepwise_q99.tolist(),
        "global_q01": stepwise_q01.min(axis=tuple(range(stepwise_q01.ndim - 1))).tolist(),
        "global_q99": stepwise_q99.max(axis=tuple(range(stepwise_q99.ndim - 1))).tolist(),
        "stepwise_mean": stepwise_mean.tolist(),
        "stepwise_std": stepwise_std.tolist(),
        "global_mean": global_mean.tolist(),
        "global_std": global_std.tolist(),
    }


def _compute_imagewam_stats(
    dataset_root: Path,
    selected_episodes: list[int],
    action_horizon: int,
) -> dict[str, Any]:
    selected = set(selected_episodes)
    selected_array = np.asarray(sorted(selected), dtype=np.int64)
    found: set[int] = set()
    action_records: list[dict[str, np.ndarray]] = []
    state_records: list[dict[str, np.ndarray]] = []
    total_frames = 0

    for path in sorted((dataset_root / "data").glob("chunk-*/*.parquet")):
        table = pq.read_table(path, columns=["episode_index", "action", "observation.state"])
        episode_indices = np.asarray(table["episode_index"].to_numpy(), dtype=np.int64)
        keep = np.isin(episode_indices, selected_array, assume_unique=False)
        if not bool(keep.any()):
            continue
        table = table.filter(pa.array(keep))
        episode_indices = np.asarray(table["episode_index"].to_numpy(), dtype=np.int64)
        action = np.asarray(table["action"].to_pylist(), dtype=np.float64)
        state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)

        boundaries = np.concatenate(
            ([0], np.flatnonzero(episode_indices[1:] != episode_indices[:-1]) + 1, [len(episode_indices)])
        )
        for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
            episode_index = int(episode_indices[start])
            if episode_index in found:
                raise ValueError(f"Episode {episode_index} appears in more than one data segment.")
            found.add(episode_index)
            action_episode = action[start:end]
            state_episode = state[start:end, None, :]
            if len(action_episode) < 2:
                raise ValueError(f"Episode {episode_index} is too short for variance statistics.")
            base = np.arange(len(action_episode), dtype=np.int64)[:, None]
            offsets = np.arange(action_horizon, dtype=np.int64)[None, :]
            indices = np.minimum(base + offsets, len(action_episode) - 1)
            action_windows = action_episode[indices]
            action_records.append(_field_stats(action_windows))
            state_records.append(_field_stats(state_episode))
            total_frames += len(action_episode)
        print(
            f"processed {path.name}: selected_episodes={len(found)}/{len(selected)} "
            f"selected_frames={total_frames}",
            flush=True,
        )

    missing = sorted(selected.difference(found))
    if missing:
        raise ValueError(f"Missing {len(missing)} selected episodes in data parquet; first={missing[:10]}")
    return {
        "state": {"default": _aggregate_episode_stats(state_records)},
        "action": {"default": _aggregate_episode_stats(action_records)},
        "num_episodes": len(selected_episodes),
        "num_transition": total_frames,
    }


def _write_index_cache(
    path: Path,
    dataset_root: Path,
    info: dict[str, Any],
    episode_rows: dict[int, dict[str, Any]],
    episodes: list[int],
) -> None:
    info_path = dataset_root / "meta" / "info.json"
    stat = info_path.stat()
    payload = {
        "version": 1,
        "roots": [
            {
                "root": str(dataset_root),
                "repo_id": str(dataset_root),
                "episodes": episodes,
                "num_frames": int(sum(int(episode_rows[idx]["length"]) for idx in episodes)),
                "episode_lengths": [int(episode_rows[idx]["length"]) for idx in episodes],
                "info": info,
                "signature": {
                    "info_mtime_ns": int(stat.st_mtime_ns),
                    "info_size": int(stat.st_size),
                },
            }
        ],
    }
    _atomic_json_dump(payload, path)


def _prompt_manifest(
    episode_rows: dict[int, dict[str, Any]],
    selected_episodes: list[int],
    context_len: int,
) -> dict[str, Any]:
    prompts: dict[str, dict[str, str]] = {}
    for episode_index in selected_episodes:
        for task in episode_rows[episode_index].get("tasks") or []:
            prompt = DEFAULT_PROMPT.format(task=str(task))
            digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            prompts.setdefault(
                digest,
                {
                    "sha256": digest,
                    "prompt": prompt,
                    "cache_filename": f"{digest}.qwen3_flux2_len{context_len}.pt",
                },
            )
    return {
        "format": "imagewam_qwen_prompt_manifest_v1",
        "qwen_context_len": context_len,
        "num_prompts": len(prompts),
        "prompts": list(prompts.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol", choices=("clean", "full"), default="clean")
    parser.add_argument("--period", type=int, default=550)
    parser.add_argument("--clean-per-task", type=int, default=50)
    parser.add_argument("--val-proportion", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--action-horizon", type=int, default=16)
    parser.add_argument("--qwen-context-len", type=int, default=512)
    args = parser.parse_args()

    dataset_root = args.dataset_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    info_path = dataset_root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing RoboTwin info.json: {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    rows = _load_episode_rows(dataset_root)
    _validate_dataset(dataset_root, info, rows)
    episode_rows = {int(row["episode_index"]): row for row in rows}

    selected = _select_protocol_episodes(
        rows,
        protocol=args.protocol,
        period=args.period,
        clean_per_task=args.clean_per_task,
    )
    train_episodes, val_episodes = _split_episodes(selected, args.val_proportion, args.seed)
    stats = _compute_imagewam_stats(dataset_root, train_episodes, args.action_horizon)
    stats["preparation"] = {
        "dataset_root": str(dataset_root),
        "protocol": args.protocol,
        "seed": args.seed,
        "val_proportion": args.val_proportion,
        "action_horizon": args.action_horizon,
        "selected_episodes": len(selected),
        "train_episodes": len(train_episodes),
        "val_episodes": len(val_episodes),
    }

    suffix = args.protocol
    stats_path = output_dir / f"dataset_stats_{suffix}.json"
    train_index_path = output_dir / f"lerobot_v3_index_{suffix}_train.json"
    val_index_path = output_dir / f"lerobot_v3_index_{suffix}_val.json"
    prompt_manifest_path = output_dir / f"qwen_prompts_{suffix}_len{args.qwen_context_len}.json"
    report_path = output_dir / f"preparation_{suffix}.json"

    _atomic_json_dump(stats, stats_path)
    _write_index_cache(train_index_path, dataset_root, info, episode_rows, train_episodes)
    _write_index_cache(val_index_path, dataset_root, info, episode_rows, val_episodes)
    prompts = _prompt_manifest(episode_rows, selected, args.qwen_context_len)
    _atomic_json_dump(prompts, prompt_manifest_path)
    report = {
        "status": "ready_for_qwen_cache_and_action_init",
        "dataset_root": str(dataset_root),
        "codebase_version": info["codebase_version"],
        "total_episodes": int(info["total_episodes"]),
        "total_frames": int(info["total_frames"]),
        "protocol": args.protocol,
        "benchmark_tasks": len(rows) // args.period,
        "selected_episodes": len(selected),
        "train_episodes": len(train_episodes),
        "val_episodes": len(val_episodes),
        "unique_language_prompts": prompts["num_prompts"],
        "stats_path": str(stats_path),
        "train_index_path": str(train_index_path),
        "val_index_path": str(val_index_path),
        "prompt_manifest_path": str(prompt_manifest_path),
    }
    _atomic_json_dump(report, report_path)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
