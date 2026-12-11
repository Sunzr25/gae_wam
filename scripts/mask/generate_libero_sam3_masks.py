#!/usr/bin/env python3
"""Generate frame-deduplicated LIBERO masks with the official SAM 3 video API."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


SUITES = (
    "libero_spatial_no_noops_lerobot",
    "libero_object_no_noops_lerobot",
    "libero_goal_no_noops_lerobot",
    "libero_10_no_noops_lerobot",
)
CAMERA_KEYS = (
    "observation.images.image",
    "observation.images.wrist_image",
)
FORMAT_VERSION = "packed_frames_v1"
MASK_GENERATION_VERSION = "best_seed_alias_fallback_all_targets_required_v3"
PROMPT_SCHEMA_VERSION = "normalized_target_alias_v2"


@dataclass(frozen=True)
class Episode:
    suite: str
    episode_index: int
    task: str
    length: int
    global_start: int
    global_end: int


@dataclass(frozen=True)
class PromptCandidate:
    text: str
    selection: str = "max_motion"
    seed_fractions: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75)


@dataclass(frozen=True)
class PromptSpec:
    target: str
    candidates: tuple[PromptCandidate, ...]
    min_instances: int = 1
    min_valid_fraction: float | None = None
    min_area_ratio: float | None = None
    max_area_ratio: float | None = None
    merge_seed_attempts: bool = False


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_episode_index(data_root: Path) -> tuple[list[Episode], list[dict[str, Any]]]:
    episodes: list[Episode] = []
    roots: list[dict[str, Any]] = []
    global_offset = 0
    for suite in SUITES:
        suite_root = data_root / suite
        info_path = suite_root / "meta" / "info.json"
        episode_path = suite_root / "meta" / "episodes.jsonl"
        if not info_path.exists() or not episode_path.exists():
            raise FileNotFoundError(f"Incomplete LIBERO dataset root: {suite_root}")
        with info_path.open("r", encoding="utf-8") as f:
            info = json.load(f)
        records = _read_jsonl(episode_path)
        root_start = global_offset
        for record in records:
            length = int(record["length"])
            task_values = record.get("tasks", [])
            if len(task_values) != 1:
                raise ValueError(
                    f"Expected one task for {suite} episode {record['episode_index']}, got {task_values}."
                )
            episodes.append(
                Episode(
                    suite=suite,
                    episode_index=int(record["episode_index"]),
                    task=str(task_values[0]),
                    length=length,
                    global_start=global_offset,
                    global_end=global_offset + length,
                )
            )
            global_offset += length
        expected_frames = int(info["total_frames"])
        actual_frames = global_offset - root_start
        if actual_frames != expected_frames:
            raise ValueError(
                f"Frame count mismatch in {suite}: metadata={expected_frames}, episodes={actual_frames}."
            )
        roots.append(
            {
                "name": suite,
                "start": root_start,
                "end": global_offset,
                "num_frames": expected_frames,
                "num_episodes": len(records),
            }
        )
    return episodes, roots


VALID_SELECTIONS = {
    "all",
    "balanced",
    "max_motion",
    "max_area",
    "max_reference_overlap",
    "top2_balanced",
    "top2_motion",
    "top2_area",
}


def _target_id(text: str, index: int) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return value or f"target_{index}"


def _normalize_candidate(
    task: str,
    value: Any,
    default_selection: str,
    default_seed_fractions: tuple[float, ...],
) -> PromptCandidate:
    if isinstance(value, str):
        text = value.strip()
        selection = default_selection
        seed_fractions = default_seed_fractions
    elif isinstance(value, dict):
        text = str(value.get("text", "")).strip()
        selection = str(value.get("selection", default_selection))
        raw_seed_fractions = value.get("seed_fractions", default_seed_fractions)
        if not isinstance(raw_seed_fractions, list | tuple) or not raw_seed_fractions:
            raise ValueError(
                f"Invalid seed_fractions for task {task!r}: {raw_seed_fractions!r}"
            )
        seed_fractions = tuple(float(fraction) for fraction in raw_seed_fractions)
    else:
        raise ValueError(f"Invalid prompt candidate for task {task!r}: {value!r}")
    if (
        not text
        or selection not in VALID_SELECTIONS
        or any(not 0.0 <= fraction <= 1.0 for fraction in seed_fractions)
    ):
        raise ValueError(
            f"Invalid prompt candidate for task {task!r}: "
            f"text={text!r}, selection={selection!r}, "
            f"seed_fractions={seed_fractions!r}."
        )
    return PromptCandidate(
        text=text,
        selection=selection,
        seed_fractions=tuple(dict.fromkeys(seed_fractions)),
    )


def _normalize_prompt_specs(task: str, values: Any) -> list[PromptSpec]:
    if not isinstance(values, list) or not values:
        raise ValueError(f"Task {task!r} must map to a non-empty prompt list.")
    specs: list[PromptSpec] = []
    for index, value in enumerate(values):
        if isinstance(value, str):
            text = value.strip()
            selection = "max_motion"
            target = _target_id(text, index)
            candidates = (PromptCandidate(text=text, selection=selection),)
            min_instances = 1
            min_valid_fraction = None
            min_area_ratio = None
            max_area_ratio = None
            merge_seed_attempts = False
        elif isinstance(value, dict):
            selection = str(value.get("selection", "max_motion"))
            raw_seed_fractions = value.get("seed_fractions", [0.0, 0.25, 0.5, 0.75])
            if not isinstance(raw_seed_fractions, list) or not raw_seed_fractions:
                raise ValueError(
                    f"Task {task!r} seed_fractions must be a non-empty list."
                )
            seed_fractions = tuple(float(fraction) for fraction in raw_seed_fractions)
            aliases = value.get("aliases")
            if aliases is not None:
                if not isinstance(aliases, list) or not aliases:
                    raise ValueError(
                        f"Task {task!r} target aliases must be a non-empty list."
                    )
                candidates = tuple(
                    _normalize_candidate(task, alias, selection, seed_fractions)
                    for alias in aliases
                )
                fallback_text = candidates[0].text
            else:
                fallback_text = str(value.get("text", "")).strip()
                candidates = (
                    _normalize_candidate(task, value, selection, seed_fractions),
                )
            target = str(value.get("target") or _target_id(fallback_text, index)).strip()
            min_instances = int(value.get("min_instances", 1))
            raw_min_valid_fraction = value.get("min_valid_fraction")
            min_valid_fraction = (
                float(raw_min_valid_fraction) if raw_min_valid_fraction is not None else None
            )
            raw_min_area_ratio = value.get("min_area_ratio")
            min_area_ratio = (
                float(raw_min_area_ratio) if raw_min_area_ratio is not None else None
            )
            raw_max_area_ratio = value.get("max_area_ratio")
            max_area_ratio = (
                float(raw_max_area_ratio) if raw_max_area_ratio is not None else None
            )
            merge_seed_attempts = bool(value.get("merge_seed_attempts", False))
        else:
            raise ValueError(f"Invalid prompt entry for task {task!r}: {value!r}")
        if not target or not candidates or min_instances < 1 or (
            min_valid_fraction is not None and not 0.0 <= min_valid_fraction <= 1.0
        ) or (
            min_area_ratio is not None and not 0.0 <= min_area_ratio <= 1.0
        ) or (
            max_area_ratio is not None and not 0.0 <= max_area_ratio <= 1.0
        ) or (
            min_area_ratio is not None
            and max_area_ratio is not None
            and min_area_ratio > max_area_ratio
        ):
            raise ValueError(
                f"Invalid target for task {task!r}: target={target!r}, "
                f"min_instances={min_instances!r}, min_valid_fraction={min_valid_fraction!r}, "
                f"area=({min_area_ratio!r}, {max_area_ratio!r})."
            )
        specs.append(
            PromptSpec(
                target=target,
                candidates=candidates,
                min_instances=min_instances,
                min_valid_fraction=min_valid_fraction,
                min_area_ratio=min_area_ratio,
                max_area_ratio=max_area_ratio,
                merge_seed_attempts=merge_seed_attempts,
            )
        )
    targets = [spec.target for spec in specs]
    duplicates = sorted({target for target in targets if targets.count(target) > 1})
    if duplicates:
        raise ValueError(f"Task {task!r} has duplicate targets: {duplicates}")
    return specs


def load_prompt_map(path: Path, episodes: list[Episode]) -> dict[str, dict[str, list[PromptSpec]]]:
    with path.open("r", encoding="utf-8") as f:
        prompt_map = json.load(f)
    if not isinstance(prompt_map, dict):
        raise ValueError(f"Prompt map must be a JSON object: {path}")
    tasks = {episode.task for episode in episodes}
    missing = sorted(tasks - set(prompt_map))
    extra = sorted(set(prompt_map) - tasks)
    if missing or extra:
        raise ValueError(f"Prompt map mismatch. Missing={missing}, extra={extra}")
    normalized: dict[str, dict[str, list[PromptSpec]]] = {}
    for task, prompts in prompt_map.items():
        if isinstance(prompts, dict):
            unknown = set(prompts) - {"default", "external", "wrist"}
            if unknown:
                raise ValueError(f"Unknown camera prompt keys for task {task!r}: {sorted(unknown)}")
            camera_prompts = {
                camera: _normalize_prompt_specs(task, values)
                for camera, values in prompts.items()
            }
            if "default" not in camera_prompts and not {"external", "wrist"}.issubset(
                camera_prompts
            ):
                raise ValueError(
                    f"Task {task!r} needs `default` prompts or both `external` and `wrist`."
                )
            normalized[task] = camera_prompts
        else:
            normalized[task] = {"default": _normalize_prompt_specs(task, prompts)}
    return normalized


def prompts_for_camera(
    prompt_map: dict[str, dict[str, list[PromptSpec]]],
    task: str,
    camera_index: int,
) -> list[PromptSpec]:
    camera_name = "external" if camera_index == 0 else "wrist"
    task_prompts = prompt_map[task]
    if camera_name in task_prompts:
        return task_prompts[camera_name]
    return task_prompts["default"]


def load_episode_keys(path: Path) -> set[tuple[str, int]]:
    records = _read_jsonl(path)
    keys: set[tuple[str, int]] = set()
    for position, record in enumerate(records, start=1):
        suite = str(record.get("suite", "")).strip()
        episode_index = record.get("episode_index")
        if not suite or isinstance(episode_index, bool) or not isinstance(episode_index, int):
            raise ValueError(
                f"Invalid episode selector at {path}:{position}; "
                "expected JSON with string `suite` and integer `episode_index`."
            )
        keys.add((suite, episode_index))
    if not keys:
        raise ValueError(f"Episode selector is empty: {path}")
    return keys


def select_episodes(
    episodes: list[Episode],
    tasks: list[str] | None,
    one_episode_per_task: bool,
    episode_keys: set[tuple[str, int]] | None = None,
    num_shards: int = 1,
    shard_index: int = 0,
) -> list[Episode]:
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError(
            f"Invalid shard configuration: shard_index={shard_index}, num_shards={num_shards}."
        )
    selected = episodes
    if tasks:
        requested_tasks = set(tasks)
        unknown_tasks = sorted(requested_tasks - {episode.task for episode in episodes})
        if unknown_tasks:
            raise ValueError(f"Unknown --task values: {unknown_tasks}")
        selected = [episode for episode in selected if episode.task in requested_tasks]
    if episode_keys:
        available_keys = {(episode.suite, episode.episode_index) for episode in episodes}
        unknown_keys = sorted(episode_keys - available_keys)
        if unknown_keys:
            raise ValueError(f"Unknown episode selector values: {unknown_keys[:5]}")
        selected = [
            episode
            for episode in selected
            if (episode.suite, episode.episode_index) in episode_keys
        ]
    if one_episode_per_task:
        seen_tasks: set[str] = set()
        unique_episodes: list[Episode] = []
        for episode in selected:
            if episode.task not in seen_tasks:
                unique_episodes.append(episode)
                seen_tasks.add(episode.task)
        selected = unique_episodes
    selected = [
        episode for position, episode in enumerate(selected) if position % num_shards == shard_index
    ]
    return selected


def video_path(data_root: Path, episode: Episode, camera_key: str) -> Path:
    chunk = episode.episode_index // 1000
    return (
        data_root
        / episode.suite
        / "videos"
        / f"chunk-{chunk:03d}"
        / camera_key
        / f"episode_{episode.episode_index:06d}.mp4"
    )


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    temp_path.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def create_manifest(
    args: argparse.Namespace,
    episodes: list[Episode],
    roots: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "format": FORMAT_VERSION,
        "mask_generation_version": MASK_GENERATION_VERSION,
        "prompt_schema_version": PROMPT_SCHEMA_VERSION,
        "alias_selection_policy": "first_qualified_else_best_coverage",
        "seed_selection_policy": "first_qualified_else_best_valid_coverage",
        "union_policy": "all_required_targets_valid_before_union",
        "status": "incomplete",
        "generator": "official_sam3_video_predictor",
        "sam_version": args.sam_version,
        "checkpoint_source": args.checkpoint_source
        or (
            f"local:{args.checkpoint.name}"
            if args.checkpoint is not None
            else f"huggingface:facebook/{args.sam_version}"
        ),
        "checkpoint_sha256": sha256_file(args.checkpoint) if args.checkpoint is not None else None,
        "prompt_map_sha256": hashlib.sha256(args.prompt_map.read_bytes()).hexdigest(),
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "video_input_mode": args.video_input_mode,
        "num_frames": episodes[-1].global_end,
        "num_cameras": len(CAMERA_KEYS),
        "height": args.height,
        "width": args.width,
        "camera_keys": list(CAMERA_KEYS),
        "observation_offsets": list(args.observation_offsets),
        "confidence_threshold": args.confidence_threshold,
        "min_area_ratio": args.min_area_ratio,
        "max_area_ratio": args.max_area_ratio,
        "dataset_roots": roots,
        "files": {
            "masks": "masks.npy",
            "valid": "valid.npy",
            "confidence": "confidence.npy",
            "processed": "processed.npy",
            "area_ratio": "area_ratio.npy",
            "episode_starts": "episode_starts.npy",
            "episode_ends": "episode_ends.npy",
            "episodes": "episodes.jsonl",
            "prompt_stats": "prompt_stats.json",
        },
    }


def initialize_store(
    output_dir: Path,
    manifest: dict[str, Any],
    episodes: list[Episode],
    overwrite: bool,
) -> dict[str, np.ndarray]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists() and not overwrite:
        with manifest_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        immutable_keys = (
            "format",
            "mask_generation_version",
            "prompt_schema_version",
            "alias_selection_policy",
            "seed_selection_policy",
            "union_policy",
            "generator",
            "sam_version",
            "checkpoint_source",
            "checkpoint_sha256",
            "prompt_map_sha256",
            "num_shards",
            "shard_index",
            "video_input_mode",
            "num_frames",
            "num_cameras",
            "height",
            "width",
            "camera_keys",
            "observation_offsets",
            "confidence_threshold",
            "min_area_ratio",
            "max_area_ratio",
            "dataset_roots",
        )
        mismatches = [key for key in immutable_keys if existing.get(key) != manifest.get(key)]
        if mismatches:
            raise ValueError(f"Existing mask store is incompatible for keys: {mismatches}")
        manifest = existing
        if "prompt_stats" not in manifest["files"]:
            manifest["files"]["prompt_stats"] = "prompt_stats.json"
            write_json_atomic(manifest_path, manifest)
    else:
        if manifest_path.exists() and overwrite:
            for relative_path in manifest["files"].values():
                path = output_dir / relative_path
                if path.exists():
                    path.unlink()
        write_json_atomic(manifest_path, manifest)

    files = manifest["files"]
    num_frames = int(manifest["num_frames"])
    num_cameras = int(manifest["num_cameras"])
    packed_width = (int(manifest["width"]) + 7) // 8

    def open_array(name: str, dtype: np.dtype, shape: tuple[int, ...]) -> np.ndarray:
        path = output_dir / files[name]
        mode = "r+" if path.exists() else "w+"
        return np.lib.format.open_memmap(path, mode=mode, dtype=dtype, shape=shape)

    arrays = {
        "masks": open_array(
            "masks",
            np.uint8,
            (num_frames, num_cameras, int(manifest["height"]), packed_width),
        ),
        "valid": open_array("valid", np.bool_, (num_frames, num_cameras)),
        "confidence": open_array("confidence", np.float16, (num_frames, num_cameras)),
        "processed": open_array("processed", np.bool_, (num_frames, num_cameras)),
        "area_ratio": open_array("area_ratio", np.float16, (num_frames, num_cameras)),
    }
    starts_path = output_dir / files["episode_starts"]
    ends_path = output_dir / files["episode_ends"]
    expected_starts = np.asarray([episode.global_start for episode in episodes], dtype=np.int64)
    expected_ends = np.asarray([episode.global_end for episode in episodes], dtype=np.int64)
    if starts_path.exists() and not np.array_equal(np.load(starts_path), expected_starts):
        raise ValueError("Existing episode_starts.npy does not match LIBERO metadata.")
    if ends_path.exists() and not np.array_equal(np.load(ends_path), expected_ends):
        raise ValueError("Existing episode_ends.npy does not match LIBERO metadata.")
    np.save(starts_path, expected_starts)
    np.save(ends_path, expected_ends)
    episodes_path = output_dir / files["episodes"]
    expected_episode_text = "".join(
        json.dumps(as_episode, sort_keys=True) + "\n"
        for as_episode in (
            {
                "suite": episode.suite,
                "episode_index": episode.episode_index,
                "task": episode.task,
                "length": episode.length,
                "global_start": episode.global_start,
                "global_end": episode.global_end,
            }
            for episode in episodes
        )
    )
    if episodes_path.exists() and episodes_path.read_text(encoding="utf-8") != expected_episode_text:
        raise ValueError("Existing episodes.jsonl does not match LIBERO metadata.")
    episodes_path.write_text(expected_episode_text, encoding="utf-8")
    return arrays


def parse_frame_instances(
    output: dict[str, Any],
    confidence_threshold: float,
) -> dict[int, tuple[np.ndarray, float]]:
    object_ids = np.asarray(output.get("out_obj_ids", []), dtype=np.int64).reshape(-1)
    masks = np.asarray(output.get("out_binary_masks", []))
    probabilities = np.asarray(output.get("out_probs", []), dtype=np.float32).reshape(-1)
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim != 3 or masks.shape[0] == 0 or object_ids.size != masks.shape[0]:
        return {}
    if probabilities.size != masks.shape[0]:
        probabilities = np.ones(masks.shape[0], dtype=np.float32)
    return {
        int(object_id): (mask.astype(bool), float(score))
        for object_id, mask, score in zip(object_ids, masks, probabilities, strict=True)
        if score >= confidence_threshold and mask.any()
    }


def select_object_ids(
    frame_instances: dict[int, dict[int, tuple[np.ndarray, float]]],
    selection: str,
    min_area_ratio: float = 0.0,
    max_area_ratio: float = 1.0,
    reference_mask: np.ndarray | None = None,
    reference_frame_index: int = 0,
) -> set[int]:
    object_ids = sorted(
        {object_id for instances in frame_instances.values() for object_id in instances}
    )
    if selection == "all" or (
        len(object_ids) <= 1 and selection != "max_reference_overlap"
    ):
        return set(object_ids)

    if selection == "max_reference_overlap" and reference_mask is None:
        raise ValueError("max_reference_overlap requires a reference_mask.")

    area_metric = selection in {"max_area", "top2_area"}
    scores: dict[int, float] = {}
    for object_id in object_ids:
        values = [
            instances[object_id]
            for _, instances in sorted(frame_instances.items())
            if object_id in instances
        ]
        masks = [value[0] for value in values]
        median_area = float(np.median([mask.mean() for mask in masks]))
        if selection == "max_reference_overlap":


            value = frame_instances.get(reference_frame_index, {}).get(object_id)
            if value is None:
                continue
            mask = np.asarray(value[0], dtype=bool)
            reference = np.asarray(reference_mask, dtype=bool)
            if mask.shape != reference.shape:
                reference = resize_mask(reference, mask.shape[1], mask.shape[0])
            intersection = float(np.logical_and(mask, reference).sum())
            union = float(np.logical_or(mask, reference).sum())
            scores[object_id] = intersection / union if union else 0.0
            continue
        if selection in {"balanced", "top2_balanced"} and not (
            min_area_ratio <= median_area <= max_area_ratio
        ):
            continue
        if area_metric:
            scores[object_id] = median_area
            continue
        centroids = []
        for mask in masks:
            ys, xs = np.nonzero(mask)
            centroids.append((float(xs.mean()), float(ys.mean())))
        coordinates = np.asarray(centroids, dtype=np.float32)
        span = np.ptp(coordinates, axis=0) if len(coordinates) > 1 else np.zeros(2)
        if selection in {"max_motion", "top2_motion"}:
            scores[object_id] = float(np.linalg.norm(span))
            continue
        frame_scale = float(np.sqrt(masks[0].shape[0] ** 2 + masks[0].shape[1] ** 2))
        steps = (
            np.linalg.norm(np.diff(coordinates, axis=0), axis=1) / max(frame_scale, 1.0)
            if len(coordinates) > 1
            else np.zeros(1, dtype=np.float32)
        )
        coverage = len(values) / max(len(frame_instances), 1)
        median_confidence = float(np.median([value[1] for value in values]))
        continuity = 1.0 - min(float(np.median(steps)), 1.0)
        normalized_span = min(float(np.linalg.norm(span)) / max(frame_scale, 1.0), 1.0)
        scores[object_id] = (
            2.0 * coverage
            + median_confidence
            + 0.5 * continuity
            + 0.1 * normalized_span
        )
    count = 2 if selection in {"top2_motion", "top2_area", "top2_balanced"} else 1
    ranked = sorted(scores, key=scores.__getitem__, reverse=True)
    if selection == "max_reference_overlap":


        ranked = [object_id for object_id in ranked if scores[object_id] > 0.0]
    return set(ranked[:count])


def merge_selected_instances(
    frame_instances: dict[int, dict[int, tuple[np.ndarray, float]]],
    selected_ids: set[int],
    min_instances: int = 1,
) -> dict[int, tuple[np.ndarray, float]]:
    outputs: dict[int, tuple[np.ndarray, float]] = {}
    for frame_index, instances in frame_instances.items():
        selected = [instances[object_id] for object_id in selected_ids if object_id in instances]
        if len(selected) < min_instances:
            continue
        masks, scores = zip(*selected, strict=True)
        outputs[frame_index] = (np.any(np.stack(masks), axis=0), float(max(scores)))
    return outputs


def run_prompt_on_video(
    predictor: Any,
    path: Path,
    prompt: PromptCandidate,
    confidence_threshold: float,
    min_area_ratio: float = 0.0,
    max_area_ratio: float = 1.0,
    min_instances: int = 1,
    required_valid_fraction: float = 0.85,
    frame_count: int | None = None,
    reference_mask: np.ndarray | None = None,
    bounding_boxes_by_frame: dict[int, Any] | None = None,
    merge_seed_attempts: bool = False,
) -> tuple[
    dict[int, tuple[np.ndarray, float]],
    int,
    int | None,
    list[dict[str, Any]],
]:
    if frame_count is None and path.is_dir():
        frame_count = len(list(path.glob("*.png")))
    seed_fractions = prompt.seed_fractions if frame_count is not None else prompt.seed_fractions[:1]
    attempts: list[
        tuple[
            dict[int, tuple[np.ndarray, float]],
            int,
            int,
            dict[str, Any],
        ]
    ] = []
    for seed_fraction in seed_fractions:
        response = predictor.handle_request(
            {
                "type": "start_session",
                "resource_path": str(path),
                "offload_video_to_cpu": True,
                "offload_state_to_cpu": False,
            }
        )
        session_id = response["session_id"]
        try:
            if frame_count is None:


                seed_frame = 0
            else:
                seed_frame = int(round(seed_fraction * max(frame_count - 1, 0)))
            request: dict[str, Any] = {
                "type": "add_prompt",
                "session_id": session_id,
                "frame_index": seed_frame,
                "text": prompt.text,
                "output_prob_thresh": confidence_threshold,
            }
            seed_box = (
                None
                if bounding_boxes_by_frame is None
                else bounding_boxes_by_frame.get(seed_frame)
            )
            seed_boxes = None
            if seed_box is not None:
                seed_boxes = np.asarray(seed_box, dtype=np.float32)
                if seed_boxes.shape == (4,):
                    seed_boxes = seed_boxes[None]
                if (
                    seed_boxes.ndim != 2
                    or seed_boxes.shape[1] != 4
                    or seed_boxes.shape[0] != 1
                    or not bool(np.isfinite(seed_boxes).all())
                ):
                    raise ValueError(
                        "SAM3 video prompting requires exactly one normalized xywh box; "
                        f"frame {seed_frame} received {seed_box!r}."
                    )
                if bool((seed_boxes < 0).any()) or bool((seed_boxes > 1).any()):
                    raise ValueError(
                        "Normalized xywh boxes must be inside [0,1], got "
                        f"{seed_boxes.tolist()}."
                    )
                request["bounding_boxes"] = seed_boxes.tolist()
                request["bounding_box_labels"] = [1] * len(seed_boxes)
            response = predictor.handle_request(request)
            frame_instances: dict[int, dict[int, tuple[np.ndarray, float]]] = {}
            initial = parse_frame_instances(response["outputs"], confidence_threshold)
            if not initial:
                attempts.append(
                    (
                        {},
                        0,
                        seed_frame,
                        {
                            "seed_frame": seed_frame,
                            "selected_object_count": 0,
                            "detected_frame_fraction": 0.0,
                            "valid_frame_fraction": 0.0,
                            "forward_detected_frame_count": 0,
                            "backward_detected_frame_count": 0,
                            "used_box_prompt": seed_boxes is not None,
                            "box_prompt_count": 0 if seed_boxes is None else len(seed_boxes),
                        },
                    )
                )
                continue
            frame_instances[int(response["frame_index"])] = initial
            selection_reference = reference_mask
            reference_frame_index = 0
            if seed_boxes is not None and prompt.selection == "max_reference_overlap":


                sample_mask = next(iter(initial.values()))[0]
                height, width = sample_mask.shape
                selection_reference = np.zeros((height, width), dtype=np.bool_)
                for x, y, box_width, box_height in seed_boxes:
                    x0 = max(0, min(width - 1, int(np.floor(x * width))))
                    y0 = max(0, min(height - 1, int(np.floor(y * height))))
                    x1 = max(x0 + 1, min(width, int(np.ceil((x + box_width) * width))))
                    y1 = max(y0 + 1, min(height, int(np.ceil((y + box_height) * height))))
                    selection_reference[y0:y1, x0:x1] = True
                reference_frame_index = seed_frame
            direction_counts: dict[str, int] = {}
            directions = ("forward",) if seed_frame == 0 else ("forward", "backward")
            if frame_count is not None and seed_frame == frame_count - 1:
                directions = ("backward",)
            for direction in directions:
                detected_frames: set[int] = set()
                for response in predictor.handle_stream_request(
                    {
                        "type": "propagate_in_video",
                        "session_id": session_id,
                        "propagation_direction": direction,
                        "start_frame_index": seed_frame,
                        "output_prob_thresh": confidence_threshold,
                    }
                ):
                    instances = parse_frame_instances(response["outputs"], confidence_threshold)
                    if instances:
                        frame_index = int(response["frame_index"])
                        frame_instances[frame_index] = instances
                        detected_frames.add(frame_index)
                direction_counts[direction] = len(detected_frames)
            selected_ids = select_object_ids(
                frame_instances,
                prompt.selection,
                min_area_ratio=min_area_ratio,
                max_area_ratio=max_area_ratio,
                reference_mask=selection_reference,
                reference_frame_index=reference_frame_index,
            )
            outputs = merge_selected_instances(
                frame_instances,
                selected_ids,
                min_instances=min_instances,
            )
            valid_outputs = {
                frame_index: value
                for frame_index, value in outputs.items()
                if value[1] >= confidence_threshold
                and min_area_ratio <= float(value[0].mean()) <= max_area_ratio
            }
            denominator = max(frame_count or len(frame_instances), 1)
            valid_fraction = len(valid_outputs) / denominator
            attempt_stats = {
                "seed_frame": seed_frame,
                "selected_object_count": len(selected_ids),
                "detected_frame_fraction": len(outputs) / denominator,
                "valid_frame_fraction": valid_fraction,
                "forward_detected_frame_count": direction_counts.get("forward", 0),
                "backward_detected_frame_count": direction_counts.get("backward", 0),
                "used_box_prompt": seed_boxes is not None,
                "box_prompt_count": 0 if seed_boxes is None else len(seed_boxes),
            }
            attempts.append((valid_outputs, len(selected_ids), seed_frame, attempt_stats))
            if merge_seed_attempts:
                merged_frames = {
                    frame_index
                    for previous_outputs, *_ in attempts
                    for frame_index in previous_outputs
                }
                attempt_stats["merged_valid_frame_fraction"] = len(merged_frames) / denominator
                qualified = (
                    max(value[1] for value in attempts) >= min_instances
                    and len(merged_frames) / denominator >= required_valid_fraction
                )
            else:
                qualified = (
                    len(selected_ids) >= min_instances
                    and valid_fraction >= required_valid_fraction
                )
            if qualified:
                break
        finally:
            predictor.handle_request(
                {"type": "close_session", "session_id": session_id, "run_gc_collect": True}
            )
    if not attempts:
        return {}, 0, None, []
    if merge_seed_attempts:
        merged_outputs: dict[int, tuple[np.ndarray, float]] = {}
        contributors: dict[int, int] = {}
        for attempt_index, (outputs, _, _, _) in enumerate(attempts):
            for frame_index, value in outputs.items():
                if frame_index not in merged_outputs or value[1] > merged_outputs[frame_index][1]:
                    merged_outputs[frame_index] = value
                    contributors[frame_index] = attempt_index
        selected_count = max(value[1] for value in attempts)
        best_index = max(
            range(len(attempts)),
            key=lambda index: (
                len(attempts[index][0]),
                sum(score for _, score in attempts[index][0].values()),
            ),
        )
        seed_frame = attempts[best_index][2]
        contribution_counts = {
            index: sum(value == index for value in contributors.values())
            for index in range(len(attempts))
        }
        attempt_values = [
            {
                **value,
                "selected": contribution_counts[index] > 0,
                "contributed_frame_count": contribution_counts[index],
            }
            for index, (*_, value) in enumerate(attempts)
        ]
        return merged_outputs, selected_count, seed_frame, attempt_values
    chosen_index = max(
        range(len(attempts)),
        key=lambda index: (
            attempts[index][1] >= min_instances,
            attempts[index][3]["valid_frame_fraction"] >= required_valid_fraction,
            attempts[index][3]["valid_frame_fraction"],
            attempts[index][1],
        ),
    )
    outputs, selected_count, seed_frame, _ = attempts[chosen_index]
    attempt_values = [
        {**value, "selected": index == chosen_index}
        for index, (*_, value) in enumerate(attempts)
    ]
    return outputs, selected_count, seed_frame, attempt_values


def video_codec(path: Path) -> str:
    try:
        import av

        with av.open(str(path)) as container:
            stream = next(stream for stream in container.streams if stream.type == "video")
            codec_name = str(stream.codec_context.name).lower()
            if codec_name in {"av1", "libdav1d", "libaom-av1"}:
                return "av1"
            return codec_name
    except ImportError:
        pass
    if shutil.which("ffprobe") is None:
        raise RuntimeError(
            "PyAV or ffprobe is required for --video-input-mode=auto. "
            "Run scripts/mask/setup_sam3_env.sh to install PyAV."
        )
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip().lower()


def decode_video_with_pyav(path: Path, frame_dir: Path) -> int:
    import av

    decoded_frames = 0
    with av.open(str(path)) as container:
        for frame_index, frame in enumerate(container.decode(video=0)):
            rgb = frame.to_ndarray(format="rgb24")
            Image.fromarray(rgb).save(frame_dir / f"{frame_index:06d}.png")
            decoded_frames += 1
    return decoded_frames


@contextmanager
def prepared_video_resource(
    path: Path,
    expected_frames: int,
    input_mode: str,
):
    use_frames = input_mode == "ffmpeg-frames"
    if input_mode == "auto":
        use_frames = video_codec(path) == "av1"
    if not use_frames:
        yield path
        return
    with tempfile.TemporaryDirectory(prefix="mask_imagewam_frames_") as temp_dir:
        frame_dir = Path(temp_dir)
        try:
            decoded_frames = decode_video_with_pyav(path, frame_dir)
        except (ImportError, OSError, RuntimeError) as pyav_error:
            if shutil.which("ffmpeg") is None:
                raise RuntimeError(
                    "Failed to decode AV1 with PyAV and ffmpeg is unavailable. "
                    "Run scripts/mask/setup_sam3_env.sh to install PyAV."
                ) from pyav_error
            for frame_path in frame_dir.glob("*.png"):
                frame_path.unlink()
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(path),
                    "-vsync",
                    "0",
                    "-start_number",
                    "0",
                    str(frame_dir / "%06d.png"),
                ],
                check=True,
            )
            decoded_frames = len(list(frame_dir.glob("*.png")))
        if decoded_frames != expected_frames:
            raise RuntimeError(
                f"Decoded frame mismatch for {path}: expected {expected_frames}, got {decoded_frames}."
            )
        yield frame_dir


def resize_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    image = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    resized = image.resize((width, height), resample=Image.Resampling.NEAREST)
    return np.asarray(resized, dtype=np.uint8) > 0


def annotate_video(
    predictor: Any,
    path: Path,
    prompts: list[PromptSpec],
    num_frames: int,
    args: argparse.Namespace,
    *,
    bounding_boxes_by_frame: dict[int, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    masks = np.zeros((num_frames, args.height, args.width), dtype=np.bool_)
    confidence = np.zeros(num_frames, dtype=np.float32)
    prompt_stats: list[dict[str, Any]] = []
    target_valid_arrays: list[np.ndarray] = []
    with prepared_video_resource(path, num_frames, args.video_input_mode) as resource:
        for prompt_index, prompt in enumerate(prompts):
            candidate_results: list[tuple[np.ndarray, np.ndarray, dict[str, Any]]] = []
            min_area_ratio = (
                args.min_area_ratio
                if prompt.min_area_ratio is None
                else prompt.min_area_ratio
            )
            max_area_ratio = (
                args.max_area_ratio
                if prompt.max_area_ratio is None
                else prompt.max_area_ratio
            )
            required_valid_fraction = (
                0.85
                if prompt.min_valid_fraction is None
                else prompt.min_valid_fraction
            )
            for candidate in prompt.candidates:
                prompt_outputs, selected_object_count, seed_frame, seed_attempts = run_prompt_on_video(
                    predictor,
                    resource,
                    candidate,
                    args.confidence_threshold,
                    min_area_ratio,
                    max_area_ratio,
                    min_instances=prompt.min_instances,
                    required_valid_fraction=required_valid_fraction,
                    frame_count=num_frames,
                    reference_mask=getattr(args, "reference_mask", None),
                    bounding_boxes_by_frame=bounding_boxes_by_frame,
                    merge_seed_attempts=prompt.merge_seed_attempts,
                )
                prompt_masks = np.zeros_like(masks)
                prompt_confidence = np.zeros_like(confidence)
                for frame_index, (mask, score) in prompt_outputs.items():
                    if frame_index < 0 or frame_index >= num_frames:
                        continue
                    prompt_masks[frame_index] = resize_mask(mask, args.width, args.height)
                    prompt_confidence[frame_index] = score
                prompt_area_ratio = prompt_masks.reshape(num_frames, -1).mean(axis=1)
                prompt_valid = (
                    (prompt_confidence >= args.confidence_threshold)
                    & (prompt_area_ratio >= min_area_ratio)
                    & (prompt_area_ratio <= max_area_ratio)
                )
                if selected_object_count < prompt.min_instances:
                    prompt_valid[:] = False
                valid_confidence = prompt_confidence[prompt_valid]
                valid_area_ratio = prompt_area_ratio[prompt_valid]
                candidate_stats = {
                    "text": candidate.text,
                    "selection": candidate.selection,
                    "seed_frame": seed_frame,
                    "selected_object_count": selected_object_count,
                    "detected_frame_fraction": float((prompt_confidence > 0).mean()),
                    "valid_frame_fraction": float(prompt_valid.mean()),
                    "confidence_median_valid": (
                        float(np.median(valid_confidence)) if valid_confidence.size else 0.0
                    ),
                    "area_ratio_median_valid": (
                        float(np.median(valid_area_ratio)) if valid_area_ratio.size else 0.0
                    ),
                    "seed_attempts": seed_attempts,
                }

                prompt_masks[~prompt_valid] = False
                prompt_confidence[~prompt_valid] = 0.0
                candidate_results.append(
                    (prompt_masks, prompt_confidence, candidate_stats)
                )
                if (
                    selected_object_count >= prompt.min_instances
                    and candidate_stats["valid_frame_fraction"] >= required_valid_fraction
                ):
                    break
            qualified_indices = [
                index
                for index, (_, _, stats) in enumerate(candidate_results)
                if stats["selected_object_count"] >= prompt.min_instances
                and stats["valid_frame_fraction"] >= required_valid_fraction
            ]
            chosen_index = (
                qualified_indices[0]
                if qualified_indices
                else max(
                    range(len(candidate_results)),
                    key=lambda index: (
                        candidate_results[index][2]["selected_object_count"]
                        >= prompt.min_instances,
                        candidate_results[index][2]["valid_frame_fraction"],
                        candidate_results[index][2]["confidence_median_valid"],
                    ),
                )
            )
            target_masks, target_confidence, chosen_stats = candidate_results[chosen_index]
            candidate_stats_values = []
            for index, (_, _, value) in enumerate(candidate_results):
                candidate_stats_values.append({**value, "selected": index == chosen_index})
            prompt_stats.append(
                {
                    "prompt_index": prompt_index,
                    "target": prompt.target,
                    "text": chosen_stats["text"],
                    "selection": chosen_stats["selection"],
                    "min_instances": prompt.min_instances,
                    "min_valid_fraction": prompt.min_valid_fraction,
                    "alias_required_valid_fraction": required_valid_fraction,
                    "min_area_ratio": min_area_ratio,
                    "max_area_ratio": max_area_ratio,
                    "merge_seed_attempts": prompt.merge_seed_attempts,
                    "selected_object_count": chosen_stats["selected_object_count"],
                    "detected_frame_fraction": chosen_stats["detected_frame_fraction"],
                    "valid_frame_fraction": chosen_stats["valid_frame_fraction"],
                    "confidence_median_valid": chosen_stats["confidence_median_valid"],
                    "area_ratio_median_valid": chosen_stats["area_ratio_median_valid"],
                    "candidates": candidate_stats_values,
                }
            )
            target_valid_arrays.append(target_confidence > 0)
            masks |= target_masks
            confidence = np.maximum(confidence, target_confidence)
    all_targets_valid = np.logical_and.reduce(target_valid_arrays)
    area_ratio = masks.reshape(num_frames, -1).mean(axis=1).astype(np.float32)
    valid = (
        all_targets_valid
        &
        (confidence >= args.confidence_threshold)
        & (area_ratio >= args.min_area_ratio)
        & (area_ratio <= args.max_area_ratio)
    )
    masks[~valid] = False
    confidence[~valid] = 0.0
    return masks, valid, confidence, prompt_stats


def build_predictor(args: argparse.Namespace) -> Any:
    sam3_repo = args.sam3_repo.resolve()
    if str(sam3_repo) not in sys.path:
        sys.path.insert(0, str(sam3_repo))
    try:
        from sam3.model_builder import build_sam3_predictor
    except ImportError as exc:
        raise RuntimeError(
            "SAM 3 is not importable. Run scripts/mask/setup_sam3_env.sh in a separate environment."
        ) from exc
    kwargs: dict[str, Any] = {
        "version": args.sam_version,
        "compile": args.compile,
        "use_fa3": args.use_fa3,
        "async_loading_frames": True,
    }
    if args.checkpoint is not None:
        if not args.checkpoint.is_file():
            raise FileNotFoundError(f"SAM 3 checkpoint does not exist: {args.checkpoint}")
        kwargs["checkpoint_path"] = str(args.checkpoint)
    try:
        return build_sam3_predictor(**kwargs)
    except Exception as exc:
        if type(exc).__name__ == "GatedRepoError":
            raise RuntimeError(
                f"Hugging Face access is not approved for facebook/{args.sam_version}. "
                "Request access with the active `hf auth whoami` account, or pass an "
                "approved local checkpoint with --checkpoint."
            ) from exc
        raise RuntimeError(
            "Failed to build SAM 3. Confirm the separate SAM 3 environment and Hugging Face "
            "access to facebook/sam3 or facebook/sam3.1."
        ) from exc


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--prompt-map",
        type=Path,
        default=repo_root / "configs" / "mask" / "libero_sam3_prompts.json",
    )
    parser.add_argument(
        "--sam3-repo",
        type=Path,
        default=repo_root.parent / "third_party" / "sam3",
    )
    parser.add_argument("--sam-version", choices=("sam3", "sam3.1"), default="sam3.1")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--checkpoint-source",
        help="Provenance label stored in the manifest, for example modelscope:facebook/sam3@master.",
    )
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--observation-offsets", type=int, nargs="+", default=[0, 16])
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--min-area-ratio", type=float, default=0.0002)
    parser.add_argument("--max-area-ratio", type=float, default=0.5)
    parser.add_argument(
        "--video-input-mode",
        choices=("auto", "direct", "ffmpeg-frames"),
        default="auto",
        help="Auto converts AV1 MP4 files to temporary lossless PNG frames for SAM 3.",
    )
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument(
        "--task",
        action="append",
        dest="tasks",
        help="Process only this exact task name. Repeat the option for multiple tasks.",
    )
    parser.add_argument(
        "--one-episode-per-task",
        action="store_true",
        help="Process the first episode for each task as a quality-control pilot.",
    )
    parser.add_argument(
        "--episode-list",
        type=Path,
        help="JSONL selector with `suite` and `episode_index`; intersects with --task.",
    )
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--use-fa3", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.data_root = args.data_root.resolve()
    args.output_dir = args.output_dir.resolve()
    args.prompt_map = args.prompt_map.resolve()
    if args.episode_list is not None:
        args.episode_list = args.episode_list.resolve()
    if args.checkpoint is not None:
        args.checkpoint = args.checkpoint.resolve()
    episodes, roots = build_episode_index(args.data_root)
    prompt_map = load_prompt_map(args.prompt_map, episodes)
    episode_keys = load_episode_keys(args.episode_list) if args.episode_list is not None else None
    selected_episodes = select_episodes(
        episodes,
        args.tasks,
        args.one_episode_per_task,
        episode_keys=episode_keys,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )
    missing_videos = [
        str(video_path(args.data_root, episode, camera_key))
        for episode in episodes
        for camera_key in CAMERA_KEYS
        if not video_path(args.data_root, episode, camera_key).exists()
    ]
    if missing_videos:
        raise FileNotFoundError(f"Missing {len(missing_videos)} videos; first: {missing_videos[0]}")
    summary = {
        "num_frames": episodes[-1].global_end,
        "num_episodes": len(episodes),
        "num_tasks": len(prompt_map),
        "num_cameras": len(CAMERA_KEYS),
        "packed_mask_gib": (
            episodes[-1].global_end
            * len(CAMERA_KEYS)
            * args.height
            * ((args.width + 7) // 8)
            / (1024**3)
        ),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.metadata_only:
        return

    manifest = create_manifest(args, episodes, roots)
    predictor = build_predictor(args)
    arrays = initialize_store(args.output_dir, manifest, episodes, args.overwrite)
    prompt_stats_path = args.output_dir / manifest["files"]["prompt_stats"]
    if prompt_stats_path.exists():
        with prompt_stats_path.open("r", encoding="utf-8") as f:
            prompt_stats_store = json.load(f)
    else:
        prompt_stats_store = {}
    processed_episodes = 0
    for episode in selected_episodes:
        start, end = episode.global_start, episode.global_end
        for camera_index, camera_key in enumerate(CAMERA_KEYS):
            if bool(np.asarray(arrays["processed"][start:end, camera_index]).all()):
                continue
            path = video_path(args.data_root, episode, camera_key)
            prompts = prompts_for_camera(prompt_map, episode.task, camera_index)
            print(
                f"Annotating {episode.suite} episode={episode.episode_index} "
                f"camera={camera_key} prompts={prompts}",
                flush=True,
            )
            masks, valid, confidence, camera_prompt_stats = annotate_video(
                predictor,
                path,
                prompts,
                episode.length,
                args,
            )
            arrays["masks"][start:end, camera_index] = np.packbits(
                masks,
                axis=-1,
                bitorder="big",
            )
            arrays["valid"][start:end, camera_index] = valid
            arrays["confidence"][start:end, camera_index] = confidence.astype(np.float16)
            arrays["area_ratio"][start:end, camera_index] = masks.reshape(episode.length, -1).mean(
                axis=1
            ).astype(np.float16)
            for name, array in arrays.items():
                if name != "processed":
                    array.flush()
            stats_key = f"{episode.suite}|{episode.episode_index}|{camera_index}"
            prompt_stats_store[stats_key] = {
                "suite": episode.suite,
                "episode_index": episode.episode_index,
                "task": episode.task,
                "camera_index": camera_index,
                "camera_key": camera_key,
                "prompts": camera_prompt_stats,
            }
            write_json_atomic(prompt_stats_path, prompt_stats_store)
            arrays["processed"][start:end, camera_index] = True
            arrays["processed"].flush()
        processed_episodes += 1
        if args.max_episodes is not None and processed_episodes >= args.max_episodes:
            break

    complete = bool(np.asarray(arrays["processed"]).all())
    manifest_path = args.output_dir / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as f:
        final_manifest = json.load(f)
    final_manifest["status"] = "complete" if complete else "incomplete"
    final_manifest["processed_fraction"] = float(np.asarray(arrays["processed"]).mean())
    final_manifest["valid_fraction"] = float(
        np.asarray(arrays["valid"])[np.asarray(arrays["processed"])].mean()
    )
    selected_episode_cameras = [
        (episode, camera_index)
        for episode in selected_episodes
        for camera_index in range(len(CAMERA_KEYS))
    ]
    selected_complete = all(
        bool(
            np.asarray(
                arrays["processed"][episode.global_start : episode.global_end, camera_index]
            ).all()
        )
        for episode, camera_index in selected_episode_cameras
    )
    final_manifest["selection_status"] = "complete" if selected_complete else "incomplete"
    final_manifest["selected_episode_count"] = len(selected_episodes)
    final_manifest["selected_episode_camera_count"] = len(selected_episode_cameras)
    write_json_atomic(manifest_path, final_manifest)
    selection_marker = args.output_dir / "selection_complete.json"
    if selected_complete:
        write_json_atomic(
            selection_marker,
            {
                "status": "complete",
                "selected_episode_count": len(selected_episodes),
                "selected_episode_camera_count": len(selected_episode_cameras),
            },
        )
    elif selection_marker.exists():
        selection_marker.unlink()
    print(json.dumps({"status": final_manifest["status"], "output_dir": str(args.output_dir)}, indent=2))


if __name__ == "__main__":
    main()
