#!/usr/bin/env python3
"""Generate target-only SAM3 mask sidecars for Astribot real-robot LeRobot-v2 data."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Sequence
import warnings

import numpy as np
from PIL import Image

from scripts.mask.generate_libero_sam3_masks import (
    PromptCandidate,
    PromptSpec,
    annotate_video,
    build_predictor,
    sha256_file,
)
from scripts.mask.generate_robotwin2_sam3_masks import (
    _finalize_status,
    _manifest_lock,
    _write_json_atomic,
)


FORMAT_NAME = "packed_frames_subset_v1"
GENERATION_VERSION = "astribot_real_sam3_expanded_roles_v6"
CAMERA_KEYS = (
    "images_dict.head.rgb",
    "images_dict.left.rgb",
    "images_dict.right.rgb",
)
CAMERA_NAMES = ("head", "left_wrist", "right_wrist")
NO_TARGET_TASKS = {"back home", "go back home", "return home"}


EXTRA_ROLES = {
    "unpack_parcel": {
        "target": ("cardboard_package_and_lid", "max_area", ("brown cardboard packaging box", "cardboard box with its lid", "open cardboard box")),
        "tool": ("knife_only", "max_area", ("green handled knife", "utility knife", "knife")),
        "contents": ("wrapped_contents_only", "max_area", ("plastic wrapped item inside the box", "plastic wrapped rectangular item")),
    },
    "pen_cap": {
        "target": ("all_pen_caps_excluding_pen_bodies", "all", ("marker pen caps", "small plastic pen caps", "pen caps")),
        "pen_body": ("all_pen_bodies_excluding_loose_caps", "all", ("marker pens", "colored marker pens", "pens")),
    },
    "fold_towel": {"target": ("towel_only", "max_area", ("towel", "cloth towel", "fabric towel"))},
    "penholder": {"target": ("all_task_pens_and_brushes_excluding_holder", "all", ("pens and brushes", "marker pens and paint brushes", "pens"))},
    "pack_gift": {
        "target": ("gift_item_only_excluding_box", "max_motion", ("small plush toy", "stuffed animal toy", "gift toy")),
        "container": ("gift_box_and_lid_only", "max_area", ("gift box", "cardboard gift box")),
    },
}


@dataclass(frozen=True)
class AstribotEpisode:
    global_episode: int
    root_index: int
    local_episode: int
    task: str
    length: int
    global_start: int
    global_end: int
    episode_chunk: int


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def discover_dataset_roots(source_root: Path) -> list[Path]:
    """Return sorted LeRobot roots below ``source_root`` (or itself)."""

    source_root = source_root.resolve()
    if (source_root / "meta" / "info.json").is_file():
        return [source_root]
    roots = sorted(
        {path.parent.parent.resolve() for path in source_root.glob("**/meta/info.json")},
        key=str,
    )
    if not roots:
        raise FileNotFoundError(f"No LeRobot meta/info.json found below {source_root}.")
    return roots


def _single_task(record: dict[str, Any], *, root: Path) -> str:
    values = record.get("tasks", [])
    if not isinstance(values, list) or len(values) != 1:
        raise ValueError(
            f"Episode {record.get('episode_index')} in {root} must have one task, got {values!r}."
        )
    task = str(values[0]).strip()
    if not task:
        raise ValueError(f"Episode {record.get('episode_index')} in {root} has an empty task.")
    return task


def build_collection_index(
    dataset_roots: Sequence[Path],
) -> tuple[list[AstribotEpisode], list[dict[str, Any]]]:
    episodes: list[AstribotEpisode] = []
    roots: list[dict[str, Any]] = []
    frame_cursor = 0
    episode_cursor = 0
    for root_index, raw_root in enumerate(dataset_roots):
        root = raw_root.resolve()
        info_path = root / "meta" / "info.json"
        episodes_path = root / "meta" / "episodes.jsonl"
        if not info_path.is_file() or not episodes_path.is_file():
            raise FileNotFoundError(f"Incomplete LeRobot-v2 root: {root}.")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if str(info.get("codebase_version")) != "v2.0":
            raise ValueError(f"Expected LeRobot v2.0 at {root}, got {info.get('codebase_version')!r}.")
        missing_cameras = [key for key in CAMERA_KEYS if key not in info.get("features", {})]
        if missing_cameras:
            raise ValueError(f"Missing cameras {missing_cameras} in {root}.")
        records = _read_jsonl(episodes_path)
        indices = [int(record["episode_index"]) for record in records]
        if indices != list(range(len(records))):
            raise ValueError(f"Episode indices must be contiguous and zero based in {root}.")
        root_start = frame_cursor
        chunks_size = int(info.get("chunks_size", 1000))
        for record in records:
            length = int(record["length"])
            if length <= 0:
                raise ValueError(f"Non-positive episode length in {root}: {record!r}.")
            local_episode = int(record["episode_index"])
            episodes.append(
                AstribotEpisode(
                    global_episode=episode_cursor,
                    root_index=root_index,
                    local_episode=local_episode,
                    task=_single_task(record, root=root),
                    length=length,
                    global_start=frame_cursor,
                    global_end=frame_cursor + length,


                    episode_chunk=local_episode // chunks_size,
                )
            )
            frame_cursor += length
            episode_cursor += 1
        declared_episodes = int(info["total_episodes"])
        declared_frames = int(info["total_frames"])
        if len(records) != declared_episodes or frame_cursor - root_start != declared_frames:
            raise ValueError(
                f"Metadata totals disagree in {root}: episodes={len(records)}/{declared_episodes}, "
                f"frames={frame_cursor - root_start}/{declared_frames}."
            )
        roots.append(
            {
                "root_index": root_index,
                "path": str(root),
                "name": root.name,
                "num_episodes": declared_episodes,
                "num_frames": declared_frames,
                "global_episode_start": episode_cursor - declared_episodes,
                "global_episode_end": episode_cursor,
                "global_frame_start": root_start,
                "global_frame_end": frame_cursor,
                "fps": int(info["fps"]),
                "data_path": str(info["data_path"]),
                "video_path": str(info["video_path"]),
                "camera_shapes": {
                    name: list(info["features"][key]["shape"])
                    for name, key in zip(CAMERA_NAMES, CAMERA_KEYS, strict=True)
                },
            }
        )
    if not episodes:
        raise ValueError("No episodes found.")
    if len({root["fps"] for root in roots}) != 1:
        raise ValueError("All Astribot roots in one store must have the same FPS.")
    return episodes, roots


def extract_manipulated_object(task: str, profile: str) -> str | None:
    """Extract a visually grounded target noun phrase from an instruction."""

    normalized = re.sub(r"\s+", " ", task.strip().lower()).rstrip(" .")
    if normalized in NO_TARGET_TASKS:
        return None
    if profile in EXTRA_ROLES:
        return EXTRA_ROLES[profile]["target"][0]
    if profile == "basketball" or "basketball" in normalized:
        return "toy basketball"
    if profile == "test_tubes" or "test tube" in normalized:
        return "test tubes"

    arm_prefix = r"(?:the\s+(?:left|right)\s+arm\s+)?"
    patterns = (
        rf"^{arm_prefix}(?:pick up|grasp|grab)\s+(?:the\s+)?(.+?)$",
        rf"^{arm_prefix}(?:put|place|insert)\s+(?:the\s+)?(.+?)\s+"
        r"(?:in|into|inside|on|onto|to)\s+(?:the\s+)?.+$",
        rf"^{arm_prefix}(?:move|transfer)\s+(?:the\s+)?(.+?)\s+"
        r"(?:from|into|inside|onto|to)\s+(?:the\s+)?.+$",
    )
    for pattern in patterns:
        match = re.match(pattern, normalized)
        if match:
            value = match.group(1).strip(" ,")
            return value or None


    return normalized


def select_episodes(
    episodes: Sequence[AstribotEpisode],
    *,
    profile: str,
    one_episode_per_task: bool,
    one_episode_per_root: bool,
    local_episode_indices: Sequence[int] | None,
    root_count: int,
    max_episodes: int | None,
) -> np.ndarray:
    if one_episode_per_task and one_episode_per_root:
        raise ValueError("Choose only one of --one-episode-per-task and --one-episode-per-root.")
    values = [
        episode
        for episode in episodes
        if extract_manipulated_object(episode.task, profile) is not None
    ]
    if local_episode_indices is not None:
        if root_count != 1:
            raise ValueError("--episode-index requires exactly one dataset root.")
        allowed = {int(value) for value in local_episode_indices}
        values = [episode for episode in values if episode.local_episode in allowed]
        missing = allowed.difference({episode.local_episode for episode in values})
        if missing:
            raise ValueError(f"Unknown or targetless local episode indices: {sorted(missing)}.")
    if one_episode_per_task:
        seen: set[str] = set()
        selected = []
        for episode in values:
            key = episode.task.strip().lower()
            if key in seen:
                continue
            seen.add(key)
            selected.append(episode)
        values = selected
    if one_episode_per_root:
        seen_roots: set[int] = set()
        selected = []
        for episode in values:
            if episode.root_index in seen_roots:
                continue
            seen_roots.add(episode.root_index)
            selected.append(episode)
        values = selected
    if max_episodes is not None:
        if max_episodes <= 0:
            raise ValueError("--max-episodes must be positive.")
        values = values[:max_episodes]
    if not values:
        raise ValueError("Episode selection is empty.")
    return np.asarray([episode.global_episode for episode in values], dtype=np.int64)


def _source_frame_mapping(
    episodes: Sequence[AstribotEpisode], selected: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    stored_starts = np.zeros(len(selected), dtype=np.int64)
    chunks: list[np.ndarray] = []
    cursor = 0
    for position, episode_index in enumerate(selected):
        episode = episodes[int(episode_index)]
        stored_starts[position] = cursor
        chunks.append(
            np.arange(episode.global_start, episode.global_end, dtype=np.int64)
        )
        cursor += episode.length
    return np.concatenate(chunks), stored_starts


def _generation_signature(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def initialize_store(
    *,
    output_dir: Path,
    dataset_roots: Sequence[Path],
    episodes: Sequence[AstribotEpisode],
    roots: Sequence[dict[str, Any]],
    selected: np.ndarray,
    profile: str,
    height: int,
    width: int,
    observation_offsets: Sequence[int],
    generation_config: dict[str, Any],
    overwrite: bool,
) -> dict[str, Any]:
    source_indices, stored_starts = _source_frame_mapping(episodes, selected)
    starts = np.asarray([episode.global_start for episode in episodes], dtype=np.int64)
    ends = np.asarray([episode.global_end for episode in episodes], dtype=np.int64)
    coverage = np.zeros(len(episodes), dtype=np.bool_)
    coverage[selected] = True
    signature = _generation_signature(generation_config)
    manifest = {
        "format": FORMAT_NAME,
        "status": "incomplete",
        "platform": "astribot_s1_real",
        "profile": profile,
        "source": "lerobot_v2_rgb_sam3_training_sidecar",
        "target_policy": generation_config.get("target_policy") or {
            "pnp": "manipulated_object_only",
            "basketball": "toy_basketball_only_excluding_hoop",
            "test_tubes": "all_task_test_tubes_excluding_rack_and_robot",
        }[profile],
        "dataset_roots": [str(path.resolve()) for path in dataset_roots],
        "roots": list(roots),
        "num_frames": int(ends[-1]),
        "num_stored_frames": int(len(source_indices)),
        "num_episodes": len(episodes),
        "num_stored_episodes": int(len(selected)),
        "num_cameras": len(CAMERA_NAMES),
        "camera_names": list(CAMERA_NAMES),
        "height": int(height),
        "width": int(width),
        "observation_offsets": [int(value) for value in observation_offsets],
        "generation_version": GENERATION_VERSION,
        "generation_config": generation_config,
        "generation_signature": signature,
        "files": {
            "masks": "masks.npy",
            "valid": "valid.npy",
            "confidence": "confidence.npy",
            "area_ratio": "area_ratio.npy",
            "source_frame_indices": "source_frame_indices.npy",
            "episode_starts": "episode_starts.npy",
            "episode_ends": "episode_ends.npy",
            "episode_coverage": "episode_coverage.npy",
            "selected_episode_indices": "selected_episode_indices.npy",
            "selected_stored_starts": "selected_stored_starts.npy",
            "processed": "processed.npy",
            "episodes": "episodes.jsonl",
        },
        "coverage": {
            "mode": "explicit_episode_subset",
            "selected_episodes": int(len(selected)),
            "total_episodes": len(episodes),
            "fraction": float(len(selected) / len(episodes)),
        },
    }
    with _manifest_lock(output_dir):
        manifest_path = output_dir / "manifest.json"
        if manifest_path.exists() and not overwrite:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing.get("generation_signature") != signature:
                raise ValueError(
                    f"Existing store has a different generation signature: {manifest_path}."
                )
            existing_selected = np.load(
                output_dir / existing["files"]["selected_episode_indices"],
                allow_pickle=False,
            )
            if not np.array_equal(existing_selected, selected):
                raise ValueError("Existing store covers a different episode subset.")
            return existing
        if output_dir.exists():
            if not overwrite:
                raise FileExistsError(output_dir)
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True)
        (output_dir / "prompt_stats").mkdir()
        packed_width = (width + 7) // 8
        specifications = {
            "masks": (np.uint8, (len(source_indices), len(CAMERA_NAMES), height, packed_width)),
            "valid": (np.bool_, (len(source_indices), len(CAMERA_NAMES))),
            "confidence": (np.float16, (len(source_indices), len(CAMERA_NAMES))),
            "area_ratio": (np.float16, (len(source_indices), len(CAMERA_NAMES))),
            "processed": (np.bool_, (len(selected), len(CAMERA_NAMES))),
        }
        for name, (dtype, shape) in specifications.items():
            array = np.lib.format.open_memmap(
                output_dir / f"{name}.npy", mode="w+", dtype=dtype, shape=shape
            )
            array[:] = 0
            array.flush()
            del array
        np.save(output_dir / "source_frame_indices.npy", source_indices)
        np.save(output_dir / "episode_starts.npy", starts)
        np.save(output_dir / "episode_ends.npy", ends)
        np.save(output_dir / "episode_coverage.npy", coverage)
        np.save(output_dir / "selected_episode_indices.npy", selected)
        np.save(output_dir / "selected_stored_starts.npy", stored_starts)
        episode_text = "".join(
            json.dumps(asdict(episode), sort_keys=True) + "\n" for episode in episodes
        )
        (output_dir / "episodes.jsonl").write_text(episode_text, encoding="utf-8")
        _write_json_atomic(manifest_path, manifest)
    return manifest


def _open_arrays(output_dir: Path, manifest: dict[str, Any]) -> dict[str, np.ndarray]:
    return {
        name: np.load(output_dir / manifest["files"][name], mmap_mode="r+")
        for name in ("masks", "valid", "confidence", "area_ratio", "processed")
    }


def _format_source_path(
    root: Path,
    template: str,
    episode: AstribotEpisode,
    *,
    video_key: str | None = None,
) -> Path:
    values: dict[str, Any] = {
        "episode_chunk": episode.episode_chunk,
        "episode_index": episode.local_episode,
    }
    if video_key is not None:
        values["video_key"] = video_key
    path = root / template.format(**values)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def write_episode_frames(video_path: Path, target_length: int, frame_dir: Path) -> None:
    try:
        import av
    except ImportError as error:
        raise RuntimeError("PyAV is required for Astribot video decoding.") from error

    frame_dir.mkdir(parents=True, exist_ok=True)
    decoded = 0
    with av.open(str(video_path)) as container:
        for frame in container.decode(video=0):
            if decoded >= target_length:
                raise ValueError(
                    f"Video has more than metadata length {target_length}: {video_path}."
                )
            Image.fromarray(frame.to_ndarray(format="rgb24"), mode="RGB").save(
                frame_dir / f"{decoded:06d}.jpg", format="JPEG", quality=95
            )
            decoded += 1
    if decoded != target_length:
        raise ValueError(
            f"Decoded {decoded} frames instead of {target_length}: {video_path}."
        )


def _stack_bbox_column(parquet_path: Path) -> np.ndarray | None:
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError("pyarrow is required to read PnP detector boxes.") from error
    schema_names = pq.read_schema(parquet_path).names
    if "bboxes" not in schema_names:
        return None
    values = pq.read_table(parquet_path, columns=["bboxes"])["bboxes"].to_pylist()
    boxes = np.asarray(values, dtype=np.float32)
    if boxes.ndim != 2 or boxes.shape[1] % 5:
        raise ValueError(f"Expected flattened [class,x1,y1,x2,y2] boxes in {parquet_path}.")
    return boxes.reshape(boxes.shape[0], -1, 5)


def infer_active_arm(
    *,
    root: Path,
    root_info: dict[str, Any],
    episode: AstribotEpisode,
) -> tuple[str | None, dict[str, Any]]:
    """Infer the acting arm from explicit language or per-arm gripper motion."""

    normalized_task = episode.task.lower()
    language_arms = [arm for arm in ("left", "right") if f"{arm} arm" in normalized_task]
    if len(language_arms) == 1:
        return language_arms[0], {
            "accepted": True,
            "source": "instruction",
            "active_arm": language_arms[0],
        }
    parquet_path = _format_source_path(root, str(root_info["data_path"]), episode)
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError("pyarrow is required to infer the active Astribot arm.") from error
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    schema_names = set(pq.read_schema(parquet_path).names)
    column = next(
        (
            name
            for name in (
                "joints_dict.joints_position_state",
                "joints_dict.joints_position_command",
                "cartesian_so3_dict.cartesian_pose_state",
            )
            if name in schema_names
        ),
        None,
    )
    if column is None:
        return None, {"accepted": False, "reason": "gripper_state_column_missing"}
    names = info.get("features", {}).get(column, {}).get("names")
    if not isinstance(names, list):
        return None, {"accepted": False, "reason": "gripper_feature_names_missing"}
    indices = {}
    for arm in ("left", "right"):
        candidates = [index for index, name in enumerate(names) if f"{arm}_gripper" in str(name)]
        if len(candidates) != 1:
            return None, {
                "accepted": False,
                "reason": f"{arm}_gripper_index_ambiguous",
                "matches": candidates,
            }
        indices[arm] = candidates[0]
    values = np.asarray(
        pq.read_table(parquet_path, columns=[column])[column].to_pylist(),
        dtype=np.float32,
    )
    scores = {
        arm: float(
            np.percentile(values[:, index], 95) - np.percentile(values[:, index], 5)
        )
        for arm, index in indices.items()
    }
    ranked = sorted(scores, key=scores.__getitem__, reverse=True)
    best, other = ranked
    dominance = float(scores[best] / max(scores[other], 1e-6))
    accepted = scores[best] >= 1e-3 and dominance >= 3.0
    return (best if accepted else None), {
        "accepted": accepted,
        "source": column,
        "active_arm": best if accepted else None,
        "motion_scores": scores,
        "dominance": dominance,
        "reason": "accepted" if accepted else "weak_or_ambiguous_gripper_motion",
    }


def select_moving_bbox_track(
    boxes: np.ndarray,
    *,
    image_width: int,
    image_height: int,
    min_coverage: float = 0.65,
    min_motion_score: float = 0.035,
    min_dominance: float = 1.7,
) -> tuple[dict[int, tuple[float, float, float, float]] | None, dict[str, Any]]:
    """Select the object whose pairwise scene geometry changes most."""

    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.ndim != 3 or boxes.shape[2] != 5:
        raise ValueError(f"boxes must be [frames,slots,5], got {boxes.shape}.")
    frame_count, slot_count, _ = boxes.shape
    valid = (
        (boxes[:, :, 0] >= 0)
        & (boxes[:, :, 3] > boxes[:, :, 1])
        & (boxes[:, :, 4] > boxes[:, :, 2])
    )
    centers = (boxes[:, :, 1:3] + boxes[:, :, 3:5]) * 0.5
    centers /= np.asarray([image_width, image_height], dtype=np.float32)
    centers[~valid] = np.nan
    pairwise = np.linalg.norm(
        centers[:, :, None, :] - centers[:, None, :, :], axis=-1
    )
    baseline_frames = max(3, min(frame_count, int(math.ceil(frame_count * 0.1))))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        baseline = np.nanmedian(pairwise[:baseline_frames], axis=0)
    changes = np.abs(pairwise - baseline[None])
    scored: list[dict[str, Any]] = []
    image_area = float(image_width * image_height)
    for slot in range(slot_count):
        slot_valid = valid[:, slot]
        coverage = float(slot_valid.mean())
        if coverage < min_coverage:
            continue
        class_values = boxes[slot_valid, slot, 0].astype(np.int64)
        classes, counts = np.unique(class_values, return_counts=True)
        class_position = int(np.argmax(counts))
        class_consistency = float(counts[class_position] / len(class_values))
        if class_consistency < 0.8:
            continue
        per_frame_change = np.full(frame_count, np.nan, dtype=np.float32)
        for frame_index in np.flatnonzero(slot_valid):
            peers = changes[frame_index, slot]
            peer_valid = np.isfinite(peers)
            peer_valid[slot] = False
            if int(peer_valid.sum()) >= 2:
                per_frame_change[frame_index] = float(np.median(peers[peer_valid]))
        finite = per_frame_change[np.isfinite(per_frame_change)]
        if finite.size < max(3, int(frame_count * min_coverage * 0.5)):
            continue
        areas = (
            (boxes[slot_valid, slot, 3] - boxes[slot_valid, slot, 1])
            * (boxes[slot_valid, slot, 4] - boxes[slot_valid, slot, 2])
            / image_area
        )
        median_area = float(np.median(areas))
        if not 1e-5 <= median_area <= 0.2:
            continue
        score = float(np.percentile(finite, 95) - np.percentile(finite, 10))
        scored.append(
            {
                "slot": slot,
                "class_id": int(classes[class_position]),
                "class_consistency": class_consistency,
                "coverage": coverage,
                "motion_score": score,
                "median_area_ratio": median_area,
            }
        )
    scored.sort(key=lambda value: value["motion_score"], reverse=True)
    if not scored:
        return None, {"accepted": False, "reason": "no_eligible_tracks", "tracks": []}
    best = scored[0]
    runner_up = scored[1]["motion_score"] if len(scored) > 1 else 0.0
    dominance = float(best["motion_score"] / max(runner_up, 1e-8))
    accepted = best["motion_score"] >= min_motion_score and dominance >= min_dominance
    stats = {
        "accepted": accepted,
        "reason": "accepted" if accepted else "weak_or_ambiguous_motion",
        "dominance": dominance,
        "selected": best,
        "tracks": scored,
    }
    if not accepted:
        return None, stats

    slot = int(best["slot"])
    normalized: dict[int, tuple[float, float, float, float]] = {}
    for frame_index in np.flatnonzero(valid[:, slot]):
        _, x0, y0, x1, y1 = boxes[frame_index, slot]
        box_width = x1 - x0
        box_height = y1 - y0


        x0 -= box_width * 0.08
        y0 -= box_height * 0.08
        x1 += box_width * 0.08
        y1 += box_height * 0.08
        x0 = float(np.clip(x0 / image_width, 0.0, 1.0))
        y0 = float(np.clip(y0 / image_height, 0.0, 1.0))
        x1 = float(np.clip(x1 / image_width, x0 + 1e-6, 1.0))
        y1 = float(np.clip(y1 / image_height, y0 + 1e-6, 1.0))
        normalized[int(frame_index)] = (x0, y0, x1 - x0, y1 - y0)
    return normalized, stats


def prompt_specs(
    *, profile: str, task: str, camera_name: str, use_box_prior: bool, target_role: str = "target"
) -> list[PromptSpec]:
    target = extract_manipulated_object(task, profile)
    if target is None:
        raise ValueError(f"Task has no mask target: {task!r}.")
    seed_fractions = (0.0, 0.2, 0.4, 0.6, 0.8)
    if profile in EXTRA_ROLES:
        target_name, selection, aliases = EXTRA_ROLES[profile][target_role]
        return [PromptSpec(
            target=target_name,
            candidates=tuple(PromptCandidate(value, selection, (0.4, 0.7, 0.0)) for value in aliases),
            min_instances=1, min_valid_fraction=0.55,
            min_area_ratio=0.00003,
            max_area_ratio=0.55 if camera_name == "head" else 0.7,
        )]
    if profile == "pnp":
        aliases = [target]
        if not target.startswith("the "):
            aliases.append(f"the {target}")
        aliases.append(task.strip())
        selection = "max_reference_overlap" if use_box_prior else "max_motion"


        pnp_seed_fractions = (
            seed_fractions
            if use_box_prior
            else (0.4, 0.5, 0.3, 0.6, 0.2, 0.8, 0.0)
        )
        return [
            PromptSpec(
                target="manipulated_object",
                candidates=tuple(
                    PromptCandidate(
                        text=value,
                        selection=selection,
                        seed_fractions=pnp_seed_fractions,
                    )
                    for value in dict.fromkeys(aliases)
                ),
                min_instances=1,
                min_valid_fraction=0.72,
                min_area_ratio=0.00003 if camera_name == "head" else 0.00008,
                max_area_ratio=0.22 if camera_name == "head" else 0.55,
            )
        ]
    if profile == "basketball":
        aliases = (
            "small orange toy basketball",
            "orange striped toy ball",
            "toy basketball",
        )
        return [
            PromptSpec(
                target="toy_basketball",
                candidates=tuple(
                    PromptCandidate(value, "max_motion", seed_fractions)
                    for value in aliases
                ),
                min_instances=1,
                min_valid_fraction=0.72,
                min_area_ratio=0.00003 if camera_name == "head" else 0.00008,
                max_area_ratio=0.2 if camera_name == "head" else 0.55,
            )
        ]
    if profile == "test_tubes":
        aliases = (
            "all transparent test tubes with turquoise caps",
            "all clear plastic tubes with blue caps",
            "test tubes",
        )
        return [
            PromptSpec(
                target="all_task_test_tubes",
                candidates=tuple(
                    PromptCandidate(value, "all", seed_fractions)
                    for value in aliases
                ),


                min_instances=1,
                min_valid_fraction=0.62,
                min_area_ratio=0.00008,
                max_area_ratio=0.3 if camera_name == "head" else 0.6,
                merge_seed_attempts=True,
            )
        ]
    raise ValueError(f"Unsupported profile: {profile!r}.")


def temporal_windows(frame_count: int, size: int, overlap: int) -> list[tuple[int, int]]:
    if frame_count <= 0:
        raise ValueError("frame_count must be positive.")
    if size <= 0 or frame_count <= size:
        return [(0, frame_count)]
    if overlap < 0 or overlap >= size:
        raise ValueError("window overlap must satisfy 0 <= overlap < window size.")
    window_count = int(math.ceil((frame_count - overlap) / (size - overlap)))
    starts = np.rint(np.linspace(0, frame_count - size, window_count)).astype(np.int64)
    windows = [(int(start), int(start) + size) for start in starts]
    if windows[0][0] != 0 or windows[-1][1] != frame_count:
        raise AssertionError("Temporal windows do not cover both episode endpoints.")
    return windows


def tube_seed_frame_indices(
    frame_count: int,
    *,
    window_size: int,
    window_overlap: int,
    seed_fractions: Sequence[float] = (0.0, 0.2, 0.4, 0.6, 0.8),
) -> list[int]:
    indices: set[int] = set()
    for start, end in temporal_windows(frame_count, window_size, window_overlap):
        length = end - start
        indices.update(
            start + int(round(fraction * max(length - 1, 0)))
            for fraction in seed_fractions
        )
    return sorted(indices)


def detect_tube_box_prompts(
    frame_dir: Path,
    frame_indices: Sequence[int],
    *,
    min_instances: int = 3,
    max_instances: int = 6,
) -> tuple[dict[int, tuple[float, float, float, float]], dict[str, Any]]:
    """Locate turquoise caps and return one box enclosing the full tube group."""

    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("OpenCV is required for test-tube cap proposals.") from error

    prompts: dict[int, tuple[float, float, float, float]] = {}
    records = []
    for frame_index in frame_indices:
        image_path = frame_dir / f"{frame_index:06d}.jpg"
        with Image.open(image_path) as image:
            rgb = np.asarray(image.convert("RGB"))
        height, width = rgb.shape[:2]
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        color_mask = cv2.inRange(
            hsv,
            np.asarray([82, 65, 90], dtype=np.uint8),
            np.asarray([112, 255, 255], dtype=np.uint8),
        )
        blurred = cv2.GaussianBlur(color_mask, (9, 9), 2.0)
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.0,
            minDist=max(8.0, height * 0.024),
            param1=50.0,
            param2=14.0,
            minRadius=max(4, int(round(height * 0.012))),
            maxRadius=max(12, int(round(height * 0.09))),
        )
        candidates: list[tuple[float, float, float, float]] = []
        if circles is not None:
            for cx, cy, radius in np.asarray(circles[0], dtype=np.float32):
                yy, xx = np.ogrid[:height, :width]
                disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= max(radius * 0.85, 1.0) ** 2
                color_fraction = float((color_mask[disk] > 0).mean()) if bool(disk.any()) else 0.0
                if color_fraction < 0.22:
                    continue
                candidates.append((color_fraction, float(cx), float(cy), float(radius)))
        candidates.sort(key=lambda value: value[0] * value[3] ** 2, reverse=True)
        kept: list[tuple[float, float, float, float]] = []
        for candidate in candidates:
            _, cx, cy, radius = candidate
            if any(
                math.hypot(cx - previous[1], cy - previous[2])
                < 1.1 * max(radius, previous[3])
                for previous in kept
            ):
                continue
            kept.append(candidate)
            if len(kept) >= max_instances:
                break
        component_boxes = []
        for _, cx, cy, radius in sorted(kept, key=lambda value: (value[2], value[1])):


            x0 = max(0.0, cx - 1.45 * radius)
            y0 = max(0.0, cy - 1.35 * radius)
            x1 = min(float(width), cx + 1.45 * radius)
            y1 = min(float(height), cy + 4.2 * radius)
            component_boxes.append(
                (x0 / width, y0 / height, (x1 - x0) / width, (y1 - y0) / height)
            )
        accepted = min_instances <= len(component_boxes) <= max_instances
        group_box = None
        if accepted:
            x0 = min(box[0] for box in component_boxes)
            y0 = min(box[1] for box in component_boxes)
            x1 = max(box[0] + box[2] for box in component_boxes)
            y1 = max(box[1] + box[3] for box in component_boxes)
            group_box = (x0, y0, x1 - x0, y1 - y0)
            prompts[int(frame_index)] = group_box
        records.append(
            {
                "frame": int(frame_index),
                "accepted": accepted,
                "circle_count": len(kept),
                "component_box_count": len(component_boxes),
                "prompt_box_count": int(accepted),
                "group_box": group_box,
            }
        )
    return prompts, {
        "requested_seed_frames": len(frame_indices),
        "accepted_seed_frames": len(prompts),
        "accepted_fraction": float(len(prompts) / max(len(frame_indices), 1)),
        "records": records,
    }


def _window_priority(length: int, overlap: int, *, first: bool, last: bool) -> np.ndarray:
    priority = np.ones(length, dtype=np.float32)
    ramp_size = min(overlap, length)
    if not first and ramp_size:
        priority[:ramp_size] = np.linspace(0.05, 1.0, ramp_size, dtype=np.float32)
    if not last and ramp_size:
        priority[-ramp_size:] = np.minimum(
            priority[-ramp_size:],
            np.linspace(1.0, 0.05, ramp_size, dtype=np.float32),
        )
    return priority


def annotate_windowed(
    predictor: Any,
    frame_dir: Path,
    prompts: list[PromptSpec],
    frame_count: int,
    args: argparse.Namespace,
    *,
    bounding_boxes_by_frame: dict[int, Any] | None,
    window_size: int,
    window_overlap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    windows = temporal_windows(frame_count, window_size, window_overlap)
    if len(windows) == 1:
        masks, valid, confidence, stats = annotate_video(
            predictor,
            frame_dir,
            prompts,
            frame_count,
            args,
            bounding_boxes_by_frame=bounding_boxes_by_frame,
        )
        return masks, valid, confidence, stats, {
            "window_count": 1,
            "windows": [[0, frame_count]],
            "overlap_iou_median": None,
            "overlap_iou_min": None,
        }

    masks = np.zeros((frame_count, args.height, args.width), dtype=np.bool_)
    valid = np.zeros(frame_count, dtype=np.bool_)
    confidence = np.zeros(frame_count, dtype=np.float32)
    winning_priority = np.full(frame_count, -1.0, dtype=np.float32)
    all_stats: list[dict[str, Any]] = []
    overlap_ious: list[float] = []
    for window_index, (start, end) in enumerate(windows):
        with tempfile.TemporaryDirectory(prefix="astribot_sam3_window_") as temporary:
            local_dir = Path(temporary)
            for local_index, source_index in enumerate(range(start, end)):
                source = frame_dir / f"{source_index:06d}.jpg"
                destination = local_dir / f"{local_index:06d}.jpg"
                try:
                    destination.symlink_to(source)
                except OSError:
                    shutil.copy2(source, destination)
            local_boxes = None
            if bounding_boxes_by_frame is not None:
                local_boxes = {
                    frame_index - start: value
                    for frame_index, value in bounding_boxes_by_frame.items()
                    if start <= frame_index < end
                }
            current_masks, current_valid, current_confidence, current_stats = annotate_video(
                predictor,
                local_dir,
                prompts,
                end - start,
                args,
                bounding_boxes_by_frame=local_boxes,
            )
        existing_slice = valid[start:end].copy()
        both = existing_slice & current_valid
        for local_index in np.flatnonzero(both):
            previous = masks[start + local_index]
            current = current_masks[local_index]
            union = int(np.logical_or(previous, current).sum())
            if union:
                overlap_ious.append(float(np.logical_and(previous, current).sum() / union))
        priority = _window_priority(
            end - start,
            window_overlap,
            first=window_index == 0,
            last=window_index == len(windows) - 1,
        )
        replace = current_valid & (priority > winning_priority[start:end])
        destination_indices = np.arange(start, end, dtype=np.int64)[replace]
        masks[destination_indices] = current_masks[replace]
        valid[destination_indices] = True
        confidence[destination_indices] = current_confidence[replace]
        winning_priority[destination_indices] = priority[replace]
        all_stats.append(
            {
                "window_index": window_index,
                "start": start,
                "end": end,
                "valid_fraction": float(current_valid.mean()),
                "prompt_stats": current_stats,
            }
        )
    return masks, valid, confidence, all_stats, {
        "window_count": len(windows),
        "windows": [[start, end] for start, end in windows],
        "overlap_iou_median": (
            float(np.median(overlap_ious)) if overlap_ious else None
        ),
        "overlap_iou_min": float(np.min(overlap_ious)) if overlap_ious else None,
        "overlap_valid_frame_count": len(overlap_ious),
    }


def _pnp_box_priors(
    *,
    root: Path,
    root_info: dict[str, Any],
    episode: AstribotEpisode,
) -> tuple[dict[int, tuple[float, float, float, float]] | None, dict[str, Any]]:
    parquet_path = _format_source_path(
        root, str(root_info["data_path"]), episode
    )
    boxes = _stack_bbox_column(parquet_path)
    if boxes is None:
        return None, {"accepted": False, "reason": "bbox_column_missing"}
    if len(boxes) != episode.length:
        raise ValueError(
            f"BBox/frame mismatch for {parquet_path}: {len(boxes)} != {episode.length}."
        )
    head_shape = root_info["camera_shapes"]["head"]
    return select_moving_bbox_track(
        boxes,
        image_width=int(head_shape[2]),
        image_height=int(head_shape[1]),
    )


def generate(args: argparse.Namespace) -> dict[str, Any]:
    if args.profile in EXTRA_ROLES:
        if args.target_role not in EXTRA_ROLES[args.profile]:
            raise ValueError(f'Unknown role {args.target_role!r} for {args.profile}.')
    elif args.target_role != 'target':
        raise ValueError(f'{args.profile} only supports the target role.')
    explicit_roots = [path.resolve() for path in args.dataset_roots or []]
    discovered = (
        discover_dataset_roots(args.source_root)
        if args.source_root is not None
        else []
    )
    dataset_roots = list(dict.fromkeys(explicit_roots + discovered))
    if not dataset_roots:
        raise ValueError("Pass --dataset-root and/or --source-root.")
    episodes, roots = build_collection_index(dataset_roots)
    selected = select_episodes(
        episodes,
        profile=args.profile,
        one_episode_per_task=args.one_episode_per_task,
        one_episode_per_root=args.one_episode_per_root,
        local_episode_indices=args.episode_indices,
        root_count=len(dataset_roots),
        max_episodes=args.max_episodes,
    )
    selection_manifest = getattr(args, 'selection_manifest', None)
    if selection_manifest is not None:
        records = _read_jsonl(selection_manifest)
        if any(row['profile'] != args.profile for row in records):
            raise ValueError('Selection manifest profile does not match --profile.')
        wanted = {(str(Path(row['root']).resolve()), int(row['episode_index'])) for row in records}
        if len(wanted) != len(records) or not wanted:
            raise ValueError('Selection manifest must contain unique, nonempty episodes.')
        lookup = {(str(dataset_roots[ep.root_index]), ep.local_episode): ep.global_episode for ep in episodes}
        missing = wanted.difference(lookup)
        if missing:
            raise ValueError(f'Selection roots/episodes missing from source: {sorted(missing)[:5]}')
        requested = {lookup[key] for key in wanted}
        if not requested.issubset(set(selected.tolist())):
            raise ValueError('Selection conflicts with targetless episodes or other subset options.')
        selected = np.asarray(sorted(requested), dtype=np.int64)
    checkpoint_hash = sha256_file(args.checkpoint) if args.checkpoint is not None else None
    effective_window_size = args.window_size
    if effective_window_size is None:
        effective_window_size = 160 if args.profile == "test_tubes" else (240 if args.profile in EXTRA_ROLES else 0)
    generation_config = {
        "version": GENERATION_VERSION,
        "profile": args.profile,
        "target_role": args.target_role,
        "target_policy": EXTRA_ROLES[args.profile][args.target_role][0] if args.profile in EXTRA_ROLES else None,
        "checkpoint": str(args.checkpoint) if args.checkpoint is not None else None,
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_source": args.checkpoint_source,
        "sam_version": args.sam_version,
        "height": args.height,
        "width": args.width,
        "observation_offsets": args.observation_offsets,
        "confidence_threshold": args.confidence_threshold,
        "min_area_ratio": args.min_area_ratio,
        "max_area_ratio": args.max_area_ratio,
        "window_size": effective_window_size,
        "window_overlap": args.window_overlap,
        "pnp_box_priors": not args.disable_pnp_box_priors,
        "dataset_roots": [str(path) for path in dataset_roots],
        "selected_episode_indices_sha256": hashlib.sha256(selected.tobytes()).hexdigest(),
    }
    manifest = initialize_store(
        output_dir=args.output_dir,
        dataset_roots=dataset_roots,
        episodes=episodes,
        roots=roots,
        selected=selected,
        profile=args.profile,
        height=args.height,
        width=args.width,
        observation_offsets=args.observation_offsets,
        generation_config=generation_config,
        overwrite=args.overwrite,
    )
    if args.initialize_only:
        return manifest
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Require num_shards > 0 and 0 <= shard_index < num_shards.")

    predictor = build_predictor(args)
    arrays = _open_arrays(args.output_dir, manifest)
    selected_starts = np.load(
        args.output_dir / manifest["files"]["selected_stored_starts"],
        allow_pickle=False,
    )
    stats_path = args.output_dir / "prompt_stats" / f"shard-{args.shard_index:03d}.jsonl"
    processed_count = 0
    with stats_path.open("a", encoding="utf-8") as stats_output:
        for selected_position, episode_value in enumerate(selected):
            episode = episodes[int(episode_value)]
            if selected_position % args.num_shards != args.shard_index:
                continue
            root = dataset_roots[episode.root_index]
            root_info = roots[episode.root_index]
            box_priors = None
            box_stats: dict[str, Any] = {"accepted": False, "reason": "not_applicable"}
            active_arm = None
            active_arm_stats: dict[str, Any] = {
                "accepted": False,
                "reason": "not_applicable",
            }
            if args.profile == "pnp" and not args.disable_pnp_box_priors:
                box_priors, box_stats = _pnp_box_priors(
                    root=root, root_info=root_info, episode=episode
                )
            if args.profile == "pnp":
                active_arm, active_arm_stats = infer_active_arm(
                    root=root, root_info=root_info, episode=episode
                )
            stored_start = int(selected_starts[selected_position])
            stored_end = stored_start + episode.length
            for camera_index, (camera_name, video_key) in enumerate(
                zip(CAMERA_NAMES, CAMERA_KEYS, strict=True)
            ):
                if bool(arrays["processed"][selected_position, camera_index]):
                    continue
                video_path = _format_source_path(
                    root,
                    str(root_info["video_path"]),
                    episode,
                    video_key=video_key,
                )
                camera_boxes = box_priors if camera_name == "head" else None
                prompts = prompt_specs(
                    profile=args.profile,
                    task=episode.task,
                    camera_name=camera_name,
                    use_box_prior=camera_boxes is not None,
                    target_role=args.target_role,
                )
                intentional_invalid = bool(
                    args.profile == "pnp"
                    and active_arm is not None
                    and camera_name in {"left_wrist", "right_wrist"}
                    and not camera_name.startswith(active_arm)
                )
                tube_prior_stats = None
                if intentional_invalid:
                    masks = np.zeros(
                        (episode.length, args.height, args.width), dtype=np.bool_
                    )
                    valid = np.zeros(episode.length, dtype=np.bool_)
                    confidence = np.zeros(episode.length, dtype=np.float32)
                    prompt_stats = []
                    window_stats = {
                        "window_count": 0,
                        "windows": [],
                        "overlap_iou_median": None,
                        "overlap_iou_min": None,
                        "skipped_reason": "confident_non_acting_wrist",
                    }
                else:
                    with tempfile.TemporaryDirectory(prefix="astribot_sam3_frames_") as temporary:
                        frame_dir = Path(temporary)
                        write_episode_frames(video_path, episode.length, frame_dir)
                        effective_boxes = camera_boxes
                        if args.profile == "test_tubes":
                            effective_boxes, tube_prior_stats = detect_tube_box_prompts(
                                frame_dir,
                                tube_seed_frame_indices(
                                    episode.length,
                                    window_size=effective_window_size,
                                    window_overlap=args.window_overlap,
                                ),
                                min_instances=3 if camera_name == "head" else 1,
                            )
                        masks, valid, confidence, prompt_stats, window_stats = annotate_windowed(
                            predictor,
                            frame_dir,
                            prompts,
                            episode.length,
                            args,
                            bounding_boxes_by_frame=effective_boxes,
                            window_size=effective_window_size,
                            window_overlap=args.window_overlap,
                        )
                area_ratio = masks.reshape(episode.length, -1).mean(axis=1)
                arrays["masks"][stored_start:stored_end, camera_index] = np.packbits(
                    masks, axis=-1, bitorder="big"
                )
                arrays["valid"][stored_start:stored_end, camera_index] = valid
                arrays["confidence"][stored_start:stored_end, camera_index] = confidence.astype(
                    np.float16
                )
                arrays["area_ratio"][stored_start:stored_end, camera_index] = area_ratio.astype(
                    np.float16
                )
                for name in ("masks", "valid", "confidence", "area_ratio"):
                    arrays[name].flush()
                arrays["processed"][selected_position, camera_index] = True
                arrays["processed"].flush()
                record = {
                    "global_episode": episode.global_episode,
                    "task_index": episode.global_episode,
                    "root_index": episode.root_index,
                    "root": str(root),
                    "local_episode": episode.local_episode,
                    "task": episode.task,
                    "profile": args.profile,
                    "camera": camera_name,
                    "video": str(video_path),
                    "frame_count": episode.length,
                    "valid_fraction": float(valid.mean()),
                    "confidence_median_valid": (
                        float(np.median(confidence[valid])) if bool(valid.any()) else 0.0
                    ),
                    "area_ratio_median_valid": (
                        float(np.median(area_ratio[valid])) if bool(valid.any()) else 0.0
                    ),
                    "pnp_bbox_prior": (
                        box_stats
                        if args.profile == "pnp" and camera_name == "head"
                        else None
                    ),
                    "active_arm": active_arm_stats,
                    "intentional_invalid": intentional_invalid,
                    "test_tube_geometric_prior": tube_prior_stats,
                    "windowing": window_stats,
                    "prompt_stats": prompt_stats,
                }
                stats_output.write(json.dumps(record) + "\n")
                stats_output.flush()
                print(
                    f"[astribot-mask] shard={args.shard_index}/{args.num_shards} "
                    f"profile={args.profile} root={root.name} episode={episode.local_episode} "
                    f"camera={camera_name} valid={valid.mean():.3f}",
                    flush=True,
                )
            processed_count += 1
    return _finalize_status(args.output_dir)


def _parser() -> argparse.ArgumentParser:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("pnp", "basketball", "test_tubes", *EXTRA_ROLES), required=True)
    parser.add_argument("--target-role", default="target", help="Separate role store for multi-object tasks; never union roles.")
    parser.add_argument("--dataset-root", type=Path, action="append", dest="dataset_roots")
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episode-index", type=int, action="append", dest="episode_indices")
    parser.add_argument("--one-episode-per-task", action="store_true")
    parser.add_argument("--one-episode-per-root", action="store_true")
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--selection-manifest", type=Path, help="Explicit root/episode JSONL; restricts masks to the selected dataset.")
    parser.add_argument("--height", type=int, default=144)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--observation-offsets", type=int, nargs="+", default=[0, 16])
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--min-area-ratio", type=float, default=0.00003)
    parser.add_argument("--max-area-ratio", type=float, default=0.6)
    parser.add_argument("--window-size", type=int)
    parser.add_argument("--window-overlap", type=int, default=48)
    parser.add_argument("--disable-pnp-box-priors", action="store_true")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--initialize-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--sam3-repo", type=Path, default=repo_root.parent / "third_party" / "sam3"
    )
    parser.add_argument("--sam-version", choices=("sam3", "sam3.1"), default="sam3")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-source")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--use-fa3", action="store_true")
    parser.add_argument(
        "--video-input-mode",
        choices=("direct",),
        default="direct",
        help="Astribot episodes are decoded to exact frame directories before SAM3.",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    args.output_dir = args.output_dir.resolve()
    if args.source_root is not None:
        args.source_root = args.source_root.resolve()
    args.sam3_repo = args.sam3_repo.resolve()
    if args.checkpoint is not None:
        args.checkpoint = args.checkpoint.resolve()
    manifest = generate(args)
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "status": manifest["status"],
                "profile": args.profile,
                "processed_fraction": manifest.get("processed_episode_camera_fraction", 0.0),
                "valid_fraction": manifest.get("valid_fraction", 0.0),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
