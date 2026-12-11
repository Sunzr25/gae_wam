"""Reproducible sampling strategies for manual mask review."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable

import numpy as np

from .store import MaskStore


@dataclass(frozen=True)
class SamplingFilters:
    suites: tuple[str, ...] = ()
    tasks: tuple[str, ...] = ()
    cameras: tuple[str, ...] = ()
    validity: str = "all"  
    min_confidence: float | None = None
    max_confidence: float | None = None
    min_area_ratio: float | None = None
    max_area_ratio: float | None = None
    episode_positions: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _episode_allowed(store: MaskStore, filters: SamplingFilters) -> np.ndarray:
    allowed = np.ones(len(store.episodes), dtype=np.bool_)
    suites = set(filters.suites)
    tasks = set(filters.tasks)
    positions = set(filters.episode_positions)
    for episode in store.episodes:
        if suites and episode.suite not in suites:
            allowed[episode.position] = False
        if tasks and episode.task not in tasks:
            allowed[episode.position] = False
        if positions and episode.position not in positions:
            allowed[episode.position] = False
    return allowed


def _camera_indices(store: MaskStore, filters: SamplingFilters) -> tuple[int, ...]:
    if not filters.cameras:
        return tuple(range(len(store.camera_keys)))
    return tuple(sorted({store.camera_index(value) for value in filters.cameras}))


def candidate_pairs(store: MaskStore, filters: SamplingFilters) -> np.ndarray:
    """Return eligible ``(global_frame, camera_index)`` pairs."""

    episode_allowed = _episode_allowed(store, filters)
    camera_indices = _camera_indices(store, filters)
    chunks: list[np.ndarray] = []
    for start, end in store.iter_chunks():
        keep = np.asarray(store.arrays["processed"][start:end], dtype=np.bool_).copy()
        camera_keep = np.zeros(keep.shape[1], dtype=np.bool_)
        camera_keep[list(camera_indices)] = True
        keep &= camera_keep[None, :]
        if not episode_allowed.all():
            globals_ = np.arange(start, end, dtype=np.int64)
            positions = np.searchsorted(store.episode_ends, globals_, side="right")
            keep &= episode_allowed[positions, None]
        valid = np.asarray(store.arrays["valid"][start:end], dtype=np.bool_)
        if filters.validity == "valid":
            keep &= valid
        elif filters.validity == "invalid":
            keep &= ~valid
        elif filters.validity != "all":
            raise ValueError(f"Unknown validity filter: {filters.validity}")
        confidence = store.arrays["confidence"][start:end]
        area = store.arrays["area_ratio"][start:end]
        if filters.min_confidence is not None:
            keep &= confidence >= filters.min_confidence
        if filters.max_confidence is not None:
            keep &= confidence <= filters.max_confidence
        if filters.min_area_ratio is not None:
            keep &= area >= filters.min_area_ratio
        if filters.max_area_ratio is not None:
            keep &= area <= filters.max_area_ratio
        pairs = np.argwhere(keep)
        if pairs.size:
            pairs[:, 0] += start
            chunks.append(pairs.astype(np.int64, copy=False))
    if not chunks:
        return np.empty((0, 2), dtype=np.int64)
    return np.concatenate(chunks, axis=0)


def _remove_excluded(
    candidates: np.ndarray, excluded: set[tuple[int, int]]
) -> np.ndarray:
    if not excluded or not len(candidates):
        return candidates
    keep = np.fromiter(
        ((int(row[0]), int(row[1])) not in excluded for row in candidates),
        dtype=np.bool_,
        count=len(candidates),
    )
    return candidates[keep]


def _period(episode_start: int, episode_end: int, global_frame: int) -> str:
    relative = (global_frame - episode_start) / max(episode_end - episode_start, 1)
    if relative < 1 / 3:
        return "early"
    if relative < 2 / 3:
        return "middle"
    return "late"


def _records(
    store: MaskStore,
    selected: Iterable[np.ndarray],
    reasons: dict[tuple[int, int], list[str]] | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    reasons = reasons or {}
    for order, pair in enumerate(selected):
        global_frame, camera_index = int(pair[0]), int(pair[1])
        item = store.sample_metadata(global_frame, camera_index)
        episode = store.episodes[item["episode_position"]]
        item["sample_order"] = order
        item["time_segment"] = _period(
            episode.global_start, episode.global_end, global_frame
        )
        item["sampling_reasons"] = reasons.get((global_frame, camera_index), [])
        records.append(item)
    return records


def sample_random(
    store: MaskStore,
    count: int,
    seed: int,
    filters: SamplingFilters,
    excluded: set[tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:
    candidates = _remove_excluded(candidate_pairs(store, filters), excluded or set())
    if not len(candidates):
        return []
    rng = np.random.default_rng(seed)
    count = min(max(int(count), 0), len(candidates))
    selected = candidates[rng.choice(len(candidates), size=count, replace=False)]
    return _records(store, selected)


def sample_task_balanced(
    store: MaskStore,
    count: int,
    seed: int,
    filters: SamplingFilters,
    excluded: set[tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:
    """Cover task x camera x early/middle/late strata before repeat sampling."""

    candidates = _remove_excluded(candidate_pairs(store, filters), excluded or set())
    if not len(candidates):
        return []
    rng = np.random.default_rng(seed)
    strata: dict[tuple[str, int, str], list[int]] = {}
    for index, (global_frame, camera_index) in enumerate(candidates):
        location = store.locate(int(global_frame))
        segment = _period(
            location.episode.global_start,
            location.episode.global_end,
            int(global_frame),
        )
        strata.setdefault(
            (location.episode.task, int(camera_index), segment), []
        ).append(index)
    keys = sorted(strata)
    rng.shuffle(keys)
    selected_indices: list[int] = []
    used: set[int] = set()


    for key in keys:
        choices = strata[key]
        chosen = int(choices[int(rng.integers(len(choices)))])
        selected_indices.append(chosen)
        used.add(chosen)
        if len(selected_indices) >= count:
            break
    if len(selected_indices) < count:
        remaining = np.asarray(
            [value for value in range(len(candidates)) if value not in used],
            dtype=np.int64,
        )
        extra_count = min(count - len(selected_indices), len(remaining))
        if extra_count:
            selected_indices.extend(
                int(value)
                for value in rng.choice(remaining, size=extra_count, replace=False)
            )
    return _records(store, candidates[np.asarray(selected_indices, dtype=np.int64)])


def _low_quality_episode_cameras(store: MaskStore) -> set[tuple[int, int]]:
    threshold = 0.85
    result: set[tuple[int, int]] = set()
    lookup = {(ep.suite, ep.episode_index): ep.position for ep in store.episodes}
    for value in store.prompt_stats.values():
        if not isinstance(value, dict):
            continue
        position = lookup.get((value.get("suite"), int(value.get("episode_index", -1))))
        camera = int(value.get("camera_index", -1))
        if position is None or not 0 <= camera < len(store.camera_keys):
            continue
        for prompt in value.get("prompts", []):
            required = prompt.get("min_valid_fraction")
            required = threshold if required is None else float(required)
            if float(prompt.get("valid_frame_fraction", 0.0)) < required or int(
                prompt.get("selected_object_count", 0)
            ) < int(prompt.get("min_instances", 1)):
                result.add((position, camera))
                break
    return result


def sample_failure_driven(
    store: MaskStore,
    count: int,
    seed: int,
    filters: SamplingFilters,
    excluded: set[tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:
    candidates = _remove_excluded(candidate_pairs(store, filters), excluded or set())
    if not len(candidates):
        return []
    low_prompt = _low_quality_episode_cameras(store)
    offsets = tuple(int(v) for v in store.manifest.get("observation_offsets", [0, 16]))
    confidence_threshold = float(store.manifest.get("confidence_threshold", 0.5))
    min_area = float(store.manifest.get("min_area_ratio", 0.0002))
    max_area = float(store.manifest.get("max_area_ratio", 0.5))
    scores = np.zeros(len(candidates), dtype=np.float64)
    reason_map: dict[tuple[int, int], list[str]] = {}
    for index, (global_value, camera_value) in enumerate(candidates):
        global_frame, camera = int(global_value), int(camera_value)
        location = store.locate(global_frame)
        key = (global_frame, camera)
        reasons: list[str] = []
        if not bool(store.arrays["valid"][global_frame, camera]):
            scores[index] += 8
            reasons.append("invalid")
        confidence = float(store.arrays["confidence"][global_frame, camera])
        if confidence < confidence_threshold:
            scores[index] += 5 + (confidence_threshold - confidence)
            reasons.append("low_confidence")
        area = float(store.arrays["area_ratio"][global_frame, camera])
        if area < min_area or area > max_area:
            scores[index] += 5
            reasons.append("area_anomaly")
        if (location.episode.position, camera) in low_prompt:
            scores[index] += 4
            reasons.append("low_quality_prompt")
        targets = [
            min(
                max(global_frame + offset, location.episode.global_start),
                location.episode.global_end - 1,
            )
            for offset in offsets
        ]
        endpoint_ok = all(
            bool(np.asarray(store.arrays["valid"][target]).any())
            and bool(np.asarray(store.arrays["processed"][target]).all())
            for target in targets
        )
        if not endpoint_ok:
            scores[index] += 6
            reasons.append("endpoint_failure")
        if reasons:
            reason_map[key] = reasons
    rng = np.random.default_rng(seed)

    ranking = np.argsort(-(scores + rng.random(len(scores)) * 0.01), kind="stable")
    selected = candidates[ranking[: min(max(int(count), 0), len(candidates))]]
    return _records(store, selected, reason_map)


def create_sample_manifest(
    store: MaskStore,
    strategy: str,
    count: int,
    seed: int,
    filters: SamplingFilters,
    excluded: set[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    functions = {
        "random": sample_random,
        "task-balanced": sample_task_balanced,
        "failure-driven": sample_failure_driven,
    }
    if strategy not in functions:
        raise ValueError(f"Unknown sampling strategy: {strategy}")
    samples = functions[strategy](store, count, seed, filters, excluded)
    return {
        "schema_version": 1,
        "strategy": strategy,
        "seed": int(seed),
        "requested_count": int(count),
        "actual_count": len(samples),
        "filters": filters.to_dict(),
        "store": str(store.root),
        "store_status": store.status,
        "manifest_sha": store.manifest_sha,
        "prompt_map_sha": store.prompt_map_sha,
        "checkpoint_sha": store.checkpoint_sha,
        "mask_version_hash": store.mask_version_hash,
        "samples": samples,
    }
