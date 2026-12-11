#!/usr/bin/env python3
"""Fail closed on the RoboTwin GeoProof mask/K/T subset contract."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from scripts.mask.audit_robotwin2_mask_store import audit as audit_mask_store


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _array(root: Path, manifest: dict[str, Any], key: str) -> np.ndarray:
    relative = manifest.get("files", {}).get(key)
    if not isinstance(relative, str):
        raise ValueError(f"Manifest is missing files.{key}: {root}")
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"files.{key} escapes sidecar root: {path}") from error
    return np.load(path, mmap_mode="r", allow_pickle=False)


def _expected_episodes(protocol: dict[str, Any]) -> np.ndarray:
    dataset = protocol["dataset"]
    period = int(dataset["task_stride"])
    count = int(dataset["episodes_per_task"])
    task_indices = [int(value) for value in dataset["task_indices"]]
    return np.asarray(
        [
            task_index * period + local_episode
            for task_index in task_indices
            for local_episode in range(count)
        ],
        dtype=np.int64,
    )


def _teacher_quality(
    *,
    protocol: dict[str, Any],
    mask_root: Path,
    mask_manifest: dict[str, Any],
    geometry_root: Path,
    geometry_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Measure the actual sparse visual-hull teacher before any training."""

    import torch

    from gae_wam.models.backbones.visual_hull_alignment import (
        MaskVisualHullTeacher,
    )

    quality_gate = protocol["geometry_teacher"]["quality_gate"]
    sample_frames = int(quality_gate["sample_frames"])
    seed = int(quality_gate["seed"])
    if sample_frames < 1:
        raise ValueError("geometry_teacher.quality_gate.sample_frames must be positive.")

    packed_masks = _array(mask_root, mask_manifest, "masks")
    mask_valid = _array(mask_root, mask_manifest, "valid")
    mask_confidence = _array(mask_root, mask_manifest, "confidence")
    source_indices = _array(mask_root, mask_manifest, "source_frame_indices")
    episode_ends = _array(geometry_root, geometry_manifest, "episode_ends")
    intrinsics = _array(geometry_root, geometry_manifest, "intrinsics")
    world_to_camera = _array(geometry_root, geometry_manifest, "world_to_camera")
    view_valid = _array(geometry_root, geometry_manifest, "view_valid")
    if len(source_indices) != len(packed_masks):
        raise ValueError("Mask source indices do not align with packed mask rows.")

    source_episodes = np.searchsorted(
        np.asarray(episode_ends), np.asarray(source_indices), side="right"
    )
    task_stride = int(protocol["dataset"]["task_stride"])
    source_tasks = source_episodes // task_stride
    task_indices = [int(value) for value in protocol["dataset"]["task_indices"]]
    rng = np.random.default_rng(seed)
    base_quota, remainder = divmod(sample_frames, len(task_indices))
    sampled_positions: list[np.ndarray] = []
    for position, task_index in enumerate(task_indices):
        candidates = np.flatnonzero(source_tasks == task_index)
        if len(candidates) == 0:
            raise ValueError(f"Mask store has no frames for task index {task_index}.")
        quota = base_quota + int(position < remainder)
        count = min(quota, len(candidates))
        sampled_positions.append(
            np.sort(rng.choice(candidates, size=count, replace=False)).astype(np.int64)
        )
    selected_positions = np.sort(np.concatenate(sampled_positions))
    selected_sources = np.asarray(source_indices[selected_positions], dtype=np.int64)
    selected_tasks = np.asarray(source_tasks[selected_positions], dtype=np.int64)

    width = int(mask_manifest["width"])
    masks = np.unpackbits(
        np.asarray(packed_masks[selected_positions]),
        axis=-1,
        count=width,
        bitorder="big",
    )
    image_sizes = torch.as_tensor(
        geometry_manifest["image_sizes_hw"], dtype=torch.int64
    )
    teacher = MaskVisualHullTeacher()
    point_counts: list[np.ndarray] = []
    point_confidences: list[np.ndarray] = []
    batch_size = 64
    for start in range(0, len(selected_positions), batch_size):
        stop = min(start + batch_size, len(selected_positions))
        sources = selected_sources[start:stop]
        batch = stop - start
        output = teacher(
            target_masks=torch.from_numpy(masks[start:stop].copy()).float().unsqueeze(2),
            mask_validity=torch.from_numpy(
                np.asarray(mask_valid[selected_positions[start:stop]]).copy()
            ).bool(),
            mask_confidence=torch.from_numpy(
                np.asarray(mask_confidence[selected_positions[start:stop]]).copy()
            ).float(),
            intrinsics=torch.from_numpy(np.asarray(intrinsics[sources]).copy()).float(),
            world_to_camera=torch.from_numpy(
                np.asarray(world_to_camera[sources]).copy()
            ).float(),
            image_sizes=image_sizes.unsqueeze(0).expand(batch, -1, -1),
            view_validity=torch.from_numpy(
                np.asarray(view_valid[sources]).copy()
            ).bool(),
        )
        counts = output.point_validity.sum(dim=1).cpu().numpy().astype(np.int64)
        confidence_sum = output.point_confidence.sum(dim=1).cpu().numpy()
        point_counts.append(counts)
        point_confidences.append(confidence_sum)
    counts = np.concatenate(point_counts)
    confidence_sums = np.concatenate(point_confidences)

    def summarize(selector: np.ndarray) -> dict[str, Any]:
        local_counts = counts[selector]
        local_confidence = confidence_sums[selector]
        valid_rows = local_counts >= teacher.min_points_per_row
        point_total = int(local_counts.sum())
        return {
            "sampled_frames": int(selector.sum()),
            "row_valid_fraction": float(valid_rows.mean()),
            "mean_points_per_row": float(local_counts.mean()),
            "mean_points_per_valid_row": (
                float(local_counts[valid_rows].mean()) if bool(valid_rows.any()) else 0.0
            ),
            "mean_point_confidence": (
                float(local_confidence.sum() / point_total) if point_total else 0.0
            ),
        }

    overall = summarize(np.ones(len(counts), dtype=np.bool_))
    overall["balanced_task_sampling"] = True
    overall["num_points"] = teacher.num_points
    overall["min_points_per_row"] = teacher.min_points_per_row
    overall["tasks"] = {
        protocol["dataset"]["task_names"][position]: summarize(
            selected_tasks == task_index
        )
        for position, task_index in enumerate(task_indices)
    }
    return overall


def audit(protocol_path: Path, mask_root: Path, geometry_root: Path) -> dict[str, Any]:
    protocol = _read_json(protocol_path)
    if protocol.get("format") not in {
        "robotwin_geoproof_fourway_v1",
        "robotwin_geoeffect_scaleup_sidecars_v1",
        "robotwin_geoeffect_scaleup_sidecars_resolved_v2",
    }:
        raise ValueError("Unexpected GeoProof protocol format.")
    expected = _expected_episodes(protocol)

    mask_manifest = _read_json(mask_root / "manifest.json")
    if mask_manifest.get("status") != "complete":
        raise ValueError("Native mask store is not complete.")
    if mask_manifest.get("source") != "robotwin_simulator_native_target_actor_segmentation":
        raise ValueError("GeoProof requires simulator-native target-only masks.")
    if mask_manifest.get("target_policy") != protocol["dataset"]["target_policy"]:
        raise ValueError("Native mask target policy differs from preregistration.")
    selected = _array(mask_root, mask_manifest, "selected_episode_indices")
    if not np.array_equal(selected, expected):
        raise ValueError(
            f"Mask selection mismatch: expected {len(expected)}, got {len(selected)}."
        )
    mask_report = audit_mask_store(mask_root)
    if mask_report["processed_fraction"] != 1.0:
        raise ValueError("Native mask store is only partially processed.")
    if float(mask_report["frame_fraction_at_least_two_views"]) <= 0.0:
        raise ValueError("Native mask store has no two-view eligible frames.")

    geometry_manifest = _read_json(geometry_root / "manifest.json")
    required_values = {
        "format": "target_geometry_v1",
        "status": "complete",
        "coordinate_convention": "opencv_x_right_y_down_z_forward",
        "extrinsic_convention": "world_to_camera",
        "num_cameras": 3,
        "contains_sensor_depth": False,
    }
    for key, expected_value in required_values.items():
        if geometry_manifest.get(key) != expected_value:
            raise ValueError(
                f"Geometry contract mismatch for {key}: "
                f"{geometry_manifest.get(key)!r} != {expected_value!r}."
            )
    if geometry_manifest.get("selected_task_indices") != protocol["dataset"]["task_indices"]:
        raise ValueError("Geometry task indices differ from preregistration.")
    coverage = _array(geometry_root, geometry_manifest, "episode_geometry_valid")
    covered = np.flatnonzero(np.asarray(coverage))
    if not np.array_equal(covered, expected):
        raise ValueError(
            f"Geometry coverage mismatch: expected {len(expected)}, got {len(covered)}."
        )
    starts = _array(geometry_root, geometry_manifest, "episode_starts")
    ends = _array(geometry_root, geometry_manifest, "episode_ends")
    frame_indices = np.concatenate(
        [np.arange(starts[index], ends[index], dtype=np.int64) for index in expected]
    )
    view_valid = _array(geometry_root, geometry_manifest, "view_valid")
    required_view_valid = np.asarray(view_valid[frame_indices])
    if not bool(required_view_valid.all()):
        raise ValueError("Selected GeoProof frames contain invalid camera calibration.")

    teacher_quality = _teacher_quality(
        protocol=protocol,
        mask_root=mask_root,
        mask_manifest=mask_manifest,
        geometry_root=geometry_root,
        geometry_manifest=geometry_manifest,
    )
    quality_gate = protocol["geometry_teacher"]["quality_gate"]
    row_valid_fraction = float(teacher_quality["row_valid_fraction"])
    mean_points_per_row = float(teacher_quality["mean_points_per_row"])
    if row_valid_fraction < float(quality_gate["min_row_valid_fraction"]):
        raise ValueError(
            "Three-view teacher row coverage misses the preregistered gate: "
            f"{row_valid_fraction:.4f} < {quality_gate['min_row_valid_fraction']}."
        )
    if mean_points_per_row < float(quality_gate["min_mean_points_per_row"]):
        raise ValueError(
            "Three-view teacher point count misses the preregistered gate: "
            f"{mean_points_per_row:.4f} < {quality_gate['min_mean_points_per_row']}."
        )
    per_task_row_floor = quality_gate.get("min_per_task_row_valid_fraction")
    per_task_points_floor = quality_gate.get("min_per_task_mean_points_per_row")
    minimum_primary_tasks = quality_gate.get("min_tasks_meeting_primary_quality")
    if per_task_row_floor is not None or per_task_points_floor is not None:
        weak_tasks = []
        for task_name, task_report in teacher_quality["tasks"].items():
            if (
                per_task_row_floor is not None
                and float(task_report["row_valid_fraction"])
                < float(per_task_row_floor)
            ) or (
                per_task_points_floor is not None
                and float(task_report["mean_points_per_row"])
                < float(per_task_points_floor)
            ):
                weak_tasks.append(task_name)
        if weak_tasks:
            raise ValueError(
                "One or more tasks miss the preregistered teacher-quality floor: "
                + ", ".join(weak_tasks)
            )
    if minimum_primary_tasks is not None:
        primary_quality_tasks = [
            task_name
            for task_name, task_report in teacher_quality["tasks"].items()
            if float(task_report["row_valid_fraction"])
            >= float(quality_gate["min_row_valid_fraction"])
            and float(task_report["mean_points_per_row"])
            >= float(quality_gate["min_mean_points_per_row"])
        ]
        if len(primary_quality_tasks) < int(minimum_primary_tasks):
            raise ValueError(
                "Too few tasks meet the primary teacher-quality gate: "
                f"{len(primary_quality_tasks)} < {minimum_primary_tasks}."
            )
        teacher_quality["tasks_meeting_primary_quality"] = primary_quality_tasks
        teacher_quality["num_tasks_meeting_primary_quality"] = len(
            primary_quality_tasks
        )

    return {
        "format": "robotwin_geoproof_sidecar_audit_v1",
        "source_protocol_format": protocol["format"],
        "status": "PASS",
        "protocol": str(protocol_path.resolve()),
        "mask_root": str(mask_root.resolve()),
        "geometry_root": str(geometry_root.resolve()),
        "task_indices": protocol["dataset"]["task_indices"],
        "task_names": protocol["dataset"]["task_names"],
        "episodes": int(len(expected)),
        "frames": int(len(frame_indices)),
        "mask": mask_report,
        "geometry": {
            "covered_episodes": int(len(covered)),
            "selected_view_valid_fraction": float(required_view_valid.mean()),
            "contains_sensor_depth": False,
            "contains_simulator_object_pose": False,
        },
        "teacher_quality": teacher_quality,
        "teacher_quality_gate": quality_gate,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--geometry-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(
        args.protocol.resolve(), args.mask_root.resolve(), args.geometry_root.resolve()
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
