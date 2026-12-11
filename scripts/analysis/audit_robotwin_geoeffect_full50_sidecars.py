#!/usr/bin/env python3
"""Audit complete target-mask and camera-geometry sidecars for RoboTwin-50."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from scripts.analysis.audit_robotwin_geoproof_sidecars import _teacher_quality
from scripts.geometry.export_robotwin2_official_raw import OFFICIAL_TASK_NAMES
from scripts.mask.audit_robotwin2_mask_store import audit as audit_mask_store


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _array(root: Path, manifest: dict[str, Any], key: str) -> np.ndarray:
    relative = manifest.get("files", {}).get(key)
    if not isinstance(relative, str):
        raise ValueError(f"Manifest is missing files.{key}: {root}")
    return np.load(root / relative, mmap_mode="r", allow_pickle=False)


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def audit(protocol_path: Path, mask_root: Path, geometry_root: Path) -> dict[str, Any]:
    protocol = _read(protocol_path)
    if protocol.get("format") != "robotwin_geoeffect_full50_clean_epoch5_v1":
        raise ValueError("Unexpected full-50 protocol format")
    dataset = protocol["dataset"]
    if dataset["task_indices"] != list(range(50)) or dataset["task_names"] != list(
        OFFICIAL_TASK_NAMES
    ):
        raise ValueError("Protocol does not use the official complete 50-task order")
    expected = np.asarray(
        [task * 550 + episode for task in range(50) for episode in range(50)],
        dtype=np.int64,
    )

    mask_manifest = _read(mask_root / "manifest.json")
    if mask_manifest.get("status") != "complete":
        raise ValueError("Full-50 mask store is not complete")
    allowed_sources = set(protocol["geometry_teacher"]["allowed_mask_sources"])
    if mask_manifest.get("source") not in allowed_sources:
        raise ValueError(f"Unapproved mask source: {mask_manifest.get('source')!r}")
    if mask_manifest.get("target_policy") not in {
        "all_manipulated_task_objects_no_robot_arm_gripper_or_receptacle",
        "task_relevant_objects_only_no_robot_arm_gripper",
    }:
        raise ValueError("Mask store does not declare target-only supervision")
    selected = _array(mask_root, mask_manifest, "selected_episode_indices")
    if not np.array_equal(selected, expected):
        raise ValueError(
            f"Mask store covers {len(selected)} episodes instead of the exact 2,500 clean episodes"
        )
    mask_report = audit_mask_store(mask_root)
    if float(mask_report["processed_fraction"]) != 1.0:
        raise ValueError("Mask store is only partially processed")
    if float(mask_report["frame_fraction_at_least_two_views"]) <= 0.0:
        raise ValueError("Mask store contains no multi-view eligible frames")

    geometry_manifest = _read(geometry_root / "manifest.json")
    required = {
        "format": "target_geometry_v1",
        "status": "complete",
        "coordinate_convention": "opencv_x_right_y_down_z_forward",
        "extrinsic_convention": "world_to_camera",
        "num_cameras": 3,
        "contains_sensor_depth": False,
    }
    for key, expected_value in required.items():
        if geometry_manifest.get(key) != expected_value:
            raise ValueError(
                f"Geometry contract mismatch at {key}: "
                f"{geometry_manifest.get(key)!r} != {expected_value!r}"
            )
    if geometry_manifest.get("selected_task_indices") != list(range(50)):
        raise ValueError("Geometry store does not cover the complete 50-task order")
    coverage = _array(geometry_root, geometry_manifest, "episode_geometry_valid")
    covered = np.flatnonzero(np.asarray(coverage))
    if not np.array_equal(covered, expected):
        raise ValueError("Geometry store does not cover exactly the 2,500 clean episodes")
    starts = _array(geometry_root, geometry_manifest, "episode_starts")
    ends = _array(geometry_root, geometry_manifest, "episode_ends")
    frame_indices = np.concatenate(
        [np.arange(starts[index], ends[index], dtype=np.int64) for index in expected]
    )
    view_valid = _array(geometry_root, geometry_manifest, "view_valid")
    selected_view_valid = np.asarray(view_valid[frame_indices])
    if not bool(selected_view_valid.all()):
        raise ValueError("Selected clean frames contain invalid camera calibration")

    teacher = _teacher_quality(
        protocol=protocol,
        mask_root=mask_root,
        mask_manifest=mask_manifest,
        geometry_root=geometry_root,
        geometry_manifest=geometry_manifest,
    )
    gate = protocol["geometry_teacher"]["quality_gate"]
    if float(teacher["row_valid_fraction"]) < float(gate["min_row_valid_fraction"]):
        raise ValueError("Full-50 visual-hull row coverage misses the frozen quality gate")
    if float(teacher["mean_points_per_row"]) < float(gate["min_mean_points_per_row"]):
        raise ValueError("Full-50 visual-hull point count misses the frozen quality gate")

    weak_tasks = []
    primary_tasks = []
    for task_name, row in teacher["tasks"].items():
        row_fraction = float(row["row_valid_fraction"])
        points = float(row["mean_points_per_row"])
        if (
            row_fraction < float(gate["min_per_task_row_valid_fraction"])
            or points < float(gate["min_per_task_mean_points_per_row"])
        ):
            weak_tasks.append(task_name)
        if (
            row_fraction >= float(gate["min_row_valid_fraction"])
            and points >= float(gate["min_mean_points_per_row"])
        ):
            primary_tasks.append(task_name)
    if weak_tasks:
        raise ValueError("Tasks below the minimum teacher floor: " + ", ".join(weak_tasks))
    if len(primary_tasks) < int(gate["min_tasks_meeting_primary_quality"]):
        raise ValueError(
            f"Only {len(primary_tasks)} tasks meet primary teacher quality; "
            f"need {gate['min_tasks_meeting_primary_quality']}"
        )
    teacher["tasks_meeting_primary_quality"] = primary_tasks
    teacher["num_tasks_meeting_primary_quality"] = len(primary_tasks)

    return {
        "format": "robotwin_geoeffect_full50_sidecar_audit_v1",
        "status": "PASS",
        "protocol": str(protocol_path.resolve()),
        "mask_root": str(mask_root.resolve()),
        "geometry_root": str(geometry_root.resolve()),
        "mask_source": mask_manifest["source"],
        "task_indices": list(range(50)),
        "task_names": list(OFFICIAL_TASK_NAMES),
        "episodes": 2500,
        "frames": int(len(frame_indices)),
        "mask": mask_report,
        "geometry": {
            "covered_episodes": 2500,
            "selected_view_valid_fraction": float(selected_view_valid.mean()),
            "contains_sensor_depth": False,
            "contains_simulator_object_pose": False,
        },
        "teacher_quality": teacher,
        "teacher_quality_gate": gate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--geometry-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(
        args.protocol.resolve(), args.mask_root.resolve(), args.geometry_root.resolve()
    )
    _write(args.output.resolve(), result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
