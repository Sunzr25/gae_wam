#!/usr/bin/env python3
"""Audit the preregistered RoboTwin GeoEffect scale-up inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
from typing import Any
import zipfile

import numpy as np

from scripts.geometry.export_robotwin2_official_raw import (
    OFFICIAL_HF_REPO_ID,
    OFFICIAL_HF_REVISION,
    OFFICIAL_TASK_NAMES,
    _episode_bounds,
    _episode_members,
    _resolve_local_archive,
    lerobot_source_episode_order,
    read_official_raw_episode,
)
from scripts.mask.audit_robotwin2_mask_store import audit as audit_mask_store
TARGET_POLICY = (
    "all_manipulated_task_objects_no_robot_arm_gripper_or_receptacle"
)
EXISTING_SIDECAR_TASKS = {0, 1, 8, 17, 41}
PILOT_CONFIG = "demo_clean_target_mask_pilot"
TARGET_MASK_MODULE = (
    Path(__file__).resolve().parents[2]
    / "third_party"
    / "RoboTwin"
    / "envs"
    / "target_mask.py"
)


TASK_TARGET_ACTOR_ATTRIBUTES = runpy.run_path(str(TARGET_MASK_MODULE))[
    "TASK_TARGET_ACTOR_ATTRIBUTES"
]


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _protocol_tasks(protocol: dict[str, Any]) -> tuple[list[int], list[str], set[int]]:
    if protocol.get("format") != "robotwin_geoeffect_scaleup_v1":
        raise ValueError("Unexpected scale-up protocol format.")
    development = protocol.get("development_15")
    if not isinstance(development, dict):
        raise ValueError("Protocol is missing development_15.")
    indices = [int(value) for value in development.get("task_indices", [])]
    names = [str(value) for value in development.get("task_names", [])]
    new_indices = {int(value) for value in development.get("new_task_indices", [])}
    if len(indices) != 15 or len(names) != len(indices) or len(set(indices)) != len(indices):
        raise ValueError("development_15 must contain 15 unique aligned tasks.")
    expected_names = [OFFICIAL_TASK_NAMES[index] for index in indices]
    if names != expected_names:
        raise ValueError(
            f"Task index/name mismatch: protocol={names}, official={expected_names}."
        )
    if new_indices != set(indices) - EXISTING_SIDECAR_TASKS:
        raise ValueError("new_task_indices do not match the frozen existing five tasks.")
    return indices, names, new_indices


def _static_target_contract(task_name: str) -> dict[str, Any]:
    attributes = TASK_TARGET_ACTOR_ATTRIBUTES.get(task_name)
    if not attributes:
        raise ValueError(f"No target-only actor mapping for {task_name}.")
    forbidden = ("robot", "gripper", "receptacle", "table")
    if any(any(token in value.lower() for token in forbidden) for value in attributes):
        raise ValueError(
            f"Target mapping for {task_name} contains a forbidden actor: {attributes}."
        )
    return {
        "status": "PASS",
        "actor_attributes": list(attributes),
        "policy": TARGET_POLICY,
        "excludes_robot_and_gripper_by_renderer_id_construction": True,
    }


def _archive_inventory(
    archive_root: Path,
    task_name: str,
    *,
    hash_archive: bool,
) -> dict[str, Any]:
    path = _resolve_local_archive(
        archive_root, task=task_name, variant="clean", count=50
    )
    result: dict[str, Any] = {
        "path": str(path),
        "exists": path.is_file(),
        "source_repo_id": OFFICIAL_HF_REPO_ID,
        "source_revision": OFFICIAL_HF_REVISION,
    }
    if path.is_file():
        result["size_bytes"] = path.stat().st_size
        if hash_archive:
            result["sha256"] = _sha256(path)
    return result


def _pilot_mask_contract(mask_root: Path, task_index: int) -> dict[str, Any]:
    manifest = _read_json(mask_root / "manifest.json")
    if manifest.get("status") != "complete":
        raise ValueError(f"Pilot mask store is not complete: {mask_root}")
    if manifest.get("source") != "robotwin_simulator_native_target_actor_segmentation":
        raise ValueError("Pilot does not use simulator-native actor segmentation.")
    if manifest.get("target_policy") != TARGET_POLICY:
        raise ValueError("Pilot target policy differs from the frozen target-only policy.")
    selected = np.load(
        mask_root / manifest["files"]["selected_episode_indices"],
        allow_pickle=False,
    )
    expected = np.asarray([task_index * 550], dtype=np.int64)
    if not np.array_equal(selected, expected):
        raise ValueError(
            f"Pilot selected episodes mismatch: {selected.tolist()} != {expected.tolist()}."
        )
    report = audit_mask_store(mask_root)
    if float(report["processed_fraction"]) != 1.0:
        raise ValueError("Pilot mask store is only partially processed.")
    by_camera = report.get("valid_fraction_by_camera", {})
    required_cameras = ("head", "left_wrist", "right_wrist")
    missing = [name for name in required_cameras if name not in by_camera]
    if missing:
        raise ValueError(f"Pilot mask store does not contain cameras: {missing}.")
    if float(report.get("frame_fraction_at_least_two_views", 0.0)) <= 0:
        raise ValueError("Pilot has no frame with target support from at least two views.")

    alignment_path = mask_root / "native_alignment_shard-000.jsonl"
    records = [
        json.loads(line)
        for line in alignment_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cameras = {record.get("camera") for record in records}
    if cameras != set(required_cameras):
        raise ValueError(f"RGB alignment records do not cover three cameras: {cameras}.")
    max_mae = max(
        float(record["rgb_alignment"]["worst_mae"]) for record in records
    )
    min_psnr = min(
        float(record["rgb_alignment"]["worst_psnr"]) for record in records
    )
    limits = manifest.get("rgb_alignment", {})
    if max_mae > float(limits.get("max_mae", 2.0)):
        raise ValueError(f"Pilot replay RGB MAE exceeds its manifest limit: {max_mae}.")
    if min_psnr < float(limits.get("min_psnr", 35.0)):
        raise ValueError(f"Pilot replay RGB PSNR misses its manifest limit: {min_psnr}.")
    return {
        "status": "PASS",
        "root": str(mask_root),
        "processed_fraction": float(report["processed_fraction"]),
        "valid_fraction": float(report["valid_fraction"]),
        "valid_fraction_by_camera": by_camera,
        "zero_visibility_cameras": [
            name for name in required_cameras if float(by_camera[name]) == 0.0
        ],
        "three_camera_arrays_and_alignment_present": True,
        "frame_fraction_at_least_two_views": float(
            report["frame_fraction_at_least_two_views"]
        ),
        "rgb_alignment_records": len(records),
        "worst_rgb_mae": max_mae,
        "worst_rgb_psnr": min_psnr,
    }


def _raw_geometry_contract(
    archive_path: Path,
    *,
    task_index: int,
    starts: np.ndarray,
    ends: np.ndarray,
) -> dict[str, Any]:
    global_episode = task_index * 550
    target_length = int(ends[global_episode] - starts[global_episode])
    with zipfile.ZipFile(archive_path) as archive:
        members = _episode_members(archive)
        if set(members) != set(range(50)):
            raise ValueError("Official clean archive does not contain episode0..49.")
        source_episode = lerobot_source_episode_order(members)[0]
        k, t, view_valid, agents = read_official_raw_episode(
            archive,
            members[source_episode],
            target_length=target_length,
        )
    if not bool(view_valid.all()):
        raise ValueError("Pilot official raw episode has invalid camera calibration.")
    return {
        "status": "PASS",
        "global_episode": global_episode,
        "source_episode": source_episode,
        "frames": target_length,
        "intrinsics_shape": list(k.shape),
        "world_to_camera_shape": list(t.shape),
        "agent_positions_shape": list(agents.shape),
        "three_view_valid_fraction": float(view_valid.mean()),
        "contains_sensor_depth": False,
        "calibration_source": "official_raw_exact",
    }


def _existing_contract(
    *,
    task_index: int,
    task_name: str,
    sidecar_audit: dict[str, Any],
) -> dict[str, Any]:
    if sidecar_audit.get("status") != "PASS":
        raise ValueError("Existing five-task sidecar audit is not PASS.")
    indices = [int(value) for value in sidecar_audit.get("task_indices", [])]
    names = [str(value) for value in sidecar_audit.get("task_names", [])]
    if task_index not in indices or task_name not in names:
        raise ValueError(f"Existing sidecar audit does not cover {task_name}.")
    task_quality = sidecar_audit.get("teacher_quality", {}).get("tasks", {}).get(task_name)
    if not isinstance(task_quality, dict):
        raise ValueError(f"Existing sidecar audit lacks teacher quality for {task_name}.")
    return {
        "status": "PASS",
        "source": "existing_full_50_episode_sidecars",
        "episodes": 50,
        "teacher_quality": task_quality,
    }


def _failure_taxonomy(failures: list[dict[str, str]]) -> list[str]:
    mapping = {
        "target_semantics": "target_semantic_failure",
        "official_archive": "official_archive_missing",
        "raw_geometry": "calibration_or_frame_alignment_failure",
        "replay_manifest": "replay_provenance_failure",
        "native_replay": "simulator_replay_failure",
        "collection_receipt": "collection_process_failure",
        "native_mask": "mask_or_rgb_alignment_failure",
        "existing_sidecars": "existing_sidecar_contract_failure",
    }
    return sorted({mapping.get(item["check"], "uncategorized_failure") for item in failures})


def audit(args: argparse.Namespace) -> dict[str, Any]:
    protocol = _read_json(args.protocol)
    task_indices, task_names, new_indices = _protocol_tasks(protocol)
    starts, ends = _episode_bounds(args.dataset_root, None)
    existing_audit = _read_json(args.existing_sidecar_audit)
    receipts: dict[str, Any] = {}
    if args.receipt_root.is_dir():
        for path in sorted(args.receipt_root.glob("*.json")):
            try:
                receipts[path.stem] = _read_json(path)
            except (OSError, ValueError, json.JSONDecodeError) as error:
                receipts[path.stem] = {"status": "INVALID", "error": str(error)}

    tasks: list[dict[str, Any]] = []
    compatible_count = 0
    for task_index, task_name in zip(task_indices, task_names, strict=True):
        failures: list[dict[str, str]] = []
        task: dict[str, Any] = {
            "task_index": task_index,
            "task_name": task_name,
            "role": "new_pilot" if task_index in new_indices else "existing_full",
        }

        def capture(label: str, operation: Any) -> None:
            try:
                task[label] = operation()
            except Exception as error:
                task[label] = {"status": "FAIL", "error": str(error)}
                failures.append({"check": label, "error": str(error)})

        capture("target_semantics", lambda: _static_target_contract(task_name))
        task["archive"] = _archive_inventory(
            args.archive_root, task_name, hash_archive=args.hash_archives
        )
        if not task["archive"]["exists"]:
            failures.append(
                {
                    "check": "official_archive",
                    "error": f"missing {task['archive']['path']}",
                }
            )
        elif args.mode == "compatibility":
            archive_path = Path(task["archive"]["path"])
            capture(
                "raw_geometry",
                lambda p=archive_path, i=task_index: _raw_geometry_contract(
                    p, task_index=i, starts=starts, ends=ends
                ),
            )

        if task_index in new_indices:
            replay_root = (
                args.robotwin_root / "data" / task_name / PILOT_CONFIG
            )
            task["replay"] = {
                "root": str(replay_root),
                "manifest_exists": (replay_root / "native_replay_manifest.json").is_file(),
                "episode0_exists": (replay_root / "data" / "episode0.hdf5").is_file(),
            }
            task["collection_receipt"] = receipts.get(task_name)
            if args.mode == "compatibility":
                receipt = task["collection_receipt"]
                if isinstance(receipt, dict) and receipt.get("status") == "FAIL":
                    failures.append(
                        {
                            "check": "collection_receipt",
                            "error": str(receipt.get("log", "collection receipt failed")),
                        }
                    )
                if not task["replay"]["manifest_exists"]:
                    failures.append(
                        {"check": "replay_manifest", "error": "missing replay manifest"}
                    )
                if not task["replay"]["episode0_exists"]:
                    failures.append(
                        {"check": "native_replay", "error": "missing episode0.hdf5"}
                    )
                mask_root = args.pilot_mask_root / task_name
                capture(
                    "native_mask",
                    lambda root=mask_root, i=task_index: _pilot_mask_contract(root, i),
                )
        else:
            capture(
                "existing_sidecars",
                lambda i=task_index, name=task_name: _existing_contract(
                    task_index=i,
                    task_name=name,
                    sidecar_audit=existing_audit,
                ),
            )

        task["failures"] = failures
        task["failure_taxonomy"] = _failure_taxonomy(failures)
        if args.mode == "inventory" and task_index in new_indices:
            task["status"] = "READY_FOR_PILOT" if not failures else "NOT_READY"
        else:
            task["status"] = "PASS" if not failures else "FAIL"
        compatible_count += int(task["status"] == "PASS")
        tasks.append(task)

    required = int(
        protocol["compatibility_gate"]["minimum_compatible_tasks_after_preregistered_fallback"]
    )
    all_new_pass = all(
        task["status"] == "PASS" for task in tasks if task["task_index"] in new_indices
    )
    status = (
        "PASS"
        if args.mode == "compatibility" and compatible_count >= required and all_new_pass
        else "NOT_READY"
    )
    return {
        "format": "robotwin_geoeffect_scaleup_readiness_v1",
        "mode": args.mode,
        "status": status,
        "protocol": str(args.protocol),
        "task_count": len(tasks),
        "compatible_task_count": compatible_count,
        "minimum_compatible_tasks": required,
        "all_preregistered_primary_new_tasks_pass": all_new_pass,
        "fallbacks_applied": [],
        "failure_denominator_retained": True,
        "tasks": tasks,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("inventory", "compatibility"), required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--pilot-mask-root", type=Path, required=True)
    parser.add_argument("--existing-sidecar-audit", type=Path, required=True)
    parser.add_argument("--receipt-root", type=Path, required=True)
    parser.add_argument("--hash-archives", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    args = _parser().parse_args()
    for key in (
        "protocol",
        "dataset_root",
        "archive_root",
        "robotwin_root",
        "pilot_mask_root",
        "existing_sidecar_audit",
        "receipt_root",
        "output",
    ):
        setattr(args, key, getattr(args, key).resolve())
    report = audit(args)
    _write_json_atomic(args.output, report)
    print(json.dumps(report, indent=2))
    if args.mode == "compatibility" and report["status"] != "PASS":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
