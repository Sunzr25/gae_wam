#!/usr/bin/env python3
"""Generate matched RoboTwin expert trajectories for GeoBind-WAM."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile
import traceback
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence
import uuid

import numpy as np
import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from scripts.data.robotwin_role_sidecar import (
    MOVE_EVENT_SCHEMA_VERSION,
    PILOT_ROLE_DEFINITIONS,
    PILOT_TASKS,
    PhysicalIntervention,
    ROLE_SIDECAR_FORMAT,
    ROLE_SIDECAR_VERSION,
    RoleLocator,
    RoleFrameRecorder,
    apply_physical_intervention,
    capture_role_frame,
    default_interventions,
    resolve_role_xyz,
    role_schema,
    validate_role_arrays,
)
from scripts.setup.audit_robotwin2_planner_readiness import (
    inspect_curobo_source,
    inspect_planner_configs,
    inspect_runtime as inspect_planner_runtime,
)
from scripts.setup.audit_robotwin2_target3d_readiness import (
    inspect_renderer as inspect_sapien_renderer,
)


LEGACY_PAIR_FORMAT = "robotwin2_geobind_matched_intervention_v1"
PAIR_FORMAT = "robotwin2_geobind_matched_intervention_v2"
LEGACY_FAILURE_RECEIPT_FORMAT = "robotwin2_geobind_seed_failure_v1"
CONTEXT_BOUND_FAILURE_RECEIPT_FORMAT = "robotwin2_geobind_seed_failure_v2"
FAILURE_RECEIPT_FORMAT = "robotwin2_geobind_seed_failure_v3"
ORACLE_PROVENANCE = "robotwin_expert_replanned_v1"
REPLAN_PROVENANCE = "fresh_official_play_once_need_plan_true"
LEGACY_ASSIGNMENT_PROVENANCE = (
    "role_sidecar_v1_explicit_dynamic_semantic_assignment"
)
ASSIGNMENT_PROVENANCE = (
    "role_sidecar_v2_explicit_dynamic_semantic_assignment"
)
ROLE_SIDECAR_DIRECTORY = f"role_sidecar_v{ROLE_SIDECAR_VERSION}"
LEGACY_ROLE_SIDECAR_DIRECTORY = "role_sidecar_v1"
S0_SETTLE_PROTOCOL = "single_post_operation_check_stable_v1"
BRANCH_ORDER_PROTOCOL = "task_seed_balanced_cyclic_latin_v1"
SHAM_INTERVENTION_KIND = "sham_replan"
PHYSICAL_INTERVENTION_KINDS = frozenset({"m_shift", "g_shift", "mirror_lr"})
CORE_CHANGED_BRANCH_KINDS = frozenset(
    {SHAM_INTERVENTION_KIND, "m_shift", "g_shift"}
)
OPTIONAL_STRESS_BRANCH_KINDS = frozenset({"mirror_lr"})
ATTEMPT_PROVENANCE_FORMAT = "robotwin2_geobind_collection_attempt_v1"
RAW_BRANCH_ARTIFACT_FORMAT = "robotwin2_geobind_raw_branch_artifacts_v1"
RAW_ARTIFACT_CONTRACT_FORMAT = "robotwin2_geobind_raw_artifact_contract_v1"
COLLECTION_FORMAT = "robotwin2_geobind_matched_intervention_collection_v3"
CANDIDATE_DENOMINATOR_FORMAT = (
    "robotwin2_geobind_complete_candidate_denominator_v1"
)
SCIENTIFIC_SELECTION_POPULATION = (
    "jointly_feasible_base_sham_m_g_successful_seed_principal_stratum"
)
SCIENTIFIC_PREREGISTRATION_FORMAT = (
    "robotwin2_geobind_candidate_preregistration_v2"
)
SCIENTIFIC_PREREGISTRATION_RELATIVE_PATH = Path(
    "configs/eval/geobind_robotwin_candidate_preregistration_v2.json"
)
SCIENTIFIC_PREREGISTRATION_SHA256 = (
    "f27983ca38c14b36a7593139a3d49e5c5271e09b4f8464f90352b1ebb89e5272"
)


REQUIRED_CHANGED_BRANCH_KINDS = CORE_CHANGED_BRANCH_KINDS
ALL_CHANGED_BRANCH_KINDS = frozenset(
    {*CORE_CHANGED_BRANCH_KINDS, *OPTIONAL_STRESS_BRANCH_KINDS}
)
CANONICAL_BRANCH_ORDER = ("base", SHAM_INTERVENTION_KIND, "m_shift", "g_shift", "mirror_lr")


PRIMARY_SCIENTIFIC_TASKS = (
    "beat_block_hammer",
    "handover_block",
    "place_cans_plasticbox",
    "put_object_cabinet",
)
DEFAULT_TASK_CONFIG = "demo_clean_role_pair_pilot"
ACTION_HORIZON = 16


EXPERT_ACTION_OFFSET = 1


ALIGNMENT_PROGRESS_BINS = (1, 5, 8)


SCIENTIFIC_DECLARED_SHIFT_M = 0.04
MEASURED_SHIFT_AXIS_ABS_TOL_M = 0.001
MEASURED_SHIFT_AXIS_REL_TOL = 0.05
MEASURED_SHIFT_OFF_AXIS_ABS_TOL_M = 0.001
MEASURED_SHIFT_OFF_AXIS_REL_TOL = 0.025
PILOT_REQUIRED_OBJECT_BUNDLES: dict[str, tuple[str, ...]] = {
    "beat_block_hammer": ("020_hammer",),
    "handover_block": (),
    "move_pillbottle_pad": ("080_pillbottle",),
    "place_cans_plasticbox": ("062_plasticbox", "071_can"),
    "place_container_plate": ("002_bowl", "003_plate", "021_cup"),
    "scan_object": ("024_scanner", "112_tea-box"),


    "put_object_cabinet": (
        "036_cabinet",
        "047_mouse",
        "048_stapler",
        "057_toycar",
        "073_rubikscube",
        "075_bread",
        "077_phone",
        "081_playingcards",
        "107_soap",
        "112_tea-box",
        "113_coffee-box",
    ),
}


@dataclass(frozen=True)
class BranchResult:
    branch_id: str
    seed: int
    task_name: str
    expert_invocation_id: str
    expert_plan_id: str
    expert_replanned: bool
    replan_provenance: str
    intervention_kind: str
    intervention_applied: bool
    role_delta_xyz_actual: list[dict[str, Any]]
    trajectory_sha256: str
    num_role_frames: int
    non_intervention_scene_fingerprint: str
    need_plan: bool
    official_expert_entrypoint: str
    action_path_reused: bool
    intervention_axis: int
    intervention_direction: float
    intervention_axis_name: str | None
    intervention_direction_name: str | None
    intervention: dict[str, Any] | None
    intervention_audit: dict[str, Any] | None


    collection_protocol_version: int = 1
    settle_protocol: str | None = None
    post_operation_check_stable_calls: int = 0
    post_operation_stable: bool | None = None
    post_operation_unstable_entities: list[Any] | None = None
    pre_operation_snapshot: dict[str, Any] | None = None
    pre_operation_snapshot_fingerprint: str | None = None
    post_settle_snapshot: dict[str, Any] | None = None
    post_settle_snapshot_fingerprint: str | None = None
    post_settle_role_delta_xyz_actual: dict[str, Any] | None = None
    branch_order_protocol: str | None = None
    planned_order_index: int | None = None
    actual_attempt_index: int | None = None
    nuisance_capture_protocol: str | None = None
    pre_operation_nuisance_snapshot: dict[str, Any] | None = None
    pre_operation_nuisance_fingerprint: str | None = None
    post_settle_nuisance_snapshot: dict[str, Any] | None = None
    post_settle_nuisance_fingerprint: str | None = None


class PlannerTaskFailure(RuntimeError):
    """A verified task/planner return-value failure eligible for the denominator."""


def _json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    if temporary.exists():
        raise FileExistsError(temporary)
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def inspect_ffmpeg() -> dict[str, Any]:
    """Require the exact executable name used by RoboTwin's video merger."""

    discovered = shutil.which("ffmpeg")
    if discovered is None:
        raise FileNotFoundError(
            "RoboTwin merge requires an executable named 'ffmpeg' on PATH"
        )
    path = Path(discovered).expanduser().resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise PermissionError(f"ffmpeg is not an executable regular file: {path}")
    try:
        probe = subprocess.run(
            [str(path), "-version"],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"ffmpeg -version timed out: {path}") from error
    first_line = (probe.stdout or probe.stderr).splitlines()
    if probe.returncode != 0 or not first_line or "ffmpeg version" not in first_line[0]:
        raise RuntimeError(
            f"ffmpeg probe failed for {path}: returncode={probe.returncode}, "
            f"stderr={probe.stderr.strip()[-500:]}"
        )
    return {
        "path": str(path),
        "executable": True,
        "version_line": first_line[0],
    }


def _write_seed_failure_receipt(
    *,
    output_root: Path,
    task_name: str,
    seed: int,
    attempt_id: str,
    failed_branch: str,
    completed_branches: Sequence[str],
    planned_branch_order: Sequence[str],
    actual_branch_attempt_order: Sequence[str],
    failure_category: str,
    failure_stage: str,
    final_group: Path,
    temporary_group_removed: bool,
    error: BaseException,
    candidate_context: Mapping[str, Any] | None = None,
    development_retry_terminal_failure_override: bool = False,
    prior_terminal_failure_receipts: Sequence[str] = (),
) -> Path:
    """Write a unique non-evidence receipt for one rejected seed attempt."""

    failure_disposition = {
        "planner_task_failure": {
            "status": "failed_candidate_terminal",
            "resume_terminal": True,
            "retry_policy": "no_retry_without_explicit_development_override",
        },
        "infrastructure_failure": {
            "status": "failed_attempt_retryable",
            "resume_terminal": False,
            "retry_policy": "abort_run_then_retry_same_candidate_after_recovery",
        },
        "protocol_failure": {
            "status": "failed_protocol_blocking",
            "resume_terminal": False,
            "retry_policy": "abort_collection_until_protocol_is_resolved",
        },
    }.get(failure_category)
    if failure_disposition is None:
        raise ValueError(f"Unknown failure category: {failure_category!r}")

    receipt_dir = (
        output_root
        / "_failures"
        / task_name
        / f"seed_{int(seed):06d}"
    )
    receipt = receipt_dir / f"attempt_{attempt_id}.failure.json"
    payload = {
        "format": FAILURE_RECEIPT_FORMAT,
        "status": failure_disposition["status"],
        "complete": False,
        "scientific_evidence": False,
        "resume_terminal": failure_disposition["resume_terminal"],
        "retry_policy": failure_disposition["retry_policy"],
        "development_retry_terminal_failure_override": bool(
            development_retry_terminal_failure_override
        ),
        "prior_terminal_failure_receipts": list(prior_terminal_failure_receipts),
        "task_name": task_name,
        "seed": int(seed),
        "attempt_id": attempt_id,
        "failed_branch": failed_branch,
        "failure_category": failure_category,
        "failure_subtype": _collection_failure_subtype(
            error,
            failure_category=failure_category,
            failure_stage=failure_stage,
        ),
        "failure_stage": failure_stage,
        "planned_branch_order": list(planned_branch_order),
        "actual_branch_attempt_order": list(actual_branch_attempt_order),
        "completed_branches_before_failure": list(completed_branches),
        "candidate_context": dict(candidate_context or {}),
        "exception_type": type(error).__name__,
        "exception_message": str(error),
        "exception_traceback": "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        ),
        "final_group_path": str(final_group),
        "final_group_created": final_group.exists(),
        "temporary_group_removed": bool(temporary_group_removed),
        "pair_manifest_written": False,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if payload["final_group_created"]:
        raise RuntimeError(
            "Refusing a failure receipt because a final group unexpectedly exists: "
            f"{final_group}"
        )
    _json_atomic(receipt, payload)
    return receipt


def _write_optional_stress_failure_receipt(
    *,
    temporary_group: Path,
    task_name: str,
    seed: int,
    attempt_id: str,
    branch_kind: str,
    planned_order_index: int,
    actual_attempt_index: int,
    planned_branch_order: Sequence[str],
    actual_branch_attempt_order: Sequence[str],
    completed_branches: Sequence[str],
    error: BaseException,
) -> dict[str, Any]:
    """Record an optional mirror failure without invalidating a complete core."""

    failure_category, failure_stage = _classify_collection_failure(
        error, f"optional_stress:{branch_kind}"
    )
    relative_path = Path("_branch_failures") / f"{branch_kind}.failure.json"
    payload = {
        "format": "robotwin2_geobind_optional_stress_branch_failure_v2",
        "status": "optional_stress_failed_core_unaffected",
        "complete": False,
        "scientific_evidence": False,
        "core_scientific_evidence_eligible": True,
        "optional_stress": True,
        "seed_resume_terminal": False,
        "task_name": task_name,
        "seed": int(seed),
        "attempt_id": attempt_id,
        "intervention_kind": branch_kind,
        "planned_order_index": int(planned_order_index),
        "actual_attempt_index": int(actual_attempt_index),
        "planned_branch_order": list(planned_branch_order),
        "actual_branch_attempt_order": list(actual_branch_attempt_order),
        "completed_branches_before_failure": list(completed_branches),
        "failure_category": failure_category,
        "failure_subtype": _collection_failure_subtype(
            error,
            failure_category=failure_category,
            failure_stage=failure_stage,
        ),
        "failure_stage": failure_stage,
        "exception_type": type(error).__name__,
        "exception_message": str(error),
        "exception_traceback": "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        ),
        "receipt_relative_path": str(relative_path),
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _json_atomic(temporary_group / relative_path, payload)
    return payload


def _load_terminal_failure_receipts(
    output_root: Path, *, task_name: str, seed: int
) -> list[dict[str, Any]]:
    """Fail closed while discovering terminal receipts for resumable collection."""

    directory = output_root / "_failures" / task_name / f"seed_{int(seed):06d}"
    if not directory.exists():
        return []
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    receipts: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.failure.json")):
        payload = _read_json_mapping(path)
        if payload.get("format") not in {
            LEGACY_FAILURE_RECEIPT_FORMAT,
            CONTEXT_BOUND_FAILURE_RECEIPT_FORMAT,
            FAILURE_RECEIPT_FORMAT,
        }:
            raise ValueError(f"Unknown failure receipt format: {path}")
        if (
            payload.get("task_name") != task_name
            or int(payload.get("seed", -1)) != int(seed)
            or payload.get("scientific_evidence") is not False
            or payload.get("complete") is not False
        ):
            raise ValueError(f"Invalid failure receipt identity/status: {path}")
        if payload.get("format") in {
            CONTEXT_BOUND_FAILURE_RECEIPT_FORMAT,
            FAILURE_RECEIPT_FORMAT,
        }:
            candidate_context = payload.get("candidate_context")
            if not isinstance(candidate_context, Mapping):
                raise ValueError(f"V2 failure receipt lacks candidate context: {path}")
            normalized = _normalize_candidate_context(
                candidate_context,
                task_name=task_name,
                seed=int(seed),
            )
            if dict(candidate_context) != normalized:
                raise ValueError(f"V2 failure receipt context is not canonical: {path}")
        if payload.get("format") == FAILURE_RECEIPT_FORMAT:
            failure_category = payload.get("failure_category")
            expected_disposition = {
                "planner_task_failure": (
                    "failed_candidate_terminal",
                    True,
                    "no_retry_without_explicit_development_override",
                ),
                "infrastructure_failure": (
                    "failed_attempt_retryable",
                    False,
                    "abort_run_then_retry_same_candidate_after_recovery",
                ),
                "protocol_failure": (
                    "failed_protocol_blocking",
                    False,
                    "abort_collection_until_protocol_is_resolved",
                ),
            }.get(str(failure_category))
            if expected_disposition is None or (
                payload.get("status"),
                payload.get("resume_terminal"),
                payload.get("retry_policy"),
            ) != expected_disposition:
                raise ValueError(
                    f"V3 failure receipt has an invalid type disposition: {path}"
                )
            if failure_category == "protocol_failure":
                raise RuntimeError(
                    "A protocol-failure receipt blocks this collection until "
                    f"the protocol is resolved: {path}"
                )
            if failure_category == "infrastructure_failure":


                continue


        resume_terminal = payload.get("resume_terminal", True)
        if resume_terminal is not True:
            continue
        receipts.append({**payload, "receipt_path": str(path)})
    return receipts


def _bind_failure_receipt(
    *,
    output_root: Path,
    task_name: str,
    seed: int,
    receipt_path: str | Path,
    expected_candidate_context: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Validate and hash-bind one durable candidate-failure receipt."""

    root = output_root.expanduser().resolve()
    resolved = Path(receipt_path).expanduser().resolve()
    expected_directory = (
        root / "_failures" / task_name / f"seed_{int(seed):06d}"
    ).resolve()
    try:
        relative = resolved.relative_to(root)
        resolved.relative_to(expected_directory)
    except ValueError as error:
        raise ValueError(
            "Failure receipt escapes its canonical task/seed directory"
        ) from error
    if resolved.parent != expected_directory or not resolved.is_file():
        raise FileNotFoundError(
            f"Failure receipt is not a canonical regular file: {resolved}"
        )
    payload = _read_json_mapping(resolved)
    receipt_format = payload.get("format")
    if receipt_format not in {
        LEGACY_FAILURE_RECEIPT_FORMAT,
        CONTEXT_BOUND_FAILURE_RECEIPT_FORMAT,
        FAILURE_RECEIPT_FORMAT,
    }:
        raise ValueError(f"Unknown failure receipt format: {resolved}")
    attempt_id = payload.get("attempt_id")
    if (
        not isinstance(attempt_id, str)
        or not attempt_id
        or resolved.name != f"attempt_{attempt_id}.failure.json"
        or payload.get("task_name") != task_name
        or int(payload.get("seed", -1)) != int(seed)
        or payload.get("complete") is not False
        or payload.get("scientific_evidence") is not False
    ):
        raise ValueError(f"Failure receipt identity/status is invalid: {resolved}")
    failure_category = str(
        payload.get("failure_category", "legacy_unclassified")
    )
    if receipt_format == FAILURE_RECEIPT_FORMAT:
        expected_disposition = {
            "planner_task_failure": (
                "failed_candidate_terminal",
                True,
                "no_retry_without_explicit_development_override",
            ),
            "infrastructure_failure": (
                "failed_attempt_retryable",
                False,
                "abort_run_then_retry_same_candidate_after_recovery",
            ),
            "protocol_failure": (
                "failed_protocol_blocking",
                False,
                "abort_collection_until_protocol_is_resolved",
            ),
        }.get(failure_category)
        if expected_disposition is None or (
            payload.get("status"),
            payload.get("resume_terminal"),
            payload.get("retry_policy"),
        ) != expected_disposition:
            raise ValueError(
                f"Failure receipt type disposition is invalid: {resolved}"
            )
    elif (
        payload.get("status") != "failed_candidate_terminal"
        or payload.get("resume_terminal", True) is not True
    ):
        raise ValueError(
            f"Legacy failure receipt identity/status is invalid: {resolved}"
        )
    if receipt_format in {
        CONTEXT_BOUND_FAILURE_RECEIPT_FORMAT,
        FAILURE_RECEIPT_FORMAT,
    }:
        context = payload.get("candidate_context")
        normalized_context = _normalize_candidate_context(
            context if isinstance(context, Mapping) else None,
            task_name=task_name,
            seed=int(seed),
        )
        if context != normalized_context:
            raise ValueError(
                f"Failure receipt candidate context is not canonical: {resolved}"
            )
        if (
            expected_candidate_context is not None
            and normalized_context != _json_safe(dict(expected_candidate_context))
        ):
            raise ValueError(
                "Failure receipt belongs to a different candidate denominator"
            )
    elif expected_candidate_context is not None:
        raise ValueError(
            "Legacy failure receipts cannot bind a scientific candidate context"
        )
    binding = {
        "format": str(receipt_format),
        "relative_path": relative.as_posix(),
        "sha256": _file_sha256(resolved),
        "attempt_id": attempt_id,
        "failure_category": failure_category,
    }
    if isinstance(payload.get("failure_subtype"), str) and payload[
        "failure_subtype"
    ]:
        binding["failure_subtype"] = str(payload["failure_subtype"])
    return binding


def _hash_update(digest: Any, value: Any) -> None:
    if isinstance(value, np.ndarray):
        contiguous = np.ascontiguousarray(value)
        digest.update(str(contiguous.dtype).encode())
        digest.update(str(contiguous.shape).encode())
        digest.update(contiguous.tobytes())
    elif isinstance(value, Mapping):
        for key in sorted(value, key=str):
            digest.update(str(key).encode())
            _hash_update(digest, value[key])
    elif isinstance(value, (list, tuple)):
        digest.update(str(len(value)).encode())
        for item in value:
            _hash_update(digest, item)
    elif value is None:
        digest.update(b"<none>")
    else:
        digest.update(repr(value).encode())


def trajectory_fingerprint(left: Sequence[Any], right: Sequence[Any]) -> str:
    digest = hashlib.sha256()
    _hash_update(digest, {"left": left, "right": right})
    return digest.hexdigest()


def stable_fingerprint(value: Any) -> str:
    digest = hashlib.sha256()
    _hash_update(digest, value)
    return digest.hexdigest()


def preregistered_branch_order(
    task_name: str, seed: int, *, include_mirror_stress: bool
) -> list[str]:
    """Return a task×seed-only branch order balanced across consecutive seeds."""

    if task_name not in PILOT_TASKS:
        raise KeyError(task_name)
    canonical = list(CANONICAL_BRANCH_ORDER)
    if not include_mirror_stress:
        canonical.remove("mirror_lr")
    offset = (int(seed) + PILOT_TASKS.index(task_name)) % len(canonical)
    return canonical[offset:] + canonical[:offset]


ROLE_SNAPSHOT_FIELDS = (
    "manipuland_xyz",
    "manipuland_valid",
    "manipuland_eef_assignment",
    "goal_xyz",
    "goal_valid",
    "goal_active",
    "manipuland_goal_assignment",
    "eef_xyz",
    "eef_valid",
    "gripper_state",
    "gripper_valid",
    "phase",
    "phase_index",
    "event_index",
    "raw_move_index",
)


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def role_snapshot(frame: Mapping[str, Any]) -> dict[str, Any]:
    """Create the exact JSON-safe task-role state used by the S0 audit."""

    missing = [name for name in ROLE_SNAPSHOT_FIELDS if name not in frame]
    if missing:
        raise ValueError(f"Role frame lacks S0 snapshot fields: {missing}")
    return {
        "format": "robotwin2_geobind_role_snapshot_v1",
        "fields": {
            name: _json_safe(frame[name]) for name in ROLE_SNAPSHOT_FIELDS
        },
        "errors": _json_safe(frame.get("errors", [])),
    }


def role_snapshot_fingerprint(frame: Mapping[str, Any]) -> str:
    return stable_fingerprint(role_snapshot(frame))


def _snapshot_scene_fingerprint(snapshot: Mapping[str, Any]) -> str:
    fields = snapshot.get("fields")
    if not isinstance(fields, Mapping):
        raise ValueError("Role snapshot lacks fields")
    reconstructed = {
        name: np.asarray(fields[name])
        for name in (
            "manipuland_xyz",
            "manipuland_valid",
            "manipuland_eef_assignment",
            "goal_xyz",
            "goal_valid",
            "goal_active",
            "manipuland_goal_assignment",
            "eef_xyz",
            "eef_valid",
            "gripper_state",
            "gripper_valid",
            "phase_index",
            "event_index",
        )
    }
    return scene_fingerprint(reconstructed)


def _role_snapshot_delta(
    before_frame: Mapping[str, Any], after_frame: Mapping[str, Any]
) -> dict[str, Any]:
    """Measure all valid task-role coordinates after the common settle call."""

    result: dict[str, Any] = {
        "format": "robotwin2_geobind_post_settle_role_delta_v1",
        "coordinate_convention": "robotwin_world_xyz_meters",
        "roles": {},
    }
    for role_name, valid_name in (
        ("manipuland", "manipuland_valid"),
        ("goal", "goal_valid"),
        ("eef", "eef_valid"),
    ):
        xyz_name = f"{role_name}_xyz"
        before = np.asarray(before_frame[xyz_name], dtype=np.float64)
        after = np.asarray(after_frame[xyz_name], dtype=np.float64)
        valid_before = np.asarray(before_frame[valid_name], dtype=np.bool_)
        valid_after = np.asarray(after_frame[valid_name], dtype=np.bool_)
        if before.shape != after.shape or before.shape[-1:] != (3,):
            raise ValueError(
                f"Cannot measure {role_name} settle delta: {before.shape} vs {after.shape}"
            )
        slots: list[dict[str, Any]] = []
        for slot in range(before.shape[0]):
            valid = bool(valid_before[slot] and valid_after[slot])
            slots.append(
                {
                    "slot": int(slot),
                    "valid_before": bool(valid_before[slot]),
                    "valid_after": bool(valid_after[slot]),
                    "before_xyz": before[slot].tolist() if valid_before[slot] else None,
                    "after_xyz": after[slot].tolist() if valid_after[slot] else None,
                    "delta_xyz_actual": (
                        (after[slot] - before[slot]).tolist() if valid else None
                    ),
                }
            )
        result["roles"][role_name] = slots
    return result


NUISANCE_CAPTURE_PROTOCOL = "robotwin2_enumerated_nuisance_snapshot_v2"
JOINT_LIMIT_PAYLOAD_FORMAT = "robotwin2_joint_limits_with_unbounded_validity_v1"
ARTICULATION_ENUMERATION_PROTOCOL = (
    "robotwin2_scene_plus_robot_articulation_enumeration_v1"
)
CAMERA_CAPTURE_PROTOCOL = "explicit_wrist_mount_pose_sync_before_snapshot_v1"


def _rounded_numeric(
    value: Any, *, field_path: str, decimals: int = 8
) -> list[Any]:
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(
            f"Nuisance field {field_path!r} must be a numeric array; "
            f"got dtype={array.dtype}"
        )
    nonfinite = np.argwhere(~np.isfinite(array))
    if nonfinite.size:
        first_index = tuple(int(index) for index in nonfinite[0])
        first_value = array[first_index]
        raise ValueError(
            f"Nuisance field {field_path!r} must contain only finite values; "
            f"first non-finite value={first_value!r} at index={first_index}"
        )
    return np.round(array.astype(np.float64), decimals=decimals).tolist()


def _joint_limit_payload(
    value: Any, *, field_path: str, decimals: int = 8
) -> dict[str, Any]:
    """Encode SAPIEN joint limits without conflating unbounded limits with NaNs."""

    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(
            f"Nuisance field {field_path!r} must be a numeric joint-limit array; "
            f"got dtype={array.dtype}"
        )
    if array.size == 0 and array.shape == (0,):
        array = array.reshape(0, 2)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(
            f"Nuisance field {field_path!r} must have shape [joint, 2]; "
            f"got {array.shape}"
        )
    numeric = array.astype(np.float64)
    nan_indices = np.argwhere(np.isnan(numeric))
    if nan_indices.size:
        first_index = tuple(int(index) for index in nan_indices[0])
        raise ValueError(
            f"Nuisance field {field_path!r} contains NaN at index={first_index}"
        )
    lower_unbounded = np.isneginf(numeric[:, 0])
    upper_unbounded = np.isposinf(numeric[:, 1])
    invalid_infinite = np.zeros_like(numeric, dtype=np.bool_)
    invalid_infinite[:, 0] = np.isinf(numeric[:, 0]) & ~lower_unbounded
    invalid_infinite[:, 1] = np.isinf(numeric[:, 1]) & ~upper_unbounded
    invalid_indices = np.argwhere(invalid_infinite)
    if invalid_indices.size:
        first_index = tuple(int(index) for index in invalid_indices[0])
        first_value = numeric[first_index]
        raise ValueError(
            f"Nuisance field {field_path!r} has an invalid unbounded-limit "
            f"direction: value={first_value!r} at index={first_index}"
        )
    if np.any(numeric[:, 0] > numeric[:, 1]):
        row = int(np.flatnonzero(numeric[:, 0] > numeric[:, 1])[0])
        raise ValueError(
            f"Nuisance field {field_path!r} has lower > upper at joint={row}: "
            f"{numeric[row].tolist()}"
        )

    finite_mask = np.isfinite(numeric)
    rounded = np.round(numeric, decimals=decimals)
    values: list[list[float | None]] = []
    for row in range(numeric.shape[0]):
        values.append(
            [
                float(rounded[row, column]) if finite_mask[row, column] else None
                for column in range(2)
            ]
        )
    return {
        "format": JOINT_LIMIT_PAYLOAD_FORMAT,
        "joint_count": int(numeric.shape[0]),
        "values": values,
        "finite_mask": finite_mask.tolist(),
        "lower_unbounded": lower_unbounded.tolist(),
        "upper_unbounded": upper_unbounded.tolist(),
    }


def _validate_joint_limit_payload(
    payload: Any, *, field_path: str, expected_joint_count: int
) -> None:
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"Nuisance field {field_path!r} must use the explicit joint-limit payload"
        )
    required = {
        "format",
        "joint_count",
        "values",
        "finite_mask",
        "lower_unbounded",
        "upper_unbounded",
    }
    if set(payload) != required or payload.get("format") != JOINT_LIMIT_PAYLOAD_FORMAT:
        raise ValueError(
            f"Nuisance field {field_path!r} has an invalid joint-limit schema"
        )
    joint_count = payload.get("joint_count")
    if (
        isinstance(joint_count, bool)
        or not isinstance(joint_count, int)
        or joint_count < 0
        or joint_count != expected_joint_count
    ):
        raise ValueError(
            f"Nuisance field {field_path!r} joint_count={joint_count!r} does not "
            f"match qpos length={expected_joint_count}"
        )
    values = payload.get("values")
    finite_mask = payload.get("finite_mask")
    lower_unbounded = payload.get("lower_unbounded")
    upper_unbounded = payload.get("upper_unbounded")
    sequences = (values, finite_mask, lower_unbounded, upper_unbounded)
    if any(not isinstance(value, list) or len(value) != joint_count for value in sequences):
        raise ValueError(
            f"Nuisance field {field_path!r} has inconsistent joint-limit lengths"
        )

    for joint in range(joint_count):
        row = values[joint]
        mask = finite_mask[joint]
        if (
            not isinstance(row, list)
            or len(row) != 2
            or not isinstance(mask, list)
            or len(mask) != 2
            or any(not isinstance(flag, bool) for flag in mask)
            or not isinstance(lower_unbounded[joint], bool)
            or not isinstance(upper_unbounded[joint], bool)
        ):
            raise ValueError(
                f"Nuisance field {field_path!r} has malformed joint={joint} metadata"
            )
        expected_mask = [not lower_unbounded[joint], not upper_unbounded[joint]]
        if mask != expected_mask:
            raise ValueError(
                f"Nuisance field {field_path!r} has contradictory validity masks "
                f"at joint={joint}"
            )
        reconstructed: list[float] = []
        for endpoint in range(2):
            value = row[endpoint]
            if mask[endpoint]:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not np.isfinite(float(value))
                ):
                    raise ValueError(
                        f"Nuisance field {field_path!r} has invalid finite value "
                        f"at joint={joint}, endpoint={endpoint}"
                    )
                reconstructed.append(float(value))
            else:
                if value is not None:
                    raise ValueError(
                        f"Nuisance field {field_path!r} must encode an unbounded "
                        f"endpoint as null at joint={joint}, endpoint={endpoint}"
                    )
                reconstructed.append(-np.inf if endpoint == 0 else np.inf)
        if reconstructed[0] > reconstructed[1]:
            raise ValueError(
                f"Nuisance field {field_path!r} has lower > upper at joint={joint}"
            )


def _entity_scene_id(entity: Any) -> int:
    candidates = [entity, getattr(entity, "entity", None)]
    for candidate in candidates:
        if candidate is None:
            continue
        for name in ("per_scene_id", "get_per_scene_id", "scene_id"):
            if not hasattr(candidate, name):
                continue
            value = getattr(candidate, name)
            value = value() if callable(value) else value
            try:
                value = int(value)
            except (TypeError, ValueError):
                continue
            if value > 0:
                return value
    raise RuntimeError(
        f"Cannot resolve a positive per-scene id for {type(entity).__name__}"
    )


def _entity_name(entity: Any) -> str:
    getter = getattr(entity, "get_name", None)
    if not callable(getter):
        raise RuntimeError(f"Scene entity {type(entity).__name__} has no get_name()")
    return str(getter())


def _entity_pose_payload(entity: Any) -> dict[str, Any]:
    getter = getattr(entity, "get_pose", None)
    if not callable(getter):
        raise RuntimeError(f"Scene entity {_entity_name(entity)!r} has no pose")
    pose = getter()
    entity_name = _entity_name(entity)
    return {
        "p": _rounded_numeric(
            getattr(pose, "p"), field_path=f"actors[{entity_name!r}].pose.p"
        ),
        "q_wxyz": _rounded_numeric(
            getattr(pose, "q"), field_path=f"actors[{entity_name!r}].pose.q_wxyz"
        ),
    }


def _flatten_scene_entities(value: Any) -> list[Any]:
    actor = getattr(value, "actor", value)
    get_links = getattr(actor, "get_links", None)
    return list(get_links()) if callable(get_links) else [actor]


def _articulation_scene_identity(articulation: Any) -> dict[str, Any]:
    """Return a stable scene identity shared by wrappers of one articulation."""

    get_links = getattr(articulation, "get_links", None)
    if not callable(get_links):
        raise RuntimeError(
            f"Articulation {_entity_name(articulation)!r} has no get_links()"
        )
    link_scene_ids = sorted(_entity_scene_id(link) for link in get_links())
    if not link_scene_ids:
        raise RuntimeError(
            f"Articulation {_entity_name(articulation)!r} has no enumerable links"
        )
    try:
        articulation_scene_id: int | None = _entity_scene_id(articulation)
    except RuntimeError:
        articulation_scene_id = None
    key = (
        f"entity:{articulation_scene_id}"
        if articulation_scene_id is not None
        else "links:" + ",".join(str(scene_id) for scene_id in link_scene_ids)
    )
    return {
        "key": key,
        "articulation_scene_id": articulation_scene_id,
        "link_scene_ids": link_scene_ids,
    }


def _capture_native_nuisance_snapshot(
    task: Any, *, task_name: str, config: Mapping[str, Any]
) -> dict[str, Any]:
    """Capture the fail-closed RoboTwin/SAPIEN nuisance state for S0."""

    robot = getattr(task, "robot", None)
    if robot is None:
        raise AttributeError("Scientific nuisance capture requires task.robot")
    robot_entities: dict[str, Any] = {}
    for side in ("left", "right"):
        entity = getattr(robot, f"{side}_entity", None)
        if entity is None or not callable(getattr(entity, "get_qpos", None)):
            raise AttributeError(f"Scientific nuisance capture lacks full {side} qpos")
        robot_entities[side] = entity
    robot_state = {
        side: {
            "qpos": _rounded_numeric(
                entity.get_qpos(), field_path=f"robot.{side}.qpos"
            ),
            "entity_name": _entity_name(entity),
            "active_joint_names": [
                _entity_name(joint)
                for joint in list(entity.get_active_joints())
            ],
        }
        for side, entity in robot_entities.items()
    }

    cameras = getattr(task, "cameras", None)
    get_camera_config = getattr(cameras, "get_config", None)
    if not callable(get_camera_config):
        raise AttributeError("Scientific nuisance capture requires cameras.get_config()")
    update_wrist_camera = getattr(cameras, "update_wrist_camera", None)
    scene = getattr(task, "scene", None)
    update_render = getattr(scene, "update_render", None)
    left_camera_mount = getattr(robot, "left_camera", None)
    right_camera_mount = getattr(robot, "right_camera", None)
    if (
        not callable(update_wrist_camera)
        or not callable(update_render)
        or not callable(getattr(left_camera_mount, "get_pose", None))
        or not callable(getattr(right_camera_mount, "get_pose", None))
    ):
        raise AttributeError(
            "Scientific nuisance capture cannot synchronize wrist camera mounts"
        )


    update_wrist_camera(left_camera_mount.get_pose(), right_camera_mount.get_pose())
    update_render()
    native_camera_config = get_camera_config()
    if not isinstance(native_camera_config, Mapping) or not native_camera_config:
        raise ValueError("Scientific nuisance capture resolved no cameras")
    camera_state: dict[str, Any] = {}
    for camera_name in sorted(native_camera_config):
        payload = native_camera_config[camera_name]
        if not isinstance(payload, Mapping):
            raise TypeError(f"Camera {camera_name!r} config must be a mapping")
        required = {"intrinsic_cv", "extrinsic_cv", "cam2world_gl"}
        if not required <= set(payload):
            raise ValueError(f"Camera {camera_name!r} lacks {required - set(payload)}")
        intrinsic = np.asarray(payload["intrinsic_cv"])
        extrinsic = np.asarray(payload["extrinsic_cv"])
        cam2world = np.asarray(payload["cam2world_gl"])
        if intrinsic.shape != (3, 3) or extrinsic.shape != (3, 4) or cam2world.shape != (4, 4):
            raise ValueError(
                f"Camera {camera_name!r} has invalid K/T shapes: "
                f"{intrinsic.shape}/{extrinsic.shape}/{cam2world.shape}"
            )
        camera_state[str(camera_name)] = {
            "intrinsic_cv": _rounded_numeric(
                intrinsic, field_path=f"cameras.{camera_name}.intrinsic_cv"
            ),
            "extrinsic_cv": _rounded_numeric(
                extrinsic, field_path=f"cameras.{camera_name}.extrinsic_cv"
            ),
            "cam2world_gl": _rounded_numeric(
                cam2world, field_path=f"cameras.{camera_name}.cam2world_gl"
            ),
        }

    get_all_actors = getattr(scene, "get_all_actors", None)
    if not callable(get_all_actors):
        raise AttributeError("Scientific nuisance capture requires scene.get_all_actors()")
    scene_actors = list(get_all_actors())
    if not scene_actors:
        raise ValueError("Scientific nuisance capture resolved no scene actors")

    attribute_by_scene_id: dict[int, list[str]] = {}
    model_bindings: list[dict[str, Any]] = []
    for attribute, value in sorted(vars(task).items()):
        if attribute.startswith("_") or not hasattr(value, "actor"):
            continue
        entities = _flatten_scene_entities(value)
        scene_ids = sorted({_entity_scene_id(entity) for entity in entities})
        for scene_id in scene_ids:
            attribute_by_scene_id.setdefault(scene_id, []).append(attribute)
        model_bindings.append(
            {
                "task_attribute": attribute,
                "wrapper_type": (
                    f"{type(value).__module__}.{type(value).__qualname__}"
                ),
                "scene_entity_ids": scene_ids,
                "entity_names": sorted({_entity_name(entity) for entity in entities}),
            }
        )
    actor_state = []
    for actor in scene_actors:
        scene_id = _entity_scene_id(actor)
        actor_state.append(
            {
                "scene_id": scene_id,
                "name": _entity_name(actor),
                "pose": _entity_pose_payload(actor),
                "task_attributes": sorted(attribute_by_scene_id.get(scene_id, [])),
            }
        )
    actor_state.sort(key=lambda item: (item["scene_id"], item["name"]))

    articulation_candidates: dict[str, Any] = {
        "robot.left_entity": robot_entities["left"],
        "robot.right_entity": robot_entities["right"],
    }
    for attribute, value in sorted(vars(task).items()):
        actor = getattr(value, "actor", None)
        if actor is not None and callable(getattr(actor, "get_qpos", None)):
            articulation_candidates[f"task.{attribute}"] = actor
    get_all_articulations = getattr(scene, "get_all_articulations", None)
    if not callable(get_all_articulations):
        raise AttributeError(
            "Scientific nuisance capture requires scene.get_all_articulations()"
        )
    scene_articulations = list(get_all_articulations())
    scene_bindings: list[str] = []
    for index, articulation in enumerate(scene_articulations):
        binding = f"scene.articulation[{index}]"
        scene_bindings.append(binding)
        articulation_candidates.setdefault(binding, articulation)


    grouped_articulations: dict[str, dict[str, Any]] = {}
    for binding, articulation in sorted(articulation_candidates.items()):
        scene_identity = _articulation_scene_identity(articulation)
        group = grouped_articulations.setdefault(
            scene_identity["key"],
            {
                "articulation": articulation,
                "bindings": [],
                "scene_identity": scene_identity,
            },
        )
        if group["scene_identity"] != scene_identity:
            raise RuntimeError(
                f"Articulation scene identity collision at {scene_identity['key']!r}"
            )
        group["bindings"].append(binding)
    articulation_state = []
    for group in sorted(
        grouped_articulations.values(), key=lambda item: sorted(item["bindings"])[0]
    ):
        articulation = group["articulation"]
        bindings = sorted(group["bindings"])
        binding = bindings[0]
        get_qpos = getattr(articulation, "get_qpos", None)
        get_qlimits = getattr(articulation, "get_qlimits", None)
        if not callable(get_qpos) or not callable(get_qlimits):
            raise RuntimeError(f"Articulation {binding} lacks qpos/qlimits")
        links = list(getattr(articulation, "get_links")())
        articulation_state.append(
            {
                "binding": binding,
                "bindings": bindings,
                "scene_identity": group["scene_identity"],
                "name": _entity_name(articulation),
                "qpos": _rounded_numeric(
                    get_qpos(), field_path=f"articulations.{binding}.qpos"
                ),
                "qlimits": _joint_limit_payload(
                    get_qlimits(), field_path=f"articulations.{binding}.qlimits"
                ),
                "link_scene_ids": sorted(_entity_scene_id(link) for link in links),
                "link_names": [_entity_name(link) for link in links],
            }
        )

    robot_bindings = ["robot.left_entity", "robot.right_entity"]
    task_bindings = sorted(
        binding
        for binding in articulation_candidates
        if binding.startswith("task.")
    )
    articulation_enumeration = {
        "format": ARTICULATION_ENUMERATION_PROTOCOL,
        "enumeration_api": "scene.get_all_articulations",
        "scene_reported_count": len(scene_articulations),
        "unique_articulation_count": len(articulation_state),
        "candidate_binding_count": len(articulation_candidates),
        "robot_bindings": robot_bindings,
        "scene_bindings": scene_bindings,
        "task_bindings": task_bindings,
        "scene_reported_articulation_keys": sorted(
            _articulation_scene_identity(articulation)["key"]
            for articulation in scene_articulations
        ),
        "captured_unique_articulation_keys": sorted(grouped_articulations),
    }

    task_info = getattr(task, "info", None)
    if task_info is None or not isinstance(task_info, Mapping):
        raise ValueError("Scientific nuisance capture requires task.info model metadata")
    return {
        "format": NUISANCE_CAPTURE_PROTOCOL,
        "camera_capture_protocol": CAMERA_CAPTURE_PROTOCOL,
        "task_name": task_name,
        "task_class": f"{type(task).__module__}.{type(task).__qualname__}",
        "task_config_sha256": stable_fingerprint(dict(config)),
        "robot": robot_state,
        "cameras": camera_state,
        "actors": actor_state,
        "articulations": articulation_state,
        "articulation_enumeration": articulation_enumeration,
        "virtual_task_state": {
            attribute: _rounded_numeric(
                getattr(task, attribute),
                field_path=f"virtual_task_state.{attribute}",
            )
            for attribute in sorted(
                {
                    locator.attribute
                    for locators in PILOT_ROLE_DEFINITIONS[
                        task_name
                    ].intervention_targets.values()
                    for locator in locators
                    if locator.kind == "virtual_pose" and locator.attribute
                }
            )
        },
        "model_identity": {
            "task_actor_bindings": model_bindings,
            "task_info": _json_safe(task_info),
        },
    }


def _validate_nuisance_snapshot(
    snapshot: Mapping[str, Any],
    *,
    task_name: str,
    config: Mapping[str, Any] | None = None,
    task_config_sha256: str | None = None,
) -> dict[str, Any]:
    if (config is None) == (task_config_sha256 is None):
        raise ValueError(
            "Nuisance validation requires exactly one of config or "
            "task_config_sha256"
        )
    expected_config_sha256 = (
        stable_fingerprint(dict(config))
        if config is not None
        else str(task_config_sha256)
    )
    if len(expected_config_sha256) != 64:
        raise ValueError("Nuisance validation task_config_sha256 must be sha256")
    required = {
        "format",
        "camera_capture_protocol",
        "task_name",
        "task_class",
        "task_config_sha256",
        "robot",
        "cameras",
        "actors",
        "articulations",
        "articulation_enumeration",
        "virtual_task_state",
        "model_identity",
    }
    if not required <= set(snapshot):
        raise ValueError(f"Nuisance snapshot lacks fields: {required - set(snapshot)}")
    if (
        snapshot.get("format") != NUISANCE_CAPTURE_PROTOCOL
        or snapshot.get("camera_capture_protocol") != CAMERA_CAPTURE_PROTOCOL
        or snapshot.get("task_name") != task_name
        or snapshot.get("task_config_sha256") != expected_config_sha256
    ):
        raise ValueError("Nuisance snapshot identity/config contract mismatch")
    robot = snapshot.get("robot")
    if not isinstance(robot, Mapping) or set(robot) != {"left", "right"}:
        raise ValueError("Nuisance snapshot requires complete left/right robot qpos")
    for side in ("left", "right"):
        side_payload = robot[side]
        if not isinstance(side_payload, Mapping):
            raise ValueError(f"Nuisance snapshot robot.{side} must be a mapping")
        qpos = np.asarray(side_payload.get("qpos"))
        active_joint_names = side_payload.get("active_joint_names")
        if (
            qpos.ndim != 1
            or qpos.size == 0
            or not np.issubdtype(qpos.dtype, np.number)
            or not np.isfinite(qpos).all()
        ):
            raise ValueError(
                f"Nuisance field 'robot.{side}.qpos' must be a non-empty finite "
                "one-dimensional numeric array"
            )


        if not isinstance(side_payload.get("entity_name"), str):
            raise ValueError(
                f"Nuisance field 'robot.{side}.entity_name' must be a string"
            )
        if (
            not isinstance(active_joint_names, list)
            or not active_joint_names
            or any(not isinstance(name, str) or not name for name in active_joint_names)
            or len(set(active_joint_names)) != len(active_joint_names)
            or len(active_joint_names) != int(qpos.size)
        ):
            raise ValueError(
                f"Nuisance field 'robot.{side}.active_joint_names' must contain "
                "one unique non-empty name for every qpos entry"
            )
    if not isinstance(snapshot.get("cameras"), Mapping) or not snapshot["cameras"]:
        raise ValueError("Nuisance snapshot has no calibrated cameras")
    for camera_name, camera in snapshot["cameras"].items():
        for field, shape in (
            ("intrinsic_cv", (3, 3)),
            ("extrinsic_cv", (3, 4)),
            ("cam2world_gl", (4, 4)),
        ):
            value = np.asarray(camera.get(field))
            if (
                value.shape != shape
                or not np.issubdtype(value.dtype, np.number)
                or not np.isfinite(value).all()
            ):
                raise ValueError(
                    f"Nuisance field 'cameras.{camera_name}.{field}' must be a "
                    f"finite numeric array with shape={shape}; got {value.shape}"
                )
    actors = snapshot.get("actors")
    if not isinstance(actors, list) or not actors:
        raise ValueError("Nuisance snapshot has no enumerable scene actors")
    if len({int(actor["scene_id"]) for actor in actors}) != len(actors):
        raise ValueError("Nuisance snapshot actor scene ids are not unique")
    articulations = snapshot.get("articulations")
    if not isinstance(articulations, list):
        raise ValueError("Nuisance snapshot articulations must be an explicit list")
    observed_bindings: set[str] = set()
    observed_articulation_keys: set[str] = set()
    for index, articulation in enumerate(articulations):
        if not isinstance(articulation, Mapping):
            raise ValueError(f"Nuisance articulation[{index}] must be a mapping")
        binding = articulation.get("binding", f"index[{index}]")
        bindings = articulation.get("bindings")
        if (
            not isinstance(bindings, list)
            or not bindings
            or any(not isinstance(value, str) or not value for value in bindings)
            or bindings != sorted(set(bindings))
            or binding != bindings[0]
            or observed_bindings.intersection(bindings)
        ):
            raise ValueError(
                f"Nuisance articulation[{index}] has invalid/overlapping bindings"
            )
        observed_bindings.update(bindings)
        scene_identity = articulation.get("scene_identity")
        if not isinstance(scene_identity, Mapping):
            raise ValueError(
                f"Nuisance articulation[{index}] lacks a stable scene identity"
            )
        identity_key = scene_identity.get("key")
        articulation_scene_id = scene_identity.get("articulation_scene_id")
        link_scene_ids = scene_identity.get("link_scene_ids")
        expected_identity_key = (
            f"entity:{articulation_scene_id}"
            if articulation_scene_id is not None
            else (
                "links:" + ",".join(str(scene_id) for scene_id in link_scene_ids)
                if isinstance(link_scene_ids, list)
                else ""
            )
        )
        if (
            not isinstance(identity_key, str)
            or not identity_key
            or identity_key in observed_articulation_keys
            or (
                articulation_scene_id is not None
                and (
                    isinstance(articulation_scene_id, bool)
                    or not isinstance(articulation_scene_id, int)
                    or articulation_scene_id <= 0
                )
            )
            or not isinstance(link_scene_ids, list)
            or not link_scene_ids
            or link_scene_ids != sorted(set(link_scene_ids))
            or any(
                isinstance(scene_id, bool)
                or not isinstance(scene_id, int)
                or scene_id <= 0
                for scene_id in link_scene_ids
            )
            or identity_key != expected_identity_key
        ):
            raise ValueError(
                f"Nuisance articulation[{index}] has an invalid scene identity"
            )
        observed_articulation_keys.add(identity_key)
        qpos = np.asarray(articulation.get("qpos"))
        if (
            qpos.ndim != 1
            or not np.issubdtype(qpos.dtype, np.number)
            or not np.isfinite(qpos).all()
        ):
            raise ValueError(
                f"Nuisance field 'articulations.{binding}.qpos' must be a finite "
                "one-dimensional numeric array"
            )
        _validate_joint_limit_payload(
            articulation.get("qlimits"),
            field_path=f"articulations.{binding}.qlimits",
            expected_joint_count=int(qpos.size),
        )
    enumeration = snapshot.get("articulation_enumeration")
    enumeration_required = {
        "format",
        "enumeration_api",
        "scene_reported_count",
        "unique_articulation_count",
        "candidate_binding_count",
        "robot_bindings",
        "scene_bindings",
        "task_bindings",
        "scene_reported_articulation_keys",
        "captured_unique_articulation_keys",
    }
    if (
        not isinstance(enumeration, Mapping)
        or set(enumeration) != enumeration_required
        or enumeration.get("format") != ARTICULATION_ENUMERATION_PROTOCOL
        or enumeration.get("enumeration_api") != "scene.get_all_articulations"
    ):
        raise ValueError("Nuisance snapshot lacks the articulation enumeration protocol")
    robot_bindings = enumeration.get("robot_bindings")
    scene_bindings = enumeration.get("scene_bindings")
    task_bindings = enumeration.get("task_bindings")
    scene_reported_keys = enumeration.get("scene_reported_articulation_keys")
    captured_unique_keys = enumeration.get("captured_unique_articulation_keys")
    declared_lists = (robot_bindings, scene_bindings, task_bindings)
    if any(
        not isinstance(values, list)
        or values != sorted(set(values))
        or any(not isinstance(value, str) or not value for value in values)
        for values in declared_lists
    ):
        raise ValueError("Nuisance articulation enumeration has invalid bindings")
    if robot_bindings != ["robot.left_entity", "robot.right_entity"]:
        raise ValueError("Nuisance articulation enumeration lacks both robot bindings")
    declared_bindings = set(robot_bindings + scene_bindings + task_bindings)
    if (
        observed_bindings != declared_bindings
        or enumeration.get("scene_reported_count") != len(scene_bindings)
        or enumeration.get("candidate_binding_count") != len(declared_bindings)
        or enumeration.get("unique_articulation_count") != len(articulations)
        or not isinstance(scene_reported_keys, list)
        or scene_reported_keys != sorted(set(scene_reported_keys))
        or len(scene_reported_keys) != enumeration.get("scene_reported_count")
        or not isinstance(captured_unique_keys, list)
        or captured_unique_keys != sorted(set(captured_unique_keys))
        or set(captured_unique_keys) != observed_articulation_keys
        or not set(scene_reported_keys) <= observed_articulation_keys
    ):
        raise ValueError(
            "Nuisance articulation enumeration counts/binding coverage are inconsistent"
        )
    if not isinstance(snapshot.get("virtual_task_state"), Mapping):
        raise ValueError("Nuisance snapshot virtual task state must be explicit")
    return _json_safe(snapshot)


def capture_nuisance_snapshot(
    task: Any, *, task_name: str, config: Mapping[str, Any]
) -> dict[str, Any]:
    """Use a strict adapter when supplied, otherwise the native SAPIEN audit."""

    adapter = getattr(task, "geobind_capture_nuisance_snapshot", None)
    snapshot = (
        adapter(task_name=task_name, config=dict(config))
        if callable(adapter)
        else _capture_native_nuisance_snapshot(
            task, task_name=task_name, config=config
        )
    )
    if not isinstance(snapshot, Mapping):
        raise TypeError("Nuisance capture must return a mapping")
    return _validate_nuisance_snapshot(
        snapshot, task_name=task_name, config=config
    )


def _declared_intervention_attributes(branch: BranchResult) -> list[str]:
    if branch.intervention_audit is None:
        return []
    attributes: set[str] = set()
    for change in branch.intervention_audit.get("changes", []):
        locator = change.get("locator", {})
        attribute = locator.get("attribute") if isinstance(locator, Mapping) else None
        if not isinstance(attribute, str) or not attribute:
            raise ValueError("Physical intervention lacks an explicit target attribute")
        attributes.add(attribute)
    return sorted(attributes)


def _audit_pair_nuisance(base: BranchResult, changed: BranchResult) -> dict[str, Any]:
    """Prove S0 equality and permit post-settle changes only at declared actors."""

    for branch in (base, changed):
        if (
            branch.nuisance_capture_protocol != NUISANCE_CAPTURE_PROTOCOL
            or not isinstance(branch.pre_operation_nuisance_snapshot, Mapping)
            or not isinstance(branch.post_settle_nuisance_snapshot, Mapping)
            or stable_fingerprint(branch.pre_operation_nuisance_snapshot)
            != branch.pre_operation_nuisance_fingerprint
            or stable_fingerprint(branch.post_settle_nuisance_snapshot)
            != branch.post_settle_nuisance_fingerprint
        ):
            raise ValueError(f"{branch.branch_id} lacks a bound full nuisance snapshot")
    if base.pre_operation_nuisance_snapshot != changed.pre_operation_nuisance_snapshot:
        raise ValueError(
            f"{base.branch_id}/{changed.branch_id} pre-operation nuisance state differs"
        )
    base_post = base.post_settle_nuisance_snapshot
    changed_post = changed.post_settle_nuisance_snapshot
    assert isinstance(base_post, Mapping) and isinstance(changed_post, Mapping)
    for component in ("robot", "cameras", "model_identity"):
        if base_post[component] != changed_post[component]:
            raise ValueError(
                f"{base.branch_id}/{changed.branch_id} changed invariant {component}"
            )
    if base_post["articulations"] != changed_post["articulations"]:
        raise ValueError(
            f"{base.branch_id}/{changed.branch_id} changed articulation qpos/limits"
        )

    allowed_attributes = set(_declared_intervention_attributes(changed))
    base_actors = {
        int(actor["scene_id"]): actor for actor in base_post["actors"]
    }
    changed_actors = {
        int(actor["scene_id"]): actor for actor in changed_post["actors"]
    }
    if set(base_actors) != set(changed_actors):
        raise ValueError("Post-settle actor identity set differs across matched branches")
    observed_changed_attributes: set[str] = set()
    changed_actor_ids: list[int] = []
    for scene_id in sorted(base_actors):
        base_actor = base_actors[scene_id]
        changed_actor = changed_actors[scene_id]
        if (
            base_actor["name"] != changed_actor["name"]
            or base_actor["task_attributes"] != changed_actor["task_attributes"]
        ):
            raise ValueError(f"Scene actor identity changed for id={scene_id}")
        if base_actor["pose"] == changed_actor["pose"]:
            continue
        actor_attributes = set(base_actor["task_attributes"])
        if not actor_attributes or not actor_attributes <= allowed_attributes:
            raise ValueError(
                f"Undeclared post-settle actor change id={scene_id}, "
                f"attributes={sorted(actor_attributes)}, allowed={sorted(allowed_attributes)}"
            )
        observed_changed_attributes.update(actor_attributes)
        changed_actor_ids.append(scene_id)
    base_virtual = base_post["virtual_task_state"]
    changed_virtual = changed_post["virtual_task_state"]
    if set(base_virtual) != set(changed_virtual):
        raise ValueError("Virtual task-state identity differs across branches")
    for attribute in sorted(base_virtual):
        if base_virtual[attribute] == changed_virtual[attribute]:
            continue
        if attribute not in allowed_attributes:
            raise ValueError(f"Undeclared virtual-pose change: {attribute}")
        observed_changed_attributes.add(attribute)
    if changed.intervention_applied and not observed_changed_attributes:
        raise ValueError("Declared physical intervention changed no enumerated target state")
    if not changed.intervention_applied and observed_changed_attributes:
        raise ValueError("Geometry-preserving branch changed a scene actor")
    if not observed_changed_attributes <= allowed_attributes:
        raise ValueError("Observed nuisance changes exceed the declared allow-list")
    return {
        "format": "robotwin2_geobind_nuisance_pair_diff_v1",
        "passed": True,
        "pre_operation_exact_match": True,
        "invariant_components_exact_match": [
            "robot_full_qpos",
            "camera_names_intrinsics_extrinsics_cam2world",
            "articulation_qpos_qlimits",
            "task_object_model_identity",
        ],
        "allowed_task_attributes": sorted(allowed_attributes),
        "observed_changed_task_attributes": sorted(observed_changed_attributes),
        "observed_changed_actor_scene_ids": changed_actor_ids,
        "undeclared_actor_changes": [],
        "base_pre_operation_nuisance_fingerprint": (
            base.pre_operation_nuisance_fingerprint
        ),
        "changed_pre_operation_nuisance_fingerprint": (
            changed.pre_operation_nuisance_fingerprint
        ),
        "base_post_settle_nuisance_fingerprint": (
            base.post_settle_nuisance_fingerprint
        ),
        "changed_post_settle_nuisance_fingerprint": (
            changed.post_settle_nuisance_fingerprint
        ),
    }


def _post_settle_intervention_deltas(
    task: Any, intervention_audit: Mapping[str, Any] | None
) -> list[dict[str, Any]]:
    if intervention_audit is None:
        return []
    measured: list[dict[str, Any]] = []
    for change in intervention_audit.get("changes", []):
        locator_payload = change.get("locator")
        if not isinstance(locator_payload, Mapping):
            raise ValueError("Intervention audit has no typed role locator")
        locator = RoleLocator(**dict(locator_payload))
        before = np.asarray(change["before_xyz"], dtype=np.float64)
        after_settle = np.asarray(resolve_role_xyz(task, locator), dtype=np.float64)
        if before.shape != (3,) or after_settle.shape != (3,):
            raise ValueError("Post-settle intervention coordinates must be xyz")
        measured.append(
            {
                "locator": dict(locator_payload),
                "before_xyz": before.tolist(),
                "after_xyz": after_settle.tolist(),
                "delta_xyz_actual": (after_settle - before).tolist(),
                "measurement_stage": "after_single_post_operation_check_stable",
            }
        )
    return measured


_RENDERING_DEVICE_FAILURE_MESSAGE = "failed to find a rendering device"
_RENDERING_DEVICE_FAILURE_STAGES = frozenset(
    {"task_construction", "task_setup", "cleanup"}
)


def _exception_chain(error: BaseException) -> Iterator[BaseException]:
    """Yield an exception and its explicit/implicit causes without looping."""

    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = (
            current.__cause__
            if current.__cause__ is not None
            else current.__context__
        )


def _is_verified_rendering_device_failure(
    error: BaseException, *, stage: str
) -> bool:
    """Narrowly recognize an unavailable SAPIEN rendering runtime."""

    recorded_stage = str(getattr(error, "geobind_failure_stage", None) or stage)
    if recorded_stage not in _RENDERING_DEVICE_FAILURE_STAGES:
        return False
    for candidate in _exception_chain(error):
        if (
            not isinstance(candidate, RuntimeError)
            or str(candidate) != _RENDERING_DEVICE_FAILURE_MESSAGE
        ):
            continue
        frames = traceback.extract_tb(candidate.__traceback__)
        has_sapien_renderer = any(
            frame.name == "__init__"
            and Path(frame.filename).as_posix().endswith(
                "/sapien/wrapper/renderer.py"
            )
            for frame in frames
        )
        has_robotwin_setup = any(
            frame.name in {"_init_task_env_", "setup_scene"}
            and Path(frame.filename).as_posix().endswith("/envs/_base_task.py")
            for frame in frames
        )
        has_robotwin_cleanup = any(
            frame.name == "close_env"
            and Path(frame.filename).as_posix().endswith("/envs/_base_task.py")
            for frame in frames
        )
        if recorded_stage == "task_construction" and has_sapien_renderer:
            return True
        if (
            recorded_stage == "task_setup"
            and has_sapien_renderer
            and has_robotwin_setup
        ):
            return True
        if recorded_stage == "cleanup" and (
            has_robotwin_cleanup
            or (has_sapien_renderer and has_robotwin_setup)
        ):
            return True
    return False


def _classify_collection_failure(error: BaseException, stage: str) -> tuple[str, str]:
    category = getattr(error, "geobind_failure_category", None)
    recorded_stage = getattr(error, "geobind_failure_stage", None)
    if category in {
        "infrastructure_failure",
        "planner_task_failure",
        "protocol_failure",
    }:
        return str(category), str(recorded_stage or stage)
    if _is_verified_rendering_device_failure(error, stage=stage):
        category = "infrastructure_failure"
    elif _is_verified_no_grasp_pose_failure(error, stage=stage):
        category = "planner_task_failure"
    elif isinstance(error, (OSError, ImportError, ModuleNotFoundError, subprocess.SubprocessError)):
        category = "infrastructure_failure"
    elif isinstance(error, PlannerTaskFailure):
        category = "planner_task_failure"
    else:
        category = "protocol_failure"
    return category, str(recorded_stage or stage)


def _is_verified_no_grasp_pose_failure(
    error: BaseException, *, stage: str
) -> bool:
    """Recognize RoboTwin's currently-untyped, exact no-grasp failure."""

    recorded_stage = str(getattr(error, "geobind_failure_stage", None) or stage)
    if (
        recorded_stage != "official_expert_play_once"
        or not isinstance(error, AssertionError)
        or str(error) != "target_pose cannot be None for move action."
    ):
        return False
    frames = traceback.extract_tb(error.__traceback__)
    has_grasp_actor = any(
        frame.name == "grasp_actor"
        and Path(frame.filename).as_posix().endswith("/envs/_base_task.py")
        for frame in frames
    )
    has_action_constructor = any(
        frame.name == "__init__"
        and Path(frame.filename).as_posix().endswith("/envs/utils/action.py")
        for frame in frames
    )
    return has_grasp_actor and has_action_constructor


def _collection_failure_subtype(
    error: BaseException,
    *,
    failure_category: str | None = None,
    failure_stage: str,
) -> str:
    """Return an evidenced subtype without guessing IK or collision causes."""

    classified_category, recorded_stage = _classify_collection_failure(
        error, failure_stage
    )


    category = (
        classified_category
        if failure_category is None
        else str(failure_category)
    )
    explicit = getattr(error, "geobind_failure_subtype", None)
    if isinstance(explicit, str) and explicit:
        return explicit
    if _is_verified_no_grasp_pose_failure(error, stage=recorded_stage):
        return "grasp_pose_unavailable"
    if category == "planner_task_failure":
        return {
            "post_operation_check_stable": "post_intervention_stability_failed",
            "planner_success_check": "motion_plan_failed_unknown",
            "task_success_check": "task_success_check_failed",
        }.get(recorded_stage, "planner_task_failure_unknown")
    if category == "infrastructure_failure":
        if _is_verified_rendering_device_failure(error, stage=recorded_stage):
            return "rendering_device_unavailable"
        if isinstance(error, OSError) and getattr(error, "errno", None) == 28:
            return "storage_exhausted"
        if isinstance(error, FileNotFoundError):
            return "runtime_executable_unavailable"
        if isinstance(error, (ImportError, ModuleNotFoundError)):
            return "runtime_dependency_unavailable"
        if isinstance(error, subprocess.SubprocessError):
            return "subprocess_failed"
        return "infrastructure_failure_unknown"
    if isinstance(error, AssertionError):
        return "assertion_failed_unknown"
    if recorded_stage == "official_expert_play_once":
        return "expert_exception_unknown"
    return "protocol_failure_unknown"


def _annotate_collection_failure(error: BaseException, stage: str) -> None:
    category, recorded_stage = _classify_collection_failure(error, stage)
    for name, value in (
        ("geobind_failure_category", category),
        ("geobind_failure_stage", recorded_stage),
        (
            "geobind_failure_subtype",
            _collection_failure_subtype(
                error,
                failure_category=category,
                failure_stage=recorded_stage,
            ),
        ),
    ):
        try:
            setattr(error, name, value)
        except Exception:
            pass


def scene_fingerprint(frame: Mapping[str, Any]) -> str:
    """Hash the declared initial scene before any branch intervention."""

    fields = (
        "manipuland_xyz",
        "manipuland_valid",
        "manipuland_eef_assignment",
        "goal_xyz",
        "goal_valid",
        "goal_active",
        "manipuland_goal_assignment",
        "eef_xyz",
        "eef_valid",
        "gripper_state",
        "gripper_valid",
        "phase_index",
        "event_index",
    )
    canonical: dict[str, Any] = {}
    for name in fields:
        value = np.asarray(frame[name])
        if name in {
            "manipuland_valid",
            "manipuland_eef_assignment",
            "goal_valid",
            "goal_active",
            "manipuland_goal_assignment",
            "eef_valid",
            "gripper_valid",
        }:
            value = value.astype(np.bool_)
        elif name in {"phase_index", "event_index"}:
            value = value.astype(np.int64)
        elif np.issubdtype(value.dtype, np.floating):


            value = np.round(value.astype(np.float64), decimals=5)
        else:
            value = value.astype(np.float64)
        canonical[name] = value
    digest = hashlib.sha256()
    _hash_update(digest, canonical)
    return digest.hexdigest()


def _intervention_kind_label(intervention: PhysicalIntervention | None) -> str:
    if intervention is None:
        return "base"
    return {
        "M_SHIFT": "m_shift",
        "G_SHIFT": "g_shift",
        "D_SHIFT": "d_shift",
        "MIRROR": "mirror_lr",
    }[intervention.kind]


def _intervention_axis_direction(
    intervention: PhysicalIntervention | None,
) -> tuple[int, float, str | None, str | None]:
    if intervention is None:
        return -1, 0.0, None, None
    if intervention.kind == "MIRROR":
        return 0, -1.0, "x", "reflection"
    delta = np.asarray(intervention.delta_xyz, dtype=np.float64)
    nonzero = np.flatnonzero(np.abs(delta) > 1e-12)
    if nonzero.size != 1:
        raise ValueError(
            f"{intervention.kind} must change exactly one declared axis, got {delta}"
        )
    axis_index = int(nonzero[0])
    direction = 1.0 if delta[axis_index] > 0 else -1.0
    return axis_index, direction, ("x", "y", "z")[axis_index], (
        "positive" if direction > 0 else "negative"
    )


def _numeric_pair_id(pair_uid: str) -> int:


    value = int.from_bytes(hashlib.sha256(pair_uid.encode()).digest()[:8], "big")
    return value & ((1 << 63) - 1)


def _validate_measured_translation(
    *,
    pair_id: str,
    branch_payload: Mapping[str, Any],
    changed_member: Mapping[str, Any],
    axis: int,
    direction: float,
    expected_magnitude_m: float = SCIENTIFIC_DECLARED_SHIFT_M,
) -> None:
    """Bind an intended one-axis write to its measured post-settle delta."""

    if changed_member.get("branch_id") != branch_payload.get("branch_id"):
        raise ValueError(f"{pair_id} pair/member/branch id mismatch")
    if changed_member.get("intervention_kind") != branch_payload.get(
        "intervention_kind"
    ):
        raise ValueError(f"{pair_id} pair/member/branch intervention kind mismatch")
    measured_roles = changed_member.get("role_delta_xyz_actual")
    if measured_roles != branch_payload.get("role_delta_xyz_actual"):
        raise ValueError(f"{pair_id} pair member measured delta differs from branch")
    if not isinstance(measured_roles, list) or not measured_roles:
        raise ValueError(f"{pair_id} has no post-settle measured role delta")

    intervention = branch_payload.get("intervention")
    if not isinstance(intervention, Mapping):
        raise ValueError(f"{pair_id} physical branch lacks an intervention payload")
    expected_source_kind = {
        "m_shift": "M_SHIFT",
        "g_shift": "G_SHIFT",
    }[str(changed_member["intervention_kind"])]
    if (
        intervention.get("intervention_id") != branch_payload.get("branch_id")
        or intervention.get("kind") != expected_source_kind
    ):
        raise ValueError(
            f"{pair_id} embedded intervention identity disagrees with branch: "
            f"intervention_id={intervention.get('intervention_id')!r}, "
            f"kind={intervention.get('kind')!r}, "
            f"branch_id={branch_payload.get('branch_id')!r}, "
            f"expected_kind={expected_source_kind!r}"
        )
    declared = np.asarray(intervention.get("delta_xyz"), dtype=np.float64)
    if declared.shape != (3,) or not np.isfinite(declared).all():
        raise ValueError(f"{pair_id} declared intervention delta must be finite xyz")
    nonzero = np.flatnonzero(np.abs(declared) > 1e-12)
    if nonzero.tolist() != [axis]:
        raise ValueError(
            f"{pair_id} declared delta {declared.tolist()} disagrees with axis={axis}"
        )
    declared_axis = float(declared[axis])
    declared_magnitude = abs(declared_axis)
    if not np.isclose(
        declared_magnitude,
        float(expected_magnitude_m),
        atol=1e-9,
        rtol=0.0,
    ):
        raise ValueError(
            f"{pair_id} declared shift magnitude {declared_magnitude:.9g}m must "
            f"equal the expected {float(expected_magnitude_m):.9g}m"
        )
    declared_direction = 1.0 if declared_axis > 0.0 else -1.0
    if direction != declared_direction:
        raise ValueError(
            f"{pair_id} declared delta direction {declared_direction} disagrees "
            f"with pair direction {direction}"
        )

    audit = branch_payload.get("intervention_audit")
    if not isinstance(audit, Mapping) or audit.get("intervention") != intervention:
        raise ValueError(f"{pair_id} immediate intervention audit is absent or mismatched")
    immediate_changes = audit.get("changes")
    post_settle_changes = audit.get("post_settle_changes")
    if (
        not isinstance(immediate_changes, list)
        or not immediate_changes
        or not isinstance(post_settle_changes, list)
        or post_settle_changes != measured_roles
        or len(immediate_changes) != len(measured_roles)
    ):
        raise ValueError(f"{pair_id} immediate/post-settle intervention audits disagree")

    axis_tolerance = max(
        MEASURED_SHIFT_AXIS_ABS_TOL_M,
        MEASURED_SHIFT_AXIS_REL_TOL * declared_magnitude,
    )
    off_axis_tolerance = max(
        MEASURED_SHIFT_OFF_AXIS_ABS_TOL_M,
        MEASURED_SHIFT_OFF_AXIS_REL_TOL * declared_magnitude,
    )
    for immediate, measured in zip(immediate_changes, measured_roles, strict=True):
        if immediate.get("locator") != measured.get("locator"):
            raise ValueError(f"{pair_id} immediate/post-settle role locator mismatch")
        immediate_before = np.asarray(immediate.get("before_xyz"), dtype=np.float64)
        immediate_after = np.asarray(immediate.get("after_xyz"), dtype=np.float64)
        if (
            immediate_before.shape != (3,)
            or immediate_after.shape != (3,)
            or not np.isfinite(immediate_before).all()
            or not np.isfinite(immediate_after).all()
            or not np.allclose(
                immediate_after - immediate_before,
                declared,
                atol=1e-6,
                rtol=0.0,
            )
        ):
            raise ValueError(
                f"{pair_id} immediate intervention does not equal requested "
                f"delta={declared.tolist()}"
            )

        before = np.asarray(measured.get("before_xyz"), dtype=np.float64)
        after = np.asarray(measured.get("after_xyz"), dtype=np.float64)
        actual = np.asarray(measured.get("delta_xyz_actual"), dtype=np.float64)
        if (
            before.shape != (3,)
            or after.shape != (3,)
            or actual.shape != (3,)
            or not np.isfinite(before).all()
            or not np.isfinite(after).all()
            or not np.isfinite(actual).all()
        ):
            raise ValueError(f"{pair_id} has an invalid measured role delta")
        if measured.get("measurement_stage") != (
            "after_single_post_operation_check_stable"
        ):
            raise ValueError(f"{pair_id} measured role delta has the wrong stage")
        if not np.allclose(after - before, actual, atol=1e-9, rtol=1e-7):
            raise ValueError(
                f"{pair_id} measured after-before differs from recorded delta: "
                f"actual={actual.tolist()}, recomputed={(after - before).tolist()}"
            )
        axis_error = abs(float(actual[axis]) - declared_axis)
        off_axis_max = float(np.max(np.abs(np.delete(actual, axis))))
        if axis_error > axis_tolerance or off_axis_max > off_axis_tolerance:
            raise ValueError(
                f"{pair_id} post-settle translation exceeds tolerance: "
                f"requested={declared.tolist()}, actual={actual.tolist()}, "
                f"residual={(actual - declared).tolist()}, "
                f"axis_error={axis_error:.9g}m (limit={axis_tolerance:.9g}m), "
                f"off_axis_max={off_axis_max:.9g}m "
                f"(limit={off_axis_tolerance:.9g}m)"
            )


def _validate_raw_artifact_contract_schema(
    raw_artifacts: Any,
    *,
    branch_payload_by_id: Mapping[str, Mapping[str, Any]],
) -> None:
    if (
        not isinstance(raw_artifacts, Mapping)
        or raw_artifacts.get("format") != RAW_ARTIFACT_CONTRACT_FORMAT
        or not isinstance(raw_artifacts.get("branches"), Mapping)
        or set(raw_artifacts["branches"]) != set(branch_payload_by_id)
    ):
        raise ValueError("Scientific v2 raw-artifact contract is absent or incomplete")
    for branch_id, branch in branch_payload_by_id.items():
        record = raw_artifacts["branches"][branch_id]
        sidecar_directory = _branch_sidecar_directory(BranchResult(**dict(branch)))
        expected_paths = {
            "branch_manifest": f"{branch_id}/branch_manifest.json",
            "role_sidecar_manifest": f"{branch_id}/{sidecar_directory}/manifest.json",
            "role_sidecar_arrays": f"{branch_id}/{sidecar_directory}/frames.npz",
            "planner_trajectory": f"{branch_id}/_traj_data/episode0.pkl",
            "hdf5": f"{branch_id}/data/episode0.hdf5",
        }
        if (
            not isinstance(record, Mapping)
            or record.get("format") != RAW_BRANCH_ARTIFACT_FORMAT
            or record.get("branch_id") != branch_id
            or record.get("num_frames") != branch.get("num_role_frames")
            or record.get("trajectory_fingerprint_sha256")
            != branch.get("trajectory_sha256")
            or not isinstance(record.get("files"), Mapping)
            or set(record["files"]) != set(expected_paths)
        ):
            raise ValueError(f"Raw-artifact record for {branch_id!r} is invalid")
        for artifact_name, expected_path in expected_paths.items():
            file_record = record["files"][artifact_name]
            digest = (
                file_record.get("sha256")
                if isinstance(file_record, Mapping)
                else None
            )
            if (
                not isinstance(file_record, Mapping)
                or file_record.get("relative_path") != expected_path
                or not isinstance(digest, str)
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
            ):
                raise ValueError(
                    f"Raw artifact {branch_id}/{artifact_name} path/hash is invalid"
                )
        hdf5_contract = record.get("hdf5_contract")
        if (
            not isinstance(hdf5_contract, Mapping)
            or hdf5_contract.get("num_frames") != branch.get("num_role_frames")
            or not isinstance(hdf5_contract.get("num_frame_datasets"), int)
            or hdf5_contract["num_frame_datasets"] <= 0
        ):
            raise ValueError(f"Raw HDF5 contract for {branch_id!r} is invalid")


def validate_pair_manifest(manifest: Mapping[str, Any]) -> None:
    """Fail closed on the exact member contract consumed by the oracle gate."""

    manifest_format = manifest.get("format")
    if manifest_format not in {LEGACY_PAIR_FORMAT, PAIR_FORMAT} or manifest.get(
        "status"
    ) != "complete":
        raise ValueError("Pair manifest must be a complete robotwin2 GeoBind v1/v2")
    scientific_v2 = manifest_format == PAIR_FORMAT
    manifest_task_name = manifest.get("task_name")
    manifest_seed = manifest.get("shared_base_seed")
    manifest_task_config_sha256 = manifest.get("task_config_sha256")
    if (
        not isinstance(manifest_task_name, str)
        or manifest_task_name not in PILOT_TASKS
        or not isinstance(manifest_seed, int)
        or manifest_seed < 0
        or manifest.get("seed") != manifest_seed
        or not isinstance(manifest_task_config_sha256, str)
        or len(manifest_task_config_sha256) != 64
    ):
        raise ValueError("Pair manifest has an invalid task/seed identity")
    expected_assignment_provenance = (
        ASSIGNMENT_PROVENANCE
        if scientific_v2
        else LEGACY_ASSIGNMENT_PROVENANCE
    )
    expected_sidecar_directory = (
        ROLE_SIDECAR_DIRECTORY
        if scientific_v2
        else LEGACY_ROLE_SIDECAR_DIRECTORY
    )
    action_horizon = int(manifest.get("action_horizon", -1))
    if action_horizon != ACTION_HORIZON:
        raise ValueError(
            f"Pair manifest action_horizon={action_horizon}, expected {ACTION_HORIZON}"
        )
    expert_action_offset = int(manifest.get("expert_action_offset", -1))
    if expert_action_offset != EXPERT_ACTION_OFFSET:
        raise ValueError(
            "Pair manifest expert_action_offset="
            f"{expert_action_offset}, expected {EXPERT_ACTION_OFFSET}"
        )
    action_contract = manifest.get("action_chunk_contract")
    if not isinstance(action_contract, Mapping) or (
        int(action_contract.get("action_horizon", -1)) != action_horizon
        or int(action_contract.get("expert_action_offset", -1))
        != expert_action_offset
        or action_contract.get("tail_padding_allowed") is not False
        or action_contract.get("endpoint_rule")
        != "frame_index + action_horizon < branch_num_role_frames"
        or action_contract.get("source_slice")
        != "joint_action[frame_index + 1 : frame_index + action_horizon + 1]"
    ):
        raise ValueError("Pair manifest has an invalid no-padding action chunk contract")
    alignment_progress_bins = manifest.get("alignment_progress_bins")
    if alignment_progress_bins != list(ALIGNMENT_PROGRESS_BINS):
        raise ValueError(
            "Pair manifest alignment_progress_bins must exactly match the "
            f"pre-registered interior anchors {list(ALIGNMENT_PROGRESS_BINS)}"
        )
    branch_payloads = [manifest.get("base"), manifest.get("sham")]
    variants = manifest.get("variants")
    if not isinstance(variants, list):
        raise ValueError("Pair manifest variants must be a list")
    branch_payloads.extend(variants)
    branch_lengths: dict[str, int] = {}
    branch_payload_by_id: dict[str, Mapping[str, Any]] = {}
    for branch in branch_payloads:
        if not isinstance(branch, Mapping):
            raise ValueError("Pair manifest contains an invalid branch payload")
        branch_id = str(branch.get("branch_id", ""))
        frame_count = int(branch.get("num_role_frames", -1))
        if not branch_id or frame_count <= action_horizon:
            raise ValueError(
                f"Branch {branch_id!r} has only {frame_count} frames; "
                f"a native {action_horizon}-step chunk is impossible"
            )
        if branch_id in branch_lengths:
            raise ValueError(f"Duplicate branch payload: {branch_id}")
        branch_lengths[branch_id] = frame_count
        branch_payload_by_id[branch_id] = branch
        if (
            branch.get("task_name") != manifest_task_name
            or branch.get("seed") != manifest_seed
        ):
            raise ValueError(
                f"Branch {branch_id!r} task/seed disagrees with the pair manifest"
            )
        branch_kind = branch.get("intervention_kind")
        if branch_id == "base":
            if branch_kind != "base" or branch.get("intervention") is not None:
                raise ValueError("Branch base has invalid kind/intervention identity")
        elif branch_id == SHAM_INTERVENTION_KIND:
            if (
                branch_kind != SHAM_INTERVENTION_KIND
                or branch.get("intervention") is not None
            ):
                raise ValueError("Branch sham_replan has invalid kind/intervention identity")
        elif branch_kind not in PHYSICAL_INTERVENTION_KINDS:
            raise ValueError(
                f"Physical branch {branch_id!r} has unknown kind {branch_kind!r}"
            )
        if scientific_v2:
            if (
                int(branch.get("collection_protocol_version", -1)) != 2
                or branch.get("settle_protocol") != S0_SETTLE_PROTOCOL
                or int(branch.get("post_operation_check_stable_calls", -1)) != 1
                or branch.get("post_operation_stable") is not True
                or not isinstance(branch.get("pre_operation_snapshot"), Mapping)
                or not isinstance(branch.get("post_settle_snapshot"), Mapping)
                or not isinstance(
                    branch.get("post_settle_role_delta_xyz_actual"), Mapping
                )
            ):
                raise ValueError(
                    f"Scientific v2 branch {branch_id!r} violates the uniform S0 "
                    "single-settle/snapshot contract"
                )
            for fingerprint_name in (
                "pre_operation_snapshot_fingerprint",
                "post_settle_snapshot_fingerprint",
            ):
                fingerprint = branch.get(fingerprint_name)
                if not isinstance(fingerprint, str) or len(fingerprint) != 64:
                    raise ValueError(
                        f"Scientific v2 branch {branch_id!r} lacks {fingerprint_name}"
                    )
            if stable_fingerprint(branch["pre_operation_snapshot"]) != branch[
                "pre_operation_snapshot_fingerprint"
            ] or stable_fingerprint(branch["post_settle_snapshot"]) != branch[
                "post_settle_snapshot_fingerprint"
            ]:
                raise ValueError(
                    f"Scientific v2 branch {branch_id!r} snapshot digest mismatch"
                )
            if _snapshot_scene_fingerprint(
                branch["pre_operation_snapshot"]
            ) != branch.get("non_intervention_scene_fingerprint"):
                raise ValueError(
                    f"Scientific v2 branch {branch_id!r} pre-operation fingerprint "
                    "does not bind the shared initial scene"
                )
            if (
                branch.get("nuisance_capture_protocol")
                != NUISANCE_CAPTURE_PROTOCOL
                or not isinstance(
                    branch.get("pre_operation_nuisance_snapshot"), Mapping
                )
                or not isinstance(
                    branch.get("post_settle_nuisance_snapshot"), Mapping
                )
                or stable_fingerprint(branch["pre_operation_nuisance_snapshot"])
                != branch.get("pre_operation_nuisance_fingerprint")
                or stable_fingerprint(branch["post_settle_nuisance_snapshot"])
                != branch.get("post_settle_nuisance_fingerprint")
            ):
                raise ValueError(
                    f"Scientific v2 branch {branch_id!r} full nuisance snapshot "
                    "is absent or has a digest mismatch"
                )
            for stage in ("pre_operation", "post_settle"):
                try:
                    _validate_nuisance_snapshot(
                        branch[f"{stage}_nuisance_snapshot"],
                        task_name=manifest_task_name,
                        task_config_sha256=manifest_task_config_sha256,
                    )
                except (TypeError, ValueError, KeyError) as error:
                    raise ValueError(
                        f"Scientific v2 branch {branch_id!r} {stage} enumerated "
                        f"nuisance snapshot is invalid: {error}"
                    ) from error
    if scientific_v2:
        _validate_raw_artifact_contract_schema(
            manifest.get("raw_artifacts"),
            branch_payload_by_id=branch_payload_by_id,
        )
    pairs = manifest.get("pairs")
    flat_members = manifest.get("pair_members")
    aligned_samples = manifest.get("aligned_samples")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("Pair manifest contains no pairs")
    if not isinstance(flat_members, list) or len(flat_members) != 2 * len(pairs):
        raise ValueError("pair_members must contain exactly two records per pair")
    if not isinstance(aligned_samples, list) or not aligned_samples:
        raise ValueError("aligned_samples must contain explicit frame correspondences")
    changed_kinds = [str(pair.get("intervention_kind")) for pair in pairs]
    if len(changed_kinds) != len(set(changed_kinds)):
        raise ValueError(f"Pair manifest repeats a changed branch kind: {changed_kinds}")
    if scientific_v2:
        attempt = manifest.get("attempt_provenance")
        if not isinstance(attempt, Mapping) or attempt.get("format") != (
            ATTEMPT_PROVENANCE_FORMAT
        ):
            raise ValueError("Scientific v2 lacks collection attempt provenance")
        attempt_mode = attempt.get("mode")
        development_retry = attempt.get(
            "development_retry_terminal_failure_override"
        )
        prior_receipts = attempt.get("prior_terminal_failure_receipts")
        scientific_eligible = attempt.get("scientific_eligible")
        if (
            attempt_mode not in {
                "fresh_collection",
                "development_retry_terminal_failure",
                "development_rebuild_from_completed_group",
            }
            or not isinstance(development_retry, bool)
            or not isinstance(prior_receipts, list)
            or not all(isinstance(path, str) and path for path in prior_receipts)
            or not isinstance(scientific_eligible, bool)
        ):
            raise ValueError("Scientific v2 has invalid collection attempt provenance")
        if attempt_mode == "fresh_collection" and (
            development_retry or prior_receipts or not scientific_eligible
        ):
            raise ValueError("Fresh collection has contradictory retry provenance")
        if attempt_mode == "development_retry_terminal_failure" and (
            not development_retry or not prior_receipts or scientific_eligible
        ):
            raise ValueError("Development retry provenance is incomplete")
        if attempt_mode == "development_rebuild_from_completed_group" and (
            development_retry or scientific_eligible
        ):
            raise ValueError("Development rebuild may not be scientific eligible")
        if attempt_mode in {
            "fresh_collection",
            "development_retry_terminal_failure",
        }:
            candidate_context = attempt.get("candidate_context")
            if not isinstance(candidate_context, Mapping):
                raise ValueError(
                    "Fresh/retry collection lacks its candidate denominator context"
                )
            try:
                normalized_candidate_context = _normalize_candidate_context(
                    candidate_context,
                    task_name=manifest_task_name,
                    seed=int(manifest.get("shared_base_seed", -1)),
                )
            except (TypeError, ValueError, KeyError) as error:
                raise ValueError(
                    f"Scientific v2 candidate denominator context is invalid: {error}"
                ) from error
            if dict(candidate_context) != normalized_candidate_context:
                raise ValueError(
                    "Scientific v2 candidate denominator context is not canonical"
                )
        elif "candidate_context" in attempt:
            raise ValueError(
                "Development rebuild must not claim a live collection denominator"
            )
        if not CORE_CHANGED_BRANCH_KINDS <= set(changed_kinds) or not set(
            changed_kinds
        ) <= ALL_CHANGED_BRANCH_KINDS:
            raise ValueError(
                "Scientific v2 requires core sham_replan/m_shift/g_shift and "
                f"permits mirror_lr only as optional stress, got {sorted(changed_kinds)}"
            )
        if manifest.get("core_complete") is not True:
            raise ValueError("Scientific v2 manifest must declare core_complete=true")
        completeness = manifest.get("pair_level_completeness")
        if not isinstance(completeness, Mapping) or (
            set(completeness.get("core_changed_branch_kinds", []))
            != set(CORE_CHANGED_BRANCH_KINDS)
            or completeness.get("core_complete") is not True
            or set(completeness.get("successful_changed_branch_kinds", []))
            != set(changed_kinds)
            or completeness.get("optional_stress_kind") != "mirror_lr"
            or bool(completeness.get("optional_stress_complete"))
            != ("mirror_lr" in changed_kinds)
        ):
            raise ValueError("Scientific v2 has an invalid pair-level completeness contract")
        branch_order = manifest.get("branch_order")
        if not isinstance(branch_order, Mapping):
            raise ValueError("Scientific v2 lacks its pre-registered branch order")
        include_mirror = bool(branch_order.get("include_mirror_stress"))
        planned_order = preregistered_branch_order(
            str(manifest.get("task_name")),
            int(manifest.get("shared_base_seed", -1)),
            include_mirror_stress=include_mirror,
        )
        if (
            branch_order.get("protocol") != BRANCH_ORDER_PROTOCOL
            or branch_order.get("planned_kind_order") != planned_order
            or branch_order.get("planned_order_sha256")
            != stable_fingerprint(planned_order)
            or branch_order.get("actual_attempt_kind_order") != planned_order
            or set(branch_order.get("actual_completed_kind_order", []))
            != {"base", *set(changed_kinds)}
        ):
            raise ValueError("Scientific v2 branch order is not pre-registered/complete")
        for branch in branch_payloads:
            branch_kind = str(branch.get("intervention_kind"))
            expected_index = planned_order.index(branch_kind)
            if (
                branch.get("branch_order_protocol") != BRANCH_ORDER_PROTOCOL
                or int(branch.get("planned_order_index", -1)) != expected_index
                or int(branch.get("actual_attempt_index", -1)) != expected_index
            ):
                raise ValueError(
                    f"Scientific v2 branch {branch_kind!r} order metadata disagrees"
                )
        branch_failures = manifest.get("branch_failures")
        if not isinstance(branch_failures, list):
            raise ValueError("Scientific v2 branch_failures must be explicit")
        if any(
            failure.get("intervention_kind") != "mirror_lr"
            or failure.get("optional_stress") is not True
            for failure in branch_failures
            if isinstance(failure, Mapping)
        ) or any(not isinstance(failure, Mapping) for failure in branch_failures):
            raise ValueError("Only mirror_lr may fail inside a core-complete v2 group")
        stress_complete = "mirror_lr" in changed_kinds
        if include_mirror and stress_complete != (len(branch_failures) == 0):
            raise ValueError("Scientific v2 mirror completion/failure accounting disagrees")
        if not include_mirror and (stress_complete or branch_failures):
            raise ValueError("Unrequested mirror stress may not appear or fail")
        sidecar_contract = manifest.get("role_sidecar_contract")
        if not isinstance(sidecar_contract, Mapping) or (
            sidecar_contract.get("format") != ROLE_SIDECAR_FORMAT
            or int(sidecar_contract.get("schema_version", -1))
            != ROLE_SIDECAR_VERSION
            or sidecar_contract.get("directory") != ROLE_SIDECAR_DIRECTORY
            or sidecar_contract.get("move_event_schema_version")
            != MOVE_EVENT_SCHEMA_VERSION
            or sidecar_contract.get("assignment_provenance")
            != ASSIGNMENT_PROVENANCE
            or sidecar_contract.get("role_schema_hash")
            != manifest.get("role_schema_hash")
        ):
            raise ValueError("Scientific v2 role-sidecar format/hash/path contract is invalid")
    elif set(changed_kinds) != {
        SHAM_INTERVENTION_KIND,
        *PHYSICAL_INTERVENTION_KINDS,
    }:
        raise ValueError(
            "Legacy v1 requires sham_replan, m_shift, g_shift and mirror_lr, "
            f"got {sorted(changed_kinds)}"
        )
    shared_seed = manifest.get("shared_base_seed")
    shared_scene = manifest.get("non_intervention_scene_fingerprint")
    shared_nuisance = manifest.get("scene_nuisance_hash")
    base_group_id = manifest.get("base_group_id")
    task_context_hash = manifest.get("task_context_hash")
    role_schema_hash = manifest.get("role_schema_hash")
    if not isinstance(shared_seed, int) or not isinstance(shared_scene, str):
        raise ValueError("Manifest lacks a shared base seed or scene fingerprint")
    for name, value in (
        ("non_intervention_scene_fingerprint", shared_scene),
        ("scene_nuisance_hash", shared_nuisance),
        ("task_context_hash", task_context_hash),
        ("role_schema_hash", role_schema_hash),
    ):
        if not isinstance(value, str) or len(value) != 64:
            raise ValueError(f"{name} must be sha256")
    expected_shared_nuisance = (
        manifest["base"].get("pre_operation_nuisance_fingerprint")
        if scientific_v2
        else shared_scene
    )
    if shared_nuisance != expected_shared_nuisance:
        raise ValueError("scene_nuisance_hash must bind the full shared initial state")
    if not isinstance(base_group_id, str) or not base_group_id:
        raise ValueError("Manifest lacks base_group_id")
    if manifest.get("assignment_provenance") != expected_assignment_provenance:
        raise ValueError("Manifest has unknown assignment provenance")
    role_schema_payload = manifest.get("role_schema")
    if not isinstance(role_schema_payload, Mapping):
        raise ValueError("Manifest lacks a typed role_schema")
    expected_role_schema_hash = (
        role_schema_payload.get("role_schema_sha256")
        if scientific_v2
        else stable_fingerprint(role_schema_payload)
    )
    if expected_role_schema_hash != role_schema_hash:
        raise ValueError("role_schema_hash does not match role_schema")
    required = {
        "schema_version",
        "provenance",
        "sample_id",
        "task_id",
        "episode_id",
        "base_group_id",
        "shared_base_seed",
        "pair_id",
        "pair_uid",
        "branch_pair_uid",
        "pair_member",
        "branch_id",
        "intervention_kind",
        "intervention_axis",
        "intervention_direction",
        "intervention_axis_name",
        "intervention_direction_name",
        "scene_nuisance_hash",
        "task_context_hash",
        "role_schema_hash",
        "assignment_provenance",
        "expert_replanned",
        "expert_plan_id",
        "replan_provenance",
        "need_plan",
        "official_expert_entrypoint",
        "action_path_reused",
        "intervention_applied",
        "role_delta_xyz_actual",
        "trajectory_sha256",
        "non_intervention_scene_fingerprint",
        "role_sidecar",
        "event_index_source",
        "phase_index_source",
        "phase_source",
        "phase_progress_source",
        "progress_bin_source",
    }
    by_pair: dict[str, list[Mapping[str, Any]]] = {}
    for member in flat_members:
        if not isinstance(member, Mapping) or not required <= set(member):
            raise ValueError(f"Pair member is missing fields: {required - set(member)}")
        by_pair.setdefault(str(member["pair_id"]), []).append(member)
    if set(by_pair) != {str(pair["pair_id"]) for pair in pairs}:
        raise ValueError("pairs and pair_members disagree on pair_id")
    samples_by_pair: dict[str, list[Mapping[str, Any]]] = {}
    sample_uids: set[str] = set()
    sample_pair_ids: set[int] = set()
    for sample in aligned_samples:
        if not isinstance(sample, Mapping):
            raise ValueError("aligned sample must be a mapping")
        sample_required = {
            "sample_pair_uid",
            "branch_pair_uid",
            "physical_branch_pair_uid",
            "branch_pair_id",
            "base_group_id",
            "shared_base_seed",
            "task_id",
            "episode_id",
            "pair_id",
            "event_index",
            "phase_index",
            "phase",
            "progress_bin",
            "base_phase_progress",
            "changed_phase_progress",
            "phase_progress_delta",
            "non_intervention_scene_fingerprint",
            "scene_nuisance_hash",
            "task_context_hash",
            "role_schema_hash",
            "assignment_provenance",
            "intervention_axis",
            "intervention_direction",
            "intervention_axis_name",
            "intervention_direction_name",
            "intervention_kind",
            "action_horizon",
            "expert_action_offset",
            "tail_padding_used",
            "members",
        }
        if not sample_required <= set(sample):
            raise ValueError(
                f"Aligned sample is missing fields: {sample_required - set(sample)}"
            )
        if scientific_v2 and not {
            "estimand",
            "primary_eligible",
            "anchor_stage",
        } <= set(sample):
            raise ValueError("Scientific v2 aligned sample lacks estimand/anchor fields")
        if (
            sample.get("task_id") != manifest_task_name
            or sample.get("shared_base_seed") != manifest_seed
            or sample.get("episode_id") != manifest_seed
        ):
            raise ValueError("Aligned sample task/seed identity disagrees with manifest")
        sample_uid = str(sample["sample_pair_uid"])
        if sample_uid in sample_uids:
            raise ValueError(f"Duplicate sample_pair_uid: {sample_uid}")
        sample_uids.add(sample_uid)
        sample_pair_id = int(sample["pair_id"])
        if sample_pair_id in sample_pair_ids:
            raise ValueError(f"Duplicate aligned pair_id: {sample_pair_id}")
        sample_pair_ids.add(sample_pair_id)
        samples_by_pair.setdefault(
            str(sample["physical_branch_pair_uid"]), []
        ).append(sample)
    if set(samples_by_pair) != {str(pair["pair_uid"]) for pair in pairs}:
        raise ValueError("Every branch pair must have aligned samples")

    changed_plan_ids: list[str] = []
    base_plan_id: str | None = None
    for pair in pairs:
        pair_id = str(pair["pair_id"])
        members = sorted(by_pair[pair_id], key=lambda item: int(item["pair_member"]))
        if [int(item["pair_member"]) for item in members] != [0, 1]:
            raise ValueError(f"{pair_id} must have pair_member 0 and 1")
        base, changed = members
        if (
            pair.get("base_branch") != "base"
            or base.get("branch_id") != "base"
            or pair.get("intervention_branch") != changed.get("branch_id")
        ):
            raise ValueError(f"{pair_id} pair branch/member identities disagree")
        if int(pair["pair_id"]) != _numeric_pair_id(str(pair["pair_uid"])):
            raise ValueError(f"{pair_id} is not the stable hash of pair_uid")
        if pair.get("branch_pair_uid") != pair.get("pair_uid"):
            raise ValueError(f"{pair_id} branch_pair_uid must equal pair_uid")
        if pair.get("members") != members:
            raise ValueError(f"{pair_id} nested members disagree with pair_members")
        if (
            base["intervention_kind"] != "base"
            or bool(base["intervention_applied"])
            or base["role_delta_xyz_actual"] != []
        ):
            raise ValueError(f"{pair_id} has an invalid base member")
        changed_kind = str(changed["intervention_kind"])
        if pair.get("intervention_kind") != changed_kind:
            raise ValueError(f"{pair_id} pair-level intervention kind mismatch")
        if scientific_v2:
            changed_branch_id = str(pair.get("intervention_branch", ""))
            if changed_branch_id not in branch_payload_by_id:
                raise ValueError(f"{pair_id} references an unknown intervention branch")
            try:
                recomputed_nuisance_audit = _audit_pair_nuisance(
                    BranchResult(**dict(branch_payload_by_id["base"])),
                    BranchResult(**dict(branch_payload_by_id[changed_branch_id])),
                )
            except TypeError as error:
                raise ValueError(f"{pair_id} has an invalid branch snapshot schema") from error
            if pair.get("nuisance_diff_audit") != recomputed_nuisance_audit:
                raise ValueError(f"{pair_id} nuisance allow-list/diff audit mismatch")
            if changed.get("role_delta_xyz_actual") != branch_payload_by_id[
                changed_branch_id
            ].get("role_delta_xyz_actual"):
                raise ValueError(f"{pair_id} pair member measured delta differs from branch")
        if changed_kind == SHAM_INTERVENTION_KIND:
            if bool(changed["intervention_applied"]) or changed["role_delta_xyz_actual"] != []:
                raise ValueError(f"{pair_id} has an invalid geometry-preserving sham")
            if (
                int(changed["intervention_axis"]) != -1
                or float(changed["intervention_direction"]) != 0.0
                or changed["intervention_axis_name"] is not None
                or changed["intervention_direction_name"] is not None
            ):
                raise ValueError(f"{pair_id} sham must declare axis=-1/direction=0")
        elif changed_kind in PHYSICAL_INTERVENTION_KINDS:
            if not bool(changed["intervention_applied"]) or not changed["role_delta_xyz_actual"]:
                raise ValueError(f"{pair_id} has an invalid physical intervention")
            axis = int(changed["intervention_axis"])
            direction = float(changed["intervention_direction"])
            if changed_kind == "mirror_lr":
                mirror_payload = branch_payload_by_id.get(str(changed["branch_id"]), {})
                mirror_intervention = mirror_payload.get("intervention")
                if (
                    axis,
                    direction,
                    changed["intervention_axis_name"],
                    changed["intervention_direction_name"],
                ) != (0, -1.0, "x", "reflection"):
                    raise ValueError(f"{pair_id} mirror must declare 0/-1 and x/reflection")
                if scientific_v2 and (
                    not isinstance(mirror_intervention, Mapping)
                    or mirror_intervention.get("intervention_id")
                    != changed.get("branch_id")
                    or mirror_intervention.get("kind") != "MIRROR"
                ):
                    raise ValueError(
                        f"{pair_id} embedded mirror intervention identity mismatch"
                    )
            else:
                expected_axis_name = ("x", "y", "z")[axis] if axis in {0, 1, 2} else None
                expected_direction_name = (
                    "positive" if direction == 1.0 else "negative" if direction == -1.0 else None
                )
                if (
                    axis not in {0, 1, 2}
                    or direction not in {-1.0, 1.0}
                    or changed["intervention_axis_name"] != expected_axis_name
                    or changed["intervention_direction_name"] != expected_direction_name
                ):
                    raise ValueError(f"{pair_id} shift has invalid axis or direction")
                if scientific_v2:
                    _validate_measured_translation(
                        pair_id=pair_id,
                        branch_payload=branch_payload_by_id[changed_branch_id],
                        changed_member=changed,
                        axis=axis,
                        direction=direction,
                    )
                else:
                    for role_delta in changed["role_delta_xyz_actual"]:
                        delta = np.asarray(
                            role_delta.get("delta_xyz_actual"), dtype=np.float64
                        )
                        if delta.shape != (3,) or not np.isfinite(delta).all():
                            raise ValueError(
                                f"{pair_id} has an invalid measured role delta"
                            )
                        if abs(delta[axis]) <= 1e-6 or not np.isclose(
                            delta[axis], direction * abs(delta[axis]), atol=1e-7
                        ):
                            raise ValueError(
                                f"{pair_id} measured role delta has the wrong sign"
                            )
                        if np.max(np.abs(np.delete(delta, axis))) > 1e-6:
                            raise ValueError(
                                f"{pair_id} measured role delta changes another axis"
                            )
        else:
            raise ValueError(f"{pair_id} has unknown changed kind {changed_kind!r}")
        for member in members:
            if int(member["schema_version"]) != 1 or member["provenance"] != ORACLE_PROVENANCE:
                raise ValueError(f"{pair_id} has an unknown schema/provenance")
            if member.get("task_id") != manifest_task_name:
                raise ValueError(f"{pair_id} pair member task_id disagrees with manifest")
            if not bool(member["expert_replanned"]):
                raise ValueError(f"{pair_id} contains a non-replanned expert member")
            if member["replan_provenance"] != REPLAN_PROVENANCE:
                raise ValueError(f"{pair_id} has unknown replan provenance")
            if member["need_plan"] is not True:
                raise ValueError(f"{pair_id} contains need_plan != true")
            if member["official_expert_entrypoint"] != "play_once":
                raise ValueError(f"{pair_id} did not use the official play_once expert")
            if member["action_path_reused"] is not False:
                raise ValueError(f"{pair_id} member reused an action path")
            if int(member["shared_base_seed"]) != shared_seed or int(member["episode_id"]) != shared_seed:
                raise ValueError(f"{pair_id} does not share the declared base seed")
            if member["base_group_id"] != base_group_id:
                raise ValueError(f"{pair_id} does not share base_group_id")
            if member["branch_pair_uid"] != pair["branch_pair_uid"]:
                raise ValueError(f"{pair_id} branch_pair_uid mismatch")
            if member["role_sidecar"] != (
                f"{member['branch_id']}/{expected_sidecar_directory}"
            ):
                raise ValueError(f"{pair_id} role-sidecar path/version mismatch")
            if member["non_intervention_scene_fingerprint"] != shared_scene:
                raise ValueError(f"{pair_id} starts from a different scene")
            if member["scene_nuisance_hash"] != shared_nuisance:
                raise ValueError(f"{pair_id} has another scene nuisance hash")
            if (
                member["task_context_hash"] != task_context_hash
                or member["role_schema_hash"] != role_schema_hash
                or member["assignment_provenance"]
                != expected_assignment_provenance
            ):
                raise ValueError(f"{pair_id} context/schema/assignment provenance mismatch")
            if (
                member["intervention_axis"],
                member["intervention_direction"],
                member["intervention_axis_name"],
                member["intervention_direction_name"],
            ) != (
                pair["intervention_axis"],
                pair["intervention_direction"],
                pair["intervention_axis_name"],
                pair["intervention_direction_name"],
            ):
                raise ValueError(f"{pair_id} intervention direction metadata mismatch")
        if base["expert_plan_id"] == changed["expert_plan_id"]:
            raise ValueError(f"{pair_id} reused one expert plan across geometry")
        if base_plan_id is None:
            base_plan_id = str(base["expert_plan_id"])
        elif str(base["expert_plan_id"]) != base_plan_id:
            raise ValueError("Pairs in one task×seed group disagree on the base plan")
        changed_plan_ids.append(str(changed["expert_plan_id"]))
        if pair.get("action_path_reused") is not False:
            raise ValueError(f"{pair_id} must explicitly declare action_path_reused=false")
        if pair.get("same_seed") is not True or pair.get("same_non_intervention_scene") is not True:
            raise ValueError(f"{pair_id} lacks matched-scene declarations")
        if int(pair.get("shared_base_seed")) != shared_seed:
            raise ValueError(f"{pair_id} has a different shared_base_seed")
        if pair.get("base_group_id") != base_group_id:
            raise ValueError(f"{pair_id} has a different base_group_id")
        if pair.get("non_intervention_scene_fingerprint") != shared_scene:
            raise ValueError(f"{pair_id} pair-level scene fingerprint mismatch")
        if (
            pair.get("scene_nuisance_hash") != shared_nuisance
            or pair.get("task_context_hash") != task_context_hash
            or pair.get("role_schema_hash") != role_schema_hash
            or pair.get("assignment_provenance")
            != expected_assignment_provenance
        ):
            raise ValueError(f"{pair_id} pair-level context contract mismatch")
        pair_samples = samples_by_pair[str(pair["pair_uid"])]
        if scientific_v2:
            initial_samples = [
                sample
                for sample in pair_samples
                if sample.get("estimand") == "initial_state_layout_response"
            ]
            if len(initial_samples) != 1:
                raise ValueError(f"{pair_id} requires exactly one frame0 initial estimand")
        if int(pair.get("action_horizon", -1)) != action_horizon:
            raise ValueError(f"{pair_id} pair action_horizon mismatch")
        if int(pair.get("expert_action_offset", -1)) != expert_action_offset:
            raise ValueError(f"{pair_id} pair expert_action_offset mismatch")
        if pair.get("alignment_progress_bins") != alignment_progress_bins:
            raise ValueError(f"{pair_id} pair alignment_progress_bins mismatch")
        if pair.get("tail_padding_allowed") is not False:
            raise ValueError(f"{pair_id} pair must prohibit tail padding")
        if int(pair.get("aligned_sample_count", -1)) != len(pair_samples):
            raise ValueError(f"{pair_id} aligned_sample_count mismatch")
        if scientific_v2 and (
            int(pair.get("initial_response_sample_count", -1)) != 1
            or int(pair.get("auxiliary_trajectory_sample_count", -1))
            != len(pair_samples) - 1
        ):
            raise ValueError(f"{pair_id} initial/auxiliary sample counts mismatch")
        for sample in pair_samples:
            if (
                int(sample["action_horizon"]) != action_horizon
                or int(sample["expert_action_offset"]) != expert_action_offset
                or sample["tail_padding_used"] is not False
            ):
                raise ValueError(f"{pair_id} aligned sample uses an invalid action chunk")
            if int(sample["shared_base_seed"]) != shared_seed:
                raise ValueError(f"{pair_id} aligned sample has another seed")
            if int(sample["episode_id"]) != shared_seed:
                raise ValueError(f"{pair_id} aligned sample has another episode")
            if sample["base_group_id"] != base_group_id:
                raise ValueError(f"{pair_id} aligned sample has another base group")
            if sample["physical_branch_pair_uid"] != pair["branch_pair_uid"]:
                raise ValueError(f"{pair_id} aligned sample has another physical branch")
            if int(sample["branch_pair_id"]) != int(pair["pair_id"]):
                raise ValueError(f"{pair_id} aligned sample has another branch id")
            if sample["branch_pair_uid"] != sample["sample_pair_uid"]:
                raise ValueError(f"{pair_id} aligned sample uid contract is invalid")
            if int(sample["pair_id"]) != _numeric_pair_id(
                str(sample["sample_pair_uid"])
            ):
                raise ValueError(f"{pair_id} aligned sample pair_id is not stable")
            if sample["intervention_kind"] != changed_kind:
                raise ValueError(f"{pair_id} aligned sample has another intervention")
            if (
                sample["intervention_axis"],
                sample["intervention_direction"],
                sample["intervention_axis_name"],
                sample["intervention_direction_name"],
            ) != (
                pair["intervention_axis"],
                pair["intervention_direction"],
                pair["intervention_axis_name"],
                pair["intervention_direction_name"],
            ):
                raise ValueError(f"{pair_id} aligned sample has another direction")
            if sample["non_intervention_scene_fingerprint"] != shared_scene:
                raise ValueError(f"{pair_id} aligned sample has another scene")
            if (
                sample["scene_nuisance_hash"] != shared_nuisance
                or sample["task_context_hash"] != task_context_hash
                or sample["role_schema_hash"] != role_schema_hash
                or sample["assignment_provenance"]
                != expected_assignment_provenance
            ):
                raise ValueError(f"{pair_id} aligned sample has another context")
            event_index = int(sample["event_index"])
            phase_index = int(sample["phase_index"])
            if float(sample["phase"]) != float(phase_index):
                raise ValueError(f"{pair_id} aligned sample phase/index disagree")
            progress_bin = int(sample["progress_bin"])
            estimand = sample.get("estimand") if scientific_v2 else None
            if event_index < 0 or phase_index < 0:
                raise ValueError(f"{pair_id} aligned sample has invalid alignment indices")
            if scientific_v2:
                if estimand == "initial_state_layout_response":
                    frame0_crosses_event = any(
                        member.get("action_chunk_crosses_event") is True
                        for member in sample.get("members", [])
                        if isinstance(member, Mapping)
                    )
                    expected_primary = (
                        str(sample["task_id"]) in PRIMARY_SCIENTIFIC_TASKS
                        and changed_kind in CORE_CHANGED_BRANCH_KINDS
                        and not frame0_crosses_event
                    )
                    if (
                        sample.get("anchor_stage")
                        != "rollout_frame0_post_common_settle_pre_action"
                        or bool(sample.get("primary_eligible")) != expected_primary
                    ):
                        raise ValueError(f"{pair_id} initial estimand eligibility is invalid")
                elif estimand == "trajectory_total_effect_auxiliary":
                    if (
                        progress_bin not in alignment_progress_bins
                        or sample.get("primary_eligible") is not False
                        or sample.get("anchor_stage")
                        != "semantic_event_progress_alignment"
                    ):
                        raise ValueError(f"{pair_id} auxiliary estimand metadata is invalid")
                else:
                    raise ValueError(f"{pair_id} has unknown estimand {estimand!r}")
            elif progress_bin not in alignment_progress_bins:
                raise ValueError(f"{pair_id} legacy sample uses an unregistered bin")
            sample_members = sample["members"]
            if not isinstance(sample_members, list) or len(sample_members) != 2:
                raise ValueError(f"{pair_id} aligned sample needs exactly two members")
            sample_members = sorted(
                sample_members, key=lambda item: int(item["pair_member"])
            )
            if [int(item["pair_member"]) for item in sample_members] != [0, 1]:
                raise ValueError(f"{pair_id} sample member labels must be 0/1")
            for sample_member in sample_members:
                sample_member_required = {
                    "schema_version",
                    "provenance",
                    "sample_id",
                    "sample_pair_uid",
                    "branch_pair_uid",
                    "physical_branch_pair_uid",
                    "branch_pair_id",
                    "base_group_id",
                    "shared_base_seed",
                    "task_id",
                    "episode_id",
                    "pair_id",
                    "pair_member",
                    "branch_id",
                    "intervention_kind",
                    "expert_replanned",
                    "expert_plan_id",
                    "replan_provenance",
                    "need_plan",
                    "official_expert_entrypoint",
                    "action_path_reused",
                    "intervention_applied",
                    "role_delta_xyz_actual",
                    "trajectory_sha256",
                    "frame_index",
                    "action_horizon",
                    "expert_action_offset",
                    "action_chunk_start_frame",
                    "action_chunk_end_exclusive",
                    "action_chunk_complete",
                    "tail_padding_used",
                    "branch_num_role_frames",
                    "event_index",
                    "phase_index",
                    "phase",
                    "phase_progress",
                    "progress_bin",
                    "non_intervention_scene_fingerprint",
                    "scene_nuisance_hash",
                    "task_context_hash",
                    "role_schema_hash",
                    "assignment_provenance",
                    "intervention_axis",
                    "intervention_direction",
                    "intervention_axis_name",
                    "intervention_direction_name",
                    "role_sidecar",
                }
                if not isinstance(sample_member, Mapping):
                    raise ValueError(f"{pair_id} aligned member must be a mapping")
                missing_sample_member = sample_member_required - set(sample_member)
                if missing_sample_member:
                    raise ValueError(
                        f"{pair_id} aligned member is missing fields: "
                        f"{missing_sample_member}"
                    )
                if scientific_v2:
                    v2_action_fields = {
                        "raw_move_index",
                        "action_chunk_event_index",
                        "action_chunk_crosses_event",
                        "action_chunk_event_transition_count",
                        "action_event_contract_source",
                    }
                    missing_v2 = v2_action_fields - set(sample_member)
                    if missing_v2:
                        raise ValueError(
                            f"{pair_id} v2 aligned member lacks action-event fields: "
                            f"{missing_v2}"
                        )
                    action_events = np.asarray(
                        sample_member["action_chunk_event_index"], dtype=np.int64
                    )
                    if action_events.shape != (action_horizon,) or bool(
                        (action_events < 0).any()
                    ):
                        raise ValueError(
                            f"{pair_id} v2 action-chunk event indices are incomplete"
                        )
                    action_event_timeline = np.concatenate(
                        (np.asarray([event_index], dtype=np.int64), action_events)
                    )
                    transitions = int(
                        np.count_nonzero(np.diff(action_event_timeline))
                    )
                    if (
                        int(sample_member["raw_move_index"]) != event_index
                        or int(sample_member["action_chunk_event_transition_count"])
                        != transitions
                        or bool(sample_member["action_chunk_crosses_event"])
                        != (transitions > 0)
                        or sample_member["action_event_contract_source"]
                        != f"{expected_sidecar_directory}/frames.npz"
                    ):
                        raise ValueError(
                            f"{pair_id} v2 action-event metadata is inconsistent"
                        )
                if (
                    int(sample_member["event_index"]) != event_index
                    or int(sample_member["phase_index"]) != phase_index
                    or float(sample_member["phase"]) != float(phase_index)
                    or int(sample_member["progress_bin"]) != progress_bin
                ):
                    raise ValueError(f"{pair_id} aligned sample mixes event/progress")
                frame_index = int(sample_member["frame_index"])
                branch_id = str(sample_member["branch_id"])
                expected_frames = branch_lengths.get(branch_id)
                if expected_frames is None:
                    raise ValueError(f"{pair_id} sample references unknown branch {branch_id}")
                if sample_member["role_sidecar"] != (
                    f"{branch_id}/{expected_sidecar_directory}"
                ):
                    raise ValueError(f"{pair_id} aligned role-sidecar path mismatch")
                if (
                    int(sample_member["action_horizon"]) != action_horizon
                    or int(sample_member["expert_action_offset"])
                    != expert_action_offset
                    or int(sample_member["action_chunk_start_frame"])
                    != frame_index + expert_action_offset
                    or int(sample_member["action_chunk_end_exclusive"])
                    != frame_index + expert_action_offset + action_horizon
                    or sample_member["action_chunk_complete"] is not True
                    or sample_member["tail_padding_used"] is not False
                    or int(sample_member["branch_num_role_frames"])
                    != expected_frames
                    or frame_index < 0
                    or frame_index + action_horizon >= expected_frames
                ):
                    raise ValueError(
                        f"{pair_id} sample member lacks a native complete "
                        f"{action_horizon}-step action chunk"
                    )
                if scientific_v2:
                    if (
                        sample_member.get("estimand") != estimand
                        or sample_member.get("primary_eligible")
                        != sample.get("primary_eligible")
                        or sample_member.get("anchor_stage")
                        != sample.get("anchor_stage")
                        or (
                            estimand == "initial_state_layout_response"
                            and frame_index != 0
                        )
                    ):
                        raise ValueError(f"{pair_id} member estimand/frame0 contract mismatch")
                if (
                    int(sample_member["schema_version"]) != 1
                    or sample_member["provenance"] != ORACLE_PROVENANCE
                ):
                    raise ValueError(f"{pair_id} sample member has unknown provenance")
                progress = float(sample_member["phase_progress"])
                if not 0.0 <= progress <= 1.0:
                    raise ValueError(f"{pair_id} has invalid phase_progress")
                expected_bin = min(int(progress * 10.0), 9)
                if expected_bin != progress_bin:
                    raise ValueError(f"{pair_id} phase_progress/bin disagree")
                if sample_member["non_intervention_scene_fingerprint"] != shared_scene:
                    raise ValueError(f"{pair_id} sample member has another scene")
                if (
                    sample_member["intervention_axis"],
                    sample_member["intervention_direction"],
                    sample_member["intervention_axis_name"],
                    sample_member["intervention_direction_name"],
                ) != (
                    pair["intervention_axis"],
                    pair["intervention_direction"],
                    pair["intervention_axis_name"],
                    pair["intervention_direction_name"],
                ):
                    raise ValueError(f"{pair_id} sample member has another direction")
                if (
                    int(sample_member["shared_base_seed"]) != shared_seed
                    or int(sample_member["episode_id"]) != shared_seed
                    or sample_member.get("task_id") != manifest_task_name
                    or sample_member["base_group_id"] != base_group_id
                    or sample_member["branch_pair_uid"]
                    != sample["branch_pair_uid"]
                    or sample_member["physical_branch_pair_uid"]
                    != pair["branch_pair_uid"]
                    or int(sample_member["branch_pair_id"])
                    != int(pair["pair_id"])
                    or int(sample_member["pair_id"]) != int(sample["pair_id"])
                    or sample_member["sample_pair_uid"]
                    != sample["sample_pair_uid"]
                ):
                    raise ValueError(f"{pair_id} sample member has another group")
                if (
                    sample_member["scene_nuisance_hash"] != shared_nuisance
                    or sample_member["task_context_hash"] != task_context_hash
                    or sample_member["role_schema_hash"] != role_schema_hash
                    or sample_member["assignment_provenance"]
                    != expected_assignment_provenance
                ):
                    raise ValueError(f"{pair_id} sample member has another context")
                branch_record = members[int(sample_member["pair_member"])]
                for field in (
                    "branch_id",
                    "intervention_kind",
                    "expert_replanned",
                    "expert_plan_id",
                    "replan_provenance",
                    "need_plan",
                    "official_expert_entrypoint",
                    "action_path_reused",
                    "intervention_applied",
                    "role_delta_xyz_actual",
                    "trajectory_sha256",
                ):
                    if sample_member[field] != branch_record[field]:
                        raise ValueError(
                            f"{pair_id} sample member disagrees on {field}"
                        )
            actual_delta = abs(
                float(sample_members[0]["phase_progress"])
                - float(sample_members[1]["phase_progress"])
            )
            if actual_delta > 0.100001 or not np.isclose(
                actual_delta, float(sample["phase_progress_delta"]), atol=1e-7
            ):
                raise ValueError(f"{pair_id} sample progress alignment is invalid")
    if scientific_v2:
        core_initial_samples = [
            sample
            for sample in aligned_samples
            if sample.get("estimand") == "initial_state_layout_response"
            and sample.get("intervention_kind") in CORE_CHANGED_BRANCH_KINDS
        ]
        expected_primary_causal_eligible = (
            len(core_initial_samples) == len(CORE_CHANGED_BRANCH_KINDS)
            and all(
                sample.get("primary_eligible") is True
                for sample in core_initial_samples
            )
        )
        if manifest.get("primary_causal_eligible") is not (
            expected_primary_causal_eligible
        ):
            raise ValueError(
                "Scientific v2 primary_causal_eligible disagrees with frame0 "
                "event-boundary metadata"
            )
    if len(set(changed_plan_ids)) != len(changed_plan_ids):
        raise ValueError("Changed branches reused an expert plan id")
    if base_plan_id in set(changed_plan_ids):
        raise ValueError("A changed branch reused the base expert plan id")


def preflight(
    robotwin_root: str | Path,
    *,
    task_names: Sequence[str] = PRIMARY_SCIENTIFIC_TASKS,
    task_config: str = DEFAULT_TASK_CONFIG,
) -> dict[str, Any]:
    root = Path(robotwin_root).resolve()
    errors: list[str] = []
    task_reports: dict[str, Any] = {}
    sapien_present = importlib.util.find_spec("sapien") is not None
    renderer_report: dict[str, Any] = {
        "ready": False,
        "error": None,
    }
    if not sapien_present:
        errors.append("Python module 'sapien' is unavailable in the active environment")
        renderer_report["error"] = "Python module 'sapien' is unavailable"
    else:
        try:
            renderer_report.update(
                inspect_sapien_renderer(Path(sys.executable), timeout=45)
            )
            renderer_report["ready"] = True
        except Exception as error:
            renderer_report["error"] = f"{type(error).__name__}: {error}"
            errors.append(
                "RoboTwin requires a hardware NVIDIA Vulkan renderer and RT "
                f"camera path: {renderer_report['error']}"
            )
    try:
        ffmpeg_report: dict[str, Any] = inspect_ffmpeg()
    except Exception as error:
        ffmpeg_report = {
            "ready": False,
            "error": f"{type(error).__name__}: {error}",
        }
        errors.append(
            "RoboTwin HDF5/video merge requires ffmpeg: "
            f"{ffmpeg_report['error']}"
        )
    else:
        ffmpeg_report["ready"] = True
    config_path = root / "task_config" / f"{task_config}.yml"
    pointcloud_required = False
    if not config_path.is_file():
        errors.append(f"Missing task config: {config_path}")
    else:
        try:
            with config_path.open("r", encoding="utf-8") as handle:
                preflight_config = yaml.safe_load(handle)
            pointcloud_required = bool(
                (preflight_config or {}).get("data_type", {}).get(
                    "pointcloud", False
                )
            )
        except Exception as error:
            errors.append(
                f"Could not parse task config {config_path}: "
                f"{type(error).__name__}: {error}"
            )
    embodiment = root / "assets" / "embodiments" / "aloha-agilex" / "config.yml"
    if not embodiment.is_file():
        errors.append(f"Missing Aloha embodiment: {embodiment}")
    planner_modules: dict[str, dict[str, Any]] = {}
    planner_module_requirements = {
        "curobo": (True, "curobo.wrap.reacher.motion_gen"),


        "pytorch3d": (pointcloud_required, "pytorch3d.ops"),
    }
    for module_name, (
        module_required,
        import_probe,
    ) in planner_module_requirements.items():
        module_report: dict[str, Any] = {
            "module": module_name,
            "import_probe": import_probe,
            "required": module_required,
            "present": importlib.util.find_spec(module_name) is not None,
            "importable": False,
            "error": None,
        }
        if module_report["present"]:
            try:
                importlib.import_module(import_probe)
                module_report["importable"] = True
            except Exception as error:
                module_report["error"] = f"{type(error).__name__}: {error}"
        else:
            module_report["error"] = "module not found"
        if module_required and not module_report["importable"]:
            errors.append(
                f"Fresh expert replanning requires importable {module_name}: "
                f"{module_report['error']}"
            )
        planner_modules[module_name] = module_report
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
    except Exception as error:
        cuda_available = False
        errors.append(f"Could not audit CUDA for CuRobo: {type(error).__name__}: {error}")
    if not cuda_available:
        errors.append("Fresh CuRobo expert replanning requires a visible CUDA device")
    planner_config_paths = [
        root
        / "assets"
        / "embodiments"
        / "aloha-agilex"
        / f"curobo_{side}.yml"
        for side in ("left", "right")
    ]
    missing_planner_configs = [
        str(path) for path in planner_config_paths if not path.is_file()
    ]
    if missing_planner_configs:
        errors.append(
            "Missing generated Aloha CuRobo configs; run RoboTwin's "
            "script/update_embodiment_config_path.py: "
            f"{missing_planner_configs}"
        )
    strict_planner_audit: dict[str, Any] = {
        "source_pin": None,
        "configs": None,
        "cuda_runtime": None,
        "ready": False,
        "error": None,
    }
    if not missing_planner_configs:
        try:
            strict_planner_audit["source_pin"] = inspect_curobo_source(root)
            strict_planner_audit["configs"] = inspect_planner_configs(root)
            strict_planner_audit["cuda_runtime"] = inspect_planner_runtime(
                Path(sys.executable), root
            )
            strict_planner_audit["ready"] = True
        except Exception as error:
            strict_planner_audit["error"] = (
                f"{type(error).__name__}: {error}"
            )
            errors.append(
                "Strict ALOHA/cuRobo planner readiness failed: "
                f"{strict_planner_audit['error']}"
            )
    for task_name in task_names:
        try:
            role_schema(task_name)
        except Exception as error:
            errors.append(f"{task_name}: {error}")
        task_path = root / "envs" / f"{task_name}.py"
        required = PILOT_REQUIRED_OBJECT_BUNDLES.get(task_name)
        if required is None:
            errors.append(f"No object-bundle contract for {task_name}")
            required = ()
        missing = [
            bundle
            for bundle in required
            if not (root / "assets" / "objects" / bundle).is_dir()
        ]
        if not task_path.is_file():
            errors.append(f"Missing task source: {task_path}")
        if missing:
            errors.append(f"{task_name}: missing object bundles {missing}")
        task_reports[task_name] = {
            "task_source": str(task_path),
            "task_source_present": task_path.is_file(),
            "required_object_bundles": list(required),
            "missing_object_bundles": missing,
            "ready": task_path.is_file() and not missing,
        }
    return {
        "format": PAIR_FORMAT,
        "robotwin_root": str(root),
        "task_config": str(config_path),
        "tasks": task_reports,
        "fresh_expert_planner": {
            "modules": planner_modules,
            "cuda_available": cuda_available,
            "planner_configs": [str(path) for path in planner_config_paths],
            "missing_planner_configs": missing_planner_configs,
            "strict_audit": strict_planner_audit,
            "ready": (
                all(
                    not report["required"] or report["importable"]
                    for report in planner_modules.values()
                )
                and cuda_available
                and not missing_planner_configs
                and strict_planner_audit["ready"]
            ),
        },
        "ffmpeg": ffmpeg_report,
        "renderer": renderer_report,
        "ready": not errors,
        "errors": errors,
        "real_pilot_generated": False,
    }


def _load_runtime_config(
    robotwin_root: Path, *, task_name: str, task_config: str
) -> dict[str, Any]:
    config_path = robotwin_root / "task_config" / f"{task_config}.yml"
    with config_path.open("r", encoding="utf-8") as handle:
        args = yaml.safe_load(handle)
    if not isinstance(args, dict):
        raise ValueError(f"Expected a mapping in {config_path}")
    embodiment_names = args.get("embodiment")
    if not isinstance(embodiment_names, list):
        raise ValueError("RoboTwin config embodiment must be a list")
    with (robotwin_root / "task_config" / "_embodiment_config.yml").open(
        "r", encoding="utf-8"
    ) as handle:
        embodiment_map = yaml.safe_load(handle)

    def robot_file(name: str) -> str:
        try:
            value = embodiment_map[name]["file_path"]
        except Exception as error:
            raise ValueError(f"Unknown embodiment {name!r}") from error
        if not value:
            raise ValueError(f"Embodiment {name!r} has no file_path")
        return str(value)

    if len(embodiment_names) == 1:
        args["left_robot_file"] = robot_file(embodiment_names[0])
        args["right_robot_file"] = robot_file(embodiment_names[0])
        args["dual_arm_embodied"] = True
        args["embodiment_name"] = str(embodiment_names[0])
    elif len(embodiment_names) == 3:
        args["left_robot_file"] = robot_file(embodiment_names[0])
        args["right_robot_file"] = robot_file(embodiment_names[1])
        args["embodiment_dis"] = embodiment_names[2]
        args["dual_arm_embodied"] = False
        args["embodiment_name"] = f"{embodiment_names[0]}+{embodiment_names[1]}"
    else:
        raise ValueError("Embodiment must have either one or three entries")

    def embodiment_config(robot_path: str) -> dict[str, Any]:
        path = (robotwin_root / robot_path).resolve()
        with (path / "config.yml").open("r", encoding="utf-8") as handle:
            return yaml.safe_load(handle)

    args["left_embodiment_config"] = embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = embodiment_config(args["right_robot_file"])
    args["task_name"] = task_name
    args["task_config"] = task_config
    args["need_plan"] = True
    args["save_data"] = True
    args["collect_data"] = True

    for forbidden in ("left_joint_path", "right_joint_path", "use_seed"):
        args.pop(forbidden, None)
    return args


@contextmanager
def _working_directory(path: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _task_factory(robotwin_root: Path, task_name: str) -> Callable[[], Any]:
    root_string = str(robotwin_root)
    if root_string not in sys.path:
        sys.path.insert(0, root_string)

    def create() -> Any:
        module = importlib.import_module(f"envs.{task_name}")
        return getattr(module, task_name)()

    return create


def _require_valid_initial_roles(task: Any, task_name: str) -> None:
    frame = capture_role_frame(task, task_name, event_index=0)
    if frame["errors"]:
        raise RuntimeError(
            "Initial role resolution failed; do not collect a partial sidecar: "
            + "; ".join(frame["errors"])
        )


def collect_expert_branch(
    *,
    task_factory: Callable[[], Any],
    task_name: str,
    config: Mapping[str, Any],
    seed: int,
    branch_id: str,
    output_dir: Path,
    intervention: PhysicalIntervention | None,
    branch_kind: str | None = None,
    planned_order_index: int | None = None,
    actual_attempt_index: int | None = None,
    branch_order_protocol: str = BRANCH_ORDER_PROTOCOL,
) -> BranchResult:
    """Run a fresh official expert for one base, sham, or physical branch."""

    if not isinstance(branch_order_protocol, str) or not branch_order_protocol:
        raise ValueError("branch_order_protocol must be a non-empty string")

    if intervention is None:
        resolved_branch_kind = "base" if branch_kind is None else branch_kind
        if resolved_branch_kind not in {"base", SHAM_INTERVENTION_KIND}:
            raise ValueError(
                "A geometry-preserving branch must be base or sham_replan, got "
                f"{resolved_branch_kind!r}"
            )
    else:
        resolved_branch_kind = _intervention_kind_label(intervention)
        if branch_kind not in (None, resolved_branch_kind):
            raise ValueError(
                f"branch_kind={branch_kind!r} disagrees with {resolved_branch_kind!r}"
            )

    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite branch: {output_dir}")
    output_dir.mkdir(parents=True)
    task: Any | None = None
    invocation_id = str(uuid.uuid4())
    args = deepcopy(dict(config))
    args.update(
        {
            "task_name": task_name,
            "save_path": str(output_dir),
            "now_ep_num": 0,
            "seed": int(seed),
            "need_plan": True,
            "save_data": True,
        }
    )
    if "left_joint_path" in args or "right_joint_path" in args:
        raise ValueError(
            "Matched intervention collection forbids supplied joint paths; "
            "every branch must replan."
        )
    recorder = RoleFrameRecorder(task_name)
    intervention_audit: dict[str, Any] | None = None
    cache_removed = False
    failure_stage = "task_construction"
    try:
        task = task_factory()
        failure_stage = "task_setup"
        task.setup_demo(**args)
        if not bool(getattr(task, "need_plan", args["need_plan"])):
            raise RuntimeError("Fresh branch entered setup with need_plan=false")
        for path_name in ("left_joint_path", "right_joint_path"):
            existing_path = getattr(task, path_name, ())
            if existing_path is not None and len(existing_path) != 0:
                raise RuntimeError(
                    f"Fresh branch already contains {path_name}; refusing path reuse"
                )
        initial_frame = capture_role_frame(task, task_name, event_index=0)
        if initial_frame["errors"]:
            raise RuntimeError(
                "Initial role resolution failed; do not collect a partial branch: "
                + "; ".join(initial_frame["errors"])
            )
        initial_scene_fingerprint = scene_fingerprint(initial_frame)
        pre_operation_snapshot = role_snapshot(initial_frame)
        failure_stage = "pre_operation_nuisance_capture"
        pre_operation_nuisance = capture_nuisance_snapshot(
            task, task_name=task_name, config=config
        )
        if intervention is not None:
            failure_stage = "physical_intervention_apply"
            intervention_audit = apply_physical_intervention(
                task, task_name, intervention
            )


        failure_stage = "post_operation_check_stable"
        stable, unstable = task.check_stable()
        if not stable:
            raise PlannerTaskFailure(
                f"Post-operation scene is unstable for {task_name}/{branch_id}/"
                f"seed={seed}: {unstable}"
            )
        failure_stage = "post_settle_role_capture"
        post_settle_frame = capture_role_frame(task, task_name, event_index=0)
        if post_settle_frame["errors"]:
            raise RuntimeError(
                "Post-settle role resolution failed; do not collect a partial branch: "
                + "; ".join(post_settle_frame["errors"])
            )
        post_settle_snapshot = role_snapshot(post_settle_frame)
        failure_stage = "post_settle_nuisance_capture"
        post_settle_nuisance = capture_nuisance_snapshot(
            task, task_name=task_name, config=config
        )
        post_settle_role_delta = _role_snapshot_delta(
            initial_frame, post_settle_frame
        )
        post_settle_intervention_deltas = _post_settle_intervention_deltas(
            task, intervention_audit
        )
        if intervention_audit is not None:
            intervention_audit = {
                **intervention_audit,
                "post_settle_changes": post_settle_intervention_deltas,
                "settle_protocol": S0_SETTLE_PROTOCOL,
                "post_operation_check_stable_calls": 1,
            }
        recorder.attach(task)
        failure_stage = "official_expert_play_once"
        task.play_once()
        failure_stage = "planner_success_check"
        if not bool(getattr(task, "plan_success", False)):
            raise PlannerTaskFailure(
                f"Official expert planning failed for {task_name}/{branch_id}/seed={seed}"
            )
        failure_stage = "task_success_check"
        if not bool(task.check_success()):
            raise PlannerTaskFailure(
                f"Official expert rollout failed for {task_name}/{branch_id}/seed={seed}"
            )
        left_path = list(getattr(task, "left_joint_path", ()))
        right_path = list(getattr(task, "right_joint_path", ()))
        if not left_path and not right_path:
            raise RuntimeError("Official expert produced no joint trajectory")
        fingerprint = trajectory_fingerprint(left_path, right_path)
        failure_stage = "artifact_write"
        task.save_traj_data(0)
        task.merge_pkl_to_hdf5_video()
        sidecar_manifest = recorder.write(
            output_dir / ROLE_SIDECAR_DIRECTORY,
            seed=seed,
            branch_id=branch_id,
            intervention=intervention,
        )
        if sidecar_manifest["status"] != "complete":
            raise RuntimeError(
                f"Role sidecar contains invalid frames: {sidecar_manifest}"
            )
        task.remove_data_cache()
        cache_removed = True
        (
            intervention_axis,
            intervention_direction,
            intervention_axis_name,
            intervention_direction_name,
        ) = _intervention_axis_direction(intervention)
        result = BranchResult(
            branch_id=branch_id,
            seed=int(seed),
            task_name=task_name,
            expert_invocation_id=invocation_id,
            expert_plan_id=invocation_id,
            expert_replanned=True,
            replan_provenance=REPLAN_PROVENANCE,
            intervention_kind=resolved_branch_kind,
            intervention_applied=intervention is not None,
            role_delta_xyz_actual=post_settle_intervention_deltas,
            trajectory_sha256=fingerprint,
            num_role_frames=len(recorder.frames),
            non_intervention_scene_fingerprint=initial_scene_fingerprint,
            need_plan=True,
            official_expert_entrypoint="play_once",
            action_path_reused=False,
            intervention_axis=intervention_axis,
            intervention_direction=intervention_direction,
            intervention_axis_name=intervention_axis_name,
            intervention_direction_name=intervention_direction_name,
            intervention=None if intervention is None else asdict(intervention),
            intervention_audit=intervention_audit,
            collection_protocol_version=2,
            settle_protocol=S0_SETTLE_PROTOCOL,
            post_operation_check_stable_calls=1,
            post_operation_stable=True,
            post_operation_unstable_entities=_json_safe(unstable),
            pre_operation_snapshot=pre_operation_snapshot,
            pre_operation_snapshot_fingerprint=stable_fingerprint(
                pre_operation_snapshot
            ),
            post_settle_snapshot=post_settle_snapshot,
            post_settle_snapshot_fingerprint=stable_fingerprint(
                post_settle_snapshot
            ),
            post_settle_role_delta_xyz_actual=post_settle_role_delta,
            branch_order_protocol=str(branch_order_protocol),
            planned_order_index=planned_order_index,
            actual_attempt_index=actual_attempt_index,
            nuisance_capture_protocol=NUISANCE_CAPTURE_PROTOCOL,
            pre_operation_nuisance_snapshot=pre_operation_nuisance,
            pre_operation_nuisance_fingerprint=stable_fingerprint(
                pre_operation_nuisance
            ),
            post_settle_nuisance_snapshot=post_settle_nuisance,
            post_settle_nuisance_fingerprint=stable_fingerprint(
                post_settle_nuisance
            ),
        )
        _json_atomic(output_dir / "branch_manifest.json", asdict(result))
        return result
    except Exception as error:
        _annotate_collection_failure(error, failure_stage)
        raise
    finally:


        propagating_error = sys.exception()
        cleanup_errors: list[Exception] = []
        if task is not None:
            try:
                task.close_env(clear_cache=True)
            except Exception as cleanup_error:
                _annotate_collection_failure(cleanup_error, "cleanup")
                cleanup_errors.append(cleanup_error)


        cache = output_dir / ".cache"
        if not cache_removed and cache.is_dir():
            try:
                shutil.rmtree(cache)
            except Exception as cleanup_error:
                _annotate_collection_failure(cleanup_error, "cleanup")
                cleanup_errors.append(cleanup_error)
        if cleanup_errors:
            first_cleanup_error = cleanup_errors[0]
            for additional_error in cleanup_errors[1:]:
                first_cleanup_error.add_note(
                    "Additional cleanup failure suppressed: "
                    f"{type(additional_error).__name__}: {additional_error}"
                )
            if propagating_error is None:
                raise first_cleanup_error
            for cleanup_error in cleanup_errors:
                propagating_error.add_note(
                    "Cleanup failure suppressed while preserving the primary "
                    f"exception: {type(cleanup_error).__name__}: {cleanup_error}"
                )


Collector = Callable[..., BranchResult]


def _branch_sidecar_directory(branch: BranchResult) -> str:
    return (
        ROLE_SIDECAR_DIRECTORY
        if int(branch.collection_protocol_version) >= 2
        else LEGACY_ROLE_SIDECAR_DIRECTORY
    )


def _load_branch_timeline(
    group_root: Path, branch: BranchResult
) -> dict[str, np.ndarray]:
    directory = _branch_sidecar_directory(branch)
    path = group_root / branch.branch_id / directory / "frames.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing role timeline for matched alignment: {path}")
    required = ["event_index", "phase_index", "phase_progress", "progress_bin"]
    if int(branch.collection_protocol_version) >= 2:
        required.extend(
            [
                "raw_move_index",
                "action_chunk_event_index",
                "action_chunk_complete",
                "action_chunk_crosses_event",
                "action_chunk_event_transition_count",
            ]
        )
    with np.load(path, allow_pickle=False) as archive:
        missing = sorted(set(required) - set(archive.files))
        if missing:
            raise ValueError(f"{path} is missing alignment arrays: {missing}")
        timeline = {name: np.asarray(archive[name]).copy() for name in required}
    lengths = {value.shape[0] for value in timeline.values()}
    if len(lengths) != 1 or next(iter(lengths)) <= 0:
        raise ValueError(f"Invalid timeline lengths for {path}: {lengths}")
    return timeline


def _build_aligned_sample(
    *,
    task_name: str,
    seed: int,
    base_group_id: str,
    task_context_hash: str,
    role_schema_hash: str,
    physical_pair_uid: str,
    physical_pair_id: int,
    base: BranchResult,
    changed: BranchResult,
    base_timeline: Mapping[str, np.ndarray],
    changed_timeline: Mapping[str, np.ndarray],
    base_frame: int,
    changed_frame: int,
    uid_suffix: str,
    estimand: str,
    primary_eligible: bool,
    anchor_stage: str,
) -> dict[str, Any]:
    scientific_v2 = all(
        int(branch.collection_protocol_version) >= 2
        for branch in (base, changed)
    )
    assignment_provenance = (
        ASSIGNMENT_PROVENANCE
        if scientific_v2
        else LEGACY_ASSIGNMENT_PROVENANCE
    )
    scene_nuisance_hash = (
        str(base.pre_operation_nuisance_fingerprint)
        if scientific_v2
        else base.non_intervention_scene_fingerprint
    )
    base_event = int(base_timeline["event_index"][base_frame])
    changed_event = int(changed_timeline["event_index"][changed_frame])
    base_phase = int(base_timeline["phase_index"][base_frame])
    changed_phase = int(changed_timeline["phase_index"][changed_frame])
    base_bin = int(base_timeline["progress_bin"][base_frame])
    changed_bin = int(changed_timeline["progress_bin"][changed_frame])
    if (base_event, base_phase, base_bin) != (
        changed_event,
        changed_phase,
        changed_bin,
    ):
        raise ValueError(
            f"{physical_pair_uid}/{uid_suffix} mixes event/phase/bin: "
            f"base={(base_event, base_phase, base_bin)}, "
            f"changed={(changed_event, changed_phase, changed_bin)}"
        )
    base_progress = float(base_timeline["phase_progress"][base_frame])
    changed_progress = float(changed_timeline["phase_progress"][changed_frame])
    sample_pair_uid = f"{physical_pair_uid}:{uid_suffix}"
    sample_pair_id = _numeric_pair_id(sample_pair_uid)
    shared = {
        "branch_pair_uid": sample_pair_uid,
        "physical_branch_pair_uid": physical_pair_uid,
        "branch_pair_id": physical_pair_id,
        "base_group_id": base_group_id,
        "shared_base_seed": int(seed),
        "task_id": task_name,
        "episode_id": int(seed),
        "event_index": base_event,
        "phase_index": base_phase,
        "phase": float(base_phase),
        "progress_bin": base_bin,
        "non_intervention_scene_fingerprint": (
            base.non_intervention_scene_fingerprint
        ),
        "scene_nuisance_hash": scene_nuisance_hash,
        "task_context_hash": task_context_hash,
        "role_schema_hash": role_schema_hash,
        "assignment_provenance": assignment_provenance,
        "intervention_axis": changed.intervention_axis,
        "intervention_direction": changed.intervention_direction,
        "intervention_axis_name": changed.intervention_axis_name,
        "intervention_direction_name": changed.intervention_direction_name,
        "intervention_kind": changed.intervention_kind,
        "action_horizon": ACTION_HORIZON,
        "expert_action_offset": EXPERT_ACTION_OFFSET,
        "tail_padding_used": False,
        "estimand": estimand,
        "primary_eligible": bool(primary_eligible),
        "anchor_stage": anchor_stage,
    }
    members: list[dict[str, Any]] = []
    for pair_member, branch, timeline, frame_index, progress in (
        (0, base, base_timeline, base_frame, base_progress),
        (1, changed, changed_timeline, changed_frame, changed_progress),
    ):
        member = {
            **shared,
            "sample_id": f"{sample_pair_uid}:member{pair_member}",
            "schema_version": 1,
            "provenance": ORACLE_PROVENANCE,
            "sample_pair_uid": sample_pair_uid,
            "pair_id": sample_pair_id,
            "pair_member": pair_member,
            "branch_id": branch.branch_id,
            "intervention_kind": branch.intervention_kind,
            "expert_replanned": branch.expert_replanned,
            "expert_plan_id": branch.expert_plan_id,
            "replan_provenance": branch.replan_provenance,
            "need_plan": branch.need_plan,
            "official_expert_entrypoint": branch.official_expert_entrypoint,
            "action_path_reused": branch.action_path_reused,
            "intervention_applied": branch.intervention_applied,
            "role_delta_xyz_actual": branch.role_delta_xyz_actual,
            "trajectory_sha256": branch.trajectory_sha256,
            "frame_index": int(frame_index),
            "action_horizon": ACTION_HORIZON,
            "expert_action_offset": EXPERT_ACTION_OFFSET,
            "action_chunk_start_frame": int(frame_index + EXPERT_ACTION_OFFSET),
            "action_chunk_end_exclusive": int(
                frame_index + EXPERT_ACTION_OFFSET + ACTION_HORIZON
            ),
            "action_chunk_complete": True,
            "tail_padding_used": False,
            "branch_num_role_frames": int(branch.num_role_frames),
            "phase_progress": progress,
            "role_sidecar": (
                f"{branch.branch_id}/{_branch_sidecar_directory(branch)}"
            ),
        }
        if scientific_v2:
            member.update(
                {
                    "raw_move_index": int(timeline["raw_move_index"][frame_index]),
                    "action_chunk_event_index": np.asarray(
                        timeline["action_chunk_event_index"][frame_index],
                        dtype=np.int16,
                    ).tolist(),
                    "action_chunk_crosses_event": bool(
                        timeline["action_chunk_crosses_event"][frame_index]
                    ),
                    "action_chunk_event_transition_count": int(
                        timeline["action_chunk_event_transition_count"][frame_index]
                    ),
                    "action_event_contract_source": (
                        f"{_branch_sidecar_directory(branch)}/frames.npz"
                    ),
                }
            )
        members.append(member)
    return {
        **shared,
        "sample_pair_uid": sample_pair_uid,
        "pair_id": sample_pair_id,
        "base_phase_progress": base_progress,
        "changed_phase_progress": changed_progress,
        "phase_progress_delta": abs(base_progress - changed_progress),
        "members": members,
    }


def _aligned_pair_samples(
    *,
    group_root: Path,
    task_name: str,
    seed: int,
    base_group_id: str,
    task_context_hash: str,
    role_schema_hash: str,
    pair_uid: str,
    pair_id: int,
    base: BranchResult,
    changed: BranchResult,
) -> list[dict[str, Any]]:
    """Select one deterministic pair per shared event/progress bin."""

    base_timeline = _load_branch_timeline(group_root, base)
    changed_timeline = _load_branch_timeline(group_root, changed)
    scientific_v2 = all(
        int(branch.collection_protocol_version) >= 2
        for branch in (base, changed)
    )
    for branch, timeline in ((base, base_timeline), (changed, changed_timeline)):
        observed = len(timeline["event_index"])
        if observed != int(branch.num_role_frames):
            raise ValueError(
                f"{pair_uid}/{branch.branch_id} timeline length={observed} "
                f"disagrees with branch num_role_frames={branch.num_role_frames}"
            )
    base_events = set(np.asarray(base_timeline["event_index"]).tolist())
    changed_events = set(np.asarray(changed_timeline["event_index"]).tolist())
    if base_events != changed_events:
        raise ValueError(
            f"{pair_uid} has unmatched semantic events: "
            f"base={sorted(base_events)}, changed={sorted(changed_events)}"
        )
    samples: list[dict[str, Any]] = []
    if scientific_v2:
        frame0_crosses_event = any(
            bool(timeline["action_chunk_crosses_event"][0])
            for timeline in (base_timeline, changed_timeline)
        )
        for branch, timeline in ((base, base_timeline), (changed, changed_timeline)):
            if (
                int(branch.num_role_frames) <= ACTION_HORIZON
                or not bool(timeline["action_chunk_complete"][0])
            ):
                raise ValueError(
                    f"{pair_uid}/{branch.branch_id} lacks the required native "
                    "frame0 joint_action[1:17] response chunk"
                )
        samples.append(
            _build_aligned_sample(
                task_name=task_name,
                seed=seed,
                base_group_id=base_group_id,
                task_context_hash=task_context_hash,
                role_schema_hash=role_schema_hash,
                physical_pair_uid=pair_uid,
                physical_pair_id=pair_id,
                base=base,
                changed=changed,
                base_timeline=base_timeline,
                changed_timeline=changed_timeline,
                base_frame=0,
                changed_frame=0,
                uid_suffix="initial-frame000000",
                estimand="initial_state_layout_response",
                primary_eligible=(
                    task_name in PRIMARY_SCIENTIFIC_TASKS
                    and changed.intervention_kind in CORE_CHANGED_BRANCH_KINDS
                    and not frame0_crosses_event
                ),
                anchor_stage="rollout_frame0_post_common_settle_pre_action",
            )
        )
    for event_index in sorted(base_events):
        base_event = np.flatnonzero(base_timeline["event_index"] == event_index)
        changed_event = np.flatnonzero(
            changed_timeline["event_index"] == event_index
        )
        base_phases = set(base_timeline["phase_index"][base_event].tolist())
        changed_phases = set(changed_timeline["phase_index"][changed_event].tolist())
        if len(base_phases) != 1 or base_phases != changed_phases:
            raise ValueError(
                f"{pair_uid}/event={event_index} has inconsistent phase labels: "
                f"base={sorted(base_phases)}, changed={sorted(changed_phases)}"
            )
        phase_index = int(next(iter(base_phases)))
        # Unified action[t] is the next raw simulator state, so frame t needs


        base_event = base_event[
            base_event + ACTION_HORIZON < len(base_timeline["event_index"])
        ]
        changed_event = changed_event[
            changed_event + ACTION_HORIZON < len(changed_timeline["event_index"])
        ]
        if "action_chunk_complete" in base_timeline:
            base_event = base_event[
                base_timeline["action_chunk_complete"][base_event]
            ]
        if "action_chunk_complete" in changed_timeline:
            changed_event = changed_event[
                changed_timeline["action_chunk_complete"][changed_event]
            ]
        if base_event.size == 0 or changed_event.size == 0:
            continue
        common_bins = sorted(
            (
                set(base_timeline["progress_bin"][base_event].tolist())
                & set(changed_timeline["progress_bin"][changed_event].tolist())
            )
            & set(ALIGNMENT_PROGRESS_BINS)
        )
        if not common_bins:
            continue
        for progress_bin in common_bins:
            centre = (float(progress_bin) + 0.5) / 10.0

            def closest(timeline: Mapping[str, np.ndarray], indices: np.ndarray) -> int:
                candidates = indices[
                    timeline["progress_bin"][indices] == progress_bin
                ]
                distances = np.abs(timeline["phase_progress"][candidates] - centre)
                return int(candidates[int(np.argmin(distances))])

            base_frame = closest(base_timeline, base_event)
            changed_frame = closest(changed_timeline, changed_event)
            samples.append(
                _build_aligned_sample(
                    task_name=task_name,
                    seed=seed,
                    base_group_id=base_group_id,
                    task_context_hash=task_context_hash,
                    role_schema_hash=role_schema_hash,
                    physical_pair_uid=pair_uid,
                    physical_pair_id=pair_id,
                    base=base,
                    changed=changed,
                    base_timeline=base_timeline,
                    changed_timeline=changed_timeline,
                    base_frame=base_frame,
                    changed_frame=changed_frame,
                    uid_suffix=(
                        f"event{int(event_index):02d}:phase{phase_index:02d}:"
                        f"bin{int(progress_bin):02d}"
                    ),
                    estimand="trajectory_total_effect_auxiliary",
                    primary_eligible=False,
                    anchor_stage="semantic_event_progress_alignment",
                )
            )
    if not samples:
        raise ValueError(f"{pair_uid} produced no aligned samples")
    return samples


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_scientific_preregistration() -> tuple[dict[str, Any], list[int], dict[str, Any]]:
    """Load the repository-pinned candidate schedule and verify its raw hash."""

    path = (REPOSITORY_ROOT / SCIENTIFIC_PREREGISTRATION_RELATIVE_PATH).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing scientific preregistration: {path}")
    actual_sha256 = _file_sha256(path)
    if actual_sha256 != SCIENTIFIC_PREREGISTRATION_SHA256:
        raise ValueError(
            "Scientific preregistration SHA mismatch: "
            f"expected={SCIENTIFIC_PREREGISTRATION_SHA256}, actual={actual_sha256}"
        )
    payload = _read_json_mapping(path)
    schedule = payload.get("candidate_seed_schedule")
    runtime_config_hashes = payload.get(
        "runtime_task_config_sha256_by_task"
    )
    if (
        payload.get("format") != SCIENTIFIC_PREREGISTRATION_FORMAT
        or payload.get("protocol_id")
        != "geobind_robotwin_initial_state_layout_response_v2"
        or payload.get("primary_tasks") != list(PRIMARY_SCIENTIFIC_TASKS)
        or payload.get("minimum_successful_seeds_per_task") != 20
        or payload.get("selection_population") != SCIENTIFIC_SELECTION_POPULATION
        or payload.get("required_branches")
        != ["base", SHAM_INTERVENTION_KIND, "m_shift", "g_shift"]
        or payload.get("task_config") != DEFAULT_TASK_CONFIG
        or payload.get("candidate_failure_policy")
        != {
            "planner_task_failure": "terminal_candidate_advance",
            "infrastructure_failure": "abort_run_retry_same_candidate",
            "protocol_failure": (
                "abort_collection_require_protocol_resolution"
            ),
        }
        or not isinstance(runtime_config_hashes, Mapping)
        or list(runtime_config_hashes) != list(PRIMARY_SCIENTIFIC_TASKS)
        or any(
            not isinstance(runtime_config_hashes.get(task), str)
            or len(runtime_config_hashes[task]) != 64
            or any(
                character not in "0123456789abcdef"
                for character in runtime_config_hashes[task]
            )
            for task in PRIMARY_SCIENTIFIC_TASKS
        )
        or not np.isclose(
            float(payload.get("requested_translation_m", np.nan)),
            SCIENTIFIC_DECLARED_SHIFT_M,
            atol=1e-12,
            rtol=0.0,
        )
        or payload.get("action_horizon") != ACTION_HORIZON
        or payload.get("expert_action_offset") != EXPERT_ACTION_OFFSET
        or payload.get("alignment_progress_bins") != list(ALIGNMENT_PROGRESS_BINS)
        or not isinstance(schedule, Mapping)
        or schedule.get("kind") != "integer_range"
    ):
        raise ValueError("Scientific preregistration contents violate the code contract")
    start = int(schedule.get("start", 0))
    stop = int(schedule.get("stop_exclusive", 0))
    step = int(schedule.get("step", 0))
    if (start, stop, step) != (0, 100, 1):
        raise ValueError("Scientific candidate schedule must remain the pinned 0:100 range")
    seeds = list(range(start, stop, step))
    binding = {
        "format": SCIENTIFIC_PREREGISTRATION_FORMAT,
        "protocol_id": payload["protocol_id"],
        "relative_path": SCIENTIFIC_PREREGISTRATION_RELATIVE_PATH.as_posix(),
        "sha256": actual_sha256,
        "ordered_candidate_seeds_sha256": stable_fingerprint(seeds),
    }
    return payload, seeds, binding


def scientific_preregistration_status(
    *,
    tasks: Sequence[str],
    seeds: Sequence[int],
    task_config: str,
    magnitude_m: float,
    runtime_task_config_sha256_by_task: Mapping[str, str],
) -> dict[str, Any]:
    """Return a hash-bound match decision against the immutable schedule."""

    payload, preregistered_seeds, binding = load_scientific_preregistration()
    mismatches: list[str] = []
    if list(tasks) != payload["primary_tasks"]:
        mismatches.append("task_scope_differs")
    if list(seeds) != preregistered_seeds:
        mismatches.append("ordered_candidate_seed_pool_differs")
    if str(task_config) != str(payload["task_config"]):
        mismatches.append("task_config_differs")
    if dict(runtime_task_config_sha256_by_task) != dict(
        payload["runtime_task_config_sha256_by_task"]
    ):
        mismatches.append("runtime_task_config_sha256_by_task_differs")
    if not np.isclose(
        float(magnitude_m),
        float(payload["requested_translation_m"]),
        atol=1e-12,
        rtol=0.0,
    ):
        mismatches.append("requested_translation_differs")
    return {
        **binding,
        "candidate_failure_policy": dict(payload["candidate_failure_policy"]),
        "matches": not mismatches,
        "mismatches": mismatches,
    }


def _normalize_candidate_context(
    candidate_context: Mapping[str, Any] | None,
    *,
    task_name: str,
    seed: int,
) -> dict[str, Any]:
    _, preregistered_seeds, binding = load_scientific_preregistration()
    if candidate_context is None:
        context: dict[str, Any] = {
            "preregistration": binding,
            "collection_preregistration_match": False,
            "candidate_seed_pool_count": 1,
            "candidate_seed_pool_sha256": stable_fingerprint([int(seed)]),
            "candidate_index_for_task": 0,
            "candidate_considered_ordinal_for_task": 1,
            "target_successful_seeds_per_task": 1,
            "task_collection_scope": [task_name],
            "task_collection_scope_sha256": stable_fingerprint([task_name]),
        }
    else:
        context = dict(candidate_context)
    required_fields = {
        "preregistration",
        "collection_preregistration_match",
        "candidate_seed_pool_count",
        "candidate_seed_pool_sha256",
        "candidate_index_for_task",
        "candidate_considered_ordinal_for_task",
        "target_successful_seeds_per_task",
        "task_collection_scope",
        "task_collection_scope_sha256",
    }
    if set(context) != required_fields:
        raise ValueError(
            "Candidate context must contain exactly the canonical denominator fields"
        )
    if context.get("preregistration") != binding:
        raise ValueError("Candidate context does not bind the pinned preregistration")
    task_scope = context.get("task_collection_scope")
    pool_count = context.get("candidate_seed_pool_count")
    candidate_index = context.get("candidate_index_for_task")
    considered_ordinal = context.get("candidate_considered_ordinal_for_task")
    target = context.get("target_successful_seeds_per_task")
    if (
        not isinstance(context.get("collection_preregistration_match"), bool)
        or not isinstance(task_scope, list)
        or not task_scope
        or task_scope != list(dict.fromkeys(task_scope))
        or task_name not in task_scope
        or context.get("task_collection_scope_sha256")
        != stable_fingerprint(task_scope)
        or not isinstance(pool_count, int)
        or isinstance(pool_count, bool)
        or pool_count <= 0
        or not isinstance(context.get("candidate_seed_pool_sha256"), str)
        or len(context["candidate_seed_pool_sha256"]) != 64
        or not isinstance(candidate_index, int)
        or isinstance(candidate_index, bool)
        or not 0 <= candidate_index < pool_count
        or not isinstance(considered_ordinal, int)
        or isinstance(considered_ordinal, bool)
        or considered_ordinal != candidate_index + 1
        or not isinstance(target, int)
        or isinstance(target, bool)
        or target <= 0
    ):
        raise ValueError("Candidate context shape/count contract is invalid")
    if context["collection_preregistration_match"]:
        if (
            task_scope != list(PRIMARY_SCIENTIFIC_TASKS)
            or pool_count != len(preregistered_seeds)
            or context["candidate_seed_pool_sha256"]
            != stable_fingerprint(preregistered_seeds)
            or int(seed) not in preregistered_seeds
            or candidate_index != preregistered_seeds.index(int(seed))
            or target < 20
        ):
            raise ValueError("Candidate context falsely claims preregistration match")
    return _json_safe(context)


def _read_json_mapping(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON mapping: {path}")
    return payload


def _audit_completed_hdf5(path: Path, expected_frames: int) -> dict[str, Any]:
    """Audit native action rows without importing h5py during normal collection."""

    if not path.is_file() or path.stat().st_size <= 0:
        raise FileNotFoundError(f"Missing/non-empty completed HDF5: {path}")
    try:
        import h5py  # type: ignore[import-not-found]
    except Exception as error:
        raise RuntimeError(
            "Rebuilding a pair manifest requires h5py to audit native action rows"
        ) from error
    dataset_rows: dict[str, int] = {}
    with h5py.File(path, "r") as archive:
        if "joint_action/vector" not in archive:
            raise ValueError(f"{path} lacks joint_action/vector")

        def visit(name: str, value: Any) -> None:
            if isinstance(value, h5py.Dataset) and value.ndim > 0:
                dataset_rows[name] = int(value.shape[0])

        archive.visititems(visit)
    if dataset_rows.get("joint_action/vector") != expected_frames:
        raise ValueError(
            f"{path} joint_action/vector rows="
            f"{dataset_rows.get('joint_action/vector')} != {expected_frames}"
        )
    mismatched = {
        name: rows for name, rows in dataset_rows.items() if rows != expected_frames
    }
    if mismatched:
        raise ValueError(f"{path} contains frame-count mismatches: {mismatched}")
    return {
        "path": str(path),
        "sha256": _file_sha256(path),
        "num_frames": expected_frames,
        "num_frame_datasets": len(dataset_rows),
    }


Hdf5Auditor = Callable[[Path, int], Mapping[str, Any]]


def _load_and_audit_completed_branch(
    branch_root: Path,
    *,
    hdf5_auditor: Hdf5Auditor = _audit_completed_hdf5,
) -> tuple[BranchResult, dict[str, Any]]:
    """Reload one immutable completed branch and prove all raw products agree."""

    branch_manifest_path = branch_root / "branch_manifest.json"
    branch_payload = _read_json_mapping(branch_manifest_path)
    try:
        branch = BranchResult(**branch_payload)
    except TypeError as error:
        raise ValueError(
            f"Invalid BranchResult schema in {branch_manifest_path}: {error}"
        ) from error
    if branch.branch_id != branch_root.name:
        raise ValueError(
            f"Branch id/path mismatch: {branch.branch_id!r} vs {branch_root.name!r}"
        )
    if not branch.expert_replanned or not branch.need_plan or branch.action_path_reused:
        raise ValueError(f"{branch.branch_id} is not a fresh, independently replanned branch")
    if branch.official_expert_entrypoint != "play_once":
        raise ValueError(f"{branch.branch_id} has an unknown expert entrypoint")
    if branch.replan_provenance != REPLAN_PROVENANCE:
        raise ValueError(f"{branch.branch_id} has unknown replan provenance")
    frame_count = int(branch.num_role_frames)
    if frame_count <= ACTION_HORIZON:
        raise ValueError(
            f"{branch.branch_id} has {frame_count} frames; no native action chunk exists"
        )

    sidecar_directory = _branch_sidecar_directory(branch)
    sidecar_root = branch_root / sidecar_directory
    sidecar_manifest_path = sidecar_root / "manifest.json"
    sidecar = _read_json_mapping(sidecar_manifest_path)
    scientific_v2 = int(branch.collection_protocol_version) >= 2
    expected_sidecar = {
        "format": ROLE_SIDECAR_FORMAT if scientific_v2 else "robotwin2_role_sidecar_v1",
        "status": "complete",
        "task_name": branch.task_name,
        "seed": branch.seed,
        "branch_id": branch.branch_id,
        "num_frames": frame_count,
        "frames_with_resolution_errors": 0,
    }
    if scientific_v2:
        expected_sidecar.update(
            {
                "schema_version": ROLE_SIDECAR_VERSION,
                "move_event_schema_version": MOVE_EVENT_SCHEMA_VERSION,
                "rollout_event_schema_validated": True,
                "role_schema_sha256": role_schema(branch.task_name)[
                    "role_schema_sha256"
                ],
            }
        )
    for key, expected in expected_sidecar.items():
        if sidecar.get(key) != expected:
            raise ValueError(
                f"{branch.branch_id} sidecar {key}={sidecar.get(key)!r}, "
                f"expected {expected!r}"
            )
    arrays_path = sidecar_root / "frames.npz"
    if not arrays_path.is_file():
        raise FileNotFoundError(arrays_path)
    with np.load(arrays_path, allow_pickle=False) as arrays:
        required_arrays = {
            "event_index",
            "phase_index",
            "phase_progress",
            "progress_bin",
        }
        if scientific_v2:
            required_arrays.update(
                {
                    "raw_move_index",
                    "action_chunk_event_index",
                    "action_chunk_complete",
                    "action_chunk_crosses_event",
                    "action_chunk_event_transition_count",
                }
            )
        missing = sorted(required_arrays - set(arrays.files))
        if missing:
            raise ValueError(f"{arrays_path} lacks alignment arrays: {missing}")
        bad_shapes = {
            name: tuple(arrays[name].shape)
            for name in arrays.files
            if arrays[name].ndim == 0 or int(arrays[name].shape[0]) != frame_count
        }
        if bad_shapes:
            raise ValueError(f"{arrays_path} has frame-count mismatches: {bad_shapes}")
        if scientific_v2:
            validate_role_arrays(
                branch.task_name,
                {name: np.asarray(arrays[name]) for name in arrays.files},
            )

    trajectory_path = branch_root / "_traj_data" / "episode0.pkl"
    if not trajectory_path.is_file() or trajectory_path.stat().st_size <= 0:
        raise FileNotFoundError(f"Missing/non-empty planner trajectory: {trajectory_path}")


    with trajectory_path.open("rb") as handle:
        trajectory = pickle.load(handle)
    if not isinstance(trajectory, Mapping) or not {
        "left_joint_path",
        "right_joint_path",
    } <= set(trajectory):
        raise ValueError(f"{trajectory_path} lacks left/right_joint_path")
    trajectory_sha256 = trajectory_fingerprint(
        trajectory["left_joint_path"], trajectory["right_joint_path"]
    )
    if trajectory_sha256 != branch.trajectory_sha256:
        raise ValueError(
            f"{branch.branch_id} planner trajectory fingerprint mismatch: "
            f"{trajectory_sha256} != {branch.trajectory_sha256}"
        )

    hdf5_path = branch_root / "data" / "episode0.hdf5"
    hdf5_audit = dict(hdf5_auditor(hdf5_path, frame_count))
    return branch, {
        "format": RAW_BRANCH_ARTIFACT_FORMAT,
        "branch_id": branch.branch_id,
        "num_frames": frame_count,
        "files": {
            "branch_manifest": {
                "relative_path": f"{branch.branch_id}/branch_manifest.json",
                "sha256": _file_sha256(branch_manifest_path),
            },
            "role_sidecar_manifest": {
                "relative_path": (
                    f"{branch.branch_id}/{sidecar_directory}/manifest.json"
                ),
                "sha256": _file_sha256(sidecar_manifest_path),
            },
            "role_sidecar_arrays": {
                "relative_path": (
                    f"{branch.branch_id}/{sidecar_directory}/frames.npz"
                ),
                "sha256": _file_sha256(arrays_path),
            },
            "planner_trajectory": {
                "relative_path": f"{branch.branch_id}/_traj_data/episode0.pkl",
                "sha256": _file_sha256(trajectory_path),
            },
            "hdf5": {
                "relative_path": f"{branch.branch_id}/data/episode0.hdf5",
                "sha256": str(hdf5_audit["sha256"]),
            },
        },
        "trajectory_fingerprint_sha256": trajectory_sha256,
        "hdf5_contract": {
            "num_frames": int(hdf5_audit["num_frames"]),
            "num_frame_datasets": int(hdf5_audit["num_frame_datasets"]),
        },
    }


def validate_bound_raw_artifacts(
    group_root: Path, manifest: Mapping[str, Any]
) -> dict[str, Any]:
    """Recompute every declared raw hash/contract below one canonical group."""

    group_root = group_root.expanduser().resolve()
    if not group_root.is_dir():
        raise NotADirectoryError(group_root)
    raw_artifacts = manifest.get("raw_artifacts")
    branch_payloads = [manifest.get("base"), manifest.get("sham")]
    variants = manifest.get("variants")
    if not isinstance(variants, list):
        raise ValueError("Raw-artifact validation requires branch variants")
    branch_payloads.extend(variants)
    branch_payload_by_id = {
        str(payload.get("branch_id")): payload
        for payload in branch_payloads
        if isinstance(payload, Mapping)
    }
    if len(branch_payload_by_id) != len(branch_payloads):
        raise ValueError("Raw-artifact validation found invalid/duplicate branches")
    _validate_raw_artifact_contract_schema(
        raw_artifacts, branch_payload_by_id=branch_payload_by_id
    )
    recomputed: dict[str, Any] = {}
    for branch_id, embedded_payload in branch_payload_by_id.items():
        branch, audit = _load_and_audit_completed_branch(group_root / branch_id)
        if stable_fingerprint(_json_safe(asdict(branch))) != stable_fingerprint(
            _json_safe(dict(embedded_payload))
        ):
            raise ValueError(
                f"{branch_id} branch_manifest.json differs from embedded pair payload"
            )
        declared_audit = raw_artifacts["branches"][branch_id]
        if audit != declared_audit:
            raise ValueError(
                f"{branch_id} raw artifact hash/contract differs from pair manifest"
            )
        recomputed[branch_id] = audit
    return {
        "format": RAW_ARTIFACT_CONTRACT_FORMAT,
        "validated": True,
        "group_root": str(group_root),
        "branches": recomputed,
    }


def _assemble_pair_manifest_from_completed_branches(
    *,
    group_root: Path,
    task_name: str,
    seed: int,
    config: Mapping[str, Any],
    base: BranchResult,
    sham: BranchResult,
    variants: Sequence[BranchResult],
    planned_kind_order: Sequence[str] | None = None,
    actual_attempt_kind_order: Sequence[str] | None = None,
    actual_completed_kind_order: Sequence[str] | None = None,
    branch_failures: Sequence[Mapping[str, Any]] = (),
    attempt_provenance: Mapping[str, Any] | None = None,
    raw_artifact_audits: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Recompute pair/member/alignment indices solely from completed branches."""

    variant_order = {"m_shift": 0, "g_shift": 1, "mirror_lr": 2}
    variants = sorted(variants, key=lambda item: variant_order[item.intervention_kind])
    changed_branches = [sham, *variants]
    all_branches = [base, *changed_branches]
    scientific_v2 = all(
        int(branch.collection_protocol_version) >= 2 for branch in all_branches
    )
    changed_kinds = {branch.intervention_kind for branch in changed_branches}
    if scientific_v2:
        if attempt_provenance is None:
            raise ValueError("Scientific v2 assembly requires attempt provenance")
        if raw_artifact_audits is None or set(raw_artifact_audits) != {
            branch.branch_id for branch in all_branches
        }:
            raise ValueError(
                "Scientific v2 assembly requires one raw-artifact audit per branch"
            )
        if not CORE_CHANGED_BRANCH_KINDS <= changed_kinds or not changed_kinds <= set(
            ALL_CHANGED_BRANCH_KINDS
        ):
            raise ValueError(
                "A v2 core-complete group requires sham/M/G and optional mirror"
            )
    elif len(all_branches) != 5 or changed_kinds != {
        SHAM_INTERVENTION_KIND,
        *PHYSICAL_INTERVENTION_KINDS,
    }:
        raise ValueError("A legacy group requires base, sham, M, G and mirror")
    if any(
        branch.task_name != task_name or int(branch.seed) != int(seed)
        for branch in all_branches
    ):
        raise ValueError("Completed branches disagree on task or seed")
    if len({branch.expert_invocation_id for branch in all_branches}) != len(
        all_branches
    ):
        raise ValueError("Completed branches reused an expert invocation")
    if len({branch.expert_plan_id for branch in all_branches}) != len(all_branches):
        raise ValueError("Completed branches reused an expert plan id")
    scene_fingerprints = {
        branch.non_intervention_scene_fingerprint for branch in all_branches
    }
    if len(scene_fingerprints) != 1:
        raise ValueError("Completed branches do not share one seeded initial scene")

    base_group_id = f"{task_name}:seed-{int(seed):06d}"
    task_config_sha256 = stable_fingerprint(dict(config))
    task_context_hash = stable_fingerprint(
        {"task_name": task_name, "task_config": dict(config)}
    )
    role_schema_payload = role_schema(task_name)
    role_schema_hash = (
        str(role_schema_payload["role_schema_sha256"])
        if scientific_v2
        else stable_fingerprint(role_schema_payload)
    )
    assignment_provenance = (
        ASSIGNMENT_PROVENANCE
        if scientific_v2
        else LEGACY_ASSIGNMENT_PROVENANCE
    )
    shared_nuisance_hash = (
        str(base.pre_operation_nuisance_fingerprint)
        if scientific_v2
        else base.non_intervention_scene_fingerprint
    )
    pairs: list[dict[str, Any]] = []
    pair_members: list[dict[str, Any]] = []
    aligned_samples: list[dict[str, Any]] = []

    for result in changed_branches:
        nuisance_diff_audit = (
            _audit_pair_nuisance(base, result) if scientific_v2 else None
        )
        pair_uid = f"{task_name}:{seed}:{result.branch_id}"
        pair_id = _numeric_pair_id(pair_uid)

        def branch_member(branch: BranchResult, pair_member: int) -> dict[str, Any]:
            return {
                "schema_version": 1,
                "provenance": ORACLE_PROVENANCE,
                "sample_id": f"{pair_uid}:branch-member-{pair_member}",
                "task_id": task_name,
                "episode_id": int(seed),
                "base_group_id": base_group_id,
                "shared_base_seed": int(seed),
                "pair_id": pair_id,
                "pair_uid": pair_uid,
                "branch_pair_uid": pair_uid,
                "pair_member": pair_member,
                "branch_id": branch.branch_id,
                "intervention_kind": branch.intervention_kind,
                "intervention_axis": result.intervention_axis,
                "intervention_direction": result.intervention_direction,
                "intervention_axis_name": result.intervention_axis_name,
                "intervention_direction_name": result.intervention_direction_name,
                "scene_nuisance_hash": shared_nuisance_hash,
                "task_context_hash": task_context_hash,
                "role_schema_hash": role_schema_hash,
                "assignment_provenance": assignment_provenance,
                "expert_replanned": branch.expert_replanned,
                "expert_plan_id": branch.expert_plan_id,
                "replan_provenance": branch.replan_provenance,
                "need_plan": branch.need_plan,
                "official_expert_entrypoint": branch.official_expert_entrypoint,
                "action_path_reused": branch.action_path_reused,
                "intervention_applied": branch.intervention_applied,
                "role_delta_xyz_actual": branch.role_delta_xyz_actual,
                "trajectory_sha256": branch.trajectory_sha256,
                "non_intervention_scene_fingerprint": (
                    branch.non_intervention_scene_fingerprint
                ),
                "role_sidecar": (
                    f"{branch.branch_id}/{_branch_sidecar_directory(branch)}"
                ),
                "event_index_source": "frames.npz:event_index",
                "phase_index_source": "frames.npz:phase_index",
                "phase_source": "frames.npz:phase",
                "phase_progress_source": "frames.npz:phase_progress",
                "progress_bin_source": "frames.npz:progress_bin",
            }

        base_member = branch_member(base, 0)
        intervention_member = branch_member(result, 1)
        pair_members.extend((base_member, intervention_member))
        pair_aligned_samples = _aligned_pair_samples(
            group_root=group_root,
            task_name=task_name,
            seed=seed,
            base_group_id=base_group_id,
            task_context_hash=task_context_hash,
            role_schema_hash=role_schema_hash,
            pair_uid=pair_uid,
            pair_id=pair_id,
            base=base,
            changed=result,
        )
        aligned_samples.extend(pair_aligned_samples)
        pairs.append(
            {
                "pair_id": pair_id,
                "pair_uid": pair_uid,
                "branch_pair_uid": pair_uid,
                "base_group_id": base_group_id,
                "shared_base_seed": int(seed),
                "base_branch": "base",
                "intervention_branch": result.branch_id,
                "intervention_kind": result.intervention_kind,
                "intervention_axis": result.intervention_axis,
                "intervention_direction": result.intervention_direction,
                "intervention_axis_name": result.intervention_axis_name,
                "intervention_direction_name": result.intervention_direction_name,
                "non_intervention_scene_fingerprint": (
                    base.non_intervention_scene_fingerprint
                ),
                "scene_nuisance_hash": shared_nuisance_hash,
                "task_context_hash": task_context_hash,
                "role_schema_hash": role_schema_hash,
                "assignment_provenance": assignment_provenance,
                "same_task": True,
                "same_seed": True,
                "same_non_intervention_scene": True,
                "expert_replanned_in_both_branches": True,
                "action_path_reused": False,
                "alignment_keys": ["event_index", "phase_index", "progress_bin"],
                "action_horizon": ACTION_HORIZON,
                "expert_action_offset": EXPERT_ACTION_OFFSET,
                "alignment_progress_bins": list(ALIGNMENT_PROGRESS_BINS),
                "tail_padding_allowed": False,
                "aligned_sample_count": len(pair_aligned_samples),
                "initial_response_sample_count": sum(
                    sample.get("estimand") == "initial_state_layout_response"
                    for sample in pair_aligned_samples
                ),
                "auxiliary_trajectory_sample_count": sum(
                    sample.get("estimand") == "trajectory_total_effect_auxiliary"
                    for sample in pair_aligned_samples
                ),
                "members": [base_member, intervention_member],
                "base_trajectory_sha256": base.trajectory_sha256,
                "intervention_trajectory_sha256": result.trajectory_sha256,
                **(
                    {"nuisance_diff_audit": nuisance_diff_audit}
                    if scientific_v2
                    else {}
                ),
            }
        )

    manifest = {
        "format": PAIR_FORMAT if scientific_v2 else LEGACY_PAIR_FORMAT,
        "status": "complete",
        "action_horizon": ACTION_HORIZON,
        "expert_action_offset": EXPERT_ACTION_OFFSET,
        "alignment_progress_bins": list(ALIGNMENT_PROGRESS_BINS),
        "action_chunk_contract": {
            "action_horizon": ACTION_HORIZON,
            "expert_action_offset": EXPERT_ACTION_OFFSET,
            "endpoint_rule": (
                "frame_index + action_horizon < branch_num_role_frames"
            ),
            "source_slice": (
                "joint_action[frame_index + 1 : frame_index + action_horizon + 1]"
            ),
            "tail_padding_allowed": False,
            "alignment_endpoint_source": (
                f"{ROLE_SIDECAR_DIRECTORY} frame index"
                if scientific_v2
                else f"{LEGACY_ROLE_SIDECAR_DIRECTORY} frame index"
            ),
        },
        "task_name": task_name,
        "seed": int(seed),
        "base_group_id": base_group_id,
        "shared_base_seed": int(seed),
        "task_config_sha256": task_config_sha256,
        "task_context_hash": task_context_hash,
        "role_schema_hash": role_schema_hash,
        "assignment_provenance": assignment_provenance,
        "non_intervention_scene_fingerprint": next(iter(scene_fingerprints)),
        "scene_nuisance_hash": shared_nuisance_hash,
        "base": asdict(base),
        "sham": asdict(sham),
        "variants": [asdict(result) for result in variants],
        "pairs": pairs,
        "pair_members": pair_members,
        "aligned_samples": aligned_samples,
        "role_schema": role_schema_payload,
        "policy": (
            "same task/config/shared base seed and initial role scene; mutate "
            "only declared geometry for physical branches; invoke official "
            "play_once with need_plan=true independently for base, sham and "
            "every physical branch; align only same event/phase/progress bin "
            f"with native complete action_horizon={ACTION_HORIZON}, "
            f"expert_action_offset={EXPERT_ACTION_OFFSET}, no tail padding, and "
            f"pre-registered progress bins {list(ALIGNMENT_PROGRESS_BINS)}"
        ),
    }
    if scientific_v2:
        include_mirror_stress = "mirror_lr" in (
            set(planned_kind_order or ()) | changed_kinds
        )
        expected_planned = preregistered_branch_order(
            task_name,
            seed,
            include_mirror_stress=include_mirror_stress,
        )
        planned = list(planned_kind_order or expected_planned)
        actual_attempted = list(actual_attempt_kind_order or planned)
        if actual_completed_kind_order is None:
            completed_by_index = sorted(
                all_branches,
                key=lambda branch: (
                    branch.actual_attempt_index
                    if branch.actual_attempt_index is not None
                    else planned.index(branch.intervention_kind)
                ),
            )
            actual_completed = [
                branch.intervention_kind for branch in completed_by_index
            ]
        else:
            actual_completed = list(actual_completed_kind_order)
        manifest.update(
            {
                "primary_causal_eligible": all(
                    sample.get("primary_eligible") is True
                    for sample in aligned_samples
                    if sample.get("estimand") == "initial_state_layout_response"
                    and sample.get("intervention_kind")
                    in CORE_CHANGED_BRANCH_KINDS
                ),
                "core_complete": True,
                "completion_level": (
                    "core_plus_optional_stress_complete"
                    if "mirror_lr" in changed_kinds
                    else "core_complete_optional_stress_failed_or_not_requested"
                ),
                "pair_level_completeness": {
                    "format": "robotwin2_geobind_pair_level_partial_success_v2",
                    "core_changed_branch_kinds": sorted(
                        CORE_CHANGED_BRANCH_KINDS
                    ),
                    "core_complete": True,
                    "successful_changed_branch_kinds": sorted(changed_kinds),
                    "optional_stress_kind": "mirror_lr",
                    "optional_stress_requested": include_mirror_stress,
                    "optional_stress_complete": "mirror_lr" in changed_kinds,
                    "optional_stress_affects_core_completeness": False,
                },
                "branch_order": {
                    "protocol": BRANCH_ORDER_PROTOCOL,
                    "pre_registered_from": ["task_name", "seed"],
                    "include_mirror_stress": include_mirror_stress,
                    "planned_kind_order": planned,
                    "planned_order_sha256": stable_fingerprint(planned),
                    "actual_attempt_kind_order": actual_attempted,
                    "actual_completed_kind_order": actual_completed,
                },
                "branch_failures": [dict(item) for item in branch_failures],
                "attempt_provenance": dict(attempt_provenance),
                "raw_artifacts": {
                    "format": RAW_ARTIFACT_CONTRACT_FORMAT,
                    "branches": {
                        branch_id: dict(raw_artifact_audits[branch_id])
                        for branch_id in sorted(raw_artifact_audits)
                    },
                },
                "role_sidecar_contract": {
                    "format": ROLE_SIDECAR_FORMAT,
                    "schema_version": ROLE_SIDECAR_VERSION,
                    "directory": ROLE_SIDECAR_DIRECTORY,
                    "move_event_schema_version": MOVE_EVENT_SCHEMA_VERSION,
                    "move_event_schema_sha256": role_schema_payload[
                        "move_event_schema_sha256"
                    ],
                    "role_schema_hash": role_schema_hash,
                    "assignment_provenance": ASSIGNMENT_PROVENANCE,
                    "action_horizon": ACTION_HORIZON,
                    "expert_action_offset": EXPERT_ACTION_OFFSET,
                },
            }
        )
    validate_pair_manifest(manifest)
    return manifest


def rebuild_pair_manifest_from_completed_group(
    *,
    group_root: Path,
    config: Mapping[str, Any],
    output_path: Path | None = None,
    hdf5_auditor: Hdf5Auditor = _audit_completed_hdf5,
) -> dict[str, Any]:
    """Build a new manifest from raw completed branches without rewriting them."""

    group_root = group_root.resolve()
    if not group_root.is_dir():
        raise NotADirectoryError(group_root)
    manifest_paths = sorted(group_root.glob("*/branch_manifest.json"))
    if len(manifest_paths) not in {4, 5}:
        raise ValueError(
            f"Expected four core or five core+stress branch manifests, found "
            f"{len(manifest_paths)} under {group_root}"
        )
    branches: list[BranchResult] = []
    raw_audits: dict[str, Any] = {}
    for path in manifest_paths:
        branch, audit = _load_and_audit_completed_branch(
            path.parent, hdf5_auditor=hdf5_auditor
        )
        if branch.branch_id in raw_audits:
            raise ValueError(f"Duplicate branch id: {branch.branch_id}")
        branches.append(branch)
        raw_audits[branch.branch_id] = audit
    task_names = {branch.task_name for branch in branches}
    seeds = {int(branch.seed) for branch in branches}
    if len(task_names) != 1 or len(seeds) != 1:
        raise ValueError(f"Completed branches disagree: tasks={task_names}, seeds={seeds}")
    task_name = next(iter(task_names))
    seed = next(iter(seeds))

    bases = [branch for branch in branches if branch.intervention_kind == "base"]
    shams = [
        branch
        for branch in branches
        if branch.intervention_kind == SHAM_INTERVENTION_KIND
    ]
    variants = [
        branch
        for branch in branches
        if branch.intervention_kind in PHYSICAL_INTERVENTION_KINDS
    ]
    if len(bases) != 1 or bases[0].branch_id != "base":
        raise ValueError("Completed group must contain exactly branch_id=base")
    if len(shams) != 1 or shams[0].branch_id != SHAM_INTERVENTION_KIND:
        raise ValueError("Completed group must contain exactly branch_id=sham_replan")
    variant_kinds = {item.intervention_kind for item in variants}
    scientific_v2 = all(
        int(branch.collection_protocol_version) >= 2 for branch in branches
    )
    if scientific_v2:
        if not {"m_shift", "g_shift"} <= variant_kinds or not variant_kinds <= set(
            PHYSICAL_INTERVENTION_KINDS
        ):
            raise ValueError("Completed v2 group must contain M/G and optional mirror")
    elif len(variants) != 3 or variant_kinds != set(PHYSICAL_INTERVENTION_KINDS):
        raise ValueError("Completed legacy group must contain m_shift, g_shift and mirror_lr")
    if any(not branch.intervention_applied for branch in variants):
        raise ValueError("A physical completed branch lacks intervention_applied=true")
    if bases[0].intervention_applied or shams[0].intervention_applied:
        raise ValueError("Base/sham branches must preserve geometry")

    branch_failures: list[dict[str, Any]] = []
    planned_kind_order: Sequence[str] | None = None
    actual_attempt_kind_order: Sequence[str] | None = None
    if scientific_v2:
        failure_paths = sorted((group_root / "_branch_failures").glob("*.failure.json"))
        for failure_path in failure_paths:
            failure = _read_json_mapping(failure_path)
            if (
                failure.get("format")
                != "robotwin2_geobind_optional_stress_branch_failure_v2"
                or failure.get("intervention_kind") != "mirror_lr"
            ):
                raise ValueError(f"Invalid optional stress receipt: {failure_path}")
            branch_failures.append(failure)
        if branch_failures:
            if len(branch_failures) != 1:
                raise ValueError("A v2 group may have at most one mirror failure receipt")
            planned_kind_order = branch_failures[0]["planned_branch_order"]


            actual_attempt_kind_order = planned_kind_order

    manifest = _assemble_pair_manifest_from_completed_branches(
        group_root=group_root,
        task_name=task_name,
        seed=seed,
        config=config,
        base=bases[0],
        sham=shams[0],
        variants=variants,
        planned_kind_order=planned_kind_order,
        actual_attempt_kind_order=actual_attempt_kind_order,
        branch_failures=branch_failures,
        attempt_provenance={
            "format": ATTEMPT_PROVENANCE_FORMAT,
            "mode": "development_rebuild_from_completed_group",
            "development_retry_terminal_failure_override": False,
            "prior_terminal_failure_receipts": [],
            "scientific_eligible": False,
        },
        raw_artifact_audits=raw_audits,
    )
    legacy_path = group_root / "pair_manifest.json"
    legacy_sha256: str | None = None
    if legacy_path.is_file():
        legacy = _read_json_mapping(legacy_path)
        legacy_sha256 = _file_sha256(legacy_path)
        compatibility = {
            "format": manifest["format"],
            "status": "complete",
            "task_name": task_name,
            "seed": seed,
            "task_config_sha256": manifest["task_config_sha256"],
            "task_context_hash": manifest["task_context_hash"],
            "role_schema_hash": manifest["role_schema_hash"],
        }
        mismatched = {
            key: {"legacy": legacy.get(key), "recomputed": expected}
            for key, expected in compatibility.items()
            if legacy.get(key) != expected
        }
        if mismatched:
            raise ValueError(
                f"Legacy manifest disagrees with recomputed immutable context: {mismatched}"
            )
        legacy_branch_payloads = [legacy.get("base"), legacy.get("sham")]
        legacy_variants = legacy.get("variants")
        if not isinstance(legacy_variants, list):
            raise ValueError("Legacy manifest variants must be a list")
        legacy_branch_payloads.extend(legacy_variants)
        legacy_by_id = {
            str(payload.get("branch_id")): payload
            for payload in legacy_branch_payloads
            if isinstance(payload, Mapping)
        }
        recomputed_by_id = {
            branch.branch_id: asdict(branch) for branch in [bases[0], shams[0], *variants]
        }
        projected_recomputed = {
            branch_id: {
                key: recomputed_by_id.get(branch_id, {}).get(key)
                for key in payload
            }
            for branch_id, payload in legacy_by_id.items()
        }
        if legacy_by_id != projected_recomputed or set(legacy_by_id) != set(
            recomputed_by_id
        ):
            raise ValueError(
                "Legacy branch snapshots disagree with audited branch manifests; "
                "refusing to rebuild from mixed provenance"
            )

    manifest["rebuild_provenance"] = {
        "format": "robotwin2_pair_manifest_rebuild_v1",
        "method": (
            "recomputed_from_branch_manifests_sidecars_planner_trajectories_hdf5"
        ),
        "source_group": str(group_root),
        "legacy_pair_manifest_sha256": legacy_sha256,
        "raw_branches": raw_audits,
        "raw_branch_mutation": False,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    validate_pair_manifest(manifest)

    destination = (
        group_root / "pair_manifest.rebuilt_v2.json"
        if output_path is None
        else output_path.expanduser().resolve()
    )
    if destination == legacy_path.resolve():
        raise ValueError("Rebuild output may not overwrite the legacy pair_manifest.json")
    for path in manifest_paths:
        try:
            destination.relative_to(path.parent.resolve())
        except ValueError:
            continue
        raise ValueError(f"Rebuild output may not be written inside a raw branch: {destination}")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite rebuilt manifest: {destination}")
    _json_atomic(destination, manifest)
    return manifest


def collect_matched_seed(
    *,
    task_factory: Callable[[], Any],
    task_name: str,
    config: Mapping[str, Any],
    seed: int,
    interventions: Sequence[PhysicalIntervention],
    output_root: Path,
    collector: Collector = collect_expert_branch,
    candidate_context: Mapping[str, Any] | None = None,
    development_retry_terminal_failure_override: bool = False,
    prior_terminal_failure_receipts: Sequence[str] = (),
) -> dict[str, Any]:
    """Collect one S0-balanced, core-complete task×seed matched group."""

    normalized_candidate_context = _normalize_candidate_context(
        candidate_context, task_name=task_name, seed=seed
    )
    intervention_by_kind: dict[str, PhysicalIntervention] = {}
    for intervention in interventions:
        kind = _intervention_kind_label(intervention)
        if kind not in {"m_shift", "g_shift", "mirror_lr"}:
            raise ValueError(f"Unsupported matched intervention kind: {kind}")
        if kind in intervention_by_kind:
            raise ValueError(f"Duplicate matched intervention kind: {kind}")
        intervention_by_kind[kind] = intervention
    if not {"m_shift", "g_shift"} <= set(intervention_by_kind):
        raise ValueError("Matched S0 collection requires exactly one M and one G shift")
    include_mirror_stress = "mirror_lr" in intervention_by_kind
    planned_kind_order = preregistered_branch_order(
        task_name,
        seed,
        include_mirror_stress=include_mirror_stress,
    )

    final = output_root / task_name / f"seed_{int(seed):06d}"
    if final.exists():
        raise FileExistsError(f"Refusing to overwrite matched seed group: {final}")
    final.parent.mkdir(parents=True, exist_ok=True)
    attempt_id = uuid.uuid4().hex
    current_branch = planned_kind_order[0]
    actual_attempt_kind_order: list[str] = []
    actual_completed_kind_order: list[str] = []
    branch_failures: list[dict[str, Any]] = []
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{final.name}.tmp-", dir=final.parent)
    )
    results_by_kind: dict[str, BranchResult] = {}
    try:
        for planned_index, branch_kind in enumerate(planned_kind_order):
            current_branch = branch_kind
            actual_attempt_index = len(actual_attempt_kind_order)
            actual_attempt_kind_order.append(branch_kind)
            if branch_kind == "base":
                intervention = None
                branch_id = "base"
            elif branch_kind == SHAM_INTERVENTION_KIND:
                intervention = None
                branch_id = SHAM_INTERVENTION_KIND
            else:
                intervention = intervention_by_kind[branch_kind]
                branch_id = intervention.intervention_id
            try:
                result = collector(
                    task_factory=task_factory,
                    task_name=task_name,
                    config=config,
                    seed=seed,
                    branch_id=branch_id,
                    output_dir=temporary / branch_id,
                    intervention=intervention,
                    branch_kind=branch_kind,
                    planned_order_index=planned_index,
                    actual_attempt_index=actual_attempt_index,
                )
            except Exception as error:
                if branch_kind != "mirror_lr":
                    raise


                shutil.rmtree(temporary / branch_id, ignore_errors=True)
                branch_failures.append(
                    _write_optional_stress_failure_receipt(
                        temporary_group=temporary,
                        task_name=task_name,
                        seed=seed,
                        attempt_id=attempt_id,
                        branch_kind=branch_kind,
                        planned_order_index=planned_index,
                        actual_attempt_index=actual_attempt_index,
                        planned_branch_order=planned_kind_order,
                        actual_branch_attempt_order=actual_attempt_kind_order,
                        completed_branches=actual_completed_kind_order,
                        error=error,
                    )
                )
                continue
            if result.intervention_kind != branch_kind:
                raise ValueError(
                    f"Collector returned {result.intervention_kind!r} for "
                    f"planned branch {branch_kind!r}"
                )
            results_by_kind[branch_kind] = result
            actual_completed_kind_order.append(branch_kind)

        missing_core = {"base", *CORE_CHANGED_BRANCH_KINDS} - set(results_by_kind)
        if missing_core:
            raise RuntimeError(f"S0 collection ended without core branches: {missing_core}")
        current_branch = "manifest_validation"
        audited_results_by_kind: dict[str, BranchResult] = {}
        raw_artifact_audits: dict[str, dict[str, Any]] = {}
        for branch_kind, collected_result in results_by_kind.items():
            audited_result, raw_audit = _load_and_audit_completed_branch(
                temporary / collected_result.branch_id
            )
            if stable_fingerprint(
                _json_safe(asdict(audited_result))
            ) != stable_fingerprint(_json_safe(asdict(collected_result))):
                raise ValueError(
                    f"{collected_result.branch_id} in-memory result differs from "
                    "its branch_manifest.json"
                )
            audited_results_by_kind[branch_kind] = audited_result
            raw_artifact_audits[audited_result.branch_id] = raw_audit
        manifest = _assemble_pair_manifest_from_completed_branches(
            group_root=temporary,
            task_name=task_name,
            seed=seed,
            config=config,
            base=audited_results_by_kind["base"],
            sham=audited_results_by_kind[SHAM_INTERVENTION_KIND],
            variants=[
                audited_results_by_kind[kind]
                for kind in ("m_shift", "g_shift", "mirror_lr")
                if kind in audited_results_by_kind
            ],
            planned_kind_order=planned_kind_order,
            actual_attempt_kind_order=actual_attempt_kind_order,
            actual_completed_kind_order=actual_completed_kind_order,
            branch_failures=branch_failures,
            attempt_provenance={
                "format": ATTEMPT_PROVENANCE_FORMAT,
                "mode": (
                    "development_retry_terminal_failure"
                    if development_retry_terminal_failure_override
                    else "fresh_collection"
                ),
                "attempt_id": attempt_id,
                "development_retry_terminal_failure_override": bool(
                    development_retry_terminal_failure_override
                ),
                "prior_terminal_failure_receipts": list(
                    prior_terminal_failure_receipts
                ),
                "candidate_context": normalized_candidate_context,
                "scientific_eligible": not (
                    development_retry_terminal_failure_override
                    or prior_terminal_failure_receipts
                ),
            },
            raw_artifact_audits=raw_artifact_audits,
        )
        validate_bound_raw_artifacts(temporary, manifest)
        _json_atomic(temporary / "pair_manifest.json", manifest)
        os.replace(temporary, final)
        return manifest
    except Exception as error:
        failure_category, failure_stage = _classify_collection_failure(
            error, current_branch
        )
        shutil.rmtree(temporary, ignore_errors=True)
        temporary_removed = not temporary.exists()
        try:
            final.parent.rmdir()
        except OSError:
            pass
        try:
            receipt = _write_seed_failure_receipt(
                output_root=output_root,
                task_name=task_name,
                seed=seed,
                attempt_id=attempt_id,
                failed_branch=current_branch,
                completed_branches=actual_completed_kind_order,
                planned_branch_order=planned_kind_order,
                actual_branch_attempt_order=actual_attempt_kind_order,
                failure_category=failure_category,
                failure_stage=failure_stage,
                final_group=final,
                temporary_group_removed=temporary_removed,
                error=error,
                candidate_context=normalized_candidate_context,
                development_retry_terminal_failure_override=(
                    development_retry_terminal_failure_override
                ),
                prior_terminal_failure_receipts=prior_terminal_failure_receipts,
            )
            setattr(error, "geobind_failure_receipt", str(receipt))
            setattr(
                error,
                "geobind_failure_metadata",
                {
                    "failure_category": failure_category,
                    "failure_stage": failure_stage,
                    "failed_branch": current_branch,
                    "planned_branch_order": planned_kind_order,
                    "actual_branch_attempt_order": actual_attempt_kind_order,
                    "actual_branch_completion_order": actual_completed_kind_order,
                },
            )
        except Exception as receipt_error:
            raise RuntimeError(
                "Seed collection failed and its terminal failure receipt could not be "
                f"written: original={type(error).__name__}: {error}; "
                f"receipt={type(receipt_error).__name__}: {receipt_error}"
            ) from error
        raise


def _parse_seeds(values: Sequence[str]) -> list[int]:
    seeds: list[int] = []
    for value in values:
        if ":" in value:
            parts = value.split(":")
            if len(parts) not in (2, 3):
                raise ValueError(f"Invalid seed range {value!r}")
            start, stop = int(parts[0]), int(parts[1])
            step = int(parts[2]) if len(parts) == 3 else 1
            seeds.extend(range(start, stop, step))
        else:
            seeds.append(int(value))
    unique = sorted(set(seeds))
    if not unique:
        raise ValueError("At least one seed is required")
    return unique


def _collection_group_record(
    manifest: Mapping[str, Any], *, task_name: str, seed: int, source: str
) -> dict[str, Any]:
    relative_path = f"{task_name}/seed_{int(seed):06d}"
    pair_manifest_relative_path = f"{relative_path}/pair_manifest.json"
    canonical_pair_manifest_bytes = (
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    return {
        "base_group_id": manifest["base_group_id"],
        "task": task_name,
        "seed": int(seed),
        "relative_path": relative_path,
        "pair_manifest_relative_path": pair_manifest_relative_path,
        "pair_manifest_sha256": hashlib.sha256(
            canonical_pair_manifest_bytes
        ).hexdigest(),
        "pairs": len(manifest["pairs"]),
        "aligned_samples": len(manifest["aligned_samples"]),
        "changed_branch_kinds": sorted(
            pair["intervention_kind"] for pair in manifest["pairs"]
        ),
        "status": manifest["status"],
        "format": manifest["format"],
        "core_complete": bool(manifest.get("core_complete", False)),
        "primary_causal_eligible": manifest.get("primary_causal_eligible") is True,
        "scientific_eligible": bool(
            manifest.get("attempt_provenance", {}).get(
                "scientific_eligible", False
            )
            and manifest.get("primary_causal_eligible") is True
        ),
        "completion_level": manifest.get("completion_level", "legacy_all_branches"),
        "num_optional_stress_branch_failures": len(
            manifest.get("branch_failures", [])
        ),
        "collection_source": source,
    }


def _load_existing_complete_group(
    output_root: Path,
    *,
    task_name: str,
    seed: int,
    require_scientific_v2: bool = False,
    expected_candidate_context: Mapping[str, Any] | None = None,
    expected_task_config_sha256: str | None = None,
) -> dict[str, Any] | None:
    """Return a strict existing group for idempotent resume, or None if absent."""

    group_root = output_root / task_name / f"seed_{int(seed):06d}"
    if not group_root.exists():
        return None
    if not group_root.is_dir():
        raise NotADirectoryError(group_root)
    manifest_path = group_root / "pair_manifest.json"
    manifest = _read_json_mapping(manifest_path)
    validate_pair_manifest(manifest)
    if (
        expected_task_config_sha256 is not None
        and manifest.get("task_config_sha256")
        != expected_task_config_sha256
    ):
        raise ValueError(
            "Existing group runtime task config differs from the current "
            "collection config"
        )
    if require_scientific_v2 and manifest.get("format") != PAIR_FORMAT:
        raise ValueError(
            f"Legacy v1 group is development-only under S0 and cannot be resumed "
            f"as scientific v2: {manifest_path}"
        )
    if require_scientific_v2:
        validate_bound_raw_artifacts(group_root, manifest)
        attempt = manifest.get("attempt_provenance", {})
        if attempt.get("mode") in {
            "fresh_collection",
            "development_retry_terminal_failure",
        }:
            if expected_candidate_context is None:


                pass
            elif attempt.get("candidate_context") != _json_safe(
                dict(expected_candidate_context)
            ):
                raise ValueError(
                    "Existing group belongs to a different candidate denominator"
                )
    if (
        manifest.get("task_name") != task_name
        or int(manifest.get("shared_base_seed", -1)) != int(seed)
        or manifest.get("status") != "complete"
    ):
        raise ValueError(
            f"Existing group identity/status mismatch: {manifest_path}"
        )
    return manifest


def validate_collection_manifest(manifest: Mapping[str, Any]) -> None:
    """Validate the complete candidate denominator and selected group index."""

    if manifest.get("format") != COLLECTION_FORMAT:
        raise ValueError("Collection manifest format is not canonical v3")
    tasks = manifest.get("tasks")
    if (
        not isinstance(tasks, list)
        or not tasks
        or tasks != list(dict.fromkeys(tasks))
        or any(not isinstance(task, str) or not task for task in tasks)
    ):
        raise ValueError("Collection manifest tasks must be unique non-empty strings")
    if manifest.get("scientific_selection_population") != (
        SCIENTIFIC_SELECTION_POPULATION
    ):
        raise ValueError("Collection manifest has the wrong selection population")

    task_config = manifest.get("task_config")
    requested_translation_m = manifest.get("requested_translation_m")
    if not isinstance(task_config, str) or not task_config:
        raise ValueError("Collection manifest task_config must be explicit")
    if (
        isinstance(requested_translation_m, bool)
        or not isinstance(requested_translation_m, (int, float))
        or not np.isfinite(float(requested_translation_m))
    ):
        raise ValueError("Collection requested_translation_m must be finite")
    runtime_config_hashes = manifest.get(
        "runtime_task_config_sha256_by_task"
    )
    if (
        not isinstance(runtime_config_hashes, Mapping)
        or list(runtime_config_hashes) != tasks
        or any(
            not isinstance(runtime_config_hashes.get(task), str)
            or len(runtime_config_hashes[task]) != 64
            or any(
                character not in "0123456789abcdef"
                for character in runtime_config_hashes[task]
            )
            for task in tasks
        )
    ):
        raise ValueError(
            "Collection runtime task-config hash map is invalid"
        )

    pool = manifest.get("candidate_seed_pool")
    if not isinstance(pool, Mapping):
        raise ValueError("Collection manifest lacks candidate_seed_pool")
    seeds = pool.get("seeds")
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(not isinstance(seed, int) or isinstance(seed, bool) for seed in seeds)
        or seeds != sorted(set(seeds))
        or pool.get("count") != len(seeds)
        or pool.get("minimum") != min(seeds)
        or pool.get("maximum") != max(seeds)
        or pool.get("sha256") != stable_fingerprint(seeds)
    ):
        raise ValueError("Candidate seed pool metadata/hash is inconsistent")

    expected_preregistration = scientific_preregistration_status(
        tasks=tasks,
        seeds=seeds,
        task_config=task_config,
        magnitude_m=float(requested_translation_m),
        runtime_task_config_sha256_by_task=runtime_config_hashes,
    )
    if manifest.get("preregistration") != expected_preregistration:
        raise ValueError("Collection preregistration binding/status is inconsistent")

    denominator = manifest.get("candidate_denominator")
    if (
        not isinstance(denominator, Mapping)
        or denominator.get("format") != CANDIDATE_DENOMINATOR_FORMAT
    ):
        raise ValueError("Collection manifest lacks the complete candidate denominator")
    outcomes = denominator.get("all_candidates")
    expected_identities = {(task, seed) for task in tasks for seed in seeds}
    if not isinstance(outcomes, list) or len(outcomes) != len(expected_identities):
        raise ValueError("Candidate denominator has the wrong cardinality")
    outcomes_by_identity: dict[tuple[str, int], Mapping[str, Any]] = {}
    allowed_statuses = {
        "not_considered",
        "failed_candidate",
        "existing_group_invalid",
        "terminal_failure_not_retried",
        "newly_collected_complete_v2",
        "reused_complete_v2",
        "complete_but_frame0_crosses_move_event",
    }
    for outcome in outcomes:
        if not isinstance(outcome, Mapping):
            raise ValueError("Candidate denominator contains a non-mapping record")
        identity = (str(outcome.get("task", "")), int(outcome.get("seed", -1)))
        if identity in outcomes_by_identity:
            raise ValueError(f"Duplicate candidate denominator identity: {identity}")
        if outcome.get("status") not in allowed_statuses:
            raise ValueError(f"Unknown candidate outcome status: {outcome.get('status')!r}")
        if not isinstance(outcome.get("reason"), str) or not outcome["reason"]:
            raise ValueError(f"Candidate outcome lacks a terminal reason: {identity}")
        if outcome.get("status") in {
            "failed_candidate",
            "terminal_failure_not_retried",
        }:
            receipt_bindings = outcome.get("failure_receipt_bindings")
            if (
                not isinstance(receipt_bindings, list)
                or not receipt_bindings
                or (
                    outcome.get("status") == "failed_candidate"
                    and len(receipt_bindings) != 1
                )
            ):
                raise ValueError(
                    f"Failed candidate lacks durable receipt bindings: {identity}"
                )
            for binding in receipt_bindings:
                required_binding_fields = {
                    "format",
                    "relative_path",
                    "sha256",
                    "attempt_id",
                    "failure_category",
                }
                if (
                    not isinstance(binding, Mapping)
                    or not required_binding_fields <= set(binding)
                    or set(binding) - required_binding_fields
                    not in (set(), {"failure_subtype"})
                    or (
                        "failure_subtype" in binding
                        and (
                            not isinstance(binding["failure_subtype"], str)
                            or not binding["failure_subtype"]
                        )
                    )
                ):
                    raise ValueError(
                        f"Failure receipt binding schema is invalid: {identity}"
                    )
                relative = Path(str(binding["relative_path"]))
                expected_parent = Path(
                    f"_failures/{identity[0]}/seed_{identity[1]:06d}"
                )
                if (
                    relative.is_absolute()
                    or ".." in relative.parts
                    or relative.parent != expected_parent
                    or relative.name
                    != f"attempt_{binding['attempt_id']}.failure.json"
                    or binding["format"] != FAILURE_RECEIPT_FORMAT
                    or binding["failure_category"] != "planner_task_failure"
                    or not isinstance(binding["sha256"], str)
                    or len(binding["sha256"]) != 64
                    or any(
                        character not in "0123456789abcdef"
                        for character in binding["sha256"]
                    )
                ):
                    raise ValueError(
                        f"Failure receipt binding is not canonical: {identity}"
                    )
        outcomes_by_identity[identity] = outcome
    if set(outcomes_by_identity) != expected_identities:
        raise ValueError("Candidate denominator does not cover the task×seed Cartesian set")
    if (
        denominator.get("num_tasks") != len(tasks)
        or denominator.get("num_candidate_seeds_per_task") != len(seeds)
        or denominator.get("num_task_seed_candidates") != len(expected_identities)
    ):
        raise ValueError("Candidate denominator summary counts are inconsistent")

    status_counts_by_task = {
        task: dict(
            sorted(
                Counter(
                    outcomes_by_identity[(task, seed)]["status"] for seed in seeds
                ).items()
            )
        )
        for task in tasks
    }
    if denominator.get("status_counts_by_task") != status_counts_by_task:
        raise ValueError("Candidate denominator status counts are inconsistent")
    expected_candidate_failures = [
        dict(outcomes_by_identity[(task, seed)])
        for task in tasks
        for seed in seeds
        if outcomes_by_identity[(task, seed)]["status"]
        in {
            "failed_candidate",
            "terminal_failure_not_retried",
            "existing_group_invalid",
        }
    ]
    if (
        manifest.get("candidate_failures") != expected_candidate_failures
        or manifest.get("num_failed_candidate_seeds")
        != len(expected_candidate_failures)
    ):
        raise ValueError(
            "Collection candidate_failures is not derived from the denominator"
        )

    groups = manifest.get("groups")
    if not isinstance(groups, list):
        raise ValueError("Collection manifest groups must be a list")
    groups_by_identity: dict[tuple[str, int], Mapping[str, Any]] = {}
    complete_statuses = {
        "newly_collected_complete_v2",
        "reused_complete_v2",
        "complete_but_frame0_crosses_move_event",
    }
    for group in groups:
        if not isinstance(group, Mapping):
            raise ValueError("Collection group record must be a mapping")
        identity = (str(group.get("task", "")), int(group.get("seed", -1)))
        if identity in groups_by_identity or identity not in expected_identities:
            raise ValueError(f"Invalid/duplicate collection group identity: {identity}")
        task, seed = identity
        relative_path = f"{task}/seed_{seed:06d}"
        pair_relative_path = f"{relative_path}/pair_manifest.json"
        pair_sha = group.get("pair_manifest_sha256")
        if (
            group.get("relative_path") != relative_path
            or group.get("pair_manifest_relative_path") != pair_relative_path
            or not isinstance(pair_sha, str)
            or len(pair_sha) != 64
            or group.get("format") != PAIR_FORMAT
            or group.get("status") != "complete"
            or group.get("core_complete") is not True
            or not isinstance(group.get("primary_causal_eligible"), bool)
            or not isinstance(group.get("scientific_eligible"), bool)
            or not isinstance(group.get("changed_branch_kinds"), list)
            or not CORE_CHANGED_BRANCH_KINDS
            <= set(group.get("changed_branch_kinds", []))
        ):
            raise ValueError(f"Collection group metadata is invalid: {identity}")
        outcome = outcomes_by_identity[identity]
        if outcome.get("status") not in complete_statuses:
            raise ValueError(f"Complete group has a non-complete outcome: {identity}")
        if (
            outcome.get("pair_manifest_relative_path") != pair_relative_path
            or outcome.get("pair_manifest_sha256") != pair_sha
        ):
            raise ValueError(f"Candidate outcome does not bind its pair manifest: {identity}")
        if outcome.get("primary_causal_eligible") is not group.get(
            "primary_causal_eligible"
        ):
            raise ValueError(
                f"Candidate outcome primary eligibility is inconsistent: {identity}"
            )
        expected_scientific = outcome.get("scientific_eligible") is True
        if group.get("scientific_eligible") is not expected_scientific:
            raise ValueError(f"Collection scientific eligibility is inconsistent: {identity}")
        groups_by_identity[identity] = group
    outcome_complete_identities = {
        identity
        for identity, outcome in outcomes_by_identity.items()
        if outcome.get("status") in complete_statuses
    }
    if set(groups_by_identity) != outcome_complete_identities:
        raise ValueError("Complete candidate outcomes and collection groups differ")

    scientific_groups = [
        group for group in groups if group.get("scientific_eligible") is True
    ]
    primary_ineligible_groups = [
        group for group in groups if group.get("primary_causal_eligible") is False
    ]
    task_seed_counts = {
        task: len(
            {
                int(group["seed"])
                for group in scientific_groups
                if group.get("task") == task
            }
        )
        for task in tasks
    }
    if manifest.get("task_seed_counts") != task_seed_counts:
        raise ValueError("Scientific task×seed counts are inconsistent")
    considered_counts = {
        task: sum(
            outcomes_by_identity[(task, seed)]["status"] != "not_considered"
            for seed in seeds
        )
        for task in tasks
    }
    if manifest.get("candidate_considered_by_task") != considered_counts:
        raise ValueError("Candidate considered counts are inconsistent")
    expected_acceptance = {
        task: (
            task_seed_counts[task] / considered_counts[task]
            if considered_counts[task]
            else 0.0
        )
        for task in tasks
    }
    actual_acceptance = denominator.get("scientific_acceptance_rate_by_task")
    if not isinstance(actual_acceptance, Mapping) or any(
        task not in actual_acceptance
        or not np.isclose(
            float(actual_acceptance[task]), expected_acceptance[task], atol=1e-12
        )
        for task in tasks
    ):
        raise ValueError("Scientific acceptance rates are inconsistent")

    if (
        manifest.get("num_complete_groups") != len(groups)
        or manifest.get("num_scientific_eligible_groups")
        != len(scientific_groups)
        or manifest.get("num_primary_ineligible_complete_groups")
        != len(primary_ineligible_groups)
        or manifest.get("num_independent_base_groups") != len(scientific_groups)
    ):
        raise ValueError("Collection group summary counts are inconsistent")
    target = int(manifest.get("target_successful_seeds_per_task", 0))
    if target <= 0:
        raise ValueError("Collection target_successful_seeds_per_task is invalid")
    target_reached_by_task = {
        task: task_seed_counts[task] >= target for task in tasks
    }
    if (
        manifest.get("target_reached_by_task") != target_reached_by_task
        or manifest.get("target_reached") is not all(target_reached_by_task.values())
    ):
        raise ValueError("Collection target-reached fields are inconsistent")


    for task in tasks:
        seen_not_considered = False
        scientific_complete_before_suffix = 0
        for seed in seeds:
            outcome = outcomes_by_identity[(task, seed)]
            if outcome["status"] == "not_considered":
                if outcome.get("reason") != "target_success_count_already_reached":
                    raise ValueError(
                        f"Not-considered candidate has an invalid reason: {(task, seed)}"
                    )
                if not seen_not_considered and (
                    scientific_complete_before_suffix < target
                ):
                    raise ValueError(
                        f"Candidate suffix begins before the target was reached: {task}"
                    )
                seen_not_considered = True
                continue
            if seen_not_considered:
                raise ValueError(
                    f"Considered candidates are not an ordered prefix for task {task}"
                )
            group = groups_by_identity.get((task, seed))
            if group is not None and group.get("scientific_eligible") is True:
                scientific_complete_before_suffix += 1

    expected_scientific_ready = (
        tasks == list(PRIMARY_SCIENTIFIC_TASKS)
        and expected_preregistration["matches"] is True
        and manifest.get("development_retry_terminal_failures") is False
        and not any(
            outcome["status"] == "existing_group_invalid"
            for outcome in outcomes_by_identity.values()
        )
        and all(
            binding["format"] == FAILURE_RECEIPT_FORMAT
            and binding["failure_category"] == "planner_task_failure"
            for outcome in outcomes_by_identity.values()
            for binding in outcome.get("failure_receipt_bindings", [])
        )
        and all(task_seed_counts[task] >= 20 for task in tasks)
    )
    if manifest.get("scientific_ready") is not expected_scientific_ready:
        raise ValueError("Collection scientific_ready is inconsistent")
    contract = manifest.get("scientific_contract")
    if (
        not isinstance(contract, Mapping)
        or contract.get("selection_population") != SCIENTIFIC_SELECTION_POPULATION
        or contract.get("candidate_denominator_reporting_required") is not True
        or contract.get("runtime_task_config_sha256_by_task")
        != dict(runtime_config_hashes)
        or contract.get("candidate_failure_policy")
        != expected_preregistration.get("candidate_failure_policy")
        or contract.get("preregistration")
        != {
            key: expected_preregistration[key]
            for key in (
                "format",
                "protocol_id",
                "relative_path",
                "sha256",
                "ordered_candidate_seeds_sha256",
            )
        }
    ):
        raise ValueError("Collection scientific selection contract is missing")


def validate_bound_collection_manifest(
    collection_manifest_path: Path,
    pair_manifest_paths: Sequence[Path],
) -> dict[str, Any]:
    """Bind an analysis input set to the collection's complete denominator."""

    resolved_collection = collection_manifest_path.expanduser().resolve()
    if resolved_collection.name != "collection_manifest.json":
        raise ValueError("Scientific collection manifest must use its canonical filename")
    manifest = _read_json_mapping(resolved_collection)
    validate_collection_manifest(manifest)
    collection_root = resolved_collection.parent

    def expected_candidate_context(task_name: str, seed: int) -> dict[str, Any]:
        seed_index = manifest["candidate_seed_pool"]["seeds"].index(int(seed))
        return _normalize_candidate_context(
            {
                "preregistration": {
                    key: manifest["preregistration"][key]
                    for key in (
                        "format",
                        "protocol_id",
                        "relative_path",
                        "sha256",
                        "ordered_candidate_seeds_sha256",
                    )
                },
                "collection_preregistration_match": manifest[
                    "preregistration"
                ]["matches"],
                "candidate_seed_pool_count": len(
                    manifest["candidate_seed_pool"]["seeds"]
                ),
                "candidate_seed_pool_sha256": manifest[
                    "candidate_seed_pool"
                ]["sha256"],
                "candidate_index_for_task": seed_index,
                "candidate_considered_ordinal_for_task": seed_index + 1,
                "target_successful_seeds_per_task": (
                    20
                    if manifest["preregistration"]["matches"] is True
                    else manifest["target_successful_seeds_per_task"]
                ),
                "task_collection_scope": list(manifest["tasks"]),
                "task_collection_scope_sha256": stable_fingerprint(
                    manifest["tasks"]
                ),
            },
            task_name=task_name,
            seed=int(seed),
        )

    for outcome in manifest["candidate_denominator"]["all_candidates"]:
        task_name = str(outcome["task"])
        seed = int(outcome["seed"])
        for binding in outcome.get("failure_receipt_bindings", []):
            rebound = _bind_failure_receipt(
                output_root=collection_root,
                task_name=task_name,
                seed=seed,
                receipt_path=collection_root / binding["relative_path"],
                expected_candidate_context=(
                    expected_candidate_context(task_name, seed)
                    if binding["format"] == FAILURE_RECEIPT_FORMAT
                    else None
                ),
            )
            if rebound != binding:
                raise ValueError(
                    "Collection failure receipt content/hash binding mismatch: "
                    f"{binding['relative_path']}"
                )

    expected_scientific_paths: set[Path] = set()
    scientific_group_hashes: list[str] = []
    for group in manifest["groups"]:
        relative = Path(str(group["pair_manifest_relative_path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Collection pair manifest path escapes its root")
        pair_path = (collection_root / relative).resolve()
        try:
            pair_path.relative_to(collection_root)
        except ValueError as error:
            raise ValueError("Collection pair manifest path escapes its root") from error
        if not pair_path.is_file():
            raise FileNotFoundError(pair_path)
        if _file_sha256(pair_path) != group["pair_manifest_sha256"]:
            raise ValueError(f"Collection pair manifest hash mismatch: {pair_path}")
        pair_manifest = _read_json_mapping(pair_path)
        validate_pair_manifest(pair_manifest)
        identity = (
            str(pair_manifest.get("task_name", "")),
            int(pair_manifest.get("shared_base_seed", -1)),
        )
        if identity != (str(group["task"]), int(group["seed"])):
            raise ValueError(f"Collection/pair identity mismatch: {pair_path}")
        if pair_manifest.get("task_config_sha256") != manifest[
            "runtime_task_config_sha256_by_task"
        ][identity[0]]:
            raise ValueError(
                f"Collection/pair runtime task-config hash mismatch: {pair_path}"
            )
        pair_scientific = bool(
            pair_manifest.get("primary_causal_eligible") is True
            and pair_manifest.get("attempt_provenance", {}).get(
                "scientific_eligible"
            )
            is True
        )
        if (pair_manifest.get("primary_causal_eligible") is True) is not (
            group["primary_causal_eligible"] is True
        ):
            raise ValueError(
                f"Collection/pair primary causal eligibility mismatch: {pair_path}"
            )
        if pair_scientific is not (group["scientific_eligible"] is True):
            raise ValueError(f"Collection/pair scientific eligibility mismatch: {pair_path}")
        attempt = pair_manifest.get("attempt_provenance", {})
        if attempt.get("mode") in {
            "fresh_collection",
            "development_retry_terminal_failure",
        }:
            expected_context = expected_candidate_context(
                str(group["task"]), int(group["seed"])
            )
            if attempt.get("candidate_context") != expected_context:
                raise ValueError(
                    f"Collection/pair candidate context mismatch: {pair_path}"
                )
        if group["scientific_eligible"] is True:
            expected_scientific_paths.add(pair_path)
            scientific_group_hashes.append(str(group["pair_manifest_sha256"]))

    supplied = [path.expanduser().resolve() for path in pair_manifest_paths]
    if len(supplied) != len(set(supplied)):
        raise ValueError("Duplicate pair manifests were supplied to the audit")
    if set(supplied) != expected_scientific_paths:
        missing = sorted(str(path) for path in expected_scientific_paths - set(supplied))
        extra = sorted(str(path) for path in set(supplied) - expected_scientific_paths)
        raise ValueError(
            "Audit pair manifests differ from the collection's scientific set: "
            f"missing={missing}, extra={extra}"
        )
    return {
        "path": str(resolved_collection),
        "sha256": _file_sha256(resolved_collection),
        "format": manifest["format"],
        "scientific_ready": manifest["scientific_ready"],
        "selection_population": manifest["scientific_selection_population"],
        "candidate_task_seed_count": manifest["candidate_denominator"][
            "num_task_seed_candidates"
        ],
        "complete_groups": len(manifest["groups"]),
        "scientific_eligible_groups": len(expected_scientific_paths),
        "scientific_pair_set_sha256": stable_fingerprint(
            sorted(scientific_group_hashes)
        ),
        "candidate_status_counts_by_task": manifest["candidate_denominator"][
            "status_counts_by_task"
        ],
        "scientific_acceptance_rate_by_task": manifest[
            "candidate_denominator"
        ]["scientific_acceptance_rate_by_task"],
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robotwin-root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "third_party" / "RoboTwin",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--task", action="append", dest="tasks")
    parser.add_argument(
        "--seed",
        action="append",
        default=[],
        help="Integer or Python-style range start:stop[:step]; repeatable",
    )
    parser.add_argument(
        "--target-successful-seeds-per-task",
        type=int,
        default=20,
        help=(
            "Stop each task after this many strictly validated complete seed "
            "groups; failed candidates retain receipts and do not count"
        ),
    )
    parser.add_argument("--task-config", default=DEFAULT_TASK_CONFIG)
    parser.add_argument("--magnitude-m", type=float, default=0.04)
    parser.add_argument(
        "--skip-mirror-stress",
        action="store_true",
        help="Collect core sham/M/G only; mirror is optional stress in protocol v2",
    )
    parser.add_argument(
        "--development-retry-terminal-failures",
        action="store_true",
        help=(
            "DEVELOPMENT ONLY: explicitly retry a seed with a prior terminal "
            "scientific failure receipt; the override is recorded in the new receipt"
        ),
    )
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument(
        "--rebuild-existing-group",
        type=Path,
        help=(
            "Read-only audit all completed raw branches and rebuild pair/aligned "
            "indices without invoking the simulator or planner"
        ),
    )
    parser.add_argument(
        "--rebuild-output",
        type=Path,
        help=(
            "New JSON path for --rebuild-existing-group (default: "
            "pair_manifest.rebuilt_v2.json beside the legacy manifest)"
        ),
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.rebuild_output is not None and args.rebuild_existing_group is None:
        raise ValueError("--rebuild-output requires --rebuild-existing-group")
    if args.rebuild_existing_group is not None:
        if args.preflight_only or args.output_dir is not None or args.seed or args.tasks:
            raise ValueError(
                "--rebuild-existing-group is an isolated read/audit/reindex mode; "
                "do not combine it with collection/preflight arguments"
            )
        group_root = args.rebuild_existing_group.expanduser().resolve()
        branch_manifests = sorted(group_root.glob("*/branch_manifest.json"))
        if not branch_manifests:
            raise FileNotFoundError(
                f"No completed branch manifests below {group_root}"
            )
        identities = {
            (
                str(_read_json_mapping(path).get("task_name", "")),
                int(_read_json_mapping(path).get("seed", -1)),
            )
            for path in branch_manifests
        }
        if len(identities) != 1:
            raise ValueError(f"Completed branch identities disagree: {identities}")
        task_name, seed = next(iter(identities))
        if task_name not in PILOT_TASKS or seed < 0:
            raise ValueError(
                f"Unsupported completed group identity: task={task_name!r}, seed={seed}"
            )
        config = _load_runtime_config(
            args.robotwin_root.resolve(),
            task_name=task_name,
            task_config=args.task_config,
        )
        manifest = rebuild_pair_manifest_from_completed_group(
            group_root=group_root,
            config=config,
            output_path=args.rebuild_output,
        )
        destination = (
            group_root / "pair_manifest.rebuilt_v2.json"
            if args.rebuild_output is None
            else args.rebuild_output.expanduser().resolve()
        )
        print(
            json.dumps(
                {
                    "status": "rebuilt_to_new_output",
                    "task_name": task_name,
                    "seed": seed,
                    "output": str(destination),
                    "aligned_samples": len(manifest["aligned_samples"]),
                    "raw_branch_mutation": False,
                    "legacy_pair_manifest_replaced": False,
                },
                indent=2,
            ),
            flush=True,
        )
        return 0
    tasks = tuple(PRIMARY_SCIENTIFIC_TASKS if args.tasks is None else args.tasks)
    if len(tasks) != len(set(tasks)):
        raise ValueError("Each --task may be specified only once")
    unknown = sorted(set(tasks) - set(PILOT_TASKS))
    if unknown:
        raise ValueError(
            f"Only the pre-registered pilot tasks are implemented: {unknown}"
        )
    report = preflight(
        args.robotwin_root, task_names=tasks, task_config=args.task_config
    )
    if args.output_dir is not None:
        _json_atomic(args.output_dir.resolve() / "preflight.json", report)
    print(json.dumps(report, indent=2), flush=True)
    if args.preflight_only:
        return 0 if report["ready"] else 2
    if not report["ready"]:
        raise RuntimeError(
            "RoboTwin matched-pair preflight failed; no synthetic/partial real "
            f"pilot will be produced. Errors: {report['errors']}"
        )
    if args.output_dir is None:
        raise ValueError("--output-dir is required unless --preflight-only is used")
    if not np.isclose(
        float(args.magnitude_m),
        SCIENTIFIC_DECLARED_SHIFT_M,
        atol=1e-9,
        rtol=0.0,
    ):
        raise ValueError(
            "Canonical v2 collection is pre-registered at exactly "
            f"{SCIENTIFIC_DECLARED_SHIFT_M:.2f} m; use a separately versioned "
            "development protocol for magnitude ablations"
        )
    target_successes = int(args.target_successful_seeds_per_task)
    if target_successes <= 0:
        raise ValueError("--target-successful-seeds-per-task must be positive")


    seeds = _parse_seeds(args.seed or ["0:100"])
    robotwin_root = args.robotwin_root.resolve()
    runtime_configs_by_task = {
        task_name: _load_runtime_config(
            robotwin_root,
            task_name=task_name,
            task_config=args.task_config,
        )
        for task_name in tasks
    }
    runtime_task_config_sha256_by_task = {
        task_name: stable_fingerprint(dict(runtime_configs_by_task[task_name]))
        for task_name in tasks
    }
    preregistration = scientific_preregistration_status(
        tasks=tasks,
        seeds=seeds,
        task_config=args.task_config,
        magnitude_m=float(args.magnitude_m),
        runtime_task_config_sha256_by_task=(
            runtime_task_config_sha256_by_task
        ),
    )
    preregistration_binding = {
        key: preregistration[key]
        for key in (
            "format",
            "protocol_id",
            "relative_path",
            "sha256",
            "ordered_candidate_seeds_sha256",
        )
    }
    output_root = args.output_dir.resolve()
    collection_groups: list[dict[str, Any]] = []
    candidate_failures: list[dict[str, Any]] = []
    candidate_attempts_by_task: dict[str, int] = {task: 0 for task in tasks}
    candidate_considered_by_task: dict[str, int] = {task: 0 for task in tasks}
    reused_groups_by_task: dict[str, int] = {task: 0 for task in tasks}
    terminal_failures_skipped_by_task: dict[str, int] = {task: 0 for task in tasks}
    candidate_outcomes_by_task: dict[str, dict[int, dict[str, Any]]] = {
        task: {
            int(seed): {
                "task": task,
                "seed": int(seed),
                "status": "not_considered",
                "reason": "candidate_iteration_not_reached",
            }
            for seed in seeds
        }
        for task in tasks
    }
    with _working_directory(robotwin_root):
        for task_name in tasks:
            config = runtime_configs_by_task[task_name]
            factory = _task_factory(robotwin_root, task_name)
            successful_for_task = 0
            for seed in seeds:
                if successful_for_task >= target_successes:
                    break
                candidate_considered_by_task[task_name] += 1
                outcome = candidate_outcomes_by_task[task_name][int(seed)]


                outcome.pop("reason", None)
                candidate_context = {
                    "preregistration": preregistration_binding,
                    "collection_preregistration_match": preregistration[
                        "matches"
                    ],
                    "candidate_seed_pool_count": len(seeds),
                    "candidate_seed_pool_sha256": stable_fingerprint(seeds),
                    "candidate_index_for_task": seeds.index(seed),
                    "candidate_considered_ordinal_for_task": (
                        candidate_considered_by_task[task_name]
                    ),


                    "target_successful_seeds_per_task": (
                        20 if preregistration["matches"] is True else target_successes
                    ),
                    "task_collection_scope": list(tasks),
                    "task_collection_scope_sha256": stable_fingerprint(
                        list(tasks)
                    ),
                }
                try:
                    existing = _load_existing_complete_group(
                        output_root,
                        task_name=task_name,
                        seed=seed,
                        require_scientific_v2=True,
                        expected_candidate_context=candidate_context,
                        expected_task_config_sha256=(
                            runtime_task_config_sha256_by_task[task_name]
                        ),
                    )
                except Exception as error:


                    raise RuntimeError(
                        "Existing group blocks fail-closed collection for "
                        f"{task_name}/seed_{int(seed):06d}: {error}"
                    ) from error
                if existing is not None:
                    reused_groups_by_task[task_name] += 1
                    record = _collection_group_record(
                        existing,
                        task_name=task_name,
                        seed=seed,
                        source="existing_validated",
                    )
                    collection_groups.append(record)
                    if record["scientific_eligible"] is True:
                        successful_for_task += 1
                    primary_causal_eligible = record[
                        "primary_causal_eligible"
                    ]
                    outcome.update(
                        {
                            "status": (
                                "reused_complete_v2"
                                if primary_causal_eligible
                                else "complete_but_frame0_crosses_move_event"
                            ),
                            "reason": (
                                "existing_complete_scientific_eligible_group"
                                if record["scientific_eligible"] is True
                                else "existing_complete_auxiliary_not_scientific"
                            ),
                            "relative_path": record["relative_path"],
                            "pair_manifest_relative_path": record[
                                "pair_manifest_relative_path"
                            ],
                            "pair_manifest_sha256": record[
                                "pair_manifest_sha256"
                            ],
                            "scientific_eligible": record[
                                "scientific_eligible"
                            ],
                            "primary_causal_eligible": primary_causal_eligible,
                        }
                    )
                    print(
                        json.dumps(
                            {
                                "task": task_name,
                                "seed": seed,
                                "pairs": record["pairs"],
                                "status": "reused_complete",
                                "successful_groups_for_task": successful_for_task,
                                "target": target_successes,
                            }
                        ),
                        flush=True,
                    )
                    continue
                terminal_receipts = _load_terminal_failure_receipts(
                    output_root, task_name=task_name, seed=seed
                )
                for receipt in terminal_receipts:
                    if receipt.get("format") == FAILURE_RECEIPT_FORMAT:
                        if receipt.get("candidate_context") != candidate_context:
                            raise ValueError(
                                "Terminal failure receipt belongs to a different "
                                f"candidate denominator: {receipt['receipt_path']}"
                            )
                        if receipt.get("failure_category") != "planner_task_failure":
                            raise RuntimeError(
                                "Only planner/task failures may terminate a "
                                "candidate and advance the seed pool"
                            )
                    else:
                        raise ValueError(
                            "Legacy failure receipts cannot define a v3 "
                            f"collection denominator: {receipt['receipt_path']}"
                        )
                if terminal_receipts and not args.development_retry_terminal_failures:
                    terminal_failures_skipped_by_task[task_name] += 1
                    receipt_bindings = [
                        _bind_failure_receipt(
                            output_root=output_root,
                            task_name=task_name,
                            seed=int(seed),
                            receipt_path=receipt["receipt_path"],
                            expected_candidate_context=(
                                candidate_context
                                if receipt.get("format")
                                == FAILURE_RECEIPT_FORMAT
                                else None
                            ),
                        )
                        for receipt in terminal_receipts
                    ]
                    record = {
                        "task": task_name,
                        "seed": int(seed),
                        "status": "terminal_failure_not_retried",
                        "reason": "prior_scientific_failure_receipt_is_resume_terminal",
                        "failure_receipts": [
                            receipt["receipt_path"] for receipt in terminal_receipts
                        ],
                        "failure_receipt_bindings": receipt_bindings,
                        "failure_categories": sorted(
                            {
                                str(receipt.get("failure_category", "legacy_unclassified"))
                                for receipt in terminal_receipts
                            }
                        ),
                    }
                    candidate_failures.append(record)
                    outcome.update(record)
                    print(json.dumps(record), flush=True)
                    continue
                candidate_attempts_by_task[task_name] += 1
                interventions = default_interventions(
                    task_name, seed=seed, magnitude_m=args.magnitude_m
                )
                if args.skip_mirror_stress:
                    interventions = tuple(
                        intervention
                        for intervention in interventions
                        if intervention.kind != "MIRROR"
                    )
                try:
                    manifest = collect_matched_seed(
                        task_factory=factory,
                        task_name=task_name,
                        config=config,
                        seed=seed,
                        interventions=interventions,
                        output_root=output_root,
                        candidate_context=candidate_context,
                        development_retry_terminal_failure_override=(
                            args.development_retry_terminal_failures
                            and bool(terminal_receipts)
                        ),
                        prior_terminal_failure_receipts=[
                            receipt["receipt_path"] for receipt in terminal_receipts
                        ],
                    )
                    if (
                        manifest.get("format") != PAIR_FORMAT
                        or manifest.get("status") != "complete"
                        or manifest.get("core_complete") is not True
                        or not isinstance(manifest.get("completion_level"), str)
                        or not isinstance(manifest.get("branch_failures"), list)
                    ):
                        raise ValueError(
                            "collect_matched_seed returned a non-v2/non-core manifest"
                        )
                except Exception as error:
                    receipt = getattr(error, "geobind_failure_receipt", None)
                    if not isinstance(receipt, str) or not receipt:
                        raise RuntimeError(
                            "Candidate collection failed without a durable "
                            "terminal failure receipt; aborting the denominator"
                        ) from error
                    try:
                        receipt_binding = _bind_failure_receipt(
                            output_root=output_root,
                            task_name=task_name,
                            seed=int(seed),
                            receipt_path=receipt,
                            expected_candidate_context=candidate_context,
                        )
                    except Exception as binding_error:
                        raise RuntimeError(
                            "Candidate collection failure receipt could not be "
                            "bound; aborting the denominator"
                        ) from binding_error
                    if receipt_binding["failure_category"] != "planner_task_failure":
                        raise RuntimeError(
                            "Candidate collection encountered a non-candidate "
                            f"{receipt_binding['failure_category']} failure. The "
                            "receipt was preserved, this run is aborted, and the "
                            "seed pool must not advance."
                        ) from error
                    candidate_failures.append(
                        {
                            "task": task_name,
                            "seed": int(seed),
                            "status": "failed_candidate",
                            "reason": "candidate_collection_failed",
                            "failure_receipt": receipt,
                            "failure_receipt_bindings": [receipt_binding],
                            "exception_type": type(error).__name__,
                            "exception_message": str(error),
                            **getattr(error, "geobind_failure_metadata", {}),
                        }
                    )
                    outcome.update(candidate_failures[-1])
                    print(json.dumps(candidate_failures[-1]), flush=True)
                    continue
                record = _collection_group_record(
                    manifest,
                    task_name=task_name,
                    seed=seed,
                    source="newly_collected",
                )
                primary_causal_eligible = record["primary_causal_eligible"]
                if record["scientific_eligible"] is True:
                    successful_for_task += 1
                outcome.update(
                    {
                        "status": (
                            "newly_collected_complete_v2"
                            if primary_causal_eligible
                            else "complete_but_frame0_crosses_move_event"
                        ),
                        "reason": (
                            "core_complete_and_primary_causal_eligible"
                            if primary_causal_eligible
                            else "core_complete_but_not_a_frame0_direct_response"
                        ),
                        "relative_path": f"{task_name}/seed_{int(seed):06d}",
                        "completion_level": manifest["completion_level"],
                        "branch_failures": manifest["branch_failures"],
                        "primary_causal_eligible": primary_causal_eligible,
                    }
                )
                print(
                    json.dumps(
                        {
                            "task": task_name,
                            "seed": seed,
                            "pairs": len(manifest["pairs"]),
                            "status": manifest["status"],
                            "primary_causal_eligible": primary_causal_eligible,
                            "successful_groups_for_task": successful_for_task,
                            "target": target_successes,
                        }
                    ),
                    flush=True,
                )
                collection_groups.append(record)
                outcome["pair_manifest_relative_path"] = collection_groups[-1][
                    "pair_manifest_relative_path"
                ]
                outcome["pair_manifest_sha256"] = collection_groups[-1][
                    "pair_manifest_sha256"
                ]
                outcome["scientific_eligible"] = collection_groups[-1][
                    "scientific_eligible"
                ]
            if successful_for_task >= target_successes:
                for remaining_seed in seeds:
                    remaining = candidate_outcomes_by_task[task_name][
                        int(remaining_seed)
                    ]
                    if remaining["status"] == "not_considered":
                        remaining.update(
                            {
                                "reason": "target_success_count_already_reached",
                                "target_successful_seeds_per_task": target_successes,
                            }
                        )
    scientific_groups = [
        group for group in collection_groups if group["scientific_eligible"] is True
    ]
    task_seed_counts = {
        task_name: len(
            {group["seed"] for group in scientific_groups if group["task"] == task_name}
        )
        for task_name in tasks
    }
    scientific_ready = (
        list(tasks) == list(PRIMARY_SCIENTIFIC_TASKS)
        and preregistration["matches"] is True
        and not args.development_retry_terminal_failures
        and all(count >= 20 for count in task_seed_counts.values())
        and all(
            group["format"] == PAIR_FORMAT
            and group["core_complete"] is True
            and group["scientific_eligible"] is True
            and CORE_CHANGED_BRANCH_KINDS
            <= set(group["changed_branch_kinds"])
            for group in scientific_groups
        )
    )
    target_reached_by_task = {
        task_name: task_seed_counts[task_name] >= target_successes
        for task_name in tasks
    }
    target_reached = all(target_reached_by_task.values())
    candidate_status_counts_by_task = {
        task_name: dict(
            sorted(
                Counter(
                    outcome["status"]
                    for outcome in candidate_outcomes_by_task[task_name].values()
                ).items()
            )
        )
        for task_name in tasks
    }
    acceptance_rate_by_task = {
        task_name: (
            task_seed_counts[task_name] / candidate_considered_by_task[task_name]
            if candidate_considered_by_task[task_name]
            else 0.0
        )
        for task_name in tasks
    }
    collection_manifest = {
        "format": COLLECTION_FORMAT,
        "status": (
            "failed_no_complete_groups"
            if not collection_groups
            else "scientific_complete"
            if scientific_ready
            else "target_complete"
            if target_reached
            else "candidate_pool_exhausted"
        ),
        "scientific_ready": scientific_ready,
        "tasks": list(tasks),
        "task_config": str(args.task_config),
        "runtime_task_config_sha256_by_task": (
            runtime_task_config_sha256_by_task
        ),
        "requested_translation_m": float(args.magnitude_m),
        "preregistration": preregistration,
        "scientific_selection_population": SCIENTIFIC_SELECTION_POPULATION,
        "target_successful_seeds_per_task": target_successes,
        "target_reached": target_reached,
        "target_reached_by_task": target_reached_by_task,
        "candidate_seed_pool": {
            "seeds": seeds,
            "count": len(seeds),
            "minimum": min(seeds),
            "maximum": max(seeds),
            "sha256": stable_fingerprint(seeds),
        },
        "candidate_attempts_by_task": candidate_attempts_by_task,
        "candidate_considered_by_task": candidate_considered_by_task,
        "reused_complete_groups_by_task": reused_groups_by_task,
        "terminal_failures_skipped_by_task": terminal_failures_skipped_by_task,
        "development_retry_terminal_failures": bool(
            args.development_retry_terminal_failures
        ),
        "action_horizon": ACTION_HORIZON,
        "expert_action_offset": EXPERT_ACTION_OFFSET,
        "alignment_progress_bins": list(ALIGNMENT_PROGRESS_BINS),
        "tail_padding_allowed": False,
        "task_seed_counts": task_seed_counts,
        "num_complete_groups": len(collection_groups),
        "num_scientific_eligible_groups": len(scientific_groups),
        "num_primary_ineligible_complete_groups": (
            sum(
                group["primary_causal_eligible"] is False
                for group in collection_groups
            )
        ),

        "num_independent_base_groups": len(scientific_groups),
        "num_branch_pairs": sum(group["pairs"] for group in collection_groups),
        "num_failed_candidate_seeds": len(candidate_failures),
        "candidate_failures": candidate_failures,
        "candidate_denominator": {
            "format": CANDIDATE_DENOMINATOR_FORMAT,
            "num_tasks": len(tasks),
            "num_candidate_seeds_per_task": len(seeds),
            "num_task_seed_candidates": len(tasks) * len(seeds),
            "all_candidates": [
                candidate_outcomes_by_task[task_name][int(seed)]
                for task_name in tasks
                for seed in seeds
            ],
            "status_counts_by_task": candidate_status_counts_by_task,
            "scientific_acceptance_rate_by_task": acceptance_rate_by_task,
        },
        "num_optional_stress_branch_failures": sum(
            int(group["num_optional_stress_branch_failures"])
            for group in collection_groups
        ),
        "groups": collection_groups,
        "scientific_contract": {
            "required_tasks": list(PRIMARY_SCIENTIFIC_TASKS),
            "hard_oracle_only_tasks": sorted(
                set(PILOT_TASKS) - set(PRIMARY_SCIENTIFIC_TASKS)
            ),
            "minimum_independent_seeds_per_task": 20,
            "required_changed_branch_kinds_per_seed": sorted(
                CORE_CHANGED_BRANCH_KINDS
            ),
            "optional_stress_branch_kinds": sorted(
                OPTIONAL_STRESS_BRANCH_KINDS
            ),
            "optional_stress_affects_core_completeness": False,
            "uniform_single_post_operation_settle": S0_SETTLE_PROTOCOL,
            "pre_registered_balanced_branch_order": BRANCH_ORDER_PROTOCOL,
            "terminal_seed_failure_retry_policy": (
                "no_retry_without_explicit_development_override"
            ),
            "primary_estimand": "initial_state_layout_response",
            "selection_population": SCIENTIFIC_SELECTION_POPULATION,
            "selection_requires_joint_branch_success": [
                "base",
                SHAM_INTERVENTION_KIND,
                "m_shift",
                "g_shift",
            ],
            "candidate_denominator_reporting_required": True,
            "preregistration": preregistration_binding,
            "runtime_task_config_sha256_by_task": (
                runtime_task_config_sha256_by_task
            ),
            "candidate_failure_policy": preregistration.get(
                "candidate_failure_policy"
            ),
            "fresh_official_expert_for_every_branch": True,
            "action_horizon": ACTION_HORIZON,
            "expert_action_offset": EXPERT_ACTION_OFFSET,
            "alignment_progress_bins": list(ALIGNMENT_PROGRESS_BINS),
            "tail_padding_allowed": False,
        },
    }
    validate_collection_manifest(collection_manifest)
    _json_atomic(output_root / "collection_manifest.json", collection_manifest)
    print(json.dumps(collection_manifest, indent=2), flush=True)
    return 0 if target_reached else 2


if __name__ == "__main__":
    raise SystemExit(main())
