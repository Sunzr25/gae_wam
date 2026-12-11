#!/usr/bin/env python3
"""Collect a development-only RoboTwin GeoBind 1/2/4 cm calibration shard."""

from __future__ import annotations

import argparse
from collections import Counter
import copy
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import traceback
from typing import Any, Callable, Mapping, Sequence
import uuid

import numpy as np

from scripts.data import generate_robotwin2_matched_interventions as core
from scripts.data.robotwin_role_sidecar import (
    PILOT_ROLE_DEFINITIONS,
    PhysicalIntervention,
    default_interventions,
    role_schema,
)


PREREGISTRATION_FORMAT = (
    "robotwin2_geobind_magnitude_calibration_preregistration_v1"
)
SHARD_MANIFEST_FORMAT = "robotwin2_geobind_magnitude_calibration_shard_v1"
FAILURE_RECEIPT_FORMAT = "robotwin2_geobind_calibration_branch_failure_v1"
CALIBRATION_PROTOCOL_ID = "geobind_robotwin_magnitude_calibration_v1"
BRANCH_ORDER_PROTOCOL = "task_seed_global_ordinal_cyclic_latin_8branch_v1"
SHARD_ASSIGNMENT_PROTOCOL = "task_major_seed_minor_global_ordinal_mod_num_shards_v1"
SHARD_MANIFEST_NAME = "calibration_shard_manifest.json"
CANONICAL_MAGNITUDES_M = (0.01, 0.02, 0.04)
CANONICAL_BRANCH_KEYS = (
    "base",
    "sham_replan",
    "m_shift_01cm",
    "g_shift_01cm",
    "m_shift_02cm",
    "g_shift_02cm",
    "m_shift_04cm",
    "g_shift_04cm",
)
TERMINAL_BRANCH_STATUSES = frozenset({"complete", "planner_task_failure"})
ABORTING_BRANCH_STATUSES = frozenset(
    {"infrastructure_failure", "protocol_failure"}
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return payload


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _magnitude_tag(magnitude_m: float) -> str:
    centimetres = int(round(float(magnitude_m) * 100.0))
    if not np.isclose(magnitude_m, centimetres / 100.0, atol=1e-12, rtol=0.0):
        raise ValueError(f"Magnitude is not an integer number of cm: {magnitude_m}")
    return f"{centimetres:02d}cm"


def _branch_key(kind: str, magnitude_m: float) -> str:
    if kind not in {"m_shift", "g_shift"}:
        raise ValueError(f"Unknown physical branch kind: {kind}")
    return f"{kind}_{_magnitude_tag(magnitude_m)}"


def load_calibration_preregistration(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    resolved = path.expanduser().resolve()
    payload = _read_json(resolved)
    validate_calibration_preregistration(payload)
    binding = {
        "format": payload["format"],
        "protocol_id": payload["protocol_id"],
        "path": str(resolved),
        "sha256": _file_sha256(resolved),
    }
    return payload, binding


def validate_calibration_preregistration(payload: Mapping[str, Any]) -> None:
    if payload.get("format") != PREREGISTRATION_FORMAT:
        raise ValueError("Unexpected calibration preregistration format")
    if payload.get("protocol_id") != CALIBRATION_PROTOCOL_ID:
        raise ValueError("Unexpected calibration protocol_id")
    if payload.get("purpose") != "development_only_task_and_shift_selection":
        raise ValueError("Calibration purpose must remain development-only")
    if payload.get("scientific_evidence") is not False:
        raise ValueError("Calibration preregistration must set scientific_evidence=false")

    tasks = payload.get("tasks")
    if (
        not isinstance(tasks, list)
        or not tasks
        or any(not isinstance(task, str) or not task for task in tasks)
        or len(tasks) != len(set(tasks))
    ):
        raise ValueError("Calibration tasks must be a unique non-empty ordered list")
    unknown = sorted(set(tasks) - set(PILOT_ROLE_DEFINITIONS))
    if unknown:
        raise ValueError(f"Calibration tasks have no role schema: {unknown}")
    retained = payload.get("retained_primary_tasks")
    candidates = payload.get("replacement_candidate_tasks")
    if not isinstance(retained, list) or not isinstance(candidates, list):
        raise ValueError("Calibration retained/candidate task lists are required")
    if retained + candidates != tasks or len(candidates) != 2:
        raise ValueError(
            "Calibration task order must be retained tasks followed by two candidates"
        )

    schedule = payload.get("candidate_seed_schedule")
    if not isinstance(schedule, Mapping) or schedule.get("kind") != "explicit":
        raise ValueError("Calibration requires an explicit candidate seed schedule")
    seeds = schedule.get("seeds")
    if (
        not isinstance(seeds, list)
        or len(seeds) != 8
        or any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seeds)
        or len(seeds) != len(set(seeds))
    ):
        raise ValueError("Calibration must pin exactly eight unique non-negative seeds")
    confirmatory = payload.get("confirmatory_seed_policy")
    if (
        not isinstance(confirmatory, Mapping)
        or confirmatory.get("must_be_disjoint_from_calibration") is not True
        or not isinstance(confirmatory.get("minimum_seed"), int)
        or any(seed >= int(confirmatory["minimum_seed"]) for seed in seeds)
    ):
        raise ValueError("Calibration/confirmatory seed disjointness is not pinned")

    magnitudes = payload.get("magnitudes_m")
    if not isinstance(magnitudes, list) or len(magnitudes) != 3:
        raise ValueError("Calibration must contain three magnitudes")
    if not np.allclose(
        np.asarray(magnitudes, dtype=np.float64),
        np.asarray(CANONICAL_MAGNITUDES_M, dtype=np.float64),
        atol=1e-12,
        rtol=0.0,
    ):
        raise ValueError("Calibration magnitudes must be exactly 1/2/4 cm")

    if payload.get("task_config") != core.DEFAULT_TASK_CONFIG:
        raise ValueError("Calibration task_config differs from the audited config")
    for field in (
        "runtime_task_config_sha256_by_task",
        "role_schema_sha256_by_task",
        "intervention_axes_by_task",
    ):
        values = payload.get(field)
        if not isinstance(values, Mapping) or list(values) != tasks:
            raise ValueError(f"{field} must cover tasks in exact preregistered order")
    for task_name in tasks:
        expected_axes = dict(PILOT_ROLE_DEFINITIONS[task_name].default_shift_axes)
        if payload["intervention_axes_by_task"][task_name] != expected_axes:
            raise ValueError(f"Intervention axes drifted for {task_name}")

    contract = payload.get("branch_contract")
    if not isinstance(contract, Mapping):
        raise ValueError("Calibration branch contract is absent")
    if tuple(contract.get("canonical_order", ())) != CANONICAL_BRANCH_KEYS:
        raise ValueError("Calibration canonical branch order drifted")
    expected_contract = {
        "order_protocol": BRANCH_ORDER_PROTOCOL,
        "rotation": "global_bundle_ordinal_mod_8",
        "fresh_environment_and_official_replan_per_branch": True,
        "continue_after_planner_task_failure": True,
        "abort_after_protocol_or_infrastructure_failure": True,
        "partial_bundle_scientific_evidence": False,
    }
    for key, expected in expected_contract.items():
        if contract.get(key) != expected:
            raise ValueError(f"Calibration branch contract drifted at {key}")
    if payload.get("magnitude_group_required_branches") != [
        "base",
        "sham_replan",
        "m_shift",
        "g_shift",
    ]:
        raise ValueError("Magnitude group eligibility contract drifted")
    if payload.get("failure_policy") != {
        "planner_task_failure": (
            "terminal_branch_continue_other_preregistered_branches"
        ),
        "infrastructure_failure": "abort_shard_retry_same_branch",
        "protocol_failure": "abort_shard_require_new_resolved_protocol_run",
    }:
        raise ValueError("Calibration failure policy drifted")
    if payload.get("selection_gate") != {
        "minimum_base_successes_of_8": 6,
        "minimum_sham_successes_of_8": 6,
        "minimum_complete_groups_of_8": 5,
        "minimum_positive_delta_m_fraction": 0.8,
        "choose_smallest_passing_magnitude": True,
        "frame0_g_shift_is_diagnostic_not_positive_gate": True,
    }:
        raise ValueError("Calibration selection gate drifted")


def calibration_bundle_schedule(preregistration: Mapping[str, Any]) -> list[dict[str, Any]]:
    seeds = preregistration["candidate_seed_schedule"]["seeds"]
    result: list[dict[str, Any]] = []
    for task_name in preregistration["tasks"]:
        for seed in seeds:
            ordinal = len(result)
            result.append(
                {
                    "bundle_id": f"{task_name}:seed_{int(seed):06d}",
                    "task": task_name,
                    "seed": int(seed),
                    "global_ordinal": ordinal,
                }
            )
    return result


def assigned_calibration_bundles(
    preregistration: Mapping[str, Any], *, shard_index: int, num_shards: int
) -> list[dict[str, Any]]:
    if num_shards <= 0 or shard_index < 0 or shard_index >= num_shards:
        raise ValueError("Invalid calibration shard index/count")
    return [
        bundle
        for bundle in calibration_bundle_schedule(preregistration)
        if int(bundle["global_ordinal"]) % num_shards == shard_index
    ]


def _branch_specs(task_name: str, seed: int) -> dict[str, dict[str, Any]]:
    specs: dict[str, dict[str, Any]] = {
        "base": {
            "branch_key": "base",
            "branch_kind": "base",
            "branch_id": "base",
            "magnitude_m": None,
            "intervention": None,
        },
        "sham_replan": {
            "branch_key": "sham_replan",
            "branch_kind": core.SHAM_INTERVENTION_KIND,
            "branch_id": core.SHAM_INTERVENTION_KIND,
            "magnitude_m": None,
            "intervention": None,
        },
    }
    for magnitude_m in CANONICAL_MAGNITUDES_M:
        interventions = {
            core._intervention_kind_label(intervention): intervention
            for intervention in default_interventions(
                task_name, seed=int(seed), magnitude_m=float(magnitude_m)
            )
            if intervention.kind != "MIRROR"
        }
        for kind in ("m_shift", "g_shift"):
            intervention = interventions[kind]
            key = _branch_key(kind, magnitude_m)
            specs[key] = {
                "branch_key": key,
                "branch_kind": kind,
                "branch_id": intervention.intervention_id,
                "magnitude_m": float(magnitude_m),
                "intervention": intervention,
            }
    if tuple(specs) != CANONICAL_BRANCH_KEYS:
        raise RuntimeError(f"Internal calibration branch order drifted: {tuple(specs)}")
    return specs


def planned_branch_order(global_ordinal: int) -> list[str]:
    rotation = int(global_ordinal) % len(CANONICAL_BRANCH_KEYS)
    canonical = list(CANONICAL_BRANCH_KEYS)
    return canonical[rotation:] + canonical[:rotation]


def _serializable_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    intervention = spec["intervention"]
    return {
        "branch_key": spec["branch_key"],
        "branch_kind": spec["branch_kind"],
        "branch_id": spec["branch_id"],
        "magnitude_m": spec["magnitude_m"],
        "intervention": (
            None
            if intervention is None
            else core._json_safe(asdict(intervention))
        ),
    }


def _new_branch_state(spec: Mapping[str, Any], *, planned_index: int) -> dict[str, Any]:
    return {
        **_serializable_spec(spec),
        "planned_order_index": int(planned_index),
        "status": "not_attempted",
        "attempt_count": 0,
        "attempts": [],
        "branch_relative_path": None,
        "branch_manifest_sha256": None,
        "result_summary": None,
    }


def _new_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    specs = _branch_specs(str(bundle["task"]), int(bundle["seed"]))
    order = planned_branch_order(int(bundle["global_ordinal"]))
    branches = {
        key: _new_branch_state(specs[key], planned_index=index)
        for index, key in enumerate(order)
    }
    payload = {
        **dict(bundle),
        "planned_branch_order": order,
        "status": "not_started",
        "branches": branches,
        "magnitude_groups": [],
        "bundle_audit": {},
    }
    _refresh_bundle(payload)
    return payload


def _magnitude_groups(branches: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    for magnitude_m in CANONICAL_MAGNITUDES_M:
        keys = [
            "base",
            "sham_replan",
            _branch_key("m_shift", magnitude_m),
            _branch_key("g_shift", magnitude_m),
        ]
        statuses = {key: str(branches[key]["status"]) for key in keys}
        eligible = all(status == "complete" for status in statuses.values())
        groups.append(
            {
                "magnitude_m": float(magnitude_m),
                "required_branch_keys": keys,
                "branch_statuses": statuses,
                "calibration_eligible": eligible,
                "scientific_evidence": False,
                "ineligibility_reasons": [
                    f"{key}:{status}"
                    for key, status in statuses.items()
                    if status != "complete"
                ],
            }
        )
    return groups


def _refresh_bundle(bundle: dict[str, Any]) -> None:
    branches = bundle["branches"]
    statuses = [str(branch["status"]) for branch in branches.values()]
    if all(status in TERMINAL_BRANCH_STATUSES for status in statuses):
        status = "attempted_complete"
    elif any(status in ABORTING_BRANCH_STATUSES for status in statuses):
        status = "aborted"
    elif any(status != "not_attempted" for status in statuses):
        status = "in_progress"
    else:
        status = "not_started"
    complete_summaries = [
        branch["result_summary"]
        for branch in branches.values()
        if branch["status"] == "complete"
    ]
    scene_fingerprints = {
        summary["non_intervention_scene_fingerprint"]
        for summary in complete_summaries
    }
    plan_ids = [summary["expert_plan_id"] for summary in complete_summaries]
    bundle["status"] = status
    bundle["magnitude_groups"] = _magnitude_groups(branches)
    bundle["bundle_audit"] = {
        "attempted_branch_count": sum(status != "not_attempted" for status in statuses),
        "terminal_branch_count": sum(status in TERMINAL_BRANCH_STATUSES for status in statuses),
        "successful_branch_count": sum(status == "complete" for status in statuses),
        "planner_task_failure_count": sum(
            status == "planner_task_failure" for status in statuses
        ),
        "completed_scene_fingerprints_match": len(scene_fingerprints) <= 1,
        "completed_expert_plan_ids_unique": len(plan_ids) == len(set(plan_ids)),
        "partial_bundle_scientific_evidence": False,
    }


def _refresh_manifest(manifest: dict[str, Any]) -> None:
    for bundle in manifest["bundles"]:
        _refresh_bundle(bundle)
    branch_statuses = Counter(
        branch["status"]
        for bundle in manifest["bundles"]
        for branch in bundle["branches"].values()
    )
    eligible_by_task_magnitude: dict[str, dict[str, int]] = {}
    for task_name in manifest["tasks"]:
        eligible_by_task_magnitude[task_name] = {
            _magnitude_tag(magnitude_m): 0
            for magnitude_m in CANONICAL_MAGNITUDES_M
        }
    for bundle in manifest["bundles"]:
        for group in bundle["magnitude_groups"]:
            if group["calibration_eligible"] is True:
                eligible_by_task_magnitude[bundle["task"]][
                    _magnitude_tag(group["magnitude_m"])
                ] += 1
    terminal_bundles = sum(
        bundle["status"] == "attempted_complete" for bundle in manifest["bundles"]
    )
    manifest["totals"] = {
        "assigned_bundle_count": len(manifest["bundles"]),
        "attempted_complete_bundle_count": terminal_bundles,
        "assigned_branch_count": len(manifest["bundles"]) * len(CANONICAL_BRANCH_KEYS),
        "branch_attempt_count": sum(
            int(branch["attempt_count"])
            for bundle in manifest["bundles"]
            for branch in bundle["branches"].values()
        ),
        "branch_status_counts": dict(sorted(branch_statuses.items())),
        "calibration_eligible_group_count": sum(
            group["calibration_eligible"] is True
            for bundle in manifest["bundles"]
            for group in bundle["magnitude_groups"]
        ),
        "calibration_eligible_groups_by_task_magnitude": eligible_by_task_magnitude,
    }
    if manifest.get("aborted_failure") is not None:
        manifest["status"] = "aborted"
    elif terminal_bundles == len(manifest["bundles"]):
        manifest["status"] = "complete"
    elif any(bundle["status"] != "not_started" for bundle in manifest["bundles"]):
        manifest["status"] = "in_progress"
    else:
        manifest["status"] = "initialized"
    manifest["updated_at_utc"] = _utc_now()


def new_shard_manifest(
    preregistration: Mapping[str, Any],
    preregistration_binding: Mapping[str, Any],
    *,
    shard_index: int,
    num_shards: int,
) -> dict[str, Any]:
    assigned = assigned_calibration_bundles(
        preregistration, shard_index=shard_index, num_shards=num_shards
    )
    manifest = {
        "format": SHARD_MANIFEST_FORMAT,
        "protocol_id": CALIBRATION_PROTOCOL_ID,
        "status": "initialized",
        "scientific_evidence": False,
        "selection_only": True,
        "preregistration": dict(preregistration_binding),
        "shard": {
            "index": int(shard_index),
            "num_shards": int(num_shards),
            "assignment_protocol": SHARD_ASSIGNMENT_PROTOCOL,
        },
        "task_config": preregistration["task_config"],
        "tasks": list(preregistration["tasks"]),
        "magnitudes_m": list(preregistration["magnitudes_m"]),
        "assigned_bundle_identities": [dict(bundle) for bundle in assigned],
        "bundles": [_new_bundle(bundle) for bundle in assigned],
        "totals": {},
        "aborted_failure": None,
        "created_at_utc": _utc_now(),
        "updated_at_utc": _utc_now(),
    }
    _refresh_manifest(manifest)
    validate_calibration_shard_manifest(
        manifest,
        preregistration=preregistration,
        preregistration_sha256=str(preregistration_binding["sha256"]),
    )
    return manifest


def _result_summary(result: core.BranchResult) -> dict[str, Any]:
    return {
        "branch_id": result.branch_id,
        "task_name": result.task_name,
        "seed": int(result.seed),
        "intervention_kind": result.intervention_kind,
        "expert_invocation_id": result.expert_invocation_id,
        "expert_plan_id": result.expert_plan_id,
        "trajectory_sha256": result.trajectory_sha256,
        "num_role_frames": int(result.num_role_frames),
        "non_intervention_scene_fingerprint": (
            result.non_intervention_scene_fingerprint
        ),
        "pre_operation_nuisance_fingerprint": (
            result.pre_operation_nuisance_fingerprint
        ),
        "post_settle_nuisance_fingerprint": (
            result.post_settle_nuisance_fingerprint
        ),
        "intervention_axis": int(result.intervention_axis),
        "intervention_direction": float(result.intervention_direction),
        "role_delta_xyz_actual": result.role_delta_xyz_actual,
    }


def _validate_result_against_spec(
    result: core.BranchResult,
    *,
    bundle: Mapping[str, Any],
    state: Mapping[str, Any],
) -> None:
    if (
        result.task_name != bundle["task"]
        or int(result.seed) != int(bundle["seed"])
        or result.branch_id != state["branch_id"]
        or result.intervention_kind != state["branch_kind"]
        or result.expert_replanned is not True
        or result.need_plan is not True
        or result.action_path_reused is not False
        or result.official_expert_entrypoint != "play_once"
        or result.replan_provenance != core.REPLAN_PROVENANCE
        or int(result.collection_protocol_version) != 2
        or result.settle_protocol != core.S0_SETTLE_PROTOCOL
        or int(result.post_operation_check_stable_calls) != 1
        or result.post_operation_stable is not True
        or result.nuisance_capture_protocol != core.NUISANCE_CAPTURE_PROTOCOL
        or result.branch_order_protocol != BRANCH_ORDER_PROTOCOL
        or int(result.planned_order_index) != int(state["planned_order_index"])
        or int(result.actual_attempt_index) != int(state["planned_order_index"])
    ):
        raise ValueError(
            f"Calibration branch result disagrees with plan: {bundle['bundle_id']}/"
            f"{state['branch_key']}"
        )
    for snapshot, fingerprint, label in (
        (
            result.pre_operation_nuisance_snapshot,
            result.pre_operation_nuisance_fingerprint,
            "pre_operation_nuisance",
        ),
        (
            result.post_settle_nuisance_snapshot,
            result.post_settle_nuisance_fingerprint,
            "post_settle_nuisance",
        ),
    ):
        if (
            not isinstance(snapshot, Mapping)
            or core.stable_fingerprint(snapshot) != fingerprint
        ):
            raise ValueError(
                f"Calibration branch has an invalid {label} binding: "
                f"{bundle['bundle_id']}/{state['branch_key']}"
            )
    if state["intervention"] is None:
        if (
            result.intervention is not None
            or result.intervention_applied is not False
            or result.role_delta_xyz_actual
        ):
            raise ValueError("Base/sham calibration branch changed physical geometry")
    else:
        if result.intervention != state["intervention"] or result.intervention_applied is not True:
            raise ValueError("Physical calibration branch intervention payload drifted")
        member = {
            "branch_id": result.branch_id,
            "intervention_kind": result.intervention_kind,
            "role_delta_xyz_actual": result.role_delta_xyz_actual,
        }
        core._validate_measured_translation(
            pair_id=f"calibration:{bundle['bundle_id']}:{state['branch_key']}",
            branch_payload=asdict(result),
            changed_member=member,
            axis=int(result.intervention_axis),
            direction=float(result.intervention_direction),
            expected_magnitude_m=float(state["magnitude_m"]),
        )


def _completed_results(
    bundle: Mapping[str, Any], *, candidate: core.BranchResult | None = None
) -> list[core.BranchResult]:
    results: list[core.BranchResult] = []
    for state in bundle["branches"].values():
        if state["status"] != "complete":
            continue
        result_payload = state.get("_runtime_result")
        if not isinstance(result_payload, core.BranchResult):
            continue
        results.append(result_payload)
    if candidate is not None:
        results.append(candidate)
    return results


def _audit_cross_branch_results(results: Sequence[core.BranchResult]) -> None:
    if not results:
        return
    if len({result.non_intervention_scene_fingerprint for result in results}) != 1:
        raise ValueError("Calibration branches did not start from one matched scene")
    plan_ids = [result.expert_plan_id for result in results]
    invocation_ids = [result.expert_invocation_id for result in results]
    if len(plan_ids) != len(set(plan_ids)) or len(invocation_ids) != len(set(invocation_ids)):
        raise ValueError("Calibration branches reused an expert plan/invocation id")
    bases = [result for result in results if result.intervention_kind == "base"]
    if len(bases) > 1:
        raise ValueError("Calibration bundle contains multiple base branches")
    if bases:
        base = bases[0]
        for changed in results:
            if changed is base:
                continue
            audit = core._audit_pair_nuisance(base, changed)
            if audit.get("passed") is not True:
                raise ValueError("Calibration nuisance audit did not pass")


def _receipt_path(
    output_root: Path,
    *,
    bundle: Mapping[str, Any],
    branch_key: str,
    attempt_id: str,
) -> Path:
    return (
        output_root
        / "_failures"
        / str(bundle["task"])
        / f"seed_{int(bundle['seed']):06d}"
        / branch_key
        / f"attempt_{attempt_id}.failure.json"
    )


def _write_failure_receipt(
    output_root: Path,
    *,
    manifest: Mapping[str, Any],
    bundle: Mapping[str, Any],
    state: Mapping[str, Any],
    attempt_id: str,
    category: str,
    subtype: str,
    stage: str,
    error: BaseException,
    temporary_path: Path | None,
    temporary_removed: bool,
) -> tuple[Path, dict[str, Any]]:
    receipt = _receipt_path(
        output_root,
        bundle=bundle,
        branch_key=str(state["branch_key"]),
        attempt_id=attempt_id,
    )
    if receipt.exists():
        raise FileExistsError(
            f"Refusing to overwrite a calibration failure receipt: {receipt}"
        )
    payload = {
        "format": FAILURE_RECEIPT_FORMAT,
        "protocol_id": CALIBRATION_PROTOCOL_ID,
        "scientific_evidence": False,
        "selection_only": True,
        "task": bundle["task"],
        "seed": int(bundle["seed"]),
        "bundle_id": bundle["bundle_id"],
        "global_ordinal": int(bundle["global_ordinal"]),
        "branch_key": state["branch_key"],
        "branch_id": state["branch_id"],
        "branch_kind": state["branch_kind"],
        "magnitude_m": state["magnitude_m"],
        "attempt_id": attempt_id,
        "failure_category": category,
        "failure_subtype": subtype,
        "failure_stage": stage,
        "resume_terminal": category == "planner_task_failure",
        "retry_same_branch": category == "infrastructure_failure",
        "protocol_blocking": category == "protocol_failure",
        "preregistration": dict(manifest["preregistration"]),
        "shard": dict(manifest["shard"]),
        "exception_type": type(error).__name__,
        "exception_message": str(error),
        "exception_traceback": "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        ),
        "temporary_path": None if temporary_path is None else str(temporary_path),
        "temporary_removed": bool(temporary_removed),
        "recorded_at_utc": _utc_now(),
    }
    core._json_atomic(receipt, payload)
    return receipt, payload


def _attempt_record_from_receipt(
    receipt: Path, payload: Mapping[str, Any], *, output_root: Path
) -> dict[str, Any]:
    return {
        "attempt_id": payload["attempt_id"],
        "status": "failed",
        "failure_category": payload["failure_category"],
        "failure_subtype": payload["failure_subtype"],
        "failure_stage": payload["failure_stage"],
        "receipt_relative_path": receipt.resolve().relative_to(
            output_root.resolve()
        ).as_posix(),
        "receipt_sha256": _file_sha256(receipt),
        "recorded_at_utc": payload["recorded_at_utc"],
    }


def _validate_failure_receipt(
    path: Path,
    *,
    output_root: Path,
    manifest: Mapping[str, Any],
    bundle: Mapping[str, Any],
    state: Mapping[str, Any],
) -> dict[str, Any]:
    resolved = path.resolve()
    try:
        resolved.relative_to(output_root.resolve())
    except ValueError as error:
        raise ValueError(f"Calibration receipt escapes its shard root: {path}") from error
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    payload = _read_json(resolved)
    attempt_id = payload.get("attempt_id")
    if not isinstance(attempt_id, str) or not attempt_id:
        raise ValueError(f"Calibration receipt lacks an attempt id: {resolved}")
    expected = _receipt_path(
        output_root,
        bundle=bundle,
        branch_key=str(state["branch_key"]),
        attempt_id=attempt_id,
    ).resolve()
    category = payload.get("failure_category")
    if (
        resolved != expected
        or payload.get("format") != FAILURE_RECEIPT_FORMAT
        or payload.get("protocol_id") != CALIBRATION_PROTOCOL_ID
        or payload.get("scientific_evidence") is not False
        or payload.get("selection_only") is not True
        or payload.get("preregistration") != manifest["preregistration"]
        or payload.get("shard") != manifest["shard"]
        or payload.get("task") != bundle["task"]
        or int(payload.get("seed", -1)) != int(bundle["seed"])
        or payload.get("bundle_id") != bundle["bundle_id"]
        or int(payload.get("global_ordinal", -1))
        != int(bundle["global_ordinal"])
        or payload.get("branch_key") != state["branch_key"]
        or payload.get("branch_id") != state["branch_id"]
        or payload.get("branch_kind") != state["branch_kind"]
        or payload.get("magnitude_m") != state["magnitude_m"]
        or category
        not in {
            "planner_task_failure",
            "infrastructure_failure",
            "protocol_failure",
        }
        or not isinstance(payload.get("failure_subtype"), str)
        or not payload["failure_subtype"]
        or not isinstance(payload.get("failure_stage"), str)
        or not payload["failure_stage"]
        or not isinstance(payload.get("recorded_at_utc"), str)
        or not payload["recorded_at_utc"]
    ):
        raise ValueError(f"Calibration failure receipt is invalid: {resolved}")
    if (
        payload.get("resume_terminal") is not (category == "planner_task_failure")
        or payload.get("retry_same_branch") is not (
            category == "infrastructure_failure"
        )
        or payload.get("protocol_blocking") is not (category == "protocol_failure")
    ):
        raise ValueError(f"Calibration receipt disposition drifted: {resolved}")
    return payload


def _reconcile_failure_receipts(
    output_root: Path,
    *,
    manifest: Mapping[str, Any],
    bundle: Mapping[str, Any],
    state: dict[str, Any],
) -> None:
    """Recover the receipt-before-manifest crash window without rerunning it."""

    receipt_dir = _receipt_path(
        output_root,
        bundle=bundle,
        branch_key=str(state["branch_key"]),
        attempt_id="placeholder",
    ).parent
    discovered: dict[str, tuple[Path, dict[str, Any]]] = {}
    if receipt_dir.exists():
        if not receipt_dir.is_dir():
            raise NotADirectoryError(receipt_dir)
        for path in sorted(receipt_dir.glob("attempt_*.failure.json")):
            payload = _validate_failure_receipt(
                path,
                output_root=output_root,
                manifest=manifest,
                bundle=bundle,
                state=state,
            )
            attempt_id = str(payload["attempt_id"])
            if attempt_id in discovered:
                raise ValueError(
                    f"Duplicate calibration failure receipt id: {attempt_id}"
                )
            discovered[attempt_id] = (path.resolve(), payload)

    known: dict[str, dict[str, Any]] = {
        str(attempt["attempt_id"]): attempt for attempt in state["attempts"]
    }
    for attempt_id, attempt in known.items():
        if attempt.get("status") != "failed":
            continue
        if attempt_id not in discovered:
            raise FileNotFoundError(
                output_root / str(attempt.get("receipt_relative_path"))
            )
        path, payload = discovered[attempt_id]
        expected_record = _attempt_record_from_receipt(
            path, payload, output_root=output_root
        )
        if attempt != expected_record:
            raise ValueError(
                f"Calibration attempt/receipt binding changed: {path}"
            )

    for attempt_id, (path, payload) in discovered.items():
        if attempt_id in known:
            continue
        state["attempts"].append(
            _attempt_record_from_receipt(
                path, payload, output_root=output_root
            )
        )
    state["attempts"].sort(
        key=lambda attempt: (
            str(attempt["recorded_at_utc"]),
            str(attempt["attempt_id"]),
        )
    )
    state["attempt_count"] = len(state["attempts"])
    failed_attempts = [
        attempt for attempt in state["attempts"] if attempt["status"] == "failed"
    ]
    planner_indices = [
        index
        for index, attempt in enumerate(failed_attempts)
        if attempt["failure_category"] == "planner_task_failure"
    ]
    if planner_indices and planner_indices != [len(failed_attempts) - 1]:
        raise ValueError(
            "A terminal planner receipt is not the final failed attempt"
        )
    if any(
        attempt["failure_category"] == "protocol_failure"
        for attempt in failed_attempts
    ):
        state["status"] = "protocol_failure"
        error = RuntimeError(
            "Recovered a protocol-failure receipt; this calibration root is blocked"
        )
        error.geobind_failure_category = "protocol_failure"
        error.geobind_failure_stage = "failure_receipt_reconciliation"
        error.geobind_failure_subtype = "recovered_protocol_failure_receipt"
        raise error
    if planner_indices:
        state["status"] = "planner_task_failure"
    elif failed_attempts:
        state["status"] = "infrastructure_failure"


def _recover_orphaned_temporaries(
    output_root: Path,
    *,
    manifest: dict[str, Any],
    bundle: dict[str, Any],
    state: dict[str, Any],
    branch_parent: Path,
) -> None:
    pattern = f".{state['branch_id']}.attempt-*.tmp"
    for temporary in sorted(branch_parent.glob(pattern)):
        if not temporary.is_dir():
            raise RuntimeError(f"Unexpected non-directory branch temporary: {temporary}")
        attempt_id = temporary.name.rsplit(".attempt-", maxsplit=1)[-1]
        attempt_id = attempt_id.removesuffix(".tmp")
        known_attempt = next(
            (
                attempt
                for attempt in state["attempts"]
                if attempt["attempt_id"] == attempt_id
            ),
            None,
        )
        error = RuntimeError(
            "Recovered an interrupted calibration branch attempt before retry"
        )
        shutil.rmtree(temporary)
        if known_attempt is not None:
            if known_attempt["status"] != "failed":
                raise ValueError(
                    "An orphan temporary reuses a successful attempt id"
                )
            if known_attempt["failure_category"] == "planner_task_failure":


                continue
            if known_attempt["failure_category"] != "infrastructure_failure":
                raise ValueError(
                    "A blocking protocol attempt left an unexpected temporary"
                )
            attempt_id = f"orphan-recovery-{uuid.uuid4().hex}"
        receipt, payload = _write_failure_receipt(
            output_root,
            manifest=manifest,
            bundle=bundle,
            state=state,
            attempt_id=attempt_id,
            category="infrastructure_failure",
            subtype="interrupted_attempt_orphan",
            stage="orphan_recovery",
            error=error,
            temporary_path=temporary,
            temporary_removed=not temporary.exists(),
        )
        state["attempts"].append(
            _attempt_record_from_receipt(receipt, payload, output_root=output_root)
        )
        state["attempt_count"] = len(state["attempts"])


def _load_runtime_completed_results(output_root: Path, bundle: dict[str, Any]) -> None:
    for state in bundle["branches"].values():
        if state["status"] != "complete":
            continue
        relative = state.get("branch_relative_path")
        if not isinstance(relative, str) or not relative:
            raise ValueError("Complete calibration branch lacks a relative path")
        branch_root = (output_root / relative).resolve()
        try:
            branch_root.relative_to(output_root.resolve())
        except ValueError as error:
            raise ValueError("Calibration branch path escapes shard root") from error
        result, _ = core._load_and_audit_completed_branch(branch_root)
        _validate_result_against_spec(result, bundle=bundle, state=state)
        if _file_sha256(branch_root / "branch_manifest.json") != state[
            "branch_manifest_sha256"
        ]:
            raise ValueError("Calibration branch manifest hash changed")
        state["_runtime_result"] = result
    _audit_cross_branch_results(_completed_results(bundle))


def _strip_runtime_fields(manifest: dict[str, Any]) -> dict[str, Any]:
    for bundle in manifest["bundles"]:
        for state in bundle["branches"].values():
            state.pop("_runtime_result", None)
    return manifest


def _publish_manifest(output_root: Path, manifest: dict[str, Any]) -> None:
    _refresh_manifest(manifest)
    serializable = _strip_runtime_fields(copy.deepcopy(manifest))
    serializable = json.loads(json.dumps(serializable))
    validate_calibration_shard_manifest(
        serializable,
        preregistration=None,
        preregistration_sha256=str(serializable["preregistration"]["sha256"]),
    )
    core._json_atomic(output_root / SHARD_MANIFEST_NAME, serializable)


def _collect_one_branch(
    *,
    output_root: Path,
    manifest: dict[str, Any],
    bundle: dict[str, Any],
    state: dict[str, Any],
    task_factory: Callable[[], Any],
    config: Mapping[str, Any],
    collector: Callable[..., core.BranchResult] = core.collect_expert_branch,
) -> None:
    if state["status"] in TERMINAL_BRANCH_STATUSES:
        return
    if state["status"] == "protocol_failure":
        raise RuntimeError(
            "A prior protocol failure blocks this calibration root; use a new "
            "versioned run after fixing the protocol"
        )
    branch_parent = (
        output_root
        / "bundles"
        / str(bundle["task"])
        / f"seed_{int(bundle['seed']):06d}"
        / "branches"
    )
    branch_parent.mkdir(parents=True, exist_ok=True)
    _reconcile_failure_receipts(
        output_root,
        manifest=manifest,
        bundle=bundle,
        state=state,
    )
    _recover_orphaned_temporaries(
        output_root,
        manifest=manifest,
        bundle=bundle,
        state=state,
        branch_parent=branch_parent,
    )
    if state["status"] == "planner_task_failure":
        return
    final = branch_parent / str(state["branch_id"])
    if final.exists():
        result, _ = core._load_and_audit_completed_branch(final)
        _validate_result_against_spec(result, bundle=bundle, state=state)
        _audit_cross_branch_results(
            _completed_results(bundle, candidate=result)
        )
        attempt_id = uuid.uuid4().hex
        state["attempts"].append(
            {
                "attempt_id": attempt_id,
                "status": "recovered_complete",
                "failure_category": None,
                "failure_subtype": None,
                "failure_stage": None,
                "receipt_relative_path": None,
                "receipt_sha256": None,
                "recorded_at_utc": _utc_now(),
            }
        )
        state["status"] = "complete"
        state["attempt_count"] = len(state["attempts"])
        state["branch_relative_path"] = final.resolve().relative_to(
            output_root.resolve()
        ).as_posix()
        state["branch_manifest_sha256"] = _file_sha256(
            final / "branch_manifest.json"
        )
        state["result_summary"] = _result_summary(result)
        state["_runtime_result"] = result
        return

    attempt_id = uuid.uuid4().hex
    temporary = branch_parent / f".{state['branch_id']}.attempt-{attempt_id}.tmp"
    branch_output = temporary / str(state["branch_id"])
    if temporary.exists() or branch_output.exists():
        raise FileExistsError(f"Refusing conflicting branch temporary: {temporary}")
    intervention_payload = state["intervention"]
    intervention = (
        None
        if intervention_payload is None
        else PhysicalIntervention(**dict(intervention_payload))
    )
    try:
        result = collector(
            task_factory=task_factory,
            task_name=str(bundle["task"]),
            config=config,
            seed=int(bundle["seed"]),
            branch_id=str(state["branch_id"]),
            output_dir=branch_output,
            intervention=intervention,
            branch_kind=str(state["branch_kind"]),
            planned_order_index=int(state["planned_order_index"]),
            actual_attempt_index=int(state["planned_order_index"]),
            branch_order_protocol=BRANCH_ORDER_PROTOCOL,
        )
        audited, _ = core._load_and_audit_completed_branch(branch_output)
        if core.stable_fingerprint(asdict(result)) != core.stable_fingerprint(
            asdict(audited)
        ):
            raise ValueError("In-memory calibration result differs from branch manifest")
        _validate_result_against_spec(audited, bundle=bundle, state=state)
        _audit_cross_branch_results(
            _completed_results(bundle, candidate=audited)
        )
        os.replace(branch_output, final)
        temporary.rmdir()
        state["attempts"].append(
            {
                "attempt_id": attempt_id,
                "status": "complete",
                "failure_category": None,
                "failure_subtype": None,
                "failure_stage": None,
                "receipt_relative_path": None,
                "receipt_sha256": None,
                "recorded_at_utc": _utc_now(),
            }
        )
        state["status"] = "complete"
        state["branch_relative_path"] = final.resolve().relative_to(
            output_root.resolve()
        ).as_posix()
        state["branch_manifest_sha256"] = _file_sha256(
            final / "branch_manifest.json"
        )
        state["result_summary"] = _result_summary(audited)
        state["_runtime_result"] = audited
    except Exception as error:
        category, stage = core._classify_collection_failure(
            error, str(state["branch_key"])
        )
        subtype = core._collection_failure_subtype(
            error,
            failure_category=category,
            failure_stage=stage,
        )
        shutil.rmtree(temporary, ignore_errors=True)
        receipt, payload = _write_failure_receipt(
            output_root,
            manifest=manifest,
            bundle=bundle,
            state=state,
            attempt_id=attempt_id,
            category=category,
            subtype=subtype,
            stage=stage,
            error=error,
            temporary_path=temporary,
            temporary_removed=not temporary.exists(),
        )
        state["attempts"].append(
            _attempt_record_from_receipt(receipt, payload, output_root=output_root)
        )
        state["status"] = category
        state["branch_relative_path"] = None
        state["branch_manifest_sha256"] = None
        state["result_summary"] = None
        if category != "planner_task_failure":
            raise
    finally:
        state["attempt_count"] = len(state["attempts"])


def _expected_branch_states(bundle_identity: Mapping[str, Any]) -> tuple[list[str], dict[str, dict[str, Any]]]:
    order = planned_branch_order(int(bundle_identity["global_ordinal"]))
    specs = _branch_specs(str(bundle_identity["task"]), int(bundle_identity["seed"]))
    expected = {
        key: _new_branch_state(specs[key], planned_index=index)
        for index, key in enumerate(order)
    }
    return order, expected


def _expected_totals(manifest: Mapping[str, Any]) -> dict[str, Any]:
    clone = json.loads(json.dumps(manifest))
    _refresh_manifest(clone)
    return clone["totals"]


def validate_calibration_shard_manifest(
    manifest: Mapping[str, Any],
    *,
    preregistration: Mapping[str, Any] | None,
    preregistration_sha256: str,
) -> None:
    if manifest.get("format") != SHARD_MANIFEST_FORMAT:
        raise ValueError("Unexpected calibration shard manifest format")
    if manifest.get("protocol_id") != CALIBRATION_PROTOCOL_ID:
        raise ValueError("Calibration shard protocol_id drifted")
    if manifest.get("scientific_evidence") is not False or manifest.get(
        "selection_only"
    ) is not True:
        raise ValueError("Calibration shard may never be scientific evidence")
    binding = manifest.get("preregistration")
    if (
        not isinstance(binding, Mapping)
        or binding.get("format") != PREREGISTRATION_FORMAT
        or binding.get("protocol_id") != CALIBRATION_PROTOCOL_ID
        or binding.get("sha256") != preregistration_sha256
    ):
        raise ValueError("Calibration shard preregistration binding is invalid")
    shard = manifest.get("shard")
    if not isinstance(shard, Mapping):
        raise ValueError("Calibration shard identity is absent")
    shard_index = int(shard.get("index", -1))
    num_shards = int(shard.get("num_shards", 0))
    if (
        num_shards <= 0
        or shard_index < 0
        or shard_index >= num_shards
        or shard.get("assignment_protocol") != SHARD_ASSIGNMENT_PROTOCOL
    ):
        raise ValueError("Calibration shard assignment is invalid")

    if preregistration is not None:
        validate_calibration_preregistration(preregistration)
        if manifest.get("task_config") != preregistration["task_config"]:
            raise ValueError("Calibration shard task_config drifted")
        if manifest.get("tasks") != preregistration["tasks"]:
            raise ValueError("Calibration shard task order drifted")
        if not np.allclose(
            np.asarray(manifest.get("magnitudes_m"), dtype=np.float64),
            np.asarray(preregistration["magnitudes_m"], dtype=np.float64),
            atol=1e-12,
            rtol=0.0,
        ):
            raise ValueError("Calibration shard magnitudes drifted")
        expected_identities = assigned_calibration_bundles(
            preregistration,
            shard_index=shard_index,
            num_shards=num_shards,
        )
        if manifest.get("assigned_bundle_identities") != expected_identities:
            raise ValueError("Calibration shard bundle assignment drifted")
    else:
        expected_identities = manifest.get("assigned_bundle_identities")
        if not isinstance(expected_identities, list):
            raise ValueError("Calibration shard bundle identities are invalid")

    bundles = manifest.get("bundles")
    if not isinstance(bundles, list) or len(bundles) != len(expected_identities):
        raise ValueError("Calibration shard bundle count is invalid")
    if [
        {key: bundle.get(key) for key in ("bundle_id", "task", "seed", "global_ordinal")}
        for bundle in bundles
    ] != expected_identities:
        raise ValueError("Calibration bundle identities/order drifted")

    for bundle, identity in zip(bundles, expected_identities, strict=True):
        order, expected_states = _expected_branch_states(identity)
        if bundle.get("planned_branch_order") != order:
            raise ValueError(f"Calibration branch order drifted: {identity['bundle_id']}")
        branches = bundle.get("branches")


        if (
            not isinstance(branches, Mapping)
            or len(branches) != len(order)
            or set(branches) != set(order)
        ):
            raise ValueError(f"Calibration branch state order drifted: {identity['bundle_id']}")
        for key in order:
            state = branches[key]
            if not isinstance(state, Mapping):
                raise ValueError("Calibration branch state must be a mapping")
            for field in (
                "branch_key",
                "branch_kind",
                "branch_id",
                "magnitude_m",
                "intervention",
                "planned_order_index",
            ):
                if state.get(field) != expected_states[key][field]:
                    raise ValueError(
                        f"Calibration branch plan drifted: {identity['bundle_id']}/{key}/{field}"
                    )
            status = state.get("status")
            if status not in {
                "not_attempted",
                "complete",
                "planner_task_failure",
                "infrastructure_failure",
                "protocol_failure",
            }:
                raise ValueError("Unknown calibration branch status")
            attempts = state.get("attempts")
            if (
                not isinstance(attempts, list)
                or any(not isinstance(attempt, Mapping) for attempt in attempts)
                or state.get("attempt_count") != len(attempts)
                or len(
                    {
                        attempt.get("attempt_id")
                        for attempt in attempts
                        if isinstance(attempt, Mapping)
                    }
                )
                != len(attempts)
            ):
                raise ValueError("Calibration branch attempt history is invalid")
            for attempt in attempts:
                attempt_status = attempt.get("status")
                if attempt_status == "failed":
                    if (
                        attempt.get("failure_category")
                        not in {
                            "planner_task_failure",
                            "infrastructure_failure",
                            "protocol_failure",
                        }
                        or not isinstance(attempt.get("failure_subtype"), str)
                        or not attempt["failure_subtype"]
                        or not isinstance(attempt.get("failure_stage"), str)
                        or not attempt["failure_stage"]
                        or not isinstance(attempt.get("receipt_relative_path"), str)
                        or not attempt["receipt_relative_path"]
                        or not isinstance(attempt.get("receipt_sha256"), str)
                        or len(attempt["receipt_sha256"]) != 64
                    ):
                        raise ValueError("Failed calibration attempt is unbound")
                elif attempt_status in {"complete", "recovered_complete"}:
                    if any(
                        attempt.get(field) is not None
                        for field in (
                            "failure_category",
                            "failure_subtype",
                            "failure_stage",
                            "receipt_relative_path",
                            "receipt_sha256",
                        )
                    ):
                        raise ValueError("Successful calibration attempt has failure data")
                else:
                    raise ValueError("Unknown calibration attempt status")
            if status == "not_attempted" and attempts:
                raise ValueError("Unattempted calibration branch has attempt history")
            if status == "complete":
                if (
                    not attempts
                    or attempts[-1].get("status") not in {"complete", "recovered_complete"}
                    or sum(
                        attempt.get("status") in {"complete", "recovered_complete"}
                        for attempt in attempts
                    )
                    != 1
                    or not isinstance(state.get("branch_relative_path"), str)
                    or not isinstance(state.get("branch_manifest_sha256"), str)
                    or not isinstance(state.get("result_summary"), Mapping)
                ):
                    raise ValueError("Complete calibration branch is not bound to raw data")
            elif status in TERMINAL_BRANCH_STATUSES | ABORTING_BRANCH_STATUSES:
                if (
                    not attempts
                    or any(attempt.get("status") != "failed" for attempt in attempts)
                    or attempts[-1].get("failure_category") != status
                ):
                    raise ValueError("Failed calibration branch lacks matching receipt")
                if any(
                    state.get(field) is not None
                    for field in (
                        "branch_relative_path",
                        "branch_manifest_sha256",
                        "result_summary",
                    )
                ):
                    raise ValueError("Failed calibration branch exposes raw evidence")

        expected_groups = _magnitude_groups(branches)
        if bundle.get("magnitude_groups") != expected_groups:
            raise ValueError("Calibration magnitude-group eligibility drifted")
        expected_bundle = json.loads(json.dumps(bundle))
        _refresh_bundle(expected_bundle)
        if bundle.get("status") != expected_bundle["status"]:
            raise ValueError("Calibration bundle status is inconsistent")
        if bundle.get("bundle_audit") != expected_bundle["bundle_audit"]:
            raise ValueError("Calibration bundle audit counters are inconsistent")

    if manifest.get("totals") != _expected_totals(manifest):
        raise ValueError("Calibration shard totals are inconsistent")
    status = manifest.get("status")
    aborted = manifest.get("aborted_failure")
    all_terminal = all(bundle["status"] == "attempted_complete" for bundle in bundles)
    if status == "complete" and (not all_terminal or aborted is not None):
        raise ValueError("Complete calibration shard is not terminal")
    if status == "aborted" and not isinstance(aborted, Mapping):
        raise ValueError("Aborted calibration shard lacks a failure binding")
    if status not in {"initialized", "in_progress", "complete", "aborted"}:
        raise ValueError("Unknown calibration shard status")


def _preflight(
    *,
    robotwin_root: Path,
    preregistration: Mapping[str, Any],
    binding: Mapping[str, Any],
    shard_index: int,
    num_shards: int,
) -> dict[str, Any]:
    tasks = tuple(preregistration["tasks"])
    report = core.preflight(
        robotwin_root,
        task_names=tasks,
        task_config=str(preregistration["task_config"]),
    )
    errors = list(report.get("errors", []))
    runtime_hashes: dict[str, str] = {}
    role_hashes: dict[str, str] = {}
    for task_name in tasks:
        config = core._load_runtime_config(
            robotwin_root,
            task_name=task_name,
            task_config=str(preregistration["task_config"]),
        )
        runtime_hashes[task_name] = core.stable_fingerprint(dict(config))
        role_hashes[task_name] = core.stable_fingerprint(role_schema(task_name))
    if runtime_hashes != preregistration["runtime_task_config_sha256_by_task"]:
        errors.append("runtime_task_config_sha256_by_task_mismatch")
    if role_hashes != preregistration["role_schema_sha256_by_task"]:
        errors.append("role_schema_sha256_by_task_mismatch")
    assigned = assigned_calibration_bundles(
        preregistration,
        shard_index=shard_index,
        num_shards=num_shards,
    )
    if not assigned:
        errors.append("shard_has_no_assigned_bundles")
    return {
        "format": "robotwin2_geobind_magnitude_calibration_preflight_v1",
        "protocol_id": CALIBRATION_PROTOCOL_ID,
        "ready": report.get("ready") is True and not errors,
        "scientific_evidence": False,
        "preregistration": dict(binding),
        "shard": {
            "index": shard_index,
            "num_shards": num_shards,
            "assignment_protocol": SHARD_ASSIGNMENT_PROTOCOL,
            "assigned_bundle_count": len(assigned),
            "assigned_bundle_identities": assigned,
        },
        "runtime_task_config_sha256_by_task": runtime_hashes,
        "role_schema_sha256_by_task": role_hashes,
        "base_preflight": report,
        "errors": errors,
    }


def _validate_requested_shard_identity(
    manifest: Mapping[str, Any], *, shard_index: int, num_shards: int
) -> None:
    if (
        int(manifest["shard"]["index"]) != int(shard_index)
        or int(manifest["shard"]["num_shards"]) != int(num_shards)
    ):
        raise ValueError(
            "Existing calibration shard identity differs from the current "
            "--calibration-shard-index/--calibration-num-shards"
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robotwin-root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "third_party" / "RoboTwin",
    )
    parser.add_argument("--calibration-preregistration", type=Path, required=True)
    parser.add_argument("--calibration-shard-index", type=int, required=True)
    parser.add_argument("--calibration-num-shards", type=int, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    preregistration, binding = load_calibration_preregistration(
        args.calibration_preregistration
    )
    robotwin_root = args.robotwin_root.expanduser().resolve()
    preflight_report = _preflight(
        robotwin_root=robotwin_root,
        preregistration=preregistration,
        binding=binding,
        shard_index=int(args.calibration_shard_index),
        num_shards=int(args.calibration_num_shards),
    )
    print(json.dumps(preflight_report, indent=2), flush=True)
    if args.preflight_only:
        return 0 if preflight_report["ready"] else 2
    if preflight_report["ready"] is not True:
        return 2
    if args.output_dir is None:
        raise ValueError("--output-dir is required for calibration collection")
    output_root = args.output_dir.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / SHARD_MANIFEST_NAME
    if manifest_path.exists():
        manifest = _read_json(manifest_path)
        validate_calibration_shard_manifest(
            manifest,
            preregistration=preregistration,
            preregistration_sha256=binding["sha256"],
        )
        _validate_requested_shard_identity(
            manifest,
            shard_index=int(args.calibration_shard_index),
            num_shards=int(args.calibration_num_shards),
        )
        if manifest["status"] == "complete":
            print(json.dumps(manifest["totals"], indent=2), flush=True)
            return 0
        if manifest["status"] == "aborted" and any(
            branch["status"] == "protocol_failure"
            for bundle in manifest["bundles"]
            for branch in bundle["branches"].values()
        ):
            raise RuntimeError(
                "This calibration root is blocked by a protocol failure; use a "
                "new versioned CALIBRATION_ID after fixing the protocol"
            )
        manifest["aborted_failure"] = None
    else:
        manifest = new_shard_manifest(
            preregistration,
            binding,
            shard_index=int(args.calibration_shard_index),
            num_shards=int(args.calibration_num_shards),
        )
        _publish_manifest(output_root, manifest)

    configs = {
        task_name: core._load_runtime_config(
            robotwin_root,
            task_name=task_name,
            task_config=str(preregistration["task_config"]),
        )
        for task_name in preregistration["tasks"]
    }
    factories = {
        task_name: core._task_factory(robotwin_root, task_name)
        for task_name in preregistration["tasks"]
    }
    try:
        with core._working_directory(robotwin_root):
            for bundle in manifest["bundles"]:
                _load_runtime_completed_results(output_root, bundle)
                for branch_key in bundle["planned_branch_order"]:
                    state = bundle["branches"][branch_key]
                    if state["status"] in TERMINAL_BRANCH_STATUSES:
                        continue
                    try:
                        _collect_one_branch(
                            output_root=output_root,
                            manifest=manifest,
                            bundle=bundle,
                            state=state,
                            task_factory=factories[bundle["task"]],
                            config=configs[bundle["task"]],
                        )
                    except Exception as error:
                        category, stage = core._classify_collection_failure(
                            error, branch_key
                        )
                        manifest["aborted_failure"] = {
                            "task": bundle["task"],
                            "seed": int(bundle["seed"]),
                            "bundle_id": bundle["bundle_id"],
                            "branch_key": branch_key,
                            "failure_category": category,
                            "failure_subtype": core._collection_failure_subtype(
                                error,
                                failure_category=category,
                                failure_stage=stage,
                            ),
                            "failure_stage": stage,
                            "exception_type": type(error).__name__,
                            "exception_message": str(error),
                            "recorded_at_utc": _utc_now(),
                        }
                        _publish_manifest(output_root, manifest)
                        raise
                    _publish_manifest(output_root, manifest)
                _refresh_bundle(bundle)
                _publish_manifest(output_root, manifest)
    finally:
        _strip_runtime_fields(manifest)

    _refresh_manifest(manifest)
    validate_calibration_shard_manifest(
        manifest,
        preregistration=preregistration,
        preregistration_sha256=binding["sha256"],
    )
    _publish_manifest(output_root, manifest)
    print(json.dumps(manifest["totals"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
