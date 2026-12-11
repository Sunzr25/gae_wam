#!/usr/bin/env python3
"""Fail-closed merger for completed GeoBind magnitude-calibration shards."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping

from scripts.data import generate_robotwin2_matched_interventions as core
from scripts.data import generate_robotwin2_geobind_calibration as calibration
from scripts.data.generate_robotwin2_geobind_calibration import (
    CALIBRATION_PROTOCOL_ID,
    CANONICAL_MAGNITUDES_M,
    FAILURE_RECEIPT_FORMAT,
    SHARD_MANIFEST_NAME,
    assigned_calibration_bundles,
    calibration_bundle_schedule,
    load_calibration_preregistration,
    validate_calibration_shard_manifest,
)


MERGED_FORMAT = "robotwin2_geobind_magnitude_calibration_merged_v1"


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return payload


def _relative_file(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"Artifact escapes calibration shard root: {relative}") from error
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _audit_shard_artifacts(
    shard_root: Path, manifest: Mapping[str, Any]
) -> dict[str, int]:
    raw_complete = 0
    failure_receipts = 0
    planner_failure_receipts = 0
    seen_artifact_paths: set[Path] = set()
    for bundle in manifest["bundles"]:
        completed_results: list[core.BranchResult] = []
        for state in bundle["branches"].values():
            for attempt in state["attempts"]:
                if attempt["status"] != "failed":
                    continue
                receipt = _relative_file(
                    shard_root, str(attempt["receipt_relative_path"])
                )
                if receipt in seen_artifact_paths:
                    raise ValueError(f"Calibration artifact path is reused: {receipt}")
                seen_artifact_paths.add(receipt)
                if core._file_sha256(receipt) != attempt["receipt_sha256"]:
                    raise ValueError(f"Calibration failure receipt hash changed: {receipt}")
                payload = _read_json(receipt)
                expected_receipt = (
                    shard_root
                    / "_failures"
                    / str(bundle["task"])
                    / f"seed_{int(bundle['seed']):06d}"
                    / str(state["branch_key"])
                    / f"attempt_{attempt['attempt_id']}.failure.json"
                ).resolve()
                if receipt != expected_receipt:
                    raise ValueError(f"Calibration failure receipt path is noncanonical: {receipt}")
                if (
                    payload.get("format") != FAILURE_RECEIPT_FORMAT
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
                    or payload.get("attempt_id") != attempt["attempt_id"]
                    or payload.get("failure_category")
                    != attempt["failure_category"]
                    or payload.get("failure_subtype") != attempt["failure_subtype"]
                    or payload.get("failure_stage") != attempt["failure_stage"]
                    or payload.get("recorded_at_utc") != attempt["recorded_at_utc"]
                ):
                    raise ValueError(f"Calibration failure receipt is invalid: {receipt}")
                disposition = str(attempt["failure_category"])
                if payload.get("resume_terminal") is not (
                    disposition == "planner_task_failure"
                ) or payload.get("retry_same_branch") is not (
                    disposition == "infrastructure_failure"
                ) or payload.get("protocol_blocking") is not (
                    disposition == "protocol_failure"
                ):
                    raise ValueError(
                        f"Calibration failure receipt disposition drifted: {receipt}"
                    )
                failure_receipts += 1
                if disposition == "planner_task_failure":
                    planner_failure_receipts += 1

            if state["status"] == "complete":
                branch_root = (shard_root / state["branch_relative_path"]).resolve()
                try:
                    branch_root.relative_to(shard_root.resolve())
                except ValueError as error:
                    raise ValueError("Completed branch escapes its shard root") from error
                expected_branch_root = (
                    shard_root
                    / "bundles"
                    / str(bundle["task"])
                    / f"seed_{int(bundle['seed']):06d}"
                    / "branches"
                    / str(state["branch_id"])
                ).resolve()
                if branch_root != expected_branch_root:
                    raise ValueError(
                        f"Completed branch path is noncanonical: {branch_root}"
                    )
                if branch_root in seen_artifact_paths:
                    raise ValueError(
                        f"Calibration artifact path is reused: {branch_root}"
                    )
                seen_artifact_paths.add(branch_root)
                branch_manifest = branch_root / "branch_manifest.json"
                if (
                    not branch_manifest.is_file()
                    or core._file_sha256(branch_manifest)
                    != state["branch_manifest_sha256"]
                ):
                    raise ValueError(
                        f"Completed branch manifest binding changed: {branch_root}"
                    )
                result, _ = core._load_and_audit_completed_branch(branch_root)
                calibration._validate_result_against_spec(
                    result,
                    bundle=bundle,
                    state=state,
                )
                summary = state["result_summary"]
                if summary != calibration._result_summary(result):
                    raise ValueError(
                        f"Completed branch summary changed: {branch_root}"
                    )
                completed_results.append(result)
                raw_complete += 1
            elif state["status"] == "planner_task_failure":
                attempt = state["attempts"][-1]
                if attempt["failure_category"] != "planner_task_failure":
                    raise ValueError("Terminal planner branch lacks a planner receipt")
            else:
                raise ValueError(
                    "A completed shard contains a nonterminal calibration branch: "
                    f"{bundle['bundle_id']}/{state['branch_key']}/{state['status']}"
                )
        calibration._audit_cross_branch_results(completed_results)
    return {
        "bound_complete_branch_count": raw_complete,
        "bound_failure_receipt_count": failure_receipts,
        "bound_planner_failure_receipt_count": planner_failure_receipts,
    }


def _task_magnitude_summary(
    *,
    tasks: list[str],
    bundles: list[Mapping[str, Any]],
    seeds_per_task: int,
    selection_gate: Mapping[str, Any],
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for task_name in tasks:
        task_bundles = [bundle for bundle in bundles if bundle["task"] == task_name]
        if len(task_bundles) != seeds_per_task:
            raise ValueError(f"Merged task denominator is incomplete: {task_name}")
        base_success = sum(
            bundle["branches"]["base"]["status"] == "complete"
            for bundle in task_bundles
        )
        sham_success = sum(
            bundle["branches"]["sham_replan"]["status"] == "complete"
            for bundle in task_bundles
        )
        magnitudes: dict[str, Any] = {}
        viable_magnitudes: list[float] = []
        for magnitude_m in CANONICAL_MAGNITUDES_M:
            centimetres = int(round(magnitude_m * 100))
            tag = f"{centimetres:02d}cm"
            m_key = f"m_shift_{tag}"
            g_key = f"g_shift_{tag}"
            m_success = sum(
                bundle["branches"][m_key]["status"] == "complete"
                for bundle in task_bundles
            )
            g_success = sum(
                bundle["branches"][g_key]["status"] == "complete"
                for bundle in task_bundles
            )
            full_success = sum(
                next(
                    group["calibration_eligible"]
                    for group in bundle["magnitude_groups"]
                    if abs(float(group["magnitude_m"]) - magnitude_m) < 1e-12
                )
                for bundle in task_bundles
            )
            reliability_pass = (
                base_success
                >= int(selection_gate["minimum_base_successes_of_8"])
                and sham_success
                >= int(selection_gate["minimum_sham_successes_of_8"])
                and full_success
                >= int(selection_gate["minimum_complete_groups_of_8"])
            )
            if reliability_pass:
                viable_magnitudes.append(float(magnitude_m))
            magnitudes[tag] = {
                "magnitude_m": float(magnitude_m),
                "attempted_seed_count": seeds_per_task,
                "base_success_count": base_success,
                "sham_success_count": sham_success,
                "m_shift_success_count": m_success,
                "g_shift_success_count": g_success,
                "complete_group_count": full_success,
                "complete_group_rate": full_success / seeds_per_task,
                "reliability_gate_pass": reliability_pass,
                "action_response_gate_status": "pending_action_response_audit",
            }
        report[task_name] = {
            "seed_denominator": seeds_per_task,
            "base_success_count": base_success,
            "sham_success_count": sham_success,
            "base_success_rate": base_success / seeds_per_task,
            "sham_success_rate": sham_success / seeds_per_task,
            "magnitudes": magnitudes,
            "reliability_viable_magnitudes_m": viable_magnitudes,
            "task_selection_status": (
                "pending_action_response_audit"
                if viable_magnitudes
                else "rejected_by_reliability_gate"
            ),
        }
    return report


def merge_calibration(
    *,
    calibration_root: Path,
    preregistration_path: Path,
    expected_num_shards: int,
) -> dict[str, Any]:
    root = calibration_root.expanduser().resolve()
    if expected_num_shards <= 0:
        raise ValueError("expected_num_shards must be positive")
    preregistration, binding = load_calibration_preregistration(
        preregistration_path
    )
    shard_records: list[dict[str, Any]] = []
    all_bundles: list[Mapping[str, Any]] = []
    artifact_totals = Counter()
    observed_identities: list[dict[str, Any]] = []
    branch_failure_categories = Counter()
    branch_failure_subtypes = Counter()

    for shard_index in range(expected_num_shards):
        shard_root = root / "shards" / f"shard_{shard_index:02d}"
        manifest_path = shard_root / SHARD_MANIFEST_NAME
        manifest = _read_json(manifest_path)
        validate_calibration_shard_manifest(
            manifest,
            preregistration=preregistration,
            preregistration_sha256=binding["sha256"],
        )
        if (
            manifest["status"] != "complete"
            or int(manifest["shard"]["index"]) != shard_index
            or int(manifest["shard"]["num_shards"]) != expected_num_shards
        ):
            raise ValueError(f"Calibration shard is not complete: {manifest_path}")
        expected_assignment = assigned_calibration_bundles(
            preregistration,
            shard_index=shard_index,
            num_shards=expected_num_shards,
        )
        if manifest["assigned_bundle_identities"] != expected_assignment:
            raise ValueError(f"Calibration shard assignment changed: {manifest_path}")
        artifact_audit = _audit_shard_artifacts(shard_root, manifest)
        artifact_totals.update(artifact_audit)
        for bundle in manifest["bundles"]:
            for state in bundle["branches"].values():
                if state["status"] == "planner_task_failure":
                    last = state["attempts"][-1]
                    branch_failure_categories[last["failure_category"]] += 1
                    branch_failure_subtypes[last["failure_subtype"]] += 1
        observed_identities.extend(manifest["assigned_bundle_identities"])
        all_bundles.extend(manifest["bundles"])
        shard_records.append(
            {
                "index": shard_index,
                "relative_path": manifest_path.relative_to(root).as_posix(),
                "sha256": core._file_sha256(manifest_path),
                "assigned_bundle_count": len(expected_assignment),
                "totals": manifest["totals"],
                "artifact_audit": artifact_audit,
            }
        )

    expected_schedule = calibration_bundle_schedule(preregistration)
    if sorted(observed_identities, key=lambda item: item["global_ordinal"]) != expected_schedule:
        raise ValueError("Merged calibration shards do not cover the exact bundle schedule")
    if len({item["bundle_id"] for item in observed_identities}) != len(
        expected_schedule
    ):
        raise ValueError("Merged calibration shards contain duplicate bundles")

    all_bundles = sorted(all_bundles, key=lambda item: item["global_ordinal"])
    seeds_per_task = len(preregistration["candidate_seed_schedule"]["seeds"])
    task_summary = _task_magnitude_summary(
        tasks=list(preregistration["tasks"]),
        bundles=all_bundles,
        seeds_per_task=seeds_per_task,
        selection_gate=preregistration["selection_gate"],
    )
    branch_statuses = Counter(
        state["status"]
        for bundle in all_bundles
        for state in bundle["branches"].values()
    )
    merged = {
        "format": MERGED_FORMAT,
        "protocol_id": CALIBRATION_PROTOCOL_ID,
        "status": "complete_pending_action_response_audit",
        "scientific_evidence": False,
        "selection_only": True,
        "preregistration": binding,
        "num_shards": expected_num_shards,
        "shards": shard_records,
        "candidate_denominator": {
            "task_count": len(preregistration["tasks"]),
            "seeds_per_task": seeds_per_task,
            "bundle_count": len(expected_schedule),
            "branch_attempt_slots": len(expected_schedule) * 8,
            "bundle_identities": expected_schedule,
        },
        "totals": {
            "bundle_count": len(all_bundles),
            "branch_status_counts": dict(sorted(branch_statuses.items())),
            "calibration_eligible_group_count": sum(
                group["calibration_eligible"] is True
                for bundle in all_bundles
                for group in bundle["magnitude_groups"]
            ),
            **dict(artifact_totals),
            "branch_failure_categories": dict(
                sorted(branch_failure_categories.items())
            ),
            "branch_failure_subtypes": dict(sorted(branch_failure_subtypes.items())),
        },
        "task_magnitude_reliability": task_summary,
        "selection_decision": {
            "status": "pending_action_response_audit",
            "engineering_prior_magnitude_m": 0.02,
            "rule": "choose_smallest_reliability_and_action_response_passing_magnitude",
            "replacement_candidates": preregistration[
                "replacement_candidate_tasks"
            ],
            "calibration_data_confirmatory_eligible": False,
        },
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return merged


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-root", type=Path, required=True)
    parser.add_argument(
        "--calibration-preregistration", type=Path, required=True
    )
    parser.add_argument("--expected-num-shards", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    args = _parser().parse_args()
    merged = merge_calibration(
        calibration_root=args.calibration_root,
        preregistration_path=args.calibration_preregistration,
        expected_num_shards=int(args.expected_num_shards),
    )
    output = args.output.expanduser().resolve()
    root = args.calibration_root.expanduser().resolve()
    try:
        output.relative_to(root)
    except ValueError as error:
        raise ValueError("Merged calibration output must stay inside its root") from error
    core._json_atomic(output, merged)
    print(json.dumps(merged, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
