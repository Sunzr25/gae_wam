#!/usr/bin/env python3
"""Classify one isolated smoke-audit attempt."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable


BASE_INTEGRITY_CHECKS = {
    "training_budget_complete",
    "finite_training_log",
}


def _read_report(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Audit report is not a JSON object: {path}")
    return payload


def _same_path(actual: Any, expected: Path) -> bool:
    if not isinstance(actual, str) or not actual:
        return False
    return Path(actual).resolve() == expected.resolve()


def _check_map(
    checks: Any, validation_errors: list[str]
) -> dict[str, dict[str, Any]]:
    if not isinstance(checks, list):
        validation_errors.append("training checks is not a list")
        return {}
    result: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(checks):
        if not isinstance(item, dict):
            validation_errors.append(f"training check {index} is not an object")
            continue
        name = item.get("name")
        status = str(item.get("status", "")).lower()
        if not isinstance(name, str) or not name:
            validation_errors.append(f"training check {index} has no name")
            continue
        if name in result:
            validation_errors.append(f"duplicate training check: {name}")
            continue
        if status not in {"pass", "fail"}:
            validation_errors.append(
                f"training check {name} has invalid status: {status!r}"
            )
        result[name] = item
    return result


def classify(
    *,
    training_gates: Path,
    frozen_base_hash: Path,
    config_contract: Path,
    strict_audit_rc: int,
    audit_sentinel_decision: str,
    expected_run_dir: Path,
    expected_steps: int,
    expected_base_checkpoint: Path,
    expected_proof_checkpoint: Path,
    expected_candidate_config: Path,
    expected_reference_config: Path,
    expected_method: str,
    required_contract_checks: Iterable[str] = (),
    scientific_checks: Iterable[str] = (),
) -> dict[str, Any]:
    training = _read_report(training_gates)
    frozen = _read_report(frozen_base_hash)
    config = _read_report(config_contract)
    validation_errors: list[str] = []


    expected_schemas = {
        "training": {1, 2},
        "frozen": {1},
        "config": {1},
    }
    for label, report in (
        ("training", training),
        ("frozen", frozen),
        ("config", config),
    ):
        if report.get("schema_version") not in expected_schemas[label]:
            validation_errors.append(
                f"{label} schema_version is unsupported: "
                f"{report.get('schema_version')!r}"
            )

    training_status = str(training.get("status", "")).lower()
    training_decision = str(training.get("decision", ""))
    frozen_status = str(frozen.get("status", "")).upper()
    config_status = str(config.get("status", "")).upper()
    sentinel_decision = audit_sentinel_decision.upper()

    if expected_steps <= 0:
        validation_errors.append("expected steps must be positive")
    if training.get("method") != expected_method:
        validation_errors.append("training audit method does not match")
    if training.get("expected_steps") != expected_steps:
        validation_errors.append("training expected_steps does not match")
    if training.get("last_step") != expected_steps:
        validation_errors.append("training last_step does not match")
    if not _same_path(training.get("log"), expected_run_dir / "launcher.log"):
        validation_errors.append("training log path does not match current run")
    if not isinstance(training.get("records"), int) or training.get("records", 0) <= 0:
        validation_errors.append("training report has no records")
    if not isinstance(training.get("tail_records"), int) or training.get(
        "tail_records", 0
    ) <= 0:
        validation_errors.append("training report has no tail records")

    checks = _check_map(training.get("checks"), validation_errors)
    integrity_checks = BASE_INTEGRITY_CHECKS | set(required_contract_checks)
    expected_scientific_checks = set(scientific_checks)
    if not expected_scientific_checks:
        validation_errors.append("scientific check allowlist is empty")
    overlap = integrity_checks & expected_scientific_checks
    if overlap:
        validation_errors.append(
            f"checks cannot be both integrity and scientific: {sorted(overlap)}"
        )
    expected_checks = integrity_checks | expected_scientific_checks
    missing_checks = sorted(expected_checks - set(checks))
    unknown_checks = sorted(set(checks) - expected_checks)
    if missing_checks:
        validation_errors.append(
            f"expected training checks are missing: {missing_checks}"
        )
    if unknown_checks:
        validation_errors.append(
            f"unknown training checks are not classified: {unknown_checks}"
        )
    for name, item in checks.items():
        value = item.get("value")
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            validation_errors.append(
                f"training check has no finite observed value: {name}"
            )
    for name in sorted(integrity_checks):
        item = checks.get(name)
        if item is None:
            validation_errors.append(f"required integrity check is missing: {name}")
        elif str(item.get("status", "")).lower() != "pass":
            validation_errors.append(f"required integrity check failed: {name}")

    failed_checks = sorted(
        name
        for name, item in checks.items()
        if str(item.get("status", "")).lower() == "fail"
    )
    failed_scientific_checks = sorted(
        set(failed_checks) & expected_scientific_checks
    )
    all_checks_pass = bool(checks) and not failed_checks
    if training_status == "pass":
        if training_decision != "GO_TO_PAIRED_ROLLOUT":
            validation_errors.append("training PASS decision is inconsistent")
        if not all_checks_pass:
            validation_errors.append("training PASS contains failed checks")
    elif training_status == "fail":
        if training_decision != "NO_GO":
            validation_errors.append("training FAIL decision is inconsistent")
        if not failed_checks:
            validation_errors.append("training FAIL contains no failed checks")
    else:
        validation_errors.append(
            f"unexpected training gate status: {training_status!r}"
        )

    if not _same_path(
        frozen.get("base_checkpoint"), expected_base_checkpoint
    ):
        validation_errors.append("frozen base checkpoint path does not match")
    if not _same_path(
        frozen.get("proof_checkpoint"), expected_proof_checkpoint
    ):
        validation_errors.append("frozen proof checkpoint path does not match")
    frozen_failed = frozen.get("failed_checks")
    if frozen_status != "PASS":
        validation_errors.append("frozen-base integrity audit failed")
    elif frozen_failed != []:
        validation_errors.append("frozen PASS has non-empty failed_checks")

    if not _same_path(
        config.get("candidate_config"), expected_candidate_config
    ):
        validation_errors.append("candidate config path does not match")
    if not _same_path(
        config.get("reference_config"), expected_reference_config
    ):
        validation_errors.append("reference config path does not match")
    if config_status != "PASS":
        validation_errors.append("single-variable config integrity audit failed")
    if config.get("required_flag_enabled") is not True:
        validation_errors.append("required config flag is not enabled")
    if config.get("required_flag_transition_valid") is not True:
        validation_errors.append("required config flag transition is absent")
    if config.get("unexpected_differences") != []:
        validation_errors.append("config has unexpected differences")

    if sentinel_decision not in {"GO", "NO_GO"}:
        validation_errors.append("invalid top-level audit sentinel decision")
    if strict_audit_rc not in {0, 2}:
        validation_errors.append(
            f"unexpected strict audit exit code: {strict_audit_rc}"
        )

    if validation_errors:
        workflow_state = "invalid"
        decision = "INVALID"
        reason = "; ".join(validation_errors)
    elif (
        training_status == "pass"
        and strict_audit_rc == 0
        and sentinel_decision == "GO"
    ):
        workflow_state = "completed"
        decision = "GO"
        reason = "all strict mechanism and integrity gates passed"
    elif (
        training_status == "fail"
        and bool(failed_scientific_checks)
        and strict_audit_rc == 2
        and sentinel_decision == "NO_GO"
    ):
        workflow_state = "completed"
        decision = "NO_GO"
        reason = "workflow completed; one or more scientific gates failed"
    else:
        workflow_state = "invalid"
        decision = "INVALID"
        reason = "strict audit exit, sentinel, and persisted reports disagree"

    return {
        "schema_version": 2,
        "workflow_state": workflow_state,
        "scientific_decision": decision,
        "reason": reason,
        "strict_audit_rc": int(strict_audit_rc),
        "audit_sentinel_decision": sentinel_decision,
        "training_gates_status": training_status,
        "failed_scientific_checks": failed_scientific_checks,
        "frozen_base_hash_status": frozen_status,
        "config_contract_status": config_status,
        "validation_errors": validation_errors,
        "reports": {
            "training_gates": str(training_gates.resolve()),
            "frozen_base_hash": str(frozen_base_hash.resolve()),
            "config_contract": str(config_contract.resolve()),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-gates", required=True, type=Path)
    parser.add_argument("--frozen-base-hash", required=True, type=Path)
    parser.add_argument("--config-contract", required=True, type=Path)
    parser.add_argument("--strict-audit-rc", required=True, type=int)
    parser.add_argument(
        "--audit-sentinel-decision", required=True, choices=("GO", "NO_GO")
    )
    parser.add_argument("--expected-run-dir", required=True, type=Path)
    parser.add_argument("--expected-steps", required=True, type=int)
    parser.add_argument("--expected-base-checkpoint", required=True, type=Path)
    parser.add_argument("--expected-proof-checkpoint", required=True, type=Path)
    parser.add_argument("--expected-candidate-config", required=True, type=Path)
    parser.add_argument("--expected-reference-config", required=True, type=Path)
    parser.add_argument("--expected-method", required=True)
    parser.add_argument(
        "--required-contract-check", action="append", default=[]
    )
    parser.add_argument("--scientific-check", action="append", default=[])
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-status", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = classify(
            training_gates=args.training_gates,
            frozen_base_hash=args.frozen_base_hash,
            config_contract=args.config_contract,
            strict_audit_rc=args.strict_audit_rc,
            audit_sentinel_decision=args.audit_sentinel_decision,
            expected_run_dir=args.expected_run_dir,
            expected_steps=args.expected_steps,
            expected_base_checkpoint=args.expected_base_checkpoint,
            expected_proof_checkpoint=args.expected_proof_checkpoint,
            expected_candidate_config=args.expected_candidate_config,
            expected_reference_config=args.expected_reference_config,
            expected_method=args.expected_method,
            required_contract_checks=args.required_contract_check,
            scientific_checks=args.scientific_check,
        )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        report = {
            "schema_version": 2,
            "workflow_state": "invalid",
            "scientific_decision": "INVALID",
            "reason": f"could not read complete audit reports: {error}",
            "strict_audit_rc": int(args.strict_audit_rc),
            "validation_errors": [str(error)],
        }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    status_lines = [
        f"workflow_state={report['workflow_state']}",
        f"scientific_decision={report['scientific_decision']}",
        f"strict_audit_rc={report['strict_audit_rc']}",
        f"reason={report['reason']}",
    ]
    args.output_status.write_text("\n".join(status_lines) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["workflow_state"] == "completed" else 3


if __name__ == "__main__":
    raise SystemExit(main())
