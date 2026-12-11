#!/usr/bin/env python3
"""Go/no-go audit for Target3D-v4 reliability-aligned adaptation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analysis.audit_target3d_proof_run import mean, parse_log, window


def _active_metric_count(records: list[dict[str, float]], key: str) -> int:
    return sum(
        1
        for record in records
        if key in record
        and math.isfinite(float(record[key]))
        and float(record[key]) > 0.0
    )


def build_report(
    records: list[dict[str, float]],
    *,
    log_path: Path,
    expected_steps: int = 4_000,
) -> dict[str, Any]:
    if not records:
        raise ValueError("No training records were supplied.")
    if expected_steps <= 0:
        raise ValueError("expected_steps must be positive.")

    last_step = int(records[-1]["step"])
    early = [record for record in records if 200 <= int(record["step"]) <= 1_000]
    if not early:
        early = window(records, end_step=min(1_000, last_step), tail=50)
    tail = window(records, tail=50)
    scheduled = [record for record in records if int(record["step"]) >= 250]
    checks: list[dict[str, Any]] = []

    def add_check(
        name: str,
        value: float | int | None,
        predicate: Callable[[float], bool],
        expectation: str,
        *,
        failure_status: str = "warn",
    ) -> None:
        if value is None or not math.isfinite(float(value)):
            status = "fail"
        else:
            status = "pass" if predicate(float(value)) else failure_status
        checks.append(
            {
                "name": name,
                "status": status,
                "value": value,
                "expectation": expectation,
            }
        )

    checks.append(
        {
            "name": "training_budget_complete",
            "status": "pass" if last_step >= expected_steps else "pending",
            "value": last_step,
            "expectation": f"last logged step >= {expected_steps}",
        }
    )
    add_check(
        "teacher_forcing_disabled",
        mean(records, "target/teacher_forcing_ratio"),
        lambda value: value <= 0.01,
        "teacher-forcing ratio remains <= 0.01",
        failure_status="fail",
    )
    add_check(
        "semantic_teacher_coverage",
        mean(tail, "target/semantic_reliability_valid_fraction"),
        lambda value: value >= 0.20,
        "tail semantic teacher coverage >= 0.20",
        failure_status="fail",
    )
    add_check(
        "low_teacher_bucket_observed",
        mean(tail, "target/semantic_reliability_low_fraction"),
        lambda value: value >= 0.03,
        "low-quality labels appear in at least 3% of all tail rows",
    )
    add_check(
        "high_teacher_bucket_observed",
        mean(tail, "target/semantic_reliability_high_fraction"),
        lambda value: value >= 0.03,
        "high-quality labels appear in at least 3% of all tail rows",
    )
    early_mae = mean(early, "target/semantic_reliability_mae")
    tail_mae = mean(tail, "target/semantic_reliability_mae")
    improvement = (
        None if early_mae is None or tail_mae is None else early_mae - tail_mae
    )
    add_check(
        "semantic_calibration_absolute",
        tail_mae,
        lambda value: value <= 0.25,
        "tail semantic reliability MAE <= 0.25",
        failure_status="fail",
    )
    add_check(
        "semantic_calibration_improves",
        improvement,
        lambda value: value >= 0.02,
        "tail MAE improves by >= 0.02 over the early window",
    )
    add_check(
        "semantic_batch_separation_positive",
        mean(tail, "target/semantic_reliability_score_separation"),
        lambda value: value >= 0.01,
        "logged high-minus-low score separation is positive",
    )
    add_check(
        "reliability_route_not_collapsed",
        mean(tail, "target/target_reliability_gain"),
        lambda value: 0.15 <= value <= 0.90,
        "tail reliability gain lies in [0.15,0.90]",
        failure_status="fail",
    )
    add_check(
        "reliability_route_is_selective",
        mean(tail, "target/target_reliability_suppressed"),
        lambda value: 0.05 <= value <= 0.90,
        "between 5% and 90% of tail rows are suppressed",
    )

    add_check(
        "causal_counterfactual_observed",
        _active_metric_count(
            scheduled, "target/shuffled_action_valid_fraction"
        ),
        lambda value: value >= 5,
        "at least five logged causal updates carry a real row",
        failure_status="fail",
    )
    add_check(
        "causal_counterfactual_coverage",
        mean(tail, "target/shuffled_action_valid_fraction"),
        lambda value: value >= 0.10,
        "at least 10% of logged causal branches carry a real row",
    )
    add_check(
        "negative_target_is_spatially_distinct",
        mean(tail, "target/shuffled_reference_distance_m"),
        lambda value: value >= 0.05,
        "mean valid negative-target separation >= 5 cm",
    )
    add_check(
        "correct_target_beats_shuffled",
        mean(tail, "target/shuffled_action_loss_gap"),
        lambda value: value >= 0.001,
        "ungated shuffled-target action loss exceeds correct by >= 0.001",
        failure_status="fail",
    )

    add_check(
        "metric_reference_accuracy",
        mean(tail, "target/teacher_reference_error_m"),
        lambda value: value <= 0.08,
        "tail teacher reference error <= 8 cm",
    )
    add_check(
        "reference_near_mask",
        mean(tail, "target/mask_near_reference_fraction"),
        lambda value: value >= 0.55,
        "tail mask-near reference fraction >= 0.55",
    )
    add_check(
        "triangulation_health",
        mean(tail, "target/triangulation_fallback_fraction"),
        lambda value: value <= 0.45,
        "tail triangulation fallback fraction <= 0.45",
    )
    early_action = mean(early, "loss_action")
    tail_action = mean(tail, "loss_action")
    action_ratio = (
        None
        if early_action is None or tail_action is None
        else tail_action / max(early_action, 1e-12)
    )
    add_check(
        "action_training_stable",
        action_ratio,
        lambda value: value <= 1.15,
        "tail/early action loss ratio <= 1.15",
        failure_status="fail",
    )

    statuses = [str(item["status"]) for item in checks]
    if "pending" in statuses:
        status, decision = "pending", "WAIT_FOR_TRAINING"
    elif "fail" in statuses:
        status, decision = "fail", "NO_GO"
    elif "warn" in statuses:
        status, decision = "warn", "REVIEW_BEFORE_FIXED_TEACHER_AUDIT"
    else:
        status, decision = "pass", "GO_TO_FIXED_TEACHER_AUDIT"
    return {
        "schema_version": 1,
        "log": str(log_path.resolve()),
        "records": len(records),
        "last_step": last_step,
        "expected_steps": int(expected_steps),
        "status": status,
        "decision": decision,
        "windows": {
            "early_records": len(early),
            "tail_records": len(tail),
            "scheduled_records": len(scheduled),
        },
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--expected-steps", type=int, default=4_000)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    records = parse_log(args.log)
    if not records:
        raise SystemExit(f"No training records found: {args.log}")
    report = build_report(
        records, log_path=args.log, expected_steps=args.expected_steps
    )
    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    if args.strict and report["status"] in {"fail", "pending"}:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
