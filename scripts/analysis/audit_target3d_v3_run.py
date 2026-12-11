#!/usr/bin/env python3
"""Go/no-go audit for the short Target3D-v3 LIBERO adaptation run."""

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


def _metric_count(records: list[dict[str, float]], key: str) -> int:
    return sum(
        1
        for record in records
        if key in record and math.isfinite(float(record[key]))
    )


def _active_metric_count(records: list[dict[str, float]], key: str) -> int:
    return sum(
        1
        for record in records
        if key in record
        and math.isfinite(float(record[key]))
        and float(record[key]) > 0.0
    )


def _ratio(
    records: list[dict[str, float]], numerator: str, denominator: str
) -> float | None:
    left = mean(records, numerator)
    right = mean(records, denominator)
    if left is None or right is None:
        return None
    return left / max(abs(right), 1e-12)


def build_report(
    records: list[dict[str, float]],
    *,
    log_path: Path,
    expected_steps: int = 2_000,
) -> dict[str, Any]:
    """Build a deterministic audit report from parsed scalar log records."""

    if not records:
        raise ValueError("No training records were supplied.")
    if expected_steps <= 0:
        raise ValueError("expected_steps must be positive.")

    last_step = int(records[-1]["step"])
    early = [
        record for record in records if 200 <= int(record["step"]) <= 800
    ]
    if not early:
        early = window(records, end_step=min(800, last_step), tail=50)
    tail = window(records, tail=50)
    scheduled = [record for record in records if int(record["step"]) >= 500]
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
        "mean teacher-forcing ratio <= 0.01 for the whole weights-only adaptation",
        failure_status="fail",
    )
    add_check(
        "semantic_teacher_coverage",
        mean(tail, "target/semantic_reliability_valid_fraction"),
        lambda value: value >= 0.15,
        "tail semantic teacher valid fraction >= 0.15",
        failure_status="fail",
    )
    add_check(
        "semantic_target_not_degenerate",
        mean(tail, "target/semantic_reliability_target_mean"),
        lambda value: 0.20 <= value <= 0.75,
        "tail soft-target mean lies in [0.20,0.75]",
    )
    semantic_early = mean(early, "target/semantic_reliability_mae")
    semantic_tail = mean(tail, "target/semantic_reliability_mae")
    semantic_improvement = (
        None
        if semantic_early is None or semantic_tail is None
        else semantic_early - semantic_tail
    )
    add_check(
        "semantic_calibration_absolute",
        semantic_tail,
        lambda value: value <= 0.30,
        "tail semantic reliability MAE <= 0.30",
    )
    add_check(
        "semantic_calibration_improves",
        semantic_improvement,
        lambda value: value >= 0.01,
        "tail MAE improves by at least 0.01 over steps 200--800",
    )
    add_check(
        "semantic_score_not_collapsed",
        mean(tail, "target/semantic_reliability_score_mean"),
        lambda value: 0.05 <= value <= 0.95,
        "tail semantic score mean lies in [0.05,0.95]",
        failure_status="fail",
    )
    add_check(
        "learned_reliability_route_active",
        mean(tail, "target/target_reliability_gain"),
        lambda value: 0.02 <= value <= 0.98,
        "post-normalization reliability gain is neither all-off nor all-on",
        failure_status="fail",
    )
    add_check(
        "reliability_changes_kv_strength",
        _ratio(
            tail,
            "target/target_kv_rms_after_reliability",
            "target/target_kv_rms_before_reliability",
        ),
        lambda value: 0.01 <= value <= 0.98,
        "tail post/pre reliability KV RMS ratio lies in [0.01,0.98]",
        failure_status="fail",
    )

    shuffled_count = _active_metric_count(
        scheduled, "target/shuffled_action_valid_fraction"
    )
    bypass_count = _active_metric_count(
        scheduled, "target/safe_bypass_valid_fraction"
    )
    add_check(
        "high_quality_counterfactual_observed",
        shuffled_count,
        lambda value: value >= 5,
        "at least 5 logged high-quality shuffled-target updates occurred",
        failure_status="fail",
    )
    add_check(
        "high_quality_counterfactual_coverage",
        mean(tail, "target/shuffled_action_valid_fraction"),
        lambda value: value >= 0.10,
        "at least 10% of rank-local scheduled shuffle branches carry a real row",
    )
    add_check(
        "low_quality_bypass_observed",
        bypass_count,
        lambda value: value >= 5,
        "at least 5 logged low-quality target-off consistency updates occurred",
        failure_status="fail",
    )
    add_check(
        "low_quality_bypass_coverage",
        mean(tail, "target/safe_bypass_valid_fraction"),
        lambda value: value >= 0.05,
        "at least 5% of rank-local scheduled bypass branches carry a real row",
    )
    add_check(
        "correct_target_beats_shuffled",
        mean(tail, "target/shuffled_action_loss_gap"),
        lambda value: value >= 0.001,
        "shuffled-target action loss exceeds correct-target loss by >= 0.001",
    )
    add_check(
        "low_quality_route_near_off_policy",
        mean(tail, "target/safe_bypass_relative_l2"),
        lambda value: value <= 0.10,
        "low-quality conditioned/off relative action difference <= 0.10",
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
    )

    statuses = [str(item["status"]) for item in checks]
    if "pending" in statuses:
        status = "pending"
        decision = "WAIT_FOR_TRAINING"
    elif "fail" in statuses:
        status = "fail"
        decision = "NO_GO"
    elif "warn" in statuses:
        status = "warn"
        decision = "REVIEW_BEFORE_EVAL"
    else:
        status = "pass"
        decision = "GO_TO_HELDOUT_EVAL"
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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--expected-steps", type=int, default=2_000)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    records = parse_log(args.log)
    if not records:
        raise SystemExit(f"No training records found: {args.log}")
    report = build_report(
        records,
        log_path=args.log,
        expected_steps=args.expected_steps,
    )
    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    if args.strict and report["status"] != "pass":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
