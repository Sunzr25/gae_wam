#!/usr/bin/env python3
"""Strict go/no-go audit for a V5.1 residual proof training log."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
from typing import Any, Callable

from scripts.analysis.audit_target3d_proof_run import (
    mean,
    parse_log,
    record_window_steps,
    window_by_optimizer_steps,
)


NONFINITE_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:nan|[+-]?inf)(?![A-Za-z0-9_])", re.IGNORECASE
)


def build_report(
    records: list[dict[str, float]],
    *,
    log_path: Path,
    expected_steps: int,
    require_conditional_minus_null: bool = False,
    require_detached_target_condition: bool = False,
    require_global_masked_mean: bool = False,
    require_geometry_contrast: bool = False,
    require_geometry_valid_supervision: bool = False,
    require_triangulated_reference: bool = False,
    require_teacher_reference_set: bool = False,
    require_xyz_late_adapter: bool = False,
    require_global_weighted_mean: bool = False,
    require_wrong_branch_stop_gradient: bool = False,
    require_local_reference_training: bool = False,
    teacher_reference_set_chamfer_max_m: float = 0.045,
) -> dict[str, Any]:
    if not records:
        raise ValueError("No V5.1 training records were supplied.")
    if expected_steps <= 0:
        raise ValueError("expected_steps must be positive.")
    if (
        not math.isfinite(teacher_reference_set_chamfer_max_m)
        or teacher_reference_set_chamfer_max_m <= 0
    ):
        raise ValueError(
            "teacher_reference_set_chamfer_max_m must be finite and positive."
        )
    last_step = int(records[-1]["step"])


    tail_target_steps = min(
        500, max(100, math.ceil(0.10 * expected_steps))
    )
    tail = window_by_optimizer_steps(
        records, target_steps=tail_target_steps
    )
    tail_window_steps = sum(record_window_steps(record) for record in tail)
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    checks: list[dict[str, Any]] = []

    def add(
        name: str,
        value: float | int | bool | None,
        predicate: Callable[[float], bool],
        expectation: str,
    ) -> None:
        numeric = None if value is None else float(value)
        status = (
            "fail"
            if numeric is None or not math.isfinite(numeric)
            else "pass"
            if predicate(numeric)
            else "fail"
        )
        checks.append(
            {
                "name": name,
                "status": status,
                "value": value,
                "expectation": expectation,
            }
        )

    def summed_ratio(
        numerator_key: str, denominator_key: str
    ) -> float | None:
        pairs = [
            (
                record[numerator_key],
                record[denominator_key],
                record_window_steps(record),
            )
            for record in tail
            if numerator_key in record
            and denominator_key in record
            and math.isfinite(record[numerator_key])
            and math.isfinite(record[denominator_key])
        ]
        denominator = sum(value[1] * value[2] for value in pairs)
        if not pairs or denominator <= 0:
            return None
        return sum(value[0] * value[2] for value in pairs) / denominator

    def complete_tail_mean(key: str) -> float | None:
        values = [
            record[key]
            for record in tail
            if key in record and math.isfinite(record[key])
        ]
        if len(values) != len(tail):
            return None
        denominator = sum(
            record_window_steps(record) for record in tail
        )
        return sum(
            record[key] * record_window_steps(record) for record in tail
        ) / denominator

    def point_mean(key: str) -> float | None:
        """Average diagnostics that intentionally remain current-step values."""

        values = [
            record[key]
            for record in tail
            if key in record and math.isfinite(record[key])
        ]
        return None if not values else sum(values) / len(values)

    def finite_tail_coverage(key: str) -> float:
        """Return optimizer-step coverage by finite values for one metric."""

        denominator = sum(record_window_steps(record) for record in tail)
        numerator = sum(
            record_window_steps(record)
            for record in tail
            if key in record and math.isfinite(record[key])
        )
        return numerator / denominator


    action_advantage = summed_ratio(
        "target/action_advantage_sum",
        "target/action_supervised_count",
    )
    if action_advantage is None:
        action_advantage = summed_ratio(
            "target/action_advantage_sum",
            "target/action_high_teacher_count",
        )
    if action_advantage is None:
        action_advantage = mean(tail, "target/action_advantage_mean")
    action_coverage = summed_ratio(
        "target/action_advantage_positive_count",
        "target/action_supervised_count",
    )
    if action_coverage is None:
        action_coverage = summed_ratio(
            "target/action_advantage_positive_count",
            "target/action_high_teacher_count",
        )
    if action_coverage is None:
        action_coverage = mean(
            tail, "target/action_advantage_positive_fraction"
        )
    shuffled_gap = summed_ratio(
        "target/action_shuffled_gap_sum",
        "target/action_shuffled_active_count",
    )
    if shuffled_gap is None:
        shuffled_gap = mean(tail, "target/action_shuffled_gap")
    shuffled_coverage = summed_ratio(
        "target/action_shuffled_positive_count",
        "target/action_shuffled_active_count",
    )
    if shuffled_coverage is None:
        shuffled_coverage = mean(
            tail, "target/action_shuffled_positive_fraction"
        )

    add(
        "training_budget_complete",
        last_step,
        lambda value: value >= expected_steps,
        f"last logged step >= {expected_steps}",
    )
    add(
        "finite_training_log",
        not bool(NONFINITE_RE.search(log_text)),
        lambda value: value == 1.0,
        "no numeric NaN/Inf token in launcher log",
    )
    add(
        "same_noise_action_advantage",
        action_advantage,
        lambda value: value >= 5e-4,
        "tail mean(L_off-L_on) >= 5e-4",
    )
    add(
        "action_advantage_coverage",
        action_coverage,
        lambda value: value >= 0.60,
        "at least 60% of supervised rows have L_on < L_off",
    )
    add(
        "correct_beats_shuffled",
        shuffled_gap,
        lambda value: value >= 1e-3,
        "tail mean(L_shuffle-L_correct) >= 1e-3",
    )
    add(
        "shuffled_ranking_coverage",
        shuffled_coverage,
        lambda value: value >= 0.80,
        "correct target beats shuffled on at least 80% of active rows",
    )
    if require_conditional_minus_null:
        add(
            "conditional_minus_null_active",
            complete_tail_mean(
                "target/action_conditional_minus_null_enabled"
            ),
            lambda value: value == 1.0,
            "conditional-minus-null residual is enabled on every tail record",
        )
    if require_detached_target_condition:
        add(
            "target_condition_stop_gradient_active",
            complete_tail_mean(
                "target/action_target_condition_detached"
            ),
            lambda value: value == 1.0,
            "Target3D condition is detached on every tail record",
        )
    if require_global_masked_mean:
        add(
            "global_masked_mean_active",
            complete_tail_mean(
                "target/action_global_masked_mean_enabled"
            ),
            lambda value: value == 1.0,
            "DDP-global masked mean is enabled on every tail record",
        )
    if require_geometry_contrast:
        add(
            "geometry_contrast_active",
            complete_tail_mean("target/action_geometry_contrast_enabled"),
            lambda value: value == 1.0,
            "explicit XYZ geometry contrast is enabled on every tail record",
        )
    if require_xyz_late_adapter:
        add(
            "explicit_xyz_late_adapter_active",
            complete_tail_mean("target/action_xyz_interface_active"),
            lambda value: value == 1.0,
            "explicit-XYZ late adapter is active on every tail record",
        )
        add(
            "learned_target_tokens_excluded",
            complete_tail_mean("target/action_xyz_uses_target_tokens"),
            lambda value: value == 0.0,
            "the action adapter reads no learned Target3D token",
        )
    if require_global_weighted_mean:
        add(
            "global_continuous_weighted_mean_active",
            complete_tail_mean(
                "target/action_xyz_global_weighted_mean_enabled"
            ),
            lambda value: value == 1.0,
            "DDP-global continuous quality weighting is active",
        )
    if require_wrong_branch_stop_gradient:
        add(
            "wrong_branch_stop_gradient_active",
            complete_tail_mean(
                "target/action_xyz_pair_wrong_stop_gradient"
            ),
            lambda value: value == 1.0,
            "pair ranking stops gradients through the wrong XYZ branch",
        )
    if require_local_reference_training:
        add(
            "local_reference_training_active",
            complete_tail_mean(
                "target/action_xyz_local_reference_training_enabled"
            ),
            lambda value: value == 1.0,
            "1/2/5 cm local XYZ counterfactuals are an active objective",
        )
    if require_geometry_valid_supervision:
        add(
            "geometry_valid_supervision_active",
            complete_tail_mean(
                "target/action_supervision_scope_is_geometry_valid"
            ),
            lambda value: value == 1.0,
            "geometry-valid action supervision is active on every tail record",
        )
    if require_triangulated_reference:
        add(
            "triangulated_reference_contract_active",
            complete_tail_mean(
                "target/action_require_triangulated_reference"
            ),
            lambda value: value == 1.0,
            "workspace fallback tokens are excluded on every tail record",
        )
    utility_auc = summed_ratio(
        "target/action_utility_auc_score_sum",
        "target/action_utility_auc_pair_count",
    )
    if utility_auc is None:


        raw_auc = mean(tail, "target/action_utility_auc_batch")
        auc_valid = mean(tail, "target/action_utility_auc_valid")
        if raw_auc is not None and auc_valid is not None and auc_valid > 0:
            utility_auc = raw_auc / auc_valid
    add(
        "current_reference_accuracy",
        mean(tail, "target/teacher_reference_error_m"),
        lambda value: value <= 0.045,
        "Current3D teacher error <= 4.5 cm",
    )
    if require_teacher_reference_set:


        teacher_set_metric = "target/teacher_reference_set_chamfer_m"
        add(
            "teacher_reference_set_metric_coverage",
            finite_tail_coverage(teacher_set_metric),
            lambda value: value == 1.0,
            "finite final teacher-set Chamfer is logged for 100% of tail steps",
        )
        add(
            "teacher_reference_set_valid_coverage",
            complete_tail_mean(
                "target/teacher_reference_set_valid_fraction"
            ),
            lambda value: value > 0.0,
            (
                "teacher and final references have at least one valid "
                "bidirectional set match in the tail"
            ),
        )
        add(
            "teacher_reference_set_chamfer",
            complete_tail_mean(teacher_set_metric),
            lambda value: value <= teacher_reference_set_chamfer_max_m,
            (
                "tail final-reference symmetric Chamfer <= "
                f"{teacher_reference_set_chamfer_max_m:.6g} m"
            ),
        )
    add(
        "reference_near_mask",
        mean(tail, "target/mask_near_reference_fraction"),
        lambda value: value >= 0.64,
        "mask-near reference fraction >= 64%",
    )
    add(
        "residual_cap_not_saturated",
        mean(tail, "target/action_cap_saturation_fraction"),
        lambda value: value < 0.20,
        "residual cap saturation < 20%",
    )
    add(
        "high_teacher_observed",
        mean(tail, "target/action_high_teacher_fraction"),
        lambda value: value > 0.0,
        "at least one high-quality Current3D teacher row is observed",
    )

    status = "pass" if all(item["status"] == "pass" for item in checks) else "fail"


    clip_fraction = mean(tail, "grad_clip_window_fraction")
    if clip_fraction is None:
        clip_fraction = point_mean("grad_clip")
    optimization_diagnostics = {
        "global_clip_active_fraction": clip_fraction,
        "base_group_grad_norm": point_mean("grad_action"),
        "target_group_grad_norm": point_mean("grad_target"),
        "target_action_group_grad_norm": point_mean("grad_target_action"),
        "interpretation": (
            "If clipping is frequently active in an unfrozen joint run, "
            "Target3D can still alter the base update scale despite graph "
            "detaches; inspect these group norms before claiming exact "
            "optimizer-step parity."
        ),
    }


    local_reference_diagnostics = {
        f"{distance_cm}cm": {
            "wrong_minus_correct_loss_gap": summed_ratio(
                f"target/action_local_reference_{distance_cm}cm_gap_sum",
                f"target/action_local_reference_{distance_cm}cm_active_count",
            ),
            "positive_coverage": summed_ratio(
                f"target/action_local_reference_{distance_cm}cm_positive_count",
                f"target/action_local_reference_{distance_cm}cm_active_count",
            ),
            "mean_rank_local_active_count": mean(
                tail,
                f"target/action_local_reference_{distance_cm}cm_active_count",
            ),
        }
        for distance_cm in (1, 2, 5)
    }
    return {
        "schema_version": 2,
        "method": (
            "target3d_v55_explicit_xyz_adapter"
            if require_xyz_late_adapter
            else "target3d_v51_residual"
        ),
        "log": str(log_path.resolve()),
        "records": len(records),
        "tail_records": len(tail),
        "tail_window_steps": tail_window_steps,
        "tail_target_steps": tail_target_steps,
        "tail_window_complete": tail_window_steps >= tail_target_steps,
        "legacy_point_sample_records": sum(
            1 for record in records if "window_steps" not in record
        ),
        "tail_start_step": int(tail[0]["step"]),
        "last_step": last_step,
        "expected_steps": expected_steps,
        "status": status,
        "decision": "GO_TO_PAIRED_ROLLOUT" if status == "pass" else "NO_GO",
        "checks": checks,
        "utility_diagnostics": {
            "training_pairwise_auc": utility_auc,
            "strict_gate": False,
            "interpretation": (
                "Training utility AUC is diagnostic only. Routed inference "
                "requires a separate held-out AUC audit bound to the checkpoint."
            ),
        },
        "optimization_diagnostics": optimization_diagnostics,
        "local_reference_diagnostics": {
            "enabled_fraction": complete_tail_mean(
                (
                    "target/action_xyz_local_reference_training_enabled"
                    if require_xyz_late_adapter
                    else "target/action_local_reference_probe_enabled"
                )
            ),
            "radii": local_reference_diagnostics,
            "strict_gate": False,
            "interpretation": (
                "Symmetric radial agent-relative sensitivity diagnostic only; "
                "larger positive gaps/coverage with increasing radius support "
                "local XYZ use, but do not alter the audit decision."
            ),
        },
        "teacher_reference_set_contract": {
            "required": require_teacher_reference_set,
            "metric": "target/teacher_reference_set_chamfer_m",
            "tail_finite_coverage": finite_tail_coverage(
                "target/teacher_reference_set_chamfer_m"
            ),
            "tail_valid_fraction": complete_tail_mean(
                "target/teacher_reference_set_valid_fraction"
            ),
            "chamfer_max_m": teacher_reference_set_chamfer_max_m,
            "threshold_status": (
                "initial_conservative_scale; calibrate_with_500_step_run"
                if require_teacher_reference_set
                else "not_a_strict_gate"
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--expected-steps", type=int, default=5_000)
    parser.add_argument(
        "--require-conditional-minus-null", action="store_true"
    )
    parser.add_argument(
        "--require-detached-target-condition", action="store_true"
    )
    parser.add_argument(
        "--require-global-masked-mean", action="store_true"
    )
    parser.add_argument("--require-geometry-contrast", action="store_true")
    parser.add_argument(
        "--require-geometry-valid-supervision", action="store_true"
    )
    parser.add_argument(
        "--require-triangulated-reference", action="store_true"
    )
    parser.add_argument(
        "--require-teacher-reference-set", action="store_true"
    )
    parser.add_argument("--require-xyz-late-adapter", action="store_true")
    parser.add_argument(
        "--require-global-weighted-mean", action="store_true"
    )
    parser.add_argument(
        "--require-wrong-branch-stop-gradient", action="store_true"
    )
    parser.add_argument(
        "--require-local-reference-training", action="store_true"
    )
    parser.add_argument(
        "--teacher-reference-set-chamfer-max-m",
        type=float,
        default=0.045,
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    records = parse_log(args.log)
    report = build_report(
        records,
        log_path=args.log,
        expected_steps=args.expected_steps,
        require_conditional_minus_null=args.require_conditional_minus_null,
        require_detached_target_condition=(
            args.require_detached_target_condition
        ),
        require_global_masked_mean=args.require_global_masked_mean,
        require_geometry_contrast=args.require_geometry_contrast,
        require_geometry_valid_supervision=(
            args.require_geometry_valid_supervision
        ),
        require_triangulated_reference=args.require_triangulated_reference,
        require_teacher_reference_set=args.require_teacher_reference_set,
        require_xyz_late_adapter=args.require_xyz_late_adapter,
        require_global_weighted_mean=args.require_global_weighted_mean,
        require_wrong_branch_stop_gradient=(
            args.require_wrong_branch_stop_gradient
        ),
        require_local_reference_training=(
            args.require_local_reference_training
        ),
        teacher_reference_set_chamfer_max_m=(
            args.teacher_reference_set_chamfer_max_m
        ),
    )
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 2 if args.strict and report["status"] != "pass" else 0


if __name__ == "__main__":
    raise SystemExit(main())
