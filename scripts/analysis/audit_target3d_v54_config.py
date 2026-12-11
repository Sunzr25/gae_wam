#!/usr/bin/env python3
"""Fail-closed config audit for the V5.4 warm-start mechanism smoke."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import yaml


_MISSING = object()


def _load(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"config must contain a mapping: {path}")
    return value


def _lookup(config: dict[str, Any], dotted: str) -> Any:
    value: Any = config
    for key in dotted.split("."):
        if not isinstance(value, dict) or key not in value:
            return _MISSING
        value = value[key]
    return value


def audit(
    *,
    reference_path: Path,
    candidate_path: Path,
    expected_base_checkpoint: Path,
    expected_target_checkpoint: Path,
) -> dict[str, Any]:
    reference = _load(reference_path)
    candidate = _load(candidate_path)
    expected: dict[str, Any] = {
        "max_steps": 1000,
        "save_every": 1000,
        "eval_every": 0,
        "warmup_steps": 50,
        "lr_scheduler_type": "constant",
        "batch_size": 6,
        "gradient_accumulation_steps": 1,
        "target_action_learning_rate": 1.0e-4,
        "target_learning_rate": 1.0e-4,
        "log_window_aggregation_enabled": True,
        "resume": str(expected_base_checkpoint.resolve()),
        "target_component_resume": str(expected_target_checkpoint.resolve()),
        "model.target_module.target_action_residual_enabled": True,
        "model.target_module.target_action_conditional_minus_null_enabled": True,
        "model.target_module.target_action_geometry_contrast_enabled": True,
        "model.target_module.target_action_require_triangulated_reference": True,
        "model.target_module.target_action_residual_math_version": "fp32_delta_v2",
        "model.target_module.target_action_detach_target_condition": True,
        "model.target_module.target_action_freeze_base": True,
        "model.target_module.target_action_freeze_target_condition": False,
        "model.target_module.target_action_global_masked_mean_enabled": True,
        "model.target_module.target_geometry_global_masked_mean_enabled": True,
        "model.target_module.joint_stream_global_masked_mean_enabled": True,
        "model.target_module.refinement_input_normalization_enabled": True,
        "model.target_module.teacher_visual_hull_multi_point_enabled": True,
        "model.target_module.total_trust_radius": 0.05,
        "model.target_module.target_action_supervision_scope": "geometry_valid",
        "model.target_module.target_action_shuffled_objective": "fallback",
        "model.target_module.target_action_low_bypass_weight": 0.0,
        "model.target_module.target_action_invalid_bypass_weight": 0.0,
        "model.target_module.target_action_counterfactual_decomposition_enabled": True,
        "model.target_module.target_action_local_reference_probe_enabled": True,
        "model.target_module.target_action_utility_enabled": False,
        "model.target_module.target_action_utility_weight": 0.0,
        "model.target_module.target_action_utility_runtime_gate_enabled": False,
        "model.target_module.target_kv_enabled": False,
        "model.target_module.target_film_enabled": False,
        "model.target_module.joint_stream_runtime_enabled": False,
    }
    violations = []
    checks = []
    for path, expected_value in expected.items():
        actual = _lookup(candidate, path)
        passed = actual is not _MISSING and actual == expected_value
        checks.append(
            {
                "path": path,
                "status": "pass" if passed else "fail",
                "expected": expected_value,
                "actual": "<missing>" if actual is _MISSING else actual,
            }
        )
        if not passed:
            violations.append(checks[-1])

    teacher_set_weight_path = (
        "model.target_module.loss_weights.teacher_reference_set_matching"
    )
    teacher_set_weight = _lookup(candidate, teacher_set_weight_path)
    teacher_set_weight_enabled = (
        isinstance(teacher_set_weight, (int, float))
        and not isinstance(teacher_set_weight, bool)
        and math.isfinite(float(teacher_set_weight))
        and float(teacher_set_weight) > 0.0
    )
    teacher_set_weight_check = {
        "path": teacher_set_weight_path,
        "status": "pass" if teacher_set_weight_enabled else "fail",
        "expected": "finite numeric weight > 0",
        "actual": (
            "<missing>" if teacher_set_weight is _MISSING else teacher_set_weight
        ),
    }
    checks.append(teacher_set_weight_check)
    if not teacher_set_weight_enabled:
        violations.append(teacher_set_weight_check)

    flag_path = "model.target_module.target_action_geometry_contrast_enabled"
    reference_flag = _lookup(reference, flag_path)
    candidate_flag = _lookup(candidate, flag_path)
    transition_valid = candidate_flag is True and reference_flag in {
        False,
        _MISSING,
    }
    if not transition_valid:
        violations.append(
            {
                "path": flag_path,
                "status": "fail",
                "expected": "false/missing -> true",
                "actual": {
                    "reference": (
                        "<missing>" if reference_flag is _MISSING else reference_flag
                    ),
                    "candidate": (
                        "<missing>" if candidate_flag is _MISSING else candidate_flag
                    ),
                },
            }
        )

    return {
        "schema_version": 1,
        "status": "PASS" if not violations else "FAIL",
        "reference_config": str(reference_path.resolve()),
        "candidate_config": str(candidate_path.resolve()),
        "required_flag": flag_path,
        "required_flag_enabled": candidate_flag is True,
        "required_flag_transition_valid": transition_valid,
        "teacher_reference_set_contract": {
            "multi_point_enabled": (
                _lookup(
                    candidate,
                    "model.target_module.teacher_visual_hull_multi_point_enabled",
                )
                is True
            ),
            "set_matching_loss_weight": (
                None
                if teacher_set_weight is _MISSING
                else teacher_set_weight
            ),
            "set_matching_loss_enabled": teacher_set_weight_enabled,
        },
        "checks": checks,
        "unexpected_differences": violations,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--expected-base-checkpoint", required=True, type=Path)
    parser.add_argument("--expected-target-checkpoint", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = audit(
            reference_path=args.reference,
            candidate_path=args.candidate,
            expected_base_checkpoint=args.expected_base_checkpoint,
            expected_target_checkpoint=args.expected_target_checkpoint,
        )
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"[v54-config-audit:error] {error}")
        return 2
    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
