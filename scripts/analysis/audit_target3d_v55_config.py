#!/usr/bin/env python3
"""Fail-closed resolved-config audit for the V5.5 XYZ mechanism proof."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import yaml


_MISSING = object()


_ALLOWED_REFERENCE_DIFFERENCES = {
    "output_dir",
    "target_component_resume",
    "wandb.name",
    "model.target_module.joint_stream_global_masked_mean_enabled",
    "model.target_module.joint_target3d_stream_enabled",
    "model.target_module.target_action_conditional_minus_null_enabled",
    "model.target_module.target_action_counterfactual_decomposition_enabled",
    "model.target_module.target_action_geometry_contrast_enabled",
    "model.target_module.target_action_global_masked_mean_enabled",
    "model.target_module.target_action_interface",
    "model.target_module.target_action_local_reference_probe_enabled",
    "model.target_module.target_action_residual_enabled",
    "model.target_module.target_action_xyz_adapter_dim",
    "model.target_module.target_action_xyz_adapter_enabled",
    "model.target_module.target_action_xyz_continuous_quality_enabled",
    "model.target_module.target_action_xyz_coordinate_clip",
    "model.target_module.target_action_xyz_fit_weight",
    "model.target_module.target_action_xyz_global_weighted_mean_enabled",
    "model.target_module.target_action_xyz_local_reference_offsets_m",
    "model.target_module.target_action_xyz_local_reference_training_enabled",
    "model.target_module.target_action_xyz_local_reference_weight",
    "model.target_module.target_action_xyz_num_heads",
    "model.target_module.target_action_xyz_on_weight",
    "model.target_module.target_action_xyz_pair_ranking_enabled",
    "model.target_module.target_action_xyz_pair_ranking_weight",
    "model.target_module.target_action_xyz_pair_ranking_wrong_stop_gradient",
    "model.target_module.target_action_xyz_quality_floor",
    "model.target_module.target_action_xyz_reference_frame",
    "model.target_module.target_action_xyz_use_target_tokens",
    "model.target_module.target_action_xyz_workspace_scale",
    "model.target_module.temporal_bridge_curriculum_enabled",
    "model.target_module.temporal_curriculum_both_valid_fraction",
    "model.target_module.temporal_curriculum_bridge_fraction",
    "model.target_module.temporal_curriculum_current_only_fraction",
    "model.target_module.temporal_curriculum_history_age",
    "model.target_module.temporal_curriculum_seed",
    "model.target_module.temporal_history_confidence_enabled",
    "model.target_module.temporal_state_augmentation_prob",
}


def _lookup(config: dict[str, Any], dotted: str) -> Any:
    value: Any = config
    for key in dotted.split("."):
        if not isinstance(value, dict) or key not in value:
            return _MISSING
        value = value[key]
    return value


def _load(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"config must contain a mapping: {path}")
    return value


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        flattened: dict[str, Any] = {}
        for key in sorted(value):
            path = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(_flatten(value[key], path))
        return flattened
    return {prefix: value}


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
        "log_window_aggregation_enabled": True,
        "target_action_learning_rate": 1.0e-4,
        "target_learning_rate": 1.0e-4,
        "resume": str(expected_base_checkpoint.resolve()),
        "target_component_resume": str(expected_target_checkpoint.resolve()),
        "model.target_module.target_action_interface": "explicit_xyz_late_adapter_v1",
        "model.target_module.target_action_xyz_adapter_enabled": True,
        "model.target_module.target_action_xyz_use_target_tokens": False,
        "model.target_module.target_action_xyz_reference_frame": "agent_relative_world_xyz",
        "model.target_module.target_action_xyz_adapter_dim": 128,
        "model.target_module.target_action_xyz_num_heads": 4,
        "model.target_module.target_action_xyz_workspace_scale": [0.5, 0.5, 0.5],
        "model.target_module.target_action_xyz_coordinate_clip": 4.0,
        "model.target_module.target_action_mode": "current",
        "model.target_module.target_action_residual_enabled": False,
        "model.target_module.target_action_conditional_minus_null_enabled": False,
        "model.target_module.target_action_geometry_contrast_enabled": False,
        "model.target_module.target_action_counterfactual_decomposition_enabled": False,
        "model.target_module.target_action_local_reference_probe_enabled": False,
        "model.target_module.target_kv_enabled": False,
        "model.target_module.target_film_enabled": False,
        "model.target_module.target_action_residual_cap_fraction": 0.05,
        "model.target_module.target_action_residual_base_rms_floor": 0.001,
        "model.target_module.target_action_require_triangulated_reference": True,
        "model.target_module.target_action_detach_target_condition": True,
        "model.target_module.target_action_supervision_scope": "geometry_valid",
        "model.target_module.target_action_xyz_continuous_quality_enabled": True,
        "model.target_module.target_action_xyz_quality_floor": 0.25,
        "model.target_module.target_action_xyz_global_weighted_mean_enabled": True,
        "model.target_module.target_action_xyz_fit_weight": 1.0,
        "model.target_module.target_action_xyz_on_weight": 0.25,
        "model.target_module.target_action_advantage_weight": 0.20,
        "model.target_module.target_action_shuffled_weight": 0.10,
        "model.target_module.target_action_shuffled_every": 2,
        "model.target_module.target_action_shuffled_objective": "fallback",
        "model.target_module.target_action_xyz_pair_ranking_enabled": True,
        "model.target_module.target_action_xyz_pair_ranking_wrong_stop_gradient": True,
        "model.target_module.target_action_xyz_pair_ranking_weight": 0.25,
        "model.target_module.target_action_xyz_local_reference_training_enabled": True,
        "model.target_module.target_action_xyz_local_reference_offsets_m": [0.01, 0.02, 0.05],
        "model.target_module.target_action_xyz_local_reference_weight": 0.10,
        "model.target_module.target_action_utility_enabled": False,
        "model.target_module.target_action_utility_runtime_gate_enabled": False,
        "model.target_module.temporal_reference_mode": "fuse",
        "model.target_module.temporal_state_augmentation_prob": 0.0,
        "model.target_module.temporal_bridge_curriculum_enabled": True,
        "model.target_module.temporal_curriculum_current_only_fraction": 0.15,
        "model.target_module.temporal_curriculum_both_valid_fraction": 0.20,
        "model.target_module.temporal_curriculum_bridge_fraction": 0.65,
        "model.target_module.temporal_curriculum_seed": 42,
        "model.target_module.temporal_curriculum_history_age": 1.0,
        "model.target_module.temporal_history_confidence_enabled": True,
        "model.target_module.predict_future_tokens": False,
        "model.target_module.runtime_predict_future_tokens": False,
        "model.target_module.joint_target3d_stream_enabled": False,
        "model.target_module.joint_stream_runtime_enabled": False,
        "model.target_module.target_geometry_global_masked_mean_enabled": True,
        "model.target_module.teacher_visual_hull_multi_point_enabled": True,
        "model.target_module.loss_weights.teacher_reference_set_matching": 0.01,
        "model.target_module.target_action_freeze_base": True,
        "model.target_module.target_action_freeze_target_condition": False,
    }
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
    fractions = [
        _lookup(
            candidate,
            f"model.target_module.temporal_curriculum_{name}_fraction",
        )
        for name in ("current_only", "both_valid", "bridge")
    ]
    fraction_sum_valid = all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        for value in fractions
    ) and math.isclose(sum(map(float, fractions)), 1.0, abs_tol=1e-12)
    checks.append(
        {
            "path": "model.target_module.temporal_curriculum_*_fraction",
            "status": "pass" if fraction_sum_valid else "fail",
            "expected": "finite fractions summing to 1",
            "actual": fractions,
        }
    )
    required_flag = (
        "model.target_module.target_action_xyz_adapter_enabled"
    )
    reference_flag = _lookup(reference, required_flag)
    candidate_flag = _lookup(candidate, required_flag)
    transition_valid = candidate_flag is True and reference_flag in {
        False,
        _MISSING,
    }
    transition_check = {
        "path": required_flag,
        "status": "pass" if transition_valid else "fail",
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
    checks.append(transition_check)
    reference_flat = _flatten(reference)
    candidate_flat = _flatten(candidate)
    resolved_differences = []
    for path in sorted(set(reference_flat) | set(candidate_flat)):
        reference_value = reference_flat.get(path, _MISSING)
        candidate_value = candidate_flat.get(path, _MISSING)
        if reference_value == candidate_value:
            continue
        resolved_differences.append(
            {
                "path": path,
                "allowed": path in _ALLOWED_REFERENCE_DIFFERENCES,
                "reference": (
                    "<missing>"
                    if reference_value is _MISSING
                    else reference_value
                ),
                "candidate": (
                    "<missing>"
                    if candidate_value is _MISSING
                    else candidate_value
                ),
            }
        )
    unexpected_differences = [
        item for item in resolved_differences if not item["allowed"]
    ]
    failed = [item for item in checks if item["status"] == "fail"]
    violations = [*failed, *unexpected_differences]
    return {
        "schema_version": 1,
        "status": "PASS" if not violations else "FAIL",
        "reference_config": str(reference_path.resolve()),
        "candidate_config": str(candidate_path.resolve()),


        "required_flag": required_flag,
        "required_flag_enabled": candidate_flag is True,
        "required_flag_transition_valid": transition_valid,
        "allowed_difference_paths": sorted(
            _ALLOWED_REFERENCE_DIFFERENCES
        ),
        "differences": resolved_differences,
        "checks": checks,
        "violations": violations,
        "unexpected_differences": unexpected_differences,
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
        print(f"[v55-config-audit:error] {error}")
        return 2
    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
