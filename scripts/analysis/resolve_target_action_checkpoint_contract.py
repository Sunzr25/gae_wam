#!/usr/bin/env python3
"""Resolve non-tensor Target3D action semantics for checkpoint evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


BEHAVIOR_KEYS: tuple[str, ...] = (
    "target_action_residual_enabled",
    "target_action_interface",
    "target_action_xyz_adapter_enabled",
    "target_action_xyz_use_target_tokens",
    "target_action_xyz_reference_frame",
    "target_action_xyz_adapter_dim",
    "target_action_xyz_num_heads",
    "target_action_xyz_workspace_scale",
    "target_action_xyz_coordinate_clip",
    "target_action_xyz_action_anchor_index",
    "target_action_conditional_minus_null_enabled",
    "target_action_geometry_contrast_enabled",
    "target_action_require_triangulated_reference",
    "target_action_residual_math_version",
    "target_action_residual_hidden_dim",
    "target_action_residual_num_layers",
    "target_action_residual_num_heads",
    "target_action_residual_cap_fraction",
    "target_action_residual_base_rms_floor",
    "num_tokens",
    "token_dim",
    "num_refine_layers",
    "samples_per_view",
    "refinement_input_normalization_enabled",
    "min_update_range",
    "max_update_range",
    "total_trust_radius",
    "runtime_refine_layers",
    "fallback_depth",
    "workspace_anchor_radius",
    "fallback_kv_confidence",
    "trust_boundary_kv_confidence",
    "temporal_reference_mode",
    "temporal_previous_max_weight",
    "temporal_reprojection_temperature",
    "temporal_history_confidence_enabled",
    "temporal_bridge_curriculum_enabled",
    "temporal_curriculum_current_only_fraction",
    "temporal_curriculum_both_valid_fraction",
    "temporal_curriculum_bridge_fraction",
    "temporal_curriculum_history_age",
    "num_agent_anchors",
    "require_agent_position",
    "rebuild_action_tokens",
    "action_geometry_embedding_enabled",
    "joint_stream_runtime_enabled",
    "target_kv_enabled",
    "target_film_enabled",
)

REQUIRED_PROTECTED_ACTION_VALUES: dict[str, Any] = {
    "enabled": True,
    "joint_stream_runtime_enabled": False,
    "target_kv_enabled": False,
    "target_film_enabled": False,
}


class ContractError(ValueError):
    """A checkpoint/run configuration cannot be evaluated safely."""


def discover_run_config(checkpoint: Path) -> Path:
    """Find the nearest ancestor ``config.yaml`` for *checkpoint*."""

    checkpoint = checkpoint.expanduser().resolve(strict=True)
    for directory in checkpoint.parents:
        candidate = directory / "config.yaml"
        if candidate.is_file():
            return candidate.resolve(strict=True)
    raise ContractError(
        "cannot find the checkpoint run config.yaml in any ancestor of "
        f"{checkpoint}; set CHECKPOINT_RUN_CONFIG to the owning run config"
    )


def _load_mapping(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ContractError(f"cannot read {label} {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"{label} must contain a YAML mapping: {path}")
    return value


def load_training_target_config(config_path: Path) -> dict[str, Any]:
    config = _load_mapping(config_path, label="checkpoint run config")
    model = config.get("model")
    target = model.get("target_module") if isinstance(model, dict) else None
    if not isinstance(target, dict):
        raise ContractError(
            "checkpoint run config has no model.target_module mapping: "
            f"{config_path}"
        )
    return target


def compose_runtime_target_config(
    *, config_dir: Path, task: str
) -> dict[str, Any]:
    config_dir = config_dir.expanduser().resolve(strict=True)
    if not task or any(char.isspace() for char in task):
        raise ContractError(f"invalid Hydra task name: {task!r}")
    try:
        with initialize_config_dir(
            config_dir=os.fspath(config_dir), version_base=None
        ):
            config = compose(config_name="train", overrides=[f"task={task}"])
        target = OmegaConf.to_container(
            config.model.target_module, resolve=True, enum_to_str=True
        )
    except Exception as exc:
        raise ContractError(
            f"cannot compose evaluation task {task!r} from {config_dir}: {exc}"
        ) from exc
    if not isinstance(target, dict):
        raise ContractError(
            f"evaluation task {task!r} has no model.target_module mapping"
        )
    return target


def _same_value(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) <= 1e-12
    return left == right


def _hydra_value(value: Any) -> str:


    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def resolve_contract(
    *,
    checkpoint: Path,
    run_config: Path | None,
    runtime_config_dir: Path,
    task: str,
) -> dict[str, Any]:
    checkpoint = checkpoint.expanduser().resolve(strict=True)
    if run_config is None:
        run_config = discover_run_config(checkpoint)
    else:
        run_config = run_config.expanduser().resolve(strict=True)
        if run_config.name != "config.yaml":
            raise ContractError(
                "CHECKPOINT_RUN_CONFIG must name the owning run's config.yaml; "
                f"got {run_config}"
            )

    training = load_training_target_config(run_config)
    runtime = compose_runtime_target_config(
        config_dir=runtime_config_dir, task=task
    )

    protocol_errors = []
    for key, expected in REQUIRED_PROTECTED_ACTION_VALUES.items():
        if key not in training:
            protocol_errors.append(f"{key}=<missing> (required {expected!r})")
        elif not _same_value(training[key], expected):
            protocol_errors.append(
                f"{key}={training[key]!r} (required {expected!r})"
            )
    legacy_residual = (
        training.get("target_action_residual_enabled") is True
        and training.get("target_action_xyz_adapter_enabled", False) is not True
    )
    explicit_xyz = (
        training.get("target_action_residual_enabled") is False
        and training.get("target_action_xyz_adapter_enabled") is True
        and training.get("target_action_interface")
        == "explicit_xyz_late_adapter_v1"
        and training.get("target_action_xyz_use_target_tokens") is False
    )
    if not legacy_residual and not explicit_xyz:
        protocol_errors.append(
            "expected exactly one protected action interface: legacy residual "
            "or explicit_xyz_late_adapter_v1"
        )
    if protocol_errors:
        raise ContractError(
            "checkpoint is incompatible with residual-only/protected "
            "Target3D action evaluation: "
            + "; ".join(protocol_errors)
        )

    overrides: list[str] = []
    actions: dict[str, dict[str, Any]] = {}
    for key in BEHAVIOR_KEYS:
        training_has = key in training
        runtime_has = key in runtime
        if training_has:
            value = training[key]


            prefix = "" if runtime_has else "+"
            override = (
                f"{prefix}model.target_module.{key}={_hydra_value(value)}"
            )
            overrides.append(override)
            actions[key] = {
                "action": "set",
                "checkpoint": value,
                "runtime_before": runtime.get(key, "<missing>"),
                "changed": not runtime_has
                or not _same_value(value, runtime.get(key)),
            }
        elif runtime_has:


            override = f"~model.target_module.{key}"
            overrides.append(override)
            actions[key] = {
                "action": "delete",
                "checkpoint": "<missing>",
                "runtime_before": runtime[key],
                "changed": True,
            }

    digest = hashlib.sha256(run_config.read_bytes()).hexdigest()
    return {
        "schema_version": 1,
        "checkpoint": os.fspath(checkpoint),
        "run_config": os.fspath(run_config),
        "run_config_sha256": digest,
        "task": task,
        "behavior_keys": list(BEHAVIOR_KEYS),
        "actions": actions,
        "hydra_overrides": overrides,
        "runtime_routing_mutable": [
            "target_action_mode",
            "target_action_utility_runtime_gate_enabled",
        ],
        "checkpoint_component_contract": {
            "loading_policy": "strict",
            "required_components": [
                "target_geometry_module",
                (
                    "target_action_xyz_adapter"
                    if explicit_xyz
                    else "target_action_residual_expert"
                ),
            ],
            "source": "embedded target_module_config plus resolved run config",
        },
        "action_interface": (
            "explicit_xyz_late_adapter_v1"
            if explicit_xyz
            else "legacy_target_action_residual"
        ),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--run-config",
        type=Path,
        help="Owning run config.yaml (normally auto-discovered)",
    )
    parser.add_argument("--runtime-config-dir", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = resolve_contract(
            checkpoint=args.checkpoint,
            run_config=args.run_config,
            runtime_config_dir=args.runtime_config_dir,
            task=args.task,
        )
    except (ContractError, FileNotFoundError) as exc:
        print(f"[target-action-contract:error] {exc}", file=sys.stderr)
        return 2

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    for override in report["hydra_overrides"]:
        print(override)
    print(
        "[target-action-contract] "
        f"config={report['run_config']} sha256={report['run_config_sha256'][:12]} "
        f"overrides={len(report['hydra_overrides'])}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
