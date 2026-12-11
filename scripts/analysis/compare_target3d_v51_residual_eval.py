#!/usr/bin/env python3
"""Validate and summarize a three- or four-mode Target3D residual evaluation."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analysis.compare_target3d_paired_eval import (
    _aggregate_episode_diagnostics,
    _aggregate_latency,
    _load_expected_tasks,
    _load_results,
    _load_summary_checkpoint,
    _load_yaml,
    _read_success_vector,
    _result_trial_ids,
    _task_label,
)
from scripts.analysis.compare_target3d_reliability_eval import _pair_metrics


CORE_MODES = ("off", "current", "ungated")
FULL_MODES = ("off", "current", "routed", "ungated")

MODES = FULL_MODES
RESIDUAL_DIAGNOSTIC_KEYS = (
    "target_action_geometry_score_mean",
    "target_action_semantic_score_mean",
    "target_action_reliability_score_mean",
    "target_action_base_gate_mean",
    "target_action_utility_mean",
    "target_action_utility_gate_mean",
    "target_action_final_gate_mean",
    "target_action_cap_scale_mean",
    "target_action_cap_saturated_mean",
    "target_action_base_rms_mean",
    "target_action_residual_raw_rms_mean",
    "target_action_residual_capped_rms_mean",
    "target_action_residual_gated_rms_mean",
)


def _validate_residual_diagnostics(
    diagnostics: list[dict[str, Any]], *, mode: str, task: str
) -> None:
    for episode_index, episode in enumerate(diagnostics):
        if int(episode.get("replans", 0)) <= 0:
            raise ValueError(
                f"No Target3D replans in {task} mode={mode} episode={episode_index}"
            )
        missing = [key for key in RESIDUAL_DIAGNOSTIC_KEYS if key not in episode]
        if missing:
            raise ValueError(
                f"Residual diagnostics missing for {task} mode={mode} "
                f"episode={episode_index}: {missing}"
            )
        for key in RESIDUAL_DIAGNOSTIC_KEYS:
            value = episode[key]
            if not isinstance(value, Mapping) or "mean" not in value:
                raise ValueError(
                    f"Malformed residual diagnostic {key} for {task} mode={mode}"
                )
        if mode == "off" and abs(
            float(episode["target_action_final_gate_mean"]["mean"])
        ) > 1e-8:
            raise ValueError(
                f"Target3D residual off mode is not exactly zero-gated for {task} "
                f"episode={episode_index}"
            )


def _validate_models(mode_dirs: Mapping[str, Path]) -> dict[str, Any]:
    modes = tuple(mode for mode in FULL_MODES if mode in mode_dirs)
    normalized: dict[str, dict[str, Any]] = {}
    utility_gate_by_mode: dict[str, bool] = {}
    interface_by_mode: dict[str, str] = {}
    for mode in modes:
        path = mode_dirs[mode] / "model_overrides.yaml"
        model = _load_yaml(path)
        target = model.get("target_module")
        if not isinstance(target, Mapping):
            raise ValueError(f"model_overrides.yaml has no target_module: {path}")
        explicit_xyz = (
            target.get("target_action_xyz_adapter_enabled") is True
            and target.get("target_action_interface")
            == "explicit_xyz_late_adapter_v1"
            and target.get("target_action_xyz_use_target_tokens") is False
        )
        interface = (
            "explicit_xyz_late_adapter_v1"
            if explicit_xyz
            else "legacy_target_action_residual"
        )
        interface_by_mode[mode] = interface
        expected = {
            "enabled": True,
            "target_action_residual_enabled": not explicit_xyz,
            "target_kv_enabled": False,
            "target_film_enabled": False,
            "joint_stream_runtime_enabled": False,
            "target_action_residual_cap_fraction": 0.05,
            "target_action_low_teacher_max": 0.25,
            "target_action_high_teacher_min": 0.60,
            "target_action_mode": mode,
        }
        actual = {key: target.get(key) for key in expected}
        if actual != expected:
            raise ValueError(
                f"Invalid protected Target3D action contract for mode={mode}: "
                f"{actual!r} != {expected!r}"
            )
        if not explicit_xyz and target.get("target_action_residual_enabled") is not True:
            raise ValueError(
                f"No supported Target3D action interface for mode={mode}."
            )
        utility_enabled = bool(
            target.get("target_action_utility_enabled", True)
        )
        utility_runtime_gate = target.get(
            "target_action_utility_runtime_gate_enabled"
        )
        if not isinstance(utility_runtime_gate, bool):
            raise ValueError(
                "target_action_utility_runtime_gate_enabled is not boolean "
                f"for mode={mode}: {utility_runtime_gate!r}"
            )
        if utility_runtime_gate and not utility_enabled:
            raise ValueError(
                "utility runtime gate is enabled without a utility head for "
                f"mode={mode}"
            )
        if mode == "routed" and not utility_runtime_gate:
            raise ValueError("routed mode has no utility runtime gate")
        utility_gate_by_mode[mode] = utility_runtime_gate
        normalized_model = copy.deepcopy(dict(model))
        normalized_target = normalized_model["target_module"]
        normalized_target["target_action_mode"] = "__V51_ACTION_MODE__"
        normalized_target[
            "target_action_utility_runtime_gate_enabled"
        ] = "__V51_ROUTED_GATE__"
        normalized[mode] = normalized_model
    if len({json.dumps(value, sort_keys=True) for value in normalized.values()}) != 1:
        raise ValueError(
            "Target3D residual model configurations differ by more than the protected "
            "target_action_mode/runtime-gate routing pair"
        )
    if len(set(interface_by_mode.values())) != 1:
        raise ValueError(
            f"Target3D action interfaces differ across modes: {interface_by_mode}"
        )
    non_routed_gates = {
        gate for mode, gate in utility_gate_by_mode.items() if mode != "routed"
    }
    if len(non_routed_gates) != 1:
        raise ValueError(
            "non-routed modes use inconsistent utility runtime gates: "
            f"{utility_gate_by_mode}"
        )


    non_routed_gate = next(iter(non_routed_gates))
    gate_policy = "always_on_legacy" if non_routed_gate else "routed_only"
    return {
        "target3d_enabled_in_all_modes": True,
        "residual_expert_enabled_in_all_modes": (
            next(iter(interface_by_mode.values()))
            == "legacy_target_action_residual"
        ),
        "explicit_xyz_adapter_enabled_in_all_modes": (
            next(iter(interface_by_mode.values()))
            == "explicit_xyz_late_adapter_v1"
        ),
        "target_action_interface": next(iter(interface_by_mode.values())),
        "legacy_target_kv_enabled": False,
        "legacy_target_film_enabled": False,
        "future_action_routing_enabled": False,
        "target_action_utility_runtime_gate_policy": gate_policy,
        "target_action_residual_cap_fraction": 0.05,
        "target_action_low_teacher_max": 0.25,
        "target_action_high_teacher_min": 0.60,
        "only_model_differences": [
            "model.target_module.target_action_mode",
            "model.target_module.target_action_utility_runtime_gate_enabled",
        ],
        "evaluated_modes": list(modes),
    }


def compare_v51_modes(
    *,
    mode_dirs: Mapping[str, Path],
    expected_task_file: Path,
    expected_trials: int,
    expected_trial_start: int,
    expected_eval_seed: int = 42,
    expected_action_horizon: int = 16,
    expected_replan_steps: int = 12,
    bootstrap_samples: int = 10_000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    mode_set = set(mode_dirs)
    if mode_set not in (set(CORE_MODES), set(FULL_MODES)):
        raise ValueError(
            f"Expected core modes {CORE_MODES} or full modes {FULL_MODES}, "
            f"got {sorted(mode_dirs)}"
        )
    modes = tuple(mode for mode in FULL_MODES if mode in mode_set)
    if expected_trials <= 0 or expected_trial_start < 0:
        raise ValueError("expected_trials must be positive and trial_start non-negative")
    model_validation = _validate_models(mode_dirs)
    checkpoints = {
        mode: _load_summary_checkpoint(mode_dirs[mode]) for mode in modes
    }
    if len(set(checkpoints.values())) != 1:
        raise ValueError(
            f"Target3D residual modes use different checkpoints: {checkpoints}"
        )

    expected_tasks = _load_expected_tasks(expected_task_file)
    expected_set = set(expected_tasks)
    results = {mode: _load_results(mode_dirs[mode]) for mode in modes}
    for mode in modes:
        if set(results[mode]) != expected_set:
            missing = sorted(expected_set - set(results[mode]))
            extra = sorted(set(results[mode]) - expected_set)
            raise ValueError(f"mode={mode} task mismatch: missing={missing}, extra={extra}")

    records: list[dict[str, Any]] = []
    diagnostics: dict[str, list[dict[str, Any]]] = {mode: [] for mode in modes}
    checkpoint_fingerprints: set[str] = set()
    for key in expected_tasks:
        task_results = {mode: results[mode][key] for mode in modes}
        descriptions = {str(value.get("task_description")) for value in task_results.values()}
        seeds = {value.get("evaluation_seed") for value in task_results.values()}
        if len(descriptions) != 1:
            raise ValueError(f"Task descriptions differ for {_task_label(key)}")
        if seeds != {expected_eval_seed}:
            raise ValueError(
                f"Evaluation seed mismatch for {_task_label(key)}: "
                f"{seeds!r} != {{{expected_eval_seed}}}"
            )

        trial_ids_by_mode: dict[str, list[int]] = {}
        state_fingerprints: dict[str, list[str]] = {}
        success_vectors: dict[str, list[bool]] = {}
        episode_diagnostics: dict[str, list[dict[str, Any]]] = {}
        for mode, result in task_results.items():
            if result.get("action_mode") != mode:
                raise ValueError(
                    f"Result action_mode mismatch for {_task_label(key)}: "
                    f"mode={mode}, stored={result.get('action_mode')!r}"
                )
            if result.get("action_route") != "residual":
                raise ValueError(
                    f"Result action_route is not residual for "
                    f"{_task_label(key)} mode={mode}"
                )
            if int(result.get("action_horizon", -1)) != expected_action_horizon:
                raise ValueError(
                    f"Action horizon mismatch for {_task_label(key)} mode={mode}: "
                    f"{result.get('action_horizon')!r} != {expected_action_horizon}"
                )
            if int(result.get("replan_steps", -1)) != expected_replan_steps:
                raise ValueError(
                    f"Replan steps mismatch for {_task_label(key)} mode={mode}: "
                    f"{result.get('replan_steps')!r} != {expected_replan_steps}"
                )
            if result.get("mask_provider") != "none":
                raise ValueError(
                    f"Non-causal mask provider for {_task_label(key)} mode={mode}: "
                    f"{result.get('mask_provider')!r}"
                )
            if result.get("save_rollout_video") is not False:
                raise ValueError(
                    f"Rollout video unexpectedly enabled for {_task_label(key)} "
                    f"mode={mode}"
                )
            checkpoint_fingerprint = result.get("checkpoint_fingerprint")
            if not isinstance(checkpoint_fingerprint, str) or not checkpoint_fingerprint:
                raise ValueError(
                    f"Missing checkpoint fingerprint for {_task_label(key)} mode={mode}"
                )
            checkpoint_fingerprints.add(checkpoint_fingerprint)
            if mode == "routed":
                if result.get("utility_auc_approved") is not True:
                    raise ValueError(
                        f"Routed result lacks held-out utility AUC approval for "
                        f"{_task_label(key)}"
                    )
                if (
                    result.get("utility_auc_approval_checkpoint_fingerprint")
                    != checkpoint_fingerprint
                ):
                    raise ValueError(
                        f"Routed utility approval fingerprint mismatch for "
                        f"{_task_label(key)}"
                    )
            if int(result.get("total_episodes", -1)) != expected_trials:
                raise ValueError(
                    f"Unexpected trial count in {result['_result_path']}: "
                    f"{result.get('total_episodes')} != {expected_trials}"
                )
            trial_ids = _result_trial_ids(
                result, trials=expected_trials, trial_start=expected_trial_start
            )
            fingerprints = result.get("initial_state_fingerprints")
            if not isinstance(fingerprints, list) or len(fingerprints) != expected_trials:
                raise ValueError(
                    f"Wrong initial-state fingerprints for {_task_label(key)} mode={mode}"
                )
            per_episode = result.get("episode_target3d_diagnostics")
            if not isinstance(per_episode, list) or len(per_episode) != expected_trials:
                raise ValueError(
                    f"Target3D diagnostics missing for {_task_label(key)} mode={mode}"
                )
            _validate_residual_diagnostics(
                per_episode, mode=mode, task=_task_label(key)
            )
            trial_ids_by_mode[mode] = trial_ids
            state_fingerprints[mode] = [str(value) for value in fingerprints]
            success_vectors[mode] = _read_success_vector(result, trial_ids)
            episode_diagnostics[mode] = per_episode
            diagnostics[mode].extend(per_episode)

        if len({tuple(value) for value in trial_ids_by_mode.values()}) != 1:
            raise ValueError(f"Trial ids differ for {_task_label(key)}")
        if len({tuple(value) for value in state_fingerprints.values()}) != 1:
            raise ValueError(f"Initial states differ for {_task_label(key)}")
        shared_trials = trial_ids_by_mode["off"]
        shared_fingerprints = state_fingerprints["off"]
        for index, trial_id in enumerate(shared_trials):
            record: dict[str, Any] = {
                "task_suite": key[0],
                "task_id": key[1],
                "trial": trial_id,
                "initial_state_fingerprint": shared_fingerprints[index],
            }
            for mode in modes:
                record[f"{mode}_success"] = success_vectors[mode][index]
                record[f"{mode}_diagnostics"] = episode_diagnostics[mode][index]
            records.append(record)

    if len(checkpoint_fingerprints) != 1:
        raise ValueError(
            "Per-result checkpoint fingerprints differ across Target3D residual modes: "
            f"{sorted(checkpoint_fingerprints)}"
        )

    if "routed" in modes:
        pairs = (
            ("current_vs_off", "current", "off"),
            ("routed_vs_off", "routed", "off"),
            ("ungated_vs_off", "ungated", "off"),
            ("routed_vs_current", "routed", "current"),
            ("routed_vs_ungated", "routed", "ungated"),
        )
    else:
        pairs = (
            ("current_vs_off", "current", "off"),
            ("ungated_vs_off", "ungated", "off"),
            ("current_vs_ungated", "current", "ungated"),
        )
    comparisons = {
        name: _pair_metrics(
            records,
            left=left,
            right=right,
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed,
        )
        for name, left, right in pairs
    }
    return {
        "status": "PASS",
        "protocol": {
            "checkpoint": checkpoints["off"],
            "checkpoint_fingerprint": next(iter(checkpoint_fingerprints)),
            "task_file": str(expected_task_file.resolve()),
            "tasks": len(expected_tasks),
            "trials_per_task": expected_trials,
            "trial_start": expected_trial_start,
            "trial_ids": list(
                range(expected_trial_start, expected_trial_start + expected_trials)
            ),
            "episodes_per_mode": len(records),
            "modes": list(modes),
            "mode_count": len(modes),
            "total_episodes": len(records) * len(modes),
            "initial_state_fingerprints_match": True,
            "evaluation_seeds_match": True,
            "evaluation_seed": expected_eval_seed,
            "action_horizon": expected_action_horizon,
            "replan_steps": expected_replan_steps,
            "mask_provider": "none",
            "rollout_video_enabled": False,
            "routed_utility_auc_approved": (
                True if "routed" in modes else None
            ),
            **model_validation,
        },
        "comparisons": comparisons,
        "runtime": {
            mode: _aggregate_latency(results[mode].values()) for mode in modes
        },
        "diagnostics": {
            mode: _aggregate_episode_diagnostics(values)
            for mode, values in diagnostics.items()
        },
        "trials": records,
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    protocol = report["protocol"]
    lines = [
        "# Target3D residual held-out evaluation",
        "",
        f"Protocol validation: **PASS**. All {protocol['mode_count']} modes use the same "
        "checkpoint, tasks, absolute trials, evaluation seed, and initial states.",
        "The legacy Target3D K/V and FiLM routes are disabled in every mode.",
        "",
        f"- Checkpoint: `{protocol['checkpoint']}`",
        f"- Checkpoint fingerprint: `{protocol['checkpoint_fingerprint']}`",
        f"- Tasks × trials × modes: {protocol['tasks']} × "
        f"{protocol['trials_per_task']} × {protocol['mode_count']} = "
        f"{protocol['total_episodes']} episodes",
        f"- Modes: `{protocol['modes']}`",
        f"- Absolute trials: `{protocol['trial_ids']}`",
        "",
        "| Comparison | Episodes | Left success | Right success | Delta | Left only | Right only | p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, value in report["comparisons"].items():
        lines.append(
            f"| {name} | {value['paired_trials']} | "
            f"{100 * value['left_success_rate']:.1f}% | "
            f"{100 * value['right_success_rate']:.1f}% | "
            f"{value['delta_percentage_points']:+.1f} pp | "
            f"{value['left_only_success']} | {value['right_only_success']} | "
            f"{value['mcnemar_exact_p']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for mode in CORE_MODES:
        parser.add_argument(f"--{mode.replace('_', '-')}-dir", type=Path, required=True)
    parser.add_argument("--routed-dir", type=Path)
    parser.add_argument("--expected-task-file", type=Path, required=True)
    parser.add_argument("--expected-trials", type=int, required=True)
    parser.add_argument("--expected-trial-start", type=int, required=True)
    parser.add_argument("--expected-eval-seed", type=int, default=42)
    parser.add_argument("--expected-action-horizon", type=int, default=16)
    parser.add_argument("--expected-replan-steps", type=int, default=12)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()
    report = compare_v51_modes(
        mode_dirs={
            mode: path
            for mode in FULL_MODES
            if (path := getattr(args, f"{mode}_dir", None)) is not None
        },
        expected_task_file=args.expected_task_file,
        expected_trials=args.expected_trials,
        expected_trial_start=args.expected_trial_start,
        expected_eval_seed=args.expected_eval_seed,
        expected_action_horizon=args.expected_action_horizon,
        expected_replan_steps=args.expected_replan_steps,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.output_md.write_text(render_markdown(report), encoding="utf-8")
    print(f"[v51-eval] report={args.output_md}")


if __name__ == "__main__":
    main()
