#!/usr/bin/env python3
"""Validate and summarize a paired Target3D reliability-threshold sweep."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analysis.compare_target3d_paired_eval import (
    _aggregate_episode_diagnostics,
    _aggregate_latency,
    _cluster_bootstrap_ci,
    _load_expected_tasks,
    _load_results,
    _load_summary_checkpoint,
    _load_yaml,
    _paired_metrics,
    _read_success_vector,
    _result_trial_ids,
    _task_label,
)


@dataclass(frozen=True)
class Candidate:
    label: str
    low: float
    high: float
    root: Path


def _target_config(model: Mapping[str, Any], path: Path) -> Mapping[str, Any]:
    target = model.get("target_module")
    if not isinstance(target, Mapping):
        raise ValueError(f"model_overrides.yaml has no target_module: {path}")
    return target


def _normalized_model(model: Mapping[str, Any]) -> dict[str, Any]:
    normalized = copy.deepcopy(dict(model))
    target = normalized.get("target_module")
    if not isinstance(target, dict):
        raise ValueError("model_overrides.yaml has no model.target_module")
    target["enabled"] = "__TARGET3D_SWITCH__"
    target["target_reliability_gate_enabled"] = "__RELIABILITY_SWITCH__"
    target["target_reliability_low"] = "__LOW_THRESHOLD__"
    target["target_reliability_high"] = "__HIGH_THRESHOLD__"
    return normalized


def _validate_models(off_dir: Path, candidates: Sequence[Candidate]) -> dict[str, Any]:
    off_path = off_dir / "model_overrides.yaml"
    off_model = _load_yaml(off_path)
    off_target = _target_config(off_model, off_path)
    if bool(off_target.get("enabled", False)):
        raise ValueError(f"Target3D-off reference is enabled: {off_path}")
    if bool(off_target.get("target_reliability_gate_enabled", False)):
        raise ValueError(f"Target3D-off reliability route is enabled: {off_path}")

    normalized_off = _normalized_model(off_model)
    settings: dict[str, dict[str, float]] = {}
    for candidate in candidates:
        path = candidate.root / "model_overrides.yaml"
        model = _load_yaml(path)
        target = _target_config(model, path)
        if not bool(target.get("enabled", False)):
            raise ValueError(f"Threshold candidate is Target3D-disabled: {path}")
        if not bool(target.get("target_reliability_gate_enabled", False)):
            raise ValueError(f"Threshold candidate is reliability-disabled: {path}")
        actual_low = float(target.get("target_reliability_low", -1.0))
        actual_high = float(target.get("target_reliability_high", -1.0))
        if abs(actual_low - candidate.low) > 1e-9:
            raise ValueError(
                f"Candidate {candidate.label} low={actual_low}, expected {candidate.low}"
            )
        if abs(actual_high - candidate.high) > 1e-9:
            raise ValueError(
                f"Candidate {candidate.label} high={actual_high}, expected {candidate.high}"
            )
        if _normalized_model(model) != normalized_off:
            raise ValueError(
                f"Candidate {candidate.label} differs from off by more than the "
                "Target3D/reliability switches and low/high thresholds"
            )
        settings[candidate.label] = {"low": actual_low, "high": actual_high}
    return {
        "off_switches": [False, False],
        "candidate_switches": [True, True],
        "allowed_model_differences": [
            "model.target_module.enabled",
            "model.target_module.target_reliability_gate_enabled",
            "model.target_module.target_reliability_low",
            "model.target_module.target_reliability_high",
        ],
        "settings": settings,
    }


def _pair_metrics(
    records: Sequence[Mapping[str, Any]],
    *,
    left_key: str,
    right_key: str,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    paired = [
        {
            **record,
            "on_success": bool(record[left_key]),
            "off_success": bool(record[right_key]),
        }
        for record in records
    ]
    result = _paired_metrics(paired)
    result["task_cluster_bootstrap_95ci_delta_pp"] = _cluster_bootstrap_ci(
        paired,
        samples=bootstrap_samples,
        seed=bootstrap_seed,
    )
    return result


def compare_sweep(
    *,
    off_dir: Path,
    candidates: Sequence[Candidate],
    default_label: str,
    expected_task_file: Path,
    expected_trials: int,
    expected_trial_start: int,
    bootstrap_samples: int = 10_000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    if expected_trials <= 0:
        raise ValueError("expected_trials must be positive")
    if expected_trial_start < 0:
        raise ValueError("expected_trial_start must be non-negative")
    if len(candidates) < 2:
        raise ValueError("A threshold sweep requires at least two candidates")
    labels = [candidate.label for candidate in candidates]
    if any(not label or label == "off" for label in labels):
        raise ValueError("Candidate labels must be non-empty and cannot be 'off'")
    if len(set(labels)) != len(labels):
        raise ValueError(f"Duplicate candidate labels: {labels}")
    if default_label not in labels:
        raise ValueError(f"Default label {default_label!r} is not a candidate")
    for candidate in candidates:
        if not 0.0 <= candidate.low < candidate.high <= 1.0:
            raise ValueError(
                f"Invalid thresholds for {candidate.label}: "
                f"{candidate.low}, {candidate.high}"
            )

    model_validation = _validate_models(off_dir, candidates)
    roots = {"off": off_dir, **{item.label: item.root for item in candidates}}
    checkpoints = {label: _load_summary_checkpoint(root) for label, root in roots.items()}
    if len(set(checkpoints.values())) != 1:
        raise ValueError(f"Sweep runs use different checkpoints: {checkpoints}")

    expected_tasks = _load_expected_tasks(expected_task_file)
    expected_set = set(expected_tasks)
    results = {label: _load_results(root) for label, root in roots.items()}
    for label, values in results.items():
        if set(values) != expected_set:
            missing = sorted(expected_set - set(values))
            extra = sorted(set(values) - expected_set)
            raise ValueError(f"mode={label} task mismatch: missing={missing}, extra={extra}")

    records: list[dict[str, Any]] = []
    diagnostics: dict[str, list[dict[str, Any]]] = {label: [] for label in labels}
    for task in expected_tasks:
        task_results = {label: values[task] for label, values in results.items()}
        descriptions = {str(value.get("task_description")) for value in task_results.values()}
        seeds = {value.get("evaluation_seed") for value in task_results.values()}
        if len(descriptions) != 1:
            raise ValueError(f"Task descriptions differ for {_task_label(task)}")
        if len(seeds) != 1:
            raise ValueError(f"Evaluation seeds differ for {_task_label(task)}")

        trial_ids_by_mode: dict[str, list[int]] = {}
        fingerprints_by_mode: dict[str, list[str]] = {}
        vectors: dict[str, list[bool]] = {}
        episode_diagnostics: dict[str, list[dict[str, Any]]] = {}
        for label, result in task_results.items():
            if int(result.get("total_episodes", -1)) != expected_trials:
                raise ValueError(
                    f"Unexpected trial count in {result['_result_path']}: "
                    f"{result.get('total_episodes')} != {expected_trials}"
                )
            trial_ids = _result_trial_ids(
                result,
                trials=expected_trials,
                trial_start=expected_trial_start,
            )
            fingerprints = result.get("initial_state_fingerprints")
            if not isinstance(fingerprints, list) or len(fingerprints) != expected_trials:
                raise ValueError(f"Wrong fingerprint count for {_task_label(task)} mode={label}")
            trial_ids_by_mode[label] = trial_ids
            fingerprints_by_mode[label] = [str(value) for value in fingerprints]
            vectors[label] = _read_success_vector(result, trial_ids)
            if label == "off":
                if "target3d_diagnostics" in result or "episode_target3d_diagnostics" in result:
                    raise ValueError(f"Target3D-off emitted diagnostics for {_task_label(task)}")
                continue
            values = result.get("episode_target3d_diagnostics")
            if not isinstance(values, list) or len(values) != expected_trials:
                raise ValueError(
                    f"Target3D diagnostics missing for {_task_label(task)} mode={label}"
                )
            episode_diagnostics[label] = values
            diagnostics[label].extend(values)

        if len({tuple(value) for value in trial_ids_by_mode.values()}) != 1:
            raise ValueError(f"Trial ids differ for {_task_label(task)}")
        if len({tuple(value) for value in fingerprints_by_mode.values()}) != 1:
            raise ValueError(f"Initial states differ for {_task_label(task)}")

        shared_trials = trial_ids_by_mode["off"]
        shared_fingerprints = fingerprints_by_mode["off"]
        for local_index, trial_id in enumerate(shared_trials):
            record: dict[str, Any] = {
                "task_suite": task[0],
                "task_id": task[1],
                "trial": trial_id,
                "initial_state_fingerprint": shared_fingerprints[local_index],
                "off_success": vectors["off"][local_index],
            }
            for label in labels:
                record[f"{label}_success"] = vectors[label][local_index]
                record[f"{label}_diagnostics"] = episode_diagnostics[label][local_index]
            records.append(record)

    candidate_reports: dict[str, Any] = {}
    suites = sorted({task[0] for task in expected_tasks})
    for candidate in candidates:
        metrics = _pair_metrics(
            records,
            left_key=f"{candidate.label}_success",
            right_key="off_success",
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed,
        )
        candidate_reports[candidate.label] = {
            "thresholds": {"low": candidate.low, "high": candidate.high},
            "vs_off": metrics,
            "runtime": _aggregate_latency(results[candidate.label].values()),
            "diagnostics": _aggregate_episode_diagnostics(diagnostics[candidate.label]),
            "per_suite_vs_off": {
                suite: _pair_metrics(
                    [record for record in records if record["task_suite"] == suite],
                    left_key=f"{candidate.label}_success",
                    right_key="off_success",
                    bootstrap_samples=bootstrap_samples,
                    bootstrap_seed=bootstrap_seed,
                )
                for suite in suites
            },
        }

    pairwise_vs_default = {
        candidate.label: _pair_metrics(
            records,
            left_key=f"{candidate.label}_success",
            right_key=f"{default_label}_success",
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed,
        )
        for candidate in candidates
        if candidate.label != default_label
    }
    off_successes = sum(bool(record["off_success"]) for record in records)
    return {
        "status": "PASS",
        "protocol": {
            "checkpoint": checkpoints["off"],
            "task_file": str(expected_task_file.resolve()),
            "tasks": len(expected_tasks),
            "trials_per_task": expected_trials,
            "trial_start": expected_trial_start,
            "trial_ids": list(range(expected_trial_start, expected_trial_start + expected_trials)),
            "episodes_per_mode": len(records),
            "modes": 1 + len(candidates),
            "initial_state_fingerprints_match": True,
            "evaluation_seeds_match": True,
            "default_label": default_label,
            **model_validation,
        },
        "off": {
            "successes": off_successes,
            "success_rate": off_successes / len(records),
            "runtime": _aggregate_latency(results["off"].values()),
        },
        "candidates": candidate_reports,
        "pairwise_vs_default": pairwise_vs_default,
        "trials": records,
    }


def _percentage(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def render_markdown(report: Mapping[str, Any]) -> str:
    protocol = report["protocol"]
    default_label = str(protocol["default_label"])
    lines = [
        "# Target3D-v5 reliability-threshold validation sweep",
        "",
        "Protocol validation: **PASS**. All modes use the same checkpoint, tasks, "
        "absolute trial ids, evaluation seed, and initial-state fingerprints. "
        "Only the registered Target3D/reliability switches and low/high thresholds differ.",
        "",
        f"- Checkpoint: `{protocol['checkpoint']}`",
        f"- Tasks × trials: {protocol['tasks']} × {protocol['trials_per_task']} "
        f"= {protocol['episodes_per_mode']} episodes/mode",
        f"- Absolute trials: `{protocol['trial_ids']}`",
        f"- Default candidate: `{default_label}`",
        "",
        "## Success and route behavior",
        "",
        "| Candidate | Low/high | Success | Delta vs off | Candidate only | Off only | "
        "Mean gain | Suppressed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, values in report["candidates"].items():
        metrics = values["vs_off"]
        diagnostics = values["diagnostics"]
        gain = diagnostics.get("target_reliability_gain_mean_replan_weighted_mean")
        suppressed = diagnostics.get(
            "target_reliability_suppressed_fraction_replan_weighted_mean"
        )
        thresholds = values["thresholds"]
        gain_text = "n/a" if gain is None else f"{float(gain):.3f}"
        suppressed_text = "n/a" if suppressed is None else _percentage(float(suppressed))
        lines.append(
            f"| {label} | {thresholds['low']:.2f}/{thresholds['high']:.2f} | "
            f"{metrics['on_successes']}/{metrics['paired_trials']} "
            f"({_percentage(metrics['on_success_rate'])}) | "
            f"{metrics['delta_percentage_points']:+.1f} pp | "
            f"{metrics['on_only_success']} | {metrics['off_only_success']} | "
            f"{gain_text} | {suppressed_text} |"
        )
    lines.extend(
        [
            "",
            f"Target3D off: {report['off']['successes']}/{protocol['episodes_per_mode']} "
            f"({_percentage(report['off']['success_rate'])}).",
            "",
            "## Paired comparisons against the default route",
            "",
            "| Candidate | Delta | Candidate only | Default only | McNemar p | 95% task CI |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for label, metrics in report["pairwise_vs_default"].items():
        low, high = metrics["task_cluster_bootstrap_95ci_delta_pp"]
        lines.append(
            f"| {label} | {metrics['delta_percentage_points']:+.1f} pp | "
            f"{metrics['on_only_success']} | {metrics['off_only_success']} | "
            f"{metrics['mcnemar_exact_p']:.4g} | [{low:+.1f}, {high:+.1f}] pp |"
        )
    lines.extend(
        [
            "",
            "This is a validation sweep on already-inspected trials. It may select a "
            "routing region, but it is not a final held-out success-rate claim.",
            "",
        ]
    )
    return "\n".join(lines)


def _parse_candidate(raw: str) -> Candidate:
    fields = raw.split(":", 3)
    if len(fields) != 4:
        raise argparse.ArgumentTypeError(
            "candidate must be LABEL:LOW:HIGH:RESULT_DIR"
        )
    label, low, high, root = fields
    try:
        return Candidate(label=label, low=float(low), high=float(high), root=Path(root))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--off-dir", type=Path, required=True)
    parser.add_argument("--candidate", action="append", type=_parse_candidate, required=True)
    parser.add_argument("--default-label", required=True)
    parser.add_argument("--expected-task-file", type=Path, required=True)
    parser.add_argument("--expected-trials", type=int, required=True)
    parser.add_argument("--expected-trial-start", type=int, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report = compare_sweep(
        off_dir=args.off_dir.resolve(),
        candidates=[
            Candidate(item.label, item.low, item.high, item.root.resolve())
            for item in args.candidate
        ],
        default_label=args.default_label,
        expected_task_file=args.expected_task_file.resolve(),
        expected_trials=args.expected_trials,
        expected_trial_start=args.expected_trial_start,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    args.output_md.write_text(render_markdown(report), encoding="utf-8")
    print(render_markdown(report))
    print(f"JSON: {args.output_json}")
    print(f"Markdown: {args.output_md}")


if __name__ == "__main__":
    main()
