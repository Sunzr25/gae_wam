#!/usr/bin/env python3
"""Validate and summarize off/v2-on/v2-RG held-out LIBERO evaluation."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analysis.compare_target3d_paired_eval import (
    TaskKey,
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


MODES = ("off", "v2", "rg")


def _target_config(model_config: Mapping[str, Any], path: Path) -> Mapping[str, Any]:
    target = model_config.get("target_module")
    if not isinstance(target, Mapping):
        raise ValueError(f"model_overrides.yaml is missing target_module: {path}")
    return target


def _normalized_triplet_model(model_config: Mapping[str, Any]) -> dict[str, Any]:
    normalized = copy.deepcopy(dict(model_config))
    target = normalized.get("target_module")
    if not isinstance(target, dict):
        raise ValueError("model_overrides.yaml is missing model.target_module")
    target["enabled"] = "__TARGET3D_SWITCH__"
    target["target_reliability_gate_enabled"] = "__RELIABILITY_SWITCH__"
    return normalized


def _validate_model_triplet(mode_dirs: Mapping[str, Path]) -> dict[str, Any]:
    models = {
        mode: _load_yaml(root / "model_overrides.yaml")
        for mode, root in mode_dirs.items()
    }
    targets = {
        mode: _target_config(models[mode], mode_dirs[mode] / "model_overrides.yaml")
        for mode in MODES
    }
    expected_switches = {
        "off": (False, False),
        "v2": (True, False),
        "rg": (True, True),
    }
    for mode, (target_enabled, reliability_enabled) in expected_switches.items():
        actual = (
            bool(targets[mode].get("enabled", False)),
            bool(targets[mode].get("target_reliability_gate_enabled", False)),
        )
        if actual != (target_enabled, reliability_enabled):
            raise ValueError(
                f"Unexpected switches for mode={mode}: {actual} != "
                f"{(target_enabled, reliability_enabled)}"
            )
    normalized = {
        mode: _normalized_triplet_model(models[mode]) for mode in MODES
    }
    if not (normalized["off"] == normalized["v2"] == normalized["rg"]):
        raise ValueError(
            "Resolved model configurations differ by more than "
            "target_module.enabled and target_reliability_gate_enabled"
        )
    return {
        "off_switches": [False, False],
        "v2_switches": [True, False],
        "rg_switches": [True, True],
        "only_model_differences": [
            "model.target_module.enabled",
            "model.target_module.target_reliability_gate_enabled",
        ],
    }


def _pair_metrics(
    records: Sequence[Mapping[str, Any]],
    *,
    left: str,
    right: str,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    paired_records = [
        {
            **record,
            "on_success": bool(record[f"{left}_success"]),
            "off_success": bool(record[f"{right}_success"]),
        }
        for record in records
    ]
    raw = _paired_metrics(paired_records)
    raw["task_cluster_bootstrap_95ci_delta_pp"] = _cluster_bootstrap_ci(
        paired_records,
        samples=bootstrap_samples,
        seed=bootstrap_seed,
    )
    return {
        "left": left,
        "right": right,
        "paired_trials": raw["paired_trials"],
        "left_successes": raw["on_successes"],
        "right_successes": raw["off_successes"],
        "left_success_rate": raw["on_success_rate"],
        "right_success_rate": raw["off_success_rate"],
        "delta_success_rate": raw["delta_success_rate"],
        "delta_percentage_points": raw["delta_percentage_points"],
        "both_success": raw["both_success"],
        "left_only_success": raw["on_only_success"],
        "right_only_success": raw["off_only_success"],
        "both_fail": raw["both_fail"],
        "discordant_trials": raw["discordant_trials"],
        "mcnemar_exact_p": raw["mcnemar_exact_p"],
        "task_cluster_bootstrap_95ci_delta_pp": raw[
            "task_cluster_bootstrap_95ci_delta_pp"
        ],
    }


def compare_triplet(
    *,
    off_dir: Path,
    v2_dir: Path,
    rg_dir: Path,
    expected_task_file: Path,
    expected_trials: int,
    expected_trial_start: int,
    bootstrap_samples: int = 10_000,
    bootstrap_seed: int = 42,
    display_labels: Mapping[str, str] | None = None,
    report_title: str = "Target3D-v2 reliability-gated held-out evaluation",
) -> dict[str, Any]:
    if expected_trials <= 0:
        raise ValueError("expected_trials must be positive")
    if expected_trial_start < 0:
        raise ValueError("expected_trial_start must be non-negative")
    labels = {"off": "off", "v2": "v2", "rg": "rg"}
    if display_labels is not None:
        unknown = set(display_labels) - set(MODES)
        if unknown:
            raise ValueError(f"Unknown display-label modes: {sorted(unknown)}")
        labels.update(
            {
                mode: str(label).strip()
                for mode, label in display_labels.items()
                if str(label).strip()
            }
        )
    if len(set(labels.values())) != len(MODES):
        raise ValueError(f"Display labels must be unique: {labels}")
    if not str(report_title).strip():
        raise ValueError("report_title must be non-empty")
    mode_dirs = {"off": off_dir, "v2": v2_dir, "rg": rg_dir}
    model_validation = _validate_model_triplet(mode_dirs)

    checkpoints = {
        mode: _load_summary_checkpoint(root) for mode, root in mode_dirs.items()
    }
    if len(set(checkpoints.values())) != 1:
        raise ValueError(f"Triplet runs use different checkpoints: {checkpoints}")

    expected_tasks = _load_expected_tasks(expected_task_file)
    expected_set = set(expected_tasks)
    mode_results = {mode: _load_results(root) for mode, root in mode_dirs.items()}
    for mode, results in mode_results.items():
        if set(results) != expected_set:
            missing = sorted(expected_set - set(results))
            extra = sorted(set(results) - expected_set)
            raise ValueError(f"mode={mode} task mismatch: missing={missing}, extra={extra}")

    records: list[dict[str, Any]] = []
    diagnostics: dict[str, list[dict[str, Any]]] = {"v2": [], "rg": []}
    for key in expected_tasks:
        task_results = {mode: mode_results[mode][key] for mode in MODES}
        descriptions = {str(value.get("task_description")) for value in task_results.values()}
        seeds = {value.get("evaluation_seed") for value in task_results.values()}
        if len(descriptions) != 1:
            raise ValueError(f"Task descriptions differ for {_task_label(key)}")
        if len(seeds) != 1:
            raise ValueError(f"Evaluation seeds differ for {_task_label(key)}")

        trial_ids_by_mode: dict[str, list[int]] = {}
        fingerprints_by_mode: dict[str, list[str]] = {}
        vectors: dict[str, list[bool]] = {}
        for mode, result in task_results.items():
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
                raise ValueError(f"Wrong fingerprint count for {_task_label(key)} mode={mode}")
            trial_ids_by_mode[mode] = trial_ids
            fingerprints_by_mode[mode] = [str(value) for value in fingerprints]
            vectors[mode] = _read_success_vector(result, trial_ids)

        if len({tuple(value) for value in trial_ids_by_mode.values()}) != 1:
            raise ValueError(f"Trial ids differ for {_task_label(key)}")
        if len({tuple(value) for value in fingerprints_by_mode.values()}) != 1:
            raise ValueError(f"Initial states differ for {_task_label(key)}")
        if "target3d_diagnostics" in task_results["off"]:
            raise ValueError(f"Target3D-off emitted diagnostics for {_task_label(key)}")

        episode_diagnostics: dict[str, list[dict[str, Any]]] = {}
        for mode in ("v2", "rg"):
            values = task_results[mode].get("episode_target3d_diagnostics")
            if not isinstance(values, list) or len(values) != expected_trials:
                raise ValueError(
                    f"Target3D diagnostics missing for {_task_label(key)} mode={mode}"
                )
            episode_diagnostics[mode] = values
            diagnostics[mode].extend(values)

        shared_trial_ids = trial_ids_by_mode["off"]
        shared_fingerprints = fingerprints_by_mode["off"]
        for local_index, trial_id in enumerate(shared_trial_ids):
            records.append(
                {
                    "task_suite": key[0],
                    "task_id": key[1],
                    "trial": trial_id,
                    "initial_state_fingerprint": shared_fingerprints[local_index],
                    "off_success": vectors["off"][local_index],
                    "v2_success": vectors["v2"][local_index],
                    "rg_success": vectors["rg"][local_index],
                    "v2_diagnostics": episode_diagnostics["v2"][local_index],
                    "rg_diagnostics": episode_diagnostics["rg"][local_index],
                }
            )

    comparisons = {
        "rg_vs_v2": _pair_metrics(
            records,
            left="rg",
            right="v2",
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed,
        ),
        "rg_vs_off": _pair_metrics(
            records,
            left="rg",
            right="off",
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed,
        ),
        "v2_vs_off": _pair_metrics(
            records,
            left="v2",
            right="off",
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed,
        ),
    }
    per_suite = {
        suite: {
            name: _pair_metrics(
                [record for record in records if record["task_suite"] == suite],
                left=metrics["left"],
                right=metrics["right"],
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=bootstrap_seed,
            )
            for name, metrics in comparisons.items()
        }
        for suite in sorted({key[0] for key in expected_tasks})
    }

    return {
        "status": "PASS",
        "presentation": {
            "title": str(report_title).strip(),
            "display_labels": labels,
        },
        "protocol": {
            "checkpoint": checkpoints["off"],
            "task_file": str(expected_task_file.resolve()),
            "tasks": len(expected_tasks),
            "trials_per_task": expected_trials,
            "trial_start": expected_trial_start,
            "trial_ids": list(
                range(expected_trial_start, expected_trial_start + expected_trials)
            ),
            "episodes_per_mode": len(records),
            "total_episodes": len(records) * len(MODES),
            "initial_state_fingerprints_match": True,
            "evaluation_seeds_match": True,
            **model_validation,
        },
        "comparisons": comparisons,
        "per_suite": per_suite,
        "runtime": {
            mode: _aggregate_latency(mode_results[mode].values()) for mode in MODES
        },
        "diagnostics": {
            mode: _aggregate_episode_diagnostics(values)
            for mode, values in diagnostics.items()
        },
        "trials": records,
    }


def _percentage(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def render_markdown(report: Mapping[str, Any]) -> str:
    protocol = report["protocol"]
    presentation = report.get("presentation", {})
    labels = {
        "off": "off",
        "v2": "v2",
        "rg": "rg",
        **dict(presentation.get("display_labels", {})),
    }
    title = str(
        presentation.get(
            "title", "Target3D-v2 reliability-gated held-out evaluation"
        )
    )
    lines = [
        f"# {title}",
        "",
        "Protocol validation: **PASS**. All three modes use the same checkpoint, "
        "tasks, absolute trial ids, evaluation seed, and initial-state fingerprints.",
        "",
        f"- Checkpoint: `{protocol['checkpoint']}`",
        f"- Tasks × trials × modes: {protocol['tasks']} × "
        f"{protocol['trials_per_task']} × 3 = {protocol['total_episodes']} episodes",
        f"- Absolute trials: `{protocol['trial_ids']}`",
        "",
        "## Success comparisons",
        "",
        "| Comparison | Episodes | Left | Right | Delta | Left only | Right only |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for metrics in report["comparisons"].values():
        lines.append(
            f"| {labels[metrics['left']]} vs {labels[metrics['right']]} | "
            f"{metrics['paired_trials']} | "
            f"{_percentage(metrics['left_success_rate'])} | "
            f"{_percentage(metrics['right_success_rate'])} | "
            f"{metrics['delta_percentage_points']:+.1f} pp | "
            f"{metrics['left_only_success']} | {metrics['right_only_success']} |"
        )
    lines.extend(["", "## Reliability diagnostics", ""])
    preferred = (
        "target_reliability_score_mean_replan_weighted_mean",
        "target_reliability_gain_mean_replan_weighted_mean",
        "target_reliability_suppressed_fraction_replan_weighted_mean",
        "target_kv_rms_before_reliability_mean_replan_weighted_mean",
        "target_kv_rms_after_reliability_mean_replan_weighted_mean",
        "target_film_rms_before_reliability_mean_replan_weighted_mean",
        "target_film_rms_after_reliability_mean_replan_weighted_mean",
    )
    for mode in ("v2", "rg"):
        values = report["diagnostics"][mode]
        lines.append(f"### {labels[mode]}")
        lines.append("")
        lines.append(f"- Replans observed: {values['replans']}")
        for key in preferred:
            if key in values:
                lines.append(f"- `{key}`: {float(values[key]):.6f}")
        lines.append("")
    lines.append(
        "This is a pre-registered hard-task mechanism test, not the final LIBERO headline."
    )
    lines.append("")
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--off-dir", type=Path, required=True)
    parser.add_argument("--v2-dir", type=Path, required=True)
    parser.add_argument("--rg-dir", type=Path, required=True)
    parser.add_argument("--expected-task-file", type=Path, required=True)
    parser.add_argument("--expected-trials", type=int, required=True)
    parser.add_argument("--expected-trial-start", type=int, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--off-label", default="off")
    parser.add_argument("--middle-label", default="v2")
    parser.add_argument("--routed-label", default="rg")
    parser.add_argument(
        "--report-title",
        default="Target3D-v2 reliability-gated held-out evaluation",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report = compare_triplet(
        off_dir=args.off_dir.resolve(),
        v2_dir=args.v2_dir.resolve(),
        rg_dir=args.rg_dir.resolve(),
        expected_task_file=args.expected_task_file.resolve(),
        expected_trials=args.expected_trials,
        expected_trial_start=args.expected_trial_start,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        display_labels={
            "off": args.off_label,
            "v2": args.middle_label,
            "rg": args.routed_label,
        },
        report_title=args.report_title,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    args.output_md.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report["comparisons"], indent=2))
    print(f"JSON: {args.output_json}")
    print(f"Markdown: {args.output_md}")


if __name__ == "__main__":
    main()
