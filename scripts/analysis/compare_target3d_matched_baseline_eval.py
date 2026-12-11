#!/usr/bin/env python3
"""Strict paired comparison of independently trained V5 and ImageWAM baseline."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Mapping

from compare_target3d_paired_eval import (
    _aggregate_episode_diagnostics,
    _aggregate_latency,
    _cluster_bootstrap_ci,
    _load_expected_tasks,
    _load_json,
    _load_results,
    _load_summary_checkpoint,
    _load_yaml,
    _paired_metrics,
    _read_success_vector,
    _result_trial_ids,
    _task_label,
)


def _base_model(config: Mapping[str, Any]) -> dict[str, Any]:
    value = copy.deepcopy(dict(config))
    value.pop("target_module", None)
    return value


def _validate_independent_models(method_dir: Path, baseline_dir: Path) -> dict[str, Any]:
    method = _load_yaml(method_dir / "model_overrides.yaml")
    baseline = _load_yaml(baseline_dir / "model_overrides.yaml")
    target = method.get("target_module")
    if not isinstance(target, Mapping) or not bool(target.get("enabled", False)):
        raise ValueError("Method model is not Target3D-enabled")
    if not bool(target.get("target_reliability_gate_enabled", False)):
        raise ValueError("Method model is not using reliability routing")
    baseline_target = baseline.get("target_module")
    if isinstance(baseline_target, Mapping) and bool(baseline_target.get("enabled", False)):
        raise ValueError("Matched baseline unexpectedly enables Target3D")
    if _base_model(method) != _base_model(baseline):
        raise ValueError("Resolved base model configurations differ outside target_module")
    return {
        "method_target3d_enabled": True,
        "method_reliability_routed": True,
        "baseline_target3d_enabled": False,
        "base_model_configs_match": True,
    }


def compare(args: argparse.Namespace) -> dict[str, Any]:
    expected_tasks = _load_expected_tasks(args.expected_task_file.resolve())
    expected_set = set(expected_tasks)
    method_dir = args.method_dir.resolve()
    baseline_dir = args.baseline_dir.resolve()
    method_results = _load_results(method_dir)
    baseline_results = _load_results(baseline_dir)
    for label, results in (("method", method_results), ("baseline", baseline_results)):
        if set(results) != expected_set:
            missing = sorted(expected_set - set(results))
            extra = sorted(set(results) - expected_set)
            raise ValueError(f"{label} task mismatch: missing={missing}, extra={extra}")
    model_validation = _validate_independent_models(method_dir, baseline_dir)
    method_checkpoint = _load_summary_checkpoint(method_dir)
    baseline_checkpoint = _load_summary_checkpoint(baseline_dir)
    if method_checkpoint == baseline_checkpoint:
        raise ValueError("Strict baseline comparison unexpectedly uses the same checkpoint")

    records = []
    method_diagnostics = []
    for key in expected_tasks:
        method = method_results[key]
        baseline = baseline_results[key]
        for result in (method, baseline):
            if int(result.get("total_episodes", -1)) != args.expected_trials:
                raise ValueError(f"Unexpected trial count: {result['_result_path']}")
        if method.get("task_description") != baseline.get("task_description"):
            raise ValueError(f"Task descriptions differ for {_task_label(key)}")
        if method.get("evaluation_seed") != baseline.get("evaluation_seed"):
            raise ValueError(f"Evaluation seeds differ for {_task_label(key)}")
        method_ids = _result_trial_ids(
            method, trials=args.expected_trials, trial_start=args.expected_trial_start
        )
        baseline_ids = _result_trial_ids(
            baseline, trials=args.expected_trials, trial_start=args.expected_trial_start
        )
        if method_ids != baseline_ids:
            raise ValueError(f"Trial ids differ for {_task_label(key)}")
        method_fingerprints = method.get("initial_state_fingerprints")
        baseline_fingerprints = baseline.get("initial_state_fingerprints")
        if method_fingerprints != baseline_fingerprints:
            raise ValueError(f"Initial states differ for {_task_label(key)}")
        if not isinstance(method_fingerprints, list) or len(method_fingerprints) != args.expected_trials:
            raise ValueError(f"Missing fingerprints for {_task_label(key)}")
        method_vector = _read_success_vector(method, method_ids)
        baseline_vector = _read_success_vector(baseline, baseline_ids)
        diagnostics = method.get("episode_target3d_diagnostics")
        if not isinstance(diagnostics, list) or len(diagnostics) != args.expected_trials:
            raise ValueError(f"Missing Target3D diagnostics for {_task_label(key)}")
        for local_index, trial in enumerate(method_ids):
            method_diagnostics.append(diagnostics[local_index])
            records.append(
                {
                    "task_suite": key[0],
                    "task_id": key[1],
                    "trial": trial,
                    "initial_state_fingerprint": method_fingerprints[local_index],
                    "on_success": method_vector[local_index],
                    "off_success": baseline_vector[local_index],
                    "target3d_diagnostics": diagnostics[local_index],
                }
            )

    overall = _paired_metrics(records)
    overall["task_cluster_bootstrap_95ci_delta_pp"] = _cluster_bootstrap_ci(
        records, samples=args.bootstrap_samples, seed=args.bootstrap_seed
    )
    per_suite = {
        suite: _paired_metrics(
            [record for record in records if record["task_suite"] == suite]
        )
        for suite in sorted({key[0] for key in expected_tasks})
    }
    return {
        "status": "PASS",
        "protocol": {
            "method_checkpoint": method_checkpoint,
            "baseline_checkpoint": baseline_checkpoint,
            "task_file": str(args.expected_task_file.resolve()),
            "tasks": len(expected_tasks),
            "trials_per_task": args.expected_trials,
            "trial_start": args.expected_trial_start,
            "trial_ids": list(
                range(args.expected_trial_start, args.expected_trial_start + args.expected_trials)
            ),
            "paired_trials": len(records),
            "initial_state_fingerprints_match": True,
            "evaluation_seeds_match": True,
            **model_validation,
        },
        "overall": overall,
        "per_suite": per_suite,
        "runtime": {
            "method": _aggregate_latency(method_results.values()),
            "baseline": _aggregate_latency(baseline_results.values()),
        },
        "target3d_diagnostics": _aggregate_episode_diagnostics(method_diagnostics),
        "trials": records,
    }


def _pct(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def render_markdown(report: Mapping[str, Any]) -> str:
    overall = report["overall"]
    protocol = report["protocol"]
    ci = overall["task_cluster_bootstrap_95ci_delta_pp"]
    lines = [
        "# Target3D V5 vs strict matched ImageWAM baseline",
        "",
        "Protocol validation: **PASS**. Models use independent checkpoints but "
        "the same base architecture, task/trial set, seed, and initial states.",
        "",
        f"- Tasks × trials: {protocol['tasks']} × {protocol['trials_per_task']} = {protocol['paired_trials']}",
        f"- V5 checkpoint: `{protocol['method_checkpoint']}`",
        f"- Baseline checkpoint: `{protocol['baseline_checkpoint']}`",
        "",
        "| Scope | Episodes | V5 routed | Matched baseline | Delta | V5 only | Baseline only |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Overall | {overall['paired_trials']} | {_pct(overall['on_success_rate'])} | "
        f"{_pct(overall['off_success_rate'])} | {overall['delta_percentage_points']:+.2f} pp | "
        f"{overall['on_only_success']} | {overall['off_only_success']} |",
    ]
    for suite, values in report["per_suite"].items():
        lines.append(
            f"| {suite} | {values['paired_trials']} | {_pct(values['on_success_rate'])} | "
            f"{_pct(values['off_success_rate'])} | {values['delta_percentage_points']:+.2f} pp | "
            f"{values['on_only_success']} | {values['off_only_success']} |"
        )
    lines.extend(
        [
            "",
            f"Task-cluster bootstrap 95% CI: [{ci[0]:+.2f}, {ci[1]:+.2f}] pp; "
            f"exact paired McNemar p={overall['mcnemar_exact_p']:.4g}.",
            "",
        ]
    )
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--expected-task-file", type=Path, required=True)
    parser.add_argument("--expected-trials", type=int, required=True)
    parser.add_argument("--expected-trial-start", type=int, default=0)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report = compare(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    args.output_md.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report["overall"], indent=2))
    print(f"JSON: {args.output_json.resolve()}")
    print(f"Markdown: {args.output_md.resolve()}")


if __name__ == "__main__":
    main()
