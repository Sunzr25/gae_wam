#!/usr/bin/env python3
"""Validate and summarize a paired LIBERO Target3D on/off evaluation."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import yaml


TaskKey = tuple[str, int]


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return value


def _task_label(key: TaskKey) -> str:
    return f"{key[0]},{key[1]}"


def _load_expected_tasks(path: Path) -> list[TaskKey]:
    tasks: list[TaskKey] = []
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 2:
            raise ValueError(f"Malformed task line {path}:{line_number}: {raw_line!r}")
        tasks.append((fields[0], int(fields[1])))
    if not tasks:
        raise ValueError(f"Expected task file is empty: {path}")
    if len(set(tasks)) != len(tasks):
        raise ValueError(f"Expected task file contains duplicates: {path}")
    return tasks


def _load_results(root: Path) -> dict[TaskKey, dict[str, Any]]:
    if not root.is_dir():
        raise FileNotFoundError(f"Evaluation directory does not exist: {root}")
    results: dict[TaskKey, dict[str, Any]] = {}
    for path in sorted(root.glob("*/*_results.json")):
        result = _load_json(path)
        key = (str(result["task_suite"]), int(result["task_id"]))
        if key in results:
            raise ValueError(
                f"Duplicate task result {_task_label(key)}: "
                f"{results[key]['_result_path']} and {path}"
            )
        result["_result_path"] = str(path)
        results[key] = result
    if not results:
        raise ValueError(f"No */*_results.json files found under {root}")
    return results


def _target_enabled(model_config: Mapping[str, Any]) -> bool:
    target = model_config.get("target_module")
    if not isinstance(target, Mapping) or "enabled" not in target:
        raise ValueError("model_overrides.yaml is missing model.target_module.enabled")
    return bool(target["enabled"])


def _model_without_pair_switch(model_config: Mapping[str, Any]) -> dict[str, Any]:
    normalized = copy.deepcopy(dict(model_config))
    target = normalized.get("target_module")
    if not isinstance(target, dict):
        raise ValueError("model_overrides.yaml is missing model.target_module")
    target["enabled"] = "__PAIRED_SWITCH__"
    return normalized


def _validate_model_pair(on_dir: Path, off_dir: Path) -> dict[str, Any]:
    on_path = on_dir / "model_overrides.yaml"
    off_path = off_dir / "model_overrides.yaml"
    on_model = _load_yaml(on_path)
    off_model = _load_yaml(off_path)
    if not _target_enabled(on_model):
        raise ValueError(f"Target3D-on run is not enabled: {on_path}")
    if _target_enabled(off_model):
        raise ValueError(f"Target3D-off run is not disabled: {off_path}")
    if _model_without_pair_switch(on_model) != _model_without_pair_switch(off_model):
        raise ValueError(
            "Resolved model configurations differ by more than "
            "model.target_module.enabled"
        )
    return {
        "on_target3d_enabled": True,
        "off_target3d_enabled": False,
        "only_model_difference": "model.target_module.enabled",
    }


def _result_trial_ids(
    result: Mapping[str, Any],
    *,
    trials: int,
    trial_start: int,
) -> list[int]:
    raw_ids = result.get("trial_ids")
    if raw_ids is None:
        stored_start = int(result.get("trial_start", 0))
        ids = list(range(stored_start, stored_start + trials))
    else:
        if not isinstance(raw_ids, list):
            raise ValueError(f"trial_ids must be a list in {result['_result_path']}")
        ids = [int(index) for index in raw_ids]
    expected = list(range(trial_start, trial_start + trials))
    if ids != expected:
        raise ValueError(
            f"Unexpected trial ids in {result['_result_path']}: {ids} != {expected}"
        )
    return ids


def _read_success_vector(
    result: Mapping[str, Any], trial_ids: Sequence[int]
) -> list[bool]:
    success_indices = {int(index) for index in result.get("success_episodes", [])}
    failure_indices = {int(index) for index in result.get("failure_episodes", [])}
    expected = set(trial_ids)
    if success_indices & failure_indices:
        raise ValueError(f"Overlapping success/failure indices in {result['_result_path']}")
    if success_indices | failure_indices != expected:
        raise ValueError(
            f"Episode indices do not partition trial_ids={list(trial_ids)} in "
            f"{result['_result_path']}"
        )
    if int(result.get("successes", -1)) != len(success_indices):
        raise ValueError(f"successes count is inconsistent in {result['_result_path']}")
    return [index in success_indices for index in trial_ids]


def _exact_mcnemar_p(on_only: int, off_only: int) -> float:
    discordant = on_only + off_only
    if discordant == 0:
        return 1.0
    tail_numerator = sum(
        math.comb(discordant, index)
        for index in range(min(on_only, off_only) + 1)
    )


    tail = tail_numerator / (1 << discordant)
    return float(min(1.0, 2.0 * tail))


def _paired_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        raise ValueError("Cannot compute paired metrics for zero trials")
    on_successes = sum(bool(record["on_success"]) for record in records)
    off_successes = sum(bool(record["off_success"]) for record in records)
    both_success = sum(
        bool(record["on_success"]) and bool(record["off_success"])
        for record in records
    )
    on_only = sum(
        bool(record["on_success"]) and not bool(record["off_success"])
        for record in records
    )
    off_only = sum(
        not bool(record["on_success"]) and bool(record["off_success"])
        for record in records
    )
    both_fail = total - both_success - on_only - off_only
    return {
        "paired_trials": total,
        "on_successes": on_successes,
        "off_successes": off_successes,
        "on_success_rate": on_successes / total,
        "off_success_rate": off_successes / total,
        "delta_success_rate": (on_successes - off_successes) / total,
        "delta_percentage_points": 100.0 * (on_successes - off_successes) / total,
        "both_success": both_success,
        "on_only_success": on_only,
        "off_only_success": off_only,
        "both_fail": both_fail,
        "discordant_trials": on_only + off_only,
        "mcnemar_exact_p": _exact_mcnemar_p(on_only, off_only),
    }


def _cluster_bootstrap_ci(
    records: Sequence[Mapping[str, Any]],
    *,
    samples: int,
    seed: int,
) -> list[float]:
    by_task: dict[TaskKey, list[Mapping[str, Any]]] = {}
    for record in records:
        key = (str(record["task_suite"]), int(record["task_id"]))
        by_task.setdefault(key, []).append(record)
    task_keys = sorted(by_task)
    rng = np.random.default_rng(seed)
    deltas = np.empty(samples, dtype=np.float64)
    for sample_index in range(samples):
        sampled_indices = rng.integers(0, len(task_keys), size=len(task_keys))
        on_count = 0
        off_count = 0
        trial_count = 0
        for task_index in sampled_indices:
            for record in by_task[task_keys[int(task_index)]]:
                on_count += int(bool(record["on_success"]))
                off_count += int(bool(record["off_success"]))
                trial_count += 1
        deltas[sample_index] = 100.0 * (on_count - off_count) / trial_count
    low, high = np.percentile(deltas, [2.5, 97.5])
    return [float(low), float(high)]


def _aggregate_episode_diagnostics(
    records: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    records = list(records)
    replans = sum(int(record.get("replans", 0)) for record in records)
    metric_sums: dict[str, float] = {}
    metric_weights: dict[str, int] = {}
    for record in records:
        weight = int(record.get("replans", 0))
        for key, value in record.items():
            if key == "replans" or not isinstance(value, Mapping) or "mean" not in value:
                continue
            metric_sums[key] = metric_sums.get(key, 0.0) + float(value["mean"]) * weight
            metric_weights[key] = metric_weights.get(key, 0) + weight
    result: dict[str, Any] = {"episodes": len(records), "replans": replans}
    for key in sorted(metric_sums):
        weight = metric_weights[key]
        if weight > 0:
            result[f"{key}_replan_weighted_mean"] = metric_sums[key] / weight
    return result


def _aggregate_latency(results: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    summaries = [result.get("replan_latency", {}) for result in results]
    measured = sum(int(summary.get("measured", 0)) for summary in summaries)
    weighted_mean = sum(
        float(summary.get("mean_ms", 0.0)) * int(summary.get("measured", 0))
        for summary in summaries
    )
    return {
        "tasks": len(summaries),
        "total_seen": sum(int(summary.get("total_seen", 0)) for summary in summaries),
        "measured": measured,
        "replan_weighted_mean_ms": None if measured == 0 else weighted_mean / measured,
    }


def _load_summary_checkpoint(root: Path) -> str:
    summary = _load_json(root / "summary.json")
    checkpoint = summary.get("ckpt")
    if not checkpoint:
        raise ValueError(f"summary.json has no checkpoint path: {root}")
    return str(Path(str(checkpoint)).resolve())


def compare_pair(
    *,
    on_dir: Path,
    off_dir: Path,
    expected_task_file: Path,
    expected_trials: int,
    expected_trial_start: int = 0,
    bootstrap_samples: int = 10_000,
    bootstrap_seed: int = 42,
    method_label: str = "Target3D-v2",
    report_title: str | None = None,
) -> dict[str, Any]:
    if expected_trials <= 0:
        raise ValueError("expected_trials must be positive")
    if expected_trial_start < 0:
        raise ValueError("expected_trial_start must be non-negative")
    method_label = str(method_label).strip()
    if not method_label:
        raise ValueError("method_label must be non-empty")
    if report_title is None:
        report_title = f"{method_label} paired LIBERO evaluation"
    report_title = str(report_title).strip()
    if not report_title:
        raise ValueError("report_title must be non-empty")
    expected_tasks = _load_expected_tasks(expected_task_file)
    expected_set = set(expected_tasks)
    on_results = _load_results(on_dir)
    off_results = _load_results(off_dir)
    if set(on_results) != expected_set:
        missing = sorted(expected_set - set(on_results))
        extra = sorted(set(on_results) - expected_set)
        raise ValueError(f"Target3D-on task mismatch: missing={missing}, extra={extra}")
    if set(off_results) != expected_set:
        missing = sorted(expected_set - set(off_results))
        extra = sorted(set(off_results) - expected_set)
        raise ValueError(f"Target3D-off task mismatch: missing={missing}, extra={extra}")

    model_validation = _validate_model_pair(on_dir, off_dir)
    on_checkpoint = _load_summary_checkpoint(on_dir)
    off_checkpoint = _load_summary_checkpoint(off_dir)
    if on_checkpoint != off_checkpoint:
        raise ValueError(
            f"Paired runs use different checkpoints: {on_checkpoint} != {off_checkpoint}"
        )

    trial_records: list[dict[str, Any]] = []
    on_episode_diagnostics: list[dict[str, Any]] = []
    for key in expected_tasks:
        on_result = on_results[key]
        off_result = off_results[key]
        for result in (on_result, off_result):
            if int(result.get("total_episodes", -1)) != expected_trials:
                raise ValueError(
                    f"Unexpected trial count in {result['_result_path']}: "
                    f"{result.get('total_episodes')} != {expected_trials}"
                )
        if on_result.get("task_description") != off_result.get("task_description"):
            raise ValueError(f"Task descriptions differ for {_task_label(key)}")
        if on_result.get("evaluation_seed") != off_result.get("evaluation_seed"):
            raise ValueError(f"Evaluation seeds differ for {_task_label(key)}")

        on_fingerprints = on_result.get("initial_state_fingerprints")
        off_fingerprints = off_result.get("initial_state_fingerprints")
        if not isinstance(on_fingerprints, list) or not isinstance(off_fingerprints, list):
            raise ValueError(
                f"Missing initial-state fingerprints for {_task_label(key)}; "
                "rerun with the paired evaluator"
            )
        if len(on_fingerprints) != expected_trials or len(off_fingerprints) != expected_trials:
            raise ValueError(f"Wrong fingerprint count for {_task_label(key)}")
        if on_fingerprints != off_fingerprints:
            raise ValueError(f"Initial states differ for {_task_label(key)}")

        on_trial_ids = _result_trial_ids(
            on_result,
            trials=expected_trials,
            trial_start=expected_trial_start,
        )
        off_trial_ids = _result_trial_ids(
            off_result,
            trials=expected_trials,
            trial_start=expected_trial_start,
        )
        if on_trial_ids != off_trial_ids:
            raise ValueError(f"Trial ids differ for {_task_label(key)}")
        on_vector = _read_success_vector(on_result, on_trial_ids)
        off_vector = _read_success_vector(off_result, off_trial_ids)
        per_episode_diagnostics = on_result.get("episode_target3d_diagnostics")
        if not isinstance(per_episode_diagnostics, list) or len(per_episode_diagnostics) != expected_trials:
            raise ValueError(
                f"Target3D-on episode diagnostics are missing for {_task_label(key)}"
            )
        if "target3d_diagnostics" in off_result or "episode_target3d_diagnostics" in off_result:
            raise ValueError(
                f"Target3D-off unexpectedly emitted Target3D diagnostics for {_task_label(key)}"
            )

        for local_trial_index, trial_index in enumerate(on_trial_ids):
            diagnostics = per_episode_diagnostics[local_trial_index]
            on_episode_diagnostics.append(diagnostics)
            trial_records.append(
                {
                    "task_suite": key[0],
                    "task_id": key[1],
                    "trial": trial_index,
                    "initial_state_fingerprint": on_fingerprints[local_trial_index],
                    "on_success": on_vector[local_trial_index],
                    "off_success": off_vector[local_trial_index],
                    "target3d_on_diagnostics": diagnostics,
                }
            )

    overall = _paired_metrics(trial_records)
    overall["task_cluster_bootstrap_95ci_delta_pp"] = _cluster_bootstrap_ci(
        trial_records,
        samples=bootstrap_samples,
        seed=bootstrap_seed,
    )
    per_suite = {
        suite: _paired_metrics(
            [record for record in trial_records if record["task_suite"] == suite]
        )
        for suite in sorted({key[0] for key in expected_tasks})
    }

    diagnostic_groups = {
        "all": on_episode_diagnostics,
        "on_success": [
            record["target3d_on_diagnostics"]
            for record in trial_records
            if record["on_success"]
        ],
        "on_failure": [
            record["target3d_on_diagnostics"]
            for record in trial_records
            if not record["on_success"]
        ],
        "on_only_success": [
            record["target3d_on_diagnostics"]
            for record in trial_records
            if record["on_success"] and not record["off_success"]
        ],
        "off_only_success": [
            record["target3d_on_diagnostics"]
            for record in trial_records
            if not record["on_success"] and record["off_success"]
        ],
    }

    return {
        "status": "PASS",
        "presentation": {
            "method_label": method_label,
            "title": report_title,
        },
        "protocol": {
            "checkpoint": on_checkpoint,
            "task_file": str(expected_task_file.resolve()),
            "tasks": len(expected_tasks),
            "trials_per_task": expected_trials,
            "trial_start": expected_trial_start,
            "trial_ids": list(
                range(expected_trial_start, expected_trial_start + expected_trials)
            ),
            "paired_trials": len(trial_records),
            "initial_state_fingerprints_match": True,
            "evaluation_seeds_match": True,
            **model_validation,
        },
        "overall": overall,
        "per_suite": per_suite,
        "runtime": {
            "on_total_task_seconds": sum(float(value.get("duration", 0.0)) for value in on_results.values()),
            "off_total_task_seconds": sum(float(value.get("duration", 0.0)) for value in off_results.values()),
            "on_replan_latency": _aggregate_latency(on_results.values()),
            "off_replan_latency": _aggregate_latency(off_results.values()),
        },
        "target3d_on_diagnostics": {
            name: _aggregate_episode_diagnostics(records)
            for name, records in diagnostic_groups.items()
        },
        "trials": trial_records,
    }


def _percentage(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def render_markdown(report: Mapping[str, Any]) -> str:
    protocol = report["protocol"]
    overall = report["overall"]
    presentation = report.get("presentation", {})
    method_label = str(presentation.get("method_label", "Target3D-v2"))
    title = str(
        presentation.get("title", f"{method_label} paired LIBERO evaluation")
    )
    ci_low, ci_high = overall["task_cluster_bootstrap_95ci_delta_pp"]
    lines = [
        f"# {title}",
        "",
        "Protocol validation: **PASS**. The same checkpoint, task/trial set, "
        "evaluation seed, and initial-state fingerprints were used. The only "
        "resolved model change was `model.target_module.enabled`.",
        "",
        f"- Checkpoint: `{protocol['checkpoint']}`",
        f"- Tasks × trials: {protocol['tasks']} × {protocol['trials_per_task']} "
        f"= {protocol['paired_trials']} paired episodes",
        "",
        "## Success",
        "",
        f"| Scope | Trials | {method_label} on | {method_label} off | Delta | On only | Off only |",
        "|---|---:|---:|---:|---:|---:|---:|",
        (
            f"| Overall | {overall['paired_trials']} | "
            f"{_percentage(overall['on_success_rate'])} | "
            f"{_percentage(overall['off_success_rate'])} | "
            f"{overall['delta_percentage_points']:+.1f} pp | "
            f"{overall['on_only_success']} | {overall['off_only_success']} |"
        ),
    ]
    for suite, metrics in report["per_suite"].items():
        lines.append(
            f"| {suite} | {metrics['paired_trials']} | "
            f"{_percentage(metrics['on_success_rate'])} | "
            f"{_percentage(metrics['off_success_rate'])} | "
            f"{metrics['delta_percentage_points']:+.1f} pp | "
            f"{metrics['on_only_success']} | {metrics['off_only_success']} |"
        )
    lines.extend(
        [
            "",
            f"Task-cluster bootstrap 95% CI for the overall delta: "
            f"[{ci_low:+.1f}, {ci_high:+.1f}] pp. Exact paired McNemar "
            f"p = {overall['mcnemar_exact_p']:.4g}.",
            "",
            "## Target3D runtime diagnostics",
            "",
        ]
    )
    diagnostics = report["target3d_on_diagnostics"]["all"]
    lines.append(f"- Replans observed: {diagnostics['replans']}")
    preferred = (
        "target_kv_confidence_mean_replan_weighted_mean",
        "triangulation_fallback_fraction_replan_weighted_mean",
        "current_triangulation_valid_fraction_replan_weighted_mean",
        "previous_weight_mean_replan_weighted_mean",
        "temporal_drift_m_mean_replan_weighted_mean",
    )
    for key in preferred:
        if key in diagnostics:
            lines.append(f"- `{key}`: {float(diagnostics[key]):.6f}")
    runtime = report["runtime"]
    lines.extend(
        [
            "",
            "## Runtime",
            "",
            f"- Target3D on summed task time: {runtime['on_total_task_seconds']:.1f} s",
            f"- Target3D off summed task time: {runtime['off_total_task_seconds']:.1f} s",
            "",
            "The on/off result is a causal ablation of this checkpoint. It is "
            "not a separately trained 2D baseline comparison.",
            "",
        ]
    )
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--on-dir", type=Path, required=True)
    parser.add_argument("--off-dir", type=Path, required=True)
    parser.add_argument("--expected-task-file", type=Path, required=True)
    parser.add_argument("--expected-trials", type=int, required=True)
    parser.add_argument("--expected-trial-start", type=int, default=0)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--method-label", default="Target3D-v2")
    parser.add_argument("--report-title")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report = compare_pair(
        on_dir=args.on_dir.resolve(),
        off_dir=args.off_dir.resolve(),
        expected_task_file=args.expected_task_file.resolve(),
        expected_trials=args.expected_trials,
        expected_trial_start=args.expected_trial_start,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        method_label=args.method_label,
        report_title=args.report_title,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    args.output_md.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report["overall"], indent=2))
    print(f"JSON: {args.output_json}")
    print(f"Markdown: {args.output_md}")


if __name__ == "__main__":
    main()
