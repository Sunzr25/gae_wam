#!/usr/bin/env python3
"""Strict paired ImageWAM versus GeoEffect comparison on LIBERO-Plus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

try:
    from .compare_target3d_paired_eval import (
        _aggregate_latency,
        _load_expected_tasks,
        _load_json,
        _load_results,
        _load_yaml,
        _paired_metrics,
        _read_success_vector,
        _result_trial_ids,
        _task_label,
    )
except ImportError:
    from compare_target3d_paired_eval import (
        _aggregate_latency,
        _load_expected_tasks,
        _load_json,
        _load_results,
        _load_yaml,
        _paired_metrics,
        _read_success_vector,
        _result_trial_ids,
        _task_label,
    )


def _classification(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    output: dict[tuple[str, int], dict[str, Any]] = {}
    for suite, rows in raw.items():
        for row in rows:
            task_id = int(row["id"]) - 1
            key = (str(suite), task_id)
            if key in output:
                raise ValueError(f"duplicate classification identity: {key}")
            output[key] = {
                "name": str(row["name"]),
                "category": str(row["category"]),
                "difficulty": (
                    "unlabelled"
                    if row.get("difficulty_level") is None
                    else str(row["difficulty_level"])
                ),
            }
    return output


def _checkpoint(root: Path) -> str:
    value = _load_json(root / "summary.json").get("ckpt")
    if not value:
        raise ValueError(f"summary.json omits ckpt: {root}")
    return str(Path(str(value)).resolve())


def _validate_inference(method_dir: Path, baseline_dir: Path) -> dict[str, Any]:
    roots = {"method": method_dir, "baseline": baseline_dir}
    models = {arm: _load_yaml(root / "model_overrides.yaml") for arm, root in roots.items()}
    if models["method"] != models["baseline"]:
        raise ValueError("resolved inference model configs differ between arms")
    model = models["method"]
    if bool(model.get("mask_enabled", False)):
        raise ValueError("paired evaluation unexpectedly enables mask policy input")
    effect = model.get("geometric_effect", {})
    if isinstance(effect, Mapping) and bool(effect.get("enabled", False)):
        raise ValueError("GeoEffect training heads must be disabled at inference")
    summaries = {arm: _load_json(root / "summary.json") for arm, root in roots.items()}
    expected_config = "libero_flux2_klein_4b_base_imagewam"
    for arm, summary in summaries.items():
        if summary.get("config") != expected_config:
            raise ValueError(
                f"{arm} inference config={summary.get('config')!r}, expected={expected_config!r}"
            )
    checkpoints = {arm: _checkpoint(root) for arm, root in roots.items()}
    if checkpoints["method"] == checkpoints["baseline"]:
        raise ValueError("method and baseline unexpectedly use the same checkpoint")
    return {
        "plain_imagewam_inference_both_arms": True,
        "mask_policy_input": False,
        "geoeffect_heads_at_inference": False,
        "resolved_model_configs_identical": True,
        "checkpoints": checkpoints,
    }


def _group_metrics(records: list[dict[str, Any]], key: str) -> dict[str, Any]:
    groups: dict[str, dict[str, Any]] = {}
    for value in sorted({str(record[key]) for record in records}):
        subset = [record for record in records if str(record[key]) == value]
        groups[value] = _paired_metrics(subset)
    return groups


def _bootstrap_task_delta(
    records: list[dict[str, Any]], *, samples: int, seed: int
) -> list[float]:
    """Bootstrap the one-rollout-per-task Plus protocol in bounded batches."""
    task_keys = [(str(row["task_suite"]), int(row["task_id"])) for row in records]
    if len(set(task_keys)) != len(task_keys):
        raise ValueError("LIBERO-Plus bootstrap expects exactly one record per task")
    effects = np.asarray(
        [int(bool(row["on_success"])) - int(bool(row["off_success"])) for row in records],
        dtype=np.int8,
    )
    rng = np.random.default_rng(seed)
    deltas = np.empty(samples, dtype=np.float64)
    batch = 100
    for start in range(0, samples, batch):
        stop = min(samples, start + batch)
        indices = rng.integers(0, effects.size, size=(stop - start, effects.size))
        deltas[start:stop] = 100.0 * effects[indices].mean(axis=1)
    low, high = np.percentile(deltas, [2.5, 97.5])
    return [float(low), float(high)]


def compare(args: argparse.Namespace) -> dict[str, Any]:
    method_dir = args.method_dir.resolve()
    baseline_dir = args.baseline_dir.resolve()
    expected_tasks = _load_expected_tasks(args.expected_task_file.resolve())
    if len(expected_tasks) != 10_030:
        raise ValueError(f"LIBERO-Plus task file has {len(expected_tasks)} tasks, expected 10030")
    expected_set = set(expected_tasks)
    labels = _classification(args.classification_file.resolve())
    if set(labels) != expected_set:
        raise ValueError(
            f"classification/task mismatch: missing={len(expected_set-set(labels))}, "
            f"extra={len(set(labels)-expected_set)}"
        )
    results = {
        "method": _load_results(method_dir),
        "baseline": _load_results(baseline_dir),
    }
    for arm, arm_results in results.items():
        if set(arm_results) != expected_set:
            raise ValueError(
                f"{arm} task mismatch: missing={len(expected_set-set(arm_results))}, "
                f"extra={len(set(arm_results)-expected_set)}"
            )
    inference = _validate_inference(method_dir, baseline_dir)
    expected_trial_ids = list(
        range(args.expected_trial_start, args.expected_trial_start + args.expected_trials)
    )
    records: list[dict[str, Any]] = []
    for key in expected_tasks:
        method = results["method"][key]
        baseline = results["baseline"][key]
        if method.get("task_description") != baseline.get("task_description"):
            raise ValueError(f"task descriptions differ for {_task_label(key)}")
        if method.get("evaluation_seed") != baseline.get("evaluation_seed"):
            raise ValueError(f"evaluation seeds differ for {_task_label(key)}")
        vectors: dict[str, list[bool]] = {}
        fingerprints: dict[str, list[str]] = {}
        for arm, result in (("method", method), ("baseline", baseline)):
            if int(result.get("total_episodes", -1)) != args.expected_trials:
                raise ValueError(f"wrong episode count for {arm}/{_task_label(key)}")
            ids = _result_trial_ids(
                result,
                trials=args.expected_trials,
                trial_start=args.expected_trial_start,
            )
            if ids != expected_trial_ids:
                raise ValueError(f"trial ids differ for {arm}/{_task_label(key)}")
            raw_fingerprints = result.get("initial_state_fingerprints")
            if not isinstance(raw_fingerprints, list) or len(raw_fingerprints) != args.expected_trials:
                raise ValueError(f"initial-state fingerprints missing for {arm}/{_task_label(key)}")
            fingerprints[arm] = [str(item) for item in raw_fingerprints]
            vectors[arm] = _read_success_vector(result, ids)
        if fingerprints["method"] != fingerprints["baseline"]:
            raise ValueError(f"initial states differ for {_task_label(key)}")
        metadata = labels[key]
        for offset, trial_id in enumerate(expected_trial_ids):
            records.append(
                {
                    "task_suite": key[0],
                    "task_id": key[1],
                    "task_name": metadata["name"],
                    "category": metadata["category"],
                    "difficulty": metadata["difficulty"],
                    "trial": trial_id,
                    "initial_state_fingerprint": fingerprints["method"][offset],
                    "on_success": vectors["method"][offset],
                    "off_success": vectors["baseline"][offset],
                }
            )
    overall = _paired_metrics(records)
    overall["task_cluster_bootstrap_95ci_delta_pp"] = _bootstrap_task_delta(
        records, samples=args.bootstrap_samples, seed=args.bootstrap_seed
    )
    method_label = str(getattr(args, "method_label", "GeoEffect"))
    baseline_label = str(getattr(args, "baseline_label", "ImageWAM"))
    return {
        "format": "libero_plus_geoeffect_pair_v1",
        "status": "PASS",
        "protocol": {
            "benchmark": "LIBERO-Plus",
            "tasks": len(expected_tasks),
            "trials_per_task": args.expected_trials,
            "paired_trials": len(records),
            "trial_start": args.expected_trial_start,
            "official_categories": 7,
            "initial_state_fingerprints_match": True,
            "evaluation_seeds_match": True,
            "arm_labels": {
                "method": method_label,
                "baseline": baseline_label,
            },
            **inference,
        },
        "overall": overall,
        "per_category": _group_metrics(records, "category"),
        "per_difficulty": _group_metrics(records, "difficulty"),
        "per_suite": _group_metrics(records, "task_suite"),
        "runtime": {
            arm: _aggregate_latency(results[arm].values())
            for arm in ("method", "baseline")
        },
        "trials": records,
    }


def _row(label: str, values: Mapping[str, Any]) -> str:
    return (
        f"| {label} | {values['paired_trials']} | "
        f"{100*values['on_success_rate']:.2f}% | {100*values['off_success_rate']:.2f}% | "
        f"{values['delta_percentage_points']:+.2f} pp | "
        f"{values['on_only_success']} | {values['off_only_success']} |"
    )


def render_markdown(report: Mapping[str, Any]) -> str:
    overall = report["overall"]
    labels = report["protocol"].get(
        "arm_labels", {"method": "GeoEffect", "baseline": "ImageWAM"}
    )
    method_label = str(labels["method"])
    baseline_label = str(labels["baseline"])
    low, high = overall["task_cluster_bootstrap_95ci_delta_pp"]
    lines = [
        f"# {method_label} vs {baseline_label} on LIBERO-Plus",
        "",
        "Protocol validation: **PASS**. Both arms use the same plain ImageWAM "
        "inference graph, all 10,030 official tasks, one rollout per task, and "
        "matched initial states.",
        "",
        f"| Scope | Episodes | {method_label} | {baseline_label} | Delta | "
        f"{method_label} only | {baseline_label} only |",
        "|---|---:|---:|---:|---:|---:|---:|",
        _row("Overall", overall),
        "",
        f"Task-bootstrap 95% CI: [{low:+.2f}, {high:+.2f}] pp; exact paired "
        f"McNemar p={overall['mcnemar_exact_p']:.4g}.",
        "",
        "## Official perturbation axes",
        "",
        f"| Axis | Episodes | {method_label} | {baseline_label} | Delta | "
        f"{method_label} only | {baseline_label} only |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for category, values in report["per_category"].items():
        lines.append(_row(category, values))
    lines.extend(
        [
            "",
            "## Difficulty",
            "",
            f"| Difficulty | Episodes | {method_label} | {baseline_label} | Delta | "
            f"{method_label} only | {baseline_label} only |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for difficulty, values in report["per_difficulty"].items():
        lines.append(_row(difficulty, values))
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--expected-task-file", type=Path, required=True)
    parser.add_argument("--classification-file", type=Path, required=True)
    parser.add_argument("--expected-trials", type=int, default=1)
    parser.add_argument("--expected-trial-start", type=int, default=0)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--method-label", default="GeoEffect")
    parser.add_argument("--baseline-label", default="ImageWAM")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    args.output_md.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report["overall"], indent=2))
    print(f"report={args.output_md.resolve()}")


if __name__ == "__main__":
    main()
