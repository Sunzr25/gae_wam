#!/usr/bin/env python3
"""Aggregate the preregistered GeoBind four-task x optimization-seed grid."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from gae_wam.utils.atomic_io import atomic_json_dump


DEFAULT_TASKS = (
    "beat_block_hammer",
    "handover_block",
    "scan_object",
    "put_object_cabinet",
)
DEFAULT_OPTIMIZATION_SEEDS = (13, 29, 47)


def _parse_csv(value: str) -> list[str]:
    parsed = [item.strip() for item in value.split(",") if item.strip()]
    if not parsed or len(parsed) != len(set(parsed)):
        raise ValueError("CSV values must be non-empty and unique.")
    return parsed


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def aggregate(
    input_dir: Path,
    *,
    tasks: list[str],
    optimization_seeds: list[int],
) -> dict[str, Any]:
    folds: list[dict[str, Any]] = []
    for task in tasks:
        for seed in optimization_seeds:
            path = input_dir / f"{task}__optseed{seed}.json"
            if not path.is_file():
                raise FileNotFoundError(f"missing preregistered fold: {path}")
            payload = json.loads(path.read_text(encoding="utf-8"))
            contract = payload.get("contract", {})
            held_out = contract.get("split", {}).get("test_tasks")
            if contract.get("status") != "PASS" or held_out != [task]:
                raise ValueError(f"{path} is not the declared held-out fold.")
            arm = payload.get("arms", {}).get("A2_interventional_relation")
            comparison = payload.get("comparison", {})
            if not isinstance(arm, dict) or not isinstance(comparison, dict):
                raise ValueError(f"{path} lacks A2/comparison results.")
            metrics = arm.get("metrics", {})
            folds.append(
                {
                    "task": task,
                    "optimization_seed": seed,
                    "source": str(path.resolve()),
                    "decision": payload.get("decision"),
                    "a2_status": arm.get("status"),
                    "relative_action_error_reduction": _finite_number(
                        metrics.get("relative_action_error_reduction"),
                        "relative_action_error_reduction",
                    ),
                    "response_cosine": _finite_number(
                        metrics.get("response", {}).get("cosine_mean"),
                        "response_cosine",
                    ),
                    "representation_go": comparison.get("representation_go") is True,
                    "interventional_supervision_go": (
                        comparison.get("interventional_supervision_go") is True
                    ),
                }
            )
    expected_count = len(tasks) * len(optimization_seeds)
    if len(folds) != expected_count:
        raise RuntimeError("grid cardinality changed during aggregation.")
    by_task: dict[str, Any] = {}
    for task in tasks:
        rows = [row for row in folds if row["task"] == task]
        passed = [
            row["decision"] == "GO_ORACLE_SIGNAL_ONE_FOLD"
            and row["a2_status"] == "GO"
            and row["representation_go"]
            and row["interventional_supervision_go"]
            for row in rows
        ]
        by_task[task] = {
            "all_optimization_seeds_pass": all(passed),
            "pass_count": int(sum(passed)),
            "optimization_seed_count": len(rows),
            "relative_action_error_reduction_mean": float(
                np.mean([row["relative_action_error_reduction"] for row in rows])
            ),
            "response_cosine_mean": float(
                np.mean([row["response_cosine"] for row in rows])
            ),
        }
    all_pass = all(
        value["all_optimization_seeds_pass"] for value in by_task.values()
    )
    return {
        "schema_version": 1,
        "status": "PASS",
        "decision": (
            "GO_ORACLE_SIGNAL_ALL_FOLDS"
            if all_pass
            else "NO_GO_ORACLE_SIGNAL_GRID"
        ),
        "preregistered_tasks": tasks,
        "optimization_seeds": optimization_seeds,
        "required_fold_count": expected_count,
        "completed_fold_count": len(folds),
        "bootstrap_unit": "shared_base_task_seed",
        "task_macro": {
            "relative_action_error_reduction": float(
                np.mean(
                    [
                        row["relative_action_error_reduction"]
                        for row in folds
                    ]
                )
            ),
            "response_cosine": float(
                np.mean([row["response_cosine"] for row in folds])
            ),
        },
        "by_task": by_task,
        "folds": folds,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    parser.add_argument(
        "--optimization-seeds",
        default=",".join(map(str, DEFAULT_OPTIMIZATION_SEEDS)),
    )
    args = parser.parse_args()
    try:
        tasks = _parse_csv(args.tasks)
        seed_values = _parse_csv(args.optimization_seeds)
        seeds = [int(value) for value in seed_values]
        report = aggregate(args.input_dir, tasks=tasks, optimization_seeds=seeds)
        atomic_json_dump(args.output, report, indent=2)
    except (OSError, ValueError, RuntimeError) as error:
        failure = {
            "schema_version": 1,
            "status": "FAIL",
            "decision": "BLOCKED_INCOMPLETE_OR_INVALID_GRID",
            "error": str(error),
        }
        try:
            atomic_json_dump(args.output, failure, indent=2)
        except OSError:
            pass
        print(json.dumps(failure, indent=2, ensure_ascii=False))
        return 2
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
