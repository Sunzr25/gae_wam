#!/usr/bin/env python3
"""Audit and compare four matched RoboTwin clean closed-loop screens."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def compare(
    *,
    protocol_path: Path,
    paths: dict[str, Path],
) -> dict[str, Any]:
    protocol = _load(protocol_path)
    screen = protocol["closed_loop_screen"]
    expected_tasks = list(protocol["dataset"]["task_names"])
    expected_contract = {
        "seed": int(screen["seed"]),
        "eval_num_episodes": int(screen["episodes_per_task"]),
        "action_horizon": int(screen["action_horizon"]),
        "replan_steps": int(screen["replan_steps"]),
        "num_inference_steps": int(screen["num_inference_steps"]),
        "robotwin_camera_layout": "compact_288x256",
        "task_configs": {str(screen["phase"]): "demo_clean"},
    }
    reports = {name: _load(path) for name, path in paths.items()}
    rates: dict[str, dict[str, float]] = {}
    for name, report in reports.items():
        if report.get("phases") != [screen["phase"]]:
            raise ValueError(f"{name} phases differ from the preregistration.")
        contract = report.get("contract")
        if not isinstance(contract, dict):
            raise ValueError(f"{name} summary lacks a closed-loop contract.")
        for key, expected in expected_contract.items():
            if contract.get(key) != expected:
                raise ValueError(
                    f"{name} contract mismatch for {key}: "
                    f"{contract.get(key)!r} != {expected!r}."
                )
        rows = report.get("per_task")
        if not isinstance(rows, list) or [row.get("task_name") for row in rows] != expected_tasks:
            raise ValueError(f"{name} task order differs from the preregistration.")
        arm_rates: dict[str, float] = {}
        for row in rows:
            value = row.get("clean_success_rate")
            if value is None or not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} has invalid clean success for {row.get('task_name')}.")
            if row.get("random_success_rate") is not None:
                raise ValueError(f"{name} unexpectedly contains randomized results.")
            arm_rates[str(row["task_name"])] = float(value)
        rates[name] = arm_rates

    def delta(candidate: str, reference: str) -> dict[str, Any]:
        per_task = {
            task: rates[candidate][task] - rates[reference][task]
            for task in expected_tasks
        }
        return {
            "candidate": candidate,
            "reference": reference,
            "mean_success_candidate": sum(rates[candidate].values()) / len(expected_tasks),
            "mean_success_reference": sum(rates[reference].values()) / len(expected_tasks),
            "mean_success_delta": sum(per_task.values()) / len(expected_tasks),
            "per_task_delta": per_task,
            "tasks_improved": sum(value > 0 for value in per_task.values()),
            "tasks_tied": sum(value == 0 for value in per_task.values()),
            "tasks_worse": sum(value < 0 for value in per_task.values()),
        }

    return {
        "format": "robotwin_geoproof_fourway_closed_loop_comparison_v1",
        "status": "COMPLETE",
        "protocol": str(protocol_path.resolve()),
        "screening_only": True,
        "episodes_per_task": int(screen["episodes_per_task"]),
        "tasks": expected_tasks,
        "reports": {name: str(path.resolve()) for name, path in paths.items()},
        "rates": rates,
        "comparisons": {
            "mask_vs_imagewam": delta("mask_imagewam", "imagewam"),
            "target3d_v54_vs_mask": delta("target3d_v54_imagewam", "mask_imagewam"),
            "geoalign_vs_mask": delta("geoalign_imagewam", "mask_imagewam"),
            "geoalign_vs_target3d_v54": delta(
                "geoalign_imagewam", "target3d_v54_imagewam"
            ),
        },
        "warning": (
            "Five episodes per task are a low-cost screen. Any positive arm must be "
            "confirmed with more seeds/episodes before a benchmark claim."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--imagewam", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--target3d", type=Path, required=True)
    parser.add_argument("--geoalign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(
        protocol_path=args.protocol,
        paths={
            "imagewam": args.imagewam,
            "mask_imagewam": args.mask,
            "target3d_v54_imagewam": args.target3d,
            "geoalign_imagewam": args.geoalign,
        },
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
