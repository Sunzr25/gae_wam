#!/usr/bin/env python3
"""Freeze mask audit failures and build deterministic V2.3 diagnostic selectors."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def read_tasks(path: Path) -> list[str]:
    tasks = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not tasks:
        raise ValueError(f"Task list is empty: {path}")
    duplicates = sorted(task for task, count in Counter(tasks).items() if count > 1)
    if duplicates:
        raise ValueError(f"Duplicate repair tasks: {duplicates}")
    return tasks


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(value, sort_keys=True) + "\n" for value in values),
        encoding="utf-8",
    )


def prompt_target(value: dict[str, Any]) -> str:
    targets = {
        str(camera_value.get("target", f"prompt_{value['prompt_index']}"))
        for camera_value in value.get("cameras", {}).values()
    }
    return sorted(targets)[0] if len(targets) == 1 else "+".join(sorted(targets))


def episode_key(value: dict[str, Any]) -> tuple[str, int]:
    return str(value["suite"]), int(value["episode_index"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--repair-tasks", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--failure-samples-per-target", type=int, default=1)
    parser.add_argument("--control-samples-per-task", type=int, default=1)
    args = parser.parse_args()

    if args.failure_samples_per_target < 1 or args.control_samples_per_task < 0:
        raise ValueError("Sample counts must be non-negative and failure count must be positive.")
    audit_path = args.audit.resolve()
    with audit_path.open("r", encoding="utf-8") as f:
        audit = json.load(f)
    if int(audit.get("low_quality_prompt_count", -1)) != len(
        audit.get("low_quality_prompts", [])
    ):
        raise ValueError(
            "Audit does not contain every low-quality prompt; regenerate it without truncation."
        )
    repair_tasks = read_tasks(args.repair_tasks.resolve())
    known_tasks = {str(value["task"]) for value in audit.get("processed_episodes", [])}
    unknown_tasks = sorted(set(repair_tasks) - known_tasks)
    if unknown_tasks:
        raise ValueError(f"Repair task list contains unknown tasks: {unknown_tasks}")

    failures: list[dict[str, Any]] = []
    for value in audit["low_quality_prompts"]:
        failures.append(
            {
                "suite": str(value["suite"]),
                "episode_index": int(value["episode_index"]),
                "episode_position": int(value["episode_position"]),
                "task": str(value["task"]),
                "prompt_index": int(value["prompt_index"]),
                "target": prompt_target(value),
                "best_camera_valid_fraction": float(value["best_camera_valid_fraction"]),
                "camera_success": value["camera_success"],
                "cameras": value["cameras"],
            }
        )
    failures.sort(
        key=lambda value: (
            value["task"],
            value["target"],
            value["best_camera_valid_fraction"],
            value["suite"],
            value["episode_index"],
        )
    )

    failed_episode_keys = {episode_key(value) for value in failures}
    failed_episodes = [
        {
            "suite": suite,
            "episode_index": episode_index,
            "reason": "v2_2_low_quality_prompt",
        }
        for suite, episode_index in sorted(failed_episode_keys)
    ]

    diagnostic_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    grouped_failures: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for value in failures:
        grouped_failures.setdefault((value["task"], value["target"]), []).append(value)
    for values in grouped_failures.values():
        for value in values[: args.failure_samples_per_target]:
            diagnostic_by_key[episode_key(value)] = {
                "suite": value["suite"],
                "episode_index": value["episode_index"],
                "task": value["task"],
                "reason": "v2_2_failure",
                "target": value["target"],
                "v2_2_valid_fraction": value["best_camera_valid_fraction"],
            }

    controls_by_task: Counter[str] = Counter()
    for value in audit.get("processed_episodes", []):
        task = str(value["task"])
        key = episode_key(value)
        if (
            task not in repair_tasks
            or key in failed_episode_keys
            or controls_by_task[task] >= args.control_samples_per_task
            or not bool(value.get("complete"))
            or float(value.get("endpoint_valid_fraction", 0.0)) < 0.85
        ):
            continue
        diagnostic_by_key.setdefault(
            key,
            {
                "suite": key[0],
                "episode_index": key[1],
                "task": task,
                "reason": "v2_2_passing_control",
            },
        )
        controls_by_task[task] += 1

    diagnostic = sorted(
        diagnostic_by_key.values(),
        key=lambda value: (value["suite"], value["episode_index"]),
    )
    missing_controls = sorted(
        task
        for task in repair_tasks
        if controls_by_task[task] < args.control_samples_per_task
    )
    summary = {
        "source_audit": str(audit_path),
        "source_status": audit.get("status"),
        "source_low_quality_prompt_count": int(audit["low_quality_prompt_count"]),
        "repair_task_count": len(repair_tasks),
        "failure_count": len(failures),
        "failed_episode_count": len(failed_episode_keys),
        "failed_task_count": len({value["task"] for value in failures}),
        "diagnostic_episode_count": len(diagnostic),
        "diagnostic_failure_count": sum(
            value["reason"] == "v2_2_failure" for value in diagnostic
        ),
        "diagnostic_control_count": sum(
            value["reason"] == "v2_2_passing_control" for value in diagnostic
        ),
        "missing_control_tasks": missing_controls,
        "failure_counts_by_task": dict(Counter(value["task"] for value in failures)),
        "failure_counts_by_target": dict(Counter(value["target"] for value in failures)),
    }

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "failures.jsonl", failures)
    write_jsonl(output_dir / "failed_episodes.jsonl", failed_episodes)
    write_jsonl(output_dir / "diagnostic_episodes.jsonl", diagnostic)
    write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
