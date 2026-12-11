#!/usr/bin/env python3
"""Freeze and validate the official 10,030-task LIBERO-Plus protocol."""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

SUITES = ("libero_10", "libero_goal", "libero_spatial", "libero_object")
EXPECTED_COUNTS = {
    "libero_10": 2519,
    "libero_goal": 2591,
    "libero_spatial": 2402,
    "libero_object": 2518,
}
EXPECTED_TOTAL = 10_030


def _task_map(path: Path) -> dict[str, list[str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(getattr(target, "id", None) == "libero_task_map" for target in node.targets):
            value = ast.literal_eval(node.value)
            if not isinstance(value, dict):
                break
            return value
    raise ValueError(f"libero_task_map assignment not found: {path}")


def build(root: Path) -> tuple[list[str], dict[str, Any]]:
    package = root / "libero" / "libero"
    task_map = _task_map(package / "benchmark" / "libero_suite_task_map.py")
    classification = json.loads(
        (package / "benchmark" / "task_classification.json").read_text(encoding="utf-8")
    )
    lines: list[str] = []
    by_category: Counter[str] = Counter()
    by_difficulty: Counter[str] = Counter()
    for suite in SUITES:
        names = task_map.get(suite)
        rows = classification.get(suite)
        if not isinstance(names, list) or not isinstance(rows, list):
            raise ValueError(f"missing suite metadata: {suite}")
        expected = EXPECTED_COUNTS[suite]
        if len(names) != expected or len(rows) != expected:
            raise ValueError(
                f"{suite} count mismatch: task_map={len(names)}, "
                f"classification={len(rows)}, expected={expected}"
            )
        for task_id, (name, row) in enumerate(zip(names, rows, strict=True)):
            if row.get("id") != task_id + 1 or row.get("name") != name:
                raise ValueError(f"classification identity mismatch: {suite}/{task_id}")
            category = str(row.get("category"))
            difficulty = row.get("difficulty_level")
            by_category[category] += 1
            by_difficulty["unlabelled" if difficulty is None else str(difficulty)] += 1
            lines.append(f"{suite},{task_id}")
    if len(lines) != EXPECTED_TOTAL:
        raise ValueError(f"task total={len(lines)}, expected={EXPECTED_TOTAL}")
    commit = subprocess.check_output(
        ["git", "-c", f"safe.directory={root}", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    protocol = {
        "format": "libero_plus_protocol_v1",
        "benchmark": "LIBERO-Plus",
        "official_repository": "https://github.com/sylvestf/LIBERO-plus.git",
        "repository_commit": commit,
        "task_id_convention": "zero-based benchmark index; official classification id = task_id + 1",
        "suite_order": list(SUITES),
        "tasks": len(lines),
        "tasks_by_suite": {suite: EXPECTED_COUNTS[suite] for suite in SUITES},
        "tasks_by_category": dict(sorted(by_category.items())),
        "tasks_by_difficulty": dict(sorted(by_difficulty.items())),
        "trials_per_task": 1,
        "episodes_per_arm": len(lines),
    }
    return lines, protocol


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--libero-plus-root", type=Path, required=True)
    parser.add_argument("--task-file", type=Path, required=True)
    parser.add_argument("--protocol-json", type=Path, required=True)
    args = parser.parse_args()
    lines, protocol = build(args.libero_plus_root.resolve())
    args.task_file.parent.mkdir(parents=True, exist_ok=True)
    args.protocol_json.parent.mkdir(parents=True, exist_ok=True)


    for path, text in (
        (args.task_file, "\n".join(lines) + "\n"),
        (args.protocol_json, json.dumps(protocol, indent=2, ensure_ascii=False) + "\n"),
    ):
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")
    print(json.dumps(protocol, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
