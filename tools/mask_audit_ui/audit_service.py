"""Automatic audit integration and dashboard summaries."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .store import MaskStore


def load_audit(
    store: MaskStore, derived_audit_path: Path | None = None
) -> tuple[dict[str, Any] | None, str | None]:
    candidates = [derived_audit_path, store.root / "audit.json"]
    for path in candidates:
        if path is None or not path.exists():
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                raise ValueError("top-level value is not an object")
            return value, None
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            return None, f"Cannot read audit report {path}: {exc}"
    return None, "No audit.json is available yet."


def run_existing_audit(
    store: MaskStore,
    script: Path,
    output: Path,
    min_valid_fraction: float = 0.85,
    timeout_seconds: int = 900,
) -> tuple[dict[str, Any] | None, str | None]:
    """Safely invoke the repository's canonical audit implementation."""

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    command = [
        sys.executable,
        str(script.resolve()),
        "--store",
        str(store.root),
        "--output",
        str(temporary),
        "--min-valid-fraction",
        str(float(min_valid_fraction)),
    ]
    if store.complete:
        command.append("--require-complete")
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"Automatic audit could not run: {exc}"
    report: dict[str, Any] | None = None
    if temporary.exists():
        try:
            report = json.loads(temporary.read_text(encoding="utf-8"))
            temporary.replace(output)
        except (OSError, json.JSONDecodeError) as exc:
            temporary.unlink(missing_ok=True)
            return None, f"Audit produced an unreadable report: {exc}"
    if result.returncode != 0:
        detail = (
            result.stderr.strip() or result.stdout.strip() or "no diagnostic output"
        )


        return report, f"Audit quality gate failed (exit {result.returncode}): {detail}"
    if report is None:
        return None, "Audit exited successfully but did not create a report."
    return report, None


def task_coverage_rows(
    store: MaskStore, audit: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Aggregate coverage and issue counts for each of the 40 LIBERO tasks."""

    low_episode_positions = {
        int(value["episode_position"])
        for value in (audit or {}).get("low_quality_episodes", [])
        if "episode_position" in value
    }
    low_prompt_counts: dict[str, int] = {}
    for value in (audit or {}).get("low_quality_camera_prompts", []):
        task = str(value.get("task", "unknown"))
        low_prompt_counts[task] = low_prompt_counts.get(task, 0) + 1
    tasks: dict[str, dict[str, Any]] = {}
    for episode in store.episodes:
        row = tasks.setdefault(
            episode.task,
            {
                "suite": episode.suite,
                "task": episode.task,
                "episodes": 0,
                "processed_pairs": 0,
                "frame_camera_pairs": 0,
                "valid_pairs": 0,
                "invalid_pairs": 0,
                "low_quality_episodes": 0,
                "low_quality_prompts": low_prompt_counts.get(episode.task, 0),
            },
        )
        row["episodes"] += 1
        processed = np.asarray(
            store.arrays["processed"][episode.global_start : episode.global_end],
            dtype=np.bool_,
        )
        valid = np.asarray(
            store.arrays["valid"][episode.global_start : episode.global_end],
            dtype=np.bool_,
        )
        row["processed_pairs"] += int(processed.sum())
        row["frame_camera_pairs"] += int(processed.size)
        row["valid_pairs"] += int((valid & processed).sum())
        row["invalid_pairs"] += int((~valid & processed).sum())
        row["low_quality_episodes"] += int(episode.position in low_episode_positions)
    rows = []
    for task in sorted(tasks):
        row = tasks[task]
        row["processed_fraction"] = row["processed_pairs"] / max(
            row["frame_camera_pairs"], 1
        )
        row["valid_fraction"] = row["valid_pairs"] / max(row["processed_pairs"], 1)
        row["issue_count"] = (
            row["invalid_pairs"]
            + row["low_quality_episodes"]
            + row["low_quality_prompts"]
        )
        rows.append(row)
    return rows
