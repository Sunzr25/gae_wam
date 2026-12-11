"""Validation helpers for frozen RoboTwin evaluation seed manifests.

The manifest is deliberately independent of a policy checkpoint.  Seeds are
selected once by the official expert, together with a deterministic language
instruction, and are then replayed unchanged for every policy arm.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


FORMAT = "robotwin_expert_eval_seed_manifest_v1"
SHARD_FORMAT = "robotwin_expert_eval_seed_shard_v1"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def validate_task_records(
    records: Any,
    *,
    task_name: str,
    expected_episodes: int,
    instruction_type: str,
) -> list[dict[str, Any]]:
    if not isinstance(records, list):
        raise ValueError(f"Manifest task {task_name!r} must contain a record list.")
    if len(records) != expected_episodes:
        raise ValueError(
            f"Manifest task {task_name!r} has {len(records)} records; "
            f"expected {expected_episodes}."
        )

    normalized: list[dict[str, Any]] = []
    seen_seeds: set[int] = set()
    for index, raw in enumerate(records):
        if not isinstance(raw, dict):
            raise ValueError(
                f"Manifest task {task_name!r} record {index} is not an object."
            )
        seed = int(raw["seed"])
        if seed in seen_seeds:
            raise ValueError(
                f"Manifest task {task_name!r} repeats seed {seed}."
            )
        seen_seeds.add(seed)
        instructions = raw.get("instructions")
        if not isinstance(instructions, dict):
            raise ValueError(
                f"Manifest task {task_name!r} seed {seed} lacks instructions."
            )
        instruction = instructions.get(instruction_type)
        if not isinstance(instruction, str) or instruction.strip() == "":
            raise ValueError(
                f"Manifest task {task_name!r} seed {seed} lacks a non-empty "
                f"{instruction_type!r} instruction."
            )
        normalized.append(
            {
                "episode_idx": index,
                "seed": seed,
                "instruction": instruction,
            }
        )
    return normalized


def load_task_records(
    path: str | Path,
    *,
    task_name: str,
    task_config: str,
    expected_episodes: int,
    instruction_type: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest_path = Path(path).expanduser().resolve()
    manifest = _load_object(manifest_path)
    if manifest.get("format") != FORMAT:
        raise ValueError(f"Unexpected seed-manifest format: {manifest_path}")
    if manifest.get("status") != "frozen":
        raise ValueError(f"Seed manifest is not frozen: {manifest_path}")
    if str(manifest.get("task_config")) != task_config:
        raise ValueError(
            f"Seed manifest task_config={manifest.get('task_config')!r}; "
            f"expected {task_config!r}."
        )
    if int(manifest.get("episodes_per_task", -1)) != expected_episodes:
        raise ValueError(
            f"Seed manifest episodes_per_task={manifest.get('episodes_per_task')!r}; "
            f"expected {expected_episodes}."
        )
    tasks = manifest.get("tasks")
    if not isinstance(tasks, dict) or task_name not in tasks:
        raise ValueError(f"Seed manifest does not contain task {task_name!r}.")
    task_entry = tasks[task_name]
    if not isinstance(task_entry, dict):
        raise ValueError(f"Seed manifest task {task_name!r} is not an object.")
    records = validate_task_records(
        task_entry.get("accepted"),
        task_name=task_name,
        expected_episodes=expected_episodes,
        instruction_type=instruction_type,
    )
    metadata = {
        "path": str(manifest_path),
        "sha256": sha256_file(manifest_path),
        "format": FORMAT,
        "task_name": task_name,
        "task_config": task_config,
        "episodes": expected_episodes,
    }
    return records, metadata


def load_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path).expanduser().resolve()
    manifest = _load_object(manifest_path)
    if manifest.get("format") != FORMAT or manifest.get("status") != "frozen":
        raise ValueError(f"Invalid frozen seed manifest: {manifest_path}")
    return manifest


__all__ = [
    "FORMAT",
    "SHARD_FORMAT",
    "load_manifest",
    "load_task_records",
    "sha256_file",
    "validate_task_records",
]
