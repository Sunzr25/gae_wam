#!/usr/bin/env python3
"""Pre-register full and smoke targeted-replay identities before inference."""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path
from typing import Any


CATEGORIES = (
    "Background Textures",
    "Camera Viewpoints",
    "Language Instructions",
    "Light Conditions",
    "Objects Layout",
    "Robot Initial States",
    "Sensor Noise",
)
SMOKE_VARIANTS = (
    "Standard",
    "Camera Viewpoints",
    "Objects Layout",
    "Robot Initial States",
)


def _canonical_map(path: Path) -> dict[str, list[str]]:
    values = runpy.run_path(str(path))["libero_task_map"]
    return {
        suite: list(values[suite])
        for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10")
    }


def _rows_by_base(
    classification: dict[str, list[dict[str, Any]]],
    canonical: dict[str, list[str]],
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    output: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for suite, base_tasks in canonical.items():
        for base in base_tasks:
            rows = [
                row
                for row in classification[suite]
                if str(row["name"]).lower().startswith(base.lower())
            ]
            if not rows:
                raise ValueError(f"No LIBERO-Plus rows map to {suite}/{base}.")
            output[(suite, base)] = rows
    return output


def _choose(
    rows: list[dict[str, Any]], category: str, target_difficulty: int
) -> dict[str, Any]:
    candidates = [row for row in rows if row["category"] == category]
    if not candidates:
        raise ValueError(f"No candidate for category {category!r}.")

    def key(row: dict[str, Any]) -> tuple[int, int, str]:
        difficulty = row.get("difficulty_level")
        distance = 99 if difficulty is None else abs(int(difficulty) - target_difficulty)
        missing = int(difficulty is None)
        return distance, missing, str(row["name"])

    return min(candidates, key=key)


def _standard_identity(suite: str, task_index: int, base: str) -> dict[str, Any]:
    return {
        "identity_id": f"{suite}__task{task_index:02d}__standard",
        "base_suite": suite,
        "base_task_index": task_index,
        "base_task_name": base,
        "variant": "Standard",
        "difficulty_level": None,
        "plus_task_id": None,
        "plus_task_name": None,
        "initial_state_index": 0,
        "diagnostic_state": "after_30_noop_first_replan",
    }


def _plus_identity(
    suite: str,
    task_index: int,
    base: str,
    row: dict[str, Any],
) -> dict[str, Any]:
    category = str(row["category"])
    category_tag = category.lower().replace(" ", "_")
    return {
        "identity_id": f"{suite}__task{task_index:02d}__{category_tag}",
        "base_suite": suite,
        "base_task_index": task_index,
        "base_task_name": base,
        "variant": category,
        "difficulty_level": row.get("difficulty_level"),
        "plus_task_id": int(row["id"]) - 1,
        "plus_task_name": str(row["name"]),
        "initial_state_index": 0,
        "diagnostic_state": "after_30_noop_first_replan",
    }


def build_manifest(classification_path: Path, canonical_path: Path) -> dict[str, Any]:
    classification = json.loads(classification_path.read_text(encoding="utf-8"))
    canonical = _canonical_map(canonical_path)
    rows_by_base = _rows_by_base(classification, canonical)

    full: list[dict[str, Any]] = []
    global_index = 0
    for suite, base_tasks in canonical.items():
        for task_index, base in enumerate(base_tasks):
            full.append(_standard_identity(suite, task_index, base))
            rows = rows_by_base[(suite, base)]
            for category_index, category in enumerate(CATEGORIES):
                desired = 1 + ((global_index + category_index) % 5)
                full.append(
                    _plus_identity(
                        suite,
                        task_index,
                        base,
                        _choose(rows, category, desired),
                    )
                )
            global_index += 1

    smoke_tasks = (
        ("libero_spatial", 0),
        ("libero_object", 0),
        ("libero_goal", 8),
        ("libero_10", 5),
    )
    smoke_difficulties = {
        "Camera Viewpoints": (1, 5, 2, 4),
        "Objects Layout": (5, 1, 4, 2),
        "Robot Initial States": (2, 4, 1, 5),
    }
    smoke: list[dict[str, Any]] = []
    for smoke_index, (suite, task_index) in enumerate(smoke_tasks):
        base = canonical[suite][task_index]
        smoke.append(_standard_identity(suite, task_index, base))
        rows = rows_by_base[(suite, base)]
        for category in SMOKE_VARIANTS[1:]:
            smoke.append(
                _plus_identity(
                    suite,
                    task_index,
                    base,
                    _choose(rows, category, smoke_difficulties[category][smoke_index]),
                )
            )

    if len(full) != 320 or len({row["identity_id"] for row in full}) != 320:
        raise RuntimeError("Full primary manifest must contain 320 unique identities.")
    if len(smoke) != 16 or len({row["identity_id"] for row in smoke}) != 16:
        raise RuntimeError("Smoke manifest must contain 16 unique identities.")
    if any("success" in row or "failure" in row for row in full + smoke):
        raise RuntimeError("Sampling manifest must not contain outcome-derived fields.")
    return {
        "schema_version": "future_action_targeted_replay_v1",
        "selection_status": "frozen_before_model_inference",
        "sampling_rule": "40 base tasks x (standard + 7 LIBERO-Plus axes)",
        "initial_state_rule": "initial_state_index_0",
        "diagnostic_state_rule": "first policy call after 30 fixed no-op steps",
        "outcome_conditioned_selection": False,
        "full_primary_count": len(full),
        "smoke_count": len(smoke),
        "full_primary": full,
        "smoke_primary": smoke,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--classification",
        type=Path,
        default=root / "third_party/LIBERO-plus/libero/libero/benchmark/task_classification.json",
    )
    parser.add_argument(
        "--canonical-map",
        type=Path,
        default=Path("/data/user/gae_wam/ImageWAM/third_party/LIBERO/libero/libero/benchmark/libero_suite_task_map.py"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "artifacts/future_action_targeted_replay/v1/sampling_manifest.json",
    )
    args = parser.parse_args()
    payload = build_manifest(args.classification, args.canonical_map)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output} full={payload['full_primary_count']} smoke={payload['smoke_count']}")


if __name__ == "__main__":
    main()
