#!/usr/bin/env python3
"""Exact-seed comparison of untouched and clean-adapted ImageWAM policies."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analysis.compare_robotwin_geoeffect_scaleup15_threeway import (  # noqa: E402
    _load,
    _manifest_contract,
    _pairwise,
    _raw_summary,
    _sha256,
    _validate_protocol,
)


ADDENDUM_FORMAT = "robotwin_geoeffect_scaleup15_release_retention_v1"


def _episode_rows(summary_path: Path, task: str, expected: int) -> dict[int, bool]:
    path = summary_path.parent / task / "episode_end_states.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    rows: dict[int, bool] = {}
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        row = json.loads(raw)
        seed = int(row["seed"])
        if seed in rows:
            raise ValueError(f"Duplicate seed={seed} in {path}:{line_number}")
        rows[seed] = bool(row["success"])
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} rows in {path}, found {len(rows)}")
    return rows


def _validate_summary(
    *,
    label: str,
    phase: str,
    path: Path,
    checkpoint: Path,
    protocol: dict[str, Any],
    seed_binding: dict[str, str],
    frozen_seeds: dict[str, list[int]],
) -> dict[str, dict[int, bool]]:
    report = _load(path)
    evaluation = protocol["evaluation"]
    if report.get("phases") != [phase]:
        raise ValueError(f"{label}/{phase} summary phase drift")
    expected_contract = {
        "checkpoint": str(checkpoint.resolve()),
        "seed": int(evaluation["model_seed"]),
        "eval_num_episodes": int(evaluation["episodes_per_task"]),
        "instruction_type": evaluation["instruction_type"],
        "action_horizon": int(evaluation["action_horizon"]),
        "replan_steps": int(evaluation["replan_steps"]),
        "num_inference_steps": int(evaluation["num_inference_steps"]),
        "robotwin_camera_layout": evaluation["camera_layout"],
        "eval_seed_manifest": seed_binding["path"],
        "eval_seed_manifest_sha256": seed_binding["sha256"],
        "task_configs": {phase: evaluation["phases"][phase]},
    }
    actual = dict(report.get("contract", {}))
    for key in ("checkpoint", "eval_seed_manifest"):
        if key in actual and actual[key] is not None:
            actual[key] = str(Path(actual[key]).resolve())
    if actual != expected_contract:
        raise ValueError(
            f"Closed-loop contract drift for {label}/{phase}:\n"
            f"expected={expected_contract}\nactual={actual}"
        )
    tasks = evaluation["task_names"]
    per_task = report.get("per_task")
    if not isinstance(per_task, list) or [row.get("task_name") for row in per_task] != tasks:
        raise ValueError(f"Task order drift for {label}/{phase}")
    rate_key = f"{phase}_success_rate"
    summary_rates = {str(row["task_name"]): float(row[rate_key]) for row in per_task}
    episodes: dict[str, dict[int, bool]] = {}
    for task in tasks:
        rows = _episode_rows(path, task, int(evaluation["episodes_per_task"]))
        if set(rows) != set(frozen_seeds[task]):
            raise ValueError(f"{label}/{phase}/{task} did not replay exact frozen seeds")
        observed = sum(rows.values()) / len(rows)
        if not math.isclose(summary_rates[task], observed, abs_tol=1e-12):
            raise ValueError(f"Summary/episode disagreement for {label}/{phase}/{task}")
        episodes[task] = rows
    return episodes


def compare(args: argparse.Namespace) -> dict[str, Any]:
    protocol_path = Path(args.protocol).resolve()
    protocol = _validate_protocol(protocol_path)
    addendum_path = Path(args.addendum).resolve()
    addendum = _load(addendum_path)
    if addendum.get("format") != ADDENDUM_FORMAT:
        raise ValueError("Unexpected release-retention addendum format")
    if addendum.get("status") != "preregistered_before_release_control_evaluation":
        raise ValueError("Release-retention addendum is not preregistered")
    parent = (PROJECT_ROOT / addendum["parent_training_protocol"]["path"]).resolve()
    if parent != protocol_path or _sha256(parent) != addendum["parent_training_protocol"]["sha256"]:
        raise ValueError("Release-retention parent protocol drift")

    release_checkpoint = Path(args.release_checkpoint).resolve()
    if _sha256(release_checkpoint) != addendum["control"]["checkpoint_sha256"]:
        raise ValueError("Released ImageWAM checkpoint SHA-256 drift")
    adapted_checkpoint = (
        Path(protocol["run_layout"]["output_root"])
        / protocol["run_layout"]["run_id"]
        / "imagewam"
        / "checkpoints"
        / "weights"
        / f"{protocol['run_layout']['checkpoint_tag']}.pt"
    ).resolve()

    manifest_paths = {
        "clean": Path(args.clean_seed_manifest).resolve(),
        "random": Path(args.random_seed_manifest).resolve(),
    }
    summary_paths = {
        "clean": {
            "imagewam_release": Path(args.release_clean).resolve(),
            "imagewam_adapted": Path(args.adapted_clean).resolve(),
        },
        "random": {
            "imagewam_release": Path(args.release_random).resolve(),
            "imagewam_adapted": Path(args.adapted_random).resolve(),
        },
    }
    phases: dict[str, Any] = {}
    artifact_bindings: dict[str, Any] = {}
    for phase in ("clean", "random"):
        frozen, seed_binding = _manifest_contract(
            manifest_paths[phase], phase=phase, protocol=protocol
        )
        episodes = {
            "imagewam_release": _validate_summary(
                label="imagewam_release",
                phase=phase,
                path=summary_paths[phase]["imagewam_release"],
                checkpoint=release_checkpoint,
                protocol=protocol,
                seed_binding=seed_binding,
                frozen_seeds=frozen,
            ),
            "imagewam_adapted": _validate_summary(
                label="imagewam_adapted",
                phase=phase,
                path=summary_paths[phase]["imagewam_adapted"],
                checkpoint=adapted_checkpoint,
                protocol=protocol,
                seed_binding=seed_binding,
                frozen_seeds=frozen,
            ),
        }
        phases[phase] = {
            "raw": _raw_summary(episodes),
            "adapted_minus_release": _pairwise(
                candidate="imagewam_adapted",
                baseline="imagewam_release",
                arm_episodes=episodes,
                frozen=frozen,
            ),
        }
        artifact_bindings[phase] = {
            "seed_manifest": seed_binding,
            "summaries": {
                key: {"path": str(path), "sha256": _sha256(path)}
                for key, path in summary_paths[phase].items()
            },
        }
    return {
        "format": ADDENDUM_FORMAT,
        "status": "PASS",
        "interpretation": addendum["comparison"]["interpretation"],
        "protocol": {"path": str(protocol_path), "sha256": _sha256(protocol_path)},
        "addendum": {"path": str(addendum_path), "sha256": _sha256(addendum_path)},
        "checkpoints": {
            "imagewam_release": str(release_checkpoint),
            "imagewam_adapted": str(adapted_checkpoint),
        },
        "phases": phases,
        "artifacts": artifact_bindings,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--addendum", required=True)
    parser.add_argument("--release-checkpoint", required=True)
    parser.add_argument("--clean-seed-manifest", required=True)
    parser.add_argument("--random-seed-manifest", required=True)
    parser.add_argument("--release-clean", required=True)
    parser.add_argument("--adapted-clean", required=True)
    parser.add_argument("--release-random", required=True)
    parser.add_argument("--adapted-random", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = compare(args)
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
