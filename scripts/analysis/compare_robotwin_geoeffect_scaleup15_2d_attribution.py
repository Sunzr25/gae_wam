#!/usr/bin/env python3
"""Compare resolved RoboTwin-15 GeoEffect-3D, matched 2D effect, and Mask arms."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analysis import compare_robotwin_geoeffect_scaleup15_threeway as base


PHASES = ("clean", "random")
ARMS = ("mask_imagewam", "geoeffect_2d_imagewam", "geoeffect_imagewam")
PAIR_SPECS = {
    "primary_3d_minus_2d": ("geoeffect_imagewam", "geoeffect_2d_imagewam"),
    "secondary_2d_minus_mask": ("geoeffect_2d_imagewam", "mask_imagewam"),
    "reference_3d_minus_mask": ("geoeffect_imagewam", "mask_imagewam"),
}


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve(raw: str | Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _validate_attribution_protocol(path: Path) -> tuple[dict[str, Any], Path, dict[str, Any]]:
    protocol = _load(path)
    if protocol.get("format") != "robotwin_geoeffect_scaleup15_2d_attribution_v1":
        raise ValueError("Unexpected 2D-attribution protocol format")
    if protocol.get("status") != "preregistered_before_2d_training":
        raise ValueError("2D-attribution protocol is not preregistered")
    parent_binding = protocol["parent_training_protocol"]
    parent_path = _resolve(parent_binding["path"])
    if _sha256(parent_path) != parent_binding["sha256"]:
        raise ValueError("Parent resolved protocol SHA-256 drift")
    parent = base._validate_protocol(parent_path)
    if protocol["dataset_contract"]["task_names"] != parent["dataset"]["task_names"]:
        raise ValueError("2D-attribution task order differs from parent")
    if protocol["dataset_contract"]["task_indices"] != parent["dataset"]["task_indices"]:
        raise ValueError("2D-attribution task indices differ from parent")
    if int(protocol["training_contract"]["optimizer_steps"]) != int(
        parent["training"]["steps"]
    ):
        raise ValueError("2D-attribution step budget differs from parent")
    return protocol, parent_path, parent


def _joint_report(
    phase_episodes: dict[str, dict[str, dict[str, dict[int, bool]]]],
    frozen: dict[str, dict[str, list[int]]],
    tasks: list[str],
) -> dict[str, Any]:
    joint_episodes: dict[str, dict[str, dict[int, bool]]] = {arm: {} for arm in ARMS}
    joint_frozen: dict[str, list[int]] = {}
    for phase_index, phase in enumerate(PHASES):
        for task in tasks:
            joint_task = f"{phase}:{task}"
            ordered = frozen[phase][task]
            encoded = [(phase_index + 1) * 10_000_000 + seed for seed in ordered]
            joint_frozen[joint_task] = encoded
            for arm in ARMS:
                joint_episodes[arm][joint_task] = {
                    encoded_seed: phase_episodes[phase][arm][task][seed]
                    for encoded_seed, seed in zip(encoded, ordered, strict=True)
                }
    return {
        "raw": base._raw_summary(joint_episodes),
        "pairwise": {
            label: base._pairwise(
                candidate=candidate,
                baseline=baseline,
                arm_episodes=joint_episodes,
                frozen=joint_frozen,
            )
            for label, (candidate, baseline) in PAIR_SPECS.items()
        },
        "interpretation": "Secondary aggregate; clean and randomized phase-specific comparisons remain primary.",
    }


def compare(args: argparse.Namespace) -> dict[str, Any]:
    attribution, parent_path, parent = _validate_attribution_protocol(
        args.attribution_protocol.resolve()
    )
    parent_contract = _load(args.parent_training_contract.resolve())
    if parent_contract.get("status") != "PASS" or parent_contract.get(
        "training_completion", {}
    ).get("status") != "PASS":
        raise ValueError("Parent three-way training contract is not complete")
    two_d_contract = _load(args.two_d_training_contract.resolve())
    if two_d_contract.get("status") != "PASS":
        raise ValueError("2D training contract is not PASS")
    expected_binding = {
        "path": str(args.attribution_protocol.resolve()),
        "sha256": _sha256(args.attribution_protocol.resolve()),
    }
    if two_d_contract.get("attribution_protocol") != expected_binding:
        raise ValueError("2D training contract binds a different attribution protocol")
    if int(two_d_contract.get("global_step", -1)) != int(
        parent["training"]["primary_checkpoint_step"]
    ):
        raise ValueError("2D checkpoint step drift")

    manifest_paths = {
        "clean": args.clean_seed_manifest.resolve(),
        "random": args.random_seed_manifest.resolve(),
    }
    summary_paths = {
        phase: {
            "mask_imagewam": getattr(args, f"mask_{phase}").resolve(),
            "geoeffect_2d_imagewam": getattr(args, f"geoeffect_2d_{phase}").resolve(),
            "geoeffect_imagewam": getattr(args, f"geoeffect_3d_{phase}").resolve(),
        }
        for phase in PHASES
    }
    frozen: dict[str, dict[str, list[int]]] = {}
    bindings: dict[str, dict[str, str]] = {}
    phase_episodes: dict[str, dict[str, dict[str, dict[int, bool]]]] = {}
    phase_reports: dict[str, Any] = {}
    for phase in PHASES:
        frozen[phase], bindings[phase] = base._manifest_contract(
            manifest_paths[phase], phase=phase, protocol=parent
        )
        phase_episodes[phase] = {}
        for arm in ARMS:
            phase_episodes[phase][arm], _ = base._validate_summary(
                arm=arm,
                phase=phase,
                path=summary_paths[phase][arm],
                protocol=parent,
                seed_binding=bindings[phase],
                frozen_seeds=frozen[phase],
            )
        phase_reports[phase] = {
            "raw": base._raw_summary(phase_episodes[phase]),
            "pairwise": {
                label: base._pairwise(
                    candidate=candidate,
                    baseline=baseline,
                    arm_episodes=phase_episodes[phase],
                    frozen=frozen[phase],
                )
                for label, (candidate, baseline) in PAIR_SPECS.items()
            },
        }

    return {
        "format": "robotwin_geoeffect_scaleup15_2d_attribution_comparison_v1",
        "status": "COMPLETE",
        "attribution_protocol": {
            "path": str(args.attribution_protocol.resolve()),
            "sha256": _sha256(args.attribution_protocol.resolve()),
        },
        "parent_protocol": {"path": str(parent_path), "sha256": _sha256(parent_path)},
        "parent_training_contract": {
            "path": str(args.parent_training_contract.resolve()),
            "sha256": _sha256(args.parent_training_contract.resolve()),
        },
        "two_d_training_contract": {
            "path": str(args.two_d_training_contract.resolve()),
            "sha256": _sha256(args.two_d_training_contract.resolve()),
        },
        "checkpoint_step": int(parent["training"]["primary_checkpoint_step"]),
        "frozen_seed_manifests": bindings,
        "phases": phase_reports,
        "joint_secondary": _joint_report(
            phase_episodes, frozen, list(parent["evaluation"]["task_names"])
        ),
        "summaries": {
            phase: {arm: str(path) for arm, path in paths.items()}
            for phase, paths in summary_paths.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attribution-protocol", type=Path, required=True)
    parser.add_argument("--parent-training-contract", type=Path, required=True)
    parser.add_argument("--two-d-training-contract", type=Path, required=True)
    parser.add_argument("--clean-seed-manifest", type=Path, required=True)
    parser.add_argument("--random-seed-manifest", type=Path, required=True)
    for phase in PHASES:
        parser.add_argument(f"--mask-{phase}", type=Path, required=True)
        parser.add_argument(f"--geoeffect-2d-{phase}", type=Path, required=True)
        parser.add_argument(f"--geoeffect-3d-{phase}", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
