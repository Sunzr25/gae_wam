#!/usr/bin/env python3
"""Exact-seed comparison of action-conditioned and plain ImageWAM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from compare_robotwin_geoeffect_scaleup15_release_retention import (
    _episode_rows,
    _validate_summary,
)
from compare_robotwin_geoeffect_scaleup15_threeway import (
    _load,
    _manifest_contract,
    _pairwise,
    _raw_summary,
    _sha256,
    _validate_protocol,
)


REPORT_FORMAT = "robotwin_action_conditioned_imagewam_comparison_v1"


def _validate_action_conditioned_config(path: Path) -> dict[str, Any]:
    import yaml

    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    model = value.get("model", {})
    action_conditioned = model.get("action_conditioned_edit", {})
    expected = {
        "enabled": True,
        "architecture_version": "clean_action_kv_v1",
        "clean_action_timestep": 0.0,
    }
    if action_conditioned != expected:
        raise ValueError(
            "Candidate is not the frozen clean-action conditioning contract: "
            f"expected={expected}, actual={action_conditioned}"
        )
    if bool(model.get("mask_enabled", False)):
        raise ValueError("Action-conditioned attribution arm must not enable masks")
    for module_name in (
        "target_module",
        "geometry_alignment",
        "cross_view_fusion",
        "geometric_effect",
    ):
        if bool(model.get(module_name, {}).get("enabled", False)):
            raise ValueError(
                f"Action-conditioned attribution arm must not enable {module_name}"
            )
    return value


def compare(args: argparse.Namespace) -> dict[str, Any]:
    protocol_path = Path(args.protocol).resolve()
    protocol = _validate_protocol(protocol_path)
    candidate_config_path = Path(args.candidate_config).resolve()
    _validate_action_conditioned_config(candidate_config_path)

    checkpoints = {
        "imagewam": Path(args.baseline_checkpoint).resolve(),
        "action_conditioned_imagewam": Path(args.candidate_checkpoint).resolve(),
    }
    manifests = {
        "clean": Path(args.clean_seed_manifest).resolve(),
        "random": Path(args.random_seed_manifest).resolve(),
    }
    summaries = {
        "clean": {
            "imagewam": Path(args.baseline_clean).resolve(),
            "action_conditioned_imagewam": Path(args.candidate_clean).resolve(),
        },
        "random": {
            "imagewam": Path(args.baseline_random).resolve(),
            "action_conditioned_imagewam": Path(args.candidate_random).resolve(),
        },
    }

    phase_reports: dict[str, Any] = {}
    artifact_bindings: dict[str, Any] = {}
    for phase in ("clean", "random"):
        frozen, seed_binding = _manifest_contract(
            manifests[phase], phase=phase, protocol=protocol
        )
        episodes = {
            label: _validate_summary(
                label=label,
                phase=phase,
                path=summaries[phase][label],
                checkpoint=checkpoints[label],
                protocol=protocol,
                seed_binding=seed_binding,
                frozen_seeds=frozen,
            )
            for label in ("imagewam", "action_conditioned_imagewam")
        }
        phase_reports[phase] = {
            "raw": _raw_summary(episodes),
            "action_conditioned_minus_imagewam": _pairwise(
                candidate="action_conditioned_imagewam",
                baseline="imagewam",
                arm_episodes=episodes,
                frozen=frozen,
            ),
        }
        artifact_bindings[phase] = {
            "seed_manifest": seed_binding,
            "summaries": {
                label: {
                    "path": str(path),
                    "sha256": _sha256(path),
                }
                for label, path in summaries[phase].items()
            },
        }

    return {
        "format": REPORT_FORMAT,
        "status": "PASS",
        "claim_boundary": (
            "SelfWAM-style clean-action conditioning without robot self-mask; "
            "this is not a reproduction of full SelfWAM."
        ),
        "protocol": {
            "path": str(protocol_path),
            "sha256": _sha256(protocol_path),
        },
        "candidate_config": {
            "path": str(candidate_config_path),
            "sha256": _sha256(candidate_config_path),
        },
        "checkpoints": {
            label: {"path": str(path), "sha256": _sha256(path)}
            for label, path in checkpoints.items()
        },
        "phases": phase_reports,
        "artifacts": artifact_bindings,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--candidate-config", required=True)
    parser.add_argument("--baseline-checkpoint", required=True)
    parser.add_argument("--candidate-checkpoint", required=True)
    parser.add_argument("--clean-seed-manifest", required=True)
    parser.add_argument("--random-seed-manifest", required=True)
    parser.add_argument("--baseline-clean", required=True)
    parser.add_argument("--candidate-clean", required=True)
    parser.add_argument("--baseline-random", required=True)
    parser.add_argument("--candidate-random", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = compare(args)
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
