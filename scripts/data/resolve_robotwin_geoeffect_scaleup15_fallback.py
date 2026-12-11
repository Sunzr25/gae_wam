#!/usr/bin/env python3
"""Resolve one preregistered RoboTwin fallback after a strict pilot passes."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from scripts.geometry.export_robotwin2_official_raw import OFFICIAL_TASK_NAMES


PRIMARY = {"index": 11, "name": "lift_pot"}
FALLBACK = {"index": 25, "name": "place_can_basket"}


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bound(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def resolve(args: argparse.Namespace) -> dict[str, Any]:
    parent_scaleup = _load(args.parent_scaleup)
    parent_sidecar = _load(args.parent_sidecar)
    failure = _load(args.primary_failure)
    archive = _load(args.archive_receipt)
    pilot = _load(args.pilot_report)
    if parent_scaleup.get("format") != "robotwin_geoeffect_scaleup_v1":
        raise ValueError("Unexpected parent scale-up protocol")
    if parent_sidecar.get("format") != "robotwin_geoeffect_scaleup_sidecars_v1":
        raise ValueError("Unexpected parent sidecar protocol")
    if (
        parent_scaleup["development_15"]["fallbacks_by_primary_task"].get("lift_pot")
        != "place_can_basket"
    ):
        raise ValueError("Fallback pair was not preregistered")
    if (
        failure.get("status") != "FAIL"
        or failure.get("task") != PRIMARY
        or failure.get("summary", {}).get("failed_episodes", 0) <= 0
    ):
        raise ValueError("Primary failure denominator is invalid")
    if (
        archive.get("status") != "PASS"
        or archive.get("primary_task") != PRIMARY
        or archive.get("fallback_task") != FALLBACK
        or archive.get("policy_metrics_inspected") is not False
    ):
        raise ValueError("Fallback archive receipt is invalid")
    if (
        pilot.get("format") != "robotwin_geoeffect_fallback_pilot_v1"
        or pilot.get("status") != "PASS"
        or pilot.get("primary_task") != PRIMARY
        or pilot.get("fallback_task") != FALLBACK
        or pilot.get("policy_metrics_inspected") is not False
    ):
        raise ValueError("Fallback pilot did not pass independently of policy metrics")

    indices = [
        FALLBACK["index"] if int(index) == PRIMARY["index"] else int(index)
        for index in parent_sidecar["dataset"]["task_indices"]
    ]
    indices = sorted(indices)
    if len(indices) != 15 or len(set(indices)) != 15:
        raise ValueError("Resolved development set is not 15 unique tasks")
    names = [OFFICIAL_TASK_NAMES[index] for index in indices]
    dataset = dict(parent_sidecar["dataset"])
    dataset["task_indices"] = indices
    dataset["task_names"] = names
    return {
        "format": "robotwin_geoeffect_scaleup_sidecars_resolved_v2",
        "status": "resolved_after_preregistered_fallback_pilot_pass_before_full_collection",
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "parent_protocol": str(args.parent_scaleup.resolve()),
        "purpose": (
            "Replace the RGB-incompatible lift_pot primary with its preregistered "
            "place_can_basket fallback while retaining the complete failure denominator."
        ),
        "resolution": {
            "primary_task": PRIMARY,
            "fallback_task": FALLBACK,
            "trigger": "full_replay_rgb_alignment_failure",
            "policy_metrics_inspected": False,
            "task_count_preserved": True,
            "parent_scaleup_protocol": _bound(args.parent_scaleup),
            "parent_sidecar_protocol": _bound(args.parent_sidecar),
            "primary_failure_receipt": _bound(args.primary_failure),
            "fallback_archive_receipt": _bound(args.archive_receipt),
            "fallback_pilot_report": _bound(args.pilot_report),
        },
        "dataset": dataset,
        "geometry_teacher": parent_sidecar["geometry_teacher"],
        "guardrails": {
            **parent_sidecar["guardrails"],
            "fallback_pair_must_match_parent_preregistration": True,
            "fallback_pilot_must_pass_before_full_collection": True,
            "primary_failure_denominator_retained": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-scaleup", type=Path, required=True)
    parser.add_argument("--parent-sidecar", type=Path, required=True)
    parser.add_argument("--primary-failure", type=Path, required=True)
    parser.add_argument("--archive-receipt", type=Path, required=True)
    parser.add_argument("--pilot-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    value = resolve(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(json.dumps(value, indent=2))


if __name__ == "__main__":
    main()
