#!/usr/bin/env python3
"""Fail-closed one-task compatibility audit for a preregistered fallback."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from scripts.data.audit_robotwin_geoeffect_scaleup_readiness import (
    _pilot_mask_contract,
    _raw_geometry_contract,
    _static_target_contract,
)
from scripts.geometry.export_robotwin2_official_raw import (
    OFFICIAL_TASK_NAMES,
    _episode_bounds,
)


FORMAT = "robotwin_geoeffect_fallback_pilot_v1"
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


def _verify_binding(binding: dict[str, Any]) -> Path:
    path = Path(binding["path"]).resolve()
    if not path.is_file() or path.stat().st_size != int(binding["size_bytes"]):
        raise ValueError(f"Bound file missing or changed size: {path}")
    if _sha256(path) != binding["sha256"]:
        raise ValueError(f"Bound file changed SHA-256: {path}")
    return path


def audit(args: argparse.Namespace) -> dict[str, Any]:
    failures: list[dict[str, str]] = []
    checks: dict[str, Any] = {}

    def capture(label: str, operation: Any) -> None:
        try:
            checks[label] = operation()
        except Exception as error:
            checks[label] = {"status": "FAIL", "error": str(error)}
            failures.append({"check": label, "error": str(error)})

    receipt = _load(args.archive_receipt)
    if receipt.get("format") != "robotwin_geoeffect_fallback_archive_receipt_v1":
        raise ValueError("Unexpected fallback archive receipt format")
    if receipt.get("status") != "PASS":
        raise ValueError("Fallback archive receipt is not PASS")
    if receipt.get("primary_task") != PRIMARY or receipt.get("fallback_task") != FALLBACK:
        raise ValueError("Fallback receipt task pair drift")
    if receipt.get("policy_metrics_inspected") is not False:
        raise ValueError("Fallback selection is not policy-independent")
    capture("parent_protocol_binding", lambda: str(_verify_binding(receipt["parent_protocol"])))
    capture("primary_failure_binding", lambda: str(_verify_binding(receipt["primary_failure_receipt"])))
    capture("archive_binding", lambda: str(_verify_binding(receipt["official_clean_archive"])))
    capture("pilot_replay_manifest_binding", lambda: str(_verify_binding(receipt["pilot_replay_manifest"])))

    task_index = FALLBACK["index"]
    task_name = FALLBACK["name"]
    if OFFICIAL_TASK_NAMES[task_index] != task_name:
        raise ValueError("Official RoboTwin task table drift")
    capture("target_semantics", lambda: _static_target_contract(task_name))
    capture("native_mask", lambda: _pilot_mask_contract(args.pilot_mask_root, task_index))
    starts, ends = _episode_bounds(args.dataset_root, None)
    archive_path = Path(receipt["official_clean_archive"]["path"])
    capture(
        "raw_geometry",
        lambda: _raw_geometry_contract(
            archive_path, task_index=task_index, starts=starts, ends=ends
        ),
    )
    replay_episode = (
        args.robotwin_root
        / "data"
        / task_name
        / "demo_clean_target_mask_pilot"
        / "data"
        / "episode0.hdf5"
    )
    capture(
        "native_replay_episode",
        lambda: {
            "status": "PASS"
            if replay_episode.is_file() and replay_episode.stat().st_size > 0
            else (_ for _ in ()).throw(FileNotFoundError(replay_episode)),
            "path": str(replay_episode.resolve()),
            "size_bytes": replay_episode.stat().st_size,
        },
    )
    return {
        "format": FORMAT,
        "status": "PASS" if not failures else "FAIL",
        "selection_basis": "preregistered_before_policy_training_or_resolved_evaluation",
        "policy_metrics_inspected": False,
        "primary_task": PRIMARY,
        "fallback_task": FALLBACK,
        "archive_receipt": str(args.archive_receipt.resolve()),
        "checks": checks,
        "failures": failures,
        "failure_taxonomy": sorted(
            {
                {
                    "target_semantics": "target_semantic_failure",
                    "native_mask": "mask_or_rgb_alignment_failure",
                    "raw_geometry": "calibration_or_frame_alignment_failure",
                    "native_replay_episode": "simulator_replay_failure",
                }.get(row["check"], "provenance_binding_failure")
                for row in failures
            }
        ),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-receipt", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--pilot-mask-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    args = _parser().parse_args()
    report = audit(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(json.dumps(report, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
