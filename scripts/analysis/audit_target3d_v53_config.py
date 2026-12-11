#!/usr/bin/env python3
"""Verify that V5.3 differs from the canonical V5.2 smoke only by its fix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


ALLOWED_DIFFERENCES = {
    "model.target_module.target_action_global_masked_mean_enabled",
    "output_dir",
    "wandb.name",
}
_MISSING = object()


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        flattened: dict[str, Any] = {}
        for key in sorted(value):
            path = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(_flatten(value[key], path))
        return flattened
    return {prefix: value}


def compare(reference_path: Path, candidate_path: Path) -> dict[str, Any]:
    reference = yaml.safe_load(reference_path.read_text(encoding="utf-8"))
    candidate = yaml.safe_load(candidate_path.read_text(encoding="utf-8"))
    if not isinstance(reference, dict) or not isinstance(candidate, dict):
        raise ValueError("Both resolved configs must contain YAML mappings.")
    reference_flat = _flatten(reference)
    candidate_flat = _flatten(candidate)
    differences = []
    for path in sorted(set(reference_flat) | set(candidate_flat)):
        reference_value = reference_flat.get(path, _MISSING)
        candidate_value = candidate_flat.get(path, _MISSING)
        if reference_value == candidate_value:
            continue
        differences.append(
            {
                "path": path,
                "allowed": path in ALLOWED_DIFFERENCES,
                "reference": (
                    "<missing>" if reference_value is _MISSING else reference_value
                ),
                "candidate": (
                    "<missing>" if candidate_value is _MISSING else candidate_value
                ),
            }
        )

    flag_path = "model.target_module.target_action_global_masked_mean_enabled"
    flag_enabled = candidate_flat.get(flag_path) is True
    flag_differences = [
        item for item in differences if item["path"] == flag_path
    ]
    flag_reference = (
        flag_differences[0]["reference"]
        if len(flag_differences) == 1
        else None
    )
    flag_transition_valid = (
        len(flag_differences) == 1
        and flag_differences[0]["candidate"] is True
        and (flag_reference is False or flag_reference == "<missing>")
    )
    unexpected = [item for item in differences if not item["allowed"]]
    status = (
        "PASS"
        if flag_enabled and flag_transition_valid and not unexpected
        else "FAIL"
    )
    return {
        "schema_version": 1,
        "status": status,
        "reference_config": str(reference_path.resolve()),
        "candidate_config": str(candidate_path.resolve()),
        "required_flag_enabled": flag_enabled,
        "required_flag_transition_valid": flag_transition_valid,
        "allowed_difference_paths": sorted(ALLOWED_DIFFERENCES),
        "differences": differences,
        "unexpected_differences": unexpected,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = compare(args.reference, args.candidate)
    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
