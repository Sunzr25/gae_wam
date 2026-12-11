#!/usr/bin/env python3
"""Fail closed on Mask-ImageWAM -> Mask+EpipolarFusion config drift."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf


ALLOWED = (
    "output_dir",
    "wandb.name",
    "cross_view_fusion_learning_rate",
    "data.train.processor.geometry_sidecar_dir",
    "data.train.processor.geometry_required",
    "model.cross_view_fusion",
)


OPTIONAL_NULL_COMPAT = (
    "geometry_alignment_learning_rate",
)


def _load(path: Path) -> dict[str, Any]:
    value = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(value, dict):
        raise ValueError(f"Resolved config must be a mapping: {path}")
    return value


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if not isinstance(value, dict):
        return {prefix: value}
    output: dict[str, Any] = {}
    for key, child in value.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        output.update(_flatten(child, name))
    return output


def _allowed(name: str) -> bool:
    return any(name == prefix or name.startswith(prefix + ".") for prefix in ALLOWED)


def _require(value: dict[str, Any], path: str, expected: Any) -> None:
    current: Any = value
    for component in path.split("."):
        if not isinstance(current, dict) or component not in current:
            raise ValueError(f"Missing required contract key: {path}")
        current = current[component]
    if current != expected:
        raise ValueError(f"Contract mismatch for {path}: {current!r} != {expected!r}")


def audit(mask_path: Path, fusion_path: Path) -> dict[str, Any]:
    mask = _load(mask_path)
    fusion = _load(fusion_path)
    left = _flatten(mask)
    right = _flatten(fusion)
    missing = object()
    differences = []
    for name in sorted(set(left) | set(right)):
        if _allowed(name):
            continue
        before = left.get(name, missing)
        after = right.get(name, missing)
        if name in OPTIONAL_NULL_COMPAT and (
            (before is missing and after is None)
            or (after is missing and before is None)
        ):
            continue
        if before != after:
            differences.append(
                {
                    "key": name,
                    "mask": "<missing>" if before is missing else before,
                    "fusion": "<missing>" if after is missing else after,
                }
            )
    if differences:
        raise ValueError(
            "Mask and EpipolarFusion runs have unexpected drift: "
            f"{differences[:20]}"
        )
    _require(fusion, "model.mask_enabled", True)
    _require(fusion, "model.mask_dropout_prob", 0.5)
    _require(fusion, "model.cross_view_fusion.enabled", True)
    _require(
        fusion,
        "model.cross_view_fusion.fusion_type",
        "target_epipolar_attention_v1",
    )
    _require(fusion, "model.cross_view_fusion.block_type", "single")
    _require(fusion, "model.cross_view_fusion.layer", 9)
    _require(fusion, "model.cross_view_fusion.use_ray_encoding", True)
    _require(fusion, "data.train.processor.geometry_required", True)
    _require(fusion, "cross_view_fusion_learning_rate", 1.0e-4)
    return {
        "schema_version": 1,
        "audit": "mask_epipolar_fusion_training_contract",
        "status": "PASS",
        "mask_config": str(mask_path.resolve()),
        "fusion_config": str(fusion_path.resolve()),
        "mask_sha256": hashlib.sha256(mask_path.read_bytes()).hexdigest(),
        "fusion_sha256": hashlib.sha256(fusion_path.read_bytes()).hexdigest(),
        "allowed_differences": list(ALLOWED),
        "optional_null_schema_compatibility": list(OPTIONAL_NULL_COMPAT),
        "unexpected_difference_count": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--fusion", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.mask, args.fusion)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
