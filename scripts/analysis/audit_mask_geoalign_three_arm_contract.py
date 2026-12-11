#!/usr/bin/env python3
"""Fail-closed config audit for RGB -> Mask -> Mask+GeoAlign short proofs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf


_RGB_TO_MASK_ALLOWED = (
    "output_dir",
    "wandb.name",
    "model.loss.lambda_mask",
    "model.mask_enabled",
    "model.mask_dropout_prob",
)
_MASK_TO_GEO_ALLOWED = (
    "output_dir",
    "wandb.name",
    "geometry_alignment_learning_rate",
    "data.train.processor.geometry_sidecar_dir",
    "data.train.processor.geometry_required",
    "model.geometry_alignment",
)


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Resolved config does not exist: {path}")
    value = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(value, dict):
        raise ValueError(f"Resolved config must be a mapping: {path}")
    return value


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if not isinstance(value, dict):
        return {prefix: value}
    result: dict[str, Any] = {}
    for key, child in value.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        result.update(_flatten(child, name))
    return result


def _allowed(name: str, prefixes: tuple[str, ...]) -> bool:
    return any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)


def _unexpected_differences(
    reference: dict[str, Any],
    candidate: dict[str, Any],
    *,
    allowed_prefixes: tuple[str, ...],
) -> list[dict[str, Any]]:
    reference_flat = _flatten(reference)
    candidate_flat = _flatten(candidate)
    missing = object()
    differences = []
    for name in sorted(set(reference_flat) | set(candidate_flat)):
        if _allowed(name, allowed_prefixes):
            continue
        left = reference_flat.get(name, missing)
        right = candidate_flat.get(name, missing)
        if left != right:
            differences.append(
                {
                    "key": name,
                    "reference": "<missing>" if left is missing else left,
                    "candidate": "<missing>" if right is missing else right,
                }
            )
    return differences


def _require(mapping: dict[str, Any], path: str, expected: Any) -> None:
    value: Any = mapping
    for component in path.split("."):
        if not isinstance(value, dict) or component not in value:
            raise ValueError(f"Required contract key is missing: {path}")
        value = value[component]
    if value != expected:
        raise ValueError(f"Contract mismatch for {path}: {value!r} != {expected!r}")


def audit(rgb_path: Path, mask_path: Path, geo_path: Path | None) -> dict[str, Any]:
    rgb = _load(rgb_path)
    mask = _load(mask_path)
    rgb_mask_differences = _unexpected_differences(
        rgb,
        mask,
        allowed_prefixes=_RGB_TO_MASK_ALLOWED,
    )
    if rgb_mask_differences:
        raise ValueError(
            "RGB and Mask baselines have unexpected contract differences: "
            f"{rgb_mask_differences[:20]}"
        )
    _require(rgb, "model.loss.lambda_video", 0.5)
    _require(rgb, "model.loss.lambda_action", 1.0)
    _require(mask, "model.loss.lambda_mask", 0.5)
    _require(mask, "model.mask_enabled", True)
    _require(mask, "model.mask_dropout_prob", 0.5)

    report: dict[str, Any] = {
        "schema_version": 1,
        "audit": "mask_geoalign_three_arm_training_contract",
        "status": "PASS",
        "rgb_config": str(rgb_path.resolve()),
        "mask_config": str(mask_path.resolve()),
        "rgb_config_sha256": hashlib.sha256(rgb_path.read_bytes()).hexdigest(),
        "mask_config_sha256": hashlib.sha256(mask_path.read_bytes()).hexdigest(),
        "rgb_to_mask_allowed_differences": list(_RGB_TO_MASK_ALLOWED),
        "rgb_to_mask_unexpected_difference_count": 0,
        "geo_config": None,
    }
    if geo_path is None:
        return report

    geo = _load(geo_path)
    mask_geo_differences = _unexpected_differences(
        mask,
        geo,
        allowed_prefixes=_MASK_TO_GEO_ALLOWED,
    )
    if mask_geo_differences:
        raise ValueError(
            "Mask and Mask+GeoAlign have unexpected contract differences: "
            f"{mask_geo_differences[:20]}"
        )
    _require(geo, "model.mask_enabled", True)
    _require(geo, "model.mask_dropout_prob", 0.5)
    _require(geo, "model.geometry_alignment.enabled", True)
    _require(
        geo,
        "model.geometry_alignment.teacher_type",
        "mask_visual_hull_fourier_v1",
    )
    _require(geo, "model.geometry_alignment.loss_weight", 0.02)
    _require(
        geo,
        "model.geometry_alignment.global_weighted_mean_enabled",
        True,
    )
    _require(geo, "data.train.processor.geometry_required", True)
    _require(geo, "geometry_alignment_learning_rate", 1.0e-4)
    report.update(
        geo_config=str(geo_path.resolve()),
        geo_config_sha256=hashlib.sha256(geo_path.read_bytes()).hexdigest(),
        mask_to_geo_allowed_differences=list(_MASK_TO_GEO_ALLOWED),
        mask_to_geo_unexpected_difference_count=0,
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--geo", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.rgb, args.mask, args.geo)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
