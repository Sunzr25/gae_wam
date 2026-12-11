#!/usr/bin/env python3
"""Validate and summarize matched RGB/Mask-ImageWAM endpoint audits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Endpoint audit does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("audit") != "flux2_mask_imagewam_heldout_endpoint":
        raise ValueError(f"Not a Mask-ImageWAM endpoint audit: {path}")
    return payload


def _assert_matched(rgb: dict[str, Any], candidate: dict[str, Any], name: str) -> None:
    for key in (
        "heldout_dataset_size",
        "heldout_indices",
        "num_samples",
        "num_inference_steps",
        "selection_seed",
        "selection_strategy",
        "selection_candidates_screened",
        "calibrated_geometry",
        "geometry_sidecar_override",
    ):
        if rgb.get(key) != candidate.get(key):
            raise ValueError(
                f"{name} audit is not matched to RGB for {key}: "
                f"{candidate.get(key)!r} != {rgb.get(key)!r}."
            )


def _metric_delta(
    candidate: dict[str, Any],
    reference: dict[str, Any],
    *,
    reference_label: str = "rgb",
    candidate_label: str = "candidate",
) -> dict[str, Any]:
    higher_is_better = {
        "rgb_psnr",
        "rgb_ssim",
        "future_mask_iou",
        "future_mask_dice",
        "predicted_mask_probe_support",
        "predicted_mask_all_view_probe_support",
    }
    lower_is_better = {
        "target_mask_region_rgb_mae",
        "target_mask_region_rgb_rmse",
        "background_rgb_mae",
        "background_rgb_rmse",


        "cross_view_residual_disagreement_l1",
    }
    result: dict[str, Any] = {}
    for name in sorted(higher_is_better | lower_is_better):
        base_value = reference["metrics"].get(name)
        candidate_value = candidate["metrics"].get(name)
        raw_delta = None
        improvement = None
        if base_value is not None and candidate_value is not None:
            raw_delta = float(candidate_value) - float(base_value)
            improvement = raw_delta if name in higher_is_better else -raw_delta
        result[name] = {
            reference_label: base_value,
            candidate_label: candidate_value,
            f"raw_delta_{candidate_label}_minus_{reference_label}": raw_delta,
            "improvement_positive": improvement,
        }
    return result


def compare(
    rgb_path: Path,
    mask_path: Path,
    future_path: Path | None,
    geoalign_path: Path | None,
    mask_oracle_path: Path | None = None,
    geoalign_oracle_path: Path | None = None,
    fusion_path: Path | None = None,
    fusion_oracle_path: Path | None = None,
) -> dict[str, Any]:
    rgb = _load(rgb_path)
    mask = _load(mask_path)
    _assert_matched(rgb, mask, "mask")
    if rgb.get("mask_provider") != "none":
        raise ValueError("RGB audit must explicitly use mask_provider=none.")
    if mask.get("mask_provider") != "none":
        raise ValueError(
            "Primary Mask-ImageWAM audit must use mask_provider=none; a dataset "
            "current mask is an oracle diagnostic, not the matched baseline result."
        )
    report: dict[str, Any] = {
        "schema_version": 2,
        "audit": "mask_imagewam_matched_endpoint_comparison",
        "heldout_indices": rgb["heldout_indices"],
        "rgb_report": str(rgb_path.resolve()),
        "mask_report": str(mask_path.resolve()),
        "primary_inference_contract": "mask_free",
        "mask_vs_rgb": _metric_delta(mask, rgb),
        "mask_future_metrics": {
            name: mask["metrics"].get(name)
            for name in ("future_mask_iou", "future_mask_dice")
        },
        "calibrated_geometry_contract": {
            "teacher": "sparse_mask_visual_hull",
            "primary_metric": "cross_view_residual_disagreement_l1",
            "direction": "lower_is_better",
            "note": (
                "Raw cross-view RGB equality is appearance-confounded; the primary "
                "metric compares prediction residuals at matched 3D probes."
            ),
            "rgb_valid_fraction": rgb["metrics"].get(
                "geometry_teacher_valid_fraction"
            ),
            "mask_valid_fraction": mask["metrics"].get(
                "geometry_teacher_valid_fraction"
            ),
        },
    }
    if mask_oracle_path is not None:
        mask_oracle = _load(mask_oracle_path)
        _assert_matched(rgb, mask_oracle, "mask-current-mask-oracle")
        if mask_oracle.get("mask_provider") != "dataset":
            raise ValueError(
                "Mask current-mask oracle audit must use mask_provider=dataset."
            )
        report.update(
            mask_oracle_report=str(mask_oracle_path.resolve()),
            mask_oracle_vs_mask_free=_metric_delta(
                mask_oracle,
                mask,
                reference_label="mask_free",
                candidate_label="current_mask_oracle",
            ),
        )
    if future_path is not None:
        future = _load(future_path)
        _assert_matched(rgb, future, "future-mask-only")
        if future.get("mask_provider") != "none":
            raise ValueError("Future-mask-only audit must use mask_provider=none.")
        report.update(
            future_report=str(future_path.resolve()),
            future_vs_rgb=_metric_delta(future, rgb),
            future_mask_metrics={
                name: future["metrics"].get(name)
                for name in ("future_mask_iou", "future_mask_dice")
            },
        )
    if geoalign_path is not None:
        geoalign = _load(geoalign_path)
        _assert_matched(rgb, geoalign, "geoalign")
        if geoalign.get("mask_provider") != "none":
            raise ValueError(
                "Primary Mask+GeoAlign audit must use mask_provider=none."
            )
        report.update(
            geoalign_report=str(geoalign_path.resolve()),
            geoalign_vs_rgb=_metric_delta(geoalign, rgb),
            geoalign_vs_mask=_metric_delta(
                geoalign,
                mask,
                reference_label="mask",
                candidate_label="geoalign",
            ),
            geoalign_future_metrics={
                name: geoalign["metrics"].get(name)
                for name in (
                    "future_mask_iou",
                    "future_mask_dice",
                    "predicted_mask_probe_support",
                    "predicted_mask_all_view_probe_support",
                )
            },
        )
        report["calibrated_geometry_contract"]["geoalign_valid_fraction"] = (
            geoalign["metrics"].get("geometry_teacher_valid_fraction")
        )
    if geoalign_oracle_path is not None:
        if geoalign_path is None:
            raise ValueError("--geoalign-oracle requires --geoalign.")
        geoalign_oracle = _load(geoalign_oracle_path)
        _assert_matched(rgb, geoalign_oracle, "geoalign-current-mask-oracle")
        if geoalign_oracle.get("mask_provider") != "dataset":
            raise ValueError(
                "GeoAlign current-mask oracle audit must use mask_provider=dataset."
            )
        report.update(
            geoalign_oracle_report=str(geoalign_oracle_path.resolve()),
            geoalign_oracle_vs_mask_free=_metric_delta(
                geoalign_oracle,
                geoalign,
                reference_label="geoalign_mask_free",
                candidate_label="geoalign_current_mask_oracle",
            ),
        )
    if fusion_path is not None:
        fusion = _load(fusion_path)
        _assert_matched(rgb, fusion, "epipolar-fusion")
        if fusion.get("mask_provider") != "none":
            raise ValueError(
                "Primary Mask+EpipolarFusion audit must use mask_provider=none."
            )
        report.update(
            epipolar_fusion_report=str(fusion_path.resolve()),
            epipolar_fusion_vs_rgb=_metric_delta(fusion, rgb),
            epipolar_fusion_vs_mask=_metric_delta(
                fusion,
                mask,
                reference_label="mask",
                candidate_label="epipolar_fusion",
            ),
        )
    if fusion_oracle_path is not None:
        if fusion_path is None:
            raise ValueError("--fusion-oracle requires --fusion.")
        fusion_oracle = _load(fusion_oracle_path)
        _assert_matched(rgb, fusion_oracle, "epipolar-fusion-current-mask-oracle")
        if fusion_oracle.get("mask_provider") != "dataset":
            raise ValueError(
                "EpipolarFusion current-mask audit must use mask_provider=dataset."
            )
        report.update(
            epipolar_fusion_oracle_report=str(fusion_oracle_path.resolve()),
            epipolar_fusion_oracle_vs_mask_oracle=(
                None
                if mask_oracle_path is None
                else _metric_delta(
                    fusion_oracle,
                    _load(mask_oracle_path),
                    reference_label="mask_current_mask_oracle",
                    candidate_label="epipolar_fusion_current_mask_oracle",
                )
            ),
            epipolar_fusion_oracle_vs_mask_free=_metric_delta(
                fusion_oracle,
                _load(fusion_path),
                reference_label="fusion_mask_free",
                candidate_label="fusion_current_mask_oracle",
            ),
        )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--mask-oracle", type=Path)
    parser.add_argument("--future", type=Path)
    parser.add_argument("--geoalign", type=Path)
    parser.add_argument("--geoalign-oracle", type=Path)
    parser.add_argument("--fusion", type=Path)
    parser.add_argument("--fusion-oracle", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(
        args.rgb,
        args.mask,
        args.future,
        args.geoalign,
        args.mask_oracle,
        args.geoalign_oracle,
        args.fusion,
        args.fusion_oracle,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
