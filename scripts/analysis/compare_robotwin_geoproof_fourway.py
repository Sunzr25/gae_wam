#!/usr/bin/env python3
"""Compare the four matched RoboTwin GeoProof endpoint audits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scripts.analysis.compare_mask_imagewam_endpoint_audits import (
    _assert_matched,
    _load,
    _metric_delta,
)


def compare(
    *,
    imagewam_path: Path,
    mask_path: Path,
    target3d_path: Path,
    geoalign_path: Path,
    mask_oracle_path: Path | None,
    target3d_oracle_path: Path | None,
    geoalign_oracle_path: Path | None,
) -> dict[str, Any]:
    reports = {
        "imagewam": _load(imagewam_path),
        "mask_imagewam": _load(mask_path),
        "target3d_v54_imagewam": _load(target3d_path),
        "geoalign_imagewam": _load(geoalign_path),
    }
    reference = reports["imagewam"]
    for name, report in reports.items():
        _assert_matched(reference, report, name)
        if report.get("mask_provider") != "none":
            raise ValueError(f"Primary {name} audit must be mask-free.")

    output: dict[str, Any] = {
        "schema_version": 1,
        "audit": "robotwin_geoproof_fourway_endpoint_comparison",
        "status": "COMPLETE",
        "primary_inference_contract": "mask_free_no_sensor_depth_no_simulator_pose",
        "heldout_indices": reference["heldout_indices"],
        "reports": {
            "imagewam": str(imagewam_path.resolve()),
            "mask_imagewam": str(mask_path.resolve()),
            "target3d_v54_imagewam": str(target3d_path.resolve()),
            "geoalign_imagewam": str(geoalign_path.resolve()),
        },
        "comparisons": {
            "mask_vs_imagewam": _metric_delta(
                reports["mask_imagewam"],
                reference,
                reference_label="imagewam",
                candidate_label="mask_imagewam",
            ),
            "target3d_v54_vs_mask": _metric_delta(
                reports["target3d_v54_imagewam"],
                reports["mask_imagewam"],
                reference_label="mask_imagewam",
                candidate_label="target3d_v54_imagewam",
            ),
            "geoalign_vs_mask": _metric_delta(
                reports["geoalign_imagewam"],
                reports["mask_imagewam"],
                reference_label="mask_imagewam",
                candidate_label="geoalign_imagewam",
            ),
            "geoalign_vs_target3d_v54": _metric_delta(
                reports["geoalign_imagewam"],
                reports["target3d_v54_imagewam"],
                reference_label="target3d_v54_imagewam",
                candidate_label="geoalign_imagewam",
            ),
        },
        "geometry_teacher_valid_fraction": {
            name: report["metrics"].get("geometry_teacher_valid_fraction")
            for name, report in reports.items()
        },
        "interpretation_contract": {
            "mask_vs_imagewam": "effect of target-only 2D auxiliary supervision",
            "target3d_v54_vs_mask": (
                "full historical explicit Target3D system versus the 2D mask system; "
                "this is a requested system comparison, not a one-factor ablation"
            ),
            "geoalign_vs_mask": "incremental effect of training-only 3D feature alignment",
            "geoalign_vs_target3d_v54": "training-only geometry shaping versus explicit inference-time Target3D",
            "warning": "A 500-step endpoint proof is not a closed-loop RoboTwin benchmark claim.",
        },
    }

    oracle_paths = {
        "mask_imagewam": mask_oracle_path,
        "target3d_v54_imagewam": target3d_oracle_path,
        "geoalign_imagewam": geoalign_oracle_path,
    }
    oracle_reports: dict[str, Any] = {}
    for name, path in oracle_paths.items():
        if path is None:
            continue
        report = _load(path)
        _assert_matched(reference, report, f"{name}-oracle")
        if report.get("mask_provider") != "dataset":
            raise ValueError(f"{name} oracle must use mask_provider=dataset.")
        oracle_reports[name] = report
    if oracle_reports:
        output["oracle_reports"] = {
            name: str(oracle_paths[name].resolve())  # type: ignore[union-attr]
            for name in oracle_reports
        }
        output["oracle_comparisons"] = {
            "target3d_v54_vs_mask": (
                None
                if not {"mask_imagewam", "target3d_v54_imagewam"} <= oracle_reports.keys()
                else _metric_delta(
                    oracle_reports["target3d_v54_imagewam"],
                    oracle_reports["mask_imagewam"],
                    reference_label="mask_imagewam_oracle",
                    candidate_label="target3d_v54_imagewam_oracle",
                )
            ),
            "geoalign_vs_mask": (
                None
                if not {"mask_imagewam", "geoalign_imagewam"} <= oracle_reports.keys()
                else _metric_delta(
                    oracle_reports["geoalign_imagewam"],
                    oracle_reports["mask_imagewam"],
                    reference_label="mask_imagewam_oracle",
                    candidate_label="geoalign_imagewam_oracle",
                )
            ),
        }
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imagewam", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--target3d", type=Path, required=True)
    parser.add_argument("--geoalign", type=Path, required=True)
    parser.add_argument("--mask-oracle", type=Path)
    parser.add_argument("--target3d-oracle", type=Path)
    parser.add_argument("--geoalign-oracle", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(
        imagewam_path=args.imagewam,
        mask_path=args.mask,
        target3d_path=args.target3d,
        geoalign_path=args.geoalign,
        mask_oracle_path=args.mask_oracle,
        target3d_oracle_path=args.target3d_oracle,
        geoalign_oracle_path=args.geoalign_oracle,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
