#!/usr/bin/env python3
"""Audit and summarize the preregistered GeoEffect endpoint checkpoint sweep."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--report-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return value


def finite_metric(metrics: dict[str, Any], key: str, path: Path) -> float:
    value = metrics.get(key)
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"Missing/non-finite metric {key!r} in {path}")
    return float(value)


def main() -> None:
    args = parse_args()
    protocol = read_json(args.protocol)
    if protocol.get("format") != "robotwin_geoeffect_checkpoint_sweep_v1":
        raise ValueError(f"Unexpected protocol format: {protocol.get('format')!r}")
    if protocol.get("status") != "preregistered_before_first_run":
        raise ValueError("Checkpoint sweep protocol is not preregistered")

    steps = [int(value) for value in protocol["checkpoints"]]
    endpoint = protocol["endpoint_evaluation"]
    required_metrics = [str(value) for value in endpoint["required_metrics"]]
    reference_indices: list[int] | None = None
    rows: list[dict[str, Any]] = []

    for step in steps:
        tag = f"step_{step:06d}"
        report_path = args.report_root / tag / "none.json"
        report = read_json(report_path)
        if int(report.get("num_samples", -1)) != int(endpoint["geometry_eligible_samples"]):
            raise ValueError(f"Sample-count mismatch in {report_path}")
        if int(report.get("selection_seed", -1)) != int(endpoint["selection_seed"]):
            raise ValueError(f"Selection-seed mismatch in {report_path}")
        if int(report.get("num_inference_steps", -1)) != int(endpoint["num_inference_steps"]):
            raise ValueError(f"Inference-step mismatch in {report_path}")
        if report.get("mask_provider") != endpoint["mask_provider"]:
            raise ValueError(f"Mask-provider mismatch in {report_path}")
        checkpoint = Path(str(report.get("checkpoint", "")))
        if checkpoint.name != f"{tag}.pt" or not checkpoint.is_file():
            raise ValueError(f"Checkpoint provenance mismatch in {report_path}: {checkpoint}")

        heldout_indices = [int(value) for value in report.get("heldout_indices", [])]
        if len(heldout_indices) != int(endpoint["geometry_eligible_samples"]):
            raise ValueError(f"Held-out index count mismatch in {report_path}")
        if reference_indices is None:
            reference_indices = heldout_indices
        elif heldout_indices != reference_indices:
            raise ValueError(f"Held-out indices differ at step {step}")

        metrics = report.get("metrics")
        if not isinstance(metrics, dict):
            raise TypeError(f"Missing metrics object in {report_path}")
        row: dict[str, Any] = {
            "step": step,
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_bytes": checkpoint.stat().st_size,
            "report": str(report_path.resolve()),
        }
        for key in required_metrics:
            row[key] = finite_metric(metrics, key, report_path)
        rows.append(row)

    baseline = rows[0]
    for row in rows:
        for key in required_metrics:
            row[f"delta_vs_step_{steps[0]:06d}/{key}"] = float(row[key]) - float(
                baseline[key]
            )

    best_by_metric: dict[str, dict[str, Any]] = {}
    higher_is_better = {"rgb_psnr", "rgb_ssim", "future_mask_dice", "future_mask_iou"}
    for key in required_metrics:
        ranked = sorted(
            rows,
            key=lambda item: float(item[key]),
            reverse=key in higher_is_better,
        )
        best_by_metric[key] = {"step": int(ranked[0]["step"]), "value": float(ranked[0][key])}

    output = {
        "format": "robotwin_geoeffect_checkpoint_sweep_summary_v1",
        "status": "PASS",
        "protocol": str(args.protocol.resolve()),
        "report_root": str(args.report_root.resolve()),
        "checkpoint_count": len(rows),
        "steps": steps,
        "identical_heldout_indices": True,
        "heldout_indices": reference_indices,
        "best_by_metric_diagnostic_only": best_by_metric,
        "rows": rows,
        "interpretation_guard": protocol["interpretation"],
        "next_required_evidence": protocol["next_required_evidence"],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    fieldnames = list(rows[0])
    with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# RoboTwin GeoEffect checkpoint endpoint sweep",
        "",
        "This is a held-out endpoint diagnostic only. It must not be interpreted as a policy checkpoint selection or a closed-loop improvement.",
        "",
        "| Step | PSNR ↑ | SSIM ↑ | Target MAE ↓ | Background MAE ↓ | Cross-view residual ↓ | Future-mask IoU ↑ |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {step:,} | {rgb_psnr:.3f} | {rgb_ssim:.4f} | "
            "{target_mask_region_rgb_mae:.5f} | {background_rgb_mae:.5f} | "
            "{cross_view_residual_disagreement_l1:.5f} | {future_mask_iou:.4f} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "All rows use the exact same 128 held-out indices, selection seed, inference budget, and mask-free provider.",
        ]
    )
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "output": str(args.output_json)}, indent=2))


if __name__ == "__main__":
    main()
