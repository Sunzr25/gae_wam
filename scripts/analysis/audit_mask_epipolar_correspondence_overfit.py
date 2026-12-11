#!/usr/bin/env python3
"""Audit the fixed-row V2 correspondence mechanism test."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path


_METRICS = (
    "cross_view_fusion/correspondence_attention_ce",
    "cross_view_fusion/correspondence_hard_negative_loss",
    "cross_view_fusion/correspondence_positive_attention",
    "cross_view_fusion/correspondence_positive_candidate_fraction",
    "cross_view_fusion/correspondence_positive_pairs",
    "cross_view_fusion/correspondence_top1_accuracy",
    "cross_view_fusion/teacher_mean_points_per_row",
    "cross_view_fusion/relative_residual_rms",
)


def _parse_records(text: str) -> list[dict[str, float | int]]:
    records: list[dict[str, float | int]] = []
    for block in re.split(r"(?=\[train\])", text):
        if not block.startswith("[train]"):

            marker = block.find("[train]")
            if marker < 0:
                continue
            block = block[marker:]
        block = block.split("[timer]", 1)[0]
        compact = re.sub(r"\s+", "", block)
        step_match = re.search(r"step=(\d+)/(\d+)", compact)
        if step_match is None:
            continue
        record: dict[str, float | int] = {
            "step": int(step_match.group(1)),
            "max_steps": int(step_match.group(2)),
        }
        for name in _METRICS:
            match = re.search(
                re.escape(name) + r"=([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
                compact,
            )
            if match is None:
                raise ValueError(
                    f"Training record at step {record['step']} is missing {name}."
                )
            record[name] = float(match.group(1))
        records.append(record)
    if not records:
        raise ValueError("No complete [train] records were found in the log.")
    return sorted(records, key=lambda value: int(value["step"]))


def audit(log_path: Path) -> dict[str, object]:
    records = _parse_records(log_path.read_text(encoding="utf-8", errors="replace"))
    first = records[0]
    last = records[-1]
    if int(last["step"]) != 100 or int(last["max_steps"]) != 100:
        raise ValueError(
            f"Expected a completed 100-step diagnostic, got {last['step']}/{last['max_steps']}."
        )
    for record in (first, last):
        for name in _METRICS:
            if not math.isfinite(float(record[name])):
                raise ValueError(f"Non-finite {name} at step {record['step']}.")

    prefix = "cross_view_fusion/"
    early_ce = float(first[prefix + "correspondence_attention_ce"])
    late_ce = float(last[prefix + "correspondence_attention_ce"])
    early_attention = float(first[prefix + "correspondence_positive_attention"])
    late_attention = float(last[prefix + "correspondence_positive_attention"])
    ce_reduction = (early_ce - late_ce) / max(early_ce, 1.0e-12)
    attention_gain = late_attention - early_attention
    checks = {
        "teacher_has_points": float(last[prefix + "teacher_mean_points_per_row"]) >= 2.0,
        "positive_pairs_exist": float(last[prefix + "correspondence_positive_pairs"]) >= 2.0,
        "candidate_coverage_complete": float(
            last[prefix + "correspondence_positive_candidate_fraction"]
        ) >= 0.95,
        "correspondence_ce_reduced_25pct": ce_reduction >= 0.25,
        "positive_attention_gain_0p10": attention_gain >= 0.10,
        "hard_negative_violation_small": float(
            last[prefix + "correspondence_hard_negative_loss"]
        ) <= 0.02,
        "deployment_residual_disabled": abs(
            float(last[prefix + "relative_residual_rms"])
        ) <= 1.0e-9,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"V2 overfit mechanism gate failed: {failed}")
    return {
        "schema_version": 1,
        "audit": "mask_epipolar_correspondence_v2_fixed_row_overfit",
        "status": "PASS",
        "scope": "mechanism_only_not_endpoint_quality",
        "log": str(log_path.resolve()),
        "first_record": first,
        "last_record": last,
        "derived": {
            "correspondence_ce_relative_reduction": ce_reduction,
            "positive_attention_absolute_gain": attention_gain,
        },
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.log)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
