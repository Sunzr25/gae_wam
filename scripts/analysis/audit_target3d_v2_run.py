#!/usr/bin/env python3
"""Early-stop audit for the Target3D-v2 causal-use validation run."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from audit_target3d_proof_run import mean, parse_log, window


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    records = parse_log(args.log)
    if not records:
        raise SystemExit(f"No training records found: {args.log}")
    last_step = int(records[-1]["step"])
    initial = window(records, end_step=500)
    tail = window(records, tail=50)
    checks: list[dict[str, object]] = []

    def check(name, value, predicate, expectation, *, required_after=0):
        if last_step < required_after:
            status = "pending"
        elif value is None or not math.isfinite(value):
            status = "fail"
        else:
            status = "pass" if predicate(value) else "warn"
        checks.append(
            {
                "name": name,
                "status": status,
                "value": value,
                "expectation": expectation,
            }
        )

    check(
        "bounded_kv_route_present",
        mean(tail, "target/gate_abs_mean"),
        lambda value: 0.029 <= value <= 0.081,
        "effective KV gate remains in [0.03,0.08]",
    )
    check(
        "fixed_film_route_present",
        mean(tail, "target/film_effective_rms_mean"),
        lambda value: 0.035 <= value <= 0.065,
        "effective FiLM RMS is approximately 0.05",
    )
    check(
        "relative_geometry_encoded",
        mean(tail, "target/action_geometry_embedding_norm"),
        lambda value: value > 0.1,
        "action relative-geometry embedding norm > 0.1",
    )
    check(
        "utilization_teacher_available",
        mean(tail, "target/utilization_decode_valid_fraction"),
        lambda value: value >= 0.50,
        "at least half of samples supervise action-hidden XYZ decoding",
    )
    check(
        "teacher_forcing_initial",
        mean(initial, "target/teacher_forcing_ratio"),
        lambda value: value >= 0.90,
        "teacher forcing >= 0.90 through the initial window",
    )
    check(
        "teacher_forcing_released",
        mean(tail, "target/teacher_forcing_ratio"),
        lambda value: value <= 0.10,
        "teacher forcing <= 0.10 after step 6500",
        required_after=6500,
    )
    check(
        "cross_view_correspondence",
        mean(tail, "target/teacher_projection_error_normalized"),
        lambda value: value <= 0.10,
        "mean normalized projection error <= 0.10",
        required_after=2000,
    )
    check(
        "metric_reference_accuracy",
        mean(tail, "target/teacher_reference_error_m"),
        lambda value: value <= 0.08,
        "mean teacher reference error <= 8 cm",
        required_after=2000,
    )
    check(
        "reference_near_mask",
        mean(tail, "target/mask_near_reference_fraction"),
        lambda value: value >= 0.70,
        "mask-near reference fraction >= 0.70",
        required_after=2000,
    )
    check(
        "triangulation_reliable",
        mean(tail, "target/triangulation_fallback_fraction"),
        lambda value: value <= 0.30,
        "triangulation fallback fraction <= 0.30",
        required_after=2000,
    )
    check(
        "reference_not_boundary_seeking",
        mean(tail, "target/trust_region_saturation_fraction"),
        lambda value: value <= 0.20,
        "trust-region saturation <= 0.20",
        required_after=2000,
    )
    check(
        "action_hidden_learns_geometry",
        mean(tail, "loss_target/action_geometry_decode"),
        lambda value: value <= 0.02,
        "weighted action-hidden geometry decode loss <= 0.02",
        required_after=2000,
    )
    check(
        "correct_target_beats_shuffled",
        mean(tail, "target/shuffled_action_loss_gap"),
        lambda value: value >= 0.005,
        "shuffled-target action loss exceeds correct-target loss by >= 0.005",
        required_after=2000,
    )

    statuses = [entry["status"] for entry in checks]
    summary = {
        "log": str(args.log.resolve()),
        "records": len(records),
        "last_step": last_step,
        "status": (
            "fail"
            if "fail" in statuses
            else "warn"
            if "warn" in statuses
            else "pending"
            if "pending" in statuses
            else "pass"
        ),
        "checks": checks,
    }
    payload = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    if args.strict and summary["status"] in {"fail", "warn"}:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
