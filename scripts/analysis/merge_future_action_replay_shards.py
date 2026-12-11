#!/usr/bin/env python3
"""Merge and validate phase-balanced targeted-replay shard receipts."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay-root",
        type=Path,
        default=ROOT / "artifacts/future_action_targeted_replay/v2_phase_balanced/smoke",
    )
    parser.add_argument("--expected-identities", type=int, default=32)
    parser.add_argument("--expected-arms", type=int, default=2)
    parser.add_argument("--max-demo-translation-error-m", type=float, default=1.0e-3)
    args = parser.parse_args()

    paths = sorted(args.replay_root.glob("replay_index_shard[0-9][0-9].json"))
    if not paths:
        raise RuntimeError(f"No replay shard receipts found in {args.replay_root}.")
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    records = [record for payload in payloads for record in payload["records"]]
    keys = [(row["arm"], row["identity"]["identity_id"]) for row in records]
    expected_runs = args.expected_identities * args.expected_arms
    if len(records) != expected_runs or len(set(keys)) != expected_runs:
        raise RuntimeError(
            f"Expected {expected_runs} unique arm/identity runs, got "
            f"{len(records)} records and {len(set(keys))} unique keys."
        )
    arm_counts = Counter(row["arm"] for row in records)
    identity_counts = Counter(row["identity"]["identity_id"] for row in records)
    if set(arm_counts.values()) != {args.expected_identities}:
        raise RuntimeError(f"Unbalanced arms: {dict(arm_counts)}.")
    if set(identity_counts.values()) != {args.expected_arms}:
        raise RuntimeError("At least one identity is not paired across both model arms.")
    if {int(row["temporal_horizon"]) for row in records} != {16}:
        raise RuntimeError("At least one replay record does not use the verified 16-step horizon.")
    errors = [row["action_equivalence"] for row in records]
    if len(errors) < 20:
        raise RuntimeError("Action-equivalence contract requires at least 20 real inputs.")
    manifest_alignment_errors = []
    paired_pose_errors = []
    paired_rgb_errors = []
    by_identity: dict[str, dict[str, dict]] = {}
    for row in records:
        identity = row["identity"]
        expected_translation = np.asarray(
            identity["selection_signals"]["demo_horizon_translation_m"],
            dtype=np.float64,
        )
        observed_translation = np.asarray(row["demo_object_translation_m"], dtype=np.float64)
        manifest_alignment_errors.append(
            float(np.max(np.abs(expected_translation - observed_translation), initial=0.0))
        )
        by_identity.setdefault(identity["identity_id"], {})[row["arm"]] = row
    for identity_id, pair in by_identity.items():
        left, right = pair["imagewam"], pair["geoeffect"]
        left_pose = np.asarray(left["object_pose_before"]["position_world_m"], dtype=np.float64)
        right_pose = np.asarray(right["object_pose_before"]["position_world_m"], dtype=np.float64)
        paired_pose_errors.append(
            float(np.max(np.abs(left_pose - right_pose), initial=0.0))
        )
        left_image = np.asarray(
            Image.open(args.replay_root / "runs/imagewam" / identity_id / "current.png")
        )
        right_image = np.asarray(
            Image.open(args.replay_root / "runs/geoeffect" / identity_id / "current.png")
        )
        paired_rgb_errors.append(
            int(np.max(np.abs(left_image.astype(np.int16) - right_image.astype(np.int16))))
        )
    summary = {
        "schema_version": "future_action_targeted_replay_smoke_raw_v2_merged",
        "manifest": payloads[0]["manifest"],
        "manifest_section": payloads[0]["manifest_section"],
        "identity_count": args.expected_identities,
        "arm_count": args.expected_arms,
        "paired_run_count": len(records),
        "shard_count": len(paths),
        "action_equivalence_input_count": len(errors),
        "action_equivalence_max_abs_error": max(row["max_abs_error"] for row in errors),
        "action_equivalence_mean_abs_error": float(
            np.mean([row["mean_abs_error"] for row in errors])
        ),
        "snapshot_restore_max_abs_state_error": max(
            row["snapshot_restore_max_abs_state_error"] for row in records
        ),
        "snapshot_restore_max_abs_rgb_error": max(
            row["snapshot_restore_max_abs_rgb_error"] for row in records
        ),
        "open_loop_repeat_max_abs_state_error": max(
            row["open_loop_repeat_max_abs_state_error"] for row in records
        ),
        "open_loop_repeat_max_abs_rgb_error": max(
            row["open_loop_repeat_max_abs_rgb_error"] for row in records
        ),
        "demo_manifest_translation_max_abs_error_m": max(manifest_alignment_errors),
        "paired_snapshot_pose_max_abs_error_m": max(paired_pose_errors),
        "paired_current_rgb_max_abs_error": max(paired_rgb_errors),
        "records": sorted(records, key=lambda row: (row["arm"], row["identity"]["identity_id"])),
    }
    output = args.replay_root / "replay_index.json"
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({key: value for key, value in summary.items() if key != "records"}, indent=2))
    if (
        summary["demo_manifest_translation_max_abs_error_m"]
        > args.max_demo_translation_error_m
    ):
        raise RuntimeError(
            "Frozen demo profile and independent replay disagree: "
            f"max translation error={summary['demo_manifest_translation_max_abs_error_m']:.6f} m "
            f"> tolerance={args.max_demo_translation_error_m:.6f} m."
        )


if __name__ == "__main__":
    main()
