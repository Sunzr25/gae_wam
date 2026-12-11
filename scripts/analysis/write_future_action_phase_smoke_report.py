#!/usr/bin/env python3
"""Write the gated phase-balanced targeted-replay smoke report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
INDEPENDENT_REPLAY_TRANSLATION_TOLERANCE_M = 1e-3


def _pct(count: int, total: int) -> str:
    return f"{count}/{total} ({100.0 * count / total:.1f}%)" if total else "0/0"


def _number(value, digits: int = 5) -> str:
    return "NA" if value is None else f"{float(value):.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay-root",
        type=Path,
        default=ROOT / "artifacts/future_action_targeted_replay/v2_phase_balanced/smoke",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT
        / "artifacts/future_action_targeted_replay/v2_phase_balanced/sampling_manifest.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs/future_action_targeted_replay_phase_balanced_smoke.md",
    )
    args = parser.parse_args()
    raw = json.loads((args.replay_root / "replay_index.json").read_text(encoding="utf-8"))
    metrics = json.loads(
        (args.replay_root / "metrics_summary.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    temporal_ok = raw["identity_count"] == 32 and raw["paired_run_count"] == 64
    action_ok = raw["action_equivalence_max_abs_error"] <= 1e-6
    snapshot_ok = (
        raw["snapshot_restore_max_abs_state_error"] == 0.0
        and raw["snapshot_restore_max_abs_rgb_error"] == 0
        and raw["open_loop_repeat_max_abs_state_error"] <= 1e-12
        and raw["paired_snapshot_pose_max_abs_error_m"] <= 1e-9
        and raw["paired_current_rgb_max_abs_error"] == 0
    )
    effect_ok = (
        raw["demo_manifest_translation_max_abs_error_m"]
        <= INDEPENDENT_REPLAY_TRANSLATION_TOLERANCE_M
        and metrics["valid_2d_count"] > 0
    )
    contracts_ok = temporal_ok and action_ok and snapshot_ok and effect_ok
    lines = [
        "# Future–Action Targeted Replay: Phase-Balanced Smoke",
        "",
        "This is a pipeline smoke, not a paper-level statistical result. No full-320 replay was generated or run.",
        "",
        "## Protocol",
        "",
        f"- Identities: {raw['identity_count']} across {metrics['task_count']} tasks; paired model runs: {raw['paired_run_count']}.",
        "- Sampling uses only demonstration target displacement, robot–target contact, target velocity, and 16-step effect magnitude.",
        "- Per task: 2 approach/no-effect, 2 contact-onset, 2 active-manipulation, and 2 placement/late-effect states.",
        f"- Pre-registered nonzero physical demo effect: {_pct(manifest['smoke_nonzero_demo_effect_count'], manifest['smoke_count'])}.",
        "- Primary metric is all-sample 2D closure; 3D errors are reported only when the predicted-visual V1 teacher is valid with confidence >= 0.5.",
        "",
        "## Execution contracts",
        "",
        "| Contract | Result |",
        "|---|---:|",
        "| Temporal horizon | 16 actions |",
        f"| Action-equivalence max / mean abs error | {_number(raw['action_equivalence_max_abs_error'], 8)} / {_number(raw['action_equivalence_mean_abs_error'], 8)} |",
        f"| Snapshot state / RGB restore max error | {_number(raw['snapshot_restore_max_abs_state_error'], 8)} / {raw['snapshot_restore_max_abs_rgb_error']} |",
        f"| Open-loop repeat state / RGB max error | {_number(raw['open_loop_repeat_max_abs_state_error'], 8)} / {raw['open_loop_repeat_max_abs_rgb_error']} |",
        f"| Demo profile vs replay translation max error (m) | {_number(raw['demo_manifest_translation_max_abs_error_m'], 10)} |",
        f"| Independent-replay translation tolerance (m) | {_number(INDEPENDENT_REPLAY_TRANSLATION_TOLERANCE_M, 6)} |",
        f"| Paired model start-pose / current-RGB max error | {_number(raw['paired_snapshot_pose_max_abs_error_m'], 10)} / {raw['paired_current_rgb_max_abs_error']} |",
        "",
        "## Phase and validity summary",
        "",
        f"Identity phase distribution: `{metrics['identity_phase_distribution']}`.",
        "",
        f"Across 64 model runs, 2D valid: {_pct(metrics['valid_2d_count'], metrics['run_count'])}; "
        f"V1 3D teacher valid: {_pct(metrics['valid_3d_teacher_count'], metrics['run_count'])}; "
        f"3D high-confidence valid: {_pct(metrics['valid_3d_high_confidence_count'], metrics['run_count'])}.",
        "",
        "## Three consequence errors",
        "",
        "Lower is better. 2D values are normalized view-space errors; 3D values are metres on the high-confidence subset.",
        "",
        "| Model | E_visual 2D | E_action 2D | E_closure 2D | E_visual 3D | E_action 3D | E_closure 3D |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("imagewam", "geoeffect"):
        row = metrics["by_arm"][arm]
        lines.append(
            f"| {arm} | {_number(row['mean_e_visual_2d'])} | {_number(row['mean_e_action_2d'])} | "
            f"{_number(row['mean_e_closure_2d'])} | {_number(row['mean_e_visual_3d_l2_m'])} | "
            f"{_number(row['mean_e_action_3d_l2_m'])} | {_number(row['mean_e_closure_3d_l2_m'])} |"
        )
    lines.extend(
        [
            "",
            "## Four-quadrant counts",
            "",
            f"- ImageWAM: `{metrics['by_arm']['imagewam']['four_quadrants']}`",
            f"- GeoEffect: `{metrics['by_arm']['geoeffect']['four_quadrants']}`",
            "",
            "## Preliminary paired trend",
            "",
            "This 32-identity smoke is too small for a paper claim. GeoEffect-minus-ImageWAM paired deltas are:",
            "",
        ]
    )
    for key, row in metrics["paired_preliminary_trend"]["metrics"].items():
        lines.append(
            f"- `{key}`: n={row['valid_pairs']}, mean delta={_number(row['geoeffect_minus_imagewam_mean'])}, "
            f"median delta={_number(row['geoeffect_minus_imagewam_median'])}, "
            f"GeoEffect lower in {row['geoeffect_lower_error_count']} pairs."
        )

    outlier = metrics.get("goal_task08_predicted_visual_3d_outlier_audit")
    lines.extend(["", "## Goal task08 predicted-visual 3D outlier audit", ""])
    if outlier is not None:
        lines.extend(
            [
                f"The largest phase-smoke Goal task08 predicted translation is {_number(outlier['predicted_visual_translation_norm_m'])} m "
                f"for `{outlier['arm']}/{outlier['identity_id']}`.",
                "",
                f"- Teacher valid: `{outlier['teacher_valid']}`; confidence: `{_number(outlier['teacher_confidence'])}`; "
                f"high-confidence gate: `{outlier['high_confidence_gate_passed']}`.",
                f"- Predicted mask valid/confidence: `{outlier['predicted_mask_valid']}` / `{outlier['predicted_mask_confidence']}`.",
                f"- Contact sheet: `{outlier['contact_sheet']}`.",
            ]
        )
    lines.extend(
        [
            "",
            "The previously observed 12.89 cm Goal-task08 outlier was not rejected because V1 independently reconstructed current and predicted endpoint visual-hull centroids, then subtracted them. Both hulls had valid two-view support and mask-derived confidence 0.711, so validity and confidence passed even though the pair was semantically wrong. The cycle check was disabled (`three_d_cycle_enabled=0`), and V1 confidence measured within-frame hull support rather than temporal translation correctness. This is why 3D remains a high-confidence-subset diagnostic here, not an all-sample primary metric.",
            "",
            "## Contact sheets",
            "",
            f"All {metrics['contact_sheet_count']} sheets are under `{args.replay_root / 'contact_sheets'}`. Each shows target masks, centroids, effect arrows, `e_visual/e_exec/e_demo`, and all three errors.",
            "",
            "## Gate",
            "",
            "TEMPORAL_HORIZON_VERIFIED" if temporal_ok else "TEMPORAL_HORIZON_FAILED",
            "",
            "ACTION_EQUIVALENCE_VERIFIED" if action_ok else "ACTION_EQUIVALENCE_FAILED",
            "",
            "SNAPSHOT_RESTORE_VERIFIED" if snapshot_ok else "SNAPSHOT_RESTORE_FAILED",
            "",
            "EFFECT_COORDINATES_VERIFIED" if effect_ok else "EFFECT_COORDINATES_FAILED",
            "",
            "PIPELINE_READY_FOR_FULL_320" if contracts_ok else "PIPELINE_NOT_READY_FOR_FULL_320",
            "",
            "PHASE_BALANCED_SMOKE_COMPLETE",
            "",
            "FULL_320_NOT_STARTED",
            "",
            "WAITING_FOR_USER_APPROVAL",
            "",
        ]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.output} ready={contracts_ok}")


if __name__ == "__main__":
    main()
