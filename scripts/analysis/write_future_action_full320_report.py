#!/usr/bin/env python3
"""Write the phase-balanced full-320 targeted-replay result summary."""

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
        default=ROOT / "artifacts/future_action_targeted_replay/v2_phase_balanced/full320",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT
        / "artifacts/future_action_targeted_replay/v2_phase_balanced/sampling_manifest_full320.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs/future_action_targeted_replay_full320.md",
    )
    args = parser.parse_args()
    raw = json.loads((args.replay_root / "replay_index.json").read_text(encoding="utf-8"))
    metrics = json.loads(
        (args.replay_root / "metrics_summary.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    temporal_ok = raw["identity_count"] == 320 and raw["paired_run_count"] == 640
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
    complete = temporal_ok and action_ok and snapshot_ok and effect_ok

    lines = [
        "# Future–Action Targeted Replay: Full 320",
        "",
        "The primary identities were frozen using demonstration-only physical signals before either model was evaluated.",
        "",
        "## Protocol",
        "",
        f"- Identities: {raw['identity_count']} across {metrics['task_count']} tasks; paired runs: {raw['paired_run_count']}.",
        f"- Manifest status: `{manifest['full_primary_status']}`; sampling rule: `{manifest['sampling_rule']}`.",
        "- Per task: two states from each of approach/no-effect, contact-onset, active-manipulation, and placement/late-effect.",
        "- Primary metric: all-sample 2D consequence closure. 3D is restricted to the high-confidence valid subset.",
        "",
        "## Execution contracts",
        "",
        "| Contract | Result |",
        "|---|---:|",
        "| Temporal horizon | 16 actions |",
        f"| Action-equivalence max / mean abs error | {_number(raw['action_equivalence_max_abs_error'], 8)} / {_number(raw['action_equivalence_mean_abs_error'], 8)} |",
        f"| Snapshot state / RGB restore max error | {_number(raw['snapshot_restore_max_abs_state_error'], 8)} / {raw['snapshot_restore_max_abs_rgb_error']} |",
        f"| Open-loop repeat state / RGB max error | {_number(raw['open_loop_repeat_max_abs_state_error'], 8)} / {raw['open_loop_repeat_max_abs_rgb_error']} |",
        f"| Demo profile vs independent replay max translation error (m) | {_number(raw['demo_manifest_translation_max_abs_error_m'], 10)} |",
        f"| Paired start pose / current RGB max error | {_number(raw['paired_snapshot_pose_max_abs_error_m'], 10)} / {raw['paired_current_rgb_max_abs_error']} |",
        "",
        "## Coverage",
        "",
        f"Phase distribution: `{metrics['identity_phase_distribution']}`.",
        "",
        f"2D valid: {_pct(metrics['valid_2d_count'], metrics['run_count'])}; "
        f"V1 3D teacher valid: {_pct(metrics['valid_3d_teacher_count'], metrics['run_count'])}; "
        f"3D high-confidence valid: {_pct(metrics['valid_3d_high_confidence_count'], metrics['run_count'])}.",
        "",
        "## Mean consequence errors",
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
            "## Paired GeoEffect minus ImageWAM deltas",
            "",
        ]
    )
    for key, row in metrics["paired_preliminary_trend"]["metrics"].items():
        lines.append(
            f"- `{key}`: n={row['valid_pairs']}, mean={_number(row['geoeffect_minus_imagewam_mean'])}, "
            f"median={_number(row['geoeffect_minus_imagewam_median'])}, "
            f"GeoEffect lower in {row['geoeffect_lower_error_count']} pairs."
        )
    lines.extend(
        [
            "",
            "## Four-quadrant counts",
            "",
            f"- ImageWAM: `{metrics['by_arm']['imagewam']['four_quadrants']}`",
            f"- GeoEffect: `{metrics['by_arm']['geoeffect']['four_quadrants']}`",
            "",
            "## Completion gate",
            "",
            "TEMPORAL_HORIZON_VERIFIED" if temporal_ok else "TEMPORAL_HORIZON_FAILED",
            "",
            "ACTION_EQUIVALENCE_VERIFIED" if action_ok else "ACTION_EQUIVALENCE_FAILED",
            "",
            "SNAPSHOT_RESTORE_VERIFIED" if snapshot_ok else "SNAPSHOT_RESTORE_FAILED",
            "",
            "EFFECT_COORDINATES_VERIFIED" if effect_ok else "EFFECT_COORDINATES_FAILED",
            "",
            "FULL_320_COMPLETE" if complete else "FULL_320_INCOMPLETE",
            "",
        ]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.output} complete={complete}")


if __name__ == "__main__":
    main()
