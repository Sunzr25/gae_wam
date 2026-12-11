#!/usr/bin/env python3
"""Freeze phase-balanced replay identities from model-free demo profiles."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
PHASES = (
    "no_effect_approach",
    "contact_onset",
    "active_manipulation",
    "placement_late_effect",
)


def _profiles(profile_root: Path) -> list[dict[str, Any]]:
    paths = sorted(profile_root.glob("libero_*__task*.json"))
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def build_manifest(profile_root: Path, *, require_full_40: bool) -> dict[str, Any]:
    profiles = _profiles(profile_root)
    expected = 40 if require_full_40 else 4
    if len(profiles) != expected:
        raise RuntimeError(
            f"Expected {expected} model-free demo profiles, found {len(profiles)} in {profile_root}."
        )
    rows: list[dict[str, Any]] = []
    for profile in profiles:
        if (
            profile.get("trajectory_environment_contract")
            != "fresh_env_after_initial_state_resolution"
        ):
            raise RuntimeError(
                "Profile was not generated with a fresh replay-compatible trajectory "
                f"environment: {profile['suite']}/task{profile['task_index']}."
            )
        selected = profile["selected_states"]
        if Counter(row["phase"] for row in selected) != Counter({phase: 2 for phase in PHASES}):
            raise RuntimeError(
                f"Profile {profile['suite']}/task{profile['task_index']} is not phase balanced."
            )
        for state in selected:
            phase = str(state["phase"])
            slot = int(state["phase_slot"])
            rows.append(
                {
                    "identity_id": (
                        f"{profile['suite']}__task{int(profile['task_index']):02d}__"
                        f"{phase}__s{slot}"
                    ),
                    "base_suite": profile["suite"],
                    "base_task_index": int(profile["task_index"]),
                    "base_task_name": profile["task_name"],
                    "base_language": profile["language"],
                    "variant": "Standard",
                    "demo_episode_index": int(profile["demo_episode_index"]),
                    "demo_frame_index": int(state["demo_frame_index"]),
                    "demo_endpoint_frame_index": int(state["demo_endpoint_frame_index"]),
                    "temporal_horizon": 16,
                    "phase": phase,
                    "phase_slot": slot,
                    "target_instances": [profile["target_instance"]],
                    "primary_target_instance": profile["target_instance"],
                    "initial_state_index": int(profile["initial_state_index"]),
                    "initial_state_resolution": "model_free_demo_frame_alignment",
                    "diagnostic_state": "demo_replay_snapshot",
                    "selection_signals": {
                        key: state[key]
                        for key in (
                            "demo_horizon_translation_m",
                            "demo_horizon_effect_magnitude_m",
                            "demo_target_velocity_m_per_step",
                            "demo_cumulative_displacement_m",
                            "demo_contact",
                        )
                    },
                    "nonzero_demo_effect_preregistered": bool(
                        state["nonzero_demo_effect"]
                    ),
                }
            )
    expected_rows = expected * 8
    if len(rows) != expected_rows or len({row["identity_id"] for row in rows}) != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} unique phase states, got {len(rows)}.")
    nonzero = sum(bool(row["nonzero_demo_effect_preregistered"]) for row in rows)
    if nonzero < len(rows) // 2:
        raise RuntimeError(
            f"At least half of phase-smoke identities must have nonzero demo effect; got {nonzero}/{len(rows)}."
        )
    return {
        "schema_version": "future_action_phase_balanced_sampling_v3",
        "trajectory_environment_contract": "fresh_env_after_initial_state_resolution",
        "selection_status": "frozen_before_model_inference",
        "sampling_rule": (
            "40 tasks x 4 demo phases x 2 states"
            if require_full_40
            else "authorized smoke: 4 tasks x 4 demo phases x 2 states"
        ),
        "phase_order": list(PHASES),
        "states_per_phase": 2,
        "temporal_horizon": 16,
        "signal_allowlist": [
            "demo_target_object_displacement",
            "demo_contact_signal",
            "demo_target_object_velocity",
            "demo_effect_magnitude",
        ],
        "actual_signal_source": "model_free_simulator_replay_of_demonstration_actions",
        "outcome_conditioned_selection": False,
        "model_outputs_used_for_selection": False,
        "planned_full_primary_count": 320,
        "full_primary_count": len(rows) if require_full_40 else 0,
        "full_primary_status": (
            "frozen_not_executed"
            if require_full_40
            else "not_generated; only the authorized four-task smoke was prepared"
        ),
        "smoke_count": 0 if require_full_40 else len(rows),
        "smoke_nonzero_demo_effect_count": 0 if require_full_40 else nonzero,
        "smoke_phase_distribution": (
            {} if require_full_40 else dict(Counter(row["phase"] for row in rows))
        ),
        "full_primary": rows if require_full_40 else [],
        "smoke_primary": [] if require_full_40 else rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile-root",
        type=Path,
        default=ROOT
        / "artifacts/future_action_targeted_replay/v2_phase_balanced/demo_profiles",
    )
    parser.add_argument("--require-full-40", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "artifacts/future_action_targeted_replay/v2_phase_balanced/sampling_manifest.json",
    )
    args = parser.parse_args()
    payload = build_manifest(args.profile_root, require_full_40=args.require_full_40)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {args.output} smoke={payload['smoke_count']} "
        f"nonzero={payload['smoke_nonzero_demo_effect_count']} "
        f"full_status={payload['full_primary_status']}"
    )


if __name__ == "__main__":
    main()
