#!/usr/bin/env python3
"""Prepare model-free LIBERO demonstration motion/contact profiles for replay."""

from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT, ROOT / "src", ROOT / "experiments/libero"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from experiments.libero.libero_utils import (  # noqa: E402
    LIBERO_ENV_RESOLUTION,
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
)
from gae_wam.diagnostics.phase_sampling import (  # noqa: E402
    DemonstrationMotionProfile,
    PHASES,
    select_phase_states,
)
from scripts.analysis.run_future_action_targeted_replay import (  # noqa: E402
    DATA_ROOT,
    PLUS_ROOT,
    _base_language,
    _read_video_frame,
    _standard_task,
    _target_pose,
)


DEFAULT_TASKS = (
    "libero_spatial:0",
    "libero_object:0",
    "libero_goal:8",
    "libero_10:5",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _canonical_map() -> dict[str, list[str]]:
    path = Path(
        "/data/user/gae_wam/ImageWAM/third_party/LIBERO/"
        "libero/libero/benchmark/libero_suite_task_map.py"
    )
    values = runpy.run_path(str(path))["libero_task_map"]
    return {
        suite: list(values[suite])
        for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10")
    }


def _first_episode(suite: str, language: str) -> dict[str, Any]:
    rows = _read_jsonl(DATA_ROOT / f"{suite}_no_noops_lerobot/meta/episodes.jsonl")
    return next(row for row in rows if row.get("tasks") == [language])


def _demo_images(suite: str, episode_index: int, frame: int) -> dict[str, np.ndarray]:
    dataset = DATA_ROOT / f"{suite}_no_noops_lerobot"
    chunk = episode_index // 1000
    output = {}
    for key, camera in (
        ("image", "observation.images.image"),
        ("wrist_image", "observation.images.wrist_image"),
    ):
        path = dataset / "videos" / f"chunk-{chunk:03d}" / camera / f"episode_{episode_index:06d}.mp4"
        image = _read_video_frame(path, frame)
        if image is None:
            raise RuntimeError(f"Could not decode demo frame {frame} from {path}.")
        output[key] = np.asarray(
            Image.fromarray(image).resize(
                (LIBERO_ENV_RESOLUTION, LIBERO_ENV_RESOLUTION),
                Image.Resampling.BILINEAR,
            ),
            dtype=np.uint8,
        )
    return output


def _demo_actions(suite: str, episode_index: int) -> np.ndarray:
    dataset = DATA_ROOT / f"{suite}_no_noops_lerobot"
    path = (
        dataset
        / "data"
        / f"chunk-{episode_index // 1000:03d}"
        / f"episode_{episode_index:06d}.parquet"
    )
    raw = np.asarray(
        pq.read_table(path, columns=["action"])["action"].to_pylist(),
        dtype=np.float32,
    )
    if raw.ndim != 2 or raw.shape[1] != 7:
        raise ValueError(f"Expected demo actions [F,7], got {raw.shape} from {path}.")
    actions = raw.copy()
    actions[:, -1] = -(actions[:, -1] * 2.0 - 1.0)
    return actions


def _target_body_ids(env: Any, target_instance: str) -> set[int]:
    pose = _target_pose(env, target_instance)
    root = int(env.sim.model.body_name2id(pose["body_name"]))
    parents = np.asarray(env.sim.model.body_parentid, dtype=np.int64)
    selected = {root}
    changed = True
    while changed:
        changed = False
        for body_id, parent_id in enumerate(parents.tolist()):
            if body_id not in selected and parent_id in selected:
                selected.add(body_id)
                changed = True
    return selected


def _target_robot_contact(env: Any, target_body_ids: set[int]) -> bool:
    model = env.sim.model
    body_names = [str(name) for name in model.body_names]
    robot_body_ids = {
        index
        for index, name in enumerate(body_names)
        if name.startswith("robot0") or "gripper" in name or "finger" in name
    }
    geom_body = np.asarray(model.geom_bodyid, dtype=np.int64)
    for index in range(int(env.sim.data.ncon)):
        contact = env.sim.data.contact[index]
        left = int(geom_body[int(contact.geom1)])
        right = int(geom_body[int(contact.geom2)])
        if (left in target_body_ids and right in robot_body_ids) or (
            right in target_body_ids and left in robot_body_ids
        ):
            return True
    return False


def _settle(env: Any, initial_state: Any) -> dict[str, Any]:
    env.reset()
    obs = env.set_init_state(initial_state)
    for _ in range(30):
        obs, _, _, _ = env.step(get_libero_dummy_action())
    return obs


def _frame_mae(observation: dict[str, Any], demo: dict[str, np.ndarray]) -> tuple[float, float]:
    rendered = get_libero_image(observation)
    return tuple(
        float(
            np.mean(
                np.abs(
                    np.asarray(rendered[key], dtype=np.float32)
                    - np.asarray(demo[key], dtype=np.float32)
                )
            )
        )
        for key in ("image", "wrist_image")
    )


def _resolve_initial_state(env: Any, states: Any, demo_frame0: dict[str, np.ndarray]) -> dict[str, Any]:
    candidates = []
    for index, state in enumerate(states):
        observation = _settle(env, state)
        external_mae, wrist_mae = _frame_mae(observation, demo_frame0)
        candidates.append(
            {
                "initial_state_index": index,
                "external_mae": external_mae,
                "wrist_mae": wrist_mae,
                "alignment_score": external_mae + 0.25 * wrist_mae,
            }
        )
    candidates.sort(key=lambda row: (row["alignment_score"], row["initial_state_index"]))
    return {"selected": candidates[0], "top5": candidates[:5]}


def _physical_profile(
    positions: np.ndarray,
    contact: np.ndarray,
    *,
    horizon: int,
) -> DemonstrationMotionProfile:
    frames = len(positions)
    candidates = frames - horizon
    velocity = np.zeros(frames, dtype=np.float32)
    velocity[1:] = np.linalg.norm(positions[1:] - positions[:-1], axis=-1)
    effect = np.linalg.norm(positions[horizon:] - positions[:-horizon], axis=-1)
    cumulative = np.linalg.norm(positions[:candidates] - positions[0], axis=-1)
    return DemonstrationMotionProfile(
        moments=np.zeros((frames, 1, 3), dtype=np.float32),
        validity=np.ones((frames, 1), dtype=bool),
        velocity=velocity,
        horizon_effect=effect.astype(np.float32),
        cumulative_displacement=cumulative.astype(np.float32),
        contact=np.asarray(contact, dtype=bool),
        horizon=horizon,
    )


def _selected_state_rows(
    positions: np.ndarray,
    contact: np.ndarray,
    *,
    horizon: int = 16,
) -> list[dict[str, Any]]:
    profile = _physical_profile(positions, contact, horizon=horizon)
    selected = select_phase_states(profile, states_per_phase=2)
    rows: list[dict[str, Any]] = []
    for phase in PHASES:
        for slot, frame in enumerate(selected[phase], start=1):
            effect_m = float(profile.horizon_effect[frame])
            rows.append(
                {
                    "phase": phase,
                    "phase_slot": slot,
                    "demo_frame_index": int(frame),
                    "demo_endpoint_frame_index": int(frame + horizon),
                    "demo_horizon_translation_m": (
                        positions[frame + horizon] - positions[frame]
                    ).tolist(),
                    "demo_horizon_effect_magnitude_m": effect_m,
                    "demo_target_velocity_m_per_step": float(profile.velocity[frame]),
                    "demo_cumulative_displacement_m": float(
                        profile.cumulative_displacement[frame]
                    ),
                    "demo_contact": bool(contact[frame]),
                    "nonzero_demo_effect": bool(effect_m > 0.002),
                }
            )
    return rows


def _primary_target_from_demo(
    target_instances: list[str],
    positions_by_target: dict[str, np.ndarray],
    contacts_by_target: dict[str, np.ndarray],
    *,
    horizon: int,
) -> tuple[str, list[dict[str, Any]]]:
    """Choose one manipulated target using demonstration-only physical signals."""

    summaries: list[dict[str, Any]] = []
    for order, target_instance in enumerate(target_instances):
        positions = np.asarray(positions_by_target[target_instance], dtype=np.float64)
        contacts = np.asarray(contacts_by_target[target_instance], dtype=bool)
        horizon_motion = np.linalg.norm(positions[horizon:] - positions[:-horizon], axis=-1)
        summaries.append(
            {
                "target_instance": target_instance,
                "max_horizon_displacement_m": float(horizon_motion.max(initial=0.0)),
                "contact_frame_count": int(contacts.sum()),
                "original_target_order": order,
            }
        )
    selected = max(
        summaries,
        key=lambda row: (
            row["max_horizon_displacement_m"],
            row["contact_frame_count"],
            -row["original_target_order"],
        ),
    )
    return str(selected["target_instance"]), summaries


def prepare_task(suite: str, task_index: int, output_root: Path, seed: int) -> dict[str, Any]:
    canonical = _canonical_map()
    task_name = canonical[suite][task_index]
    identity = {
        "base_suite": suite,
        "base_task_index": task_index,
        "base_task_name": task_name,
        "variant": "Standard",
        "initial_state_index": 0,
    }
    language = _base_language(identity)
    episode = _first_episode(suite, language)
    episode_index = int(episode["episode_index"])
    actions = _demo_actions(suite, episode_index)
    if len(actions) <= 16:
        raise RuntimeError(f"Demo {suite}/{episode_index} is shorter than 16 actions.")
    target_map = json.loads(
        (ROOT / "configs/mask/libero_oracle_target_instances.json").read_text(
            encoding="utf-8"
        )
    )
    target_instances = list(target_map[language])
    task, _ = _standard_task(identity)
    states = torch.load(
        PLUS_ROOT / "init_files" / suite / f"{task_name}.pruned_init",
        weights_only=False,
    )


    resolver_env, _ = get_libero_env(
        task, LIBERO_ENV_RESOLUTION, seed, segmentation=False
    )
    try:
        demo_frame0 = _demo_images(suite, episode_index, 0)
        alignment = _resolve_initial_state(resolver_env, states, demo_frame0)
        initial_index = int(alignment["selected"]["initial_state_index"])
    finally:
        resolver_env.close()

    env, _ = get_libero_env(task, LIBERO_ENV_RESOLUTION, seed, segmentation=False)
    try:
        observation = _settle(env, states[initial_index])
        target_body_ids = {
            target_instance: _target_body_ids(env, target_instance)
            for target_instance in target_instances
        }
        positions_by_target: dict[str, list[list[float]]] = {
            target_instance: [] for target_instance in target_instances
        }
        contacts_by_target: dict[str, list[bool]] = {
            target_instance: [] for target_instance in target_instances
        }
        comparison_frames = sorted({0, len(actions) // 2, len(actions) - 1})
        trajectory_alignment = []
        for frame in range(len(actions) + 1):
            for target_instance in target_instances:
                positions_by_target[target_instance].append(
                    _target_pose(env, target_instance)["position_world_m"]
                )
                contacts_by_target[target_instance].append(
                    _target_robot_contact(env, target_body_ids[target_instance])
                )
            if frame in comparison_frames:
                demo = _demo_images(suite, episode_index, frame)
                external_mae, wrist_mae = _frame_mae(observation, demo)
                trajectory_alignment.append(
                    {
                        "frame": frame,
                        "external_mae": external_mae,
                        "wrist_mae": wrist_mae,
                    }
                )
            if frame < len(actions):
                observation, _, _, _ = env.step(actions[frame])
    finally:
        env.close()

    positions_arrays = {
        target_instance: np.asarray(positions, dtype=np.float64)
        for target_instance, positions in positions_by_target.items()
    }
    contact_arrays = {
        target_instance: np.asarray(contacts, dtype=bool)
        for target_instance, contacts in contacts_by_target.items()
    }
    target_instance, target_selection_candidates = _primary_target_from_demo(
        target_instances,
        positions_arrays,
        contact_arrays,
        horizon=16,
    )
    positions_array = positions_arrays[target_instance]
    contact_array = contact_arrays[target_instance]
    profile = _physical_profile(positions_array, contact_array, horizon=16)
    states_payload = _selected_state_rows(positions_array, contact_array, horizon=16)
    payload = {
        "schema_version": "future_action_demo_motion_profile_v3",
        "trajectory_environment_contract": "fresh_env_after_initial_state_resolution",
        "selection_inputs": [
            "demo_target_object_displacement",
            "demo_robot_target_contact",
            "demo_target_object_velocity",
            "demo_effect_magnitude",
        ],
        "model_outputs_used": False,
        "rollout_outcomes_used": False,
        "selection_algorithm": "phase_balanced_physical_v2_mid_vs_late",
        "suite": suite,
        "task_index": task_index,
        "task_name": task_name,
        "language": language,
        "demo_episode_index": episode_index,
        "demo_length": len(actions),
        "temporal_horizon": 16,
        "target_instance": target_instance,
        "target_instances_considered": target_instances,
        "primary_target_selection": "largest_demo_horizon_displacement_then_contact",
        "primary_target_selection_candidates": target_selection_candidates,
        "initial_state_index": initial_index,
        "initial_state_alignment": alignment,
        "trajectory_alignment": trajectory_alignment,
        "contact_frame_count": int(contact_array.sum()),
        "selected_states": states_payload,
        "position_world_m": positions_array.tolist(),
        "contact": contact_array.tolist(),
        "velocity_m_per_step": profile.velocity.tolist(),
        "horizon_effect_m": profile.horizon_effect.tolist(),
        "cumulative_displacement_m": profile.cumulative_displacement.tolist(),
    }
    output = output_root / f"{suite}__task{task_index:02d}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[demo-profile] {suite}/task{task_index:02d} episode={episode_index} "
        f"init={initial_index} contact_frames={int(contact_array.sum())} "
        f"nonzero={sum(row['nonzero_demo_effect'] for row in states_payload)}/8 "
        f"output={output}",
        flush=True,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS))
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "artifacts/future_action_targeted_replay/v2_phase_balanced/demo_profiles",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="Write only per-task profiles (useful for parallel smoke preparation).",
    )
    parser.add_argument(
        "--reselect-existing",
        action="store_true",
        help="Recompute phase slots from existing physical trajectories without rerendering.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse an existing per-task profile so interrupted full-40 preparation can resume.",
    )
    args = parser.parse_args()
    outputs = []
    for item in args.tasks:
        suite, raw_index = item.split(":", maxsplit=1)
        task_index = int(raw_index)
        path = args.output_root / f"{suite}__task{task_index:02d}.json"
        if args.skip_existing and path.is_file() and not args.reselect_existing:
            payload = json.loads(path.read_text(encoding="utf-8"))
            outputs.append(payload)
            print(f"[demo-profile] reuse-existing {path}", flush=True)
        elif args.reselect_existing:
            payload = json.loads(path.read_text(encoding="utf-8"))
            positions = np.asarray(payload["position_world_m"], dtype=np.float64)
            contact = np.asarray(payload["contact"], dtype=bool)
            payload["selected_states"] = _selected_state_rows(
                positions, contact, horizon=int(payload["temporal_horizon"])
            )
            payload["selection_algorithm"] = "phase_balanced_physical_v2_mid_vs_late"
            path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            outputs.append(payload)
            print(f"[demo-profile] reselected {path}", flush=True)
        else:
            outputs.append(prepare_task(suite, task_index, args.output_root, args.seed))
    if not args.skip_index:
        index = {
            "schema_version": "future_action_demo_profile_index_v2",
            "profile_count": len(outputs),
            "profiles": [
                {
                    "suite": row["suite"],
                    "task_index": row["task_index"],
                    "path": f"{row['suite']}__task{int(row['task_index']):02d}.json",
                }
                for row in outputs
            ],
        }
        (args.output_root / "index.json").write_text(
            json.dumps(index, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
