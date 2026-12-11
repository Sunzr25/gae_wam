#!/usr/bin/env python3
"""Collect paired LIBERO cases where ImageWAM fails and GeoEffect succeeds."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "src", ROOT / "experiments/libero"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.libero.benchmark_backend import get_benchmark_dict  # noqa: E402
from experiments.libero.eval_libero_single import (  # noqa: E402
    _get_max_steps,
    _obs_to_model_input,
    fingerprint_initial_state,
)
from experiments.libero.libero_utils import (  # noqa: E402
    LIBERO_ENV_RESOLUTION,
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    save_rollout_video,
)
from scripts.analysis.run_future_action_targeted_replay import (  # noqa: E402
    ARM_CONFIGS,
    _demo_pair,
    _executable_action,
    _inference_kwargs,
    _load_arm,
    _raw_combined_image,
    _target_instances,
    _target_pose,
)
from gae_wam.diagnostics.future_action import tensor_image_to_uint8  # noqa: E402
from gae_wam.diagnostics.targeted_replay import (  # noqa: E402
    capture_simulator_snapshot,
    restore_simulator_snapshot,
)
from gae_wam.utils.pytorch_utils import set_global_seed  # noqa: E402


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _save_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(path)


def _combined_raw_view(images: dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate(
        [np.asarray(images["image"], dtype=np.uint8), np.asarray(images["wrist_image"], dtype=np.uint8)],
        axis=1,
    )


def _position(pose: dict[str, Any]) -> np.ndarray:
    return np.asarray(pose["position_world_m"], dtype=np.float64)


def _decode_endpoint_from_existing_action(
    model: Any,
    infer_kwargs: dict[str, Any],
    action: torch.Tensor,
) -> np.ndarray:
    """Decode the image endpoint after the policy action has been fixed."""

    allowed = {
        "prompt",
        "input_image",
        "input_mask",
        "proprio",
        "context",
        "context_mask",
        "num_inference_steps",
        "sigma_shift",
        "seed",
        "rand_device",
        "camera_intrinsics_cv",
        "world_to_camera_cv",
        "view_valid",
        "camera_image_size",
        "initial_target_mask",
    }
    video_kwargs = {
        key: (value.clone() if torch.is_tensor(value) else value)
        for key, value in infer_kwargs.items()
        if key in allowed
    }
    video_kwargs["action_condition"] = action.detach().float().cpu().clone()
    with torch.no_grad():
        output = model.infer_video_flux2(**video_kwargs)
    return tensor_image_to_uint8(output["image"])


def _resolve_case_task(
    identity: dict[str, Any], benchmark_cache: dict[str, Any]
) -> tuple[Any, Any, str]:
    suite = str(identity["base_suite"])
    if suite not in benchmark_cache:
        benchmark_cache[suite] = get_benchmark_dict()[suite]()
    benchmark = benchmark_cache[suite]
    task_id = int(identity["base_task_index"])
    trial_id = int(identity["trial_id"])
    task = benchmark.get_task(task_id)
    initial_state = benchmark.get_task_init_states(task_id)[trial_id]
    fingerprint = fingerprint_initial_state(initial_state)
    if fingerprint != identity["initial_state_fingerprint"]:
        raise RuntimeError(
            f"Initial-state mismatch for {identity['identity_id']}: "
            f"{fingerprint} != {identity['initial_state_fingerprint']}"
        )
    if str(task.language) != str(identity["task_language"]):
        raise RuntimeError(
            f"Task-language mismatch for {identity['identity_id']}: "
            f"{task.language!r} != {identity['task_language']!r}"
        )
    return task, initial_state, fingerprint


def _prepare_inference(
    *,
    obs: dict[str, Any],
    cfg: Any,
    model: Any,
    processor: Any,
    task_language: str,
    device: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    input_h, input_w = [int(value) for value in cfg.data.train.video_size]
    model_input, proprio, _ = _obs_to_model_input(
        obs,
        cfg,
        processor,
        input_w,
        input_h,
        device,
        model.torch_dtype,
    )
    return model_input, _inference_kwargs(
        cfg=cfg,
        model_input=model_input,
        proprio=proprio,
        task_language=task_language,
    )


def _roll_closed_loop_episode(
    *,
    env: Any,
    initial_state: Any,
    suite: str,
    task_language: str,
    cfg: Any,
    model: Any,
    processor: Any,
    device: str,
    target_instance: str | None = None,
    record: bool = False,
    snapshot_dir: Path | None = None,
) -> tuple[bool, list[dict[str, Any]], list[dict[str, np.ndarray]]]:
    """Run one episode with the exact paper-matched action/replan loop."""

    env.reset()
    obs = env.set_init_state(initial_state)
    wait_steps = int(cfg.EVALUATION.get("num_steps_wait", 30))
    for _ in range(wait_steps):
        obs, _, _, _ = env.step(get_libero_dummy_action())
    action_horizon = int(cfg.EVALUATION.action_horizon)
    replan_steps = int(cfg.EVALUATION.replan_steps)
    max_steps = int(_get_max_steps(suite))
    environment_step = wait_steps
    done = False
    replan_index = 0
    trajectory_replans: list[dict[str, Any]] = []
    replay_images: list[dict[str, np.ndarray]] = []
    while environment_step < max_steps + wait_steps and not done:
        snapshot_path = None
        if record and snapshot_dir is not None:
            snapshot_dir.mkdir(parents=True, exist_ok=True)
            snapshot_path = snapshot_dir / f"replan_{replan_index:03d}.pt"
            torch.save(capture_simulator_snapshot(env), snapshot_path)
        _, infer_kwargs = _prepare_inference(
            obs=obs,
            cfg=cfg,
            model=model,
            processor=processor,
            task_language=task_language,
            device=device,
        )
        with torch.no_grad():
            raw_action = model.infer_action(**infer_kwargs)["action"].detach().float().cpu()
        actions = _executable_action(raw_action, processor, cfg)
        if actions.shape[0] != action_horizon:
            raise RuntimeError(f"Unexpected action shape: {actions.shape}")
        before_pose = _target_pose(env, target_instance) if record else None
        replan_start_step = environment_step
        for action in actions[:replan_steps]:
            obs, _, done, _ = env.step(action)
            if record:
                replay_images.append(get_libero_image(obs))
            if done:
                break
            environment_step += 1
            if environment_step >= max_steps + wait_steps:
                break
        if record:
            after_pose = _target_pose(env, target_instance)
            trajectory_replans.append(
                {
                    "replan_index": replan_index,
                    "environment_step": replan_start_step,
                    "target_instance": target_instance,
                    "object_pose_before": before_pose,
                    "object_pose_after_closed_loop_t12": after_pose,
                    "closed_loop_translation_m": (
                        _position(after_pose) - _position(before_pose)
                    ).tolist(),
                    "closed_loop_translation_norm_m": float(
                        np.linalg.norm(_position(after_pose) - _position(before_pose))
                    ),
                    "snapshot_path": (
                        str(snapshot_path.relative_to(snapshot_dir.parent))
                        if snapshot_path is not None
                        else None
                    ),
                }
            )
        replan_index += 1
    return bool(done), trajectory_replans, replay_images


def _run_trajectory(
    *,
    arm: str,
    identity: dict[str, Any],
    cfg: Any,
    model: Any,
    processor: Any,
    benchmark_cache: dict[str, Any],
    targets_by_language: dict[str, list[str]],
    output_root: Path,
    device: str,
) -> dict[str, Any]:
    suite = str(identity["base_suite"])
    task_id = int(identity["base_task_index"])
    trial_id = int(identity["trial_id"])
    task, _, fingerprint = _resolve_case_task(identity, benchmark_cache)
    initial_states = benchmark_cache[suite].get_task_init_states(task_id)
    target_instances = targets_by_language.get(str(task.language), [])
    if not target_instances:
        raise KeyError(f"No target mapping for {task.language!r}.")


    target_instance = str(target_instances[0])

    env, task_description = get_libero_env(
        task, LIBERO_ENV_RESOLUTION, int(cfg.seed), segmentation=False
    )
    case_dir = output_root / "cases" / identity["identity_id"] / arm


    if case_dir.exists() and not (case_dir / "record.json").is_file():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    trajectory_replans: list[dict[str, Any]] = []
    replay_images: list[dict[str, np.ndarray]] = []
    try:
        action_horizon = int(cfg.EVALUATION.action_horizon)
        replan_steps = int(cfg.EVALUATION.replan_steps)
        if action_horizon != 16 or replan_steps != 12:
            raise RuntimeError(
                f"Paper-matched temporal contract changed: horizon={action_horizon}, "
                f"replan={replan_steps}."
            )


        done = False
        for sequence_trial in range(trial_id + 1):
            is_target = sequence_trial == trial_id
            done, trial_replans, trial_images = _roll_closed_loop_episode(
                env=env,
                initial_state=initial_states[sequence_trial],
                suite=suite,
                task_language=str(task.language),
                cfg=cfg,
                model=model,
                processor=processor,
                device=device,
                target_instance=target_instance if is_target else None,
                record=is_target,
                snapshot_dir=(case_dir / "snapshots") if is_target else None,
            )
            if is_target:
                trajectory_replans = trial_replans
                replay_images = trial_images

        expected_success = bool(identity[f"expected_{arm}_success"])
        if bool(done) != expected_success:
            raise RuntimeError(
                f"Outcome reproduction failed for {identity['identity_id']}/{arm}: "
                f"observed={bool(done)} expected={expected_success}."
            )
        if not replay_images:
            raise RuntimeError("Closed-loop rollout produced no rendered frames.")

        generated_video = Path(
            save_rollout_video(
                case_dir,
                replay_images,
                f"task{task_id}_trial{trial_id}",
                success=bool(done),
                task_description=task_description,
            )
        )
        trajectory_path = case_dir / "closed_loop_trajectory.mp4"
        generated_video.replace(trajectory_path)
        _save_png(case_dir / "closed_loop_final.png", _combined_raw_view(replay_images[-1]))

        result = {
            "schema_version": "libero_geoeffect_bad_case_trajectory_v1",
            "arm": arm,
            "identity": identity,
            "success": bool(done),
            "checkpoint": str(cfg.ckpt),
            "task_language": str(task.language),
            "initial_state_fingerprint": fingerprint,
            "action_horizon": action_horizon,
            "closed_loop_replan_steps": replan_steps,
            "replan_count": len(trajectory_replans),
            "target_instance": target_instance,
            "trajectory_replans": trajectory_replans,
            "paths": {
                "closed_loop_trajectory": "closed_loop_trajectory.mp4",
                "closed_loop_final": "closed_loop_final.png",
            },
        }
        _atomic_json(case_dir / "record.json", result)
        return result
    finally:
        env.close()


def _run_endpoint_diagnostic(
    *,
    arm: str,
    identity: dict[str, Any],
    key_replan_index: int,
    cfg: Any,
    model: Any,
    processor: Any,
    benchmark_cache: dict[str, Any],
    targets_by_language: dict[str, list[str]],
    output_root: Path,
    device: str,
) -> dict[str, Any]:
    suite = str(identity["base_suite"])
    task, initial_state, _ = _resolve_case_task(identity, benchmark_cache)
    target_instance = str(targets_by_language[str(task.language)][0])
    env, _ = get_libero_env(task, LIBERO_ENV_RESOLUTION, int(cfg.seed), segmentation=False)
    try:
        env.reset()
        env.set_init_state(initial_state)
        case_dir = output_root / "cases" / identity["identity_id"] / arm
        trajectory = json.loads((case_dir / "record.json").read_text(encoding="utf-8"))
        snapshot_rel = trajectory["trajectory_replans"][key_replan_index].get(
            "snapshot_path"
        )
        if not snapshot_rel:
            raise RuntimeError(
                f"Trajectory has no snapshot for replan {key_replan_index}: {case_dir}"
            )
        snapshot_path = case_dir / snapshot_rel
        snapshot = torch.load(snapshot_path, map_location="cpu", weights_only=False)
        obs = restore_simulator_snapshot(env, snapshot)
        replan_steps = int(cfg.EVALUATION.replan_steps)
        action_horizon = int(cfg.EVALUATION.action_horizon)
        model_input, infer_kwargs = _prepare_inference(
            obs=obs,
            cfg=cfg,
            model=model,
            processor=processor,
            task_language=str(task.language),
            device=device,
        )
        with torch.no_grad():
            raw_action = model.infer_action(**infer_kwargs)["action"].detach().float().cpu()
        actions = _executable_action(raw_action, processor, cfg)
        current_image = _raw_combined_image(model_input)
        before_pose = _target_pose(env, target_instance)
        predicted_endpoint = _decode_endpoint_from_existing_action(
            model, infer_kwargs, raw_action
        )
        for action in actions[:action_horizon]:
            obs, _, _, _ = env.step(action)
        after_pose = _target_pose(env, target_instance)
        input_h, input_w = [int(value) for value in cfg.data.train.video_size]
        executed_input, _, _ = _obs_to_model_input(
            obs,
            cfg,
            processor,
            input_w,
            input_h,
            device,
            model.torch_dtype,
        )
        executed_endpoint = _raw_combined_image(executed_input)

        endpoint_dir = case_dir / "key_endpoint"
        _save_png(endpoint_dir / "current.png", current_image)
        _save_png(endpoint_dir / "predicted_image_edit_t16.png", predicted_endpoint)
        _save_png(endpoint_dir / "executed_open_loop_t16.png", executed_endpoint)
        demo_current, demo_future = _demo_pair(suite, str(task.language))
        if demo_current is not None:
            _save_png(endpoint_dir / "demo_current_reference.png", demo_current)
        if demo_future is not None:
            _save_png(endpoint_dir / "demo_t16_reference.png", demo_future)
        record = {
            "schema_version": "libero_geoeffect_bad_case_endpoint_v1",
            "arm": arm,
            "key_replan_index": key_replan_index,
            "temporal_horizon": action_horizon,
            "closed_loop_prefix_replan_steps": replan_steps,
            "policy_action_computed_before_image_decode": True,
            "image_decode_feedback_to_action": False,
            "snapshot_source": str(snapshot_path),
            "target_instance": target_instance,
            "object_pose_before": before_pose,
            "object_pose_after_open_loop_t16": after_pose,
            "open_loop_translation_m": (_position(after_pose) - _position(before_pose)).tolist(),
            "open_loop_translation_norm_m": float(
                np.linalg.norm(_position(after_pose) - _position(before_pose))
            ),
            "action_chunk": actions.tolist(),
            "paths": {
                "current": "current.png",
                "predicted_image_edit_t16": "predicted_image_edit_t16.png",
                "executed_open_loop_t16": "executed_open_loop_t16.png",
                "demo_t16_reference": "demo_t16_reference.png" if demo_future is not None else None,
            },
        }
        _atomic_json(endpoint_dir / "record.json", record)
        return record
    finally:
        env.close()


def _fit_panel(path: Path | None, size: tuple[int, int]) -> Image.Image:
    if path is None or not path.is_file():
        return Image.new("RGB", size, (62, 62, 62))
    return Image.open(path).convert("RGB").resize(size, Image.Resampling.BILINEAR)


def _render_case_sheet(output_root: Path, identity: dict[str, Any], records: dict[str, dict[str, Any]]) -> dict[str, Any]:


    geo_replans = records["geoeffect"]["trajectory_replans"]
    key_index = max(
        range(len(geo_replans)),
        key=lambda index: float(geo_replans[index]["closed_loop_translation_norm_m"]),
    )
    panel_size = (448, 224)
    columns = (
        ("Current @ key replan", "current.png"),
        ("Image-edit endpoint t+16", "predicted_image_edit_t16.png"),
        ("Executed endpoint t+16", "executed_open_loop_t16.png"),
        ("Closed-loop final", None),
        ("Demo endpoint t+16 (ref)", None),
    )
    label_h = 30
    title_h = 74
    row_label_w = 150
    width = row_label_w + panel_size[0] * len(columns)
    height = title_h + 2 * (label_h + panel_size[1])
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), identity["task_language"], fill=(0, 0, 0))
    draw.text(
        (12, 36),
        f"{identity['base_suite']} task={identity['base_task_index']} trial={identity['trial_id']} | key replan={key_index}",
        fill=(55, 55, 55),
    )
    for column, (label, _) in enumerate(columns):
        x = row_label_w + column * panel_size[0]
        draw.rectangle((x, title_h, x + panel_size[0], title_h + label_h), fill=(25, 25, 25))
        draw.text((x + 8, title_h + 8), label, fill="white")

    for row, arm in enumerate(("imagewam", "geoeffect")):
        record = records[arm]
        arm_dir = output_root / "cases" / identity["identity_id"] / arm
        endpoint_dir = arm_dir / "key_endpoint"
        y = title_h + label_h + row * (label_h + panel_size[1])
        status = "FAIL" if not record["success"] else "SUCCESS"
        draw.rectangle((0, y, row_label_w, y + panel_size[1]), fill=(235, 235, 235))
        draw.text((10, y + 74), arm.upper(), fill=(0, 0, 0))
        draw.text((10, y + 100), status, fill=((175, 30, 30) if not record["success"] else (25, 130, 55)))
        draw.text((10, y + 126), f"replan {key_index}", fill=(60, 60, 60))
        paths = [
            endpoint_dir / "current.png",
            endpoint_dir / "predicted_image_edit_t16.png",
            endpoint_dir / "executed_open_loop_t16.png",
            arm_dir / "closed_loop_final.png",
            endpoint_dir / "demo_t16_reference.png",
        ]
        for column, path in enumerate(paths):
            x = row_label_w + column * panel_size[0]
            canvas.paste(_fit_panel(path, panel_size), (x, y))

    case_dir = output_root / "cases" / identity["identity_id"]
    sheet_path = case_dir / "endpoint_comparison.png"
    canvas.save(sheet_path)
    summary = {
        "identity": identity,
        "key_replan_selection": "maximum GeoEffect closed-loop t12 manipulated-object translation",
        "key_replan_index": key_index,
        "imagewam_replan_index": key_index,
        "geoeffect_replan_index": key_index,
        "imagewam_success": records["imagewam"]["success"],
        "geoeffect_success": records["geoeffect"]["success"],
        "paths": {
            "comparison": "endpoint_comparison.png",
            "imagewam_video": "gae_wam/closed_loop_trajectory.mp4",
            "geoeffect_video": "geoeffect/closed_loop_trajectory.mp4",
        },
    }
    _atomic_json(case_dir / "case_summary.json", summary)
    return summary


def _write_index(output_root: Path, summaries: list[dict[str, Any]]) -> None:
    lines = [
        "# ImageWAM bad cases recovered by GeoEffect",
        "",
        "All cases are exact-paired Standard LIBERO seed-42 identities from the paper-matched evaluation.",
        "The trajectory uses the published 12-step closed-loop replanning interval. The predicted and executed",
        "endpoint panels use a snapshot fork and the complete 16-action chunk from one forward pass.",
        "",
    ]
    for index, summary in enumerate(summaries, start=1):
        identity = summary["identity"]
        rel = Path("cases") / identity["identity_id"]
        lines.extend(
            [
                f"## Case {index}: {identity['task_language']}",
                "",
                f"- Identity: `{identity['base_suite']}/task{identity['base_task_index']}/trial{identity['trial_id']}`",
                f"- Selected replan: `{summary['key_replan_index']}`",
                f"- Endpoint sheet: [{rel / 'endpoint_comparison.png'}]({rel / 'endpoint_comparison.png'})",
                f"- ImageWAM failure video: [{rel / 'gae_wam/closed_loop_trajectory.mp4'}]({rel / 'gae_wam/closed_loop_trajectory.mp4'})",
                f"- GeoEffect success video: [{rel / 'geoeffect/closed_loop_trajectory.mp4'}]({rel / 'geoeffect/closed_loop_trajectory.mp4'})",
                "",
            ]
        )
    (output_root / "README.md").write_text("\n".join(lines), encoding="utf-8")
    _atomic_json(
        output_root / "index.json",
        {
            "schema_version": "libero_geoeffect_bad_case_package_v1",
            "case_count": len(summaries),
            "cases": summaries,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "artifacts/future_action_bad_cases/v1/selection_manifest.json",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "artifacts/future_action_bad_cases/v1",
    )
    parser.add_argument("--arms", nargs="+", choices=tuple(ARM_CONFIGS), default=list(ARM_CONFIGS))
    parser.add_argument("--imagewam-config", type=Path, default=ARM_CONFIGS["imagewam"])
    parser.add_argument("--geoeffect-config", type=Path, default=ARM_CONFIGS["geoeffect"])
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-cases", type=int, default=None)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    identities = list(manifest["cases"])
    if args.max_cases is not None:
        identities = identities[: args.max_cases]
    if not identities:
        raise ValueError("No cases selected.")
    args.output_root.mkdir(parents=True, exist_ok=True)
    configs = {"imagewam": args.imagewam_config, "geoeffect": args.geoeffect_config}
    targets = _target_instances()
    records_by_case: dict[str, dict[str, dict[str, Any]]] = {
        identity["identity_id"]: {} for identity in identities
    }


    for arm in args.arms:
        print(f"[bad-cases] trajectory loading arm={arm} config={configs[arm]}", flush=True)


        from omegaconf import OmegaConf

        config_seed = int(OmegaConf.load(configs[arm]).seed)
        set_global_seed(config_seed, get_worker_init_fn=False)
        cfg, model, processor, _ = _load_arm(configs[arm], args.device)
        benchmark_cache: dict[str, Any] = {}
        try:
            for position, identity in enumerate(identities, start=1):
                set_global_seed(config_seed, get_worker_init_fn=False)
                record_path = (
                    args.output_root / "cases" / identity["identity_id"] / arm / "record.json"
                )
                if record_path.is_file():
                    print(
                        f"[bad-cases] {arm} {position}/{len(identities)} reuse {identity['identity_id']}",
                        flush=True,
                    )
                    record = json.loads(record_path.read_text(encoding="utf-8"))
                else:
                    print(
                        f"[bad-cases] {arm} {position}/{len(identities)} run {identity['identity_id']}",
                        flush=True,
                    )
                    record = _run_trajectory(
                        arm=arm,
                        identity=identity,
                        cfg=cfg,
                        model=model,
                        processor=processor,
                        benchmark_cache=benchmark_cache,
                        targets_by_language=targets,
                        output_root=args.output_root,
                        device=args.device,
                    )
                records_by_case[identity["identity_id"]][arm] = record
        finally:
            del model, processor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if set(args.arms) == {"imagewam", "geoeffect"}:


        key_indices = {}
        for identity in identities:
            geo_replans = records_by_case[identity["identity_id"]]["geoeffect"][
                "trajectory_replans"
            ]
            key_indices[identity["identity_id"]] = max(
                range(len(geo_replans)),
                key=lambda index: float(
                    geo_replans[index]["closed_loop_translation_norm_m"]
                ),
            )
        for arm in args.arms:
            print(f"[bad-cases] endpoint loading arm={arm}", flush=True)
            config_seed = int(OmegaConf.load(configs[arm]).seed)
            set_global_seed(config_seed, get_worker_init_fn=False)
            cfg, model, processor, _ = _load_arm(configs[arm], args.device)
            benchmark_cache = {}
            try:
                for position, identity in enumerate(identities, start=1):
                    set_global_seed(config_seed, get_worker_init_fn=False)
                    endpoint_path = (
                        args.output_root
                        / "cases"
                        / identity["identity_id"]
                        / arm
                        / "key_endpoint"
                        / "record.json"
                    )
                    key_index = key_indices[identity["identity_id"]]
                    if endpoint_path.is_file():
                        endpoint_record = json.loads(
                            endpoint_path.read_text(encoding="utf-8")
                        )
                        if int(endpoint_record["key_replan_index"]) != key_index:
                            shutil.rmtree(endpoint_path.parent)
                            endpoint_record = _run_endpoint_diagnostic(
                                arm=arm,
                                identity=identity,
                                key_replan_index=key_index,
                                cfg=cfg,
                                model=model,
                                processor=processor,
                                benchmark_cache=benchmark_cache,
                                targets_by_language=targets,
                                output_root=args.output_root,
                                device=args.device,
                            )
                    else:
                        print(
                            f"[bad-cases] endpoint {arm} {position}/{len(identities)} "
                            f"replan={key_index} {identity['identity_id']}",
                            flush=True,
                        )
                        endpoint_record = _run_endpoint_diagnostic(
                            arm=arm,
                            identity=identity,
                            key_replan_index=key_index,
                            cfg=cfg,
                            model=model,
                            processor=processor,
                            benchmark_cache=benchmark_cache,
                            targets_by_language=targets,
                            output_root=args.output_root,
                            device=args.device,
                        )
                    records_by_case[identity["identity_id"]][arm][
                        "key_endpoint"
                    ] = endpoint_record
            finally:
                del model, processor
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        summaries = [
            _render_case_sheet(args.output_root, identity, records_by_case[identity["identity_id"]])
            for identity in identities
        ]
        _write_index(args.output_root, summaries)
        print(f"[bad-cases] package ready: {args.output_root}", flush=True)


if __name__ == "__main__":
    main()
