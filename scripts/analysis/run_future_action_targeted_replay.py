#!/usr/bin/env python3
"""Run the gated phase-balanced Future--Action targeted-replay smoke."""

from __future__ import annotations

import argparse
import contextlib
import gc
import io
import json
import os
import re
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT, ROOT / "src", ROOT / "experiments/libero"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from experiments.libero.eval_libero_single import (
    _center_crop_resize_mask,
    _denormalize_action,
    _load_model_checkpoint,
    _mixed_precision_to_model_dtype,
    _obs_to_model_input,
    _resolve_dataset_stats_path,
    _resolve_model_cfg,
)
from experiments.libero.libero_utils import (
    LIBERO_ENV_RESOLUTION,
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    invert_gripper_action,
)
from experiments.target3d_runtime import libero_geometry_from_sim
from gae_wam.datasets.lerobot.processors.imagewam_processor import ImageWAMProcessor
from gae_wam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from gae_wam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from gae_wam.diagnostics.future_action import (
    action_equivalence,
    infer_action_and_endpoint,
    tensor_image_to_uint8,
)
from gae_wam.diagnostics.targeted_replay import (
    capture_simulator_snapshot,
    restore_simulator_snapshot,
    snapshot_state_error,
)


PLUS_ROOT = ROOT / "third_party/LIBERO-plus/libero/libero"
DATA_ROOT = Path("/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2")
FFMPEG = Path(
    "/data/user/mask3dimagewam/.target3d_venv/lib/python3.11/"
    "site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
)
ARM_CONFIGS = {
    "imagewam": next(
        (ROOT / "evaluate_results/libero_imagewam_paper_repro_full40").rglob(
            "libero_spatial/eval_config_gpu0_task0.yaml"
        )
    ),
    "geoeffect": next(
        (
            ROOT
            / "evaluate_results/libero_geoeffect_paper_matched_full40"
            / "libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1"
        ).rglob("eval_config_gpu0_task4.yaml")
    ),
}


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _bddl_language(path: Path) -> str:
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.lower().startswith("(:language"):
            return line[len("(:language") :].strip().rstrip(")").strip()
    raise ValueError(f"No :language in {path}.")


def _dataset_task_languages(suite: str) -> list[str]:
    dataset = DATA_ROOT / f"{suite}_no_noops_lerobot"
    ordered: list[str] = []
    for line in (dataset / "meta/episodes.jsonl").read_text(encoding="utf-8").splitlines():
        tasks = json.loads(line).get("tasks", [])
        if len(tasks) != 1:
            raise ValueError(f"Expected one task per episode in {dataset}.")
        language = str(tasks[0])
        if language not in ordered:
            ordered.append(language)
    return ordered


def _base_language(identity: dict[str, Any]) -> str:
    canonical = str(identity["base_task_name"])
    canonical = re.sub(r"^[A-Z_]+_SCENE\d+_", "", canonical)
    language = canonical.replace("_", " ").lower()
    available = _dataset_task_languages(str(identity["base_suite"]))
    if language not in available:
        raise KeyError(
            f"Canonical task language {language!r} is absent from "
            f"{identity['base_suite']} metadata."
        )
    return language


def _standard_task(identity: dict[str, Any]) -> tuple[Any, Any]:
    suite = identity["base_suite"]
    name = identity["base_task_name"]
    bddl = PLUS_ROOT / "bddl_files" / suite / f"{name}.bddl"
    init = PLUS_ROOT / "init_files" / suite / f"{name}.pruned_init"
    task = SimpleNamespace(
        name=name,


        language=_base_language(identity),
        problem="Libero",
        problem_folder=suite,
        bddl_file=bddl.name,
        init_states_file=init.name,
    )
    states = torch.load(init, weights_only=False)
    return task, states[int(identity["initial_state_index"])]


def _resolve_task(
    identity: dict[str, Any], benchmark_cache: dict[str, Any]
) -> tuple[Any, Any]:
    if identity["variant"] == "Standard":
        return _standard_task(identity)
    suite = str(identity["base_suite"])
    if suite not in benchmark_cache:
        from libero.libero import benchmark

        with contextlib.redirect_stdout(io.StringIO()):
            benchmark_cache[suite] = benchmark.get_benchmark_dict()[suite]()
    task_suite = benchmark_cache[suite]
    task_id = int(identity["plus_task_id"])
    task = task_suite.get_task(task_id)
    if task.name != identity["plus_task_name"]:
        raise RuntimeError(
            f"Manifest/task mismatch for {suite}/{task_id}: {task.name!r} != "
            f"{identity['plus_task_name']!r}."
        )
    states = task_suite.get_task_init_states(task_id)
    return task, states[int(identity["initial_state_index"])]


def _target_instances() -> dict[str, list[str]]:
    return json.loads(
        (ROOT / "configs/mask/libero_oracle_target_instances.json").read_text(
            encoding="utf-8"
        )
    )


def _resolve_target_instance(
    identity: dict[str, Any],
    base_language: str,
    target_map: dict[str, list[str]],
) -> str:
    """Resolve the model-independent primary target frozen in the manifest."""

    mapped = target_map.get(base_language)
    if not mapped:
        raise KeyError(f"No oracle target mapping for {base_language!r}.")
    selected = identity.get("primary_target_instance")
    if selected is None:

        if len(mapped) != 1:
            raise ValueError(
                "A multi-target identity must freeze primary_target_instance; "
                f"language={base_language!r}, candidates={mapped}."
            )
        return str(mapped[0])
    selected = str(selected)
    if selected not in mapped:
        raise ValueError(
            f"Manifest primary target {selected!r} is not in the oracle mapping "
            f"for {base_language!r}: {mapped}."
        )
    return selected


def _oracle_masks_by_view(
    obs: dict[str, Any],
    env: Any,
    target_instance: str,
    processor: ImageWAMProcessor,
) -> np.ndarray:
    if target_instance not in env.instance_to_id:
        raise KeyError(
            f"Target instance {target_instance!r} absent; available={sorted(env.instance_to_id)}"
        )
    target_id = int(env.instance_to_id[target_instance])
    keys = (
        "agentview_segmentation_instance",
        "robot0_eye_in_hand_segmentation_instance",
    )
    masks = []
    for camera_index in range(int(processor.num_output_cameras)):
        segmentation = np.asarray(obs[keys[camera_index]]).squeeze(-1)
        segmentation = np.ascontiguousarray(segmentation[::-1, ::-1])
        binary = segmentation == target_id
        shape = processor.shape_meta["images"][camera_index]["shape"]
        masks.append(
            _center_crop_resize_mask(
                binary, width=int(shape[2]), height=int(shape[1])
            )
        )
    return np.stack(masks)


def _target_pose(env: Any, target_instance: str) -> dict[str, Any]:
    body_names = [str(name) for name in env.sim.model.body_names]
    candidates = (
        f"{target_instance}_main",
        target_instance,
    )
    body_name = next((name for name in candidates if name in body_names), None)
    if body_name is None:
        prefixed = [name for name in body_names if name.startswith(target_instance)]
        if len(prefixed) != 1:
            raise KeyError(
                f"Cannot resolve one body for {target_instance!r}; candidates={prefixed}."
            )
        body_name = prefixed[0]
    body_id = int(env.sim.model.body_name2id(body_name))
    return {
        "instance": target_instance,
        "body_name": body_name,
        "position_world_m": np.asarray(env.sim.data.body_xpos[body_id], dtype=np.float64).tolist(),
        "quaternion_world_wxyz": np.asarray(env.sim.data.body_xquat[body_id], dtype=np.float64).tolist(),
    }


def _raw_combined_image(image_tensor: torch.Tensor) -> np.ndarray:
    return tensor_image_to_uint8(image_tensor[0] if image_tensor.ndim == 4 else image_tensor)


def _read_video_frame(path: Path, frame_index: int) -> np.ndarray | None:
    result = subprocess.run(
        [
            str(FFMPEG),
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            f"select=eq(n\\,{int(frame_index)})",
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "pipe:1",
        ],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0 or not result.stdout:
        return None
    return np.asarray(Image.open(BytesIO(result.stdout)).convert("RGB"))


def _demo_pair(suite: str, language: str) -> tuple[np.ndarray | None, np.ndarray | None]:
    dataset = DATA_ROOT / f"{suite}_no_noops_lerobot"
    episodes = []
    for line in (dataset / "meta/episodes.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record.get("tasks") == [language]:
            episodes.append(record)
    if not episodes:
        return None, None
    episode = episodes[0]
    index = int(episode["episode_index"])
    chunk = index // 1000
    frames: list[tuple[np.ndarray | None, np.ndarray | None]] = []
    for frame_index in (0, 16):
        views = []
        for camera in ("observation.images.image", "observation.images.wrist_image"):
            path = dataset / "videos" / f"chunk-{chunk:03d}" / camera / f"episode_{index:06d}.mp4"
            views.append(_read_video_frame(path, frame_index))
        frames.append(tuple(views))
    if any(view is None for pair in frames for view in pair):
        return None, None
    frames = [
        tuple(
            np.asarray(Image.fromarray(view).resize((224, 224), Image.Resampling.BILINEAR))
            for view in pair
        )
        for pair in frames
    ]
    return (
        np.concatenate(frames[0], axis=1),
        np.concatenate(frames[1], axis=1),
    )


def _demo_actions(suite: str, episode_index: int) -> np.ndarray:
    """Load raw LeRobot demo labels and convert only the gripper convention."""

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


def _load_arm(config_path: Path, device: str):
    cfg = OmegaConf.load(config_path)
    dtype = _mixed_precision_to_model_dtype(cfg.get("mixed_precision", "bf16"))
    model_cfg = _resolve_model_cfg(cfg)
    model = instantiate(model_cfg, model_dtype=dtype, device=device)
    _load_model_checkpoint(model, str(cfg.ckpt))
    model = model.to(device).eval()
    if bool(getattr(model, "geometric_effect_enabled", False)):
        raise RuntimeError("Diagnostic inference must use the base ImageWAM graph without effect heads.")
    if bool(getattr(model, "target_module_enabled", False)):
        raise RuntimeError("Diagnostic inference must not enable a Target3D module.")
    stats_path = _resolve_dataset_stats_path(cfg)
    stats = load_dataset_stats_from_json(str(stats_path))
    processor: ImageWAMProcessor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(stats)
    return cfg, model, processor, stats_path


def _inference_kwargs(
    *,
    cfg: Any,
    model_input: torch.Tensor,
    proprio: torch.Tensor,
    task_language: str,
) -> dict[str, Any]:
    return {
        "prompt": DEFAULT_PROMPT.format(task=task_language),
        "input_image": model_input,
        "action_horizon": int(cfg.EVALUATION.action_horizon),
        "negative_prompt": str(cfg.EVALUATION.get("negative_prompt", "")),
        "text_cfg_scale": float(cfg.EVALUATION.get("text_cfg_scale", 1.0)),
        "num_inference_steps": int(cfg.EVALUATION.num_inference_steps),
        "proprio": proprio,
        "sigma_shift": cfg.EVALUATION.get("sigma_shift", None),
        "seed": int(cfg.seed),
        "rand_device": str(cfg.EVALUATION.get("rand_device", "cpu")),
        "tiled": bool(cfg.EVALUATION.get("tiled", False)),
    }


def _executable_action(raw_action: torch.Tensor, processor: ImageWAMProcessor, cfg: Any) -> np.ndarray:
    action = _denormalize_action(raw_action, processor)[0]
    action[..., -1] = action[..., -1] * 2 - 1
    action = invert_gripper_action(action)
    if bool(cfg.EVALUATION.get("binarize_gripper", False)):
        action[..., -1] = np.sign(action[..., -1])
    return np.asarray(action, dtype=np.float32)


def _execute_chunk(env: Any, snapshot: Any, actions: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    restore_simulator_snapshot(env, snapshot)
    obs = None
    done_flags = []
    for action in actions:
        obs, _, done, _ = env.step(action)
        done_flags.append(bool(done))
    if obs is None:
        raise RuntimeError("Empty action chunk.")
    state = np.asarray(env.get_sim_state(), dtype=np.float64).copy()
    return obs, state


def _save_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(path)


def _run_identity(
    *,
    arm: str,
    identity: dict[str, Any],
    cfg: Any,
    model: Any,
    processor: ImageWAMProcessor,
    benchmark_cache: dict[str, Any],
    target_map: dict[str, list[str]],
    output_root: Path,
    device: str,
) -> dict[str, Any]:
    task, initial_state = _resolve_task(identity, benchmark_cache)
    base_language = _base_language(identity)
    target_instance = _resolve_target_instance(identity, base_language, target_map)

    env, _ = get_libero_env(task, LIBERO_ENV_RESOLUTION, int(cfg.seed), segmentation=True)
    try:
        env.reset()
        obs = env.set_init_state(initial_state)
        for _ in range(30):
            obs, _, _, _ = env.step(get_libero_dummy_action())

        demo_chunk = None
        demo_frame_index = None
        if identity.get("diagnostic_state") == "demo_replay_snapshot":
            demo_frame_index = int(identity["demo_frame_index"])
            demo_actions = _demo_actions(
                str(identity["base_suite"]), int(identity["demo_episode_index"])
            )
            horizon = int(identity.get("temporal_horizon", 16))
            if demo_frame_index < 0 or demo_frame_index + horizon > len(demo_actions):
                raise ValueError(
                    f"Invalid demo window t={demo_frame_index}, H={horizon}, "
                    f"length={len(demo_actions)}."
                )
            for action in demo_actions[:demo_frame_index]:
                obs, _, _, _ = env.step(action)
            demo_chunk = demo_actions[demo_frame_index : demo_frame_index + horizon]

        snapshot = capture_simulator_snapshot(env)


        canonical_obs = restore_simulator_snapshot(env, snapshot)
        current_rgb_raw = get_libero_image(canonical_obs)
        restored_obs = restore_simulator_snapshot(env, snapshot)
        restore_error = snapshot_state_error(env, snapshot)
        restored_rgb_raw = get_libero_image(restored_obs)
        restore_rgb_error = max(
            int(np.max(np.abs(current_rgb_raw[key].astype(np.int16) - restored_rgb_raw[key].astype(np.int16))))
            for key in current_rgb_raw
        )
        if restore_error != 0.0 or restore_rgb_error != 0:
            raise RuntimeError(
                f"Snapshot restore is not exact: state={restore_error} rgb={restore_rgb_error}."
            )

        video_size = list(cfg.data.train.video_size)
        input_h, input_w = int(video_size[0]), int(video_size[1])
        model_input, proprio, _ = _obs_to_model_input(
            restored_obs,
            cfg,
            processor,
            input_w,
            input_h,
            device,
            model.torch_dtype,
        )
        infer_kwargs = _inference_kwargs(
            cfg=cfg,
            model_input=model_input,
            proprio=proprio,
            task_language=task.language,
        )
        with torch.no_grad():
            original_action = model.infer_action(**infer_kwargs)["action"].detach().float().cpu()
        diagnostic = infer_action_and_endpoint(model, infer_kwargs)
        equivalence = action_equivalence(original_action, diagnostic.action)
        if equivalence["max_abs_error"] > 1e-6:
            raise RuntimeError(f"Action-equivalence contract failed: {equivalence}.")
        actions = _executable_action(diagnostic.action, processor, cfg)
        if actions.shape[0] != 16:
            raise RuntimeError(f"Expected 16 executable actions, got {actions.shape}.")

        restore_simulator_snapshot(env, snapshot)
        before_pose = _target_pose(env, target_instance)
        current_oracle = _oracle_masks_by_view(
            restore_simulator_snapshot(env, snapshot), env, target_instance, processor
        )
        image_meta = processor.shape_meta["images"]
        geometry = libero_geometry_from_sim(
            env,
            source_size_hw=(LIBERO_ENV_RESOLUTION, LIBERO_ENV_RESOLUTION),
            output_sizes_hw=[
                [int(meta["shape"][1]), int(meta["shape"][2])]
                for meta in image_meta[: int(processor.num_output_cameras)]
            ],
        )

        demo_endpoint_image = None
        demo_oracle = None
        demo_pose = None
        if demo_chunk is not None:
            demo_obs, _ = _execute_chunk(env, snapshot, demo_chunk)
            demo_snapshot = capture_simulator_snapshot(env)
            demo_obs = restore_simulator_snapshot(env, demo_snapshot)
            demo_pose = _target_pose(env, target_instance)
            demo_oracle = _oracle_masks_by_view(
                demo_obs, env, target_instance, processor
            )
            demo_input, _, _ = _obs_to_model_input(
                demo_obs,
                cfg,
                processor,
                input_w,
                input_h,
                device,
                model.torch_dtype,
            )
            demo_endpoint_image = _raw_combined_image(demo_input)

        _, executed_state = _execute_chunk(env, snapshot, actions)
        executed_endpoint_snapshot = capture_simulator_snapshot(env)
        executed_obs = restore_simulator_snapshot(env, executed_endpoint_snapshot)
        after_pose = _target_pose(env, target_instance)
        executed_oracle = _oracle_masks_by_view(executed_obs, env, target_instance, processor)
        executed_input, _, _ = _obs_to_model_input(
            executed_obs,
            cfg,
            processor,
            input_w,
            input_h,
            device,
            model.torch_dtype,
        )
        executed_image = _raw_combined_image(executed_input)

        _, repeated_state = _execute_chunk(env, snapshot, actions)
        repeated_endpoint_snapshot = capture_simulator_snapshot(env)
        repeated_obs = restore_simulator_snapshot(env, repeated_endpoint_snapshot)
        repeated_pose = _target_pose(env, target_instance)
        repeated_input, _, _ = _obs_to_model_input(
            repeated_obs,
            cfg,
            processor,
            input_w,
            input_h,
            device,
            model.torch_dtype,
        )
        repeated_image = _raw_combined_image(repeated_input)
        repeat_state_error = float(
            np.max(np.abs(executed_state - repeated_state), initial=0.0)
        )
        repeat_rgb_error = int(
            np.max(np.abs(executed_image.astype(np.int16) - repeated_image.astype(np.int16)))
        )
        repeat_rgb_mean_error = float(
            np.mean(np.abs(executed_image.astype(np.float32) - repeated_image.astype(np.float32)))
        )
        repeat_pose_error = float(
            np.max(
                np.abs(
                    np.asarray(after_pose["position_world_m"])
                    - np.asarray(repeated_pose["position_world_m"])
                ),
                initial=0.0,
            )
        )
        if repeat_state_error > 1e-12 or repeat_pose_error > 1e-12:
            raise RuntimeError(
                "Open-loop repeatability failed: "
                f"state={repeat_state_error} rgb={repeat_rgb_error} pose={repeat_pose_error}."
            )

        run_dir = output_root / "runs" / arm / identity["identity_id"]
        current_image = _raw_combined_image(model_input)
        _save_png(run_dir / "current.png", current_image)
        _save_png(run_dir / "predicted_future.png", diagnostic.predicted_endpoint)
        _save_png(run_dir / "executed_endpoint.png", executed_image)
        demo_current = demo_future = None
        if demo_endpoint_image is not None:
            demo_future = demo_endpoint_image
        elif identity["variant"] == "Standard":
            demo_current, demo_future = _demo_pair(identity["base_suite"], base_language)
        if demo_future is not None:
            _save_png(run_dir / "demo_future.png", demo_future)
        np.save(run_dir / "action_chunk.npy", actions)
        np.savez_compressed(
            run_dir / "oracle_masks.npz",
            current=current_oracle.astype(np.uint8),
            executed=executed_oracle.astype(np.uint8),
            **(
                {"demo": demo_oracle.astype(np.uint8)}
                if demo_oracle is not None
                else {}
            ),
        )
        np.savez_compressed(
            run_dir / "geometry.npz",
            intrinsics=geometry.camera_intrinsics_cv,
            world_to_camera=geometry.world_to_camera_cv,
            image_sizes=geometry.camera_image_size,
            view_valid=geometry.view_valid,
        )
        record = {
            "schema_version": "future_action_targeted_replay_run_v2",
            "arm": arm,
            "identity": identity,
            "task_language": str(task.language),
            "base_language": base_language,
            "target_instance": target_instance,
            "temporal_horizon": 16,
            "action_equivalence": equivalence,
            "snapshot_restore_max_abs_state_error": restore_error,
            "snapshot_restore_max_abs_rgb_error": restore_rgb_error,
            "open_loop_repeat_max_abs_state_error": repeat_state_error,
            "open_loop_repeat_max_abs_rgb_error": repeat_rgb_error,
            "open_loop_repeat_mean_abs_rgb_error": repeat_rgb_mean_error,
            "open_loop_repeat_max_abs_pose_error_m": repeat_pose_error,
            "object_pose_before": before_pose,
            "object_pose_after": after_pose,
            "object_translation_m": (
                np.asarray(after_pose["position_world_m"])
                - np.asarray(before_pose["position_world_m"])
            ).tolist(),
            "demo_frame_index": demo_frame_index,
            "demo_object_pose_after": demo_pose,
            "demo_object_translation_m": (
                None
                if demo_pose is None
                else (
                    np.asarray(demo_pose["position_world_m"])
                    - np.asarray(before_pose["position_world_m"])
                ).tolist()
            ),
            "demo_available": demo_future is not None,
            "demo_current_vs_replay_mae": (
                None
                if demo_current is None or demo_current.shape != current_image.shape
                else float(np.mean(np.abs(demo_current.astype(np.float32) - current_image.astype(np.float32))))
            ),
            "paths": {
                "current": "current.png",
                "predicted_future": "predicted_future.png",
                "executed_endpoint": "executed_endpoint.png",
                "demo_future": "demo_future.png" if demo_future is not None else None,
                "action_chunk": "action_chunk.npy",
                "oracle_masks": "oracle_masks.npz",
                "geometry": "geometry.npz",
            },
        }
        _atomic_json(run_dir / "record.json", record)
        return record
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT
        / "artifacts/future_action_targeted_replay/v2_phase_balanced/sampling_manifest.json",
    )
    parser.add_argument("--manifest-section", default="smoke_primary")
    parser.add_argument("--allow-full-primary", action="store_true")
    parser.add_argument("--max-identities", type=int, default=32)
    parser.add_argument("--contract-min-inputs", type=int, default=20)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--arms", nargs="+", choices=tuple(ARM_CONFIGS), default=list(ARM_CONFIGS))
    parser.add_argument("--imagewam-config", type=Path, default=ARM_CONFIGS["imagewam"])
    parser.add_argument("--geoeffect-config", type=Path, default=ARM_CONFIGS["geoeffect"])
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT
        / "artifacts/future_action_targeted_replay/v2_phase_balanced/smoke",
    )
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.manifest_section != "smoke_primary" and not args.allow_full_primary:
        raise PermissionError("Only smoke_primary is authorized; full primary requires explicit approval.")
    if args.max_identities < 1 or (args.max_identities > 32 and not args.allow_full_primary):
        raise ValueError("Authorized smoke size is 1--32 identities.")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError(
            f"Invalid shard {args.shard_index}/{args.num_shards}; expected 0 <= index < count."
        )
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    all_identities = manifest[args.manifest_section][: args.max_identities]
    if len(all_identities) < args.max_identities:
        raise ValueError("Manifest contains fewer identities than requested.")
    identities = all_identities[args.shard_index :: args.num_shards]
    if not identities:
        raise ValueError(
            f"Shard {args.shard_index}/{args.num_shards} has no identities."
        )
    shard_suffix = (
        "" if args.num_shards == 1 else f"_shard{args.shard_index:02d}"
    )

    configs = {"imagewam": args.imagewam_config, "geoeffect": args.geoeffect_config}
    target_map = _target_instances()
    all_records: list[dict[str, Any]] = []
    for arm in args.arms:
        print(f"[future-action] loading arm={arm} config={configs[arm]}", flush=True)
        cfg, model, processor, stats_path = _load_arm(configs[arm], args.device)
        if int(cfg.EVALUATION.action_horizon) != 16:
            raise RuntimeError("Temporal gate failed: evaluation action_horizon is not 16.")
        benchmark_cache: dict[str, Any] = {}
        try:
            for position, identity in enumerate(identities, start=1):
                existing_record = (
                    args.output_root
                    / "runs"
                    / arm
                    / identity["identity_id"]
                    / "record.json"
                )
                if existing_record.is_file():
                    print(
                        f"[future-action] arm={arm} identity={position}/{len(identities)} "
                        f"resume-existing {identity['identity_id']}",
                        flush=True,
                    )
                    record = json.loads(existing_record.read_text(encoding="utf-8"))
                    record.update(
                        {
                            "config_path": str(configs[arm]),
                            "checkpoint": str(cfg.ckpt),
                            "dataset_stats": str(stats_path),
                        }
                    )
                    _atomic_json(existing_record, record)
                    all_records.append(record)
                    continue
                print(
                    f"[future-action] arm={arm} identity={position}/{len(identities)} "
                    f"{identity['identity_id']}",
                    flush=True,
                )
                record = _run_identity(
                    arm=arm,
                    identity=identity,
                    cfg=cfg,
                    model=model,
                    processor=processor,
                    benchmark_cache=benchmark_cache,
                    target_map=target_map,
                    output_root=args.output_root,
                    device=args.device,
                )
                record["config_path"] = str(configs[arm])
                record["checkpoint"] = str(cfg.ckpt)
                record["dataset_stats"] = str(stats_path)
                _atomic_json(
                    args.output_root
                    / "runs"
                    / arm
                    / identity["identity_id"]
                    / "record.json",
                    record,
                )
                all_records.append(record)
                _atomic_json(
                    args.output_root / f"replay_index{shard_suffix}.partial.json",
                    all_records,
                )
        finally:
            del model, processor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    errors = [record["action_equivalence"] for record in all_records]
    if args.contract_min_inputs < 1:
        raise ValueError("contract-min-inputs must be positive.")
    if len(errors) < args.contract_min_inputs:
        raise RuntimeError(
            "Action-equivalence contract requires "
            f">={args.contract_min_inputs} real inputs, got {len(errors)}."
        )
    summary = {
        "schema_version": "future_action_targeted_replay_smoke_raw_v2",
        "manifest": str(args.manifest),
        "manifest_section": args.manifest_section,
        "identity_count": len(identities),
        "manifest_identity_count": len(all_identities),
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "arm_count": len(args.arms),
        "paired_run_count": len(all_records),
        "action_equivalence_input_count": len(errors),
        "action_equivalence_max_abs_error": max(item["max_abs_error"] for item in errors),
        "action_equivalence_mean_abs_error": float(
            np.mean([item["mean_abs_error"] for item in errors])
        ),
        "snapshot_restore_max_abs_state_error": max(
            record["snapshot_restore_max_abs_state_error"] for record in all_records
        ),
        "snapshot_restore_max_abs_rgb_error": max(
            record["snapshot_restore_max_abs_rgb_error"] for record in all_records
        ),
        "open_loop_repeat_max_abs_state_error": max(
            record["open_loop_repeat_max_abs_state_error"] for record in all_records
        ),
        "open_loop_repeat_max_abs_rgb_error": max(
            record["open_loop_repeat_max_abs_rgb_error"] for record in all_records
        ),
        "records": all_records,
    }
    _atomic_json(args.output_root / f"replay_index{shard_suffix}.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    main()
