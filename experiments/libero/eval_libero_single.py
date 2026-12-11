import hashlib
import json
import inspect
import importlib
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import hydra
import numpy as np
import torch
from accelerate import PartialState
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from PIL import Image, ImageDraw
from tqdm import tqdm


project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from experiments.libero.libero_utils import (
    LIBERO_ENV_RESOLUTION,
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    invert_gripper_action,
    quat2axisangle,
    save_prediction_video,
    save_rollout_video,
)
from gae_wam.datasets.lerobot.processors.imagewam_processor import ImageWAMProcessor
from gae_wam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from gae_wam.utils.pytorch_utils import set_global_seed
from gae_wam.utils.atomic_io import atomic_json_dump
from gae_wam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from action_ensembler import ActionEnsembler
from experiments.libero.benchmark_backend import get_benchmark_dict, is_libero_pro
from experiments.target3d_runtime import (
    ReplanLatencyTracker,
    aggregate_target_diagnostics,
    choose_dropped_views,
    invoke_target3d_replan,
    libero_geometry_from_sim,
    model_uses_target3d,
    perturb_geometry,
    summarize_target_state,
)

OmegaConf.register_new_resolver("eval", eval)
OmegaConf.register_new_resolver("max", lambda x: max(x))
OmegaConf.register_new_resolver("split", lambda s, idx: s.split("/")[int(idx)])

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _is_none_like(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"", "none", "null"}
    return False


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def fingerprint_initial_state(initial_state: Any) -> str:
    """Return a stable content fingerprint for one LIBERO initial state."""

    array = np.ascontiguousarray(np.asarray(initial_state))
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("utf-8"))
    digest.update(json.dumps(list(array.shape)).encode("utf-8"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _normalize_mixed_precision(mixed_precision: str) -> str:
    key = str(mixed_precision).strip().lower()
    if key not in {"no", "fp16", "bf16"}:
        raise ValueError(
            f"Unsupported mixed_precision: {mixed_precision}. "
            "Expected one of: ['no', 'fp16', 'bf16']."
        )
    return key


def _mixed_precision_to_model_dtype(mixed_precision: str) -> torch.dtype:
    precision = _normalize_mixed_precision(mixed_precision)
    if precision == "no":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    return torch.bfloat16


def _resolve_eval_device(cfg: DictConfig) -> str:
    eval_device = cfg.EVALUATION.get("device")
    if eval_device is not None:
        return str(eval_device)
    return "cuda" if torch.cuda.is_available() else "cpu"


def _resolve_path(path_str: str, *, base: Path) -> Path:
    path = Path(os.path.expanduser(os.path.expandvars(str(path_str))))
    if not path.is_absolute():
        path = (base / path).resolve()
    return path.resolve()


def _resolve_ckpt_tag(ckpt_path: Path) -> str:
    parts = ckpt_path.resolve().parts
    if "runs" in parts:
        runs_idx = len(parts) - 1 - tuple(reversed(parts)).index("runs")
        try:
            checkpoints_idx = parts.index("checkpoints", runs_idx + 1)
        except ValueError:
            checkpoints_idx = min(runs_idx + 3, len(parts))
        run_parts = parts[runs_idx + 1 : checkpoints_idx]
        if not run_parts:
            raise ValueError(
                "`ckpt` under runs must include a run directory before "
                f"checkpoints, got: {ckpt_path}"
            )


        return "_".join(run_parts)
    return ckpt_path.stem


def _resolve_tagged_output_dir(raw_output_dir: Path, ckpt_tag: str) -> Path:
    run_ts = raw_output_dir.name
    if run_ts == "":
        raise ValueError(f"Invalid EVALUATION.output_dir (missing run timestamp): {raw_output_dir}")

    eval_root = (project_root / "evaluate_results").resolve()
    try:
        relative = raw_output_dir.resolve().relative_to(eval_root)
    except ValueError:
        if raw_output_dir.parent.name == ckpt_tag:
            return raw_output_dir.resolve()
        return (raw_output_dir.parent / ckpt_tag / run_ts).resolve()

    if len(relative.parts) >= 2 and relative.parts[1] == ckpt_tag:
        return raw_output_dir.resolve()

    family = relative.parts[0] if len(relative.parts) > 0 else "libero"
    return (eval_root / family / ckpt_tag / run_ts).resolve()


def _resolve_target(target: str):
    module_name, _, attr_name = target.rpartition(".")
    if not module_name or not attr_name:
        raise ValueError(f"Invalid Hydra target: {target}")
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)


def _filter_model_cfg_for_target(model_cfg: DictConfig) -> DictConfig:
    model_dict = OmegaConf.to_container(model_cfg, resolve=True)
    if not isinstance(model_dict, dict):
        raise ValueError(f"`model` config must resolve to a dict, got {type(model_dict)}")

    target = model_dict.get("_target_")
    if _is_none_like(target):
        return OmegaConf.create(model_dict)

    target_fn = _resolve_target(str(target))
    signature = inspect.signature(target_fn)
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()):
        return OmegaConf.create(model_dict)

    allowed_keys = {"_target_"}
    allowed_keys.update(
        name
        for name, param in signature.parameters.items()
        if param.kind in {inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY}
    )
    dropped_keys = sorted(set(model_dict) - allowed_keys)
    if dropped_keys:
        logging.info("Ignoring unsupported model config keys for %s: %s", target, dropped_keys)

    return OmegaConf.create({key: value for key, value in model_dict.items() if key in allowed_keys})


def _load_model_overrides_path(path_value: Any) -> DictConfig | None:
    if _is_none_like(path_value):
        return None
    path = _resolve_path(str(path_value), base=project_root)
    if not path.exists():
        raise FileNotFoundError(f"model_overrides_path not found: {path}")
    loaded = OmegaConf.load(path)
    if not isinstance(OmegaConf.to_container(loaded, resolve=False), dict):
        raise ValueError(f"model_overrides_path must point to a mapping config, got: {path}")
    return loaded


def _resolve_model_cfg(cfg: DictConfig) -> DictConfig:


    cfg_for_resolve = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False, throw_on_missing=False))
    model_cfg = cfg_for_resolve.model

    file_overrides = _load_model_overrides_path(cfg.get("model_overrides_path", None))
    if file_overrides is not None:
        model_cfg = OmegaConf.merge(model_cfg, file_overrides)

    inline_overrides = cfg.get("model_overrides", None)
    if not _is_none_like(inline_overrides):
        model_cfg = OmegaConf.merge(model_cfg, inline_overrides)

    cfg_for_resolve.model = model_cfg
    model_cfg = OmegaConf.create(OmegaConf.to_container(cfg_for_resolve.model, resolve=True))
    return _filter_model_cfg_for_target(model_cfg)


def _save_resolved_eval_config(cfg: DictConfig, model_cfg: DictConfig, output_file: Path) -> None:
    resolved_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True, throw_on_missing=False))
    resolved_cfg.model_effective = OmegaConf.create(OmegaConf.to_container(model_cfg, resolve=True))
    output_file.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config=resolved_cfg, f=str(output_file))


def _resolve_dataset_stats_path(cfg: DictConfig) -> Path:
    explicit = cfg.EVALUATION.get("dataset_stats_path")
    candidates: list[Path] = []

    if explicit is not None:
        candidates.append(Path(os.path.expanduser(os.path.expandvars(str(explicit)))))

    ckpt = Path(os.path.expanduser(os.path.expandvars(str(cfg.ckpt))))
    for parent in list(ckpt.parents)[:4]:
        candidates.append(parent / "dataset_stats.json")

    seen = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.exists():
            return resolved

    msg = (
        "Failed to locate dataset_stats.json. Tried explicit "
        "EVALUATION.dataset_stats_path and checkpoint parent directories. "
        "Please pass EVALUATION.dataset_stats_path=/path/to/dataset_stats.json."
    )
    raise FileNotFoundError(msg)


def _load_task_choices(cfg: DictConfig) -> list[tuple[str, int]]:
    task_chunk_file = cfg.EVALUATION.get("task_chunk_file", None)
    if task_chunk_file is None or str(task_chunk_file).strip() == "":
        return [(str(cfg.EVALUATION.task_suite_name), int(cfg.EVALUATION.task_id))]

    chunk_path = _resolve_path(str(task_chunk_file), base=project_root)
    if not chunk_path.exists():
        raise FileNotFoundError(f"EVALUATION.task_chunk_file not found: {chunk_path}")

    choices: list[tuple[str, int]] = []
    with chunk_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if line == "" or line.startswith("#"):
                continue
            parts = [part.strip() for part in line.split(",")]
            if len(parts) != 2 or parts[0] == "" or parts[1] == "":
                raise ValueError(
                    f"Invalid task chunk line {line_no} in {chunk_path}: {raw_line.rstrip()!r}. "
                    "Expected format: suite_name,task_id"
                )
            choices.append((parts[0], int(parts[1])))

    if not choices:
        raise ValueError(f"EVALUATION.task_chunk_file is empty: {chunk_path}")
    return choices


def _load_model_checkpoint(model: torch.nn.Module, ckpt: str) -> None:
    strict_target_components = (
        getattr(model, "target_action_residual_expert", None) is not None
        or getattr(model, "target_action_xyz_adapter", None) is not None
    )
    if strict_target_components:
        model.load_checkpoint(ckpt, strict_target_components=True)
    else:


        model.load_checkpoint(ckpt)
    logging.info("Loaded checkpoint via model.load_checkpoint: %s", ckpt)
    return


    payload = torch.load(ckpt, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Legacy checkpoint payload must be dict, got: {type(payload)}")

    if "mot" in payload and hasattr(model, "mot"):
        missing, unexpected = model.mot.load_state_dict(payload["mot"], strict=False)
        logging.warning(
            "Loaded fallback `mot` state_dict with strict=False. Missing=%d Unexpected=%d",
            len(missing),
            len(unexpected),
        )
        return

    state_dict = None
    for key in ("model_state_dict", "state_dict", "model"):
        value = payload.get(key)
        if isinstance(value, dict):
            state_dict = value
            break
    if state_dict is None and all(torch.is_tensor(v) for v in payload.values()):
        state_dict = payload
    if state_dict is None:
        raise ValueError(f"Cannot parse legacy checkpoint keys from: {ckpt}")

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    logging.warning(
        "Loaded fallback model state_dict with strict=False. Missing=%d Unexpected=%d",
        len(missing),
        len(unexpected),
    )


def _center_crop_resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    pil_image = Image.fromarray(image)
    src_w, src_h = pil_image.size
    scale = max(width / src_w, height / src_h)
    resized = pil_image.resize((round(src_w * scale), round(src_h * scale)), resample=Image.BILINEAR)
    rw, rh = resized.size
    left = max((rw - width) // 2, 0)
    top = max((rh - height) // 2, 0)
    cropped = resized.crop((left, top, left + width, top + height))
    return np.asarray(cropped, dtype=np.uint8)


def _center_crop_resize_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    pil_mask = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    src_w, src_h = pil_mask.size
    scale = max(width / src_w, height / src_h)
    resized = pil_mask.resize((round(src_w * scale), round(src_h * scale)), resample=Image.NEAREST)
    rw, rh = resized.size
    left = max((rw - width) // 2, 0)
    top = max((rh - height) // 2, 0)
    cropped = resized.crop((left, top, left + width, top + height))
    return np.asarray(cropped, dtype=np.uint8) > 0


def _load_libero_oracle_target_instances() -> dict[str, list[str]]:
    path = project_root / "configs" / "mask" / "libero_oracle_target_instances.json"
    with path.open("r", encoding="utf-8") as f:
        values = json.load(f)
    return {str(task): [str(name) for name in names] for task, names in values.items()}


def _obs_to_oracle_mask(
    obs: dict,
    env,
    task_description: str,
    cfg: DictConfig,
    processor: ImageWAMProcessor,
    *,
    width: int,
    height: int,
    device: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    targets_by_task = _load_libero_oracle_target_instances()
    if task_description not in targets_by_task:
        raise KeyError(f"Missing LIBERO oracle target instances for task: {task_description!r}")
    target_instances = targets_by_task[task_description]
    missing_instances = [name for name in target_instances if name not in env.instance_to_id]
    if missing_instances:
        raise KeyError(f"Oracle target instances are absent from segmentation mapping: {missing_instances}")
    target_ids = np.asarray([env.instance_to_id[name] for name in target_instances], dtype=np.int32)

    segmentation_keys = (
        "agentview_segmentation_instance",
        "robot0_eye_in_hand_segmentation_instance",
    )
    image_meta = processor.shape_meta["images"]
    camera_masks = []
    for camera_index in range(int(processor.num_output_cameras)):
        raw = np.asarray(obs[segmentation_keys[camera_index]]).squeeze(-1)
        raw = np.ascontiguousarray(raw[::-1, ::-1])
        binary = np.isin(raw, target_ids)
        camera_h = int(image_meta[camera_index]["shape"][1])
        camera_w = int(image_meta[camera_index]["shape"][2])
        camera_masks.append(_center_crop_resize_mask(binary, width=camera_w, height=camera_h))

    concatenation = cfg.data.train.get("concat_multi_camera", "horizontal")
    if len(camera_masks) == 1:
        combined = camera_masks[0]
    elif concatenation == "horizontal":
        combined = np.concatenate(camera_masks, axis=1)
    elif concatenation == "vertical":
        combined = np.concatenate(camera_masks, axis=0)
    else:
        raise ValueError(f"Invalid concat_multi_camera for oracle mask: {concatenation}")
    if tuple(combined.shape) != (height, width):
        raise ValueError(
            f"Oracle mask shape {combined.shape} does not match model input {(height, width)}."
        )
    return torch.from_numpy(combined.copy()).unsqueeze(0).unsqueeze(0).to(device=device, dtype=dtype)


def _normalize_proprio(
    proprio: np.ndarray,
    processor: ImageWAMProcessor,
) -> torch.Tensor:
    state_meta = processor.shape_meta["state"]
    if len(state_meta) != 1:
        raise ValueError(
            "LIBERO eval currently expects a single merged state key in shape_meta['state']."
        )
    state_key = state_meta[0]["key"]

    state_batch = {"state": {state_key: torch.as_tensor(proprio, dtype=torch.float32).unsqueeze(0)}}
    state_batch = processor.action_state_transform(state_batch)
    state_batch = processor.normalizer.forward(state_batch)
    return state_batch["state"][state_key]


def _obs_to_model_input(
    obs: dict,
    cfg: DictConfig,
    processor: ImageWAMProcessor,
    width: int,
    height: int,
    device: str,
    dtype: torch.dtype,
    dropped_views: tuple[int, ...] = (),
):
    imgs = get_libero_image(obs)
    image_meta = processor.shape_meta["images"]
    if len(image_meta) < int(processor.num_output_cameras):
        raise ValueError(
            f"shape_meta.images has {len(image_meta)} entries, "
            f"but num_output_cameras={processor.num_output_cameras}."
        )

    def _meta_to_hw(meta: dict, camera_idx: int) -> tuple[int, int]:
        shape = meta["shape"]
        if len(shape) != 3:
            raise ValueError(f"shape_meta.images[{camera_idx}].shape must be [C,H,W], got {shape}")
        return int(shape[1]), int(shape[2])

    concatenation = cfg.data.train.get("concat_multi_camera", "horizontal")
    num_cameras = processor.num_output_cameras
    if num_cameras == 1:
        primary_h, primary_w = _meta_to_hw(image_meta[0], camera_idx=0)
        rgb = _center_crop_resize(imgs["image"], width=primary_w, height=primary_h)
        if 0 in dropped_views:
            rgb = np.zeros_like(rgb)
    elif num_cameras == 2:
        primary_h, primary_w = _meta_to_hw(image_meta[0], camera_idx=0)
        wrist_h, wrist_w = _meta_to_hw(image_meta[1], camera_idx=1)
        primary = _center_crop_resize(imgs["image"], width=primary_w, height=primary_h)
        wrist = _center_crop_resize(imgs["wrist_image"], width=wrist_w, height=wrist_h)
        if 0 in dropped_views:
            primary = np.zeros_like(primary)
        if 1 in dropped_views:
            wrist = np.zeros_like(wrist)
        if concatenation == "horizontal":
            rgb = np.concatenate([primary, wrist], axis=1)
        elif concatenation == "vertical":
            rgb = np.concatenate([primary, wrist], axis=0)
        else:
            raise ValueError(f"Invalid concat_multi_camera: {concatenation}")
    else:
        raise ValueError(f"LIBERO eval currently supports num_output_cameras in [1, 2], got {num_cameras}.")

    actual_h, actual_w = int(rgb.shape[0]), int(rgb.shape[1])
    expected_h, expected_w = int(height), int(width)
    image_shapes = [meta["shape"] for meta in image_meta]
    assert actual_h == expected_h and actual_w == expected_w, (
        "Input image size mismatch after per-camera resize + concat: "
        f"got (H,W)=({actual_h},{actual_w}), expected (H,W)=({expected_h},{expected_w}) "
        f"from data.train.video_size={[expected_h, expected_w]}; "
        f"shape_meta.images={image_shapes}, concat_multi_camera={concatenation}."
    )

    x = torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
    x = x * (2.0 / 255.0) - 1.0

    proprio = _normalize_proprio(_extract_sim_state(obs), processor)

    return x, proprio, imgs


def _extract_sim_state(obs: dict) -> np.ndarray:
    """Build simulator state from current observation."""
    state = np.concatenate(
        (
            obs["robot0_eef_pos"],
            quat2axisangle(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        )
    ).astype(np.float32)
    return state


def _denormalize_action(action: torch.Tensor, processor: ImageWAMProcessor) -> np.ndarray:
    if action.ndim == 2:
        action = action.unsqueeze(0)
    if action.ndim != 3:
        raise ValueError(f"Expected action tensor [B, T, D], got {tuple(action.shape)}")

    action_meta = processor.shape_meta["action"]
    if len(action_meta) != 1:
        raise ValueError(
            "LIBERO eval currently expects a single merged action key in shape_meta['action']."
        )

    action_key = action_meta[0]["key"]
    normalizer = processor.normalizer.normalizers["action"][action_key]
    action = action.to(dtype=torch.float32, device="cpu")
    denorm = normalizer.backward(action)
    return denorm.numpy()


def _get_num_video_frames(cfg: DictConfig) -> int:
    return (int(cfg.data.train.num_frames) - 1) // int(cfg.data.train.action_video_freq_ratio) + 1


def _validate_visualize_future_video_cfg(cfg: DictConfig) -> None:
    if not bool(cfg.EVALUATION.get("visualize_future_video", False)):
        return

    action_conditioned = cfg.model.video_dit_config.get("action_conditioned", None)
    if action_conditioned is not False:
        raise ValueError(
            "EVALUATION.visualize_future_video=true requires "
            "model.video_dit_config.action_conditioned=false."
        )


def _select_predicted_future_frames(pred_video: list[Image.Image], cfg: DictConfig) -> list[Image.Image]:
    if len(pred_video) == 0:
        raise ValueError("`infer_joint` returned an empty predicted video.")

    replan_steps = int(cfg.EVALUATION.get("replan_steps", 5))
    action_video_freq_ratio = int(cfg.data.train.action_video_freq_ratio)
    num_future_frames = replan_steps // action_video_freq_ratio
    keep_frames = 1 + num_future_frames
    return list(pred_video[:keep_frames])


def _get_future_frame_capture_steps(cfg: DictConfig) -> list[int]:
    replan_steps = int(cfg.EVALUATION.get("replan_steps", 5))
    action_video_freq_ratio = int(cfg.data.train.action_video_freq_ratio)
    num_future_frames = replan_steps // action_video_freq_ratio
    return [step_idx * action_video_freq_ratio for step_idx in range(num_future_frames + 1)]


def _frame_to_rgb_array(frame: Any) -> np.ndarray:
    if isinstance(frame, dict):
        images = []
        for value in frame.values():
            value_array = np.array(value) if isinstance(value, Image.Image) else np.array(value, copy=True)
            images.append(value_array)
        return np.concatenate(images, axis=1)
    if isinstance(frame, Image.Image):
        return np.array(frame.convert("RGB"))
    return np.array(frame, copy=True)


def _target_tensor_to_numpy(value: Any, *, last_dim: Optional[int] = None) -> Optional[np.ndarray]:
    """Convert one batched Target3D tensor to a compact numpy value."""

    if not torch.is_tensor(value) or value.numel() == 0:
        return None
    array = value.detach().float().cpu().numpy()
    if array.ndim >= 3:
        array = array[0]
    elif array.ndim == 2 and last_dim != array.shape[-1]:
        array = array[0]
    if last_dim is not None and (array.ndim == 0 or array.shape[-1] != last_dim):
        return None
    return np.asarray(array)


def _serialize_target3d_replan(
    target_state: Any,
    geometry: Any,
    diagnostics: dict[str, float],
    *,
    replan_index: int,
    environment_step: int,
) -> dict[str, Any]:
    """Serialize the causal Target3D state used for one action replan."""

    record: dict[str, Any] = {
        "replan_index": int(replan_index),
        "environment_step": int(environment_step),
        "diagnostics": {str(key): float(value) for key, value in diagnostics.items()},
        "camera_intrinsics_cv": np.asarray(geometry.camera_intrinsics_cv).tolist(),
        "world_to_camera_cv": np.asarray(geometry.world_to_camera_cv).tolist(),
        "camera_image_size": np.asarray(geometry.camera_image_size).tolist(),
        "view_valid": np.asarray(geometry.view_valid, dtype=np.bool_).tolist(),
    }
    for output_key, attribute, last_dim in (
        ("current_reference", "current_reference", 3),
        ("future_reference", "future_reference", 3),
        ("current_visibility", "current_visibility", None),
        ("future_visibility", "future_visibility", None),
        ("current_uncertainty", "current_uncertainty", None),
        ("future_uncertainty", "future_uncertainty", None),
    ):
        array = _target_tensor_to_numpy(
            getattr(target_state, attribute, None), last_dim=last_dim
        )
        if array is not None:
            record[output_key] = array.tolist()
    return record


def _project_world_references(
    references: Optional[np.ndarray],
    geometry: Any,
    view_index: int,
) -> list[tuple[int, float, float]]:
    if references is None:
        return []
    points = np.asarray(references, dtype=np.float32)
    if points.ndim != 2 or points.shape[-1] != 3:
        return []
    homogeneous = np.concatenate(
        [points, np.ones((len(points), 1), dtype=np.float32)], axis=-1
    )
    camera = (np.asarray(geometry.world_to_camera_cv)[view_index] @ homogeneous.T).T
    depth = camera[:, 2]
    valid = np.isfinite(camera).all(axis=-1) & (depth > 1.0e-5)
    pixels_h = (np.asarray(geometry.camera_intrinsics_cv)[view_index] @ camera[:, :3].T).T
    pixels = pixels_h[:, :2] / np.maximum(pixels_h[:, 2:3], 1.0e-5)
    output = []
    for token_index, ((u, v), keep) in enumerate(zip(pixels, valid)):
        if bool(keep) and np.isfinite(u) and np.isfinite(v):
            output.append((int(token_index), float(u), float(v)))
    return output


def _save_target3d_projection_frame(
    output_path: Path,
    imgs: dict[str, Any],
    geometry: Any,
    target_state: Any,
    diagnostics: dict[str, float],
    *,
    replan_index: int,
    environment_step: int,
) -> None:
    """Save an opt-in two-view projection snapshot for failure diagnosis."""

    current = _target_tensor_to_numpy(
        getattr(target_state, "current_reference", None), last_dim=3
    )
    future = _target_tensor_to_numpy(
        getattr(target_state, "future_reference", None), last_dim=3
    )
    raw_views = [imgs.get("image"), imgs.get("wrist_image")]
    names = ("agentview", "wrist")
    panels: list[np.ndarray] = []
    for view_index, (raw, name) in enumerate(zip(raw_views, names)):
        if raw is None:
            continue
        height, width = np.asarray(geometry.camera_image_size[view_index], dtype=np.int64)
        panel = Image.fromarray(
            _center_crop_resize(np.asarray(raw), width=int(width), height=int(height))
        )
        draw = ImageDraw.Draw(panel)
        draw.rectangle((0, 0, int(width), 18), fill=(0, 0, 0))
        draw.text((4, 3), name, fill=(255, 255, 255))
        for references, color, prefix in (
            (current, (0, 255, 255), "C"),
            (future, (255, 80, 220), "F"),
        ):
            for token_index, u, v in _project_world_references(
                references, geometry, view_index
            ):
                if not (0 <= u < width and 0 <= v < height):
                    continue
                radius = 4
                draw.ellipse(
                    (u - radius, v - radius, u + radius, v + radius),
                    outline=color,
                    width=2,
                )
                draw.text((u + radius + 1, v - radius), f"{prefix}{token_index}", fill=color)
        panels.append(np.asarray(panel))
    if not panels:
        return
    canvas = Image.fromarray(np.concatenate(panels, axis=1))
    banner_height = 24
    rendered = Image.new(
        "RGB", (canvas.width, canvas.height + banner_height), color=(0, 0, 0)
    )
    rendered.paste(canvas, (0, banner_height))
    banner = ImageDraw.Draw(rendered)
    summary_keys = (
        ("target_reliability_score_mean", "score"),
        ("target_reliability_gain_mean", "gain"),
        ("current_triangulation_valid_fraction", "tri"),
        ("temporal_drift_m_mean", "drift_m"),
    )
    values = [f"replan={replan_index}", f"step={environment_step}"]
    values.extend(
        f"{label}={diagnostics[key]:.3f}"
        for key, label in summary_keys
        if key in diagnostics
    )
    banner.text((4, 5), "  ".join(values), fill=(255, 255, 255))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered.save(output_path)


def _compute_clip_mean_psnr(
    gt_frames: list[Any],
    pred_frames: list[Any],
    eps: float = 1e-8,
) -> Optional[float]:
    if len(gt_frames) == 0 or len(pred_frames) == 0:
        return None
    assert len(gt_frames) == len(pred_frames), (
        "GT/pred frame count mismatch for PSNR: "
        f"len(gt_frames)={len(gt_frames)} len(pred_frames)={len(pred_frames)}. "
        "This indicates temporal misalignment in future-video capture."
    )
    num_frames = len(gt_frames)

    frame_psnr_values = []
    for gt_frame, pred_frame in zip(gt_frames[:num_frames], pred_frames[:num_frames]):
        gt_image = _frame_to_rgb_array(gt_frame)
        pred_image = _frame_to_rgb_array(pred_frame)
        target_h, target_w = pred_image.shape[:2]
        if gt_image.shape[:2] != (target_h, target_w):
            gt_image = np.array(
                Image.fromarray(gt_image).resize((target_w, target_h), resample=Image.BILINEAR)
            )

        gt_f32 = gt_image.astype(np.float32)
        pred_f32 = pred_image.astype(np.float32)
        mse = float(np.mean((pred_f32 - gt_f32) ** 2))
        psnr = 10.0 * np.log10((255.0 * 255.0) / max(mse, eps))
        frame_psnr_values.append(float(psnr))

    if len(frame_psnr_values) == 0:
        return None
    return float(np.mean(frame_psnr_values))


def _predict_action_chunk(
    obs: dict,
    task_description: str,
    model: torch.nn.Module,
    processor: ImageWAMProcessor,
    cfg: DictConfig,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
    env=None,
    target_runtime_state: Optional[dict[str, Any]] = None,
) -> tuple[np.ndarray, dict, Optional[list[Image.Image]]]:
    num_inference_steps_cfg = cfg.EVALUATION.get("num_inference_steps", None)
    if num_inference_steps_cfg is None:
        num_inference_steps = int(cfg.get("eval_num_inference_steps", 20))
    else:
        num_inference_steps = int(num_inference_steps_cfg)
    prompt_template = DEFAULT_PROMPT
    prompt = prompt_template.format(task=task_description)

    uses_target3d = model_uses_target3d(model)
    runtime_cfg = cfg.EVALUATION.get("target3d_runtime", {})
    replan_index = int((target_runtime_state or {}).get("replan_index", 0))
    perturbation_seed = int(runtime_cfg.get("perturbation_seed", cfg.get("seed", 0) or 0))
    dropped_views = (
        choose_dropped_views(
            int(processor.num_output_cameras),
            drop_count=int(runtime_cfg.get("camera_drop_count", 0)),
            seed=perturbation_seed + replan_index,
        )
        if uses_target3d
        else ()
    )
    image, proprio, imgs = _obs_to_model_input(
        obs,
        cfg=cfg,
        processor=processor,
        width=input_w,
        height=input_h,
        device=model_device,
        dtype=model.torch_dtype,
        dropped_views=dropped_views,
    )

    infer_kwargs = {
        "prompt": prompt,
        "input_image": image,
        "action_horizon": action_horizon,
        "negative_prompt": str(cfg.EVALUATION.get("negative_prompt", "")),
        "text_cfg_scale": float(cfg.EVALUATION.get("text_cfg_scale", 1.0)),
        "num_inference_steps": num_inference_steps,
        "proprio": proprio,
        "sigma_shift": (
            None
            if cfg.EVALUATION.get("sigma_shift") is None
            else float(cfg.EVALUATION.get("sigma_shift"))
        ),
        "seed": None if cfg.get("seed") is None else int(cfg.seed),
        "rand_device": str(cfg.EVALUATION.get("rand_device", "cpu")),
        "tiled": bool(cfg.EVALUATION.get("tiled", False)),
    }
    if uses_target3d and bool(
        getattr(model, "target_module_config", {}).get(
            "relative_geometry_enabled", False
        )
    ):
        if "robot0_eef_pos" not in obs:
            raise KeyError(
                "Target3D-v2 relative geometry requires obs['robot0_eef_pos']."
            )
        infer_kwargs["agent_position_world"] = torch.as_tensor(
            obs["robot0_eef_pos"],
            device=model_device,
            dtype=torch.float32,
        )
    mask_provider = str(cfg.EVALUATION.get("mask_provider", "none")).strip().lower()
    if mask_provider == "libero_oracle":
        if env is None:
            raise ValueError("EVALUATION.mask_provider=libero_oracle requires the LIBERO environment.")
        infer_kwargs["input_mask"] = _obs_to_oracle_mask(
            obs,
            env,
            task_description,
            cfg,
            processor,
            width=input_w,
            height=input_h,
            device=model_device,
            dtype=model.torch_dtype,
        )
    elif mask_provider != "none":
        raise ValueError(
            f"Unsupported EVALUATION.mask_provider={mask_provider!r}; expected none or libero_oracle."
        )
    if uses_target3d:
        if mask_provider != "none" and not bool(runtime_cfg.get("allow_initial_mask", False)):
            raise ValueError(
                "Standard target3d inference must use EVALUATION.mask_provider=none. "
                "Set target3d_runtime.allow_initial_mask=true only for the explicit mask ablation."
            )
        if mask_provider != "none":
            infer_kwargs["initial_target_mask"] = infer_kwargs.pop("input_mask")
        if env is None:
            raise ValueError("LIBERO target3d inference requires the simulator environment.")
        image_meta = processor.shape_meta["images"]
        target_sizes_hw = [
            [int(meta["shape"][1]), int(meta["shape"][2])]
            for meta in image_meta[: int(processor.num_output_cameras)]
        ]
        geometry = libero_geometry_from_sim(
            env,
            source_size_hw=(LIBERO_ENV_RESOLUTION, LIBERO_ENV_RESOLUTION),
            output_sizes_hw=target_sizes_hw,
        )
        geometry = perturb_geometry(
            geometry,
            dropped_views=dropped_views,
            rotation_std_deg=float(runtime_cfg.get("calibration_rotation_std_deg", 0.0)),
            translation_std_m=float(runtime_cfg.get("calibration_translation_std_m", 0.0)),
            intrinsics_std_fraction=float(runtime_cfg.get("calibration_intrinsics_std_fraction", 0.0)),
            principal_point_std_px=float(runtime_cfg.get("calibration_principal_point_std_px", 0.0)),
            seed=perturbation_seed + replan_index,
        )
    visualize_future_video = bool(cfg.EVALUATION.get("visualize_future_video", False))
    if visualize_future_video and mask_provider != "none":
        raise ValueError(
            "Mask-prompted LIBERO evaluation currently supports action inference only; "
            "set EVALUATION.visualize_future_video=false."
        )
    predicted_future_frames = None
    if uses_target3d and visualize_future_video:
        raise ValueError(
            "target3d runtime currently evaluates action inference only; "
            "set EVALUATION.visualize_future_video=false."
        )
    if visualize_future_video:
        infer_kwargs["num_video_frames"] = _get_num_video_frames(cfg)
    elif "num_video_frames" in inspect.signature(model.infer_action).parameters:
        infer_kwargs["num_video_frames"] = _get_num_video_frames(cfg)

    infer_started = time.perf_counter()
    trace_record: Optional[dict[str, Any]] = None
    if uses_target3d:
        pred, next_target_state = invoke_target3d_replan(
            model,
            infer_kwargs,
            geometry=geometry,
            previous_target_state=(
                None
                if target_runtime_state is None
                else target_runtime_state.get("previous_target_state")
            ),
            allow_initial_mask=bool(runtime_cfg.get("allow_initial_mask", False)),
        )
    else:
        with torch.no_grad():
            if visualize_future_video:
                pred = model.infer_joint(**infer_kwargs)
                predicted_future_frames = _select_predicted_future_frames(pred["video"], cfg)
            else:
                pred = model.infer_action(**infer_kwargs)
    if target_runtime_state is not None:
        tracker = target_runtime_state.get("latency_tracker")
        if isinstance(tracker, ReplanLatencyTracker):
            tracker.add(time.perf_counter() - infer_started)
        if uses_target3d:
            target_runtime_state["previous_target_state"] = next_target_state
            target_runtime_state["replan_index"] = replan_index + 1
            diagnostics = summarize_target_state(next_target_state)
            records = target_runtime_state.get("diagnostic_records")
            if isinstance(records, list):
                records.append(diagnostics)
            trace_records = target_runtime_state.get("trace_records")
            if isinstance(trace_records, list):
                environment_step = int(target_runtime_state.get("environment_step", -1))
                trace_record = _serialize_target3d_replan(
                    next_target_state,
                    geometry,
                    diagnostics,
                    replan_index=replan_index,
                    environment_step=environment_step,
                )
                projection_dir = target_runtime_state.get("projection_frame_dir")
                if projection_dir:
                    projection_path = (
                        Path(str(projection_dir)) / f"replan_{replan_index:04d}.png"
                    )
                    _save_target3d_projection_frame(
                        projection_path,
                        imgs,
                        geometry,
                        next_target_state,
                        diagnostics,
                        replan_index=replan_index,
                        environment_step=environment_step,
                    )
                    trace_record["projection_frame"] = str(projection_path)
                trace_records.append(trace_record)
            if diagnostics and bool(runtime_cfg.get("log_diagnostics", True)):
                logging.info(
                    "[target3d-replan] index=%d %s",
                    replan_index,
                    " ".join(
                        f"{key}={value:.5f}"
                        for key, value in sorted(diagnostics.items())
                    ),
                )
    action = pred["action"]  # [T, D]

    action = _denormalize_action(action, processor)[0]  # [T, D]


    action[..., -1] = action[..., -1] * 2 - 1
    action = invert_gripper_action(action)
    if bool(cfg.EVALUATION.get("binarize_gripper", False)):
        action[..., -1] = np.sign(action[..., -1])
    if trace_record is not None:
        trace_record["action_chunk"] = np.asarray(action, dtype=np.float32).tolist()
    return action, imgs, predicted_future_frames


def _get_max_steps(task_suite_name: str) -> int:
    if is_libero_pro():

        suite_steps = {
            "libero_spatial": 220,
            "libero_object": 280,
            "libero_goal": 300,
            "libero_10": 520,
        }
    else:
        suite_steps = {
            "libero_spatial": 400,
            "libero_object": 400,
            "libero_goal": 400,
            "libero_10": 700,
            "libero_90": 700,
        }


    if task_suite_name in suite_steps:
        return suite_steps[task_suite_name]

    base_suite = task_suite_name
    for suffix in ("_lan", "_object", "_swap", "_task", "_env"):
        if base_suite.endswith(suffix):
            base_suite = base_suite[: -len(suffix)]
            break
    if base_suite not in suite_steps:
        raise ValueError(f"Unknown task suite: {task_suite_name}")
    return suite_steps[base_suite]


def run_single_episode(
    env,
    initial_state,
    task_description: str,
    model: torch.nn.Module,
    processor: ImageWAMProcessor,
    cfg: DictConfig,
    episode_idx: int,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
    latency_tracker: Optional[ReplanLatencyTracker] = None,
    target_diagnostic_records: Optional[list[dict[str, float]]] = None,
    target_trace_records: Optional[list[dict[str, Any]]] = None,
    action_trace_records: Optional[list[dict[str, Any]]] = None,
    projection_frame_dir: Optional[Path] = None,
) -> tuple[bool, list, list[dict[str, Any]], Optional[float]]:
    max_steps = _get_max_steps(cfg.EVALUATION.task_suite_name)
    replan_steps = int(cfg.EVALUATION.get("replan_steps", 5))
    num_steps_wait = int(cfg.EVALUATION.get("num_steps_wait", 5))
    use_action_ensembler = bool(cfg.EVALUATION.get("use_action_ensembler", False))
    visualize_future_video = bool(cfg.EVALUATION.get("visualize_future_video", False))
    save_rollout = bool(cfg.EVALUATION.get("save_rollout_video", True))
    capture_steps = set(_get_future_frame_capture_steps(cfg)[1:])

    env.reset()
    obs = env.set_init_state(initial_state)
    if use_action_ensembler:
        ensembler = ActionEnsembler()
        ensembler.reset()

    replay_images = []
    predicted_future_video_clips: list[dict[str, Any]] = []
    episode_future_clip_psnr: list[float] = []
    pending_actions: list[list[float]] = []
    current_predicted_future_clip: Optional[dict[str, Any]] = None
    current_replan_step = 0
    current_replan_idx = -1
    target_runtime_state: dict[str, Any] = {
        "previous_target_state": None,
        "replan_index": 0,
        "latency_tracker": latency_tracker,
        "diagnostic_records": target_diagnostic_records,
        "trace_records": target_trace_records,
        "projection_frame_dir": projection_frame_dir,
    }

    t = 0
    done = False
    pbar = tqdm(total=max_steps + num_steps_wait, desc=f"Episode {episode_idx + 1}")
    while t < max_steps + num_steps_wait:
        pbar.update(1)
        if t < num_steps_wait:
            obs, _, done, _ = env.step(get_libero_dummy_action())
            t += 1
            continue

        if len(pending_actions) == 0:
            target_runtime_state["environment_step"] = int(t)
            action_chunk, imgs, predicted_future_frames = _predict_action_chunk(
                obs=obs,
                task_description=task_description,
                model=model,
                processor=processor,
                cfg=cfg,
                action_horizon=action_horizon,
                input_w=input_w,
                input_h=input_h,
                model_device=model_device,
                env=env,
                target_runtime_state=target_runtime_state,
            )
            if isinstance(action_trace_records, list):
                action_trace_records.append(
                    {
                        "replan_index": int(len(action_trace_records)),
                        "environment_step": int(t),
                        "action_chunk": np.asarray(
                            action_chunk, dtype=np.float32
                        ).tolist(),
                    }
                )
            if predicted_future_frames is not None:
                current_replan_idx += 1
                current_predicted_future_clip = {
                    "replan_idx": current_replan_idx,
                    "gt_frames": [imgs.copy()],
                    "pred_frames": predicted_future_frames,
                }
            else:
                current_predicted_future_clip = None
            current_replan_step = 0
            if use_action_ensembler:
                ensembler.add_actions(action_chunk, t)
                pending_actions = [ensembler.get_action(ts).tolist() for ts in range(t, t + replan_steps)]
            else:
                pending_actions = action_chunk[:replan_steps].tolist()
            if save_rollout:
                replay_images.append(imgs.copy())
        else:
            if save_rollout:
                imgs = get_libero_image(obs)
                replay_images.append(imgs.copy())

        obs, _, done, _ = env.step(pending_actions.pop(0))
        if visualize_future_video and current_predicted_future_clip is not None:
            current_replan_step += 1
            if current_replan_step in capture_steps:
                current_predicted_future_clip["gt_frames"].append(get_libero_image(obs))
            if done or len(pending_actions) == 0:
                expected_frame_count = 1 + sum(
                    1 for capture_step in capture_steps if capture_step <= current_replan_step
                )
                gt_len = len(current_predicted_future_clip["gt_frames"])
                pred_len = len(current_predicted_future_clip["pred_frames"])
                assert gt_len == expected_frame_count, (
                    "GT future frames do not match expected capture count: "
                    f"gt_len={gt_len} expected={expected_frame_count} "
                    f"episode={episode_idx} replan={current_predicted_future_clip['replan_idx']} "
                    f"current_replan_step={current_replan_step} capture_steps={sorted(capture_steps)}."
                )
                assert pred_len >= expected_frame_count, (
                    "Predicted future frames shorter than expected capture count: "
                    f"pred_len={pred_len} expected={expected_frame_count} "
                    f"episode={episode_idx} replan={current_predicted_future_clip['replan_idx']}."
                )
                if pred_len != expected_frame_count:
                    logging.info(
                        "Align predicted clip length to executed steps: "
                        "episode=%s replan=%s done=%s expected=%s pred_full=%s",
                        episode_idx,
                        current_predicted_future_clip["replan_idx"],
                        done,
                        expected_frame_count,
                        pred_len,
                    )
                current_predicted_future_clip["pred_frames"] = current_predicted_future_clip["pred_frames"][
                    :expected_frame_count
                ]
                assert len(current_predicted_future_clip["gt_frames"]) == len(
                    current_predicted_future_clip["pred_frames"]
                ), (
                    "GT/pred frame count mismatch after alignment: "
                    f"len(gt_frames)={len(current_predicted_future_clip['gt_frames'])} "
                    f"len(pred_frames)={len(current_predicted_future_clip['pred_frames'])} "
                    f"episode={episode_idx} replan={current_predicted_future_clip['replan_idx']}."
                )
                clip_psnr = _compute_clip_mean_psnr(
                    current_predicted_future_clip["gt_frames"],
                    current_predicted_future_clip["pred_frames"],
                )
                if clip_psnr is not None:
                    episode_future_clip_psnr.append(clip_psnr)
                predicted_future_video_clips.append(current_predicted_future_clip)
                current_predicted_future_clip = None
        if done:
            break
        t += 1
    pbar.close()

    episode_mean_psnr = (
        float(np.mean(episode_future_clip_psnr)) if len(episode_future_clip_psnr) > 0 else None
    )
    return bool(done), replay_images, predicted_future_video_clips, episode_mean_psnr


def run_single_task(
    task,
    initial_states,
    trial_ids: Sequence[int],
    model: torch.nn.Module,
    processor: ImageWAMProcessor,
    cfg: DictConfig,
    video_dir: Path,
    predicted_video_dir: Path,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
) -> dict:
    mask_provider = str(cfg.EVALUATION.get("mask_provider", "none")).strip().lower()
    if mask_provider not in {"none", "libero_oracle"}:
        raise ValueError(
            f"Unsupported EVALUATION.mask_provider={mask_provider!r}; expected none or libero_oracle."
        )
    env, task_description = get_libero_env(
        task,
        LIBERO_ENV_RESOLUTION,
        cfg.get("seed"),
        segmentation=mask_provider == "libero_oracle",
    )
    visualize_future_video = bool(cfg.EVALUATION.get("visualize_future_video", False))
    results = {
        "successes": 0,
        "failure_episodes": [],
        "success_episodes": [],
        "task_description": task_description,
        "mask_provider": mask_provider,
    }
    if visualize_future_video:
        results["episode_future_video_psnr"] = []
        results["future_video_psnr_mean"] = None
    runtime_cfg = cfg.EVALUATION.get("target3d_runtime", {})
    latency_tracker = ReplanLatencyTracker(
        warmup=int(runtime_cfg.get("latency_warmup_replans", 20)),
        measure=int(runtime_cfg.get("latency_measure_replans", 100)),
    )
    target_diagnostic_records: list[dict[str, float]] = []
    episode_target3d_diagnostics: list[dict[str, Any]] = []
    save_target_trace = bool(runtime_cfg.get("save_trace", False))
    save_projection_frames = bool(runtime_cfg.get("save_projection_frames", False))
    save_action_trace = bool(runtime_cfg.get("save_action_trace", False))
    episode_target3d_traces: list[dict[str, Any]] = []
    episode_action_traces: list[dict[str, Any]] = []
    if len(initial_states) != len(trial_ids):
        raise ValueError(
            "initial_states and trial_ids must have equal lengths, got "
            f"{len(initial_states)} and {len(trial_ids)}."
        )

    for local_trial_idx, trial_idx in enumerate(trial_ids):
        episode_target_records: list[dict[str, float]] = []
        episode_trace_records: list[dict[str, Any]] = []
        episode_action_records: list[dict[str, Any]] = []
        projection_frame_dir = (
            video_dir
            / "target3d_projection_frames"
            / f"task{int(cfg.EVALUATION.task_id)}_trial{int(trial_idx)}"
            if save_projection_frames and model_uses_target3d(model)
            else None
        )
        success, replay_images, predicted_future_video_clips, episode_mean_psnr = run_single_episode(
            env=env,
            initial_state=initial_states[local_trial_idx],
            task_description=task_description,
            model=model,
            processor=processor,
            cfg=cfg,
            episode_idx=trial_idx,
            action_horizon=action_horizon,
            input_w=input_w,
            input_h=input_h,
            model_device=model_device,
            latency_tracker=latency_tracker,
            target_diagnostic_records=episode_target_records,
            target_trace_records=(episode_trace_records if save_target_trace else None),
            action_trace_records=(episode_action_records if save_action_trace else None),
            projection_frame_dir=projection_frame_dir,
        )
        target_diagnostic_records.extend(episode_target_records)
        if model_uses_target3d(model):
            episode_target3d_diagnostics.append(
                aggregate_target_diagnostics(episode_target_records)
            )
            if save_target_trace:
                episode_target3d_traces.append(
                    {"trial": int(trial_idx), "records": episode_trace_records}
                )
        if save_action_trace:
            episode_action_traces.append(
                {"trial": int(trial_idx), "records": episode_action_records}
            )
        if success:
            results["successes"] += 1
            results["success_episodes"].append(trial_idx)
        else:
            results["failure_episodes"].append(trial_idx)
        if visualize_future_video:
            results["episode_future_video_psnr"].append(episode_mean_psnr)

        if bool(cfg.EVALUATION.get("save_rollout_video", True)):
            save_rollout_video(
                video_dir,
                replay_images,
                f"task{cfg.EVALUATION.task_id}_trial{trial_idx}",
                success=success,
                task_description=task_description,
            )
        if visualize_future_video:
            if len(predicted_future_video_clips) == 0:
                logging.warning(
                    "No predicted future frames collected for task %s trial %s.",
                    cfg.EVALUATION.task_id,
                    trial_idx,
                )
            else:
                all_gt_frames = []
                all_pred_frames = []
                for clip in predicted_future_video_clips:
                    all_gt_frames.extend(clip["gt_frames"])
                    all_pred_frames.extend(clip["pred_frames"])
                    save_prediction_video(
                        predicted_video_dir,
                        clip["gt_frames"],
                        clip["pred_frames"],
                        f"task{cfg.EVALUATION.task_id}_trial{trial_idx}",
                        clip["replan_idx"],
                        success=success,
                        task_description=task_description,
                    )
                save_prediction_video(
                    predicted_video_dir,
                    all_gt_frames,
                    all_pred_frames,
                    f"task{cfg.EVALUATION.task_id}_trial{trial_idx}",
                    "all",
                    success=success,
                    task_description=task_description,
                )

    if visualize_future_video:
        valid_episode_psnr = [x for x in results["episode_future_video_psnr"] if x is not None]
        if len(valid_episode_psnr) > 0:
            results["future_video_psnr_mean"] = float(np.mean(valid_episode_psnr))
    results["replan_latency"] = latency_tracker.summary()
    if model_uses_target3d(model):
        results["target3d_diagnostics"] = aggregate_target_diagnostics(
            target_diagnostic_records
        )
        results["episode_target3d_diagnostics"] = episode_target3d_diagnostics
        if save_target_trace:
            results["episode_target3d_traces"] = episode_target3d_traces
    if save_action_trace:
        results["episode_action_traces"] = episode_action_traces
    return results


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_libero.yaml")
def eval_single_process(cfg: DictConfig):
    start_time = time.time()
    partial_state = PartialState()
    partial_state.config = cfg

    if cfg.get("seed") is not None:
        set_global_seed(int(cfg.seed), get_worker_init_fn=False)

    if cfg.ckpt is None:
        raise ValueError("cfg.ckpt must not be None.")
    _validate_visualize_future_video_cfg(cfg)

    ckpt_path = _resolve_path(str(cfg.ckpt), base=project_root)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt_tag = _resolve_ckpt_tag(ckpt_path)
    output_dir = _resolve_tagged_output_dir(
        _resolve_path(str(cfg.EVALUATION.output_dir), base=project_root),
        ckpt_tag,
    )
    cfg.EVALUATION.output_dir = str(output_dir)

    env_num = int(cfg.EVALUATION.get("env_num", 1))
    if env_num != 1:
        raise ValueError(
            "Only env_num=1 is supported in eval_libero_single.py. "
            "Use run_libero_manager/run_libero_parallel_test.sh for multi-GPU task parallelism."
        )

    model_device = _resolve_eval_device(cfg)
    model_dtype = _mixed_precision_to_model_dtype(cfg.get("mixed_precision", "bf16"))
    model_cfg = _resolve_model_cfg(cfg)
    model = instantiate(model_cfg, model_dtype=model_dtype, device=model_device)
    _load_model_checkpoint(model, str(ckpt_path))
    model = model.to(model_device).eval()

    dataset_stats_path = _resolve_dataset_stats_path(cfg)
    dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
    processor: ImageWAMProcessor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(dataset_stats)
    logging.info("Using dataset stats: %s", dataset_stats_path)

    action_horizon_cfg = cfg.EVALUATION.get("action_horizon", None)
    if action_horizon_cfg is None:
        action_horizon = int(cfg.data.train.num_frames) - 1
    else:
        action_horizon = int(action_horizon_cfg)
    if action_horizon <= 0:
        raise ValueError(f"EVALUATION.action_horizon must be positive, got {action_horizon}")

    video_size = cfg.data.train.get("video_size", [224, 224])
    if len(video_size) != 2:
        raise ValueError(f"data.train.video_size must be [H, W], got {video_size}")
    input_h = int(video_size[0])
    input_w = int(video_size[1])
    concat_multi_camera = cfg.data.train.get("concat_multi_camera", None)
    shape_meta_images = [meta["shape"] for meta in processor.shape_meta["images"]]

    benchmark_dict = get_benchmark_dict()
    task_choices = _load_task_choices(cfg)
    chunk_mode = len(task_choices) > 1
    all_results = []
    task_suite_cache = {}

    for suite_name, task_id in task_choices:
        task_start_time = time.time()
        cfg.EVALUATION.task_suite_name = suite_name
        cfg.EVALUATION.task_id = int(task_id)

        local_log_dir = Path(cfg.EVALUATION.output_dir)
        local_log_dir.mkdir(parents=True, exist_ok=True)
        video_dir = local_log_dir / cfg.EVALUATION.task_suite_name / "videos"
        video_dir.mkdir(parents=True, exist_ok=True)
        predicted_video_dir = local_log_dir / cfg.EVALUATION.task_suite_name / "predicted_videos"
        if bool(cfg.EVALUATION.get("visualize_future_video", False)):
            predicted_video_dir.mkdir(parents=True, exist_ok=True)
        task_output_dir = local_log_dir / cfg.EVALUATION.task_suite_name
        _save_resolved_eval_config(
            cfg,
            model_cfg,
            task_output_dir / f"eval_config_gpu{cfg.gpu_id}_task{cfg.EVALUATION.task_id}.yaml",
        )

        suite_name = str(cfg.EVALUATION.task_suite_name)
        if suite_name not in task_suite_cache:
            task_suite_cache[suite_name] = benchmark_dict[suite_name]()
        task_suite = task_suite_cache[suite_name]
        task = task_suite.get_task(cfg.EVALUATION.task_id)
        initial_states = task_suite.get_task_init_states(cfg.EVALUATION.task_id)
        num_trials = int(cfg.EVALUATION.num_trials)
        trial_start = int(cfg.EVALUATION.get("trial_start", 0))
        if num_trials <= 0:
            raise ValueError(f"EVALUATION.num_trials must be positive, got {num_trials}.")
        if trial_start < 0:
            raise ValueError(
                f"EVALUATION.trial_start must be non-negative, got {trial_start}."
            )
        trial_stop = trial_start + num_trials
        if len(initial_states) == 0:
            raise ValueError("LIBERO returned no initial states for this task.")
        while len(initial_states) < trial_stop:
            missing = trial_stop - len(initial_states)
            initial_states.extend(initial_states[: min(len(initial_states), missing)])

        trial_ids = list(range(trial_start, trial_stop))
        trial_initial_states = initial_states[trial_start:trial_stop]

        results = {
            "task_suite": cfg.EVALUATION.task_suite_name,
            "task_id": cfg.EVALUATION.task_id,
            "task_description": None,
            "successes": 0,
            "total_episodes": num_trials,
            "trial_start": trial_start,
            "trial_ids": trial_ids,
            "gpu_id": int(cfg.gpu_id),
            "success_episodes": [],
            "failure_episodes": [],
            "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration": 0,
            "evaluation_seed": None if cfg.get("seed") is None else int(cfg.seed),


            "action_mode": str(cfg.EVALUATION.get("action_mode", "unspecified")),
            "checkpoint_fingerprint": cfg.EVALUATION.get(
                "checkpoint_fingerprint", None
            ),
            "legacy_future_gate": cfg.EVALUATION.get(
                "legacy_future_gate", None
            ),
            "action_route": cfg.EVALUATION.get("action_route", None),
            "utility_auc_approved": bool(
                cfg.EVALUATION.get("utility_auc_approved", False)
            ),
            "utility_auc_approval_checkpoint_fingerprint": cfg.EVALUATION.get(
                "utility_auc_approval_checkpoint_fingerprint", None
            ),
            "action_horizon": int(cfg.EVALUATION.get("action_horizon", 16)),
            "replan_steps": int(cfg.EVALUATION.get("replan_steps", 5)),
            "initial_state_fingerprints": [
                fingerprint_initial_state(state) for state in trial_initial_states
            ],
            "save_rollout_video": bool(
                cfg.EVALUATION.get("save_rollout_video", True)
            ),
        }

        logging.info(
            "Running LIBERO evaluation with env_num=1 suite=%s task_id=%s chunk=%s/%s",
            cfg.EVALUATION.task_suite_name,
            cfg.EVALUATION.task_id,
            len(all_results) + 1,
            len(task_choices),
        )
        task_results = run_single_task(
            task=task,
            initial_states=trial_initial_states,
            trial_ids=trial_ids,
            model=model,
            processor=processor,
            cfg=cfg,
            video_dir=video_dir,
            predicted_video_dir=predicted_video_dir,
            action_horizon=action_horizon,
            input_w=input_w,
            input_h=input_h,
            model_device=model_device,
        )
        results.update(task_results)

        results["duration"] = time.time() - (task_start_time if chunk_mode else start_time)
        output_dir = Path(cfg.EVALUATION.output_dir) / cfg.EVALUATION.task_suite_name
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / f"gpu{cfg.gpu_id}_task{cfg.EVALUATION.task_id}_results.json"


        atomic_json_dump(
            output_file,
            results,
            indent=4,
            encoder_cls=NumpyEncoder,
        )

        print(
            f"Task {cfg.EVALUATION.task_suite_name}/{cfg.EVALUATION.task_id} completed: "
            f"{results['successes']}/{cfg.EVALUATION.num_trials} successes"
        )
        if results.get("future_video_psnr_mean") is not None:
            print(f"Task {cfg.EVALUATION.task_id} future-video PSNR mean: {results['future_video_psnr_mean']:.4f}")
        print(f"Time taken: {results['duration']:.2f} seconds")
        all_results.append(results)

    return all_results[0] if len(all_results) == 1 else all_results


if __name__ == "__main__":
    eval_single_process()
