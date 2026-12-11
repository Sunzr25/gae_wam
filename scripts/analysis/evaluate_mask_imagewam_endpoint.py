#!/usr/bin/env python3
"""Held-out endpoint image-edit audit for FLUX.2 ImageWAM checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

import numpy as np
from PIL import Image, ImageDraw
import torch

if TYPE_CHECKING:
    from omegaconf import DictConfig


_SINGLE_PROCESS_DISTRIBUTED_ENV_KEYS = (
    "RANK",
    "WORLD_SIZE",
    "LOCAL_RANK",
    "LOCAL_WORLD_SIZE",
    "GROUP_RANK",
    "ROLE_RANK",
    "ROLE_WORLD_SIZE",
    "MASTER_ADDR",
    "MASTER_PORT",
    "TORCHELASTIC_RUN_ID",
    "TORCHELASTIC_RESTART_COUNT",
    "TORCHELASTIC_MAX_RESTARTS",
    "TORCHELASTIC_ERROR_FILE",
    "PMI_RANK",
    "PMI_SIZE",
    "PMI_LOCAL_RANK",
    "OMPI_COMM_WORLD_RANK",
    "OMPI_COMM_WORLD_SIZE",
    "OMPI_COMM_WORLD_LOCAL_RANK",
    "OMPI_COMM_WORLD_LOCAL_SIZE",
    "MV2_COMM_WORLD_RANK",
    "MV2_COMM_WORLD_SIZE",
    "MV2_COMM_WORLD_LOCAL_RANK",
    "MV2_COMM_WORLD_LOCAL_SIZE",
)


def _sanitize_single_process_environment() -> dict[str, str]:
    """Remove scheduler/torchrun rendezvous state for this one-process audit."""

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        raise RuntimeError(
            "The endpoint evaluator is single-process, but a torch.distributed "
            "process group is already initialized. Launch it as plain Python."
        )
    removed: dict[str, str] = {}
    for name in _SINGLE_PROCESS_DISTRIBUTED_ENV_KEYS:
        value = os.environ.pop(name, None)
        if value is not None:
            removed[name] = value
    return removed


def _finite_mean(values: Iterable[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return float(np.mean(present)) if present else None


def _rgb_region_error(
    prediction: torch.Tensor,
    target: torch.Tensor,
    region: torch.Tensor,
) -> tuple[float | None, float | None, int]:
    """Return RGB MAE, RGB RMSE, and foreground-pixel count for one endpoint."""

    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError(
            "Endpoint RGB tensors must be matching [3,H,W] tensors, got "
            f"pred={tuple(prediction.shape)} target={tuple(target.shape)}."
        )
    if region.shape != prediction.shape[-2:]:
        raise ValueError(
            "Target region must match endpoint spatial size, got "
            f"region={tuple(region.shape)} image={tuple(prediction.shape[-2:])}."
        )
    pixels = int(region.sum().item())
    if pixels == 0:
        return None, None, 0
    difference = prediction.float()[:, region] - target.float()[:, region]
    return (
        float(difference.abs().mean().item()),
        float(difference.square().mean().sqrt().item()),
        pixels,
    )


def _mask_overlap(
    prediction: torch.Tensor,
    target: torch.Tensor,
    validity: torch.Tensor | None = None,
) -> tuple[float, float]:
    """Compute binary IoU/Dice with explicit empty-mask semantics."""

    if prediction.shape != target.shape or prediction.ndim != 2:
        raise ValueError(
            "Mask tensors must be matching [H,W] tensors, got "
            f"pred={tuple(prediction.shape)} target={tuple(target.shape)}."
        )
    prediction = prediction.to(dtype=torch.bool)
    target = target.to(dtype=torch.bool)
    if validity is not None:
        if validity.shape != target.shape:
            raise ValueError(
                "Mask validity must match [H,W] mask tensors, got "
                f"validity={tuple(validity.shape)} target={tuple(target.shape)}."
            )
        validity = validity.to(dtype=torch.bool)
        if not bool(validity.any().item()):
            raise ValueError("Mask overlap has no valid annotated pixels.")
        prediction = prediction[validity]
        target = target[validity]
    intersection = int((prediction & target).sum().item())
    union = int((prediction | target).sum().item())
    total = int(prediction.sum().item()) + int(target.sum().item())


    return (
        1.0 if union == 0 else float(intersection / union),
        1.0 if total == 0 else float((2 * intersection) / total),
    )


def _tensor_to_rgb_image(value: torch.Tensor) -> Image.Image:
    if value.ndim != 3 or value.shape[0] != 3:
        raise ValueError(f"Expected endpoint RGB [3,H,W], got {tuple(value.shape)}.")
    array = (
        value.detach().float().cpu().clamp(0.0, 1.0).mul(255).round().to(torch.uint8)
        .permute(1, 2, 0)
        .numpy()
    )
    return Image.fromarray(array, mode="RGB")


def _mask_image(value: torch.Tensor) -> Image.Image:
    if value.ndim != 2:
        raise ValueError(f"Expected mask [H,W], got {tuple(value.shape)}.")
    array = value.detach().cpu().to(torch.uint8).mul(255).numpy()
    return Image.fromarray(array, mode="L").convert("RGB")


def _save_visualization(
    path: Path,
    *,
    source: torch.Tensor,
    prediction: torch.Tensor,
    target: torch.Tensor,
    target_mask: torch.Tensor,
    predicted_mask: torch.Tensor | None,
) -> None:
    """Save a compact source/prediction/target endpoint strip."""

    panels = [
        ("source", _tensor_to_rgb_image(source)),
        ("prediction", _tensor_to_rgb_image(prediction)),
        ("target", _tensor_to_rgb_image(target)),
        ("target mask", _mask_image(target_mask)),
    ]
    if predicted_mask is not None:
        panels.append(("predicted mask", _mask_image(predicted_mask)))
    width, height = panels[0][1].size
    canvas = Image.new("RGB", (width * len(panels), height + 20), color="white")
    draw = ImageDraw.Draw(canvas)
    for index, (label, panel) in enumerate(panels):
        x = index * width
        canvas.paste(panel, (x, 20))
        draw.text((x + 2, 2), label, fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def _load_resolved_config(path: Path) -> "DictConfig":
    from omegaconf import DictConfig, OmegaConf

    if not path.is_file():
        raise FileNotFoundError(f"Resolved training config does not exist: {path}")
    config = OmegaConf.load(path)
    if not isinstance(config, DictConfig):
        raise ValueError(f"Resolved config must be a mapping, got {type(config)}: {path}")
    try:
        OmegaConf.resolve(config)
    except Exception as exc:
        raise ValueError(
            f"Could not resolve training config {path}. Pass the resolved config.yaml "
            "written by scripts/train.py, not an unresolved task config."
        ) from exc
    if config.get("model") is None or config.get("data") is None:
        raise ValueError("Resolved training config must contain top-level `model` and `data`.")
    return config


def _attach_evaluation_sidecars(
    cfg: "DictConfig",
    *,
    mask_sidecar_dir: Path | None,
    geometry_sidecar_dir: Path | None,
) -> "DictConfig":
    """Attach held-out labels to every configured dataset split."""

    from omegaconf import OmegaConf

    result = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    for split in ("train", "val"):
        if result.data.get(split) is None or result.data[split].get("processor") is None:
            continue
        prefix = f"data.{split}.processor"
        if mask_sidecar_dir is not None:
            OmegaConf.update(
                result,
                f"{prefix}.mask_sidecar_dir",
                str(mask_sidecar_dir.resolve()),
                force_add=True,
            )
            OmegaConf.update(result, f"{prefix}.mask_required", True, force_add=True)
            OmegaConf.update(
                result,
                f"{prefix}.mask_sidecar_format",
                "packed_frames_subset_v1",
                force_add=True,
            )
            OmegaConf.update(result, f"{prefix}.sidecar_index_key", "index", force_add=True)
        if geometry_sidecar_dir is not None:
            OmegaConf.update(
                result,
                f"{prefix}.geometry_sidecar_dir",
                str(geometry_sidecar_dir.resolve()),
                force_add=True,
            )
            OmegaConf.update(result, f"{prefix}.geometry_required", True, force_add=True)
    return result


def _build_heldout_dataset(
    cfg: "DictConfig",
    *,
    config_path: Path,
    dataset_stats: Path | None,
):
    """Build only the validation side of the configured dataset contract."""

    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    data_cfg = cfg.data
    val_cfg = data_cfg.get("val")
    if val_cfg is not None:
        stats = (
            dataset_stats
            or _as_existing_path(val_cfg.get("pretrained_norm_stats"))
            or _as_existing_path(data_cfg.train.get("pretrained_norm_stats"))
            or _as_existing_path(config_path.parent / "dataset_stats.json")
        )
        if stats is None:
            raise ValueError(
                "Held-out `data.val` requires normalization stats. Supply "
                "--dataset-stats or retain pretrained_norm_stats in the resolved config."
            )
        return instantiate(val_cfg, pretrained_norm_stats=str(stats))


    train_cfg = data_cfg.train
    val_fraction = float(train_cfg.get("val_set_proportion", 0.0) or 0.0)
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(
            "No held-out dataset is defined: resolved config has no `data.val` and "
            f"data.train.val_set_proportion={val_fraction}. Add `data.val` or use a "
            "training config with a non-zero held-out split; this audit will not score "
            "training samples as held-out evidence."
        )
    stats = (
        dataset_stats
        or _as_existing_path(train_cfg.get("pretrained_norm_stats"))
        or _as_existing_path(config_path.parent / "dataset_stats.json")
    )
    if stats is None:
        raise ValueError(
            "Deriving a held-out dataset from data.train requires normalization stats. "
            "Supply --dataset-stats or preserve dataset_stats.json beside config.yaml."
        )
    holdout_cfg = OmegaConf.create(OmegaConf.to_container(train_cfg, resolve=True))
    holdout_cfg.is_training_set = False
    holdout_cfg.video_augmentation = None
    holdout_cfg.condition_frame_augmentation = None
    return instantiate(holdout_cfg, pretrained_norm_stats=str(stats))


def _as_existing_path(value: Any) -> Path | None:
    if value is None or value == "":
        return None
    path = Path(str(value))
    return path if path.is_file() else None


def _select_indices(length: int, *, indices: str | None, count: int, seed: int) -> list[int]:
    if length <= 0:
        raise ValueError("Held-out dataset is empty.")
    if indices is not None:
        try:
            selected = [int(token.strip()) for token in indices.split(",") if token.strip()]
        except ValueError as exc:
            raise ValueError("--indices must be a comma-separated list of integers.") from exc
        if not selected:
            raise ValueError("--indices did not contain any dataset indices.")
        if len(set(selected)) != len(selected):
            raise ValueError("--indices contains duplicates; use each held-out sample once.")
        invalid = [index for index in selected if index < 0 or index >= length]
        if invalid:
            raise ValueError(f"--indices outside held-out dataset [0,{length}): {invalid}")
        return selected
    if count < 1:
        raise ValueError("--num-samples must be positive.")
    if count > length:
        raise ValueError(f"Requested {count} samples but held-out dataset has only {length}.")

    return sorted(np.random.default_rng(seed).choice(length, size=count, replace=False).tolist())


def _select_geometry_eligible_indices(
    dataset,
    *,
    count: int,
    seed: int,
) -> tuple[list[int], int]:
    """Select a deterministic held-out mechanism subset using labels only."""

    from gae_wam.models.backbones.visual_hull_alignment import (
        MaskVisualHullTeacher,
    )
    from gae_wam.trainer import Wan22Trainer

    if count < 1:
        raise ValueError("--geometry-eligible-samples must be positive.")
    teacher = MaskVisualHullTeacher()
    selected: list[int] = []
    screened = 0
    permutation = np.random.default_rng(seed).permutation(len(dataset))
    for raw_index in permutation.tolist():
        screened += 1
        sample = Wan22Trainer._to_batched_eval_sample(dataset[int(raw_index)])
        video = sample.get("video")
        if not isinstance(video, torch.Tensor) or video.ndim != 5:
            raise ValueError(
                f"Held-out sample {raw_index} has no batched [B,C,T,H,W] video."
            )
        geometry = _future_geometry_inputs(
            sample,
            index=int(raw_index),
            mosaic_shape=tuple(map(int, video.shape[-2:])),
            required=True,
        )
        assert geometry is not None
        layout = geometry.pop("layout")
        del layout
        hull = teacher(
            **{
                name: value.unsqueeze(0)
                for name, value in geometry.items()
                if name
                in {
                    "target_masks",
                    "mask_validity",
                    "mask_confidence",
                    "intrinsics",
                    "world_to_camera",
                    "image_sizes",
                    "view_validity",
                }
            }
        )
        points = int(hull.point_validity[0].sum().item())
        if points >= teacher.min_points_per_row:
            selected.append(int(raw_index))
            if len(selected) == count:
                return sorted(selected), screened
    raise ValueError(
        f"Only found {len(selected)} geometry-eligible held-out samples after "
        f"screening all {len(dataset)} rows; requested {count}."
    )


def _required_future_rgb(sample: dict[str, Any], *, index: int) -> torch.Tensor:
    """Return the normalized future RGB endpoint from ``sample['video']``."""

    video = sample.get("video")
    if not isinstance(video, torch.Tensor):
        raise ValueError(f"Held-out sample {index} has no tensor `video` field.")
    if video.ndim != 5 or video.shape[0] != 1 or video.shape[1] != 3 or video.shape[2] < 2:
        raise ValueError(
            f"Held-out sample {index} video must be [1,3,T,H,W] with T>=2, "
            f"got {tuple(video.shape)}."
        )
    return video[0, :, -1]


def _required_future_mask(
    sample: dict[str, Any], *, index: int
) -> tuple[torch.Tensor, torch.Tensor]:
    mask_video = sample.get("mask_video")
    mask_valid = sample.get("mask_valid")
    if not isinstance(mask_video, torch.Tensor) or not isinstance(mask_valid, torch.Tensor):
        raise ValueError(
            f"Held-out sample {index} has no usable mask_video/mask_valid. "
            "Use a Mask-ImageWAM dataset with valid current and future mask sidecars."
        )
    if mask_video.ndim != 5 or mask_video.shape[:2] != (1, 3):
        raise ValueError(
            f"Held-out sample {index} mask_video must be [1,3,T,H,W], got {tuple(mask_video.shape)}."
        )
    if mask_valid.ndim != 2 or mask_valid.shape[0] != 1 or mask_valid.shape[1] != mask_video.shape[2]:
        raise ValueError(
            f"Held-out sample {index} mask_valid must be [1,T] aligned with mask_video, got "
            f"{tuple(mask_valid.shape)} and {tuple(mask_video.shape)}."
        )
    if not bool(mask_valid[0, -1].item()):
        raise ValueError(
            f"Held-out sample {index} has an invalid future endpoint mask. "
            "Repair/provide the mask sidecar before running an endpoint audit."
        )
    per_view_masks = sample.get("target_masks")
    per_view_valid = sample.get("target_mask_valid")
    if not isinstance(per_view_masks, torch.Tensor) or not isinstance(
        per_view_valid, torch.Tensor
    ):
        raise ValueError(
            f"Held-out sample {index} lacks per-view target_masks/target_mask_valid; "
            "a merged validity bit cannot distinguish an unannotated camera from "
            "true background."
        )
    if per_view_masks.ndim != 6 or per_view_masks.shape[0] != 1 or per_view_masks.shape[3] != 1:
        raise ValueError(
            f"Held-out sample {index} target_masks must be [1,V,T,1,H,W], got "
            f"{tuple(per_view_masks.shape)}."
        )
    if per_view_valid.ndim != 3 or tuple(per_view_valid.shape) != tuple(
        per_view_masks.shape[:3]
    ):
        raise ValueError(
            f"Held-out sample {index} target_mask_valid must be [1,V,T] aligned "
            f"with target_masks, got {tuple(per_view_valid.shape)} and "
            f"{tuple(per_view_masks.shape)}."
        )
    views = int(per_view_masks.shape[1])
    view_height, view_width = map(int, per_view_masks.shape[-2:])
    output_height, output_width = map(int, mask_video.shape[-2:])
    endpoint_valid = per_view_valid[0, :, -1].to(dtype=torch.bool)
    tiles = endpoint_valid[:, None, None].expand(views, view_height, view_width)
    if views == 1 and (output_height, output_width) == (view_height, view_width):
        pixel_valid = tiles[0]
    elif (output_height, output_width) == (view_height, views * view_width):
        pixel_valid = torch.cat([tiles[view] for view in range(views)], dim=-1)
    elif (output_height, output_width) == (views * view_height, view_width):
        pixel_valid = torch.cat([tiles[view] for view in range(views)], dim=-2)
    elif views == 3 and (output_height, output_width) in {
        (288, 256),
        (384, 320),
    }:


        if output_height % 3 or output_width % 2:
            raise ValueError(
                f"Held-out sample {index} RoboTwin T-layout must be divisible "
                f"into a 3x2 canvas, got {output_height}x{output_width}."
            )
        top_height = 2 * output_height // 3
        half_width = output_width // 2
        pixel_valid = torch.empty(
            (output_height, output_width),
            dtype=torch.bool,
            device=endpoint_valid.device,
        )
        pixel_valid[:top_height, :] = endpoint_valid[0]
        pixel_valid[top_height:, :half_width] = endpoint_valid[1]
        pixel_valid[top_height:, half_width:] = endpoint_valid[2]
    else:
        raise ValueError(
            f"Held-out sample {index} camera validity layout cannot be inferred: "
            f"mosaic={output_height}x{output_width}, views={views}, "
            f"per_view={view_height}x{view_width}."
        )
    if not bool(pixel_valid.any().item()):
        raise ValueError(f"Held-out sample {index} has no valid future mask camera.")
    return mask_video[0, 0, -1].gt(0.0), pixel_valid


_CALIBRATED_GEOMETRY_METRICS = (
    "geometry_teacher_mean_confidence",
    "pred_cross_view_rgb_l1",
    "gt_cross_view_rgb_l1",
    "cross_view_residual_disagreement_l1",
    "pred_minus_gt_cross_view_rgb_l1",
    "predicted_mask_probe_support",
    "predicted_mask_all_view_probe_support",
)


def _future_geometry_inputs(
    sample: dict[str, Any],
    *,
    index: int,
    mosaic_shape: tuple[int, int],
    required: bool,
) -> dict[str, Any] | None:
    """Select the calibrated future endpoint used by the edit audit."""

    names = (
        "target_masks",
        "target_mask_valid",
        "target_mask_confidence",
        "camera_intrinsics_cv",
        "world_to_camera_cv",
        "camera_image_size",
        "view_valid",
    )
    missing = [name for name in names if not isinstance(sample.get(name), torch.Tensor)]
    if missing:
        if required:
            raise ValueError(
                f"Held-out sample {index} lacks calibrated geometry fields {missing}. "
                "Use the complete target_geometry_v1 sidecar."
            )
        return None

    masks = sample["target_masks"]
    mask_validity = sample["target_mask_valid"]
    mask_confidence = sample["target_mask_confidence"]
    intrinsics = sample["camera_intrinsics_cv"]
    world_to_camera = sample["world_to_camera_cv"]
    image_sizes = sample["camera_image_size"]
    view_validity = sample["view_valid"]
    if masks.ndim != 6 or masks.shape[0] != 1 or masks.shape[3] != 1:
        raise ValueError(
            f"Held-out sample {index} target_masks must be [1,V,T,1,H,W], "
            f"got {tuple(masks.shape)}."
        )
    views, timesteps = map(int, masks.shape[1:3])
    expected = {
        "target_mask_valid": (1, views, timesteps),
        "target_mask_confidence": (1, views, timesteps),
        "camera_intrinsics_cv": (1, views, timesteps, 3, 3),
        "world_to_camera_cv": (1, views, timesteps, 4, 4),
        "camera_image_size": (1, views, timesteps, 2),
        "view_valid": (1, views, timesteps),
    }
    actual = {
        "target_mask_valid": mask_validity,
        "target_mask_confidence": mask_confidence,
        "camera_intrinsics_cv": intrinsics,
        "world_to_camera_cv": world_to_camera,
        "camera_image_size": image_sizes,
        "view_valid": view_validity,
    }
    for name, shape in expected.items():
        if tuple(actual[name].shape) != shape:
            raise ValueError(
                f"Held-out sample {index} {name} must be {shape}, "
                f"got {tuple(actual[name].shape)}."
            )
    if views < 2:
        raise ValueError(
            f"Calibrated cross-view audit requires at least two cameras, got {views}."
        )

    mosaic_height, mosaic_width = mosaic_shape
    view_height, view_width = map(int, masks.shape[-2:])
    if (mosaic_height, mosaic_width) == (view_height, views * view_width):
        layout = "horizontal"
    elif (mosaic_height, mosaic_width) == (views * view_height, view_width):
        layout = "vertical"
    elif views == 3 and mosaic_height % 3 == 0 and mosaic_width % 2 == 0:
        layout = "robotwin"
    else:
        raise ValueError(
            f"Held-out sample {index} calibrated mosaic layout is ambiguous: "
            f"mosaic={mosaic_height}x{mosaic_width}, views={views}, "
            f"mask_tile={view_height}x{view_width}."
        )
    return {
        "target_masks": masks[0, :, -1].float().cpu(),
        "mask_validity": mask_validity[0, :, -1].bool().cpu(),
        "mask_confidence": mask_confidence[0, :, -1].float().cpu(),
        "intrinsics": intrinsics[0, :, -1].float().cpu(),
        "world_to_camera": world_to_camera[0, :, -1].float().cpu(),
        "image_sizes": image_sizes[0, :, -1].to(dtype=torch.int64).cpu(),
        "view_validity": view_validity[0, :, -1].bool().cpu(),
        "layout": layout,
    }


def _infer_kwargs(model, sample: dict[str, Any], *, mask_provider: str, steps: int, seed: int) -> dict[str, Any]:
    video = sample["video"][0]
    input_mask = sample.get("mask_video")
    if isinstance(input_mask, torch.Tensor):
        input_mask = input_mask[0, :, 0].unsqueeze(0)
        if mask_provider == "none":
            input_mask = torch.full_like(input_mask, -1.0)
    elif mask_provider == "dataset":
        raise ValueError("Dataset current-mask provider requested but sample has no mask_video.")
    kwargs: dict[str, Any] = {
        "input_image": video[:, 0].unsqueeze(0),
        "input_mask": input_mask,
        "proprio": (None if sample.get("proprio") is None else sample["proprio"][0, 0]),
        "num_inference_steps": steps,
        "seed": seed,
    }
    if str(getattr(model, "stack", "")) == "flux2" and sample.get("text_hidden_states") is not None:
        kwargs.update(
            prompt=None,
            context=sample["text_hidden_states"][0],
            context_mask=sample["text_attention_mask"][0],
        )
    elif sample.get("context") is not None:
        kwargs.update(prompt=None, context=sample["context"][0], context_mask=sample["context_mask"][0])
    else:
        kwargs["prompt"] = sample["prompt"][0]
    if bool(getattr(model, "cross_view_fusion_enabled", False)) and mask_provider == "dataset":
        required = (
            "target_masks",
            "camera_intrinsics_cv",
            "world_to_camera_cv",
            "camera_image_size",
            "view_valid",
        )
        missing = [name for name in required if not isinstance(sample.get(name), torch.Tensor)]
        if missing:
            raise ValueError(
                "Cross-view-fusion oracle evaluation requires current masks and "
                f"calibration; missing={missing}."
            )
        kwargs.update(
            initial_target_mask=sample["target_masks"],
            camera_intrinsics_cv=sample["camera_intrinsics_cv"],
            world_to_camera_cv=sample["world_to_camera_cv"],
            camera_image_size=sample["camera_image_size"],
            view_valid=sample["view_valid"],
        )
    return kwargs


def evaluate(args: argparse.Namespace) -> dict[str, Any]:


    from hydra.utils import instantiate
    from gae_wam.runtime import _mixed_precision_to_model_dtype
    from gae_wam.trainer import Wan22Trainer
    from gae_wam.utils.config_resolvers import register_default_resolvers
    from gae_wam.utils.multiview_edit_metrics import (
        calibrated_visual_hull_edit_metrics,
    )
    from gae_wam.utils.video_metrics import video_psnr, video_ssim

    register_default_resolvers()
    config_path = args.config.resolve()
    checkpoint_path = args.checkpoint.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    cfg = _load_resolved_config(config_path)
    cfg = _attach_evaluation_sidecars(
        cfg,
        mask_sidecar_dir=args.mask_sidecar_dir,
        geometry_sidecar_dir=args.geometry_sidecar_dir,
    )
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is false.")
    dtype = _mixed_precision_to_model_dtype(str(cfg.get("mixed_precision", "bf16")))
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    model = instantiate(cfg.model, model_dtype=dtype, device=device)
    if str(getattr(model, "stack", "")) != "flux2":
        raise ValueError(
            "This audit is for FLUX.2 ImageWAM/Mask-ImageWAM checkpoints; "
            f"resolved model stack is {getattr(model, 'stack', None)!r}."
        )
    model.load_checkpoint(str(checkpoint_path))
    model.eval()
    dataset = _build_heldout_dataset(
        cfg, config_path=config_path, dataset_stats=args.dataset_stats
    )
    if args.geometry_eligible_samples is not None:
        indices, candidates_screened = _select_geometry_eligible_indices(
            dataset,
            count=args.geometry_eligible_samples,
            seed=args.seed,
        )
        selection_strategy = "geometry_eligible_mask_visual_hull"
    else:
        assert args.num_samples is not None or args.indices is not None
        indices = _select_indices(
            len(dataset),
            indices=args.indices,
            count=(args.num_samples if args.num_samples is not None else 1),
            seed=args.seed,
        )
        candidates_screened = len(indices)
        selection_strategy = "explicit_indices" if args.indices else "uniform_random"
    visualization_dir = args.visualization_dir.resolve() if args.visualization_dir else None
    rows: list[dict[str, Any]] = []
    for row_number, dataset_index in enumerate(indices):
        raw_sample = dataset[dataset_index]
        sample = Wan22Trainer._to_batched_eval_sample(raw_sample)


        target_rgb = _required_future_rgb(sample, index=dataset_index)
        target_mask, target_mask_valid_pixels = _required_future_mask(
            sample, index=dataset_index
        )
        prediction = model.infer_video_flux2(
            **_infer_kwargs(
                model,
                sample,
                mask_provider=args.mask_provider,
                steps=args.num_inference_steps,
                seed=args.seed + row_number,
            )
        )
        predicted_rgb = (
            (prediction["image"].detach().float().cpu().clamp(-1.0, 1.0) + 1.0)
            * 0.5
        )
        predicted_video = predicted_rgb.unsqueeze(1)
        target_rgb = ((target_rgb.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5)
        if predicted_rgb.shape != target_rgb.shape:
            raise ValueError(
                f"Endpoint RGB shape mismatch at held-out index {dataset_index}: "
                f"pred={tuple(predicted_rgb.shape)} target={tuple(target_rgb.shape)}."
            )
        rgb_mae, rgb_rmse, foreground_pixels = _rgb_region_error(
            predicted_rgb,
            target_rgb,
            (target_mask & target_mask_valid_pixels).cpu(),
        )
        background_mae, background_rmse, background_pixels = _rgb_region_error(
            predicted_rgb,
            target_rgb,
            ((~target_mask) & target_mask_valid_pixels).cpu(),
        )
        row: dict[str, Any] = {
            "dataset_index": dataset_index,
            "rgb_psnr": video_psnr(predicted_video, target_rgb.unsqueeze(1)),
            "rgb_ssim": video_ssim(predicted_video, target_rgb.unsqueeze(1)),
            "target_mask_region_rgb_mae": rgb_mae,
            "target_mask_region_rgb_rmse": rgb_rmse,
            "target_mask_region_pixels": foreground_pixels,
            "background_rgb_mae": background_mae,
            "background_rgb_rmse": background_rmse,
            "background_pixels": background_pixels,
            "future_mask_valid_pixels": int(target_mask_valid_pixels.sum().item()),
            "future_mask_iou": None,
            "future_mask_dice": None,
            "future_mask_output_available": False,
        }
        predicted_mask: torch.Tensor | None = None
        if prediction.get("mask_image") is not None:
            mask_image = prediction["mask_image"].detach().float().cpu()
            if mask_image.shape != predicted_rgb.shape:
                raise ValueError(
                    f"Predicted mask endpoint shape mismatch at held-out index {dataset_index}: "
                    f"mask={tuple(mask_image.shape)} rgb={tuple(predicted_rgb.shape)}."
                )
            predicted_mask = mask_image[0].ge(0.0)
            iou, dice = _mask_overlap(
                predicted_mask,
                target_mask.cpu(),
                target_mask_valid_pixels.cpu(),
            )
            row.update(
                future_mask_iou=iou,
                future_mask_dice=dice,
                future_mask_output_available=True,
            )
        if args.calibrated_geometry != "off":
            geometry_inputs = _future_geometry_inputs(
                sample,
                index=dataset_index,
                mosaic_shape=tuple(predicted_rgb.shape[-2:]),
                required=args.calibrated_geometry == "required",
            )
            if geometry_inputs is not None:
                row.update(
                    calibrated_visual_hull_edit_metrics(
                        predicted_rgb,
                        target_rgb,
                        predicted_mask=predicted_mask,
                        **geometry_inputs,
                    )
                )
        if visualization_dir is not None and row_number < args.max_visualizations:
            source_rgb = ((sample["video"][0, :, 0].detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5)
            _save_visualization(
                visualization_dir / f"sample_{dataset_index:08d}.png",
                source=source_rgb,
                prediction=predicted_rgb,
                target=target_rgb,
                target_mask=target_mask.cpu(),
                predicted_mask=predicted_mask,
            )
            row["visualization"] = str((visualization_dir / f"sample_{dataset_index:08d}.png").resolve())
        rows.append(row)
    config_bytes = config_path.read_bytes()
    return {
        "schema_version": 2,
        "audit": "flux2_mask_imagewam_heldout_endpoint",
        "config": str(config_path),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "checkpoint": str(checkpoint_path),
        "device": device,
        "mask_provider": args.mask_provider,
        "calibrated_geometry": args.calibrated_geometry,
        "geometry_sidecar_override": (
            None
            if args.geometry_sidecar_dir is None
            else str(args.geometry_sidecar_dir.resolve())
        ),
        "mask_sidecar_override": (
            None
            if args.mask_sidecar_dir is None
            else str(args.mask_sidecar_dir.resolve())
        ),
        "cleared_distributed_environment_keys": sorted(
            getattr(args, "cleared_distributed_environment", {}).keys()
        ),
        "num_inference_steps": args.num_inference_steps,
        "selection_seed": args.seed,
        "selection_strategy": selection_strategy,
        "selection_candidates_screened": candidates_screened,
        "heldout_dataset_size": len(dataset),
        "heldout_indices": indices,
        "num_samples": len(rows),
        "metrics": {
            "rgb_psnr": _finite_mean(row["rgb_psnr"] for row in rows),
            "rgb_ssim": _finite_mean(row["rgb_ssim"] for row in rows),
            "target_mask_region_rgb_mae": _finite_mean(row["target_mask_region_rgb_mae"] for row in rows),
            "target_mask_region_rgb_rmse": _finite_mean(row["target_mask_region_rgb_rmse"] for row in rows),
            "background_rgb_mae": _finite_mean(row["background_rgb_mae"] for row in rows),
            "background_rgb_rmse": _finite_mean(row["background_rgb_rmse"] for row in rows),
            "future_mask_iou": _finite_mean(row["future_mask_iou"] for row in rows),
            "future_mask_dice": _finite_mean(row["future_mask_dice"] for row in rows),
            "future_mask_output_samples": sum(bool(row["future_mask_output_available"]) for row in rows),
            "target_mask_region_samples": sum(row["target_mask_region_rgb_mae"] is not None for row in rows),
            "background_samples": sum(row["background_rgb_mae"] is not None for row in rows),
            "geometry_teacher_valid_samples": sum(
                bool(row.get("geometry_teacher_valid", False)) for row in rows
            ),
            "geometry_teacher_valid_fraction": _finite_mean(
                float(bool(row.get("geometry_teacher_valid", False)))
                for row in rows
                if "geometry_teacher_valid" in row
            ),
            "geometry_teacher_points": _finite_mean(
                row.get("geometry_teacher_points") for row in rows
            ),
            **{
                name: _finite_mean(row.get(name) for row in rows)
                for name in _CALIBRATED_GEOMETRY_METRICS
            },
        },
        "samples": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Resolved run config.yaml.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Weights-only ImageWAM checkpoint.")
    parser.add_argument("--output", type=Path, required=True, help="JSON report path.")
    parser.add_argument("--dataset-stats", type=Path, help="Optional normalization stats JSON for held-out data.")
    parser.add_argument(
        "--mask-sidecar-dir",
        type=Path,
        help=(
            "Optional target-mask label sidecar override. This is attached to "
            "the held-out dataset for scoring and does not enable mask input."
        ),
    )
    parser.add_argument(
        "--geometry-sidecar-dir",
        type=Path,
        help=(
            "Optional calibrated geometry sidecar override for historical runs "
            "whose resolved training config predates geometry-aware auditing."
        ),
    )
    parser.add_argument("--device", help="Model device (default: cuda when available, otherwise cpu).")
    parser.add_argument("--num-inference-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42, help="Selection seed and base inference seed.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--indices", help="Comma-separated, fixed held-out dataset indices.")
    selection.add_argument("--num-samples", type=int)
    selection.add_argument(
        "--geometry-eligible-samples",
        type=int,
        help=(
            "Select this many deterministic held-out rows with a valid sparse "
            "mask visual hull. This is a mechanism subset, not a population sample."
        ),
    )
    parser.add_argument(
        "--mask-provider",
        choices=("none", "dataset"),
        default="dataset",
        help="Condition with the dataset current mask or an all-background current mask (`none`).",
    )
    parser.add_argument(
        "--calibrated-geometry",
        choices=("auto", "required", "off"),
        default="auto",
        help=(
            "Compute weak visual-hull consistency metrics when calibration is "
            "available, require it, or disable it."
        ),
    )
    parser.add_argument("--visualization-dir", type=Path, help="Optional directory for endpoint strips.")
    parser.add_argument("--max-visualizations", type=int, default=16)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.cleared_distributed_environment = _sanitize_single_process_environment()
    if (
        args.indices is None
        and args.num_samples is None
        and args.geometry_eligible_samples is None
    ):
        args.num_samples = 8
    if args.num_inference_steps < 1:
        raise ValueError("--num-inference-steps must be positive.")
    if args.max_visualizations < 0:
        raise ValueError("--max-visualizations must be non-negative.")
    if args.dataset_stats is not None and not args.dataset_stats.is_file():
        raise FileNotFoundError(f"Dataset stats does not exist: {args.dataset_stats}")
    if args.mask_sidecar_dir is not None:
        manifest = args.mask_sidecar_dir / "manifest.json"
        if not args.mask_sidecar_dir.is_dir() or not manifest.is_file():
            raise FileNotFoundError(
                "Mask sidecar override must contain manifest.json: "
                f"{args.mask_sidecar_dir}"
            )
    if args.geometry_sidecar_dir is not None:
        manifest = args.geometry_sidecar_dir / "manifest.json"
        if not args.geometry_sidecar_dir.is_dir() or not manifest.is_file():
            raise FileNotFoundError(
                "Geometry sidecar override must contain manifest.json: "
                f"{args.geometry_sidecar_dir}"
            )
    report = evaluate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), "metrics": report["metrics"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
