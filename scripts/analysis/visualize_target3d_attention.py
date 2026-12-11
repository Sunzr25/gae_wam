#!/usr/bin/env python3
"""Visualize spatial alignment and causal use of Target3D in ImageWAM."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import OmegaConf


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
for import_root in (SRC_ROOT, PROJECT_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from gae_wam.models.backbones.target_geometry import project_world_to_views


DEFAULT_CONFIG = Path(
    "/data/user/gae_wam/ImageWAM/runs/target3d/libero/"
    "target3d-v5-joint-libero-formal-s42-r1/config.yaml"
)
DEFAULT_CHECKPOINT = Path(
    "/data/user/gae_wam/ImageWAM/runs/target3d/libero/"
    "target3d-v5-joint-libero-formal-s42-r1/checkpoints/weights/step_030000.pt"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts/figures/target3d_v5_attention"


DEFAULT_INDICES = (0, 120_000, 80_000)
DEFAULT_LAYERS = (4, 9, 14)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--sample-indices", type=int, nargs="+", default=list(DEFAULT_INDICES)
    )
    parser.add_argument("--capture-layers", type=int, nargs="+", default=list(DEFAULT_LAYERS))
    parser.add_argument("--num-inference-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def _to_cpu_float(value: torch.Tensor) -> torch.Tensor:
    return value.detach().float().cpu()


def _scalar(value: Any, default: float = float("nan")) -> float:
    if value is None:
        return default
    if torch.is_tensor(value):
        if value.numel() == 0:
            return default
        return float(value.detach().float().mean().cpu())
    return float(value)


@dataclass
class ActionAttentionRecord:
    step: int
    layer: int
    block_type: str
    spatial_map: torch.Tensor
    condition_mass: float


class ActionPrefixAttentionCapture:
    """Capture Action Expert attention to the original RGB prefix."""

    def __init__(self, layers: Iterable[int]) -> None:
        self.layers = {int(layer) for layer in layers}
        self.step = -1
        self.condition_slice = (0, 0)
        self.condition_grid = (0, 0)
        self.metadata: dict[str, Any] = {}
        self.records: list[ActionAttentionRecord] = []

    def reset(self) -> None:
        self.step = -1
        self.records.clear()

    def configure(
        self,
        *,
        condition_slice: slice | tuple[int, int] | list[int],
        condition_grid: tuple[int, int],
        prefix_len: int,
        action_len: int,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        del prefix_len, action_len
        if isinstance(condition_slice, slice):
            start = 0 if condition_slice.start is None else int(condition_slice.start)
            stop = int(condition_slice.stop)
        else:
            start, stop = (int(value) for value in condition_slice)
        self.condition_slice = (start, stop)
        self.condition_grid = tuple(int(value) for value in condition_grid)
        self.metadata = dict(metadata or {})

    def start_step(self, step_idx: int) -> None:
        self.step = int(step_idx)

    def should_capture(self, layer_idx: int | None) -> bool:
        return layer_idx is not None and int(layer_idx) in self.layers

    def update(self, attn_probs: torch.Tensor, **metadata: Any) -> None:
        layer = int(metadata["layer_idx"])
        start, stop = self.condition_slice
        probs = _to_cpu_float(attn_probs)
        if probs.ndim != 4 or stop > probs.shape[-1]:
            raise ValueError(
                "Captured Action attention must be [B,H,Q,K] and cover the configured condition slice."
            )
        condition = probs[..., start:stop]
        expected = int(np.prod(self.condition_grid))
        if condition.shape[-1] != expected:
            raise ValueError(
                f"Condition tokens {condition.shape[-1]} do not match grid {self.condition_grid}."
            )
        spatial_map = condition.mean(dim=(0, 1, 2)).reshape(self.condition_grid)
        condition_mass = float(condition.sum(dim=-1).mean())
        self.records.append(
            ActionAttentionRecord(
                step=self.step,
                layer=layer,
                block_type=str(metadata.get("block_type", "flux2")),
                spatial_map=spatial_map,
                condition_mass=condition_mass,
            )
        )


@dataclass
class TargetAttentionRecord:
    step: int
    layer: int
    block_type: str
    probability: torch.Tensor
    effective_weight: torch.Tensor
    current_len: int
    future_len: int
    gate: float
    reliability_gain: float
    injected_to_edit_rms: float


class TargetResidualAttentionCapture:
    """Capture the separate Action->Target3D residual attention branch."""

    def __init__(self, layers: Iterable[int]) -> None:
        self.layers = {int(layer) for layer in layers}
        self.step = -1
        self.records: list[TargetAttentionRecord] = []

    def reset(self) -> None:
        self.step = -1
        self.records.clear()

    def start_step(self, step_idx: int) -> None:
        self.step = int(step_idx)

    def should_capture(self, layer_idx: int | None) -> bool:
        return layer_idx is not None and int(layer_idx) in self.layers

    def update(self, attn_probs: torch.Tensor, **metadata: Any) -> None:
        probs = _to_cpu_float(attn_probs)
        if probs.ndim != 4:
            raise ValueError("Captured Target3D attention must be [B,H,Q,N].")
        probability = probs.mean(dim=(0, 1, 2))
        confidence = _to_cpu_float(metadata["confidence"]).mean(dim=0)
        valid = _to_cpu_float(metadata["valid"]).mean(dim=0) > 0.5
        probability = probability * valid.float()
        probability = probability / probability.sum().clamp_min(1e-12)
        effective = probability * confidence * valid.float()
        effective = effective / effective.sum().clamp_min(1e-12)
        self.records.append(
            TargetAttentionRecord(
                step=self.step,
                layer=int(metadata["layer_idx"]),
                block_type=str(metadata.get("block_type", "flux2")),
                probability=probability,
                effective_weight=effective,
                current_len=int(metadata["current_len"]),
                future_len=int(metadata["future_len"]),
                gate=_scalar(metadata.get("effective_gate")),
                reliability_gain=_scalar(metadata.get("reliability_gain")),
                injected_to_edit_rms=_scalar(metadata.get("injected_to_edit_rms")),
            )
        )


def _dataset_config(cfg: Any) -> Any:
    data_cfg = OmegaConf.create(OmegaConf.to_container(cfg.data.train, resolve=True))
    data_cfg.video_augmentation = None
    if "condition_frame_augmentation" in data_cfg:
        data_cfg.condition_frame_augmentation = None
    return data_cfg


def _sample_inputs(sample: dict[str, Any]) -> tuple[dict[str, torch.Tensor], int]:
    inputs = {
        "input_image": sample["video"][:, 0].unsqueeze(0).contiguous(),
        "proprio": sample["proprio"][0].contiguous(),
        "context": sample["text_hidden_states"].contiguous(),
        "context_mask": sample["text_attention_mask"].contiguous(),
        "camera_intrinsics_cv": sample["camera_intrinsics_cv"][:, 0].contiguous(),
        "world_to_camera_cv": sample["world_to_camera_cv"][:, 0].contiguous(),
        "view_valid": sample["view_valid"][:, 0].contiguous(),
        "camera_image_size": sample["camera_image_size"].contiguous(),
        "agent_position_world": sample["agent_position_world"].contiguous(),
    }
    return inputs, int(sample["action"].shape[0])


def _infer(
    model: torch.nn.Module,
    inputs: dict[str, torch.Tensor],
    *,
    action_horizon: int,
    num_inference_steps: int,
    seed: int,
    return_target_state: bool,
) -> dict[str, Any]:
    return model.infer_action_flux2(
        prompt=None,
        input_image=inputs["input_image"],
        action_horizon=action_horizon,
        proprio=inputs["proprio"],
        context=inputs["context"],
        context_mask=inputs["context_mask"],
        num_inference_steps=num_inference_steps,
        seed=seed,
        rand_device="cpu",
        camera_intrinsics_cv=inputs["camera_intrinsics_cv"],
        world_to_camera_cv=inputs["world_to_camera_cv"],
        view_valid=inputs["view_valid"],
        camera_image_size=inputs["camera_image_size"],
        agent_position_world=inputs["agent_position_world"],
        previous_target_state=None,
        return_target_state=return_target_state,
    )


def _rgb_numpy(video_frame: torch.Tensor) -> np.ndarray:
    image = _to_cpu_float(video_frame)
    if float(image.min()) < 0.0:
        image = (image + 1.0) * 0.5
    return image.clamp(0, 1).permute(1, 2, 0).numpy()


def _split_views(image: np.ndarray, views: int) -> list[np.ndarray]:
    if image.shape[1] % views != 0:
        raise ValueError(f"Image width {image.shape[1]} is not divisible by {views} views.")
    return list(np.split(image, views, axis=1))


def _normalize_map(value: np.ndarray) -> np.ndarray:
    value = np.nan_to_num(value.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    total = float(value.sum())
    return value / total if total > 0 else np.zeros_like(value)


def _mean_action_map(records: list[ActionAttentionRecord]) -> tuple[np.ndarray, float]:
    if not records:
        raise ValueError("No Action attention records were captured.")
    maps = np.stack([record.spatial_map.numpy() for record in records])
    return maps.mean(axis=0), float(np.mean([record.condition_mass for record in records]))


def _mean_target_weights(
    records: list[TargetAttentionRecord],
) -> tuple[np.ndarray, np.ndarray, int, int]:
    if not records:
        raise ValueError("No Target3D residual attention records were captured.")
    current_len = records[0].current_len
    future_len = records[0].future_len
    if any(
        record.current_len != current_len or record.future_len != future_len
        for record in records
    ):
        raise ValueError("Target token boundaries changed within one inference call.")
    effective = np.stack([record.effective_weight.numpy() for record in records]).mean(axis=0)
    probability = np.stack([record.probability.numpy() for record in records]).mean(axis=0)
    return effective, probability, current_len, future_len


def _resize_map(value: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    tensor = torch.from_numpy(value).float()[None, None]
    return (
        F.interpolate(tensor, size=size_hw, mode="bilinear", align_corners=False)[0, 0]
        .numpy()
    )


def _mass_inside_mask(attention: np.ndarray, mask: np.ndarray) -> float:


    weights = _resize_map(
        np.clip(attention.astype(np.float32), 0.0, None), mask.shape
    ).astype(np.float64)
    return float(
        (weights * mask.astype(np.float64)).sum()
        / max(float(weights.sum()), 1e-12)
    )


def _reference_mask_support(
    grid: torch.Tensor,
    visible: torch.Tensor,
    masks: torch.Tensor,
    mask_valid: torch.Tensor,
) -> float:
    grid_cpu = _to_cpu_float(grid)
    visible_cpu = visible.detach().bool().cpu()
    masks_cpu = _to_cpu_float(masks)
    valid_cpu = mask_valid.detach().bool().cpu()
    if grid_cpu.ndim != 4:
        raise ValueError("Reference grid must be [B,C,N,2].")
    batch, views, tokens, _ = grid_cpu.shape
    sampled = F.grid_sample(
        masks_cpu.reshape(batch * views, 1, *masks_cpu.shape[-2:]),
        grid_cpu.reshape(batch * views, tokens, 1, 2),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).reshape(batch, views, tokens)
    eligible = visible_cpu & valid_cpu[:, :, None]
    if not bool(eligible.any()):
        return float("nan")
    return float((sampled > 0.5).float()[eligible].mean())


def _grid_visible(grid: torch.Tensor, depth: torch.Tensor, view_valid: torch.Tensor) -> torch.Tensor:
    return (
        (depth > 1e-6)
        & (grid[..., 0].abs() <= 1.0)
        & (grid[..., 1].abs() <= 1.0)
        & view_valid[:, :, None].bool()
    )


def _short_instruction(value: str, limit: int = 74) -> str:
    value = value.replace("A video recorded from a robot's point of view executing the following instruction: ", "")
    return value if len(value) <= limit else value[: limit - 1] + "…"


def _percent(value: float) -> str:
    return "n/a" if not np.isfinite(value) else f"{value:.0%}"


def _per_sample_payload(
    *,
    sample_index: int,
    sample: dict[str, Any],
    target_state: Any,
    routed_action: torch.Tensor,
    off_action: torch.Tensor,
    routed_action_records: list[ActionAttentionRecord],
    off_action_records: list[ActionAttentionRecord],
    target_records: list[TargetAttentionRecord],
) -> dict[str, Any]:
    views = int(sample["target_masks"].shape[1])
    current_image = _rgb_numpy(sample["video"][:, 0])
    future_image = _rgb_numpy(sample["video"][:, 1])
    current_views = _split_views(current_image, views)
    future_views = _split_views(future_image, views)
    current_masks = _to_cpu_float(sample["target_masks"][0, :, 0])
    future_masks = _to_cpu_float(sample["target_masks"][1, :, 0])
    current_mask_valid = sample["target_mask_valid"][0].detach().bool().cpu()
    future_mask_valid = sample["target_mask_valid"][1].detach().bool().cpu()

    auxiliary = target_state.auxiliary
    target_heatmaps = _to_cpu_float(auxiliary["attention_probabilities"])[0].numpy()
    current_grid = _to_cpu_float(auxiliary["projected_grid"])
    current_visible = auxiliary["projected_visible"].detach().bool().cpu()

    future_reference = target_state.future_reference
    if future_reference is None:
        raise RuntimeError("V5 joint Target3D did not return future references.")
    future_intrinsics = sample["camera_intrinsics_cv"][:, 1].unsqueeze(0).to(
        device=future_reference.device, dtype=torch.float32
    )
    future_extrinsics = sample["world_to_camera_cv"][:, 1].unsqueeze(0).to(
        device=future_reference.device, dtype=torch.float32
    )
    sample_image_sizes = sample["camera_image_size"]
    if sample_image_sizes.ndim == 3:

        sample_image_sizes = sample_image_sizes[:, 1]
    image_sizes = sample_image_sizes.unsqueeze(0).to(
        device=future_reference.device, dtype=torch.float32
    )
    _, future_grid_device, future_depth = project_world_to_views(
        future_reference.float(), future_intrinsics, future_extrinsics, image_sizes
    )
    future_valid_views = sample["view_valid"][:, 1].unsqueeze(0).to(
        device=future_reference.device
    )
    future_visible_device = _grid_visible(
        future_grid_device, future_depth, future_valid_views
    )
    future_grid = _to_cpu_float(future_grid_device)
    future_visible = future_visible_device.detach().bool().cpu()

    routed_map, routed_condition_mass = _mean_action_map(routed_action_records)
    off_map, off_condition_mass = _mean_action_map(off_action_records)
    effective_weight, probability, current_len, future_len = _mean_target_weights(target_records)
    current_weights = effective_weight[:current_len]
    future_weights = effective_weight[current_len : current_len + future_len]

    combined_current_mask = np.concatenate(
        [current_masks[view].numpy() for view in range(views)], axis=1
    )
    target_mass = []
    target_area = []
    for view in range(views):
        if bool(current_mask_valid[view]):
            target_mass.append(
                _mass_inside_mask(target_heatmaps[view], current_masks[view].numpy())
            )
            target_area.append(float(current_masks[view].float().mean()))

    delta = routed_action.detach().float().cpu() - off_action.detach().float().cpu()
    absolute_l2 = float(delta.norm())
    relative_l2 = absolute_l2 / max(float(off_action.detach().float().cpu().norm()), 1e-12)
    target_attention_in_mask = (
        float(np.mean(target_mass)) if target_mass else float("nan")
    )
    mask_area_fraction = (
        float(np.mean(target_area)) if target_area else float("nan")
    )
    action_attention_in_mask_off = _mass_inside_mask(off_map, combined_current_mask)
    action_attention_in_mask_routed = _mass_inside_mask(
        routed_map, combined_current_mask
    )
    metrics = {
        "target_attention_in_mask": target_attention_in_mask,
        "mask_area_fraction": mask_area_fraction,
        "target_attention_enrichment": target_attention_in_mask
        / max(mask_area_fraction, 1e-12),
        "action_attention_in_mask_off": action_attention_in_mask_off,
        "action_attention_in_mask_routed": action_attention_in_mask_routed,
        "action_attention_enrichment_off": action_attention_in_mask_off
        / max(mask_area_fraction, 1e-12),
        "action_attention_enrichment_routed": action_attention_in_mask_routed
        / max(mask_area_fraction, 1e-12),
        "current_reference_mask_support": _reference_mask_support(
            current_grid,
            current_visible,
            current_masks.unsqueeze(0).unsqueeze(2),
            current_mask_valid.unsqueeze(0),
        ),
        "future_reference_mask_support": _reference_mask_support(
            future_grid,
            future_visible,
            future_masks.unsqueeze(0).unsqueeze(2),
            future_mask_valid.unsqueeze(0),
        ),
        "action_delta_absolute_l2": absolute_l2,
        "action_delta_relative_l2": relative_l2,
        "action_condition_mass_off": off_condition_mass,
        "action_condition_mass_routed": routed_condition_mass,
        "target_gate_mean": float(np.mean([record.gate for record in target_records])),
        "target_reliability_gain_mean": float(
            np.nanmean([record.reliability_gain for record in target_records])
        ),
        "target_injected_to_edit_rms_mean": float(
            np.mean([record.injected_to_edit_rms for record in target_records])
        ),
        "current_target_attention_mass": float(probability[:current_len].sum()),
        "future_target_attention_mass": float(
            probability[current_len : current_len + future_len].sum()
        ),
    }
    return {
        "sample_index": int(sample_index),
        "instruction": str(sample.get("instruction", sample.get("prompt", ""))),
        "views": views,
        "current_image": current_image,
        "future_image": future_image,
        "current_views": current_views,
        "future_views": future_views,
        "current_masks": current_masks.numpy(),
        "future_masks": future_masks.numpy(),
        "current_mask_valid": current_mask_valid.numpy(),
        "future_mask_valid": future_mask_valid.numpy(),
        "target_heatmaps": target_heatmaps,
        "current_grid": current_grid[0].numpy(),
        "current_visible": current_visible[0].numpy(),
        "future_grid": future_grid[0].numpy(),
        "future_visible": future_visible[0].numpy(),
        "current_weights": current_weights,
        "future_weights": future_weights,
        "action_map_routed": routed_map,
        "action_map_off": off_map,
        "target_records": target_records,
        "metrics": metrics,
    }


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.0,
            "figure.titlesize": 15.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.facecolor": "white",
        }
    )


def _draw_mask(ax: plt.Axes, mask: np.ndarray, valid: bool) -> None:
    if valid and np.nanmax(mask) > 0.5:
        ax.contour(
            mask,
            levels=[0.5],
            colors=["#42f5ad"],
            linewidths=1.4,
            alpha=0.95,
        )


def _draw_references(
    ax: plt.Axes,
    grid: np.ndarray,
    visible: np.ndarray,
    weights: np.ndarray,
    *,
    width: int,
    height: int,
    marker: str,
    label: str,
) -> None:
    count = min(grid.shape[0], weights.shape[0])
    if count == 0:
        return
    valid = visible[:count].astype(bool)
    if not valid.any():
        return
    xy = grid[:count]
    x = (xy[:, 0] + 1.0) * 0.5 * (width - 1)
    y = (xy[:, 1] + 1.0) * 0.5 * (height - 1)
    point_weights = np.clip(weights[:count], 0.0, None)
    scale = point_weights / max(float(point_weights.max()), 1e-12)
    ax.scatter(
        x[valid],
        y[valid],
        c=point_weights[valid],
        cmap="turbo",
        norm=Normalize(vmin=0.0, vmax=max(float(point_weights.max()), 1e-12)),
        s=30.0 + 110.0 * scale[valid],
        marker=marker,
        edgecolors="white",
        linewidths=0.8,
        alpha=0.95,
        label=label,
        zorder=5,
    )


def _save_figure(fig: plt.Figure, stem: Path, dpi: int) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def _plot_spatial(payloads: list[dict[str, Any]], output: Path, dpi: int) -> None:
    views = payloads[0]["views"]
    columns = views * 2
    fig, axes = plt.subplots(
        len(payloads), columns, figsize=(3.05 * columns, 2.75 * len(payloads)), squeeze=False
    )
    for row, payload in enumerate(payloads):
        for view in range(views):
            ax = axes[row, view]
            image = payload["current_views"][view]
            height, width = image.shape[:2]
            ax.imshow(image)
            heat = payload["target_heatmaps"][view]
            ax.imshow(
                heat,
                cmap="magma",
                alpha=0.42,
                extent=(-0.5, width - 0.5, height - 0.5, -0.5),
                interpolation="bilinear",
            )
            _draw_mask(
                ax,
                payload["current_masks"][view],
                bool(payload["current_mask_valid"][view]),
            )
            _draw_references(
                ax,
                payload["current_grid"][view],
                payload["current_visible"][view],
                payload["current_weights"],
                width=width,
                height=height,
                marker="o",
                label="Current3D",
            )
            current_title = f"Current RGB · camera {view + 1}"
            if view == 0:
                metrics = payload["metrics"]
                current_title += (
                    f"\nsample {payload['sample_index']} · route {_percent(metrics['target_reliability_gain_mean'])} · "
                    f"support {_percent(metrics['current_reference_mask_support'])}/"
                    f"{_percent(metrics['future_reference_mask_support'])}"
                )
            ax.set_title(current_title)
            ax.set_xlim(-0.5, width - 0.5)
            ax.set_ylim(height - 0.5, -0.5)
            ax.set_axis_off()

        for view in range(views):
            ax = axes[row, views + view]
            image = payload["future_views"][view]
            height, width = image.shape[:2]
            ax.imshow(image)
            _draw_mask(
                ax,
                payload["future_masks"][view],
                bool(payload["future_mask_valid"][view]),
            )
            _draw_references(
                ax,
                payload["future_grid"][view],
                payload["future_visible"][view],
                payload["future_weights"],
                width=width,
                height=height,
                marker="^",
                label="Future3D",
            )
            ax.set_title(f"Held-out future RGB · camera {view + 1}")
            ax.set_xlim(-0.5, width - 0.5)
            ax.set_ylim(height - 0.5, -0.5)
            ax.set_axis_off()

    fig.suptitle(
        "Target3D spatial alignment: learned heatmap + attention-weighted deformable references",
        y=1.005,
        fontweight="bold",
    )
    fig.text(
        0.5,
        -0.005,
        "Green contour = offline mask used only for evaluation. Future RGB/camera pose are held-out overlays, not inference inputs.",
        ha="center",
        fontsize=8.5,
        color="#52606d",
    )
    fig.tight_layout(rect=(0.0, 0.035, 1.0, 0.97))
    _save_figure(fig, output / "01_target3d_spatial_alignment", dpi)


def _overlay_action_map(
    ax: plt.Axes,
    image: np.ndarray,
    attention: np.ndarray,
    mask: np.ndarray,
    *,
    title: str,
    cmap: str = "magma",
) -> None:
    height, width = image.shape[:2]
    ax.imshow(image)
    normalized = _normalize_map(attention)
    ax.imshow(
        normalized,
        cmap=cmap,
        alpha=0.56,
        extent=(-0.5, width - 0.5, height - 0.5, -0.5),
        interpolation="bilinear",
    )
    _draw_mask(ax, mask, True)
    ax.set_title(title)
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5)
    ax.set_axis_off()


def _plot_action_shift(payloads: list[dict[str, Any]], output: Path, dpi: int) -> None:
    fig, axes = plt.subplots(
        len(payloads), 4, figsize=(14.5, 2.55 * len(payloads)), squeeze=False
    )
    for row, payload in enumerate(payloads):
        image = payload["current_image"]
        mask = np.concatenate(list(payload["current_masks"]), axis=1)
        axes[row, 0].imshow(image)
        _draw_mask(axes[row, 0], mask, True)
        axes[row, 0].set_title(
            "Current multi-view RGB\n"
            f"sample {payload['sample_index']} · route "
            f"{_percent(payload['metrics']['target_reliability_gain_mean'])} · "
            f"localization {payload['metrics']['target_attention_enrichment']:.1f}×"
        )
        axes[row, 0].set_xlim(-0.5, image.shape[1] - 0.5)
        axes[row, 0].set_ylim(image.shape[0] - 0.5, -0.5)
        axes[row, 0].set_axis_off()

        off_map = payload["action_map_off"]
        routed_map = payload["action_map_routed"]
        off_inside = payload["metrics"]["action_attention_in_mask_off"]
        routed_inside = payload["metrics"]["action_attention_in_mask_routed"]
        _overlay_action_map(
            axes[row, 1],
            image,
            off_map,
            mask,
            title=f"Target3D off · in-mask {off_inside:.1%}",
        )
        _overlay_action_map(
            axes[row, 2],
            image,
            routed_map,
            mask,
            title=f"Target3D routed · in-mask {routed_inside:.1%}",
        )

        off_norm = _normalize_map(off_map)
        routed_norm = _normalize_map(routed_map)
        difference = routed_norm - off_norm
        vmax = max(float(np.abs(difference).max()), 1e-12)
        height, width = image.shape[:2]
        axes[row, 3].imshow(image, alpha=0.38)
        axes[row, 3].imshow(
            difference,
            cmap="coolwarm",
            norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax),
            alpha=0.78,
            extent=(-0.5, width - 0.5, height - 0.5, -0.5),
            interpolation="bilinear",
        )
        _draw_mask(axes[row, 3], mask, True)
        delta = payload["metrics"]["action_delta_relative_l2"]
        axes[row, 3].set_title(f"Routed − off spatial attention · action Δ {delta:.1%}")
        axes[row, 3].set_xlim(-0.5, width - 0.5)
        axes[row, 3].set_ylim(height - 0.5, -0.5)
        axes[row, 3].set_axis_off()
    fig.suptitle(
        "How Target3D changes the Action Expert's attention to the RGB prefix",
        y=1.005,
        fontweight="bold",
    )
    fig.text(
        0.5,
        -0.005,
        "Real softmax probabilities averaged over selected layers, denoising steps, heads, and action queries; same observation and noise.",
        ha="center",
        fontsize=8.5,
        color="#52606d",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.97))
    _save_figure(fig, output / "02_action_attention_shift", dpi)


def _record_grid(
    payloads: list[dict[str, Any]],
    layers: list[int],
    steps: list[int],
    field: str,
) -> np.ndarray:
    bucket: dict[tuple[int, int], list[float]] = {
        (layer, step): [] for layer in layers for step in steps
    }
    for payload in payloads:
        for record in payload["target_records"]:
            if field == "current_mass":
                value = float(record.probability[: record.current_len].sum())
            elif field == "future_mass":
                start = record.current_len
                value = float(record.probability[start : start + record.future_len].sum())
            else:
                value = float(getattr(record, field))
            bucket[(record.layer, record.step)].append(value)
    return np.asarray(
        [
            [
                float(np.mean(bucket[(layer, step)]))
                if bucket[(layer, step)]
                else float("nan")
                for step in steps
            ]
            for layer in layers
        ],
        dtype=np.float64,
    )


def _annotated_heatmap(
    ax: plt.Axes,
    data: np.ndarray,
    *,
    layers: list[int],
    steps: list[int],
    title: str,
    fmt: str,
    cmap: str,
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    image = ax.imshow(data, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(steps)), [str(step) for step in steps])
    ax.set_yticks(range(len(layers)), [str(layer) for layer in layers])
    ax.set_xlabel("Action denoising step")
    ax.set_ylabel("MoT layer")
    ax.set_title(title)
    for row in range(data.shape[0]):
        for col in range(data.shape[1]):
            if np.isfinite(data[row, col]):
                ax.text(
                    col,
                    row,
                    format(float(data[row, col]), fmt),
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if data[row, col] > np.nanmean(data) else "#18212b",
                )
    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)


def _plot_diagnostics(
    payloads: list[dict[str, Any]],
    layers: list[int],
    steps: list[int],
    output: Path,
    dpi: int,
) -> None:
    current_mass = _record_grid(payloads, layers, steps, "current_mass")
    future_mass = _record_grid(payloads, layers, steps, "future_mass")
    injection = 100.0 * _record_grid(payloads, layers, steps, "injected_to_edit_rms")
    fig, axes = plt.subplots(2, 3, figsize=(15.3, 8.2))
    _annotated_heatmap(
        axes[0, 0],
        current_mass,
        layers=layers,
        steps=steps,
        title="Pre-gate attention mass on Current3D tokens",
        fmt=".2f",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
    )
    _annotated_heatmap(
        axes[0, 1],
        future_mass,
        layers=layers,
        steps=steps,
        title="Pre-gate attention mass on Future3D tokens",
        fmt=".2f",
        cmap="Purples",
        vmin=0.0,
        vmax=1.0,
    )
    _annotated_heatmap(
        axes[0, 2],
        injection,
        layers=layers,
        steps=steps,
        title="Effective Target3D residual / edit RMS (%)",
        fmt=".2f",
        cmap="YlOrRd",
        vmin=0.0,
    )

    labels = [str(payload["sample_index"]) for payload in payloads]
    x = np.arange(len(payloads))
    width = 0.23
    mask_area = [payload["metrics"]["mask_area_fraction"] for payload in payloads]
    target_inside = [payload["metrics"]["target_attention_in_mask"] for payload in payloads]
    off_inside = [payload["metrics"]["action_attention_in_mask_off"] for payload in payloads]
    routed_inside = [payload["metrics"]["action_attention_in_mask_routed"] for payload in payloads]
    axes[1, 0].bar(x - 1.5 * width, mask_area, width, label="mask area", color="#aab7c4")
    axes[1, 0].bar(x - 0.5 * width, target_inside, width, label="Target heatmap", color="#e85d75")
    axes[1, 0].bar(x + 0.5 * width, off_inside, width, label="Action off", color="#667eea")
    axes[1, 0].bar(x + 1.5 * width, routed_inside, width, label="Action routed", color="#28a745")
    axes[1, 0].set_xticks(x, labels)
    axes[1, 0].set_ylim(0, 1.0)
    axes[1, 0].set_ylabel("Attention mass / image area")
    axes[1, 0].set_xlabel("Fixed dataset sample")
    axes[1, 0].set_title("Target localization against offline masks")
    axes[1, 0].legend(frameon=False, fontsize=7.5, ncol=2)
    axes[1, 0].grid(axis="y", alpha=0.18)

    current_support = [
        payload["metrics"]["current_reference_mask_support"] for payload in payloads
    ]
    future_support = [
        payload["metrics"]["future_reference_mask_support"] for payload in payloads
    ]
    axes[1, 1].bar(x - 0.18, current_support, 0.36, label="Current3D", color="#1f9e89")
    axes[1, 1].bar(x + 0.18, future_support, 0.36, label="Future3D", color="#7b2cbf")
    axes[1, 1].set_xticks(x, labels)
    axes[1, 1].set_ylim(0, 1.0)
    axes[1, 1].set_ylabel("Visible references inside mask")
    axes[1, 1].set_xlabel("Fixed dataset sample")
    axes[1, 1].set_title("Deformable-reference mask support")
    axes[1, 1].legend(frameon=False)
    axes[1, 1].grid(axis="y", alpha=0.18)

    action_delta = [100.0 * payload["metrics"]["action_delta_relative_l2"] for payload in payloads]
    injection_mean = [
        100.0 * payload["metrics"]["target_injected_to_edit_rms_mean"] for payload in payloads
    ]
    ax_delta = axes[1, 2]
    ax_delta.bar(x - 0.18, action_delta, 0.36, label="Action Δ L2", color="#f59e0b")
    ax_delta.bar(x + 0.18, injection_mean, 0.36, label="Residual RMS", color="#dc2626")
    ax_delta.set_xticks(x, labels)
    ax_delta.set_ylabel("Relative magnitude (%)")
    ax_delta.set_xlabel("Fixed dataset sample")
    ax_delta.set_title("Same-noise causal effect and actual injection")
    ax_delta.legend(frameon=False)
    ax_delta.grid(axis="y", alpha=0.18)

    fig.suptitle(
        "Target3D utilization diagnostics — attention, amplitude, and counterfactual effect",
        y=1.01,
        fontweight="bold",
    )
    fig.tight_layout()
    _save_figure(fig, output / "03_target3d_utilization_diagnostics", dpi)


def _jsonable_payload(payload: dict[str, Any]) -> dict[str, Any]:
    records = []
    for record in payload["target_records"]:
        records.append(
            {
                "step": record.step,
                "layer": record.layer,
                "block_type": record.block_type,
                "current_len": record.current_len,
                "future_len": record.future_len,
                "current_attention_mass": float(record.probability[: record.current_len].sum()),
                "future_attention_mass": float(
                    record.probability[
                        record.current_len : record.current_len + record.future_len
                    ].sum()
                ),
                "gate": record.gate,
                "reliability_gain": record.reliability_gain,
                "injected_to_edit_rms": record.injected_to_edit_rms,
            }
        )
    return {
        "sample_index": payload["sample_index"],
        "instruction": payload["instruction"],
        "metrics": payload["metrics"],
        "target_attention_records": records,
    }


def _write_readme(
    output: Path,
    *,
    args: argparse.Namespace,
    payloads: list[dict[str, Any]],
) -> None:
    mean_metric = {
        key: float(np.nanmean([payload["metrics"][key] for payload in payloads]))
        for key in payloads[0]["metrics"]
    }
    readme = f"""# Target3D-v5 attention and utilization visualization

This directory contains a fixed-sample mechanism visualization for the V5
joint Target3D checkpoint. It is intended as diagnostic evidence, not as a
replacement for paired rollout success rates.

## Runtime / evaluation boundary

- Model inference inputs: RGB, cached language context, proprioception, current
  camera intrinsics/extrinsics, and agent position.
- No SAM mask, segmentation, or depth is passed to inference.
- Green mask contours are offline labels used only after inference to measure
  localization.
- Held-out future RGB and future camera calibration are used only to project and
  display predicted Future3D references in Figure 1.
- Routed and Target3D-off actions use exactly the same observation and random
  seed (`{args.seed}`).

## Fixed protocol

- checkpoint: `{args.checkpoint.resolve()}`
- config: `{args.config.resolve()}`
- sample indices: `{list(args.sample_indices)}`
- Action denoising steps: `{args.num_inference_steps}`
- captured MoT layers: `{list(args.capture_layers)}`

## Figures

- `01_target3d_spatial_alignment.{{png,pdf,svg}}`: current target heatmap,
  Current3D/Future3D reference projections, and offline mask contours.
- `02_action_attention_shift.{{png,pdf,svg}}`: real Action Expert softmax
  attention to RGB with Target3D off vs routed, plus their signed difference.
- `03_target3d_utilization_diagnostics.{{png,pdf,svg}}`: Current/Future target
  attention mass, effective Target3D residual amplitude, localization, and the
  same-noise action counterfactual.

## Mean over the displayed fixed samples

- Target heatmap mass inside target mask: `{mean_metric['target_attention_in_mask']:.4f}`
- Target mask area fraction: `{mean_metric['mask_area_fraction']:.4f}`
- Target-attention localization enrichment over image area:
  `{mean_metric['target_attention_enrichment']:.2f}×`
- Action-to-RGB in-mask mass, off → routed:
  `{mean_metric['action_attention_in_mask_off']:.4f} → {mean_metric['action_attention_in_mask_routed']:.4f}`
- Current/Future visible-reference mask support:
  `{mean_metric['current_reference_mask_support']:.4f} / {mean_metric['future_reference_mask_support']:.4f}`
- Effective Target3D residual / edit-attention RMS:
  `{mean_metric['target_injected_to_edit_rms_mean']:.4f}`
- Same-noise routed-vs-off relative action L2:
  `{mean_metric['action_delta_relative_l2']:.4f}`

Attention is descriptive rather than sufficient proof of causal usefulness.
The same-noise action delta establishes that Target3D changes the policy; the
existing correct-vs-shuffled action-loss gap and paired closed-loop evaluation
are needed to establish whether that change is useful.

## Reproduce

```bash
cd {PROJECT_ROOT}
/data/user/mask3dimagewam/.target3d_venv/bin/python \\
  scripts/analysis/visualize_target3d_attention.py
```
"""
    (output / "README.md").write_text(readme, encoding="utf-8")


def main() -> int:
    args = _parser().parse_args()
    if args.num_inference_steps <= 0:
        raise ValueError("--num-inference-steps must be positive.")
    if not args.sample_indices or len(set(args.sample_indices)) != len(args.sample_indices):
        raise ValueError("--sample-indices must be non-empty and unique.")
    if not args.capture_layers or len(set(args.capture_layers)) != len(args.capture_layers):
        raise ValueError("--capture-layers must be non-empty and unique.")
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the V5 4B visualization.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _style()

    cfg = OmegaConf.load(args.config.expanduser().resolve())
    cfg.model.load_text_encoder = False
    dataset = instantiate(_dataset_config(cfg))
    if any(index < 0 or index >= len(dataset) for index in args.sample_indices):
        raise IndexError(f"Sample indices must lie in [0,{len(dataset)}).")

    print("[attention-viz] constructing V5 model", flush=True)
    model = instantiate(
        cfg.model,
        model_dtype=torch.bfloat16,
        device=str(args.device),
    )
    print(f"[attention-viz] loading {args.checkpoint}", flush=True)
    model.load_checkpoint(str(args.checkpoint.expanduser().resolve()))
    model = model.to(str(args.device)).eval()
    if model.target_kv_adapter is None:
        raise RuntimeError("The supplied model has no Target3D K/V adapter.")

    action_capture = ActionPrefixAttentionCapture(args.capture_layers)
    target_capture = TargetResidualAttentionCapture(args.capture_layers)
    model.mot.action_attention_capture = action_capture
    model.mot.target_attention_capture = target_capture

    original_target_enabled = bool(model.target_module_enabled)
    payloads: list[dict[str, Any]] = []
    try:
        for ordinal, sample_index in enumerate(args.sample_indices, start=1):
            print(
                f"[attention-viz] sample {ordinal}/{len(args.sample_indices)} index={sample_index}",
                flush=True,
            )
            sample = dataset[int(sample_index)]
            inputs, action_horizon = _sample_inputs(sample)

            model.target_module_enabled = True
            action_capture.reset()
            target_capture.reset()
            with torch.no_grad():
                routed = _infer(
                    model,
                    inputs,
                    action_horizon=action_horizon,
                    num_inference_steps=args.num_inference_steps,
                    seed=args.seed,
                    return_target_state=True,
                )
            routed_action_records = list(action_capture.records)
            target_records = list(target_capture.records)
            if routed.get("target_state") is None:
                raise RuntimeError("Routed inference did not return Target3D state.")

            model.target_module_enabled = False
            action_capture.reset()
            target_capture.reset()
            with torch.no_grad():
                off = _infer(
                    model,
                    inputs,
                    action_horizon=action_horizon,
                    num_inference_steps=args.num_inference_steps,
                    seed=args.seed,
                    return_target_state=False,
                )
            off_action_records = list(action_capture.records)
            payloads.append(
                _per_sample_payload(
                    sample_index=int(sample_index),
                    sample=sample,
                    target_state=routed["target_state"],
                    routed_action=routed["action"],
                    off_action=off["action"],
                    routed_action_records=routed_action_records,
                    off_action_records=off_action_records,
                    target_records=target_records,
                )
            )
    finally:
        model.target_module_enabled = original_target_enabled
        if hasattr(model.mot, "action_attention_capture"):
            delattr(model.mot, "action_attention_capture")
        if hasattr(model.mot, "target_attention_capture"):
            delattr(model.mot, "target_attention_capture")

    _plot_spatial(payloads, args.output_dir, args.dpi)
    _plot_action_shift(payloads, args.output_dir, args.dpi)
    _plot_diagnostics(
        payloads,
        layers=sorted(int(layer) for layer in args.capture_layers),
        steps=list(range(args.num_inference_steps)),
        output=args.output_dir,
        dpi=args.dpi,
    )

    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "config": str(args.config.expanduser().resolve()),
            "checkpoint": str(args.checkpoint.expanduser().resolve()),
            "sample_indices": [int(value) for value in args.sample_indices],
            "capture_layers": [int(value) for value in args.capture_layers],
            "num_inference_steps": int(args.num_inference_steps),
            "seed": int(args.seed),
            "online_mask": False,
            "online_depth": False,
            "same_observation_and_noise_for_routed_vs_off": True,
            "future_rgb_and_calibration_evaluation_only": True,
        },
        "samples": [_jsonable_payload(payload) for payload in payloads],
    }
    (args.output_dir / "attention_evidence.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "sample_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = ["sample_index", "instruction", *payloads[0]["metrics"].keys()]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for payload in payloads:
            writer.writerow(
                {
                    "sample_index": payload["sample_index"],
                    "instruction": payload["instruction"],
                    **payload["metrics"],
                }
            )
    _write_readme(args.output_dir, args=args, payloads=payloads)
    print(f"[attention-viz] wrote {args.output_dir.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
