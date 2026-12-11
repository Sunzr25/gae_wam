"""Lightweight target-centric 2D/3D token lifting."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .distributed_reduction import ddp_global_weighted_mean
from .target_rng import derive_target_seed


Tensor = torch.Tensor


def _masked_set_centroid(
    points: Tensor,
    valid: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Return a finite masked centroid and its leading-dimension validity."""

    if points.ndim < 2 or valid.shape != points.shape[:-1]:
        raise ValueError(
            "masked centroid expects points [...,N,D] and valid [...,N], "
            f"got {tuple(points.shape)} and {tuple(valid.shape)}."
        )
    points_float = points.float()
    member_valid = valid.bool() & torch.isfinite(points_float).all(dim=-1)
    safe_points = torch.nan_to_num(
        points_float,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    weights = member_valid.float()
    count = weights.sum(dim=-1, keepdim=True)
    centroid = (safe_points * weights[..., None]).sum(dim=-2)
    centroid = centroid / count.clamp_min(1.0)
    return centroid, count.squeeze(-1) > 0


def _masked_set_nearest_distances(
    predicted: Tensor,
    predicted_valid: Tensor,
    teacher: Tensor,
    teacher_valid: Tensor,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return bidirectional nearest-neighbour distances for masked 3D sets."""

    if predicted.ndim != 3 or teacher.ndim != 3:
        raise ValueError("set matching expects predicted/teacher [B,N,D].")
    if predicted.shape[0] != teacher.shape[0] or predicted.shape[-1] != teacher.shape[-1]:
        raise ValueError("predicted and teacher sets must share batch and coordinate dimensions.")
    if predicted_valid.shape != predicted.shape[:-1]:
        raise ValueError("predicted_valid must align with predicted [B,N].")
    if teacher_valid.shape != teacher.shape[:-1]:
        raise ValueError("teacher_valid must align with teacher [B,N].")

    predicted_float = predicted.float()
    teacher_float = teacher.float()
    predicted_member_valid = predicted_valid.bool() & torch.isfinite(
        predicted_float
    ).all(dim=-1)
    teacher_member_valid = teacher_valid.bool() & torch.isfinite(
        teacher_float
    ).all(dim=-1)
    safe_predicted = torch.nan_to_num(
        predicted_float, nan=0.0, posinf=0.0, neginf=0.0
    )
    safe_teacher = torch.nan_to_num(
        teacher_float, nan=0.0, posinf=0.0, neginf=0.0
    )
    pair_valid = (
        predicted_member_valid[:, :, None]
        & teacher_member_valid[:, None, :]
    )
    pair_distance = torch.cdist(safe_predicted, safe_teacher)


    masked_distance = pair_distance.masked_fill(~pair_valid, 1e6)
    predicted_nearest = masked_distance.amin(dim=-1)
    teacher_nearest = masked_distance.amin(dim=-2)
    predicted_match_valid = predicted_member_valid & teacher_member_valid.any(
        dim=-1, keepdim=True
    )
    teacher_match_valid = teacher_member_valid & predicted_member_valid.any(
        dim=-1, keepdim=True
    )
    predicted_nearest = torch.where(
        predicted_match_valid,
        predicted_nearest,
        torch.zeros_like(predicted_nearest),
    )
    teacher_nearest = torch.where(
        teacher_match_valid,
        teacher_nearest,
        torch.zeros_like(teacher_nearest),
    )
    return (
        predicted_nearest,
        predicted_match_valid,
        teacher_nearest,
        teacher_match_valid,
    )


def _canonical_balanced_set_pairs(
    predicted: Tensor,
    predicted_valid: Tensor,
    teacher: Tensor,
    teacher_valid: Tensor,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Pair valid prediction slots with a canonicalized unordered teacher."""

    if predicted.ndim != 3 or teacher.ndim != 3:
        raise ValueError("balanced set matching expects [B,N,D] tensors.")
    if predicted.shape[0] != teacher.shape[0] or predicted.shape[-1] != teacher.shape[-1]:
        raise ValueError("predicted and teacher sets must share batch and coordinate dimensions.")
    if predicted_valid.shape != predicted.shape[:-1]:
        raise ValueError("predicted_valid must align with predicted [B,N].")
    if teacher_valid.shape != teacher.shape[:-1]:
        raise ValueError("teacher_valid must align with teacher [B,N].")

    predicted_float = predicted.float()
    teacher_float = teacher.detach().float()
    predicted_member_valid = predicted_valid.bool() & torch.isfinite(
        predicted_float
    ).all(dim=-1)
    teacher_member_valid = teacher_valid.bool() & torch.isfinite(
        teacher_float
    ).all(dim=-1)
    safe_predicted = torch.nan_to_num(
        predicted_float, nan=0.0, posinf=0.0, neginf=0.0
    )
    safe_teacher = torch.nan_to_num(
        teacher_float, nan=0.0, posinf=0.0, neginf=0.0
    )


    predicted_order = torch.argsort(
        (~predicted_member_valid).to(torch.int64),
        dim=-1,
        stable=True,
    )
    sorted_predicted = safe_predicted.gather(
        1,
        predicted_order[..., None].expand(-1, -1, predicted.shape[-1]),
    )
    sorted_predicted_valid = predicted_member_valid.gather(
        1, predicted_order
    )


    batch, teacher_count, coordinate_dim = safe_teacher.shape
    teacher_order = torch.arange(
        teacher_count,
        device=teacher.device,
        dtype=torch.long,
    )[None].expand(batch, -1)
    for coordinate in range(coordinate_dim - 1, -1, -1):
        ordered_valid = teacher_member_valid.gather(1, teacher_order)
        ordered_points = safe_teacher.gather(
            1,
            teacher_order[..., None].expand(-1, -1, coordinate_dim),
        )
        key = torch.where(
            ordered_valid,
            ordered_points[..., coordinate],
            torch.full_like(ordered_points[..., coordinate], float("inf")),
        )
        coordinate_order = torch.argsort(
            key,
            dim=-1,
            stable=True,
        )
        teacher_order = teacher_order.gather(1, coordinate_order)
    sorted_teacher = safe_teacher.gather(
        1,
        teacher_order[..., None].expand(-1, -1, coordinate_dim),
    )
    sorted_teacher_valid = teacher_member_valid.gather(1, teacher_order)

    pair_count = min(predicted.shape[1], teacher.shape[1])
    paired_predicted = sorted_predicted[:, :pair_count]
    paired_teacher = sorted_teacher[:, :pair_count]
    pair_valid = (
        sorted_predicted_valid[:, :pair_count]
        & sorted_teacher_valid[:, :pair_count]
    )
    return paired_predicted, paired_teacher, pair_valid


@dataclass
class TargetModuleOutput:
    """Stable output contract consumed by ImageWAM and the target KV adapter."""

    current_tokens: Tensor
    current_reference: Tensor
    current_uncertainty: Tensor
    current_visibility: Tensor
    future_tokens: Optional[Tensor] = None
    future_reference: Optional[Tensor] = None
    future_uncertainty: Optional[Tensor] = None
    future_visibility: Optional[Tensor] = None
    future_geometry_confidence: Optional[Tensor] = None
    projected_masks: Optional[Dict[str, Tensor]] = None


    auxiliary: Dict[str, Tensor] = field(default_factory=dict)


def _as_bool_view_mask(view_valid: Optional[Tensor], batch: int, views: int, device: torch.device) -> Tensor:
    if view_valid is None:
        return torch.ones(batch, views, dtype=torch.bool, device=device)
    if view_valid.ndim == 3:


        view_valid = view_valid[..., 0]
    if view_valid.shape != (batch, views):
        raise ValueError(f"view_valid must have shape {(batch, views)}, got {tuple(view_valid.shape)}")
    return view_valid.to(device=device, dtype=torch.bool)


def _camera_sizes(
    camera_image_size: Optional[Tensor],
    batch: int,
    views: int,
    feature_height: int,
    feature_width: int,
    device: torch.device,
) -> Tensor:
    """Return ``[B,C,2]`` camera sizes in ``(height, width)`` order."""

    if camera_image_size is None:
        size = torch.tensor((feature_height, feature_width), device=device, dtype=torch.float32)
        return size.view(1, 1, 2).expand(batch, views, 2)
    if camera_image_size.ndim == 4:
        camera_image_size = camera_image_size[:, :, 0, :]
    if camera_image_size.ndim == 2 and camera_image_size.shape == (views, 2):
        camera_image_size = camera_image_size.unsqueeze(0).expand(batch, views, 2)
    if camera_image_size.shape != (batch, views, 2):
        raise ValueError(
            "camera_image_size must be [B,C,2] in (height,width) order, "
            f"got {tuple(camera_image_size.shape)}"
        )
    return camera_image_size.to(device=device, dtype=torch.float32)


def project_world_to_views(
    reference_world: Tensor,
    camera_intrinsics_cv: Tensor,
    world_to_camera_cv: Tensor,
    camera_image_size: Tensor,
    eps: float = 1e-6,
    min_projection_depth: float = 1e-2,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Project world references into every camera."""

    if reference_world.ndim != 3 or reference_world.shape[-1] != 3:
        raise ValueError("reference_world must be [B,N,3]")
    batch, num_tokens, _ = reference_world.shape
    views = camera_intrinsics_cv.shape[1]
    if camera_intrinsics_cv.shape != (batch, views, 3, 3):
        raise ValueError("camera_intrinsics_cv must be [B,C,3,3]")
    if world_to_camera_cv.shape != (batch, views, 4, 4):
        raise ValueError("world_to_camera_cv must be [B,C,4,4]")


    points = reference_world.float()
    ones = torch.ones(batch, num_tokens, 1, device=points.device, dtype=points.dtype)
    points_h = torch.cat((points, ones), dim=-1)
    camera_points = torch.einsum("bcij,bnj->bcni", world_to_camera_cv.float(), points_h)
    xyz = camera_points[..., :3]
    depth = xyz[..., 2]
    projected = torch.einsum("bcij,bcnj->bcni", camera_intrinsics_cv.float(), xyz)
    if min_projection_depth <= eps:
        raise ValueError("min_projection_depth must be greater than eps.")


    safe_depth = depth.clamp_min(float(min_projection_depth))
    pixel_xy = projected[..., :2] / safe_depth.unsqueeze(-1)

    height = camera_image_size[..., 0].float().clamp_min(2.0).unsqueeze(-1)
    width = camera_image_size[..., 1].float().clamp_min(2.0).unsqueeze(-1)
    grid_x = 2.0 * pixel_xy[..., 0] / (width - 1.0) - 1.0
    grid_y = 2.0 * pixel_xy[..., 1] / (height - 1.0) - 1.0
    grid_xy = torch.stack((grid_x, grid_y), dim=-1)
    return pixel_xy, grid_xy, depth


def triangulate_rays(
    normalized_xy: Tensor,
    confidence: Tensor,
    camera_intrinsics_cv: Tensor,
    world_to_camera_cv: Tensor,
    fallback_center: Tensor,
    fallback_depth: float,
    eps: float = 1e-4,
) -> Tuple[Tensor, Tensor]:
    """Differentiably triangulate target rays with a single-view fallback."""

    batch, views, num_tokens, _ = normalized_xy.shape
    dtype = torch.float32
    device = normalized_xy.device
    k_inv = torch.linalg.inv(camera_intrinsics_cv.float())
    rotation = world_to_camera_cv[..., :3, :3].float()
    translation = world_to_camera_cv[..., :3, 3].float()
    rotation_t = rotation.transpose(-1, -2)
    origins = -torch.einsum("bcij,bcj->bci", rotation_t, translation)

    pixels_h = torch.cat(
        (normalized_xy.float(), torch.ones(batch, views, num_tokens, 1, device=device, dtype=dtype)),
        dim=-1,
    )
    rays_cam = torch.einsum("bcij,bcnj->bcni", k_inv, pixels_h)
    rays_world = torch.einsum("bcij,bcnj->bcni", rotation_t, rays_cam)
    rays_world = F.normalize(rays_world, dim=-1, eps=eps)

    eye = torch.eye(3, device=device, dtype=dtype).view(1, 1, 1, 3, 3)
    projector = eye - rays_world.unsqueeze(-1) * rays_world.unsqueeze(-2)
    weights = confidence.float().clamp_min(0.0)
    matrix = (weights[..., None, None] * projector).sum(dim=1)
    rhs_per_view = torch.einsum("bcnij,bcj->bcni", projector, origins)
    rhs = (weights[..., None] * rhs_per_view).sum(dim=1)

    weight_sum = weights.sum(dim=1)
    weighted_ray = (weights[..., None] * rays_world).sum(dim=1)
    weighted_ray = F.normalize(weighted_ray, dim=-1, eps=eps)
    weighted_origin = (weights[..., None] * origins.unsqueeze(2)).sum(dim=1)
    weighted_origin = weighted_origin / weight_sum.clamp_min(eps).unsqueeze(-1)
    single_view_point = weighted_origin + fallback_depth * weighted_ray


    prior_strength = torch.where(weight_sum >= 1.5, 1e-6, torch.ones_like(weight_sum))
    matrix = matrix + prior_strength[..., None, None] * eye.view(1, 1, 3, 3)
    center = fallback_center.float().view(1, 1, 3).expand(batch, num_tokens, 3)
    rhs = rhs + prior_strength[..., None] * center
    solved = torch.linalg.solve(matrix, rhs.unsqueeze(-1)).squeeze(-1)
    solved = torch.where((weight_sum >= 1.5).unsqueeze(-1), solved, single_view_point)
    solved = torch.where((weight_sum > eps).unsqueeze(-1), solved, center)
    return solved, weight_sum


class LanguageConditionedTargetAttentionHead(nn.Module):
    """Predict a low-resolution soft target map from image and language features."""

    def __init__(self, input_dim: int, text_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.visual = nn.Linear(input_dim, hidden_dim)
        self.text = nn.Linear(text_dim, hidden_dim)
        self.no_text_query = nn.Parameter(torch.randn(hidden_dim) * 0.02)
        self.logit_scale = hidden_dim**-0.5
        self.mask_logit_bias = nn.Parameter(torch.tensor(2.0))

    def forward(
        self,
        view_features: Tensor,
        text_context: Optional[Tensor],
        initial_target_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Return logits and probabilities shaped ``[B,C,H,W]``."""

        return self.forward_projected(
            self.visual(view_features), text_context, initial_target_mask
        )

    def forward_projected(
        self,
        projected_visual: Tensor,
        text_context: Optional[Tensor],
        initial_target_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Attend over features already projected to the head hidden size."""

        if projected_visual.ndim != 5:
            raise ValueError(
                "projected_visual must have shape [B,C,H,W,D], "
                f"got {tuple(projected_visual.shape)}"
            )
        batch, views, height, width, hidden_dim = projected_visual.shape
        if hidden_dim != self.no_text_query.numel():
            raise ValueError(
                f"projected_visual hidden size must be {self.no_text_query.numel()}, "
                f"got {hidden_dim}"
            )
        visual = F.normalize(projected_visual, dim=-1)
        if text_context is None:
            query = self.no_text_query.view(1, -1).expand(batch, -1)
        else:
            if text_context.ndim == 3:
                text_context = text_context.mean(dim=1)
            query = self.text(text_context)
        query = F.normalize(query, dim=-1)
        logits = torch.einsum("bchwd,bd->bchw", visual, query) / self.logit_scale

        if initial_target_mask is not None:
            mask = initial_target_mask
            if mask.ndim == 6:
                mask = mask[:, :, 0]
            if mask.ndim == 5:
                mask = mask.squeeze(2)
            if mask.shape[:2] != (batch, views):
                raise ValueError("initial_target_mask must have batch/view dimensions [B,C]")
            mask = F.interpolate(
                mask.reshape(batch * views, 1, *mask.shape[-2:]).float(),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            ).reshape(batch, views, height, width)

            has_prompt = mask.flatten(2).amax(dim=-1, keepdim=True).unsqueeze(-1) > 0
            prompt_bias = self.mask_logit_bias * (2.0 * mask.clamp(0, 1) - 1.0)
            logits = logits + torch.where(has_prompt, prompt_bias.to(logits.dtype), 0.0)

        probabilities = logits.flatten(2).softmax(dim=-1).reshape(batch, views, height, width)
        return logits, probabilities


class Future3DTokenPredictor(nn.Module):
    """Predict future target state using current information only."""

    def __init__(self, token_dim: int, text_dim: int, hidden_dim: Optional[int] = None):
        super().__init__()
        hidden_dim = hidden_dim or token_dim
        self.text = nn.Linear(text_dim, token_dim)
        self.token_norm = nn.LayerNorm(token_dim)
        self.attention = nn.MultiheadAttention(token_dim, num_heads=max(1, token_dim // 64), batch_first=True)
        self.update = nn.Sequential(
            nn.Linear(token_dim * 2 + 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, token_dim),
        )
        self.reference_delta = nn.Sequential(
            nn.Linear(token_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(
        self,
        current_tokens: Tensor,
        current_reference: Tensor,
        text_context: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        batch = current_tokens.shape[0]
        if text_context is None:
            text = torch.zeros(
                batch, current_tokens.shape[-1], device=current_tokens.device, dtype=current_tokens.dtype
            )
        else:
            if text_context.ndim == 3:
                text_context = text_context.mean(dim=1)
            text = self.text(text_context).to(current_tokens.dtype)
        attended, _ = self.attention(
            self.token_norm(current_tokens),
            self.token_norm(current_tokens),
            self.token_norm(current_tokens),
            need_weights=False,
        )
        fused = torch.cat(
            (
                current_tokens + attended,
                text[:, None].expand_as(current_tokens),
                current_reference.to(current_tokens.dtype),
            ),
            dim=-1,
        )
        future_tokens = current_tokens + self.update(fused)

        future_reference = current_reference + 0.25 * torch.tanh(self.reference_delta(future_tokens).float())
        return future_tokens, future_reference


class LowResolutionMaskProjectionHead(nn.Module):
    """Render sparse references as a low-resolution differentiable soft mask."""

    def __init__(self, num_tokens: int, output_size: Sequence[int] = (16, 16)):
        super().__init__()
        self.num_tokens = num_tokens
        self.output_size = (int(output_size[0]), int(output_size[1]))
        self.log_sigma = nn.Parameter(torch.full((num_tokens,), -2.5))

    def forward(self, grid_xy: Tensor, visible: Tensor) -> Tensor:
        """Args are ``grid_xy [B,C,N,2]`` and ``visible [B,C,N]``."""

        height, width = self.output_size
        y = torch.linspace(-1, 1, height, device=grid_xy.device, dtype=torch.float32)
        x = torch.linspace(-1, 1, width, device=grid_xy.device, dtype=torch.float32)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        pixels = torch.stack((xx, yy), dim=-1).view(1, 1, 1, height, width, 2)
        distance_sq = ((pixels - grid_xy.float()[..., None, None, :]) ** 2).sum(dim=-1)
        sigma = self.log_sigma.exp().clamp(0.02, 0.5).view(1, 1, self.num_tokens, 1, 1)
        token_masks = torch.exp(-0.5 * distance_sq / sigma.square())
        token_masks = token_masks * visible.float()[..., None, None]

        union = 1.0 - torch.prod(1.0 - token_masks.clamp(max=1.0 - 1e-5), dim=2)
        return union.unsqueeze(2)


class _DeformableRefinementLayer(nn.Module):
    def __init__(
        self,
        token_dim: int,
        samples_per_view: int,
        *,
        normalize_predictor_inputs: bool = False,
    ):
        super().__init__()
        self.token_dim = int(token_dim)
        self.samples_per_view = samples_per_view
        self.normalize_predictor_inputs = bool(normalize_predictor_inputs)
        self.offsets = nn.Linear(token_dim, samples_per_view * 2)
        self.sample_weights = nn.Linear(token_dim, samples_per_view)
        self.token_update = nn.Sequential(
            nn.LayerNorm(token_dim * 2),
            nn.Linear(token_dim * 2, token_dim * 2),
            nn.GELU(),
            nn.Linear(token_dim * 2, token_dim),
        )
        self.reference_delta = nn.Linear(token_dim, 3)
        self.uncertainty = nn.Linear(token_dim, 3)
        nn.init.zeros_(self.reference_delta.weight)
        nn.init.zeros_(self.reference_delta.bias)

    def predictor_tokens(self, tokens: Tensor) -> Tensor:
        """Bound the scale seen by small geometry prediction heads."""

        if not self.normalize_predictor_inputs:
            return tokens
        return F.layer_norm(tokens.float(), (self.token_dim,)).to(tokens.dtype)

    def predict_uncertainty(self, tokens: Tensor) -> Tensor:
        return self.uncertainty(self.predictor_tokens(tokens))

    def predict_reference_delta(self, tokens: Tensor) -> Tensor:
        return self.reference_delta(self.predictor_tokens(tokens))

    def sample(
        self,
        projected_grid: Tensor,
        tokens: Tensor,
        feature_maps: Tensor,
        attention_maps: Tensor,
        visible: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        batch, views, channels, height, width = feature_maps.shape
        num_tokens = tokens.shape[1]
        predictor_tokens = self.predictor_tokens(tokens)
        offsets = 0.15 * torch.tanh(self.offsets(predictor_tokens)).reshape(
            batch, num_tokens, self.samples_per_view, 2
        )
        sample_grid = projected_grid[:, :, :, None, :] + offsets[:, None]
        flat_grid = sample_grid.reshape(batch * views, num_tokens * self.samples_per_view, 1, 2)
        sampled = F.grid_sample(
            feature_maps.reshape(batch * views, channels, height, width),
            flat_grid.to(feature_maps.dtype),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        sampled = sampled.reshape(batch, views, channels, num_tokens, self.samples_per_view)
        sampled = sampled.permute(0, 1, 3, 4, 2)
        point_weights = self.sample_weights(predictor_tokens).softmax(dim=-1)
        sampled = (sampled * point_weights[:, None, :, :, None]).sum(dim=3)

        sampled_attention = F.grid_sample(
            attention_maps.reshape(batch * views, 1, height, width),
            projected_grid.reshape(batch * views, num_tokens, 1, 2).to(attention_maps.dtype),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).reshape(batch, views, num_tokens)
        view_weights = visible.float() * sampled_attention.float().clamp_min(1e-6)
        normalizer = view_weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        normalized_weights = view_weights / normalizer
        fused = (sampled * normalized_weights[..., None]).sum(dim=1).to(feature_maps.dtype)
        return fused, sampled, normalized_weights

    def update_tokens(self, tokens: Tensor, fused: Tensor) -> Tensor:
        return tokens + self.token_update(torch.cat((tokens, fused), dim=-1))


class TargetGeometryModule(nn.Module):
    """Shared entry point for matched 2D and explicit-geometry 3D ablations."""

    def __init__(self, input_dim: int, text_dim: int, config: Mapping[str, Any]):
        super().__init__()
        self.input_dim = int(input_dim)
        self.text_dim = int(text_dim)
        self.mode = str(config.get("mode", "target_3d"))
        if self.mode not in {"target_2d", "target_3d"}:
            raise ValueError(f"TargetGeometryModule mode must be target_2d or target_3d, got {self.mode!r}")
        self.num_tokens = int(config.get("num_tokens", 8))
        self.token_dim = int(config.get("token_dim", 256))
        self.num_refine_layers = int(config.get("num_refine_layers", 2))
        self.runtime_refine_layers = int(
            config.get("runtime_refine_layers", self.num_refine_layers)
        )
        self.samples_per_view = int(config.get("samples_per_view", 4))
        self.refinement_input_normalization_enabled = bool(
            config.get("refinement_input_normalization_enabled", False)
        )
        self.predict_future_tokens = bool(config.get("predict_future_tokens", True))
        self.runtime_predict_future_tokens = bool(
            config.get(
                "runtime_predict_future_tokens", self.predict_future_tokens
            )
        )
        self.mask_projection_aux = bool(config.get("mask_projection_aux", True))
        self.share_visual_projection = bool(
            config.get("share_visual_projection", False)
        )
        self.attention_token_offset_scale = float(
            config.get("attention_token_offset_scale", 0.18)
        )
        self.geometry_embedding_enabled = bool(
            config.get("geometry_embedding_enabled", False)
        )


        self.rebuild_action_tokens = bool(
            config.get("rebuild_action_tokens", False)
        )
        self.detach_action_geometry = bool(
            config.get("detach_action_geometry", self.rebuild_action_tokens)
        )
        self.action_geometry_embedding_enabled = bool(
            config.get("action_geometry_embedding_enabled", False)
        )
        self.relative_geometry_enabled = bool(
            config.get("relative_geometry_enabled", False)
        )
        self.require_agent_position = bool(
            config.get("require_agent_position", False)
        )
        self.num_agent_anchors = int(config.get("num_agent_anchors", 1))
        self.teacher_reference_enabled = bool(
            config.get("teacher_reference_enabled", False)
        )
        self.teacher_reference_method = str(
            config.get("teacher_reference_method", "centroid_triangulation")
        ).strip().lower()


        self.teacher_visual_hull_multi_point_enabled = bool(
            config.get("teacher_visual_hull_multi_point_enabled", False)
        )
        self.teacher_depth_min = float(config.get("teacher_depth_min", 0.10))
        self.teacher_depth_max = float(config.get("teacher_depth_max", 2.00))
        self.teacher_depth_candidates = int(
            config.get("teacher_depth_candidates", 64)
        )
        self.teacher_ray_seeds = int(config.get("teacher_ray_seeds", 8))
        self.teacher_mask_support_threshold = float(
            config.get("teacher_mask_support_threshold", 0.10)
        )
        self.semantic_reliability_enabled = bool(
            config.get("semantic_reliability_enabled", False)
        )
        self.semantic_reliability_detach_features = bool(
            config.get("semantic_reliability_detach_features", True)
        )
        self.semantic_reliability_feature_version = str(
            config.get("semantic_reliability_feature_version", "v1")
        ).strip().lower()
        self.semantic_reliability_target_sigma = float(
            config.get("semantic_reliability_target_sigma", 0.05)
        )
        self.semantic_reliability_ramp_start_step = int(
            config.get("semantic_reliability_ramp_start_step", 0)
        )
        self.semantic_reliability_ramp_end_step = int(
            config.get("semantic_reliability_ramp_end_step", 0)
        )
        self.teacher_forcing_start_step = int(
            config.get("teacher_forcing_start_step", 0)
        )
        self.teacher_forcing_end_step = int(
            config.get("teacher_forcing_end_step", 0)
        )
        self.teacher_forcing_start_ratio = float(
            config.get("teacher_forcing_start_ratio", 1.0)
        )
        self.teacher_forcing_end_ratio = float(
            config.get("teacher_forcing_end_ratio", 0.0)
        )
        self.fallback_depth = float(config.get("fallback_depth", 0.7))
        self.workspace_anchor_radius = float(
            config.get("workspace_anchor_radius", 0.04)
        )
        self.min_update_range = float(config.get("min_update_range", 0.005))
        self.max_update_range = float(config.get("max_update_range", 0.04))


        self.total_trust_radius = float(config.get("total_trust_radius", 0.03))
        self.fallback_kv_confidence = float(
            config.get("fallback_kv_confidence", 0.25)
        )
        self.trust_boundary_kv_confidence = float(
            config.get("trust_boundary_kv_confidence", 0.5)
        )


        self.temporal_reference_mode = str(
            config.get("temporal_reference_mode", "legacy_previous")
        ).strip().lower()
        self.temporal_previous_max_weight = float(
            config.get("temporal_previous_max_weight", 0.35)
        )
        self.temporal_reprojection_temperature = float(
            config.get("temporal_reprojection_temperature", 0.25)
        )
        self.temporal_state_augmentation_prob = float(
            config.get("temporal_state_augmentation_prob", 0.0)
        )
        self.temporal_state_noise_std = float(
            config.get("temporal_state_noise_std", 0.015)
        )
        self.temporal_state_noise_max = float(
            config.get("temporal_state_noise_max", 0.04)
        )


        self.temporal_bridge_curriculum_enabled = bool(
            config.get("temporal_bridge_curriculum_enabled", False)
        )
        self.temporal_curriculum_current_only_fraction = float(
            config.get("temporal_curriculum_current_only_fraction", 0.15)
        )
        self.temporal_curriculum_both_valid_fraction = float(
            config.get("temporal_curriculum_both_valid_fraction", 0.20)
        )
        self.temporal_curriculum_bridge_fraction = float(
            config.get("temporal_curriculum_bridge_fraction", 0.65)
        )
        self.temporal_curriculum_seed = int(
            config.get("temporal_curriculum_seed", 0)
        )
        self.temporal_curriculum_history_age = float(
            config.get("temporal_curriculum_history_age", 1.0)
        )


        self.temporal_history_confidence_enabled = bool(
            config.get("temporal_history_confidence_enabled", False)
        )
        if self.workspace_anchor_radius < 0:
            raise ValueError("workspace_anchor_radius must be non-negative.")
        if self.attention_token_offset_scale < 0:
            raise ValueError("attention_token_offset_scale must be non-negative.")
        if self.teacher_forcing_start_step < 0:
            raise ValueError("teacher_forcing_start_step must be non-negative.")
        if self.teacher_forcing_end_step < self.teacher_forcing_start_step:
            raise ValueError(
                "teacher_forcing_end_step must be >= teacher_forcing_start_step."
            )
        if not 0.0 <= self.teacher_forcing_start_ratio <= 1.0:
            raise ValueError("teacher_forcing_start_ratio must be in [0,1].")
        if not 0.0 <= self.teacher_forcing_end_ratio <= 1.0:
            raise ValueError("teacher_forcing_end_ratio must be in [0,1].")
        if self.teacher_reference_method not in {
            "centroid_triangulation",
            "visual_hull",
        }:
            raise ValueError(
                "teacher_reference_method must be centroid_triangulation or "
                f"visual_hull, got {self.teacher_reference_method!r}."
            )
        if not 0 < self.teacher_depth_min < self.teacher_depth_max:
            raise ValueError(
                "teacher depth range must satisfy 0 < min < max."
            )
        if self.teacher_depth_candidates < 2:
            raise ValueError("teacher_depth_candidates must be at least 2.")
        if self.teacher_ray_seeds < 1:
            raise ValueError("teacher_ray_seeds must be positive.")
        if not 0.0 <= self.teacher_mask_support_threshold <= 1.0:
            raise ValueError(
                "teacher_mask_support_threshold must be in [0,1]."
            )
        if self.semantic_reliability_target_sigma <= 0:
            raise ValueError("semantic_reliability_target_sigma must be positive.")
        if self.semantic_reliability_ramp_start_step < 0:
            raise ValueError("semantic_reliability_ramp_start_step must be non-negative.")
        if (
            self.semantic_reliability_ramp_end_step
            < self.semantic_reliability_ramp_start_step
        ):
            raise ValueError(
                "semantic_reliability_ramp_end_step must be >= its start step."
            )
        if self.semantic_reliability_enabled and self.mode != "target_3d":
            raise ValueError("semantic reliability currently requires target_3d mode.")
        if self.semantic_reliability_feature_version not in {"v1", "v2"}:
            raise ValueError(
                "semantic_reliability_feature_version must be v1 or v2."
            )
        if not 0.0 <= self.min_update_range <= self.max_update_range:
            raise ValueError(
                "min_update_range and max_update_range must satisfy "
                "0 <= min_update_range <= max_update_range."
            )
        if self.total_trust_radius <= 0:
            raise ValueError("total_trust_radius must be positive.")
        if not 0.0 <= self.fallback_kv_confidence <= 1.0:
            raise ValueError("fallback_kv_confidence must be in [0,1].")
        if not 0.0 <= self.trust_boundary_kv_confidence <= 1.0:
            raise ValueError("trust_boundary_kv_confidence must be in [0,1].")
        if self.temporal_reference_mode not in {
            "legacy_previous",
            "current",
            "fuse",
        }:
            raise ValueError(
                "temporal_reference_mode must be legacy_previous, current, or "
                f"fuse, got {self.temporal_reference_mode!r}."
            )
        if not 0.0 <= self.temporal_previous_max_weight <= 1.0:
            raise ValueError("temporal_previous_max_weight must be in [0,1].")
        if self.temporal_reprojection_temperature <= 0:
            raise ValueError("temporal_reprojection_temperature must be positive.")
        if not 0.0 <= self.temporal_state_augmentation_prob <= 1.0:
            raise ValueError("temporal_state_augmentation_prob must be in [0,1].")
        if self.temporal_state_noise_std < 0 or self.temporal_state_noise_max < 0:
            raise ValueError("temporal state noise scales must be non-negative.")
        curriculum_fractions = (
            self.temporal_curriculum_current_only_fraction,
            self.temporal_curriculum_both_valid_fraction,
            self.temporal_curriculum_bridge_fraction,
        )
        if any(value < 0.0 or value > 1.0 for value in curriculum_fractions):
            raise ValueError(
                "temporal curriculum fractions must each be in [0,1]."
            )
        if not math.isclose(sum(curriculum_fractions), 1.0, abs_tol=1e-6):
            raise ValueError("temporal curriculum fractions must sum to one.")
        if self.temporal_curriculum_history_age < 0:
            raise ValueError(
                "temporal_curriculum_history_age must be non-negative."
            )
        if (
            self.temporal_bridge_curriculum_enabled
            and self.temporal_reference_mode != "fuse"
        ):
            raise ValueError(
                "temporal_bridge_curriculum_enabled requires "
                "temporal_reference_mode=fuse."
            )
        if (
            self.temporal_history_confidence_enabled
            and self.temporal_reference_mode != "fuse"
        ):
            raise ValueError(
                "temporal_history_confidence_enabled requires "
                "temporal_reference_mode=fuse."
            )
        if not 0 <= self.runtime_refine_layers <= self.num_refine_layers:
            raise ValueError(
                "runtime_refine_layers must be between zero and "
                f"num_refine_layers={self.num_refine_layers}."
            )
        if self.runtime_predict_future_tokens and not self.predict_future_tokens:
            raise ValueError(
                "runtime_predict_future_tokens requires the future predictor "
                "to be constructed with predict_future_tokens=true."
            )
        if self.rebuild_action_tokens and self.mode != "target_3d":
            raise ValueError("rebuild_action_tokens currently requires target_3d mode.")
        if self.relative_geometry_enabled and not self.action_geometry_embedding_enabled:
            raise ValueError(
                "relative_geometry_enabled requires action_geometry_embedding_enabled."
            )
        if not 1 <= self.num_agent_anchors <= 4:
            raise ValueError("num_agent_anchors must be between one and four.")

        center = config.get("workspace_center", (0.0, 0.0, 0.5))
        self.register_buffer("workspace_center", torch.tensor(center, dtype=torch.float32), persistent=True)
        self.input_projection = nn.Linear(self.input_dim, self.token_dim)
        self.attention_head = LanguageConditionedTargetAttentionHead(
            self.input_dim, self.text_dim, hidden_dim=self.token_dim
        )
        self.token_embedding = nn.Parameter(torch.randn(self.num_tokens, self.token_dim) * 0.02)
        angles = torch.linspace(0, 2 * torch.pi, self.num_tokens + 1)[:-1]
        initial_offsets = 0.08 * torch.stack((angles.cos(), angles.sin()), dim=-1)
        self.token_2d_offsets = nn.Parameter(initial_offsets)
        self.layers = nn.ModuleList(
            [
                _DeformableRefinementLayer(
                    self.token_dim,
                    self.samples_per_view,
                    normalize_predictor_inputs=(
                        self.refinement_input_normalization_enabled
                    ),
                )
                for _ in range(self.num_refine_layers)
            ]
        )
        if self.geometry_embedding_enabled:
            position_scale = torch.as_tensor(
                config.get("geometry_position_scale", (0.5, 0.5, 0.5)),
                dtype=torch.float32,
            )
            if position_scale.shape != (3,) or bool((position_scale <= 0).any()):
                raise ValueError(
                    "geometry_position_scale must contain three positive values."
                )
            self.register_buffer(
                "geometry_position_scale",
                position_scale,
                persistent=True,
            )
            self.geometry_encoder = nn.Sequential(
                nn.Linear(7, self.token_dim),
                nn.SiLU(),
                nn.Linear(self.token_dim, self.token_dim),
                nn.LayerNorm(self.token_dim),
            )
        else:
            self.geometry_position_scale = None
            self.geometry_encoder = None
        if self.rebuild_action_tokens:
            self.action_visual_projection = nn.Linear(
                self.input_dim, self.token_dim
            )
            self.action_token_embedding = nn.Parameter(
                torch.randn(self.num_tokens, self.token_dim) * 0.02
            )
            self.action_text_projection = nn.Linear(
                self.text_dim, self.token_dim
            )
            self.action_semantic_encoder = nn.Sequential(
                nn.LayerNorm(self.token_dim),
                nn.Linear(self.token_dim, 2 * self.token_dim),
                nn.SiLU(),
                nn.Linear(2 * self.token_dim, self.token_dim),
            )
        else:
            self.action_visual_projection = None
            self.action_token_embedding = None
            self.action_text_projection = None
            self.action_semantic_encoder = None
        if self.action_geometry_embedding_enabled:
            relative_scale = torch.as_tensor(
                config.get("relative_geometry_scale", (0.5, 0.5, 0.5)),
                dtype=torch.float32,
            )
            if relative_scale.shape != (3,) or bool((relative_scale <= 0).any()):
                raise ValueError(
                    "relative_geometry_scale must contain three positive values."
                )
            self.register_buffer(
                "relative_geometry_scale",
                relative_scale,
                persistent=True,
            )


            action_geometry_input_dim = 7 + 8 * self.num_agent_anchors
            self.action_geometry_encoder = nn.Sequential(
                nn.Linear(action_geometry_input_dim, self.token_dim),
                nn.SiLU(),
                nn.Linear(self.token_dim, self.token_dim),
                nn.LayerNorm(self.token_dim),
            )
        else:
            self.relative_geometry_scale = None
            self.action_geometry_encoder = None
        if self.semantic_reliability_enabled:


            reliability_stats_dim = (
                14 if self.semantic_reliability_feature_version == "v2" else 7
            )
            reliability_input_dim = self.token_dim + reliability_stats_dim
            reliability_hidden_dim = max(32, self.token_dim // 2)
            self.semantic_reliability_head = nn.Sequential(
                nn.LayerNorm(reliability_input_dim),
                nn.Linear(reliability_input_dim, reliability_hidden_dim),
                nn.SiLU(),
                nn.Linear(reliability_hidden_dim, 1),
            )
        else:
            self.semantic_reliability_head = None
        self.future_predictor = (
            Future3DTokenPredictor(self.token_dim, self.text_dim) if self.predict_future_tokens else None
        )
        output_size = config.get("mask_projection_size", (16, 16))
        self.mask_projector = (
            LowResolutionMaskProjectionHead(self.num_tokens, output_size) if self.mask_projection_aux else None
        )

    @classmethod
    def from_config(cls, input_dim: int, text_dim: int, config: Mapping[str, Any]) -> "TargetGeometryModule":
        return cls(input_dim=input_dim, text_dim=text_dim, config=config)

    def _attention_centers(self, probabilities: Tensor) -> Tensor:
        batch, views, height, width = probabilities.shape
        y = torch.linspace(0, 1, height, device=probabilities.device, dtype=probabilities.dtype)
        x = torch.linspace(0, 1, width, device=probabilities.device, dtype=probabilities.dtype)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        center_x = (probabilities * xx).sum(dim=(-2, -1))
        center_y = (probabilities * yy).sum(dim=(-2, -1))
        center = torch.stack((center_x, center_y), dim=-1)
        offsets = self.attention_token_offset_scale * torch.tanh(
            self.token_2d_offsets
        )
        return (center[:, :, None, :] + offsets[None, None]).clamp(0.0, 1.0)

    def _teacher_forcing_ratio(self, training_step: Optional[int]) -> float:
        if (
            not self.teacher_reference_enabled
            or training_step is None
            or self.teacher_forcing_start_ratio == self.teacher_forcing_end_ratio
        ):
            return (
                self.teacher_forcing_start_ratio
                if self.teacher_reference_enabled and training_step is not None
                else 0.0
            )
        step = int(training_step)
        if step <= self.teacher_forcing_start_step:
            return self.teacher_forcing_start_ratio
        if step >= self.teacher_forcing_end_step:
            return self.teacher_forcing_end_ratio
        span = max(
            self.teacher_forcing_end_step - self.teacher_forcing_start_step,
            1,
        )
        progress = (step - self.teacher_forcing_start_step) / span
        return (
            (1.0 - progress) * self.teacher_forcing_start_ratio
            + progress * self.teacher_forcing_end_ratio
        )

    def _semantic_reliability_ramp(self, training_step: Optional[int]) -> float:
        """Return how strongly learned semantic reliability affects routing."""

        if not self.semantic_reliability_enabled:
            return 0.0

        if training_step is None:
            return 1.0
        step = int(training_step)
        start = self.semantic_reliability_ramp_start_step
        end = self.semantic_reliability_ramp_end_step
        if step < start:
            return 0.0
        if end <= start or step >= end:
            return 1.0
        return float(step - start) / float(end - start)

    def _semantic_reliability_forward_float32(
        self,
        features: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """Run the tiny reliability head in FP32 and report valid rows."""

        if self.semantic_reliability_head is None:
            raise RuntimeError("Semantic reliability is disabled.")
        if len(self.semantic_reliability_head) != 4:
            raise RuntimeError(
                "Semantic reliability head must be LayerNorm/Linear/SiLU/Linear."
            )
        norm, hidden_linear, activation, output_linear = (
            self.semantic_reliability_head
        )
        if not (
            isinstance(norm, nn.LayerNorm)
            and isinstance(hidden_linear, nn.Linear)
            and isinstance(activation, nn.SiLU)
            and isinstance(output_linear, nn.Linear)
        ):
            raise RuntimeError(
                "Unexpected semantic reliability head module layout."
            )


        with torch.autocast(device_type=features.device.type, enabled=False):
            float_features = features.float()
            input_valid = torch.isfinite(float_features).all(
                dim=-1, keepdim=True
            )
            safe_features = torch.nan_to_num(
                float_features,
                nan=0.0,
                posinf=1e4,
                neginf=-1e4,
            ).clamp(-1e4, 1e4)
            hidden = F.layer_norm(
                safe_features,
                norm.normalized_shape,
                None if norm.weight is None else norm.weight.float(),
                None if norm.bias is None else norm.bias.float(),
                norm.eps,
            )
            hidden = F.linear(
                hidden,
                hidden_linear.weight.float(),
                None
                if hidden_linear.bias is None
                else hidden_linear.bias.float(),
            )
            hidden = F.silu(hidden)
            logits = F.linear(
                hidden,
                output_linear.weight.float(),
                None
                if output_linear.bias is None
                else output_linear.bias.float(),
            )
            output_valid = torch.isfinite(logits)
            valid = input_valid & output_valid
            safe_logits = torch.nan_to_num(
                logits,
                nan=0.0,
                posinf=80.0,
                neginf=-80.0,
            ).clamp(-80.0, 80.0)
            score = torch.sigmoid(safe_logits)
            score = torch.where(valid, score, torch.zeros_like(score))
        return score, valid

    def _semantic_teacher_target(
        self,
        *,
        routed_reference: Optional[Tensor],
        routed_reference_grid: Tensor,
        routed_reference_visible: Tensor,
        teacher_reference: Optional[Tensor],
        teacher_reference_valid: Optional[Tensor],
        target_masks: Optional[Tensor],
        target_mask_valid: Optional[Tensor],
        target_mask_confidence: Optional[Tensor],
        view_valid: Tensor,
    ) -> Tuple[Optional[Tensor], Optional[Tensor]]:
        """Score the final 3D state that is actually routed to the policy."""

        if (
            routed_reference is None
            or teacher_reference is None
            or teacher_reference_valid is None
            or target_masks is None
        ):
            return None, None
        masks = target_masks
        if masks.ndim == 6:
            masks = masks[:, :, 0]
        if masks.ndim == 4:
            masks = masks.unsqueeze(2)
        if masks.ndim != 5 or masks.shape[2] != 1:
            raise ValueError(
                "semantic reliability target masks must be [B,C,1,H,W], got "
                f"{tuple(masks.shape)}."
            )
        batch, views, _, height, width = masks.shape
        if routed_reference_grid.ndim != 4 or routed_reference_grid.shape[:2] != (
            batch,
            views,
        ):
            raise ValueError(
                "semantic teacher routed grids must be [B,C,N,2] and align "
                "with masks."
            )
        if routed_reference_grid.shape[-1] != 2:
            raise ValueError("semantic teacher routed grids must end in XY.")
        token_count = routed_reference_grid.shape[2]
        if routed_reference.shape != (batch, token_count, 3):
            raise ValueError(
                "semantic teacher routed references must be [B,N,3], got "
                f"{tuple(routed_reference.shape)}."
            )
        if routed_reference_visible.shape != (batch, views, token_count):
            raise ValueError(
                "semantic teacher routed visibility must be [B,C,N], got "
                f"{tuple(routed_reference_visible.shape)}."
            )
        detached_grid = routed_reference_grid.detach().float()
        grid_finite = torch.isfinite(detached_grid).all(dim=-1)
        safe_grid = torch.nan_to_num(
            detached_grid,
            nan=2.0,
            posinf=2.0,
            neginf=-2.0,
        )
        sample_grid = safe_grid.reshape(
            batch * views, token_count, 1, 2
        )
        mask_support = F.grid_sample(
            torch.nan_to_num(
                masks.detach().float(),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ).clamp(0.0, 1.0).reshape(
                batch * views, 1, height, width
            ),
            sample_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).reshape(batch, views, token_count)


        mask_support = torch.nan_to_num(
            mask_support,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ) * routed_reference_visible.detach().bool().float()
        eligible = view_valid.bool()
        if target_mask_valid is not None:
            mask_valid = target_mask_valid
            if mask_valid.ndim == 3:
                mask_valid = mask_valid[..., 0]
            eligible = eligible & mask_valid.to(device=eligible.device, dtype=torch.bool)
        view_weight = eligible.float()
        if target_mask_confidence is not None:
            confidence = target_mask_confidence
            if confidence.ndim == 3:
                confidence = confidence[..., 0]
            view_weight = view_weight * torch.nan_to_num(
                confidence.detach().float().to(view_weight.device),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).clamp(0.0, 1.0)
        support = (
            mask_support * view_weight[..., None]
        ).sum(dim=1) / view_weight.sum(dim=1, keepdim=True).clamp_min(1.0)
        eligible_grid_finite = torch.where(
            (view_weight > 0)[..., None],
            grid_finite,
            torch.ones_like(grid_finite),
        ).all(dim=1)


        if (
            self.teacher_visual_hull_multi_point_enabled
            and self.teacher_reference_method == "visual_hull"
        ):
            detached_routed = routed_reference.detach().float()
            detached_teacher = teacher_reference.detach().float()
            routed_valid = (
                torch.isfinite(detached_routed).all(dim=-1)
                & eligible_grid_finite
            )
            set_teacher_valid = (
                teacher_reference_valid.detach().bool()
                & torch.isfinite(detached_teacher).all(dim=-1)
            )
            (
                routed_nearest,
                routed_match_valid,
                teacher_nearest,
                teacher_match_valid,
            ) = _masked_set_nearest_distances(
                detached_routed,
                routed_valid,
                detached_teacher,
                set_teacher_valid,
            )
            routed_correctness = torch.exp(
                -routed_nearest.square()
                / (self.semantic_reliability_target_sigma ** 2)
            )
            teacher_coverage = torch.exp(
                -teacher_nearest.square()
                / (self.semantic_reliability_target_sigma ** 2)
            )
            routed_weights = routed_match_valid.float()
            coverage_weights = teacher_match_valid.float()
            supported_routed_quality = (
                routed_correctness
                * support.clamp(0.0, 1.0)
                * routed_weights
            ).sum(dim=1, keepdim=True) / routed_weights.sum(
                dim=1, keepdim=True
            ).clamp_min(1.0)
            coverage_quality = (
                teacher_coverage * coverage_weights
            ).sum(dim=1, keepdim=True) / coverage_weights.sum(
                dim=1, keepdim=True
            ).clamp_min(1.0)
            target = supported_routed_quality * coverage_quality
            valid = (
                routed_match_valid.any(dim=1, keepdim=True)
                & teacher_match_valid.any(dim=1, keepdim=True)
                & (view_weight.sum(dim=1, keepdim=True) > 0)
            )
            target = torch.nan_to_num(
                target,
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ).clamp(0.0, 1.0)
            return target, valid

        safe_routed_reference = torch.nan_to_num(
            routed_reference.detach().float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        safe_teacher_reference = torch.nan_to_num(
            teacher_reference.detach().float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        reference_error = (
            safe_routed_reference - safe_teacher_reference
        ).norm(dim=-1)
        geometric_correctness = torch.exp(
            -reference_error.square()
            / (self.semantic_reliability_target_sigma ** 2)
        )
        teacher_valid = (
            teacher_reference_valid.detach().bool()
            & torch.isfinite(routed_reference.detach().float()).all(dim=-1)
            & torch.isfinite(teacher_reference.detach().float()).all(dim=-1)
            & eligible_grid_finite
        )
        per_token = torch.where(
            teacher_valid,
            geometric_correctness * support.clamp(0.0, 1.0),
            torch.zeros_like(geometric_correctness),
        )
        weights = teacher_valid.float()
        target = (per_token * weights).sum(dim=1, keepdim=True) / weights.sum(
            dim=1, keepdim=True
        ).clamp_min(1.0)
        valid = teacher_valid.any(dim=1, keepdim=True) & (
            view_weight.sum(dim=1, keepdim=True) > 0
        )
        target = torch.nan_to_num(
            target,
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)
        return target, valid

    def _teacher_3d_reference(
        self,
        target_masks: Optional[Tensor],
        target_mask_valid: Optional[Tensor],
        target_mask_confidence: Optional[Tensor],
        camera_intrinsics_cv: Tensor,
        world_to_camera_cv: Tensor,
        camera_sizes: Tensor,
        view_valid: Tensor,
    ) -> Tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
        """Triangulate a training-only 3D teacher from foreground centroids."""

        if target_masks is None:
            return None, None, None
        masks = target_masks
        if masks.ndim == 6:
            masks = masks[:, :, 0]
        if masks.ndim == 4:
            masks = masks.unsqueeze(2)
        if masks.ndim != 5 or masks.shape[2] != 1:
            raise ValueError(
                "target_masks must be [B,C,1,H,W] or [B,C,T,1,H,W], "
                f"got {tuple(masks.shape)}."
            )
        batch, views = masks.shape[:2]
        masks = torch.nan_to_num(
            masks.to(device=camera_sizes.device, dtype=torch.float32),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)
        foreground_mass = masks.flatten(3).sum(dim=-1).squeeze(2)
        mask_valid = foreground_mass > 1e-4
        if target_mask_valid is not None:
            value = target_mask_valid
            if value.ndim == 3:
                value = value[..., 0]
            mask_valid = mask_valid & value.to(
                device=mask_valid.device, dtype=torch.bool
            )
        mask_valid = mask_valid & view_valid

        height, width = masks.shape[-2:]
        y = torch.linspace(
            0.0, 1.0, height, device=masks.device, dtype=torch.float32
        )
        x = torch.linspace(
            0.0, 1.0, width, device=masks.device, dtype=torch.float32
        )
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        weights = masks[:, :, 0]
        denominator = weights.sum(dim=(-2, -1)).clamp_min(1e-6)
        center_x = (weights * xx).sum(dim=(-2, -1)) / denominator
        center_y = (weights * yy).sum(dim=(-2, -1)) / denominator
        center = torch.stack((center_x, center_y), dim=-1)
        center = center[:, :, None, :].expand(
            batch, views, self.num_tokens, 2
        )

        native_height = camera_sizes[..., 0].unsqueeze(-1)
        native_width = camera_sizes[..., 1].unsqueeze(-1)
        pixel_xy = torch.stack(
            (
                center[..., 0] * (native_width - 1.0),
                center[..., 1] * (native_height - 1.0),
            ),
            dim=-1,
        )
        confidence = mask_valid.float()
        if target_mask_confidence is not None:
            value = target_mask_confidence
            if value.ndim == 3:
                value = value[..., 0]
            confidence = confidence * torch.nan_to_num(
                value.to(device=confidence.device, dtype=torch.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).clamp(0.0, 1.0)
        teacher, support = triangulate_rays(
            pixel_xy,
            confidence[:, :, None].expand(-1, -1, self.num_tokens),
            camera_intrinsics_cv,
            world_to_camera_cv,
            self.workspace_center,
            self.fallback_depth,
        )
        teacher_valid = (support >= 1.5) & torch.isfinite(teacher).all(dim=-1)
        return teacher, teacher_valid, center

    def _visual_hull_teacher_reference(
        self,
        target_masks: Optional[Tensor],
        target_mask_valid: Optional[Tensor],
        target_mask_confidence: Optional[Tensor],
        camera_intrinsics_cv: Tensor,
        world_to_camera_cv: Tensor,
        camera_sizes: Tensor,
        view_valid: Tensor,
    ) -> Tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
        """Find mask-consistent 3D reference labels on foreground rays."""

        if target_masks is None:
            return None, None, None
        masks = target_masks
        if masks.ndim == 6:
            masks = masks[:, :, 0]
        if masks.ndim == 4:
            masks = masks.unsqueeze(2)
        if masks.ndim != 5 or masks.shape[2] != 1:
            raise ValueError(
                "target_masks must be [B,C,1,H,W] or [B,C,T,1,H,W], "
                f"got {tuple(masks.shape)}."
            )
        masks = torch.nan_to_num(
            masks.to(device=camera_sizes.device, dtype=torch.float32),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)
        batch, views, _, mask_height, mask_width = masks.shape
        foreground = masks[:, :, 0].flatten(2).sum(dim=-1) > 1e-4
        eligible = foreground & view_valid.bool()
        if target_mask_valid is not None:
            value = target_mask_valid
            if value.ndim == 3:
                value = value[..., 0]
            eligible = eligible & value.to(
                device=eligible.device, dtype=torch.bool
            )
        confidence = eligible.float()
        if target_mask_confidence is not None:
            value = target_mask_confidence
            if value.ndim == 3:
                value = value[..., 0]
            confidence = confidence * torch.nan_to_num(
                value.to(device=confidence.device, dtype=torch.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).clamp(0.0, 1.0)


        primary_view = eligible.float().argmax(dim=1)
        seed_xy = masks.new_zeros(batch, self.teacher_ray_seeds, 2)
        seed_valid = torch.zeros(
            batch,
            self.teacher_ray_seeds,
            device=masks.device,
            dtype=torch.bool,
        )
        for batch_index in range(batch):
            view_index = int(primary_view[batch_index].item())
            indices = torch.nonzero(
                masks[batch_index, view_index, 0] > 0.01,
                as_tuple=False,
            )
            if indices.numel() == 0:
                continue
            count = min(int(indices.shape[0]), self.teacher_ray_seeds)
            positions = torch.linspace(
                0,
                indices.shape[0] - 1,
                count,
                device=indices.device,
            ).round().long()
            selected = indices[positions]
            seed_xy[batch_index, :count, 0] = (
                selected[:, 1].float() / max(mask_width - 1, 1)
            )
            seed_xy[batch_index, :count, 1] = (
                selected[:, 0].float() / max(mask_height - 1, 1)
            )
            seed_valid[batch_index, :count] = True

        batch_index = torch.arange(batch, device=masks.device)
        primary_sizes = camera_sizes[batch_index, primary_view].float()
        primary_pixels = torch.stack(
            (
                seed_xy[..., 0]
                * (primary_sizes[:, None, 1] - 1.0),
                seed_xy[..., 1]
                * (primary_sizes[:, None, 0] - 1.0),
            ),
            dim=-1,
        )
        homogeneous = torch.cat(
            (
                primary_pixels,
                torch.ones(
                    batch,
                    self.teacher_ray_seeds,
                    1,
                    device=masks.device,
                ),
            ),
            dim=-1,
        )
        inverse_intrinsics = torch.linalg.inv(
            camera_intrinsics_cv[batch_index, primary_view].float()
        )
        camera_rays = torch.einsum(
            "bij,bsj->bsi", inverse_intrinsics, homogeneous.float()
        )
        depths = torch.linspace(
            self.teacher_depth_min,
            self.teacher_depth_max,
            self.teacher_depth_candidates,
            device=masks.device,
            dtype=torch.float32,
        )
        camera_points = camera_rays[:, :, None, :] * depths[None, None, :, None]
        camera_to_world = torch.linalg.inv(
            world_to_camera_cv[batch_index, primary_view].float()
        )
        camera_points_h = torch.cat(
            (
                camera_points,
                torch.ones_like(camera_points[..., :1]),
            ),
            dim=-1,
        )
        world_candidates = torch.einsum(
            "bij,bsdj->bsdi", camera_to_world, camera_points_h
        )[..., :3]
        num_candidates = self.teacher_ray_seeds * self.teacher_depth_candidates
        world_candidates = world_candidates.reshape(
            batch, num_candidates, 3
        )
        _, candidate_grid, candidate_depth = project_world_to_views(
            world_candidates,
            camera_intrinsics_cv,
            world_to_camera_cv,
            camera_sizes,
        )
        candidate_visible = self._visibility(
            candidate_grid, candidate_depth, view_valid
        )
        sampled_masks = F.grid_sample(
            masks.reshape(batch * views, 1, mask_height, mask_width),
            candidate_grid.reshape(
                batch * views, num_candidates, 1, 2
            ).float(),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).reshape(batch, views, num_candidates)
        candidate_support = (
            sampled_masks
            * confidence[:, :, None]
            * candidate_visible.float()
        )
        eligible_weights = confidence[:, :, None]
        mean_support = candidate_support.sum(dim=1) / eligible_weights.sum(
            dim=1
        ).clamp_min(1e-6)
        per_view_support = torch.where(
            eligible[:, :, None],
            candidate_support,
            torch.ones_like(candidate_support),
        )
        min_support = per_view_support.amin(dim=1)
        candidate_score = min_support + 0.25 * mean_support
        valid_candidates = seed_valid[:, :, None].expand(
            -1, -1, self.teacher_depth_candidates
        ).reshape(batch, num_candidates)
        candidate_score = candidate_score.masked_fill(
            ~valid_candidates, -1e4
        )

        if self.teacher_visual_hull_multi_point_enabled:


            candidate_supported_views = (
                candidate_support >= self.teacher_mask_support_threshold
            ) & eligible[:, :, None]
            multi_candidate_valid = (
                valid_candidates
                & (eligible.sum(dim=1, keepdim=True) >= 2)
                & (candidate_supported_views.sum(dim=1) >= 2)
                & torch.isfinite(world_candidates).all(dim=-1)
            )
            score_by_ray = candidate_score.reshape(
                batch,
                self.teacher_ray_seeds,
                self.teacher_depth_candidates,
            )
            valid_by_ray = multi_candidate_valid.reshape(
                batch,
                self.teacher_ray_seeds,
                self.teacher_depth_candidates,
            )
            selectable_score = score_by_ray.masked_fill(
                ~valid_by_ray, -1e4
            )
            best_depth = selectable_score.argmax(dim=-1)
            best_score = selectable_score.gather(
                -1, best_depth.unsqueeze(-1)
            ).squeeze(-1)
            best_valid = valid_by_ray.gather(
                -1, best_depth.unsqueeze(-1)
            ).squeeze(-1)

            candidates_by_ray = world_candidates.reshape(
                batch,
                self.teacher_ray_seeds,
                self.teacher_depth_candidates,
                3,
            )
            best_points = candidates_by_ray.gather(
                2,
                best_depth[..., None, None].expand(-1, -1, 1, 3),
            ).squeeze(2)
            grids_by_ray = candidate_grid.reshape(
                batch,
                views,
                self.teacher_ray_seeds,
                self.teacher_depth_candidates,
                2,
            )
            best_grids = grids_by_ray.gather(
                3,
                best_depth[:, None, :, None, None].expand(
                    -1, views, -1, 1, 2
                ),
            ).squeeze(3)


            teacher = self.workspace_center.float().view(1, 1, 3).expand(
                batch, self.num_tokens, 3
            ).clone()
            teacher_valid = torch.zeros(
                batch,
                self.num_tokens,
                device=masks.device,
                dtype=torch.bool,
            )
            selected_grid = torch.zeros(
                batch,
                views,
                self.num_tokens,
                2,
                device=masks.device,
                dtype=torch.float32,
            )


            for batch_index_value in range(batch):
                available = torch.nonzero(
                    best_valid[batch_index_value], as_tuple=False
                ).flatten()
                if available.numel() == 0:
                    continue
                first_offset = best_score[batch_index_value, available].argmax()
                selected_rays = [available[first_offset]]
                selection_count = min(
                    self.num_tokens, int(available.numel())
                )
                while len(selected_rays) < selection_count:
                    selected_tensor = torch.stack(selected_rays)
                    remaining_mask = ~torch.isin(available, selected_tensor)
                    remaining = available[remaining_mask]
                    remaining_points = best_points[
                        batch_index_value, remaining
                    ]
                    chosen_points = best_points[
                        batch_index_value, selected_tensor
                    ]
                    min_distance = torch.cdist(
                        remaining_points.float().unsqueeze(0),
                        chosen_points.float().unsqueeze(0),
                    ).squeeze(0).amin(dim=-1)
                    remaining_score = best_score[
                        batch_index_value, remaining
                    ]


                    diversity_score = min_distance + 1e-4 * remaining_score
                    selected_rays.append(
                        remaining[diversity_score.argmax()]
                    )

                selected_tensor = torch.stack(selected_rays)
                count = int(selected_tensor.numel())
                teacher[batch_index_value, :count] = best_points[
                    batch_index_value, selected_tensor
                ]
                teacher_valid[batch_index_value, :count] = True
                selected_grid[batch_index_value, :, :count] = best_grids[
                    batch_index_value, :, selected_tensor
                ]

            teacher_2d = (selected_grid + 1.0) * 0.5
            return teacher, teacher_valid, teacher_2d


        selected_index = candidate_score.argmax(dim=1)
        teacher_point = world_candidates[batch_index, selected_index]
        selected_support = candidate_support.permute(0, 2, 1)[
            batch_index, selected_index
        ]
        supported_views = (
            selected_support >= self.teacher_mask_support_threshold
        ) & eligible
        teacher_valid_batch = (
            (eligible.sum(dim=1) >= 2)
            & (supported_views.sum(dim=1) >= 2)
            & torch.isfinite(teacher_point).all(dim=-1)
        )
        selected_grid = candidate_grid.permute(0, 2, 1, 3)[
            batch_index, selected_index
        ]
        teacher = teacher_point[:, None].expand(
            -1, self.num_tokens, -1
        )
        teacher_valid = teacher_valid_batch[:, None].expand(
            -1, self.num_tokens
        )
        teacher_2d = (
            (selected_grid + 1.0) * 0.5
        )[:, :, None].expand(-1, -1, self.num_tokens, -1)
        return teacher, teacher_valid, teacher_2d

    @torch.no_grad()
    def build_mask_teacher_reference(
        self,
        *,
        target_masks: Optional[Tensor],
        target_mask_valid: Optional[Tensor],
        target_mask_confidence: Optional[Tensor],
        camera_intrinsics_cv: Tensor,
        world_to_camera_cv: Tensor,
        camera_image_size: Optional[Tensor],
        view_valid: Optional[Tensor],
        method: Optional[str] = None,
    ) -> Tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
        """Build a mask-derived 3D label for an arbitrary observation time."""

        if self.mode != "target_3d":
            raise ValueError("Mask-derived 3D teachers require target_3d mode.")
        if target_masks is None:
            return None, None, None
        masks = target_masks
        if masks.ndim == 4:
            masks = masks.unsqueeze(2)
        if masks.ndim != 5 or masks.shape[2] != 1:
            raise ValueError("target_masks must be [B,C,1,H,W].")
        batch, views, _, height, width = masks.shape
        device = masks.device
        intrinsics = camera_intrinsics_cv.to(device=device, dtype=torch.float32)
        extrinsics = world_to_camera_cv.to(device=device, dtype=torch.float32)
        if intrinsics.shape != (batch, views, 3, 3):
            raise ValueError("camera_intrinsics_cv must be [B,C,3,3].")
        if extrinsics.shape != (batch, views, 4, 4):
            raise ValueError("world_to_camera_cv must be [B,C,4,4].")
        valid = _as_bool_view_mask(view_valid, batch, views, device)
        sizes = _camera_sizes(
            camera_image_size,
            batch,
            views,
            height,
            width,
            device,
        )
        selected_method = (
            self.teacher_reference_method if method is None else str(method)
        ).strip().lower()
        if selected_method == "visual_hull":
            builder = self._visual_hull_teacher_reference
        elif selected_method == "centroid_triangulation":
            builder = self._teacher_3d_reference
        else:
            raise ValueError(
                "teacher method must be visual_hull or centroid_triangulation."
            )
        return builder(
            masks,
            target_mask_valid,
            target_mask_confidence,
            intrinsics,
            extrinsics,
            sizes,
            valid,
        )

    def _add_geometry_embedding(
        self,
        tokens: Tensor,
        reference: Tensor,
        uncertainty: Tensor,
        visibility: Tensor,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        if self.geometry_encoder is None:
            return tokens, None
        normalized_xyz = (
            reference.float() - self.workspace_center.float().view(1, 1, 3)
        ) / self.geometry_position_scale.float().view(1, 1, 3)
        geometry_input = torch.cat(
            (
                normalized_xyz.clamp(-4.0, 4.0),
                uncertainty.float().clamp(0.0, 4.0),
                visibility.float().unsqueeze(-1),
            ),
            dim=-1,
        )
        embedding = self.geometry_encoder(
            geometry_input.to(dtype=tokens.dtype)
        )
        return tokens + embedding, embedding

    def _agent_positions(
        self,
        agent_position_world: Optional[Tensor],
        agent_position_valid: Optional[Tensor],
        *,
        batch: int,
        device: torch.device,
    ) -> Tuple[Tensor, Tensor]:
        """Normalize current end-effector positions to ``[B,A,3]``."""

        if agent_position_world is None:
            if self.require_agent_position:
                raise ValueError(
                    "Target3D-v2 requires agent_position_world for relative geometry."
                )
            position = self.workspace_center.float().view(1, 1, 3).expand(
                batch, self.num_agent_anchors, 3
            )
            valid = torch.zeros(
                batch, self.num_agent_anchors, dtype=torch.bool, device=device
            )
            return position.to(device=device), valid
        position = agent_position_world
        if position.ndim == 1:
            position = position.view(1, 1, 3)
        elif position.ndim == 2:
            if position.shape == (batch, 3):
                position = position[:, None]
            elif batch == 1 and position.shape == (self.num_agent_anchors, 3):
                position = position[None]
        elif position.ndim == 3 and self.num_agent_anchors == 1:

            if position.shape[1] != 1:
                position = position[:, :1]
        expected_shape = (batch, self.num_agent_anchors, 3)
        if position.shape != expected_shape:
            raise ValueError(
                "agent_position_world must resolve to "
                f"{expected_shape} (single-arm [B,3] is also accepted), got "
                f"{tuple(position.shape)}."
            )
        position = position.to(device=device, dtype=torch.float32)
        valid = torch.isfinite(position).all(dim=-1)
        if agent_position_valid is not None:
            explicit_valid = agent_position_valid
            if explicit_valid.ndim == 0:
                explicit_valid = explicit_valid.view(1, 1)
            elif explicit_valid.ndim == 1:
                if explicit_valid.shape == (batch,) and self.num_agent_anchors == 1:
                    explicit_valid = explicit_valid[:, None]
                elif batch == 1 and explicit_valid.shape == (self.num_agent_anchors,):
                    explicit_valid = explicit_valid[None]
            if explicit_valid.shape != (batch, self.num_agent_anchors):
                raise ValueError(
                    "agent_position_valid must be [B,A], got "
                    f"{tuple(explicit_valid.shape)}."
                )
            valid = valid & explicit_valid.to(device=device, dtype=torch.bool)
        fallback = self.workspace_center.float().view(1, 1, 3).expand(
            batch, self.num_agent_anchors, 3
        )
        return torch.where(valid[..., None], position, fallback), valid

    def _rebuild_policy_tokens(
        self,
        *,
        view_features: Tensor,
        text_context: Optional[Tensor],
        current_reference: Tensor,
        current_uncertainty: Tensor,
        current_visibility: Tensor,
        camera_intrinsics_cv: Tensor,
        world_to_camera_cv: Tensor,
        camera_sizes: Tensor,
        view_valid: Tensor,
        reference_2d: Tensor,
        agent_position_world: Optional[Tensor],
        agent_position_valid: Optional[Tensor],
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]:
        """Build action tokens without an action-to-reference gradient path."""

        if self.action_visual_projection is None:
            raise RuntimeError("Policy token rebuilding was not constructed.")
        batch = view_features.shape[0]
        policy_reference = (
            current_reference.detach()
            if self.detach_action_geometry
            else current_reference
        )
        policy_uncertainty = (
            current_uncertainty.detach()
            if self.detach_action_geometry
            else current_uncertainty
        )
        policy_visibility = (
            current_visibility.detach()
            if self.detach_action_geometry
            else current_visibility
        )
        _, policy_grid, policy_depth = project_world_to_views(
            policy_reference,
            camera_intrinsics_cv,
            world_to_camera_cv,
            camera_sizes,
        )
        policy_visible = self._visibility(
            policy_grid, policy_depth, view_valid
        )
        policy_maps = self.action_visual_projection(view_features).permute(
            0, 1, 4, 2, 3
        ).contiguous()
        projected_samples = self._sample_initial_tokens(
            policy_maps, policy_grid, policy_visible
        )


        anchor_grid = self._normalized_to_grid(
            reference_2d.detach()
            if self.detach_action_geometry
            else reference_2d
        )
        anchor_visible = self._visibility(anchor_grid, None, view_valid)
        anchor_samples = self._sample_initial_tokens(
            policy_maps, anchor_grid, anchor_visible
        )
        has_projected_sample = policy_visible.any(dim=1)
        visual_tokens = torch.where(
            has_projected_sample[..., None],
            projected_samples,
            anchor_samples,
        )
        tokens = self.action_token_embedding.to(view_features.dtype)[None].expand(
            batch, -1, -1
        ) + visual_tokens.to(view_features.dtype)
        if text_context is not None:
            policy_text = text_context
            if policy_text.ndim == 3:
                policy_text = policy_text.mean(dim=1)
            tokens = tokens + self.action_text_projection(policy_text).to(
                tokens.dtype
            )[:, None]
        tokens = tokens + self.action_semantic_encoder(tokens)

        agent_position, agent_valid = self._agent_positions(
            agent_position_world,
            agent_position_valid,
            batch=batch,
            device=view_features.device,
        )
        geometry_embedding = None
        if self.action_geometry_encoder is not None:
            absolute = (
                policy_reference.float()
                - self.workspace_center.float().view(1, 1, 3)
            )
            if self.geometry_position_scale is not None:
                absolute_scale = self.geometry_position_scale.float()
            else:
                absolute_scale = self.relative_geometry_scale.float()
            absolute = absolute / absolute_scale.view(1, 1, 3)
            relative = (
                policy_reference.float()[:, :, None, :]
                - agent_position[:, None, :, :]
            )
            relative_scaled = relative / self.relative_geometry_scale.float().view(
                1, 1, 1, 3
            )
            distance = relative.norm(dim=-1, keepdim=True)
            direction = F.normalize(relative, dim=-1, eps=1e-6)
            anchor_geometry = torch.cat(
                (
                    relative_scaled.clamp(-4.0, 4.0),
                    distance.clamp(0.0, 4.0),
                    direction,
                    agent_valid.float()[:, None, :, None].expand(
                        -1, self.num_tokens, -1, -1
                    ),
                ),
                dim=-1,
            ).flatten(start_dim=2)
            geometry_input = torch.cat(
                (
                    absolute.clamp(-4.0, 4.0),
                    anchor_geometry,
                    policy_uncertainty.float().clamp(0.0, 4.0),
                    policy_visibility.float().unsqueeze(-1),
                ),
                dim=-1,
            )
            geometry_embedding = self.action_geometry_encoder(
                geometry_input.to(dtype=tokens.dtype)
            )
            tokens = tokens + geometry_embedding
        return (
            tokens,
            policy_grid,
            policy_visible,
            agent_position,
            agent_valid,
            geometry_embedding,
        )

    @staticmethod
    def _normalized_to_grid(reference_2d: Tensor) -> Tensor:
        return reference_2d * 2.0 - 1.0

    def _workspace_anchors(self, batch: int, device: torch.device) -> Tensor:
        """Small token-specific anchors around the calibrated workspace center."""

        directions = F.normalize(
            self.token_2d_offsets.float(), dim=-1, eps=1e-6
        )
        offsets_xy = self.workspace_anchor_radius * directions
        offsets = F.pad(offsets_xy, (0, 1))
        return (
            self.workspace_center.float().view(1, 1, 3)
            + offsets.view(1, self.num_tokens, 3)
        ).to(device=device).expand(batch, -1, -1)

    @staticmethod
    def _visibility(grid: Tensor, depth: Optional[Tensor], view_valid: Tensor) -> Tensor:
        inside = (grid.abs() <= 1.0).all(dim=-1)
        if depth is not None:
            inside = inside & (depth > 1e-5)
        return inside & view_valid[:, :, None]

    @staticmethod
    def _sample_initial_tokens(
        feature_maps: Tensor,
        grid: Tensor,
        visible: Tensor,
    ) -> Tensor:
        """Sample each ray anchor once before optional deformable refinement."""

        batch, views, channels, _, _ = feature_maps.shape
        num_tokens = grid.shape[2]
        sampled = F.grid_sample(
            feature_maps.reshape(batch * views, channels, *feature_maps.shape[-2:]),
            grid.reshape(batch * views, num_tokens, 1, 2).to(feature_maps.dtype),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        sampled = sampled.reshape(batch, views, channels, num_tokens).permute(
            0, 1, 3, 2
        )
        weights = visible.float()
        return (sampled * weights[..., None]).sum(dim=1) / weights.sum(
            dim=1, keepdim=False
        ).clamp_min(1.0)[..., None]

    def _initial_3d_reference(
        self,
        reference_2d: Tensor,
        attention_probabilities: Tensor,
        camera_intrinsics_cv: Tensor,
        world_to_camera_cv: Tensor,
        camera_sizes: Tensor,
        view_valid: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        height = camera_sizes[..., 0].unsqueeze(-1)
        width = camera_sizes[..., 1].unsqueeze(-1)
        pixel_x = reference_2d[..., 0] * (width - 1.0)
        pixel_y = reference_2d[..., 1] * (height - 1.0)
        pixel_xy = torch.stack((pixel_x, pixel_y), dim=-1)


        confidence = view_valid[:, :, None].float()
        reference, support = triangulate_rays(
            pixel_xy,
            confidence.expand(-1, -1, self.num_tokens),
            camera_intrinsics_cv,
            world_to_camera_cv,
            self.workspace_center,
            self.fallback_depth,
        )
        return reference, support

    def _previous_reference(self, previous_target_state: Any) -> Optional[Tensor]:
        if previous_target_state is None:
            return None
        if isinstance(previous_target_state, TargetModuleOutput):
            return previous_target_state.current_reference
        if isinstance(previous_target_state, Mapping):
            return previous_target_state.get("current_reference", previous_target_state.get("reference"))
        if torch.is_tensor(previous_target_state):
            return previous_target_state
        raise TypeError("previous_target_state must be TargetModuleOutput, mapping, tensor, or None")

    @staticmethod
    def _previous_reference_validity(
        previous_target_state: Any,
    ) -> Optional[Tensor]:
        """Recover whether a carried reference was ever geometrically anchored."""

        if previous_target_state is None or torch.is_tensor(
            previous_target_state
        ):
            return None
        if isinstance(previous_target_state, TargetModuleOutput):
            return previous_target_state.auxiliary.get(
                "current_reference_geometry_valid"
            )
        if isinstance(previous_target_state, Mapping):
            direct = previous_target_state.get(
                "current_reference_geometry_valid",
                previous_target_state.get("reference_valid"),
            )
            if direct is not None:
                return direct
            auxiliary = previous_target_state.get("auxiliary")
            if isinstance(auxiliary, Mapping):
                return auxiliary.get("current_reference_geometry_valid")
            return None
        raise TypeError(
            "previous_target_state must be TargetModuleOutput, mapping, tensor, or None"
        )

    @staticmethod
    def _previous_reference_age(
        previous_target_state: Any,
    ) -> Optional[Tensor]:
        """Recover carried-state age and advance it to the current replan."""

        if previous_target_state is None or torch.is_tensor(
            previous_target_state
        ):
            return None
        if isinstance(previous_target_state, TargetModuleOutput):
            age = previous_target_state.auxiliary.get(
                "temporal_history_age"
            )
        elif isinstance(previous_target_state, Mapping):
            age = previous_target_state.get(
                "temporal_history_age",
                previous_target_state.get("history_age"),
            )
            if age is None:
                auxiliary = previous_target_state.get("auxiliary")
                if isinstance(auxiliary, Mapping):
                    age = auxiliary.get("temporal_history_age")
        else:
            raise TypeError(
                "previous_target_state must be TargetModuleOutput, mapping, "
                "tensor, or None"
            )
        if age is None:
            return None
        if not torch.is_tensor(age):
            age = torch.as_tensor(age, dtype=torch.float32)
        return age.detach().float() + 1.0

    def _temporal_curriculum_generator(
        self,
        *,
        device: torch.device,
        training_step: Optional[int],
    ) -> torch.Generator:
        """Return a rank/step-keyed generator without touching global RNG."""

        rank = (
            int(torch.distributed.get_rank())
            if torch.distributed.is_available()
            and torch.distributed.is_initialized()
            else int(os.environ.get("RANK", 0))
        )
        seed = derive_target_seed(
            self.temporal_curriculum_seed,
            rank=rank,
            global_step=0 if training_step is None else int(training_step),
            microstep=0,
            stream=55,
        )
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
        return generator

    def forward(
        self,
        view_features: Tensor,
        text_context: Optional[Tensor] = None,
        camera_intrinsics_cv: Optional[Tensor] = None,
        world_to_camera_cv: Optional[Tensor] = None,
        view_valid: Optional[Tensor] = None,
        camera_image_size: Optional[Tensor] = None,
        initial_target_mask: Optional[Tensor] = None,
        target_masks: Optional[Tensor] = None,
        target_mask_valid: Optional[Tensor] = None,
        target_mask_confidence: Optional[Tensor] = None,
        agent_position_world: Optional[Tensor] = None,
        agent_position_valid: Optional[Tensor] = None,
        previous_target_state: Any = None,
        project_masks: Optional[bool] = None,
        simulate_previous_state: bool = False,
        training_step: Optional[int] = None,
    ) -> TargetModuleOutput:
        """Lift per-view ImageWAM features into fixed-size target tokens."""

        if view_features.ndim != 5 or view_features.shape[-1] != self.input_dim:
            raise ValueError(
                f"view_features must be [B,C,H,W,{self.input_dim}], got {tuple(view_features.shape)}"
            )
        batch, views, height, width, _ = view_features.shape
        device = view_features.device
        valid = _as_bool_view_mask(view_valid, batch, views, device)
        sizes = _camera_sizes(camera_image_size, batch, views, height, width, device)
        projected_features = self.input_projection(view_features)
        if self.share_visual_projection:
            attention_logits, attention_probabilities = (
                self.attention_head.forward_projected(
                    projected_features, text_context, initial_target_mask
                )
            )
        else:
            attention_logits, attention_probabilities = self.attention_head(
                view_features, text_context, initial_target_mask
            )
        attention_probabilities = attention_probabilities * valid[:, :, None, None]
        reference_2d = self._attention_centers(attention_probabilities)

        feature_maps = projected_features.permute(0, 1, 4, 2, 3).contiguous()
        attention_maps = attention_probabilities
        tokens = self.token_embedding.to(view_features.dtype)[None].expand(batch, -1, -1)
        layer_deltas = []
        sampled_views = None
        sampled_view_visible = None
        normalized_view_weights = None
        sampled_grid = None
        final_grid = self._normalized_to_grid(reference_2d)

        if self.mode == "target_3d":
            if camera_intrinsics_cv is None or world_to_camera_cv is None:
                raise ValueError("target_3d requires camera_intrinsics_cv and world_to_camera_cv")
            if camera_intrinsics_cv.ndim == 5:
                camera_intrinsics_cv = camera_intrinsics_cv[..., 0, :, :]
            if world_to_camera_cv.ndim == 5:
                world_to_camera_cv = world_to_camera_cv[..., 0, :, :]
            camera_intrinsics_cv = camera_intrinsics_cv.to(device)
            world_to_camera_cv = world_to_camera_cv.to(device)
            workspace_anchors = self._workspace_anchors(batch, device)
            previous = self._previous_reference(previous_target_state)
            previous_geometry_valid = self._previous_reference_validity(
                previous_target_state
            )
            previous_history_age = self._previous_reference_age(
                previous_target_state
            )
            temporal_curriculum_eligible = torch.zeros(
                batch, device=device, dtype=torch.bool
            )
            temporal_curriculum_current_only = torch.zeros_like(
                temporal_curriculum_eligible
            )
            temporal_curriculum_both_valid = torch.zeros_like(
                temporal_curriculum_eligible
            )
            temporal_curriculum_bridge = torch.zeros_like(
                temporal_curriculum_eligible
            )
            temporal_curriculum_uncovered = torch.zeros_like(
                temporal_curriculum_eligible
            )
            temporal_previous_reference = workspace_anchors
            temporal_previous_age = torch.zeros(
                batch,
                self.num_tokens,
                device=device,
                dtype=torch.float32,
            )
            temporal_history_confidence = torch.zeros_like(
                temporal_previous_age
            )
            teacher_reference = None
            teacher_reference_valid = None
            teacher_reference_2d = None
            teacher_forcing_ratio = 0.0
            geometry_embedding = None
            use_legacy_previous = (
                self.temporal_reference_mode == "legacy_previous"
                and previous is not None
            )
            if use_legacy_previous:
                expected_shape = (batch, self.num_tokens, 3)
                if previous.shape != expected_shape:
                    raise ValueError(
                        f"previous reference must be {expected_shape}, got {tuple(previous.shape)}"
                    )


                previous = previous.to(device=device, dtype=torch.float32)
                has_previous = torch.isfinite(previous).all(dim=-1)
                if previous_geometry_valid is not None:
                    if previous_geometry_valid.shape != has_previous.shape:
                        raise ValueError(
                            "previous reference validity must be "
                            f"{tuple(has_previous.shape)}, got "
                            f"{tuple(previous_geometry_valid.shape)}"
                        )
                    has_previous = has_previous & previous_geometry_valid.to(
                        device=device, dtype=torch.bool
                    )
                reference = torch.where(
                    has_previous[..., None], previous, workspace_anchors
                )
                support = valid.sum(dim=1).float()[:, None].expand(
                    batch, self.num_tokens
                )
                triangulation_fallback = ~has_previous
                current_triangulated_reference = workspace_anchors
                predicted_triangulated_reference = workspace_anchors
                current_triangulation_valid = torch.zeros_like(has_previous)
                temporal_previous_valid = has_previous
                temporal_previous_weight = has_previous.float()
                temporal_previous_reference = reference
                if previous_history_age is None:
                    temporal_previous_age = has_previous.float()
                else:
                    resolved_age = previous_history_age.to(
                        device=device, dtype=torch.float32
                    )
                    if resolved_age.ndim == 0:
                        resolved_age = resolved_age.expand_as(
                            temporal_previous_age
                        )
                    elif resolved_age.shape == (batch,):
                        resolved_age = resolved_age[:, None].expand_as(
                            temporal_previous_age
                        )
                    elif resolved_age.shape == (batch, 1):
                        resolved_age = resolved_age.expand_as(
                            temporal_previous_age
                        )
                    elif resolved_age.shape != temporal_previous_age.shape:
                        raise ValueError(
                            "previous temporal_history_age must be scalar, "
                            f"[B], [B,1], or [B,N], got {tuple(resolved_age.shape)}."
                        )
                    temporal_previous_age = torch.where(
                        has_previous,
                        resolved_age,
                        torch.zeros_like(resolved_age),
                    )
                temporal_history_confidence = has_previous.float()
                temporal_reprojection_error = torch.full_like(
                    temporal_previous_weight, float("nan")
                )
            else:
                current_reference, support = self._initial_3d_reference(
                    reference_2d,
                    attention_probabilities,
                    camera_intrinsics_cv,
                    world_to_camera_cv,
                    sizes,
                    valid,
                )


                predicted_triangulated_reference = current_reference


                _, candidate_grid, candidate_depth = project_world_to_views(
                    current_reference,
                    camera_intrinsics_cv,
                    world_to_camera_cv,
                    sizes,
                )
                candidate_visible = self._visibility(
                    candidate_grid, candidate_depth, valid
                )
                available_views = valid.sum(dim=1)
                required_views = available_views.clamp(max=2)
                triangulation_visible = (
                    candidate_visible.sum(dim=1) >= required_views[:, None]
                ) & (required_views[:, None] > 0)
                current_triangulated_reference = torch.where(
                    triangulation_visible[..., None],
                    current_reference,
                    workspace_anchors,
                )
                triangulation_fallback = ~triangulation_visible
                current_triangulation_valid = triangulation_visible

                if self.teacher_reference_enabled and simulate_previous_state:
                    teacher_builder = (
                        self._visual_hull_teacher_reference
                        if self.teacher_reference_method == "visual_hull"
                        else self._teacher_3d_reference
                    )
                    (
                        teacher_reference,
                        teacher_reference_valid,
                        teacher_reference_2d,
                    ) = teacher_builder(
                        target_masks,
                        target_mask_valid,
                        target_mask_confidence,
                        camera_intrinsics_cv,
                        world_to_camera_cv,
                        sizes,
                        valid,
                    )
                    teacher_forcing_ratio = self._teacher_forcing_ratio(
                        training_step
                    )
                    if (
                        teacher_reference is not None
                        and teacher_reference_valid is not None
                        and teacher_forcing_ratio > 0
                    ):
                        forcing_reference = teacher_reference
                        forcing_valid = teacher_reference_valid
                        if (
                            self.teacher_visual_hull_multi_point_enabled
                            and self.teacher_reference_method == "visual_hull"
                        ):


                            teacher_centroid, centroid_valid = (
                                _masked_set_centroid(
                                    teacher_reference,
                                    teacher_reference_valid,
                                )
                            )
                            forcing_reference = teacher_centroid[:, None].expand_as(
                                teacher_reference
                            )
                            forcing_valid = centroid_valid[:, None].expand_as(
                                teacher_reference_valid
                            )
                        teacher_weight = (
                            forcing_valid.float()
                            * teacher_forcing_ratio
                        )
                        current_triangulated_reference = (
                            (1.0 - teacher_weight[..., None])
                            * current_triangulated_reference
                            + teacher_weight[..., None] * forcing_reference
                        )
                        current_triangulation_valid = (
                            current_triangulation_valid
                            | (
                                forcing_valid
                                & (teacher_weight > 0)
                            )
                        )

                if (
                    previous is None
                    and simulate_previous_state
                    and self.temporal_reference_mode == "fuse"
                    and self.temporal_bridge_curriculum_enabled
                ):
                    generator = self._temporal_curriculum_generator(
                        device=device,
                        training_step=training_step,
                    )


                    history_source = current_triangulated_reference.detach()
                    history_source_valid = current_triangulation_valid.detach()
                    if (
                        teacher_reference is not None
                        and teacher_reference_valid is not None
                    ):
                        finite_teacher = torch.isfinite(
                            teacher_reference.detach().float()
                        ).all(dim=-1)
                        usable_teacher = (
                            teacher_reference_valid.detach().bool()
                            & finite_teacher
                        )
                        history_source = torch.where(
                            (~history_source_valid & usable_teacher)[..., None],
                            teacher_reference.detach().float(),
                            history_source,
                        )
                        history_source_valid = (
                            history_source_valid | usable_teacher
                        )

                    current_row_valid = current_triangulation_valid.any(dim=1)
                    history_row_valid = history_source_valid.any(dim=1)
                    temporal_curriculum_eligible = history_row_valid
                    draw = torch.rand(
                        batch, device=device, generator=generator
                    )
                    current_boundary = (
                        self.temporal_curriculum_current_only_fraction
                    )
                    both_boundary = current_boundary + (
                        self.temporal_curriculum_both_valid_fraction
                    )
                    requested_current = draw < current_boundary
                    requested_both = (
                        (draw >= current_boundary) & (draw < both_boundary)
                    )
                    requested_bridge = draw >= both_boundary


                    temporal_curriculum_current_only = (
                        requested_current
                        & current_row_valid
                        & history_row_valid
                    )
                    temporal_curriculum_both_valid = (
                        requested_both
                        & current_row_valid
                        & history_row_valid
                    )
                    temporal_curriculum_bridge = (
                        history_row_valid
                        & (
                            requested_bridge
                            | (
                                (requested_current | requested_both)
                                & ~current_row_valid
                            )
                        )
                    )
                    temporal_curriculum_uncovered = ~history_row_valid
                    use_synthetic_history = (
                        temporal_curriculum_both_valid
                        | temporal_curriculum_bridge
                    )

                    noise = torch.randn(
                        history_source.shape,
                        device=device,
                        dtype=history_source.dtype,
                        generator=generator,
                    )
                    noise = (
                        noise * self.temporal_state_noise_std
                    ).clamp(
                        -self.temporal_state_noise_max,
                        self.temporal_state_noise_max,
                    )
                    synthetic_previous = history_source + noise
                    synthetic_valid = (
                        history_source_valid
                        & use_synthetic_history[:, None]
                    )
                    previous = torch.where(
                        synthetic_valid[..., None],
                        synthetic_previous,
                        torch.full_like(synthetic_previous, float("nan")),
                    )
                    previous_geometry_valid = synthetic_valid
                    previous_history_age = torch.full(
                        (batch, self.num_tokens),
                        self.temporal_curriculum_history_age,
                        device=device,
                        dtype=torch.float32,
                    )


                    bridge_tokens = temporal_curriculum_bridge[:, None].expand(
                        -1, self.num_tokens
                    )
                    current_triangulation_valid = (
                        current_triangulation_valid & ~bridge_tokens
                    )
                    current_triangulated_reference = torch.where(
                        bridge_tokens[..., None],
                        workspace_anchors,
                        current_triangulated_reference,
                    )
                    triangulation_fallback = ~current_triangulation_valid
                elif (
                    previous is None
                    and simulate_previous_state
                    and self.temporal_reference_mode == "fuse"
                    and self.temporal_state_augmentation_prob > 0
                ):
                    noise = torch.randn_like(current_triangulated_reference)
                    noise = (
                        noise * self.temporal_state_noise_std
                    ).clamp(
                        -self.temporal_state_noise_max,
                        self.temporal_state_noise_max,
                    )
                    keep_previous = (
                        torch.rand(batch, device=device)
                        < self.temporal_state_augmentation_prob
                    )
                    synthetic_previous = (
                        current_triangulated_reference.detach() + noise
                    )


                    synthetic_previous = torch.where(
                        current_triangulation_valid[..., None],
                        synthetic_previous,
                        torch.full_like(synthetic_previous, float("nan")),
                    )
                    previous = torch.where(
                        keep_previous[:, None, None],
                        synthetic_previous,
                        torch.full_like(synthetic_previous, float("nan")),
                    )
                    previous_geometry_valid = (
                        current_triangulation_valid
                        & keep_previous[:, None]
                    )

                reference = current_triangulated_reference
                temporal_previous_valid = torch.zeros(
                    batch,
                    self.num_tokens,
                    dtype=torch.bool,
                    device=device,
                )
                temporal_previous_weight = torch.zeros(
                    batch,
                    self.num_tokens,
                    dtype=torch.float32,
                    device=device,
                )
                temporal_reprojection_error = torch.full_like(
                    temporal_previous_weight, float("nan")
                )
                if (
                    self.temporal_reference_mode == "fuse"
                    and previous is not None
                ):
                    expected_shape = (batch, self.num_tokens, 3)
                    if previous.shape != expected_shape:
                        raise ValueError(
                            "previous reference must be "
                            f"{expected_shape}, got {tuple(previous.shape)}"
                        )
                    previous = previous.to(device=device, dtype=torch.float32)
                    finite_previous = torch.isfinite(previous).all(dim=-1)
                    if previous_geometry_valid is not None:
                        if previous_geometry_valid.shape != finite_previous.shape:
                            raise ValueError(
                                "previous reference validity must be "
                                f"{tuple(finite_previous.shape)}, got "
                                f"{tuple(previous_geometry_valid.shape)}"
                            )
                        finite_previous = (
                            finite_previous
                            & previous_geometry_valid.to(
                                device=device, dtype=torch.bool
                            )
                        )
                    safe_previous = torch.where(
                        finite_previous[..., None],
                        previous,
                        workspace_anchors,
                    )
                    temporal_previous_reference = safe_previous
                    if previous_history_age is None:
                        resolved_previous_age = torch.ones_like(
                            temporal_previous_age
                        )
                    else:
                        resolved_previous_age = previous_history_age.to(
                            device=device, dtype=torch.float32
                        )
                        if resolved_previous_age.ndim == 0:
                            resolved_previous_age = (
                                resolved_previous_age.expand_as(
                                    temporal_previous_age
                                )
                            )
                        elif resolved_previous_age.shape == (batch,):
                            resolved_previous_age = (
                                resolved_previous_age[:, None].expand_as(
                                    temporal_previous_age
                                )
                            )
                        elif resolved_previous_age.shape == (batch, 1):
                            resolved_previous_age = (
                                resolved_previous_age.expand_as(
                                    temporal_previous_age
                                )
                            )
                        elif (
                            resolved_previous_age.shape
                            != temporal_previous_age.shape
                        ):
                            raise ValueError(
                                "previous temporal_history_age must be scalar, "
                                f"[B], [B,1], or [B,N], got "
                                f"{tuple(resolved_previous_age.shape)}."
                            )
                    temporal_previous_age = torch.where(
                        finite_previous,
                        resolved_previous_age,
                        torch.zeros_like(resolved_previous_age),
                    )
                    _, previous_grid, previous_depth = project_world_to_views(
                        safe_previous,
                        camera_intrinsics_cv,
                        world_to_camera_cv,
                        sizes,
                    )
                    previous_visible = self._visibility(
                        previous_grid, previous_depth, valid
                    )
                    anchor_grid = self._normalized_to_grid(reference_2d)
                    reprojection_distance = (
                        previous_grid - anchor_grid
                    ).float().norm(dim=-1)
                    reprojection_weights = previous_visible.float()
                    visible_count = reprojection_weights.sum(dim=1)
                    temporal_reprojection_error = (
                        reprojection_distance * reprojection_weights
                    ).sum(dim=1) / visible_count.clamp_min(1.0)
                    temporal_previous_valid = (
                        finite_previous & (visible_count > 0)
                    )
                    visible_fraction = visible_count / valid.sum(
                        dim=1, keepdim=True
                    ).clamp_min(1).float()
                    previous_confidence = (
                        visible_fraction
                        * torch.exp(
                            -temporal_reprojection_error
                            / self.temporal_reprojection_temperature
                        )
                        * temporal_previous_valid.float()
                    )
                    temporal_history_confidence = previous_confidence
                    current_confidence = current_triangulation_valid.float()
                    confidence_sum = previous_confidence + current_confidence
                    temporal_previous_weight = (
                        previous_confidence / confidence_sum.clamp_min(1e-6)
                    ).clamp(max=self.temporal_previous_max_weight)


                    temporal_previous_weight = torch.where(
                        ~current_triangulation_valid & temporal_previous_valid,
                        torch.ones_like(temporal_previous_weight),
                        temporal_previous_weight,
                    )
                    temporal_previous_weight = torch.where(
                        current_triangulation_valid & ~temporal_previous_valid,
                        torch.zeros_like(temporal_previous_weight),
                        temporal_previous_weight,
                    )
                    reference = (
                        (1.0 - temporal_previous_weight[..., None])
                        * current_triangulated_reference
                        + temporal_previous_weight[..., None] * safe_previous
                    )

            temporal_history_used = (
                temporal_previous_valid & (temporal_previous_weight > 0)
            )
            temporal_both_valid = (
                current_triangulation_valid & temporal_history_used
            )
            temporal_history_bridge = (
                ~current_triangulation_valid & temporal_history_used
            )
            temporal_current_only = (
                current_triangulation_valid & ~temporal_history_used
            )
            temporal_both_valid_disagreement = (
                temporal_previous_reference.float()
                - current_triangulated_reference.float()
            ).norm(dim=-1)
            temporal_both_valid_disagreement = torch.where(
                temporal_both_valid,
                temporal_both_valid_disagreement,
                torch.zeros_like(temporal_both_valid_disagreement),
            )


            temporal_fused_displacement = (
                reference.float() - current_triangulated_reference.float()
            ).norm(dim=-1)
            temporal_fused_displacement = torch.where(
                temporal_both_valid,
                temporal_fused_displacement,
                torch.zeros_like(temporal_fused_displacement),
            )


            temporal_history_age = torch.where(
                temporal_history_bridge,
                temporal_previous_age,
                torch.zeros_like(temporal_previous_age),
            )


            current_reference_geometry_valid = (
                current_triangulation_valid
                | temporal_history_used
            )

            initial_reference = reference
            uncertainty = (1.0 / support.clamp_min(1.0)).unsqueeze(-1).expand(-1, -1, 3).clone()
            uncertainty = torch.where(
                (support > 0).unsqueeze(-1),
                uncertainty,
                torch.ones_like(uncertainty),
            )
            _, final_grid, depth = project_world_to_views(
                reference, camera_intrinsics_cv, world_to_camera_cv, sizes
            )
            projected_visible = self._visibility(final_grid, depth, valid)
            projected_samples = self._sample_initial_tokens(
                feature_maps, final_grid, projected_visible
            )


            anchor_grid = self._normalized_to_grid(reference_2d)
            anchor_visible = self._visibility(anchor_grid, None, valid)
            anchor_samples = self._sample_initial_tokens(
                feature_maps, anchor_grid, anchor_visible
            )
            has_projected_sample = projected_visible.any(dim=1)
            initial_samples = torch.where(
                has_projected_sample[..., None],
                projected_samples,
                anchor_samples,
            )
            tokens = tokens + initial_samples.to(tokens.dtype)
            proposal_reference_offset = torch.zeros_like(reference)
            for layer in self.layers[: self.runtime_refine_layers]:


                predicted_uncertainty = torch.sigmoid(
                    layer.predict_uncertainty(tokens).float()
                )
                uncertainty = 0.5 * uncertainty + 0.5 * predicted_uncertainty
                update_range = (
                    self.min_update_range
                    + (self.max_update_range - self.min_update_range)
                    * uncertainty
                )
                delta = update_range * torch.tanh(
                    layer.predict_reference_delta(tokens).float()
                )
                previous_reference = reference
                proposed_reference = previous_reference + delta
                total_offset = proposed_reference - initial_reference
                proposal_reference_offset = total_offset
                total_norm = total_offset.norm(dim=-1, keepdim=True)
                trust_scale = (
                    self.total_trust_radius
                    / total_norm.clamp_min(1e-8)
                ).clamp(max=1.0)
                reference = initial_reference + total_offset * trust_scale


                delta = reference - previous_reference
                layer_deltas.append(delta)
                _, grid, depth = project_world_to_views(
                    reference, camera_intrinsics_cv, world_to_camera_cv, sizes
                )
                projected_visible = self._visibility(grid, depth, valid)
                sampled_view_visible = projected_visible
                fused, sampled_views, normalized_view_weights = layer.sample(
                    grid, tokens, feature_maps, attention_maps, projected_visible
                )
                tokens = layer.update_tokens(tokens, fused)
                sampled_grid = grid
                final_grid = grid
            current_reference = reference
            reference_offset = current_reference - initial_reference
            current_uncertainty = uncertainty
            _, final_grid, depth = project_world_to_views(
                current_reference, camera_intrinsics_cv, world_to_camera_cv, sizes
            )
            final_visible = self._visibility(final_grid, depth, valid)
            current_visibility = final_visible.float().mean(dim=1)
            per_view_reference_2d = None
        else:
            per_view_reference_2d = reference_2d
            uncertainty_2d = torch.full(
                (batch, self.num_tokens, 3), 0.5, device=device, dtype=torch.float32
            )
            projected_visible = self._visibility(final_grid, None, valid)
            tokens = tokens + self._sample_initial_tokens(
                feature_maps, final_grid, projected_visible
            ).to(tokens.dtype)
            current_visibility = projected_visible.float().mean(dim=1)
            for layer in self.layers[: self.runtime_refine_layers]:
                uncertainty_2d = (
                    0.5 * uncertainty_2d
                    + 0.5 * torch.sigmoid(
                        layer.predict_uncertainty(tokens).float()
                    )
                )
                delta = 0.1 * torch.tanh(
                    layer.predict_reference_delta(tokens)[..., :2].float()
                )
                per_view_reference_2d = (
                    per_view_reference_2d + delta[:, None]
                ).clamp(0, 1)
                layer_deltas.append(F.pad(delta, (0, 1)))
                final_grid = self._normalized_to_grid(per_view_reference_2d)
                projected_visible = self._visibility(final_grid, None, valid)
                sampled_view_visible = projected_visible
                fused, sampled_views, normalized_view_weights = layer.sample(
                    final_grid,
                    tokens,
                    feature_maps,
                    attention_maps,
                    projected_visible,
                )
                tokens = layer.update_tokens(tokens, fused)
                sampled_grid = final_grid
            final_visible = self._visibility(final_grid, None, valid)
            current_visibility = final_visible.float().mean(dim=1)
            view_weights = valid.float()
            weighted = (per_view_reference_2d * view_weights[:, :, None, None]).sum(dim=1)
            weighted = weighted / view_weights.sum(dim=1).clamp_min(1.0)[:, None, None]
            current_reference = F.pad(weighted, (0, 1))
            reference_offset = torch.stack(layer_deltas, dim=1).sum(dim=1) if layer_deltas else torch.zeros_like(current_reference)
            proposal_reference_offset = reference_offset
            initial_reference = current_reference - reference_offset
            current_uncertainty = uncertainty_2d
            no_views = ~valid.any(dim=1)
            current_visibility = torch.where(
                no_views[:, None],
                torch.zeros_like(current_visibility),
                current_visibility,
            )
            current_uncertainty = torch.where(
                no_views[:, None, None],
                torch.ones_like(current_uncertainty),
                current_uncertainty,
            )

        geometry_embedding = None
        geometry_tokens = tokens
        action_geometry_embedding = None
        action_policy_grid = None
        action_policy_visible = None
        agent_position = None
        resolved_agent_position_valid = None
        if self.mode == "target_3d":
            geometry_tokens, geometry_embedding = self._add_geometry_embedding(
                geometry_tokens,
                current_reference,
                current_uncertainty,
                current_visibility,
            )
            tokens = geometry_tokens
            if self.rebuild_action_tokens:
                (
                    tokens,
                    action_policy_grid,
                    action_policy_visible,
                    agent_position,
                    resolved_agent_position_valid,
                    action_geometry_embedding,
                ) = self._rebuild_policy_tokens(
                    view_features=view_features,
                    text_context=text_context,
                    current_reference=current_reference,
                    current_uncertainty=current_uncertainty,
                    current_visibility=current_visibility,
                    camera_intrinsics_cv=camera_intrinsics_cv,
                    world_to_camera_cv=world_to_camera_cv,
                    camera_sizes=sizes,
                    view_valid=valid,
                    reference_2d=reference_2d,
                    agent_position_world=agent_position_world,
                    agent_position_valid=agent_position_valid,
                )

        semantic_reliability_score = None
        semantic_reliability_routed_score = None
        semantic_reliability_input_valid = None
        semantic_reliability_target = None
        semantic_reliability_target_valid = None
        semantic_reliability_ramp = 0.0
        if self.semantic_reliability_head is not None:
            pooled_target = tokens.float().mean(dim=1)
            descriptor_agreement_mean = torch.zeros(
                batch, 1, device=device, dtype=torch.float32
            )
            descriptor_agreement_min = torch.zeros_like(
                descriptor_agreement_mean
            )
            descriptor_agreement_std = torch.zeros_like(
                descriptor_agreement_mean
            )
            if sampled_views is None or sampled_view_visible is None:
                cross_view_agreement = torch.zeros(
                    batch, 1, device=device, dtype=torch.float32
                )
            else:
                descriptors = F.normalize(sampled_views.float(), dim=-1, eps=1e-6)
                descriptor_weight = sampled_view_visible.float()
                descriptor_mean = (
                    descriptors * descriptor_weight[..., None]
                ).sum(dim=1) / descriptor_weight.sum(dim=1, keepdim=False)[
                    ..., None
                ].clamp_min(1.0)
                disagreement = (
                    (descriptors - descriptor_mean[:, None]).square().mean(dim=-1)
                    * descriptor_weight
                ).sum(dim=(1, 2)) / descriptor_weight.sum(dim=(1, 2)).clamp_min(1.0)
                cross_view_agreement = torch.exp(-disagreement)[:, None]
                descriptor_center = F.normalize(
                    descriptor_mean, dim=-1, eps=1e-6
                )
                descriptor_cosine = (
                    descriptors * descriptor_center[:, None]
                ).sum(dim=-1)
                descriptor_count = descriptor_weight.sum(dim=1)
                per_token_agreement = (
                    (0.5 + 0.5 * descriptor_cosine) * descriptor_weight
                ).sum(dim=1) / descriptor_count.clamp_min(1.0)
                multi_view_token = descriptor_count >= 2.0
                multi_view_weight = multi_view_token.float()
                multi_view_count = multi_view_weight.sum(
                    dim=1, keepdim=True
                )
                descriptor_agreement_mean = (
                    per_token_agreement * multi_view_weight
                ).sum(dim=1, keepdim=True) / multi_view_count.clamp_min(1.0)
                descriptor_agreement_min = torch.where(
                    multi_view_token,
                    per_token_agreement,
                    torch.ones_like(per_token_agreement),
                ).amin(dim=1, keepdim=True)
                descriptor_agreement_min = torch.where(
                    multi_view_count > 0,
                    descriptor_agreement_min,
                    torch.zeros_like(descriptor_agreement_min),
                )
                descriptor_agreement_variance = (
                    (
                        (per_token_agreement - descriptor_agreement_mean).square()
                        * multi_view_weight
                    ).sum(dim=1, keepdim=True)
                    / multi_view_count.clamp_min(1.0)
                )


                descriptor_agreement_std = (
                    descriptor_agreement_variance.clamp_min(1e-12).sqrt()
                )
            trust_margin = 1.0 - (
                reference_offset.float().norm(dim=-1) / self.total_trust_radius
            ).clamp(0.0, 1.0).mean(dim=1, keepdim=True)
            semantic_stats = torch.cat(
                (
                    current_visibility.float().mean(dim=1, keepdim=True),
                    torch.exp(
                        -current_uncertainty.float().mean(dim=(1, 2), keepdim=False)
                    )[:, None],
                    current_triangulation_valid.float().mean(dim=1, keepdim=True),
                    trust_margin,
                    cross_view_agreement,
                    temporal_previous_weight.float().mean(dim=1, keepdim=True),
                    valid.float().mean(dim=1, keepdim=True),
                ),
                dim=-1,
            )
            if self.semantic_reliability_feature_version == "v2":
                attention_float = attention_probabilities.float().clamp_min(0.0)
                pixel_count = int(attention_float.shape[-2] * attention_float.shape[-1])
                view_weight = valid.float()
                view_denominator = view_weight.sum(dim=1, keepdim=True).clamp_min(1.0)
                peak = attention_float.amax(dim=(-2, -1))
                attention_peak_strength = (
                    (peak * pixel_count - 1.0) / max(pixel_count - 1, 1)
                ).clamp(0.0, 1.0)
                attention_peak_strength = (
                    attention_peak_strength * view_weight
                ).sum(dim=1, keepdim=True) / view_denominator
                entropy = -(
                    attention_float
                    * attention_float.clamp_min(1e-8).log()
                ).sum(dim=(-2, -1))
                entropy = entropy / max(math.log(max(pixel_count, 2)), 1e-6)
                attention_concentration = (
                    (1.0 - entropy).clamp(0.0, 1.0) * view_weight
                ).sum(dim=1, keepdim=True) / view_denominator

                anchor_grid = self._normalized_to_grid(reference_2d)
                reprojection_distance = (
                    final_grid.float() - anchor_grid.float()
                ).norm(dim=-1)
                reprojection_weight = final_visible.float()
                reference_reprojection_agreement = (
                    torch.exp(
                        -reprojection_distance
                        / self.temporal_reprojection_temperature
                    )
                    * reprojection_weight
                ).sum(dim=(1, 2), keepdim=False)[:, None] / reprojection_weight.sum(
                    dim=(1, 2), keepdim=False
                ).clamp_min(1.0)[:, None]

                history_weight = temporal_previous_valid.float()
                history_error = torch.nan_to_num(
                    temporal_reprojection_error.float(),
                    nan=float("inf"),
                    posinf=float("inf"),
                    neginf=float("inf"),
                )
                history_agreement = (
                    torch.exp(
                        -history_error / self.temporal_reprojection_temperature
                    )
                    * history_weight
                ).sum(dim=1, keepdim=True) / history_weight.sum(
                    dim=1, keepdim=True
                ).clamp_min(1.0)
                semantic_stats = torch.cat(
                    (
                        semantic_stats,
                        descriptor_agreement_mean,
                        descriptor_agreement_min,
                        descriptor_agreement_std,
                        attention_peak_strength,
                        attention_concentration,
                        reference_reprojection_agreement,
                        history_agreement,
                    ),
                    dim=-1,
                )
            reliability_features = torch.cat(
                (pooled_target, semantic_stats), dim=-1
            )
            if os.environ.get(
                "TARGET3D_DEBUG_FINITE", ""
            ).strip().lower() in {"1", "true", "yes", "on"}:
                debug_tensors = {
                    "view_features": view_features,
                    "tokens": tokens,
                    "pooled_target": pooled_target,
                    "semantic_stats": semantic_stats,
                    "attention_probabilities": attention_probabilities,
                    "current_reference": current_reference,
                    "current_uncertainty": current_uncertainty,
                    "sampled_views": sampled_views,
                    "reliability_features": reliability_features,
                }
                failures = []
                for name, value in debug_tensors.items():
                    if value is None or not value.is_floating_point():
                        continue
                    finite = torch.isfinite(value.float())
                    if not bool(finite.all().item()):
                        failures.append(
                            f"{name}: nonfinite={int((~finite).sum().item())}/"
                            f"{value.numel()} shape={tuple(value.shape)}"
                        )
                if failures:
                    raise FloatingPointError(
                        "Non-finite Target3D reliability inputs at "
                        f"training_step={training_step}: "
                        + "; ".join(failures)
                    )
            if self.semantic_reliability_detach_features:
                reliability_features = reliability_features.detach()
            (
                semantic_reliability_score,
                semantic_reliability_input_valid,
            ) = self._semantic_reliability_forward_float32(
                reliability_features
            )
            if os.environ.get(
                "TARGET3D_DEBUG_FINITE", ""
            ).strip().lower() in {"1", "true", "yes", "on"} and not bool(
                torch.isfinite(semantic_reliability_score).all().item()
            ):
                raise FloatingPointError(
                    "The Target3D semantic reliability head produced a "
                    "non-finite score from finite checked inputs."
                )
            semantic_reliability_ramp = self._semantic_reliability_ramp(
                training_step
            )
            semantic_reliability_routed_score = (
                1.0
                + semantic_reliability_ramp
                * (semantic_reliability_score - 1.0)
            ).clamp(0.0, 1.0)
            semantic_reliability_routed_score = torch.where(
                semantic_reliability_input_valid,
                semantic_reliability_routed_score,
                torch.zeros_like(semantic_reliability_routed_score),
            )
            (
                semantic_reliability_target,
                semantic_reliability_target_valid,
            ) = self._semantic_teacher_target(
                routed_reference=current_reference,
                routed_reference_grid=final_grid,
                routed_reference_visible=final_visible,
                teacher_reference=teacher_reference,
                teacher_reference_valid=teacher_reference_valid,
                target_masks=target_masks,
                target_mask_valid=target_mask_valid,
                target_mask_confidence=target_mask_confidence,
                view_valid=valid,
            )
            if semantic_reliability_target_valid is not None:
                semantic_reliability_target_valid = (
                    semantic_reliability_target_valid
                    & semantic_reliability_input_valid
                )

        future_tokens = None
        future_reference = None
        if (
            self.future_predictor is not None
            and self.runtime_predict_future_tokens
        ):
            future_tokens, future_reference = self.future_predictor(
                tokens, current_reference, text_context
            )

        do_project = self.training if project_masks is None else bool(project_masks)
        projected_masks = None
        future_grid = None
        future_visible = None
        future_depth = None
        if do_project:
            if self.mask_projector is not None:
                projected_masks = {}
                current_visible_views = self._visibility(
                    final_grid,
                    None if self.mode == "target_2d" else depth,
                    valid,
                )
                projected_masks["current"] = self.mask_projector(
                    final_grid,
                    current_visible_views,
                )
            if future_reference is not None:
                if self.mode == "target_3d":
                    _, future_grid, future_depth = project_world_to_views(
                        future_reference,
                        camera_intrinsics_cv,
                        world_to_camera_cv,
                        sizes,
                    )
                    future_visible = self._visibility(future_grid, future_depth, valid)
                else:


                    displacement = future_reference[..., :2] - current_reference[..., :2]
                    future_ref_2d = (per_view_reference_2d + displacement[:, None]).clamp(0, 1)
                    future_grid = self._normalized_to_grid(future_ref_2d)
                    future_visible = self._visibility(future_grid, None, valid)
                if projected_masks is not None:
                    projected_masks["future"] = self.mask_projector(
                        future_grid,
                        future_visible,
                    )

        no_valid_views = ~valid.any(dim=1)
        current_visibility = torch.where(
            no_valid_views[:, None], torch.zeros_like(current_visibility), current_visibility
        )
        current_uncertainty = torch.where(
            no_valid_views[:, None, None],
            torch.ones_like(current_uncertainty),
            current_uncertainty,
        )
        auxiliary: Dict[str, Tensor] = {
            "attention_logits": attention_logits,
            "attention_probabilities": attention_probabilities,
            "projected_grid": final_grid,
            "projected_visible": self._visibility(
                final_grid, None if self.mode == "target_2d" else depth, valid
            ),
            "view_valid": valid,
            "reference_delta": (
                torch.stack(layer_deltas, dim=1)
                if layer_deltas
                else current_reference.new_zeros(batch, 0, self.num_tokens, 3)
            ),
            "camera_image_size": sizes,
            "initial_reference": initial_reference,
            "reference_offset": reference_offset,
            "reference_proposal_offset": proposal_reference_offset,
            "predicted_reference_2d": reference_2d,
            "geometry_tokens": geometry_tokens,
        }
        if sampled_views is not None:
            auxiliary["sampled_view_features"] = sampled_views
            auxiliary["sampled_grid"] = sampled_grid
        if sampled_view_visible is not None:
            auxiliary["sampled_view_visible"] = sampled_view_visible
        if normalized_view_weights is not None:
            auxiliary["normalized_view_weights"] = normalized_view_weights
        if future_grid is not None:
            auxiliary["future_projected_grid"] = future_grid
            auxiliary["future_projected_visible"] = future_visible
        if self.mode == "target_3d":
            auxiliary["camera_intrinsics_cv"] = camera_intrinsics_cv
            auxiliary["world_to_camera_cv"] = world_to_camera_cv
            auxiliary["projected_depth"] = depth
            auxiliary["triangulation_fallback"] = triangulation_fallback
            auxiliary["predicted_triangulated_reference"] = (
                predicted_triangulated_reference
            )
            auxiliary["current_triangulated_reference"] = (
                current_triangulated_reference
            )
            auxiliary["current_triangulation_valid"] = (
                current_triangulation_valid
            )
            auxiliary["current_reference_geometry_valid"] = (
                current_reference_geometry_valid
            )
            auxiliary["total_trust_radius_m"] = torch.full(
                (batch,),
                float(self.total_trust_radius),
                device=device,
                dtype=torch.float32,
            )
            auxiliary["temporal_previous_valid"] = temporal_previous_valid
            auxiliary["temporal_previous_weight"] = temporal_previous_weight
            auxiliary["temporal_reprojection_error"] = (
                temporal_reprojection_error
            )
            auxiliary["temporal_history_confidence"] = (
                temporal_history_confidence
            )
            auxiliary["temporal_previous_reference"] = (
                temporal_previous_reference
            )
            auxiliary["temporal_previous_age"] = temporal_previous_age
            auxiliary["temporal_both_valid"] = temporal_both_valid
            auxiliary["temporal_history_bridge"] = temporal_history_bridge
            auxiliary["temporal_current_only"] = temporal_current_only
            auxiliary["temporal_both_valid_disagreement_m"] = (
                temporal_both_valid_disagreement
            )
            auxiliary["temporal_fused_displacement_m"] = (
                temporal_fused_displacement
            )
            auxiliary["temporal_history_age"] = temporal_history_age
            auxiliary["temporal_curriculum_enabled"] = torch.full(
                (batch,),
                self.temporal_bridge_curriculum_enabled,
                device=device,
                dtype=torch.bool,
            )
            auxiliary["temporal_curriculum_eligible"] = (
                temporal_curriculum_eligible
            )
            auxiliary["temporal_curriculum_current_only"] = (
                temporal_curriculum_current_only
            )
            auxiliary["temporal_curriculum_both_valid"] = (
                temporal_curriculum_both_valid
            )
            auxiliary["temporal_curriculum_bridge"] = (
                temporal_curriculum_bridge
            )
            auxiliary["temporal_curriculum_uncovered"] = (
                temporal_curriculum_uncovered
            )
            auxiliary["temporal_reference_drift"] = (
                initial_reference - current_triangulated_reference
            ).float().norm(dim=-1)
            auxiliary["teacher_forcing_ratio"] = torch.full(
                (batch,),
                float(teacher_forcing_ratio),
                device=device,
                dtype=torch.float32,
            )
            if teacher_reference is not None:
                auxiliary["teacher_reference"] = teacher_reference
                auxiliary["teacher_reference_valid"] = (
                    teacher_reference_valid
                )
                auxiliary["teacher_reference_2d"] = teacher_reference_2d
                if (
                    self.teacher_visual_hull_multi_point_enabled
                    and self.teacher_reference_method == "visual_hull"
                ):


                    auxiliary["teacher_reference_set_matching_enabled"] = (
                        torch.ones(
                            batch,
                            device=device,
                            dtype=torch.bool,
                        )
                    )
            if geometry_embedding is not None:
                auxiliary["geometry_embedding_norm"] = (
                    geometry_embedding.float().norm(dim=-1)
                )
            if action_policy_grid is not None:
                auxiliary["action_policy_grid"] = action_policy_grid
                auxiliary["action_policy_visible"] = action_policy_visible
            if action_geometry_embedding is not None:
                auxiliary["action_geometry_embedding_norm"] = (
                    action_geometry_embedding.float().norm(dim=-1)
                )
            if agent_position is not None:
                auxiliary["agent_position_world"] = agent_position
                auxiliary["agent_position_valid"] = resolved_agent_position_valid
            offset_ratio = (
                reference_offset.float().norm(dim=-1)
                / self.total_trust_radius
            ).clamp(0.0, 1.0)
            auxiliary["trust_region_ratio"] = offset_ratio
            auxiliary["reference_regularization_offset"] = (
                proposal_reference_offset / self.total_trust_radius
            )
            boundary_confidence = 1.0 - (
                1.0 - self.trust_boundary_kv_confidence
            ) * offset_ratio
            raw_fallback_confidence = torch.where(
                triangulation_fallback,
                torch.full_like(
                    boundary_confidence, self.fallback_kv_confidence
                ),
                torch.ones_like(boundary_confidence),
            )
            if self.temporal_history_confidence_enabled:
                history_confidence = torch.nan_to_num(
                    temporal_history_confidence.float(),
                    nan=0.0,
                    posinf=1.0,
                    neginf=0.0,
                ).clamp(0.0, 1.0)
                reference_source_confidence = torch.where(
                    temporal_history_bridge,
                    history_confidence,
                    raw_fallback_confidence,
                )
                history_confidence_used = temporal_history_bridge
            else:
                reference_source_confidence = raw_fallback_confidence
                history_confidence_used = torch.zeros_like(
                    temporal_history_bridge
                )
            auxiliary["target_kv_history_confidence_used"] = (
                history_confidence_used
            )
            auxiliary["target_kv_reference_source_confidence"] = (
                reference_source_confidence
            )
            auxiliary["target_kv_confidence"] = (
                boundary_confidence * reference_source_confidence
            )
            if semantic_reliability_score is not None:
                auxiliary["semantic_reliability_score"] = (
                    semantic_reliability_score
                )
                auxiliary["semantic_reliability_input_valid"] = (
                    semantic_reliability_input_valid
                )
                auxiliary["semantic_reliability_routed_score"] = (
                    semantic_reliability_routed_score
                )
                auxiliary["semantic_reliability_ramp"] = torch.full(
                    (batch, 1),
                    float(semantic_reliability_ramp),
                    device=device,
                    dtype=torch.float32,
                )
                if semantic_reliability_target is not None:
                    auxiliary["semantic_reliability_target"] = (
                        semantic_reliability_target
                    )
                    auxiliary["semantic_reliability_target_valid"] = (
                        semantic_reliability_target_valid
                    )
            if future_depth is not None:
                auxiliary["future_projected_depth"] = future_depth

        return TargetModuleOutput(
            current_tokens=tokens,
            current_reference=current_reference,
            current_uncertainty=current_uncertainty,
            current_visibility=current_visibility,
            future_tokens=future_tokens,
            future_reference=future_reference,
            projected_masks=projected_masks,
            auxiliary=auxiliary,
        )


def _differentiable_zero(output: TargetModuleOutput) -> Tensor:
    zero = output.current_tokens.sum() * 0.0
    geometry_tokens = output.auxiliary.get("geometry_tokens")
    if geometry_tokens is not None:


        zero = zero + geometry_tokens.sum() * 0.0
    return zero


def _mask_loss(
    prediction: Tensor,
    target: Tensor,
    valid: Optional[Tensor],
    *,
    global_masked_mean_enabled: bool = False,
) -> Tensor:
    if target.ndim == 6:
        target = target[:, :, 0]
    if target.ndim == 4:
        target = target.unsqueeze(2)
    target = F.interpolate(
        target.flatten(0, 1).float(),
        size=prediction.shape[-2:],
        mode="nearest",
    ).reshape_as(prediction)


    target = torch.nan_to_num(target, nan=0.0, posinf=1.0, neginf=0.0).clamp(
        0.0, 1.0
    )
    per_pixel = F.binary_cross_entropy(prediction.float().clamp(1e-5, 1 - 1e-5), target, reduction="none")
    per_view_bce = per_pixel.mean(dim=(-3, -2, -1))
    intersection = (prediction.float() * target).sum(dim=(-3, -2, -1))
    denominator = prediction.float().sum(dim=(-3, -2, -1)) + target.sum(dim=(-3, -2, -1))
    per_view_dice = 1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)
    if valid is None:
        weights = torch.ones_like(per_view_bce)
    else:
        if valid.ndim == 3:
            valid = valid[..., 0]
        weights = valid.float()
    return ddp_global_weighted_mean(
        per_view_bce + per_view_dice,
        weights,
        enabled=global_masked_mean_enabled,
    )


class TargetGeometryLoss(nn.Module):
    """Auxiliary losses for target-centric geometry training."""

    def __init__(
        self,
        repulsion_distance: float = 0.1,
        mask_distance_size: Sequence[int] = (32, 32),
        mask_foreground_threshold: float = 0.01,
        cross_view_mask_radius: float = 0.20,
        teacher_reference_scale: float = 0.05,
        teacher_projection_scale: float = 0.05,
        teacher_projection_sigma: float = 0.06,
        semantic_reliability_low_threshold: float = 0.25,
        semantic_reliability_high_threshold: float = 0.60,
        semantic_reliability_low_weight: float = 1.0,
        semantic_reliability_middle_weight: float = 1.0,
        semantic_reliability_high_weight: float = 1.0,
        semantic_reliability_ranking_margin: float = 0.15,
        semantic_reliability_ranking_min_delta: float = 0.25,
        global_masked_mean_enabled: bool = False,
    ):
        super().__init__()
        self.repulsion_distance = float(repulsion_distance)
        self.mask_distance_size = (
            int(mask_distance_size[0]),
            int(mask_distance_size[1]),
        )
        self.mask_foreground_threshold = float(mask_foreground_threshold)
        self.cross_view_mask_radius = float(cross_view_mask_radius)
        self.teacher_reference_scale = float(teacher_reference_scale)
        self.teacher_projection_scale = float(teacher_projection_scale)
        self.teacher_projection_sigma = float(teacher_projection_sigma)
        self.semantic_reliability_low_threshold = float(
            semantic_reliability_low_threshold
        )
        self.semantic_reliability_high_threshold = float(
            semantic_reliability_high_threshold
        )
        self.semantic_reliability_low_weight = float(
            semantic_reliability_low_weight
        )
        self.semantic_reliability_middle_weight = float(
            semantic_reliability_middle_weight
        )
        self.semantic_reliability_high_weight = float(
            semantic_reliability_high_weight
        )
        self.semantic_reliability_ranking_margin = float(
            semantic_reliability_ranking_margin
        )
        self.semantic_reliability_ranking_min_delta = float(
            semantic_reliability_ranking_min_delta
        )
        self.global_masked_mean_enabled = bool(global_masked_mean_enabled)
        if min(self.mask_distance_size) <= 0:
            raise ValueError("mask_distance_size entries must be positive.")
        if not 0.0 <= self.mask_foreground_threshold <= 1.0:
            raise ValueError("mask_foreground_threshold must be in [0,1].")
        if self.cross_view_mask_radius < 0:
            raise ValueError("cross_view_mask_radius must be non-negative.")
        if self.teacher_reference_scale <= 0:
            raise ValueError("teacher_reference_scale must be positive.")
        if self.teacher_projection_scale <= 0:
            raise ValueError("teacher_projection_scale must be positive.")
        if self.teacher_projection_sigma <= 0:
            raise ValueError("teacher_projection_sigma must be positive.")
        if not (
            0.0
            <= self.semantic_reliability_low_threshold
            < self.semantic_reliability_high_threshold
            <= 1.0
        ):
            raise ValueError(
                "semantic reliability thresholds must satisfy "
                "0 <= low < high <= 1."
            )
        if min(
            self.semantic_reliability_low_weight,
            self.semantic_reliability_middle_weight,
            self.semantic_reliability_high_weight,
        ) <= 0:
            raise ValueError("semantic reliability bin weights must be positive.")
        if self.semantic_reliability_ranking_margin < 0:
            raise ValueError("semantic reliability ranking margin must be non-negative.")
        if not 0.0 <= self.semantic_reliability_ranking_min_delta <= 1.0:
            raise ValueError(
                "semantic reliability ranking min delta must be in [0,1]."
            )

    def _weighted_mean(self, values: Tensor, weights: Tensor) -> Tensor:
        return ddp_global_weighted_mean(
            values,
            weights,
            enabled=self.global_masked_mean_enabled,
        )

    def _attention_mask_alignment_loss(
        self,
        output: TargetModuleOutput,
        masks: Optional[Tensor],
        mask_valid: Optional[Tensor],
        mask_confidence: Optional[Tensor],
        zero: Tensor,
    ) -> Tensor:
        logits = output.auxiliary.get("attention_logits")
        probabilities = output.auxiliary.get("attention_probabilities")
        if logits is None or probabilities is None or masks is None:
            return zero
        if masks.ndim == 6:
            masks = masks[:, :, 0]
        if masks.ndim == 4:
            masks = masks.unsqueeze(2)
        batch, views = logits.shape[:2]
        if masks.ndim != 5 or tuple(masks.shape[:2]) != (batch, views):
            raise ValueError(
                "attention mask supervision must align with [B,C], got "
                f"{tuple(masks.shape)} and {(batch, views)}."
            )
        target = F.interpolate(
            masks.reshape(batch * views, 1, *masks.shape[-2:]).float(),
            size=logits.shape[-2:],
            mode="area",
        ).reshape(batch, views, *logits.shape[-2:]).clamp(0.0, 1.0)
        eligible = output.auxiliary["view_valid"].bool()
        if mask_valid is not None:
            if mask_valid.ndim == 3:
                mask_valid = mask_valid[..., 0]
            eligible = eligible & mask_valid.to(
                device=eligible.device, dtype=torch.bool
            )
        eligible = eligible & (target.flatten(2).sum(dim=-1) > 1e-4)
        weights = eligible.float()
        if mask_confidence is not None:
            if mask_confidence.ndim == 3:
                mask_confidence = mask_confidence[..., 0]
            weights = weights * torch.nan_to_num(
                mask_confidence.to(device=weights.device, dtype=torch.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).clamp(0.0, 1.0)

        prediction = torch.sigmoid(logits.float())
        bce = F.binary_cross_entropy_with_logits(
            logits.float(), target, reduction="none"
        )
        positive_fraction = target.mean(dim=(-2, -1), keepdim=True)
        positive_weight = (
            0.5 / positive_fraction.clamp_min(1e-3)
        ).clamp(max=20.0)
        negative_weight = 0.5 / (1.0 - positive_fraction).clamp_min(1e-3)
        pixel_weight = (
            target * positive_weight + (1.0 - target) * negative_weight
        )
        focal = (
            bce
            * pixel_weight
            * (
                target * (1.0 - prediction).square()
                + (1.0 - target) * prediction.square()
            )
        ).mean(dim=(-2, -1))
        intersection = (prediction * target).sum(dim=(-2, -1))
        dice = 1.0 - (
            2.0 * intersection + 1.0
        ) / (
            prediction.sum(dim=(-2, -1))
            + target.sum(dim=(-2, -1))
            + 1.0
        )
        foreground_mass = (
            probabilities.float() * target
        ).sum(dim=(-2, -1)).clamp_min(1e-6)
        mass_loss = -foreground_mass.log()
        per_view = focal + dice + 0.5 * mass_loss
        return self._weighted_mean(per_view, weights) + zero

    def _teacher_reference_loss(
        self,
        output: TargetModuleOutput,
        zero: Tensor,
    ) -> Tensor:
        predicted = output.auxiliary.get("predicted_triangulated_reference")
        teacher = output.auxiliary.get("teacher_reference")
        valid = output.auxiliary.get("teacher_reference_valid")
        if predicted is None or teacher is None or valid is None:
            return zero
        predicted_float = predicted.float()
        teacher_float = teacher.detach().float()
        if "teacher_reference_set_matching_enabled" in output.auxiliary:


            predicted_centroid, predicted_centroid_valid = (
                _masked_set_centroid(
                    predicted_float,
                    torch.isfinite(predicted_float).all(dim=-1),
                )
            )
            teacher_centroid, teacher_centroid_valid = _masked_set_centroid(
                teacher_float,
                valid.detach().bool(),
            )
            per_coordinate = F.smooth_l1_loss(
                predicted_centroid / self.teacher_reference_scale,
                teacher_centroid / self.teacher_reference_scale,
                beta=0.2,
                reduction="none",
            ).mean(dim=-1)
            weights = (
                predicted_centroid_valid & teacher_centroid_valid
            ).float()
            return self._weighted_mean(per_coordinate, weights) + zero

        finite = torch.isfinite(predicted_float).all(dim=-1) & torch.isfinite(
            teacher_float
        ).all(dim=-1)
        safe_predicted = torch.nan_to_num(
            predicted_float,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        safe_teacher = torch.nan_to_num(
            teacher_float,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        per_coordinate = F.smooth_l1_loss(
            safe_predicted / self.teacher_reference_scale,
            safe_teacher / self.teacher_reference_scale,
            beta=0.2,
            reduction="none",
        ).mean(dim=-1)
        weights = (valid.bool() & finite).float()
        return self._weighted_mean(per_coordinate, weights) + zero

    def _teacher_reference_set_matching_loss(
        self,
        output: TargetModuleOutput,
        zero: Tensor,
    ) -> Tensor:
        """Match final deformable references to an unordered teacher set."""

        if "teacher_reference_set_matching_enabled" not in output.auxiliary:
            return zero
        teacher = output.auxiliary.get("teacher_reference")
        teacher_valid = output.auxiliary.get("teacher_reference_valid")
        if teacher is None or teacher_valid is None:
            return zero
        predicted = output.current_reference.float()
        predicted_valid = torch.isfinite(predicted).all(dim=-1)
        explicit_geometry_valid = output.auxiliary.get(
            "current_reference_geometry_valid"
        )
        if explicit_geometry_valid is not None:
            if explicit_geometry_valid.shape != predicted_valid.shape:
                raise ValueError(
                    "current_reference_geometry_valid must align with final "
                    f"references, got {tuple(explicit_geometry_valid.shape)} "
                    f"and {tuple(predicted_valid.shape)}."
                )
            predicted_valid = (
                predicted_valid & explicit_geometry_valid.detach().bool()
            )
        (
            predicted_nearest,
            predicted_match_valid,
            teacher_nearest,
            teacher_match_valid,
        ) = _masked_set_nearest_distances(
            predicted,
            predicted_valid,
            teacher.detach().float(),
            teacher_valid.detach().bool(),
        )
        predicted_penalty = F.smooth_l1_loss(
            predicted_nearest / self.teacher_reference_scale,
            torch.zeros_like(predicted_nearest),
            beta=0.2,
            reduction="none",
        )
        teacher_penalty = F.smooth_l1_loss(
            teacher_nearest / self.teacher_reference_scale,
            torch.zeros_like(teacher_nearest),
            beta=0.2,
            reduction="none",
        )
        chamfer_loss = 0.5 * (
            self._weighted_mean(
                predicted_penalty,
                predicted_match_valid.float(),
            )
            + self._weighted_mean(
                teacher_penalty,
                teacher_match_valid.float(),
            )
        )
        (
            paired_predicted,
            paired_teacher,
            balanced_pair_valid,
        ) = _canonical_balanced_set_pairs(
            predicted,
            predicted_valid,
            teacher.detach().float(),
            teacher_valid.detach().bool(),
        )
        balanced_penalty = F.smooth_l1_loss(
            paired_predicted / self.teacher_reference_scale,
            paired_teacher / self.teacher_reference_scale,
            beta=0.2,
            reduction="none",
        ).mean(dim=-1)
        balanced_loss = self._weighted_mean(
            balanced_penalty,
            balanced_pair_valid.float(),
        )


        return 0.5 * (chamfer_loss + balanced_loss) + zero

    def _teacher_projection_correspondence_loss(
        self,
        output: TargetModuleOutput,
        mask_valid: Optional[Tensor],
        zero: Tensor,
    ) -> Tensor:
        """Align every view to the projection of one shared 3D teacher."""

        predicted = output.auxiliary.get("predicted_reference_2d")
        teacher = output.auxiliary.get("teacher_reference_2d")
        teacher_valid = output.auxiliary.get("teacher_reference_valid")
        probabilities = output.auxiliary.get("attention_probabilities")
        view_valid = output.auxiliary.get("view_valid")
        if (
            predicted is None
            or teacher is None
            or teacher_valid is None
            or probabilities is None
            or view_valid is None
        ):
            return zero
        if predicted.shape != teacher.shape:
            raise ValueError(
                "predicted and teacher 2D references must have identical "
                f"[B,C,N,2] shapes, got {tuple(predicted.shape)} and {tuple(teacher.shape)}."
            )
        eligible_view = view_valid.bool()
        if mask_valid is not None:
            if mask_valid.ndim == 3:
                mask_valid = mask_valid[..., 0]
            eligible_view = eligible_view & mask_valid.to(
                device=eligible_view.device,
                dtype=torch.bool,
            )
        teacher_float = teacher.detach().float()
        predicted_float = predicted.float()
        teacher_finite = torch.isfinite(teacher_float).all(dim=-1)
        predicted_finite = torch.isfinite(predicted_float).all(dim=-1)
        safe_teacher = torch.nan_to_num(
            teacher_float,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        safe_predicted = torch.nan_to_num(
            predicted_float,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        teacher_in_frame = (
            ((safe_teacher >= 0.0) & (safe_teacher <= 1.0)).all(dim=-1)
            & teacher_finite
        )
        teacher_member_valid = (
            teacher_valid[:, None].bool() & teacher_in_frame
        )
        if "teacher_reference_set_matching_enabled" in output.auxiliary:


            teacher_center, teacher_center_valid = _masked_set_centroid(
                safe_teacher,
                teacher_member_valid,
            )
            predicted_center, predicted_center_valid = _masked_set_centroid(
                safe_predicted,
                predicted_finite,
            )
            center_eligible = (
                eligible_view
                & teacher_center_valid
                & predicted_center_valid
            )
            center_error = F.smooth_l1_loss(
                predicted_center / self.teacher_projection_scale,
                teacher_center / self.teacher_projection_scale,
                beta=0.2,
                reduction="none",
            ).mean(dim=-1)
            center_loss = self._weighted_mean(
                center_error,
                center_eligible.float(),
            )
            view_has_teacher = center_eligible.float()
        else:
            in_frame = teacher_in_frame & predicted_finite
            eligible_token = (
                eligible_view[..., None]
                & teacher_valid[:, None].bool()
                & in_frame
            )
            center_error = F.smooth_l1_loss(
                safe_predicted / self.teacher_projection_scale,
                safe_teacher / self.teacher_projection_scale,
                beta=0.2,
                reduction="none",
            ).mean(dim=-1)
            token_weights = eligible_token.float()
            center_loss = self._weighted_mean(center_error, token_weights)
            teacher_center, _ = _masked_set_centroid(
                safe_teacher,
                teacher_valid[:, None].bool() & teacher_finite,
            )
            view_has_teacher = eligible_token.any(dim=-1).float()

        batch, views, height, width = probabilities.shape
        y = torch.linspace(
            0.0, 1.0, height, device=probabilities.device, dtype=torch.float32
        )
        x = torch.linspace(
            0.0, 1.0, width, device=probabilities.device, dtype=torch.float32
        )
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        pixels = torch.stack((xx, yy), dim=-1).view(1, 1, height, width, 2)
        distance_sq = (
            pixels - teacher_center[:, :, None, None]
        ).square().sum(dim=-1)
        heatmap = torch.exp(
            -0.5 * distance_sq / (self.teacher_projection_sigma**2)
        )
        heatmap = heatmap / heatmap.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        heatmap_ce = -(
            heatmap
            * torch.nan_to_num(
                probabilities.float(),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).clamp_min(1e-8).log()
        ).sum(dim=(-2, -1))
        heatmap_loss = self._weighted_mean(heatmap_ce, view_has_teacher)
        return center_loss + 0.25 * heatmap_loss + zero

    @staticmethod
    def _eligible_views(
        output: TargetModuleOutput,
        mask_valid: Optional[Tensor],
    ) -> Optional[Tensor]:
        view_valid = output.auxiliary.get("view_valid")
        if view_valid is None:
            return None
        eligible = view_valid.bool()
        if mask_valid is not None:
            if mask_valid.ndim == 3:
                mask_valid = mask_valid[..., 0]
            eligible = eligible & mask_valid.to(
                device=eligible.device,
                dtype=torch.bool,
            )
        return eligible

    def _frustum_loss(
        self,
        output: TargetModuleOutput,
        *,
        grid_key: str,
        depth_key: str,
        mask_valid: Optional[Tensor],
        zero: Tensor,
    ) -> Tensor:
        """Differentiably penalize references outside supervised view frusta."""

        grid = output.auxiliary.get(grid_key)
        eligible = self._eligible_views(output, mask_valid)
        if grid is None or eligible is None:
            return zero
        safe_grid = torch.nan_to_num(
            grid.float(),
            nan=0.0,
            posinf=1e4,
            neginf=-1e4,
        )
        xy_excess = F.relu(safe_grid.abs() - 1.0)
        penalty = torch.log1p(xy_excess).mean(dim=-1)

        depth = output.auxiliary.get(depth_key)
        if depth is not None:
            safe_depth = torch.nan_to_num(
                depth.float(),
                nan=-1e4,
                posinf=1e4,
                neginf=-1e4,
            )
            penalty = penalty + torch.log1p(F.relu(1e-4 - safe_depth))

        weights = eligible.float()[..., None].expand_as(penalty)
        return self._weighted_mean(penalty, weights) + zero

    def _reference_mask_distance(
        self,
        output: TargetModuleOutput,
        *,
        grid_key: str,
        depth_key: Optional[str],
        masks: Optional[Tensor],
        mask_valid: Optional[Tensor],
    ) -> Tuple[Optional[Tensor], Optional[Tensor]]:
        """Return nearest foreground distance and eligible views."""

        grid = output.auxiliary.get(grid_key)
        eligible = self._eligible_views(output, mask_valid)
        if grid is None or masks is None or eligible is None:
            return None, None
        if masks.ndim == 6:
            masks = masks[:, :, 0]
        if masks.ndim == 4:
            masks = masks.unsqueeze(2)
        if masks.ndim != 5 or masks.shape[2] != 1:
            raise ValueError(
                "Target masks must have shape [B,C,1,H,W] or "
                f"[B,C,T,1,H,W], got {tuple(masks.shape)}."
            )
        batch, views = grid.shape[:2]
        if tuple(masks.shape[:2]) != (batch, views):
            raise ValueError(
                "Target masks and projected grids must share batch/view "
                f"dimensions, got {tuple(masks.shape[:2])} and {(batch, views)}."
            )

        resized = F.interpolate(
            masks.reshape(batch * views, 1, *masks.shape[-2:]).float(),
            size=self.mask_distance_size,
            mode="area",
        ).reshape(batch, views, *self.mask_distance_size)
        foreground = (
            torch.nan_to_num(resized, nan=0.0, posinf=1.0, neginf=0.0)
            > self.mask_foreground_threshold
        )
        eligible = eligible & foreground.flatten(2).any(dim=-1)
        depth = (
            None
            if depth_key is None
            else output.auxiliary.get(depth_key)
        )
        if depth is not None:
            if tuple(depth.shape[:2]) != (batch, views):
                raise ValueError(
                    f"{depth_key} must share [B,C] with {grid_key}, got "
                    f"{tuple(depth.shape)} and {tuple(grid.shape)}."
                )


            depth_eligible = (
                torch.nan_to_num(
                    depth.float(), nan=-1e4, posinf=1e4, neginf=-1e4
                )
                >= 1e-2
            ).detach()
        else:
            depth_eligible = None

        height, width = self.mask_distance_size
        y = torch.linspace(
            -1.0, 1.0, height, device=grid.device, dtype=torch.float32
        )
        x = torch.linspace(
            -1.0, 1.0, width, device=grid.device, dtype=torch.float32
        )
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        foreground_xy = torch.stack((xx, yy), dim=-1).reshape(1, 1, 1, -1, 2)
        distance_sq = (
            grid.float().unsqueeze(-2) - foreground_xy
        ).square().sum(dim=-1)
        distance_sq = distance_sq.masked_fill(
            ~foreground.flatten(2).unsqueeze(2),
            1e6,
        )
        nearest = distance_sq.amin(dim=-1).clamp_min(1e-12).sqrt()
        nearest = torch.where(
            eligible[..., None]
            if depth_eligible is None
            else eligible[..., None] & depth_eligible,
            nearest,
            torch.zeros_like(nearest),
        )
        if depth_eligible is None:
            return nearest, eligible
        # Callers historically expand a [B,C] mask over tokens.  Return the

        return nearest, eligible[..., None] & depth_eligible

    def _reference_to_mask_loss(
        self,
        output: TargetModuleOutput,
        *,
        grid_key: str,
        depth_key: Optional[str],
        masks: Optional[Tensor],
        mask_valid: Optional[Tensor],
        zero: Tensor,
    ) -> Tensor:
        distance, eligible = self._reference_mask_distance(
            output,
            grid_key=grid_key,
            depth_key=depth_key,
            masks=masks,
            mask_valid=mask_valid,
        )
        if distance is None or eligible is None:
            return zero
        weights = eligible.float()
        if weights.ndim == 2:
            weights = weights[..., None].expand_as(distance)
        return self._weighted_mean(distance, weights) + zero

    def _semantic_reliability_calibration_loss(
        self,
        output: TargetModuleOutput,
        zero: Tensor,
    ) -> Tensor:
        score = output.auxiliary.get("semantic_reliability_score")
        target = output.auxiliary.get("semantic_reliability_target")
        valid = output.auxiliary.get("semantic_reliability_target_valid")
        if score is None or target is None or valid is None:
            return zero
        if score.shape != target.shape or valid.shape != target.shape:
            raise ValueError(
                "Semantic reliability score/target/valid must have identical "
                f"[B,1] shapes, got {score.shape}, {target.shape}, {valid.shape}."
            )
        raw_score = score.float()
        detached_target = target.detach().float()
        finite = torch.isfinite(raw_score) & torch.isfinite(detached_target)
        safe_score = torch.nan_to_num(
            raw_score,
            nan=0.5,
            posinf=1.0,
            neginf=0.0,
        ).clamp(1e-5, 1.0 - 1e-5)
        safe_target = torch.nan_to_num(
            detached_target,
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)


        with torch.autocast(device_type=safe_score.device.type, enabled=False):
            per_sample = F.binary_cross_entropy(
                safe_score.float(),
                safe_target.float(),
                reduction="none",
            )
        bin_weights = torch.full_like(
            safe_target, self.semantic_reliability_middle_weight
        )
        bin_weights = torch.where(
            safe_target <= self.semantic_reliability_low_threshold,
            torch.full_like(bin_weights, self.semantic_reliability_low_weight),
            bin_weights,
        )
        bin_weights = torch.where(
            safe_target >= self.semantic_reliability_high_threshold,
            torch.full_like(bin_weights, self.semantic_reliability_high_weight),
            bin_weights,
        )
        weights = (valid.detach().bool() & finite).float() * bin_weights
        return self._weighted_mean(per_sample, weights) + zero

    def _semantic_reliability_ranking_loss(
        self,
        output: TargetModuleOutput,
        zero: Tensor,
    ) -> Tensor:
        """Keep teacher-separated samples separated in predicted reliability."""

        score = output.auxiliary.get("semantic_reliability_score")
        target = output.auxiliary.get("semantic_reliability_target")
        valid = output.auxiliary.get("semantic_reliability_target_valid")
        if score is None or target is None or valid is None:
            return zero
        if score.shape != target.shape or valid.shape != target.shape:
            raise ValueError(
                "Semantic reliability score/target/valid must have identical "
                f"[B,1] shapes, got {score.shape}, {target.shape}, {valid.shape}."
            )
        raw_score = score.float()
        raw_target = target.detach().float()
        finite = torch.isfinite(raw_score) & torch.isfinite(raw_target)
        flat_score = torch.nan_to_num(
            raw_score,
            nan=0.5,
            posinf=1.0,
            neginf=0.0,
        ).reshape(-1)
        flat_target = torch.nan_to_num(
            raw_target,
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0).reshape(-1)
        flat_valid = (
            valid.detach().bool() & finite
        ).reshape(-1)
        target_delta = flat_target[:, None] - flat_target[None, :]
        score_delta = flat_score[:, None] - flat_score[None, :]
        pair_valid = (
            flat_valid[:, None]
            & flat_valid[None, :]
            & (
                target_delta.abs()
                >= self.semantic_reliability_ranking_min_delta
            )
        )
        upper_triangle = torch.triu(
            torch.ones_like(pair_valid, dtype=torch.bool), diagonal=1
        )
        pair_valid = pair_valid & upper_triangle
        signed_separation = target_delta.sign() * score_delta
        per_pair = F.relu(
            self.semantic_reliability_ranking_margin - signed_separation
        )
        weights = pair_valid.float()
        return self._weighted_mean(per_pair, weights) + zero

    def forward(
        self,
        output: TargetModuleOutput,
        target_masks: Optional[Tensor] = None,
        future_target_masks: Optional[Tensor] = None,
        target_mask_valid: Optional[Tensor] = None,
        future_mask_valid: Optional[Tensor] = None,
        target_mask_confidence: Optional[Tensor] = None,
        pseudo_depth: Optional[Tensor] = None,
        pseudo_depth_valid: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        zero = _differentiable_zero(output)
        losses: Dict[str, Tensor] = {}
        losses["attention_mask_alignment"] = (
            self._attention_mask_alignment_loss(
                output,
                target_masks,
                target_mask_valid,
                target_mask_confidence,
                zero,
            )
        )
        losses["teacher_reference"] = self._teacher_reference_loss(
            output, zero
        )
        losses["teacher_reference_set_matching"] = (
            self._teacher_reference_set_matching_loss(output, zero)
        )
        losses["semantic_reliability_calibration"] = (
            self._semantic_reliability_calibration_loss(output, zero)
        )
        losses["semantic_reliability_ranking"] = (
            self._semantic_reliability_ranking_loss(output, zero)
        )
        losses["teacher_projection_correspondence"] = (
            self._teacher_projection_correspondence_loss(
                output,
                target_mask_valid,
                zero,
            )
        )
        projected = output.projected_masks or {}
        losses["current_mask_projection"] = (
            _mask_loss(
                projected["current"],
                target_masks,
                target_mask_valid,
                global_masked_mean_enabled=self.global_masked_mean_enabled,
            )
            if target_masks is not None and "current" in projected
            else zero
        )
        losses["future_mask_projection"] = (
            _mask_loss(
                projected["future"],
                future_target_masks,
                future_mask_valid,
                global_masked_mean_enabled=self.global_masked_mean_enabled,
            )
            if future_target_masks is not None and "future" in projected
            else zero
        )
        losses["current_reference_to_mask"] = self._reference_to_mask_loss(
            output,
            grid_key="projected_grid",
            depth_key="projected_depth",
            masks=target_masks,
            mask_valid=target_mask_valid,
            zero=zero,
        )
        losses["future_reference_to_mask"] = self._reference_to_mask_loss(
            output,
            grid_key="future_projected_grid",
            depth_key="future_projected_depth",
            masks=future_target_masks,
            mask_valid=future_mask_valid,
            zero=zero,
        )

        sampled = output.auxiliary.get("sampled_view_features")
        visible = output.auxiliary.get("sampled_view_visible")
        if sampled is not None and visible is not None:


            sampled = F.layer_norm(sampled.float(), (sampled.shape[-1],))
            weights = visible.float()


            mask_distance, mask_eligible = self._reference_mask_distance(
                output,
                grid_key="sampled_grid",
                depth_key="projected_depth",
                masks=target_masks,
                mask_valid=target_mask_valid,
            )
            if mask_distance is not None and mask_eligible is not None:
                expanded_mask_eligible = mask_eligible
                if expanded_mask_eligible.ndim == 2:
                    expanded_mask_eligible = expanded_mask_eligible[..., None]
                mask_near = (
                    mask_distance <= self.cross_view_mask_radius
                ) & expanded_mask_eligible
                weights = weights * mask_near.detach().float()
            count = weights.sum(dim=1)
            mean = (sampled * weights[..., None]).sum(dim=1)
            mean = mean / count.clamp_min(1.0)[..., None]
            variance = ((sampled - mean[:, None]) ** 2).mean(dim=-1)
            multi_view = count >= 2
            cross_view_weights = weights * multi_view[:, None]
            losses["cross_view_consistency"] = self._weighted_mean(
                variance,
                cross_view_weights,
            )
        else:
            losses["cross_view_consistency"] = zero

        losses["current_reference_frustum"] = self._frustum_loss(
            output,
            grid_key="projected_grid",
            depth_key="projected_depth",
            mask_valid=target_mask_valid,
            zero=zero,
        )
        losses["future_reference_frustum"] = self._frustum_loss(
            output,
            grid_key="future_projected_grid",
            depth_key="future_projected_depth",
            mask_valid=future_mask_valid,
            zero=zero,
        )
        losses["pseudo_depth_prior"] = self._pseudo_depth_loss(
            output, pseudo_depth, pseudo_depth_valid, zero
        )
        losses["token_repulsion"] = self._repulsion_loss(output.current_reference)


        reference_offset = output.auxiliary.get(
            "reference_regularization_offset",
            output.auxiliary.get(
                "reference_proposal_offset",
                output.auxiliary.get("reference_offset"),
            ),
        )
        if reference_offset is not None:
            losses["reference_regularization"] = (
                reference_offset.square().mean()
            )
        else:
            delta = output.auxiliary.get("reference_delta")
            losses["reference_regularization"] = (
                delta.square().mean()
                if delta is not None and delta.numel()
                else zero
            )

        if target_masks is not None and "current" in projected:
            if target_masks.ndim == 6:
                target_masks = target_masks[:, :, 0]
            target_resized = F.interpolate(
                target_masks.flatten(0, 1).float(),
                size=projected["current"].shape[-2:],
                mode="nearest",
            ).reshape_as(projected["current"])
            intersection = (projected["current"].float() * target_resized).sum(dim=(-3, -2, -1))
            union = (
                projected["current"].float()
                + target_resized
                - projected["current"].float() * target_resized
            ).sum(dim=(-3, -2, -1))
            error = 1.0 - intersection / union.clamp_min(1e-5)
            valid = output.auxiliary["view_valid"].float()
            per_batch_error = (error * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
            predicted = output.current_uncertainty.mean(dim=(-1, -2))
            losses["uncertainty_calibration"] = F.l1_loss(predicted, per_batch_error.detach())
        else:
            losses["uncertainty_calibration"] = zero
        return losses

    @torch.no_grad()
    def diagnostics(
        self,
        output: TargetModuleOutput,
        *,
        target_masks: Optional[Tensor] = None,
        target_mask_valid: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """Return non-optimizing geometry health metrics for train logs."""

        zero = output.current_tokens.detach().float().sum() * 0.0
        final_visible = output.auxiliary.get("projected_visible")
        view_valid = output.auxiliary.get("view_valid")
        if final_visible is None or view_valid is None:
            return {
                "final_any_view_fraction": zero,
                "final_multi_view_fraction": zero,
                "final_zero_view_fraction": zero,
                "sampled_multi_view_fraction": zero,
                "final_mean_view_count": zero,
                "triangulation_fallback_fraction": zero,
                "temporal_previous_valid_fraction": zero,
                "temporal_both_valid_fraction": zero,
                "temporal_history_bridge_fraction": zero,
                "temporal_current_only_fraction": zero,
                "temporal_both_valid_disagreement_m": zero,
                "temporal_fused_displacement_m": zero,
                "temporal_history_age_mean": zero,
                "temporal_history_confidence_mean": zero,
                "temporal_curriculum_eligible_fraction": zero,
                "temporal_curriculum_current_only_fraction": zero,
                "temporal_curriculum_both_valid_fraction": zero,
                "temporal_curriculum_bridge_fraction": zero,
                "temporal_curriculum_uncovered_fraction": zero,
                "reference_delta_norm": zero,
                "reference_offset_norm": zero,
                "reference_pair_distance_mean_m": zero,
                "reference_pair_distance_min_m": zero,
                "reference_pair_distance_max_m": zero,
                "reference_pair_below_5mm_fraction": zero,
                "reference_pair_below_1cm_fraction": zero,
                "trust_region_saturation_fraction": zero,
                "target_kv_confidence_mean": zero,
                "mask_supported_reference_fraction": zero,
                "mask_near_reference_fraction": zero,
                "reference_to_mask_distance": zero,
                "attention_foreground_mass": zero,
                "teacher_reference_error_m": zero,
                "teacher_reference_set_chamfer_m": zero,
                "teacher_reference_set_valid_fraction": zero,
                "teacher_reference_set_radius_mean_m": zero,
                "teacher_reference_set_radius_max_m": zero,
                "teacher_reference_set_within_trust_fraction": zero,
                "teacher_projection_error_normalized": zero,
                "teacher_forcing_ratio": zero,
                "geometry_embedding_norm": zero,
                "action_geometry_embedding_norm": zero,
                "semantic_reliability_score_mean": zero,
                "semantic_reliability_target_mean": zero,
                "semantic_reliability_mae": zero,
                "semantic_reliability_valid_fraction": zero,
            }

        final_count = final_visible.float().sum(dim=1)
        batch, num_tokens = final_count.shape
        any_view_batch = view_valid.bool().any(dim=1)
        token_weights = any_view_batch.float()[:, None]
        token_denominator = (token_weights.sum() * num_tokens).clamp_min(1.0)
        final_any = (
            ((final_count > 0).float() * token_weights).sum()
            / token_denominator
        )
        final_zero = (
            ((final_count == 0).float() * token_weights).sum()
            / token_denominator
        )
        final_mean_count = (
            (final_count * token_weights).sum() / token_denominator
        )

        multi_view_batch = view_valid.bool().sum(dim=1) >= 2
        multi_weights = multi_view_batch.float()[:, None]
        multi_denominator = (multi_weights.sum() * num_tokens).clamp_min(1.0)
        final_multi = (
            ((final_count >= 2).float() * multi_weights).sum()
            / multi_denominator
        )
        sampled_visible = output.auxiliary.get("sampled_view_visible")
        if sampled_visible is None:
            sampled_multi = final_multi
        else:
            sampled_count = sampled_visible.float().sum(dim=1)
            sampled_multi = (
                ((sampled_count >= 2).float() * multi_weights).sum()
                / multi_denominator
            )

        fallback = output.auxiliary.get("triangulation_fallback")
        fallback_fraction = (
            zero if fallback is None else fallback.float().mean()
        )

        def masked_auxiliary_mean(
            value_key: str,
            mask_key: str,
        ) -> Tensor:
            value = output.auxiliary.get(value_key)
            mask = output.auxiliary.get(mask_key)
            if value is None or mask is None:
                return zero
            value_float = torch.nan_to_num(
                value.detach().float(),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            weights = mask.detach().bool().float()
            if value_float.shape != weights.shape:
                raise ValueError(
                    f"{value_key} and {mask_key} must align, got "
                    f"{tuple(value_float.shape)} and {tuple(weights.shape)}."
                )
            return (value_float * weights).sum() / weights.sum().clamp_min(1.0)

        temporal_previous_valid = output.auxiliary.get(
            "temporal_previous_valid"
        )
        temporal_previous_valid_fraction = (
            zero
            if temporal_previous_valid is None
            else temporal_previous_valid.float().mean()
        )
        temporal_both_valid = output.auxiliary.get("temporal_both_valid")
        temporal_both_valid_fraction = (
            zero
            if temporal_both_valid is None
            else temporal_both_valid.float().mean()
        )
        temporal_bridge = output.auxiliary.get("temporal_history_bridge")
        temporal_bridge_fraction = (
            zero
            if temporal_bridge is None
            else temporal_bridge.float().mean()
        )
        temporal_current_only = output.auxiliary.get("temporal_current_only")
        temporal_current_only_fraction = (
            zero
            if temporal_current_only is None
            else temporal_current_only.float().mean()
        )
        temporal_both_valid_disagreement = masked_auxiliary_mean(
            "temporal_both_valid_disagreement_m",
            "temporal_both_valid",
        )
        temporal_fused_displacement = masked_auxiliary_mean(
            "temporal_fused_displacement_m",
            "temporal_both_valid",
        )
        temporal_history_age = masked_auxiliary_mean(
            "temporal_history_age",
            "temporal_history_bridge",
        )
        temporal_history_confidence = masked_auxiliary_mean(
            "temporal_history_confidence",
            "temporal_previous_valid",
        )

        def curriculum_fraction(key: str) -> Tensor:
            value = output.auxiliary.get(key)
            return zero if value is None else value.float().mean()

        curriculum_eligible_fraction = curriculum_fraction(
            "temporal_curriculum_eligible"
        )
        curriculum_current_only_fraction = curriculum_fraction(
            "temporal_curriculum_current_only"
        )
        curriculum_both_valid_fraction = curriculum_fraction(
            "temporal_curriculum_both_valid"
        )
        curriculum_bridge_fraction = curriculum_fraction(
            "temporal_curriculum_bridge"
        )
        curriculum_uncovered_fraction = curriculum_fraction(
            "temporal_curriculum_uncovered"
        )
        reference_delta = output.auxiliary.get("reference_delta")
        delta_norm = (
            zero
            if reference_delta is None or reference_delta.numel() == 0
            else reference_delta.float().norm(dim=-1).mean()
        )
        reference_offset = output.auxiliary.get("reference_offset")
        offset_norm = (
            zero
            if reference_offset is None
            else reference_offset.float().norm(dim=-1).mean()
        )
        safe_reference = torch.nan_to_num(
            output.current_reference.detach().float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        reference_finite = torch.isfinite(
            output.current_reference.detach()
        ).all(dim=-1)
        explicit_geometry_valid = output.auxiliary.get(
            "current_reference_geometry_valid"
        )
        if explicit_geometry_valid is None:


            reference_valid = (final_count > 0) & reference_finite
        else:
            if explicit_geometry_valid.shape != reference_finite.shape:
                raise ValueError(
                    "current_reference_geometry_valid must align with final "
                    f"references, got {tuple(explicit_geometry_valid.shape)} "
                    f"and {tuple(reference_finite.shape)}."
                )


            reference_valid = (
                explicit_geometry_valid.detach().bool() & reference_finite
            )
        pair_distance = torch.cdist(safe_reference, safe_reference)
        upper_triangle = torch.triu(
            torch.ones(
                num_tokens,
                num_tokens,
                device=pair_distance.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        )[None]
        pair_valid = (
            reference_valid[:, :, None]
            & reference_valid[:, None, :]
            & upper_triangle
        )
        pair_count = pair_valid.float().sum()
        pair_distance_mean = (
            pair_distance.masked_fill(~pair_valid, 0.0).sum()
            / pair_count.clamp_min(1.0)
        )
        pair_distance_min = torch.where(
            pair_count > 0,
            pair_distance.masked_fill(~pair_valid, torch.inf).amin(),
            zero,
        )
        pair_distance_max = torch.where(
            pair_count > 0,
            pair_distance.masked_fill(~pair_valid, 0.0).amax(),
            zero,
        )
        pair_below_5mm = (
            ((pair_distance < 0.005) & pair_valid).float().sum()
            / pair_count.clamp_min(1.0)
        )
        pair_below_1cm = (
            ((pair_distance < 0.01) & pair_valid).float().sum()
            / pair_count.clamp_min(1.0)
        )
        if reference_offset is None:
            trust_saturation = zero
        else:


            trust_ratio = output.auxiliary.get("trust_region_ratio")
            trust_saturation = (
                zero
                if trust_ratio is None
                else (trust_ratio.float() >= 0.999).float().mean()
            )
        target_kv_confidence = output.auxiliary.get("target_kv_confidence")
        target_kv_confidence_mean = (
            zero
            if target_kv_confidence is None
            else target_kv_confidence.float().mean()
        )

        mask_supported = zero
        mask_near = zero
        reference_to_mask_distance = zero
        attention_foreground_mass = zero
        grid = output.auxiliary.get("projected_grid")
        eligible = self._eligible_views(output, target_mask_valid)
        if target_masks is not None and grid is not None and eligible is not None:
            if target_masks.ndim == 6:
                target_masks = target_masks[:, :, 0]
            if target_masks.ndim == 4:
                target_masks = target_masks.unsqueeze(2)
            masks = target_masks.float()
            sampled_masks = F.grid_sample(
                masks.reshape(
                    masks.shape[0] * masks.shape[1],
                    1,
                    *masks.shape[-2:],
                ),
                grid.reshape(
                    grid.shape[0] * grid.shape[1],
                    grid.shape[2],
                    1,
                    2,
                ).float(),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            ).reshape(batch, grid.shape[1], num_tokens)
            mask_weights = eligible.float()[..., None]
            mask_denominator = (
                mask_weights.sum() * num_tokens
            ).clamp_min(1.0)
            mask_supported = (
                ((sampled_masks > 0.5).float() * mask_weights).sum()
                / mask_denominator
            )
            nearest, nearest_eligible = self._reference_mask_distance(
                output,
                grid_key="projected_grid",
                depth_key="projected_depth",
                masks=target_masks,
                mask_valid=target_mask_valid,
            )
            if nearest is not None and nearest_eligible is not None:
                nearest_weights = nearest_eligible.float()
                if nearest_weights.ndim == 2:
                    nearest_weights = nearest_weights[..., None].expand_as(nearest)
                nearest_denominator = nearest_weights.sum().clamp_min(1.0)
                reference_to_mask_distance = (
                    nearest * nearest_weights
                ).sum() / nearest_denominator
                mask_near = (
                    (
                        nearest <= self.cross_view_mask_radius
                    ).float()
                    * nearest_weights
                ).sum() / nearest_denominator

            attention_probabilities = output.auxiliary.get(
                "attention_probabilities"
            )
            if attention_probabilities is not None:
                resized_masks = F.interpolate(
                    target_masks.reshape(
                        target_masks.shape[0] * target_masks.shape[1],
                        1,
                        *target_masks.shape[-2:],
                    ).float(),
                    size=attention_probabilities.shape[-2:],
                    mode="area",
                ).reshape_as(attention_probabilities)
                foreground_mass = (
                    attention_probabilities.float() * resized_masks
                ).sum(dim=(-2, -1))
                attention_foreground_mass = (
                    foreground_mass * eligible.float()
                ).sum() / eligible.float().sum().clamp_min(1.0)

        predicted_teacher = output.auxiliary.get(
            "predicted_triangulated_reference"
        )
        teacher_reference = output.auxiliary.get("teacher_reference")
        teacher_valid = output.auxiliary.get("teacher_reference_valid")
        teacher_reference_error = zero
        teacher_reference_set_chamfer = zero
        teacher_reference_set_valid_fraction = zero
        teacher_reference_set_radius_mean = zero
        teacher_reference_set_radius_max = zero
        teacher_reference_set_within_trust = zero
        teacher_projection_error = zero
        if (
            predicted_teacher is not None
            and teacher_reference is not None
            and teacher_valid is not None
        ):
            if "teacher_reference_set_matching_enabled" in output.auxiliary:
                predicted_centroid, predicted_centroid_valid = (
                    _masked_set_centroid(
                        predicted_teacher.float(),
                        torch.isfinite(predicted_teacher.float()).all(dim=-1),
                    )
                )
                teacher_centroid, teacher_centroid_valid = (
                    _masked_set_centroid(
                        teacher_reference.float(),
                        teacher_valid.bool(),
                    )
                )
                centroid_weights = (
                    predicted_centroid_valid & teacher_centroid_valid
                ).float()
                teacher_reference_error = (
                    (predicted_centroid - teacher_centroid).norm(dim=-1)
                    * centroid_weights
                ).sum() / centroid_weights.sum().clamp_min(1.0)
                (
                    predicted_nearest,
                    predicted_match_valid,
                    teacher_nearest,
                    teacher_match_valid,
                ) = _masked_set_nearest_distances(
                    output.current_reference.float(),
                    reference_valid,
                    teacher_reference.float(),
                    teacher_valid.bool(),
                )
                predicted_chamfer = (
                    predicted_nearest * predicted_match_valid.float()
                ).sum() / predicted_match_valid.float().sum().clamp_min(1.0)
                teacher_chamfer = (
                    teacher_nearest * teacher_match_valid.float()
                ).sum() / teacher_match_valid.float().sum().clamp_min(1.0)
                teacher_reference_set_chamfer = 0.5 * (
                    predicted_chamfer + teacher_chamfer
                )
                teacher_reference_set_valid_fraction = (
                    predicted_match_valid.any(dim=1)
                    & teacher_match_valid.any(dim=1)
                ).float().mean()
                safe_teacher_reference = torch.nan_to_num(
                    teacher_reference.float(),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                teacher_radius = (
                    safe_teacher_reference - teacher_centroid[:, None]
                ).norm(dim=-1)
                radius_weights = (
                    teacher_valid.bool()
                    & torch.isfinite(teacher_reference.float()).all(dim=-1)
                ).float()
                teacher_reference_set_radius_mean = (
                    teacher_radius * radius_weights
                ).sum() / radius_weights.sum().clamp_min(1.0)
                teacher_reference_set_radius_max = torch.where(
                    radius_weights.sum() > 0,
                    teacher_radius.masked_fill(
                        radius_weights == 0,
                        0.0,
                    ).amax(),
                    zero,
                )
                initial_reference = output.auxiliary.get("initial_reference")
                trust_radius = output.auxiliary.get("total_trust_radius_m")
                if initial_reference is not None and trust_radius is not None:
                    initial_valid = torch.isfinite(
                        initial_reference.float()
                    ).all(dim=-1)
                    (
                        teacher_to_initial,
                        teacher_to_initial_valid,
                        _,
                        _,
                    ) = _masked_set_nearest_distances(
                        teacher_reference.float(),
                        teacher_valid.bool(),
                        initial_reference.float(),
                        initial_valid,
                    )
                    reachable = (
                        teacher_to_initial
                        <= trust_radius.float()[:, None] + 1e-6
                    ) & teacher_to_initial_valid
                    teacher_reference_set_within_trust = (
                        reachable.float().sum()
                        / teacher_to_initial_valid.float().sum().clamp_min(1.0)
                    )
            else:
                teacher_distance = (
                    predicted_teacher.float() - teacher_reference.float()
                ).norm(dim=-1)
                teacher_weights = teacher_valid.float()
                teacher_reference_error = (
                    teacher_distance * teacher_weights
                ).sum() / teacher_weights.sum().clamp_min(1.0)
        predicted_teacher_2d = output.auxiliary.get("predicted_reference_2d")
        teacher_reference_2d = output.auxiliary.get("teacher_reference_2d")
        if (
            predicted_teacher_2d is not None
            and teacher_reference_2d is not None
            and teacher_valid is not None
        ):
            if "teacher_reference_set_matching_enabled" in output.auxiliary:
                predicted_center, predicted_center_valid = (
                    _masked_set_centroid(
                        predicted_teacher_2d.float(),
                        torch.isfinite(predicted_teacher_2d.float()).all(dim=-1),
                    )
                )
                teacher_center, teacher_center_valid = _masked_set_centroid(
                    teacher_reference_2d.float(),
                    teacher_valid[:, None].bool().expand(
                        -1, teacher_reference_2d.shape[1], -1
                    ),
                )
                projection_weights = (
                    predicted_center_valid
                    & teacher_center_valid
                    & view_valid.bool()
                ).float()
                teacher_projection_error = (
                    (predicted_center - teacher_center).norm(dim=-1)
                    * projection_weights
                ).sum() / projection_weights.sum().clamp_min(1.0)
            else:
                projection_distance = (
                    predicted_teacher_2d.float()
                    - teacher_reference_2d.float()
                ).norm(dim=-1)
                projection_weights = (
                    teacher_valid[:, None].float()
                    * view_valid[:, :, None].float()
                )
                teacher_projection_error = (
                    projection_distance * projection_weights
                ).sum() / projection_weights.sum().clamp_min(1.0)
        forcing = output.auxiliary.get("teacher_forcing_ratio")
        forcing_mean = zero if forcing is None else forcing.float().mean()
        geometry_embedding_norm = output.auxiliary.get(
            "geometry_embedding_norm"
        )
        geometry_embedding_norm_mean = (
            zero
            if geometry_embedding_norm is None
            else geometry_embedding_norm.float().mean()
        )
        action_geometry_embedding_norm = output.auxiliary.get(
            "action_geometry_embedding_norm"
        )
        action_geometry_embedding_norm_mean = (
            zero
            if action_geometry_embedding_norm is None
            else action_geometry_embedding_norm.float().mean()
        )
        semantic_score = output.auxiliary.get("semantic_reliability_score")
        semantic_target = output.auxiliary.get("semantic_reliability_target")
        semantic_valid = output.auxiliary.get("semantic_reliability_target_valid")
        semantic_score_mean = (
            zero if semantic_score is None else semantic_score.float().mean()
        )
        semantic_target_mean = zero
        semantic_mae = zero
        semantic_valid_fraction = zero
        semantic_low_score_mean = zero
        semantic_high_score_mean = zero
        semantic_score_separation = zero
        semantic_low_fraction = zero
        semantic_high_fraction = zero
        if semantic_target is not None and semantic_valid is not None:
            semantic_weights = semantic_valid.float()
            semantic_valid_fraction = semantic_weights.mean()
            semantic_target_mean = (
                semantic_target.float() * semantic_weights
            ).sum() / semantic_weights.sum().clamp_min(1.0)
            if semantic_score is not None:
                semantic_mae = (
                    (semantic_score.float() - semantic_target.float()).abs()
                    * semantic_weights
                ).sum() / semantic_weights.sum().clamp_min(1.0)
                low_weights = (
                    semantic_valid.bool()
                    & (
                        semantic_target.float()
                        <= self.semantic_reliability_low_threshold
                    )
                ).float()
                high_weights = (
                    semantic_valid.bool()
                    & (
                        semantic_target.float()
                        >= self.semantic_reliability_high_threshold
                    )
                ).float()
                semantic_low_fraction = low_weights.mean()
                semantic_high_fraction = high_weights.mean()
                semantic_low_score_mean = (
                    semantic_score.float() * low_weights
                ).sum() / low_weights.sum().clamp_min(1.0)
                semantic_high_score_mean = (
                    semantic_score.float() * high_weights
                ).sum() / high_weights.sum().clamp_min(1.0)
                both_bins = (low_weights.sum() > 0) & (high_weights.sum() > 0)
                semantic_score_separation = torch.where(
                    both_bins,
                    semantic_high_score_mean - semantic_low_score_mean,
                    zero,
                )

        return {
            "final_any_view_fraction": final_any,
            "final_multi_view_fraction": final_multi,
            "final_zero_view_fraction": final_zero,
            "sampled_multi_view_fraction": sampled_multi,
            "final_mean_view_count": final_mean_count,
            "triangulation_fallback_fraction": fallback_fraction,
            "temporal_previous_valid_fraction": (
                temporal_previous_valid_fraction
            ),
            "temporal_both_valid_fraction": temporal_both_valid_fraction,
            "temporal_history_bridge_fraction": temporal_bridge_fraction,
            "temporal_current_only_fraction": temporal_current_only_fraction,
            "temporal_both_valid_disagreement_m": (
                temporal_both_valid_disagreement
            ),
            "temporal_fused_displacement_m": temporal_fused_displacement,
            "temporal_history_age_mean": temporal_history_age,
            "temporal_history_confidence_mean": (
                temporal_history_confidence
            ),
            "temporal_curriculum_eligible_fraction": (
                curriculum_eligible_fraction
            ),
            "temporal_curriculum_current_only_fraction": (
                curriculum_current_only_fraction
            ),
            "temporal_curriculum_both_valid_fraction": (
                curriculum_both_valid_fraction
            ),
            "temporal_curriculum_bridge_fraction": (
                curriculum_bridge_fraction
            ),
            "temporal_curriculum_uncovered_fraction": (
                curriculum_uncovered_fraction
            ),
            "reference_delta_norm": delta_norm,
            "reference_offset_norm": offset_norm,
            "reference_pair_distance_mean_m": pair_distance_mean,
            "reference_pair_distance_min_m": pair_distance_min,
            "reference_pair_distance_max_m": pair_distance_max,
            "reference_pair_below_5mm_fraction": pair_below_5mm,
            "reference_pair_below_1cm_fraction": pair_below_1cm,
            "trust_region_saturation_fraction": trust_saturation,
            "target_kv_confidence_mean": target_kv_confidence_mean,
            "mask_supported_reference_fraction": mask_supported,
            "mask_near_reference_fraction": mask_near,
            "reference_to_mask_distance": reference_to_mask_distance,
            "attention_foreground_mass": attention_foreground_mass,
            "teacher_reference_error_m": teacher_reference_error,
            "teacher_reference_set_chamfer_m": (
                teacher_reference_set_chamfer
            ),
            "teacher_reference_set_valid_fraction": (
                teacher_reference_set_valid_fraction
            ),
            "teacher_reference_set_radius_mean_m": (
                teacher_reference_set_radius_mean
            ),
            "teacher_reference_set_radius_max_m": (
                teacher_reference_set_radius_max
            ),
            "teacher_reference_set_within_trust_fraction": (
                teacher_reference_set_within_trust
            ),
            "teacher_projection_error_normalized": teacher_projection_error,
            "teacher_forcing_ratio": forcing_mean,
            "geometry_embedding_norm": geometry_embedding_norm_mean,
            "action_geometry_embedding_norm": action_geometry_embedding_norm_mean,
            "semantic_reliability_score_mean": semantic_score_mean,
            "semantic_reliability_target_mean": semantic_target_mean,
            "semantic_reliability_mae": semantic_mae,
            "semantic_reliability_valid_fraction": semantic_valid_fraction,
            "semantic_reliability_low_score_mean": semantic_low_score_mean,
            "semantic_reliability_high_score_mean": semantic_high_score_mean,
            "semantic_reliability_score_separation": semantic_score_separation,
            "semantic_reliability_low_fraction": semantic_low_fraction,
            "semantic_reliability_high_fraction": semantic_high_fraction,
        }

    def _repulsion_loss(self, references: Tensor) -> Tensor:
        if references.shape[1] < 2:
            return references.sum() * 0.0
        distance_sq = torch.cdist(references.float(), references.float()).square()
        diagonal = torch.eye(references.shape[1], device=references.device, dtype=torch.bool)[None]
        penalty = torch.exp(-distance_sq / max(self.repulsion_distance**2, 1e-6))
        denominator = references.shape[0] * (~diagonal).sum()
        return penalty.masked_fill(diagonal, 0.0).sum() / denominator.clamp_min(1)

    def _pseudo_depth_loss(
        self,
        output: TargetModuleOutput,
        pseudo_depth: Optional[Tensor],
        pseudo_depth_valid: Optional[Tensor],
        zero: Tensor,
    ) -> Tensor:
        if pseudo_depth is None or "world_to_camera_cv" not in output.auxiliary:
            return zero
        if pseudo_depth.ndim == 5 and pseudo_depth.shape[2] != 1:
            pseudo_depth = pseudo_depth[:, :, 0].unsqueeze(2)
        if pseudo_depth.ndim == 4:
            pseudo_depth = pseudo_depth.unsqueeze(2)
        batch, views = pseudo_depth.shape[:2]
        grid = output.auxiliary["projected_grid"]
        sampled = F.grid_sample(
            pseudo_depth.reshape(batch * views, 1, *pseudo_depth.shape[-2:]).float(),
            grid.reshape(batch * views, grid.shape[2], 1, 2),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).reshape(batch, views, grid.shape[2])
        transform = output.auxiliary["world_to_camera_cv"].float()
        reference = output.current_reference.float()
        ones = torch.ones(*reference.shape[:-1], 1, device=reference.device)
        camera = torch.einsum("bcij,bnj->bcni", transform, torch.cat((reference, ones), dim=-1))
        predicted = camera[..., 2]
        valid = output.auxiliary["projected_visible"].clone()
        if pseudo_depth_valid is not None:
            if pseudo_depth_valid.ndim == 3:
                pseudo_depth_valid = pseudo_depth_valid[..., 0]
            valid = valid & pseudo_depth_valid.bool()[:, :, None]


        valid = valid & torch.isfinite(sampled)
        weights = valid.float()
        sampled = torch.where(valid, sampled, torch.zeros_like(sampled))
        predicted = torch.where(valid, predicted, torch.zeros_like(predicted))


        count = weights.sum(dim=2)
        denominator = count.clamp_min(1.0)
        pred_mean = (predicted * weights).sum(dim=2) / denominator
        depth_mean = (sampled * weights).sum(dim=2) / denominator
        pred_centered = predicted - pred_mean[..., None]
        depth_centered = sampled - depth_mean[..., None]


        pred_variance = (
            (pred_centered.square() * weights).sum(dim=2) / denominator
        )
        depth_variance = (
            (depth_centered.square() * weights).sum(dim=2) / denominator
        )
        pred_std = pred_variance.clamp_min(1e-8).sqrt()
        depth_std = depth_variance.clamp_min(1e-8).sqrt()
        normalized_pred = pred_centered / pred_std[..., None]
        normalized_depth = depth_centered / depth_std[..., None]
        per_view = (
            ((normalized_pred - normalized_depth).square() * weights).sum(dim=2)
            / denominator
        )
        valid_view = (count > 1).float()


        return self._weighted_mean(per_view, valid_view) + zero


__all__ = [
    "Future3DTokenPredictor",
    "LanguageConditionedTargetAttentionHead",
    "LowResolutionMaskProjectionHead",
    "TargetGeometryLoss",
    "TargetGeometryModule",
    "TargetModuleOutput",
    "project_world_to_views",
    "triangulate_rays",
]
