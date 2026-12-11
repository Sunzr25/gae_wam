"""Weak analytic 3D teacher for training-only feature alignment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .target_geometry import project_world_to_views


Tensor = torch.Tensor


@dataclass
class VisualHullTeacherOutput:
    xyz_world: Tensor
    point_validity: Tensor
    projection_grid: Tensor
    view_support: Tensor
    view_validity: Tensor
    point_confidence: Tensor
    metrics: Dict[str, Tensor] = field(default_factory=dict)


def fixed_fourier_position_code(
    xyz: Tensor,
    *,
    center: Sequence[float],
    scale: Sequence[float],
    num_frequencies: int,
    include_input: bool = True,
) -> Tensor:
    """Encode metric positions with a fixed, non-learned Fourier map."""

    if xyz.ndim < 2 or xyz.shape[-1] != 3:
        raise ValueError("xyz must have shape [...,3].")
    if num_frequencies < 1:
        raise ValueError("num_frequencies must be positive.")
    if len(center) != 3 or len(scale) != 3:
        raise ValueError("center and scale must contain three values.")
    center_tensor = torch.as_tensor(
        center, device=xyz.device, dtype=torch.float32
    )
    scale_tensor = torch.as_tensor(
        scale, device=xyz.device, dtype=torch.float32
    )
    if bool((scale_tensor <= 0).any().item()):
        raise ValueError("scale values must be positive.")
    normalized = (xyz.float() - center_tensor) / scale_tensor
    frequencies = (
        torch.pow(
            torch.tensor(2.0, device=xyz.device),
            torch.arange(num_frequencies, device=xyz.device).float(),
        )
        * torch.pi
    )
    phase = normalized[..., None, :] * frequencies[:, None]
    components = []
    if include_input:
        components.append(normalized)
    components.extend((phase.sin().flatten(-2), phase.cos().flatten(-2)))
    return torch.cat(components, dim=-1)


def sample_view_features_at_grid(
    view_features: Tensor,
    projection_grid: Tensor,
) -> Tensor:
    """Bilinearly sample ``[B,V,H,W,D]`` features at ``[B,V,N,2]``."""

    if view_features.ndim != 5:
        raise ValueError("view_features must be [B,V,H,W,D].")
    if projection_grid.ndim != 4 or projection_grid.shape[-1] != 2:
        raise ValueError("projection_grid must be [B,V,N,2].")
    batch, views, height, width, channels = view_features.shape
    if projection_grid.shape[:2] != (batch, views):
        raise ValueError("feature and projection batch/view axes must match.")
    points = int(projection_grid.shape[2])
    sampled = F.grid_sample(
        view_features.permute(0, 1, 4, 2, 3).reshape(
            batch * views, channels, height, width
        ),
        projection_grid.reshape(batch * views, points, 1, 2).to(
            dtype=view_features.dtype
        ),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return sampled.reshape(batch, views, channels, points).permute(0, 1, 3, 2)


class MaskVisualHullTeacher(nn.Module):
    """Construct a fixed-width set of mask-supported 3D points."""

    def __init__(
        self,
        *,
        num_points: int = 8,
        ray_seeds: int = 16,
        depth_candidates: int = 64,
        depth_min: float = 0.10,
        depth_max: float = 2.00,
        mask_support_threshold: float = 0.10,
        foreground_threshold: float = 0.01,
        min_points_per_row: int = 2,
        parallax_sine_scale: float = 0.10,
        fallback_world_center: Sequence[float] = (0.0, 0.0, 0.5),
    ) -> None:
        super().__init__()
        if num_points < 1 or ray_seeds < 1 or depth_candidates < 2:
            raise ValueError("num_points/ray_seeds must be positive and depth_candidates >=2.")
        if not 0.0 < depth_min < depth_max:
            raise ValueError("depth range must satisfy 0 < depth_min < depth_max.")
        if not 0.0 <= mask_support_threshold <= 1.0:
            raise ValueError("mask_support_threshold must be in [0,1].")
        if not 0.0 <= foreground_threshold <= 1.0:
            raise ValueError("foreground_threshold must be in [0,1].")
        if min_points_per_row < 1 or min_points_per_row > num_points:
            raise ValueError("min_points_per_row must lie in [1,num_points].")
        if parallax_sine_scale <= 0.0:
            raise ValueError("parallax_sine_scale must be positive.")
        if len(fallback_world_center) != 3:
            raise ValueError("fallback_world_center must have three values.")
        self.num_points = int(num_points)
        self.ray_seeds = int(ray_seeds)
        self.depth_candidates = int(depth_candidates)
        self.depth_min = float(depth_min)
        self.depth_max = float(depth_max)
        self.mask_support_threshold = float(mask_support_threshold)
        self.foreground_threshold = float(foreground_threshold)
        self.min_points_per_row = int(min_points_per_row)
        self.parallax_sine_scale = float(parallax_sine_scale)
        self.register_buffer(
            "fallback_world_center",
            torch.as_tensor(fallback_world_center, dtype=torch.float32),
            persistent=False,
        )

    @staticmethod
    def _camera_origins(world_to_camera: Tensor) -> Tensor:
        rotation = world_to_camera[..., :3, :3].float()
        translation = world_to_camera[..., :3, 3].float()
        return -torch.einsum(
            "bvij,bvj->bvi", rotation.transpose(-1, -2), translation
        )

    def _parallax_weight(
        self,
        points: Tensor,
        world_to_camera: Tensor,
        eligible: Tensor,
    ) -> Tensor:
        origins = self._camera_origins(world_to_camera)
        rays = F.normalize(
            points[:, None, :, :].float() - origins[:, :, None, :],
            dim=-1,
            eps=1e-6,
        )
        cosine = torch.einsum("bvnd,bwnd->bvwn", rays, rays).clamp(-1.0, 1.0)
        pair_valid = eligible[:, :, None, None] & eligible[:, None, :, None]
        off_diagonal = ~torch.eye(
            eligible.shape[1], device=eligible.device, dtype=torch.bool
        )
        pair_valid = pair_valid & off_diagonal[None, :, :, None]
        sine = torch.sqrt((1.0 - cosine.square()).clamp_min(0.0))
        sine = sine.masked_fill(~pair_valid, 0.0)
        best = sine.amax(dim=(1, 2))
        return (best / self.parallax_sine_scale).clamp(0.0, 1.0)

    @torch.no_grad()
    def forward(
        self,
        *,
        target_masks: Tensor,
        mask_validity: Tensor,
        mask_confidence: Tensor,
        intrinsics: Tensor,
        world_to_camera: Tensor,
        image_sizes: Tensor,
        view_validity: Tensor,
    ) -> VisualHullTeacherOutput:
        if target_masks.ndim != 5 or target_masks.shape[2] != 1:
            raise ValueError("target_masks must be [B,V,1,H,W].")
        batch, views, _, mask_height, mask_width = target_masks.shape
        expected = {
            "mask_validity": (batch, views),
            "mask_confidence": (batch, views),
            "intrinsics": (batch, views, 3, 3),
            "world_to_camera": (batch, views, 4, 4),
            "image_sizes": (batch, views, 2),
            "view_validity": (batch, views),
        }
        values = {
            "mask_validity": mask_validity,
            "mask_confidence": mask_confidence,
            "intrinsics": intrinsics,
            "world_to_camera": world_to_camera,
            "image_sizes": image_sizes,
            "view_validity": view_validity,
        }
        for name, shape in expected.items():
            if tuple(values[name].shape) != shape:
                raise ValueError(f"{name} must have shape {shape}, got {tuple(values[name].shape)}.")
            if values[name].device != target_masks.device:
                raise ValueError("all visual-hull inputs must share a device.")
        if mask_validity.dtype != torch.bool or view_validity.dtype != torch.bool:
            raise TypeError("mask_validity and view_validity must be bool.")

        masks = torch.nan_to_num(
            target_masks.detach().float(), nan=0.0, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)
        confidence = torch.nan_to_num(
            mask_confidence.detach().float(), nan=0.0, posinf=0.0, neginf=0.0
        ).clamp(0.0, 1.0)
        foreground = masks[:, :, 0].flatten(2).sum(dim=-1) > 1e-4
        eligible = foreground & mask_validity & view_validity
        confidence = confidence * eligible.float()
        primary_view = eligible.float().argmax(dim=1)

        seed_xy = masks.new_zeros(batch, self.ray_seeds, 2)
        seed_validity = torch.zeros(
            batch, self.ray_seeds, device=masks.device, dtype=torch.bool
        )
        for batch_index in range(batch):
            view_index = int(primary_view[batch_index].item())
            indices = torch.nonzero(
                masks[batch_index, view_index, 0] > self.foreground_threshold,
                as_tuple=False,
            )
            if indices.numel() == 0:
                continue
            count = min(int(indices.shape[0]), self.ray_seeds)
            positions = torch.linspace(
                0, indices.shape[0] - 1, count, device=indices.device
            ).round().long()
            selected = indices[positions]
            seed_xy[batch_index, :count, 0] = selected[:, 1].float() / max(
                mask_width - 1, 1
            )
            seed_xy[batch_index, :count, 1] = selected[:, 0].float() / max(
                mask_height - 1, 1
            )
            seed_validity[batch_index, :count] = True

        batch_indices = torch.arange(batch, device=masks.device)
        camera_sizes = image_sizes.detach().float()
        primary_sizes = camera_sizes[batch_indices, primary_view]
        primary_pixels = torch.stack(
            (
                seed_xy[..., 0] * (primary_sizes[:, None, 1] - 1.0),
                seed_xy[..., 1] * (primary_sizes[:, None, 0] - 1.0),
            ),
            dim=-1,
        )
        homogeneous = torch.cat(
            (primary_pixels, torch.ones_like(primary_pixels[..., :1])), dim=-1
        )
        inverse_intrinsics = torch.linalg.inv(
            intrinsics[batch_indices, primary_view].float()
        )
        camera_rays = torch.einsum(
            "bij,bsj->bsi", inverse_intrinsics, homogeneous
        )
        depths = torch.linspace(
            self.depth_min,
            self.depth_max,
            self.depth_candidates,
            device=masks.device,
            dtype=torch.float32,
        )
        camera_points = camera_rays[:, :, None, :] * depths[None, None, :, None]
        camera_to_world = torch.linalg.inv(
            world_to_camera[batch_indices, primary_view].float()
        )
        camera_points_h = torch.cat(
            (camera_points, torch.ones_like(camera_points[..., :1])), dim=-1
        )
        candidates = torch.einsum(
            "bij,bsdj->bsdi", camera_to_world, camera_points_h
        )[..., :3]
        candidate_count = self.ray_seeds * self.depth_candidates
        candidates_flat = candidates.reshape(batch, candidate_count, 3)
        _, candidate_grid, candidate_depth = project_world_to_views(
            candidates_flat,
            intrinsics.float(),
            world_to_camera.float(),
            camera_sizes,
        )
        visible = (
            (candidate_grid.abs() <= 1.0).all(dim=-1)
            & (candidate_depth > 1e-2)
            & view_validity[:, :, None]
        )
        sampled_masks = F.grid_sample(
            masks.reshape(batch * views, 1, mask_height, mask_width),
            candidate_grid.reshape(batch * views, candidate_count, 1, 2),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).reshape(batch, views, candidate_count)
        raw_support = sampled_masks * visible.float()
        weighted_support = raw_support * confidence[:, :, None]
        supported_views = (
            raw_support >= self.mask_support_threshold
        ) & eligible[:, :, None]
        seed_candidate_validity = seed_validity[:, :, None].expand(
            -1, -1, self.depth_candidates
        ).reshape(batch, candidate_count)
        candidate_validity = (
            seed_candidate_validity
            & (eligible.sum(dim=1, keepdim=True) >= 2)
            & (supported_views.sum(dim=1) >= 2)
            & torch.isfinite(candidates_flat).all(dim=-1)
        )
        eligible_weights = confidence[:, :, None]
        mean_support = weighted_support.sum(dim=1) / eligible_weights.sum(
            dim=1
        ).clamp_min(1e-6)
        minimum_support = torch.where(
            eligible[:, :, None], raw_support, torch.ones_like(raw_support)
        ).amin(dim=1)
        candidate_score = minimum_support + 0.25 * mean_support

        score_by_ray = candidate_score.reshape(
            batch, self.ray_seeds, self.depth_candidates
        )
        valid_by_ray = candidate_validity.reshape(
            batch, self.ray_seeds, self.depth_candidates
        )
        selectable_score = score_by_ray.masked_fill(~valid_by_ray, -1e4)
        best_depth = selectable_score.argmax(dim=-1)
        best_score = selectable_score.gather(
            -1, best_depth[..., None]
        ).squeeze(-1)
        best_validity = valid_by_ray.gather(
            -1, best_depth[..., None]
        ).squeeze(-1)
        best_points = candidates.gather(
            2, best_depth[..., None, None].expand(-1, -1, 1, 3)
        ).squeeze(2)
        grid_by_ray = candidate_grid.reshape(
            batch, views, self.ray_seeds, self.depth_candidates, 2
        )
        best_grid = grid_by_ray.gather(
            3,
            best_depth[:, None, :, None, None].expand(-1, views, -1, 1, 2),
        ).squeeze(3)
        support_by_ray = raw_support.reshape(
            batch, views, self.ray_seeds, self.depth_candidates
        )
        best_support = support_by_ray.gather(
            3,
            best_depth[:, None, :, None].expand(-1, views, -1, 1),
        ).squeeze(3)

        points = self.fallback_world_center.view(1, 1, 3).expand(
            batch, self.num_points, 3
        ).clone()
        point_validity = torch.zeros(
            batch, self.num_points, device=masks.device, dtype=torch.bool
        )
        projection_grid = torch.zeros(
            batch, views, self.num_points, 2, device=masks.device
        )
        view_support = torch.zeros(
            batch, views, self.num_points, device=masks.device
        )
        selected_score = torch.zeros(
            batch, self.num_points, device=masks.device
        )
        for batch_index in range(batch):
            available = torch.nonzero(
                best_validity[batch_index], as_tuple=False
            ).flatten()
            if available.numel() == 0:
                continue
            first = available[best_score[batch_index, available].argmax()]
            selected_rays = [first]
            count = min(self.num_points, int(available.numel()))
            while len(selected_rays) < count:
                selected_tensor = torch.stack(selected_rays)
                remaining = available[~torch.isin(available, selected_tensor)]
                distance = torch.cdist(
                    best_points[batch_index, remaining].float().unsqueeze(0),
                    best_points[batch_index, selected_tensor].float().unsqueeze(0),
                ).squeeze(0).amin(dim=-1)
                tie_break = 1e-4 * best_score[batch_index, remaining]
                selected_rays.append(remaining[(distance + tie_break).argmax()])
            selected_tensor = torch.stack(selected_rays)
            count = int(selected_tensor.numel())
            points[batch_index, :count] = best_points[
                batch_index, selected_tensor
            ]
            point_validity[batch_index, :count] = True
            projection_grid[batch_index, :, :count] = best_grid[
                batch_index, :, selected_tensor
            ]
            view_support[batch_index, :, :count] = best_support[
                batch_index, :, selected_tensor
            ]
            selected_score[batch_index, :count] = best_score[
                batch_index, selected_tensor
            ]

        row_validity = point_validity.sum(dim=1) >= self.min_points_per_row
        point_validity = point_validity & row_validity[:, None]
        projected_visible = (
            (projection_grid.abs() <= 1.0).all(dim=-1)
            & (view_support >= self.mask_support_threshold)
            & eligible[:, :, None]
            & point_validity[:, None, :]
        )
        parallax = self._parallax_weight(points, world_to_camera, eligible)
        confidence_geomean = torch.exp(
            (
                confidence.clamp_min(1e-6).log() * eligible.float()
            ).sum(dim=1)
            / eligible.float().sum(dim=1).clamp_min(1.0)
        )
        point_confidence = (
            selected_score.clamp(0.0, 1.0)
            * confidence_geomean[:, None]
            * parallax
            * point_validity.float()
        ).clamp(0.0, 1.0)
        valid_float = point_validity.float()
        metrics = {
            "row_valid_fraction": row_validity.float().mean(),
            "point_valid_fraction": valid_float.mean(),
            "mean_points_per_row": valid_float.sum(dim=1).mean(),
            "mean_point_confidence": point_confidence.sum()
            / valid_float.sum().clamp_min(1.0),
            "mean_view_support": (
                view_support * projected_visible.float()
            ).sum()
            / projected_visible.float().sum().clamp_min(1.0),
            "mean_parallax_weight": (parallax * valid_float).sum()
            / valid_float.sum().clamp_min(1.0),
        }
        return VisualHullTeacherOutput(
            xyz_world=points,
            point_validity=point_validity,
            projection_grid=projection_grid,
            view_support=view_support,
            view_validity=projected_visible,
            point_confidence=point_confidence,
            metrics={name: value.detach() for name, value in metrics.items()},
        )
