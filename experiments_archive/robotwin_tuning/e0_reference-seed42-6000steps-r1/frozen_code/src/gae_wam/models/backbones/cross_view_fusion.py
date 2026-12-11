"""Target-centric calibrated cross-view residual fusion for FLUX.2."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry_correspondence import (
    epipolar_point_distances,
    fundamental_matrices_from_calibration,
    patch_center_pixels,
)
from .distributed_reduction import ddp_global_weighted_mean
from .target_view_layout import (
    merge_flux2_mosaic_feature_deltas,
    split_flux2_mosaic_features,
)


Tensor = torch.Tensor


@dataclass
class CrossViewFusionOutput:
    fused_features: Tensor
    residual: Tensor
    metrics: Dict[str, Tensor] = field(default_factory=dict)
    attention_probabilities: Optional[Tensor] = None


def _plucker_camera_rays(
    intrinsics: Tensor,
    world_to_camera: Tensor,
    image_sizes: Tensor,
    *,
    grid_height: int,
    grid_width: int,
    eps: float,
) -> Tensor:
    """Return world-frame Pluecker rays as ``[B,V,P,6]``."""

    pixels = patch_center_pixels(
        image_sizes,
        grid_height=grid_height,
        grid_width=grid_width,
    ).float()
    camera_directions = torch.einsum(
        "bvij,bvpj->bvpi", torch.linalg.inv(intrinsics.float()), pixels
    )
    camera_directions = F.normalize(camera_directions, dim=-1, eps=eps)
    camera_to_world = torch.linalg.inv(world_to_camera.float())
    world_directions = torch.einsum(
        "bvij,bvpj->bvpi",
        camera_to_world[..., :3, :3],
        camera_directions,
    )
    world_directions = F.normalize(world_directions, dim=-1, eps=eps)
    origins = camera_to_world[..., :3, 3].unsqueeze(-2).expand_as(
        world_directions
    )
    moments = torch.cross(origins, world_directions, dim=-1)
    return torch.cat((world_directions, moments), dim=-1)


class TargetCentricEpipolarFusion(nn.Module):
    """A small view-aware attention adapter with an exact identity start."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        attention_dim: int = 256,
        num_heads: int = 4,
        epipolar_threshold_px: float = 24.0,
        geometry_temperature_px: float = 8.0,
        mask_threshold: float = 0.05,
        mask_pooling_mode: str = "bilinear",
        max_candidates: int = 32,
        min_camera_baseline: float = 1e-4,
        residual_strength: float = 1.0,
        max_relative_residual: Optional[float] = None,
        use_ray_encoding: bool = True,
        correspondence_hard_negative_margin: float = 0.20,
        correspondence_hard_negative_weight: float = 0.25,
        correspondence_global_reduction_enabled: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim)
        attention_dim = int(attention_dim)
        num_heads = int(num_heads)
        if hidden_dim <= 0 or attention_dim <= 0 or num_heads <= 0:
            raise ValueError("hidden_dim, attention_dim, and num_heads must be positive.")
        if attention_dim % num_heads:
            raise ValueError("attention_dim must be divisible by num_heads.")
        if epipolar_threshold_px <= 0.0 or geometry_temperature_px <= 0.0:
            raise ValueError("epipolar thresholds/temperature must be positive.")
        if not 0.0 <= mask_threshold <= 1.0:
            raise ValueError("mask_threshold must be in [0,1].")
        mask_pooling_mode = str(mask_pooling_mode).strip().lower()
        if mask_pooling_mode not in {"bilinear", "area", "max"}:
            raise ValueError(
                "mask_pooling_mode must be one of {'bilinear','area','max'}."
            )
        if max_candidates <= 0:
            raise ValueError("max_candidates must be positive.")
        if min_camera_baseline < 0.0 or residual_strength < 0.0 or eps <= 0.0:
            raise ValueError("baseline/strength must be non-negative and eps positive.")
        if max_relative_residual is not None and max_relative_residual <= 0.0:
            raise ValueError("max_relative_residual must be positive or None.")
        if correspondence_hard_negative_margin < 0.0:
            raise ValueError("correspondence hard-negative margin must be non-negative.")
        if correspondence_hard_negative_weight < 0.0:
            raise ValueError("correspondence hard-negative weight must be non-negative.")

        self.hidden_dim = hidden_dim
        self.attention_dim = attention_dim
        self.num_heads = num_heads
        self.head_dim = attention_dim // num_heads
        self.epipolar_threshold_px = float(epipolar_threshold_px)
        self.geometry_temperature_px = float(geometry_temperature_px)
        self.mask_threshold = float(mask_threshold)
        self.mask_pooling_mode = mask_pooling_mode
        self.max_candidates = int(max_candidates)
        self.min_camera_baseline = float(min_camera_baseline)
        self.residual_strength = float(residual_strength)
        self.max_relative_residual = (
            None
            if max_relative_residual is None
            else float(max_relative_residual)
        )
        self.use_ray_encoding = bool(use_ray_encoding)
        self.correspondence_hard_negative_margin = float(
            correspondence_hard_negative_margin
        )
        self.correspondence_hard_negative_weight = float(
            correspondence_hard_negative_weight
        )
        self.correspondence_global_reduction_enabled = bool(
            correspondence_global_reduction_enabled
        )
        self.eps = float(eps)

        self.input_norm = nn.LayerNorm(hidden_dim)
        self.query_projection = nn.Linear(hidden_dim, attention_dim, bias=False)
        self.key_projection = nn.Linear(hidden_dim, attention_dim, bias=False)
        self.value_projection = nn.Linear(hidden_dim, attention_dim, bias=False)
        self.ray_projection = (
            nn.Linear(6, attention_dim, bias=False)
            if self.use_ray_encoding
            else None
        )
        self.output_projection = nn.Linear(attention_dim, hidden_dim, bias=False)


        nn.init.zeros_(self.output_projection.weight)

    def _correspondence_objective(
        self,
        *,
        probabilities: Tensor,
        logits: Tensor,
        candidate: Tensor,
        projection_grid: Tensor,
        teacher_view_validity: Tensor,
        point_validity: Tensor,
        point_confidence: Tensor,
        view_support: Tensor,
        image_sizes: Tensor,
        grid_height: int,
        grid_width: int,
    ) -> Dict[str, Tensor]:
        """Supervise attention with projections of the same analytic 3D point."""

        batch, heads, sequence, destination_sequence = probabilities.shape
        if sequence != destination_sequence:
            raise ValueError("Cross-view attention probabilities must be square.")
        views = int(projection_grid.shape[1])
        points = int(projection_grid.shape[2])
        tokens_per_view = int(grid_height) * int(grid_width)
        if sequence != views * tokens_per_view:
            raise ValueError("Teacher view/grid axes do not match attention sequence.")
        expected = {
            "teacher_view_validity": (batch, views, points),
            "point_validity": (batch, points),
            "point_confidence": (batch, points),
            "view_support": (batch, views, points),
            "image_sizes": (batch, views, 2),
        }
        for name, value in (
            ("teacher_view_validity", teacher_view_validity),
            ("point_validity", point_validity),
            ("point_confidence", point_confidence),
            ("view_support", view_support),
            ("image_sizes", image_sizes),
        ):
            if tuple(value.shape) != expected[name]:
                raise ValueError(
                    f"{name} must be {expected[name]}, got {tuple(value.shape)}."
                )
            if value.device != probabilities.device:
                raise ValueError("Correspondence teacher tensors must share the attention device.")
        if projection_grid.shape != (batch, views, points, 2):
            raise ValueError("projection_grid must be [B,V,N,2].")
        if projection_grid.device != probabilities.device:
            raise ValueError("projection_grid must share the attention device.")
        if teacher_view_validity.dtype != torch.bool or point_validity.dtype != torch.bool:
            raise TypeError("Teacher view/point validity must be bool.")
        for name, value in (
            ("projection_grid", projection_grid),
            ("point_confidence", point_confidence),
            ("view_support", view_support),
            ("image_sizes", image_sizes),
        ):
            if not bool(torch.isfinite(value.detach().float()).all().item()):
                raise ValueError(f"{name} must be finite.")

        grid = projection_grid.detach().float()
        in_bounds = (grid.abs() <= 1.0).all(dim=-1)


        pixel_x = (
            (grid[..., 0] + 1.0)
            * 0.5
            * (image_sizes[..., 1, None].float() - 1.0).clamp_min(0.0)
        )
        pixel_y = (
            (grid[..., 1] + 1.0)
            * 0.5
            * (image_sizes[..., 0, None].float() - 1.0).clamp_min(0.0)
        )
        x = torch.floor(
            pixel_x
            * float(grid_width)
            / image_sizes[..., 1, None].float().clamp_min(1.0)
        ).long().clamp(0, grid_width - 1)
        y = torch.floor(
            pixel_y
            * float(grid_height)
            / image_sizes[..., 0, None].float().clamp_min(1.0)
        ).long().clamp(0, grid_height - 1)
        local_index = y * grid_width + x
        view_offset = (
            torch.arange(views, device=grid.device).view(1, views, 1)
            * tokens_per_view
        )
        global_index = local_index + view_offset

        source_index = global_index[:, :, None, :].expand(
            -1, -1, views, -1
        )
        destination_index = global_index[:, None, :, :].expand(
            -1, views, -1, -1
        )
        off_diagonal = ~torch.eye(
            views, device=grid.device, dtype=torch.bool
        )
        pair_validity = (
            point_validity[:, None, None, :]
            & teacher_view_validity[:, :, None, :]
            & teacher_view_validity[:, None, :, :]
            & in_bounds[:, :, None, :]
            & in_bounds[:, None, :, :]
            & off_diagonal[None, :, :, None]
        )
        pair_weight = (
            point_confidence[:, None, None, :].detach().float()
            * (
                view_support[:, :, None, :].detach().float().clamp(0.0, 1.0)
                * view_support[:, None, :, :].detach().float().clamp(0.0, 1.0)
            ).sqrt()
            * pair_validity.float()
        )

        flat_source = source_index.reshape(batch, -1)
        flat_destination = destination_index.reshape(batch, -1)
        batch_index = torch.arange(batch, device=grid.device)[:, None].expand_as(
            flat_source
        )
        positive_is_candidate = candidate[
            batch_index, flat_source, flat_destination
        ].reshape_as(pair_validity)
        supervised_weight = pair_weight * positive_is_candidate.float()
        flat_weight = supervised_weight.reshape(batch, -1)

        mean_probability = probabilities.float().mean(dim=1)
        positive_probability = mean_probability[
            batch_index, flat_source, flat_destination
        ]
        positive_nll = -positive_probability.clamp_min(self.eps).log()
        attention_ce = ddp_global_weighted_mean(
            positive_nll,
            flat_weight,
            enabled=self.correspondence_global_reduction_enabled,
        )

        positive_matrix = torch.zeros_like(candidate)
        positive_flat = supervised_weight.reshape(batch, -1) > 0.0
        positive_matrix[
            batch_index[positive_flat],
            flat_source[positive_flat],
            flat_destination[positive_flat],
        ] = True
        mean_logits = logits.float().mean(dim=1)
        negative_mask = candidate & ~positive_matrix
        hard_negative_by_source = mean_logits.masked_fill(
            ~negative_mask, float("-inf")
        ).amax(dim=-1)
        hard_negative_exists = torch.isfinite(hard_negative_by_source)
        positive_logit = mean_logits[
            batch_index, flat_source, flat_destination
        ]
        hard_negative = hard_negative_by_source.gather(1, flat_source)
        hard_weight = flat_weight * hard_negative_exists.gather(
            1, flat_source
        ).float()
        margin_value = F.relu(
            self.correspondence_hard_negative_margin
            - positive_logit
            + hard_negative.nan_to_num(neginf=0.0)
        )
        hard_negative_loss = ddp_global_weighted_mean(
            margin_value,
            hard_weight,
            enabled=self.correspondence_global_reduction_enabled,
        )
        total = attention_ce + (
            self.correspondence_hard_negative_weight * hard_negative_loss
        )

        pair_weight_flat = pair_weight.reshape(batch, -1)
        local_denominator = flat_weight.sum().clamp_min(1.0)
        top1 = mean_probability.argmax(dim=-1)
        top1_correct = top1.gather(1, flat_source) == flat_destination
        metrics = {


            "correspondence_loss": total,
            "correspondence_attention_ce": attention_ce.detach(),
            "correspondence_hard_negative_loss": hard_negative_loss.detach(),
            "correspondence_positive_attention": (
                positive_probability.detach() * flat_weight
            ).sum()
            / local_denominator,
            "correspondence_top1_accuracy": (
                top1_correct.detach().float() * flat_weight
            ).sum()
            / local_denominator,
            "correspondence_positive_candidate_fraction": (
                supervised_weight.sum()
                / pair_weight_flat.sum().clamp_min(1.0)
            ).detach(),
            "correspondence_hard_negative_fraction": (
                hard_weight.sum() / flat_weight.sum().clamp_min(1.0)
            ).detach(),
            "correspondence_supervision_weight": flat_weight.detach().sum(),
            "correspondence_positive_pairs": (
                flat_weight.detach() > 0.0
            ).float().sum(),
        }
        return metrics

    @staticmethod
    def _validate_inputs(
        mosaic_features: Tensor,
        target_masks: Tensor,
        mask_validity: Tensor,
        mask_confidence: Tensor,
        intrinsics: Tensor,
        world_to_camera: Tensor,
        image_sizes: Tensor,
        view_validity: Tensor,
    ) -> tuple[int, int]:
        if mosaic_features.ndim != 3 or not mosaic_features.is_floating_point():
            raise ValueError("mosaic_features must be floating [B,N,D].")
        if target_masks.ndim != 5 or target_masks.shape[2] != 1:
            raise ValueError("target_masks must be [B,V,1,H,W].")
        batch, views = map(int, target_masks.shape[:2])
        expected_view = (batch, views)
        for name, value in (
            ("mask_validity", mask_validity),
            ("mask_confidence", mask_confidence),
            ("view_validity", view_validity),
        ):
            if tuple(value.shape) != expected_view:
                raise ValueError(f"{name} must be {expected_view}, got {tuple(value.shape)}.")
        if mask_validity.dtype != torch.bool or view_validity.dtype != torch.bool:
            raise TypeError("mask_validity and view_validity must be bool.")
        if intrinsics.shape != (batch, views, 3, 3):
            raise ValueError("intrinsics must be [B,V,3,3].")
        if world_to_camera.shape != (batch, views, 4, 4):
            raise ValueError("world_to_camera must be [B,V,4,4].")
        if image_sizes.shape != (batch, views, 2):
            raise ValueError("image_sizes must be [B,V,2].")
        if views < 2:
            raise ValueError("Cross-view fusion requires at least two views.")
        values = (
            mosaic_features,
            target_masks,
            mask_validity,
            mask_confidence,
            intrinsics,
            world_to_camera,
            image_sizes,
            view_validity,
        )
        if any(value.device != mosaic_features.device for value in values[1:]):
            raise ValueError("All cross-view fusion inputs must share a device.")
        for name, value in (
            ("mosaic_features", mosaic_features),
            ("target_masks", target_masks),
            ("mask_confidence", mask_confidence),
            ("intrinsics", intrinsics),
            ("world_to_camera", world_to_camera),
            ("image_sizes", image_sizes),
        ):
            if not bool(torch.isfinite(value.detach().float()).all().item()):
                raise ValueError(f"{name} must contain only finite values.")
        if bool(((mask_confidence < 0.0) | (mask_confidence > 1.0)).any().item()):
            raise ValueError("mask_confidence must lie in [0,1].")
        return batch, views

    def forward(
        self,
        mosaic_features: Tensor,
        *,
        image_height: int,
        image_width: int,
        num_views: int,
        view_layout: str,
        view_feature_size: tuple[int, int],
        target_masks: Tensor,
        mask_validity: Tensor,
        mask_confidence: Tensor,
        intrinsics: Tensor,
        world_to_camera: Tensor,
        image_sizes: Tensor,
        view_validity: Tensor,
        supervision_mask_validity: Optional[Tensor] = None,
        correspondence_projection_grid: Optional[Tensor] = None,
        correspondence_view_validity: Optional[Tensor] = None,
        correspondence_point_validity: Optional[Tensor] = None,
        correspondence_point_confidence: Optional[Tensor] = None,
        correspondence_view_support: Optional[Tensor] = None,
        correspondence_teacher_metrics: Optional[Dict[str, Tensor]] = None,
        return_attention: bool = False,
    ) -> CrossViewFusionOutput:
        batch, views = self._validate_inputs(
            mosaic_features,
            target_masks,
            mask_validity,
            mask_confidence,
            intrinsics,
            world_to_camera,
            image_sizes,
            view_validity,
        )
        if views != int(num_views):
            raise ValueError(f"target_masks V={views}, but num_views={num_views}.")
        if int(mosaic_features.shape[-1]) != self.hidden_dim:
            raise ValueError(
                f"mosaic feature dim {mosaic_features.shape[-1]} does not match "
                f"hidden_dim={self.hidden_dim}."
            )
        grid_height, grid_width = map(int, view_feature_size)
        if grid_height <= 0 or grid_width <= 0:
            raise ValueError("view_feature_size must contain positive values.")

        view_grid, native_sizes = split_flux2_mosaic_features(
            mosaic_features,
            image_height=int(image_height),
            image_width=int(image_width),
            num_views=views,
            view_layout=view_layout,
            output_size=(grid_height, grid_width),
        )
        points = grid_height * grid_width
        features = view_grid.reshape(batch, views, points, self.hidden_dim)
        flat_masks = target_masks.reshape(
            batch * views, 1, target_masks.shape[-2], target_masks.shape[-1]
        ).float()
        if self.mask_pooling_mode == "max":
            pooled_masks = F.adaptive_max_pool2d(
                flat_masks, (grid_height, grid_width)
            )
        elif self.mask_pooling_mode == "area":
            pooled_masks = F.interpolate(
                flat_masks, size=(grid_height, grid_width), mode="area"
            )
        else:
            pooled_masks = F.interpolate(
                flat_masks,
                size=(grid_height, grid_width),
                mode="bilinear",
                align_corners=False,
            )
        masks = pooled_masks.reshape(batch, views, points).clamp(0.0, 1.0)
        runtime_valid_views = mask_validity & view_validity
        if supervision_mask_validity is None:
            valid_views = runtime_valid_views
        else:
            if (
                supervision_mask_validity.shape != (batch, views)
                or supervision_mask_validity.dtype != torch.bool
                or supervision_mask_validity.device != mosaic_features.device
            ):
                raise ValueError(
                    "supervision_mask_validity must be bool [B,V] on the fusion device."
                )
            valid_views = supervision_mask_validity & view_validity
        if bool(
            (
                valid_views
                & (image_sizes.float() <= 0.0).any(dim=-1)
            ).any().item()
        ):
            raise ValueError("Valid camera image sizes must be positive.")
        eye3 = torch.eye(
            3, device=intrinsics.device, dtype=intrinsics.dtype
        ).view(1, 1, 3, 3)
        eye4 = torch.eye(
            4, device=world_to_camera.device, dtype=world_to_camera.dtype
        ).view(1, 1, 4, 4)
        safe_intrinsics = torch.where(
            valid_views[..., None, None], intrinsics, eye3
        )
        safe_world_to_camera = torch.where(
            valid_views[..., None, None], world_to_camera, eye4
        )
        safe_image_sizes = torch.where(
            valid_views[..., None],
            image_sizes,
            torch.ones_like(image_sizes),
        )

        with torch.autocast(device_type=mosaic_features.device.type, enabled=False):
            fundamental = fundamental_matrices_from_calibration(
                safe_intrinsics.float(),
                safe_world_to_camera.float(),
                eps=self.eps,
            )
            centers = patch_center_pixels(
                safe_image_sizes.float(),
                grid_height=grid_height,
                grid_width=grid_width,
            )
            epipolar = epipolar_point_distances(
                fundamental, centers, eps=self.eps
            )
            rays = _plucker_camera_rays(
                safe_intrinsics.float(),
                safe_world_to_camera.float(),
                safe_image_sizes.float(),
                grid_height=grid_height,
                grid_width=grid_width,
                eps=self.eps,
            )
            camera_centers = torch.linalg.inv(safe_world_to_camera.float())[
                ..., :3, 3
            ]
            baseline = torch.cdist(camera_centers, camera_centers)

        foreground = masks >= self.mask_threshold
        off_diagonal = ~torch.eye(
            views, device=mosaic_features.device, dtype=torch.bool
        )
        pair_valid = (
            valid_views[:, :, None]
            & valid_views[:, None, :]
            & off_diagonal[None]
            & (baseline > self.min_camera_baseline)
        )
        candidate = (
            foreground[:, :, None, :, None]
            & foreground[:, None, :, None, :]
            & pair_valid[:, :, :, None, None]
            & (epipolar <= self.epipolar_threshold_px)
        )

        candidate_flat = candidate.permute(0, 1, 3, 2, 4).reshape(
            batch, views * points, views * points
        )
        epipolar_flat = epipolar.permute(0, 1, 3, 2, 4).reshape(
            batch, views * points, views * points
        )
        if self.max_candidates < views * points:
            candidate_distance = epipolar_flat.masked_fill(
                ~candidate_flat, float("inf")
            )
            k = min(self.max_candidates, views * points)
            _, top_indices = torch.topk(
                candidate_distance, k=k, dim=-1, largest=False
            )
            sparse = torch.zeros_like(candidate_flat)
            sparse.scatter_(2, top_indices, True)
            candidate_flat = candidate_flat & sparse

        normalized = self.input_norm(features)
        query = self.query_projection(normalized)
        key = self.key_projection(normalized)
        value = self.value_projection(normalized)
        if self.ray_projection is not None:
            ray_embedding = self.ray_projection(rays.to(query.dtype))
            query = query + ray_embedding
            key = key + ray_embedding
        sequence = views * points
        query = query.reshape(batch, sequence, self.num_heads, self.head_dim).transpose(1, 2)
        key = key.reshape(batch, sequence, self.num_heads, self.head_dim).transpose(1, 2)
        value = value.reshape(batch, sequence, self.num_heads, self.head_dim).transpose(1, 2)
        logits = torch.matmul(query.float(), key.float().transpose(-2, -1))
        logits = logits * (self.head_dim ** -0.5)
        logits = logits - epipolar_flat[:, None].float() / self.geometry_temperature_px
        masked_logits = logits.masked_fill(~candidate_flat[:, None], -1.0e4)
        probabilities = torch.softmax(masked_logits, dim=-1)
        probabilities = probabilities * candidate_flat[:, None].float()
        probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True).clamp_min(
            self.eps
        )
        teacher_fields = (
            correspondence_projection_grid,
            correspondence_view_validity,
            correspondence_point_validity,
            correspondence_point_confidence,
            correspondence_view_support,
        )
        if any(value is not None for value in teacher_fields) and not all(
            value is not None for value in teacher_fields
        ):
            raise ValueError(
                "Correspondence supervision requires all teacher projection fields."
            )
        correspondence_metrics: Dict[str, Tensor] = {}
        if all(value is not None for value in teacher_fields):
            correspondence_metrics = self._correspondence_objective(
                probabilities=probabilities,
                logits=logits,
                candidate=candidate_flat,
                projection_grid=correspondence_projection_grid,
                teacher_view_validity=correspondence_view_validity,
                point_validity=correspondence_point_validity,
                point_confidence=correspondence_point_confidence,
                view_support=correspondence_view_support,
                image_sizes=safe_image_sizes,
                grid_height=grid_height,
                grid_width=grid_width,
            )
        attended = torch.matmul(probabilities.to(value.dtype), value)
        attended = attended.transpose(1, 2).reshape(
            batch, views, points, self.attention_dim
        )
        view_delta = self.output_projection(attended)
        query_weight = (
            masks
            * mask_confidence[..., None].float()
            * runtime_valid_views[..., None].float()
            * candidate_flat.any(dim=-1).reshape(batch, views, points).float()
        ).to(dtype=view_delta.dtype)
        view_delta = view_delta * query_weight[..., None]
        view_delta_grid = view_delta.reshape(
            batch, views, grid_height, grid_width, self.hidden_dim
        )
        mosaic_delta = merge_flux2_mosaic_feature_deltas(
            view_delta_grid,
            image_height=int(image_height),
            image_width=int(image_width),
            num_views=views,
            view_layout=view_layout,
            native_feature_sizes=native_sizes,
        )
        residual = self.residual_strength * mosaic_delta
        residual_cap_scale = torch.ones(
            batch, device=residual.device, dtype=torch.float32
        )
        if self.max_relative_residual is not None:
            feature_rms_per_sample = mosaic_features.detach().float().square().mean(
                dim=(1, 2)
            ).sqrt()
            residual_rms_per_sample = residual.float().square().mean(
                dim=(1, 2)
            ).sqrt()
            residual_cap_scale = (
                float(self.max_relative_residual)
                * feature_rms_per_sample
                / residual_rms_per_sample.detach().clamp_min(self.eps)
            ).clamp(max=1.0)
            residual = residual * residual_cap_scale.to(
                dtype=residual.dtype
            )[:, None, None]
        fused = mosaic_features + residual

        candidate_count = candidate_flat.detach().sum(dim=-1).float()
        active = candidate_count > 0
        target_queries = foreground.reshape(batch, sequence) & valid_views[
            :, :, None
        ].expand(-1, -1, points).reshape(batch, sequence)
        probability_float = probabilities.detach().float()
        entropy = -(
            probability_float
            * probability_float.clamp_min(self.eps).log()
        ).sum(dim=-1).mean(dim=1)
        metrics = {
            "active_query_fraction": active.float().mean(),
            "active_target_query_fraction": (
                (active & target_queries).float().sum()
                / target_queries.float().sum().clamp_min(1.0)
            ),
            "mean_candidates_per_active_query": (
                candidate_count.sum() / active.float().sum().clamp_min(1.0)
            ),
            "attention_entropy": (
                (entropy * active.float()).sum()
                / active.float().sum().clamp_min(1.0)
            ),
            "residual_rms": residual.detach().float().square().mean().sqrt(),
            "relative_residual_rms": (
                residual.detach().float().square().mean().sqrt()
                / mosaic_features.detach().float().square().mean().sqrt().clamp_min(
                    self.eps
                )
            ),
            "output_projection_weight_rms": self.output_projection.weight.detach()
            .float()
            .square()
            .mean()
            .sqrt(),
            "runtime_active_query_fraction": (
                active
                & runtime_valid_views[:, :, None]
                .expand(-1, -1, points)
                .reshape(batch, sequence)
            ).float().mean(),
            "residual_cap_scale_mean": residual_cap_scale.detach().mean(),
            "residual_cap_active_fraction": (
                residual_cap_scale.detach() < 1.0
            ).float().mean(),
        }
        metrics.update(correspondence_metrics)
        if correspondence_teacher_metrics is not None:
            if not isinstance(correspondence_teacher_metrics, dict):
                raise TypeError("correspondence_teacher_metrics must be a mapping.")
            for name, value in correspondence_teacher_metrics.items():
                if not torch.is_tensor(value) or value.numel() != 1:
                    raise ValueError(
                        "Correspondence teacher metrics must be scalar tensors."
                    )
                metrics[f"teacher_{name}"] = value.detach().to(
                    device=mosaic_features.device, dtype=torch.float32
                )
        return CrossViewFusionOutput(
            fused_features=fused,
            residual=residual,
            metrics=metrics,
            attention_probabilities=(
                probabilities if return_attention else None
            ),
        )
