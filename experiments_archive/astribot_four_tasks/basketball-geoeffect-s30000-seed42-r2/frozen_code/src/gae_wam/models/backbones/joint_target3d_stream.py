"""Native current-to-future Target3D stream for ImageWAM."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .distributed_reduction import ddp_global_weighted_mean
from .target_geometry import project_world_to_views


Tensor = torch.Tensor


@dataclass
class FutureTarget3DTargets:
    """Mask-derived training target for the future Target3D modality."""

    state: Tensor
    state_valid: Tensor
    reference: Tensor
    reference_valid: Tensor
    visibility: Tensor
    confidence: Tensor


@dataclass
class JointTarget3DStreamOutput:
    """Causal output routed to the policy plus training-only objectives."""

    future_tokens: Tensor
    future_reference: Tensor
    future_visibility: Tensor
    future_uncertainty: Tensor
    future_geometry_confidence: Tensor
    predicted_state: Tensor
    losses: Dict[str, Tensor] = field(default_factory=dict)
    diagnostics: Dict[str, Tensor] = field(default_factory=dict)


def _masked_mean(
    value: Tensor,
    valid: Tensor,
    *,
    global_masked_mean_enabled: bool = False,
) -> Tensor:
    weights = valid.to(device=value.device, dtype=torch.float32)
    return ddp_global_weighted_mean(
        value,
        weights,
        enabled=global_masked_mean_enabled,
    )


class JointTarget3DStream(nn.Module):
    """Conditional flow head for a compact future Target3D state."""

    per_view_state_dim = 4

    def __init__(
        self,
        *,
        token_dim: int,
        text_dim: int,
        num_tokens: int,
        max_views: int = 3,
        num_layers: int = 2,
        num_heads: int = 4,
        workspace_center: Sequence[float] = (0.0, 0.0, 0.5),
        workspace_scale: Sequence[float] = (0.5, 0.5, 0.5),
        preserve_current_offset_max: float = 0.0,
        detach_current_condition: bool = False,
        projection_distance_size: int = 32,
        projection_distance_scale: float = 0.20,
        global_masked_mean_enabled: bool = False,
    ) -> None:
        super().__init__()
        if token_dim <= 0 or text_dim <= 0 or num_tokens <= 0:
            raise ValueError("Target3D dimensions must be positive.")
        if max_views <= 0:
            raise ValueError("max_views must be positive.")
        if num_layers <= 0:
            raise ValueError("num_layers must be positive.")
        if num_heads <= 0 or token_dim % num_heads:
            raise ValueError("num_heads must divide token_dim.")
        if preserve_current_offset_max < 0:
            raise ValueError("preserve_current_offset_max must be non-negative.")
        if projection_distance_size <= 0:
            raise ValueError("projection_distance_size must be positive.")
        if projection_distance_scale <= 0:
            raise ValueError("projection_distance_scale must be positive.")

        center = torch.as_tensor(workspace_center, dtype=torch.float32)
        scale = torch.as_tensor(workspace_scale, dtype=torch.float32)
        if center.shape != (3,) or scale.shape != (3,) or bool((scale <= 0).any()):
            raise ValueError(
                "workspace_center/workspace_scale must contain three values; "
                "workspace_scale must be positive."
            )
        self.token_dim = int(token_dim)
        self.text_dim = int(text_dim)
        self.num_tokens = int(num_tokens)
        self.max_views = int(max_views)
        self.state_dim = 3 + self.per_view_state_dim * self.max_views
        self.preserve_current_offset_max = float(preserve_current_offset_max)
        self.detach_current_condition = bool(detach_current_condition)
        self.projection_distance_size = int(projection_distance_size)
        self.projection_distance_scale = float(projection_distance_scale)
        self.global_masked_mean_enabled = bool(global_masked_mean_enabled)
        self.register_buffer("workspace_center", center, persistent=True)
        self.register_buffer("workspace_scale", scale, persistent=True)

        self.current_norm = nn.LayerNorm(self.token_dim)
        self.current_reference_encoder = nn.Sequential(
            nn.Linear(3, self.token_dim),
            nn.SiLU(),
            nn.Linear(self.token_dim, self.token_dim),
        )
        self.state_encoder = nn.Sequential(
            nn.Linear(self.state_dim, self.token_dim),
            nn.SiLU(),
            nn.Linear(self.token_dim, self.token_dim),
        )
        self.text_encoder = nn.Sequential(
            nn.LayerNorm(self.text_dim),
            nn.Linear(self.text_dim, self.token_dim),
        )
        self.time_encoder = nn.Sequential(
            nn.Linear(4, self.token_dim),
            nn.SiLU(),
            nn.Linear(self.token_dim, self.token_dim),
        )
        self.future_slots = nn.Parameter(
            torch.randn(self.num_tokens, self.token_dim) * 0.02
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.token_dim,
            nhead=num_heads,
            dim_feedforward=4 * self.token_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.output_norm = nn.LayerNorm(self.token_dim)
        self.flow_head = nn.Linear(self.token_dim, self.state_dim)
        self.future_token_head = nn.Sequential(
            nn.Linear(self.token_dim, 2 * self.token_dim),
            nn.SiLU(),
            nn.Linear(2 * self.token_dim, self.token_dim),
        )
        self.token_state_decoder = nn.Linear(self.token_dim, self.state_dim)
        self.confidence_head = nn.Linear(self.token_dim, 1)
        self.uncertainty_head = nn.Linear(self.token_dim, 3)

    def _normalize_reference(self, reference: Tensor) -> Tensor:
        return (
            reference.float() - self.workspace_center.view(1, 1, 3)
        ) / self.workspace_scale.view(1, 1, 3)

    def _denormalize_reference(self, reference: Tensor) -> Tensor:


        bounded = 4.0 * torch.tanh(reference.float() / 4.0)
        return (
            bounded * self.workspace_scale.view(1, 1, 3)
            + self.workspace_center.view(1, 1, 3)
        )

    @staticmethod
    def _time_features(timestep: Tensor) -> Tensor:
        if timestep.ndim == 1:
            timestep = timestep[:, None]
        if timestep.ndim != 2 or timestep.shape[1] != 1:
            raise ValueError("timestep must be [B] or [B,1].")
        return torch.cat(
            (
                timestep,
                timestep.square(),
                torch.sin(math.pi * timestep),
                torch.cos(math.pi * timestep),
            ),
            dim=-1,
        )

    def _predict_flow(
        self,
        *,
        current_tokens: Tensor,
        current_reference: Tensor,
        current_visibility: Optional[Tensor],
        text_context: Tensor,
        noisy_future_state: Tensor,
        timestep: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        expected_tokens = (
            current_tokens.shape[0],
            self.num_tokens,
            self.token_dim,
        )
        if tuple(current_tokens.shape) != expected_tokens:
            raise ValueError(
                f"current_tokens must be {expected_tokens}, got "
                f"{tuple(current_tokens.shape)}."
            )
        if tuple(current_reference.shape) != expected_tokens[:2] + (3,):
            raise ValueError("current_reference must be [B,N,3].")
        if tuple(noisy_future_state.shape) != expected_tokens[:2] + (self.state_dim,):
            raise ValueError(
                f"noisy_future_state must be [B,N,{self.state_dim}]."
            )
        if tuple(text_context.shape) != (current_tokens.shape[0], self.text_dim):
            raise ValueError(
                f"text_context must be [B,{self.text_dim}], got "
                f"{tuple(text_context.shape)}."
            )

        condition_tokens = current_tokens
        condition_reference = current_reference
        if self.detach_current_condition:
            condition_tokens = condition_tokens.detach()
            condition_reference = condition_reference.detach()
        normalized_current_reference = self._normalize_reference(
            condition_reference
        ).clamp(-4.0, 4.0)
        memory = self.current_norm(condition_tokens) + self.current_reference_encoder(
            normalized_current_reference.to(dtype=condition_tokens.dtype)
        )
        if current_visibility is not None:
            if tuple(current_visibility.shape) != tuple(current_tokens.shape[:2]):
                raise ValueError("current_visibility must be [B,N].")
            memory = memory * current_visibility.to(memory).clamp(0.0, 1.0)[
                ..., None
            ]

        text = self.text_encoder(text_context).unsqueeze(1)
        time = self.time_encoder(
            self._time_features(timestep.float()).to(dtype=current_tokens.dtype)
        ).unsqueeze(1)
        query = (
            self.future_slots.to(dtype=current_tokens.dtype)[None]
            + self.state_encoder(noisy_future_state.to(dtype=current_tokens.dtype))
            + text
            + time
        )
        hidden = self.decoder(query, memory + text)
        hidden = self.output_norm(hidden)
        flow = self.flow_head(hidden).float()
        confidence_logits = self.confidence_head(hidden).squeeze(-1).float()
        uncertainty = F.softplus(self.uncertainty_head(hidden).float())
        return hidden, flow, confidence_logits, uncertainty

    def build_targets(
        self,
        *,
        future_masks: Tensor,
        future_mask_valid: Optional[Tensor],
        future_mask_confidence: Optional[Tensor],
        future_view_valid: Optional[Tensor],
        teacher_reference: Optional[Tensor],
        teacher_reference_valid: Optional[Tensor],
        current_reference: Optional[Tensor] = None,
    ) -> FutureTarget3DTargets:
        """Construct the structured future state from existing sidecars."""

        masks = future_masks
        if masks.ndim == 4:
            masks = masks.unsqueeze(2)
        if masks.ndim != 5 or masks.shape[2] != 1:
            raise ValueError("future_masks must be [B,C,1,H,W].")
        batch, views, _, height, width = masks.shape
        if views > self.max_views:
            raise ValueError(
                f"Received {views} views, but max_views={self.max_views}."
            )
        masks = torch.nan_to_num(
            masks.float(), nan=0.0, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)
        device = masks.device
        camera_valid = torch.ones(batch, views, dtype=torch.bool, device=device)
        if future_view_valid is not None:
            if tuple(future_view_valid.shape) != (batch, views):
                raise ValueError("future_view_valid must be [B,C].")
            camera_valid &= future_view_valid.to(device=device, dtype=torch.bool)
        mask_valid = masks.flatten(3).sum(dim=-1).squeeze(2) > 1e-4
        if future_mask_valid is not None:
            if tuple(future_mask_valid.shape) != (batch, views):
                raise ValueError("future_mask_valid must be [B,C].")
            mask_valid &= future_mask_valid.to(device=device, dtype=torch.bool)
        eligible = camera_valid & mask_valid

        y = torch.linspace(0.0, 1.0, height, device=device)
        x = torch.linspace(0.0, 1.0, width, device=device)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        weights = masks[:, :, 0]
        mass = weights.sum(dim=(-2, -1)).clamp_min(1e-6)
        center_x = (weights * xx).sum(dim=(-2, -1)) / mass
        center_y = (weights * yy).sum(dim=(-2, -1)) / mass
        area = (mass / float(height * width)).clamp(0.0, 1.0).sqrt()
        confidence = eligible.float()
        if future_mask_confidence is not None:
            if tuple(future_mask_confidence.shape) != (batch, views):
                raise ValueError("future_mask_confidence must be [B,C].")
            confidence = confidence * torch.nan_to_num(
                future_mask_confidence.to(device=device, dtype=torch.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).clamp(0.0, 1.0)

        view_state = masks.new_zeros(
            batch, self.max_views, self.per_view_state_dim
        )
        view_state[:, :views] = torch.stack(
            (
                2.0 * center_x - 1.0,
                2.0 * center_y - 1.0,
                area,
                confidence,
            ),
            dim=-1,
        )
        view_state_valid = torch.zeros(
            batch,
            self.max_views,
            self.per_view_state_dim,
            device=device,
            dtype=torch.bool,
        )


        view_state_valid[:, :views, :3] = eligible[..., None]
        view_state_valid[:, :views, 3] = camera_valid

        if teacher_reference is None:
            reference = self.workspace_center.to(device=device).view(1, 1, 3).expand(
                batch, self.num_tokens, 3
            )
            reference_valid = torch.zeros(
                batch, self.num_tokens, device=device, dtype=torch.bool
            )
        else:
            if tuple(teacher_reference.shape) != (batch, self.num_tokens, 3):
                raise ValueError("teacher_reference must be [B,N,3].")
            reference = teacher_reference.to(device=device, dtype=torch.float32)
            if teacher_reference_valid is None:
                reference_valid = torch.isfinite(reference).all(dim=-1)
            else:
                if tuple(teacher_reference_valid.shape) != (batch, self.num_tokens):
                    raise ValueError("teacher_reference_valid must be [B,N].")
                reference_valid = teacher_reference_valid.to(
                    device=device, dtype=torch.bool
                ) & torch.isfinite(reference).all(dim=-1)
            reference = torch.nan_to_num(
                reference,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            if (
                self.preserve_current_offset_max > 0
                and current_reference is not None
            ):
                relative = current_reference.float() - current_reference.float().mean(
                    dim=1, keepdim=True
                )
                relative_norm = relative.norm(dim=-1, keepdim=True)
                relative = relative * (
                    self.preserve_current_offset_max
                    / relative_norm.clamp_min(1e-8)
                ).clamp(max=1.0)
                reference = reference.mean(dim=1, keepdim=True) + relative.detach()

        normalized_reference = self._normalize_reference(reference).clamp(-4.0, 4.0)
        flat_view_state = view_state.flatten(1).unsqueeze(1).expand(
            batch, self.num_tokens, -1
        )
        flat_view_valid = view_state_valid.flatten(1).unsqueeze(1).expand(
            batch, self.num_tokens, -1
        )
        state = torch.cat((normalized_reference, flat_view_state), dim=-1)
        state_valid = torch.cat(
            (reference_valid[..., None].expand(-1, -1, 3), flat_view_valid),
            dim=-1,
        )
        visibility = eligible.float().sum(dim=1, keepdim=True) / camera_valid.float().sum(
            dim=1, keepdim=True
        ).clamp_min(1.0)
        visibility = visibility.expand(batch, self.num_tokens)
        token_confidence = reference_valid.float() * visibility
        return FutureTarget3DTargets(
            state=state,
            state_valid=state_valid,
            reference=reference,
            reference_valid=reference_valid,
            visibility=visibility,
            confidence=token_confidence,
        )

    @staticmethod
    def _projection_loss(
        *,
        future_reference: Tensor,
        future_masks: Optional[Tensor],
        future_mask_valid: Optional[Tensor],
        future_mask_confidence: Optional[Tensor],
        camera_intrinsics_cv: Optional[Tensor],
        world_to_camera_cv: Optional[Tensor],
        camera_image_size: Optional[Tensor],
        future_view_valid: Optional[Tensor],
        mask_distance_size: int = 32,
        mask_distance_scale: float = 0.20,
        min_projection_depth: float = 1e-2,
        global_masked_mean_enabled: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        zero = future_reference.sum() * 0.0
        if (
            future_masks is None
            or camera_intrinsics_cv is None
            or world_to_camera_cv is None
        ):
            return zero, zero.detach(), zero.detach(), zero.detach()
        masks = future_masks
        if masks.ndim == 4:
            masks = masks.unsqueeze(2)
        if masks.ndim != 5 or masks.shape[2] != 1:
            raise ValueError("future_masks must be [B,C,1,H,W].")
        batch, views, _, height, width = masks.shape
        device = future_reference.device
        masks = torch.nan_to_num(
            masks.to(device=device, dtype=torch.float32),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)
        intrinsics = camera_intrinsics_cv.to(device=device, dtype=torch.float32)
        extrinsics = world_to_camera_cv.to(device=device, dtype=torch.float32)
        if camera_image_size is None:
            sizes = torch.tensor(
                (height, width), device=device, dtype=torch.float32
            ).view(1, 1, 2).expand(batch, views, 2)
        else:
            sizes = camera_image_size.to(device=device, dtype=torch.float32)
            if sizes.ndim == 2:
                sizes = sizes.unsqueeze(0).expand(batch, views, 2)
        _, grid, depth = project_world_to_views(
            future_reference, intrinsics, extrinsics, sizes
        )
        safe_grid = torch.nan_to_num(
            grid.float(), nan=0.0, posinf=1e3, neginf=-1e3
        )
        sampled = F.grid_sample(
            masks.reshape(batch * views, 1, height, width),
            safe_grid.reshape(
                batch * views, future_reference.shape[1], 1, 2
            ),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).reshape(batch, views, future_reference.shape[1])
        eligible = torch.ones(batch, views, dtype=torch.bool, device=device)
        if future_view_valid is not None:
            if tuple(future_view_valid.shape) != (batch, views):
                raise ValueError("future_view_valid must be [B,C].")
            eligible &= future_view_valid.to(device=device, dtype=torch.bool)
        if future_mask_valid is not None:
            if tuple(future_mask_valid.shape) != (batch, views):
                raise ValueError("future_mask_valid must be [B,C].")
            eligible &= future_mask_valid.to(device=device, dtype=torch.bool)


        if mask_distance_size <= 0:
            raise ValueError("mask_distance_size must be positive.")
        if mask_distance_scale <= 0:
            raise ValueError("mask_distance_scale must be positive.")
        if min_projection_depth <= 0:
            raise ValueError("min_projection_depth must be positive.")
        distance_height = min(height, int(mask_distance_size))
        distance_width = min(width, int(mask_distance_size))
        resized_masks = F.interpolate(
            masks.reshape(batch * views, 1, height, width),
            size=(distance_height, distance_width),
            mode="area",
        ).reshape(batch, views, distance_height, distance_width)
        foreground = resized_masks > 0.01
        eligible &= foreground.flatten(2).any(dim=-1)

        weights = eligible.float()
        if future_mask_confidence is not None:
            if tuple(future_mask_confidence.shape) != (batch, views):
                raise ValueError("future_mask_confidence must be [B,C].")
            weights = weights * torch.nan_to_num(
                future_mask_confidence.to(device=device, dtype=torch.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).clamp(0.0, 1.0)
        token_weights = weights[..., None].expand_as(sampled)
        safe_depth = torch.nan_to_num(
            depth.float(), nan=-1e3, posinf=1e3, neginf=-1e3
        )


        correspondence_weights = token_weights * (
            safe_depth >= float(min_projection_depth)
        ).detach().float()

        y = torch.linspace(
            -1.0, 1.0, distance_height, device=device, dtype=torch.float32
        )
        x = torch.linspace(
            -1.0, 1.0, distance_width, device=device, dtype=torch.float32
        )
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        foreground_xy = torch.stack((xx, yy), dim=-1).reshape(
            1, 1, 1, distance_height * distance_width, 2
        )
        distance_sq = (
            safe_grid.unsqueeze(-2) - foreground_xy
        ).square().sum(dim=-1)
        distance_sq = distance_sq.masked_fill(
            ~foreground.flatten(2).unsqueeze(2), 1e6
        )
        nearest_distance = distance_sq.amin(dim=-1).clamp_min(1e-12).sqrt()


        normalized_distance = nearest_distance / float(mask_distance_scale)
        distance_penalty = F.smooth_l1_loss(
            normalized_distance,
            torch.zeros_like(normalized_distance),
            beta=1.0,
            reduction="none",
        )
        distance_loss = _masked_mean(
            distance_penalty,
            correspondence_weights,
            global_masked_mean_enabled=global_masked_mean_enabled,
        )


        xy_excess = F.relu(safe_grid.abs() - 1.0)
        outside = torch.log1p(xy_excess).mean(dim=-1)
        behind = torch.log1p(
            F.relu(float(min_projection_depth) - safe_depth)
        )
        frustum_loss = _masked_mean(
            outside + behind,
            token_weights,
            global_masked_mean_enabled=global_masked_mean_enabled,
        )
        loss = distance_loss + 0.1 * frustum_loss
        mean_distance = _masked_mean(
            nearest_distance.detach(), correspondence_weights
        )
        mean_support = _masked_mean(sampled.detach(), correspondence_weights)
        in_frustum = (
            (safe_grid.abs() <= 1.0).all(dim=-1) & (safe_depth > 0)
        ).float()
        frustum_fraction = _masked_mean(in_frustum.detach(), token_weights)
        return loss, mean_distance, mean_support, frustum_fraction

    def _make_output(
        self,
        *,
        hidden: Tensor,
        predicted_state: Tensor,
        confidence_logits: Tensor,
        uncertainty: Tensor,
        losses: Optional[Dict[str, Tensor]] = None,
        diagnostics: Optional[Dict[str, Tensor]] = None,
    ) -> JointTarget3DStreamOutput:
        future_reference = self._denormalize_reference(predicted_state[..., :3])
        state_embedding = self.state_encoder(
            predicted_state.to(dtype=hidden.dtype)
        )
        future_tokens = self.future_token_head(hidden + state_embedding)
        confidence = torch.sigmoid(confidence_logits)
        return JointTarget3DStreamOutput(
            future_tokens=future_tokens,
            future_reference=future_reference,
            future_visibility=confidence,
            future_uncertainty=uncertainty,


            future_geometry_confidence=torch.ones_like(confidence),
            predicted_state=predicted_state,
            losses={} if losses is None else losses,
            diagnostics={} if diagnostics is None else diagnostics,
        )

    def forward_train(
        self,
        *,
        current_tokens: Tensor,
        current_reference: Tensor,
        current_visibility: Optional[Tensor],
        text_context: Tensor,
        targets: FutureTarget3DTargets,
        future_masks: Optional[Tensor] = None,
        future_mask_valid: Optional[Tensor] = None,
        future_mask_confidence: Optional[Tensor] = None,
        camera_intrinsics_cv: Optional[Tensor] = None,
        world_to_camera_cv: Optional[Tensor] = None,
        camera_image_size: Optional[Tensor] = None,
        future_view_valid: Optional[Tensor] = None,
        flow_timestep: Optional[Tensor] = None,
    ) -> JointTarget3DStreamOutput:
        """Train flow matching while returning a label-free causal policy input."""

        batch = current_tokens.shape[0]
        target_state = targets.state.to(device=current_tokens.device)
        state_valid = targets.state_valid.to(device=current_tokens.device)
        noise = torch.randn_like(target_state)
        if flow_timestep is None:
            timestep = torch.rand(
                batch, device=current_tokens.device, dtype=torch.float32
            )
        else:
            timestep = flow_timestep.to(
                device=current_tokens.device, dtype=torch.float32
            ).reshape(batch)
            if not bool(((timestep >= 0.0) & (timestep <= 1.0)).all()):
                raise ValueError("flow_timestep must be normalized to [0,1].")
        path = (
            (1.0 - timestep[:, None, None]) * target_state
            + timestep[:, None, None] * noise
        )
        _, predicted_flow, _, _ = self._predict_flow(
            current_tokens=current_tokens,
            current_reference=current_reference,
            current_visibility=current_visibility,
            text_context=text_context,
            noisy_future_state=path,
            timestep=timestep,
        )
        target_flow = noise - target_state
        flow_loss = _masked_mean(
            (predicted_flow - target_flow).square(),
            state_valid,
            global_masked_mean_enabled=self.global_masked_mean_enabled,
        )


        causal_noise = torch.zeros_like(target_state)
        causal_timestep = torch.ones(
            batch, device=current_tokens.device, dtype=torch.float32
        )
        hidden, causal_flow, confidence_logits, uncertainty = self._predict_flow(
            current_tokens=current_tokens,
            current_reference=current_reference,
            current_visibility=current_visibility,
            text_context=text_context,
            noisy_future_state=causal_noise,
            timestep=causal_timestep,
        )
        predicted_state = causal_noise - causal_flow
        causal_state_loss = _masked_mean(
            F.smooth_l1_loss(
                predicted_state,
                target_state,
                beta=0.1,
                reduction="none",
            ),
            state_valid,
            global_masked_mean_enabled=self.global_masked_mean_enabled,
        )
        confidence_target = targets.confidence.to(confidence_logits)
        confidence_loss = F.binary_cross_entropy_with_logits(
            confidence_logits, confidence_target, reduction="mean"
        )
        uncertainty_target = (1.0 - confidence_target)[..., None].expand_as(
            uncertainty
        )
        uncertainty_loss = F.smooth_l1_loss(
            uncertainty, uncertainty_target, beta=0.2
        )

        causal_output = self._make_output(
            hidden=hidden,
            predicted_state=predicted_state,
            confidence_logits=confidence_logits,
            uncertainty=uncertainty,
        )
        decoded_token_state = self.token_state_decoder(
            causal_output.future_tokens
        ).float()
        token_state_loss = _masked_mean(
            F.smooth_l1_loss(
                decoded_token_state,
                target_state,
                beta=0.1,
                reduction="none",
            ),
            state_valid,
            global_masked_mean_enabled=self.global_masked_mean_enabled,
        )
        (
            projection_loss,
            mean_mask_distance,
            mean_support,
            frustum_fraction,
        ) = self._projection_loss(
            future_reference=causal_output.future_reference,
            future_masks=future_masks,
            future_mask_valid=future_mask_valid,
            future_mask_confidence=future_mask_confidence,
            camera_intrinsics_cv=camera_intrinsics_cv,
            world_to_camera_cv=world_to_camera_cv,
            camera_image_size=camera_image_size,
            future_view_valid=future_view_valid,
            mask_distance_size=self.projection_distance_size,
            mask_distance_scale=self.projection_distance_scale,
            global_masked_mean_enabled=self.global_masked_mean_enabled,
        )
        causal_output.losses.update(
            {
                "joint_flow": flow_loss,
                "joint_causal_state": causal_state_loss,
                "joint_token_state": token_state_loss,
                "joint_confidence": confidence_loss,
                "joint_uncertainty": uncertainty_loss,
                "joint_future_mask_projection": projection_loss,
            }
        )
        reference_error = (
            causal_output.future_reference.float() - targets.reference.float()
        ).norm(dim=-1)
        causal_output.diagnostics.update(
            {
                "joint_teacher_valid_fraction": targets.reference_valid.float().mean(),
                "joint_state_valid_fraction": state_valid.float().mean(),
                "joint_future_reference_error_m": _masked_mean(
                    reference_error.detach(), targets.reference_valid
                ),
                "joint_future_mask_distance": mean_mask_distance,
                "joint_future_mask_support": mean_support,
                "joint_future_frustum_fraction": frustum_fraction,
                "joint_future_confidence_mean": causal_output.future_visibility.detach().mean(),
            }
        )
        return causal_output

    def infer(
        self,
        *,
        current_tokens: Tensor,
        current_reference: Tensor,
        current_visibility: Optional[Tensor],
        text_context: Tensor,
    ) -> JointTarget3DStreamOutput:
        """Generate a deterministic one-step future Target3D state."""

        batch = current_tokens.shape[0]
        state = current_tokens.new_zeros(
            batch, self.num_tokens, self.state_dim, dtype=torch.float32
        )
        timestep = torch.ones(batch, device=current_tokens.device, dtype=torch.float32)
        hidden, flow, confidence_logits, uncertainty = self._predict_flow(
            current_tokens=current_tokens,
            current_reference=current_reference,
            current_visibility=current_visibility,
            text_context=text_context,
            noisy_future_state=state,
            timestep=timestep,
        )
        return self._make_output(
            hidden=hidden,
            predicted_state=state - flow,
            confidence_logits=confidence_logits,
            uncertainty=uncertainty,
        )
