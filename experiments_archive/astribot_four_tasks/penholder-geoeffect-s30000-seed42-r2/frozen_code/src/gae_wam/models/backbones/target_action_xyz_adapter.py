"""Explicit-XYZ late adapter for a protected ImageWAM action path."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


Tensor = torch.Tensor


@dataclass
class TargetActionXYZHiddenOutput:
    """Explicit-XYZ hidden deltas produced before the frozen action head."""

    hidden_delta: Tensor
    action_anchor_index: Tensor
    action_route_valid: Tensor
    diagnostics: dict[str, Tensor]


@dataclass
class TargetActionXYZAdapterOutput:
    """Post-head bounded action composition returned by the helper."""

    action: Tensor
    residual_raw: Tensor
    residual_capped: Tensor
    residual_gated: Tensor
    cap_scale: Tensor
    cap_saturated: Tensor
    diagnostics: dict[str, Tensor]


class TargetActionXYZAdapter(nn.Module):
    """Late-fuse explicit target XYZ into a frozen action representation."""

    def __init__(
        self,
        *,
        base_hidden_dim: int,
        action_dim: int,
        adapter_dim: int = 128,
        num_heads: int = 4,
        workspace_scale: float | tuple[float, float, float] = (0.5, 0.5, 0.5),
        coordinate_clip: float = 4.0,
        residual_cap_fraction: float = 0.05,
        base_rms_floor: float = 1e-3,
        zero_init_output: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        for name, value in (
            ("base_hidden_dim", base_hidden_dim),
            ("action_dim", action_dim),
            ("adapter_dim", adapter_dim),
            ("num_heads", num_heads),
        ):
            if int(value) <= 0:
                raise ValueError(f"{name} must be positive, got {value}.")
        if int(adapter_dim) % int(num_heads) != 0:
            raise ValueError("adapter_dim must be divisible by num_heads.")
        if not 0.0 <= float(residual_cap_fraction) <= 1.0:
            raise ValueError("residual_cap_fraction must be in [0,1].")
        if float(base_rms_floor) <= 0.0:
            raise ValueError("base_rms_floor must be positive.")
        if float(coordinate_clip) <= 0.0:
            raise ValueError("coordinate_clip must be positive.")
        if float(eps) <= 0.0:
            raise ValueError("eps must be positive.")

        scale = torch.as_tensor(workspace_scale, dtype=torch.float32)
        if scale.ndim == 0:
            scale = scale.repeat(3)
        if scale.shape != (3,) or not bool(torch.isfinite(scale).all()) or bool(
            (scale <= 0).any()
        ):
            raise ValueError(
                "workspace_scale must be a positive finite scalar or XYZ triplet."
            )

        self.base_hidden_dim = int(base_hidden_dim)
        self.action_dim = int(action_dim)
        self.adapter_dim = int(adapter_dim)
        self.num_heads = int(num_heads)
        self.coordinate_clip = float(coordinate_clip)
        self.residual_cap_fraction = float(residual_cap_fraction)
        self.base_rms_floor = float(base_rms_floor)
        self.eps = float(eps)
        self.register_buffer("workspace_scale", scale, persistent=True)


        self.xyz_projection_in = nn.Linear(3, self.adapter_dim, bias=False)
        self.xyz_projection_out = nn.Linear(
            self.adapter_dim, self.adapter_dim, bias=False
        )
        self.query_norm = nn.LayerNorm(
            self.base_hidden_dim, elementwise_affine=False
        )
        self.query_projection = nn.Linear(
            self.base_hidden_dim, self.adapter_dim, bias=False
        )
        self.cross_attention = nn.MultiheadAttention(
            self.adapter_dim,
            self.num_heads,
            dropout=0.0,
            bias=False,
            batch_first=True,
        )
        self.adapter_norm = nn.LayerNorm(
            self.adapter_dim, elementwise_affine=False
        )
        self.adapter_mlp = nn.Sequential(
            nn.Linear(self.adapter_dim, 2 * self.adapter_dim, bias=False),
            nn.SiLU(),
            nn.Linear(2 * self.adapter_dim, self.adapter_dim, bias=False),
        )
        self.output_norm = nn.LayerNorm(
            self.adapter_dim, elementwise_affine=False
        )
        self.hidden_projection = nn.Linear(
            self.adapter_dim, self.base_hidden_dim, bias=False
        )
        if bool(zero_init_output):
            nn.init.zeros_(self.hidden_projection.weight)

    def _encode_xyz(self, normalized_xyz: Tensor, *, dtype: torch.dtype) -> Tensor:
        """Evaluate the bias-free XYZ MLP in FP32, then cast once."""

        with torch.autocast(device_type=normalized_xyz.device.type, enabled=False):
            encoded = F.linear(
                normalized_xyz.float(), self.xyz_projection_in.weight.float()
            )
            encoded = F.silu(encoded)
            encoded = F.linear(
                encoded, self.xyz_projection_out.weight.float()
            )
        return encoded.to(dtype=dtype)

    @staticmethod
    def _expanded_gate(gate: Tensor | float, base_action: Tensor) -> Tensor:
        gate_tensor = torch.as_tensor(
            gate, device=base_action.device, dtype=base_action.dtype
        )
        batch_size, horizon, _ = base_action.shape
        if gate_tensor.ndim == 0:
            gate_tensor = gate_tensor.expand(batch_size).reshape(batch_size, 1, 1)
        elif gate_tensor.shape == (batch_size,):
            gate_tensor = gate_tensor[:, None, None]
        elif gate_tensor.shape == (batch_size, 1):
            gate_tensor = gate_tensor[:, :, None]
        elif gate_tensor.shape == (batch_size, horizon):
            gate_tensor = gate_tensor[:, :, None]
        elif gate_tensor.shape not in (
            (batch_size, 1, 1),
            (batch_size, horizon, 1),
        ):
            raise ValueError(
                "gate must be scalar, [B], [B,1], [B,T], [B,1,1], or "
                f"[B,T,1], got {tuple(gate_tensor.shape)}."
            )
        if not bool(torch.isfinite(gate_tensor).all()):
            raise ValueError("gate must be finite.")
        return gate_tensor.clamp(0.0, 1.0)

    @staticmethod
    def _resolve_anchors(
        agent_position_world: Tensor,
        agent_position_valid: Optional[Tensor],
        *,
        batch_size: int,
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        anchors = agent_position_world
        if anchors.shape == (batch_size, 3):
            anchors = anchors[:, None, :]
        if (
            anchors.ndim != 3
            or anchors.shape[0] != batch_size
            or anchors.shape[-1] != 3
        ):
            raise ValueError(
                "agent_position_world must have shape [B,3] or [B,K,3], got "
                f"{tuple(agent_position_world.shape)}."
            )
        anchors = anchors.to(device=device)
        finite = torch.isfinite(anchors).all(dim=-1)
        if agent_position_valid is None:
            valid = finite
        else:
            explicit = agent_position_valid
            if explicit.shape == (batch_size,) and anchors.shape[1] == 1:
                explicit = explicit[:, None]
            if explicit.shape != anchors.shape[:2]:
                raise ValueError(
                    "agent_position_valid must have shape [B,K] (or [B] for "
                    f"one anchor), got {tuple(agent_position_valid.shape)}."
                )
            valid = finite & explicit.to(device=device, dtype=torch.bool)
        safe = torch.where(valid[..., None], anchors, torch.zeros_like(anchors))
        return safe, valid

    def _resolve_action_route(
        self,
        action_anchor_index: Optional[Tensor],
        *,
        batch_size: int,
        num_anchors: int,
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        if action_anchor_index is None:
            if num_anchors != 1:
                raise ValueError(
                    "Multiple agent anchors require explicit "
                    "action_anchor_index. For a 14-D left/right policy use "
                    "[0] * 7 + [1] * 7 when that matches the dataset order."
                )
            route = torch.zeros(
                batch_size, self.action_dim, device=device, dtype=torch.long
            )
        else:
            route = action_anchor_index.to(device=device)
            if route.shape == (self.action_dim,):
                route = route[None].expand(batch_size, -1)
            if route.shape != (batch_size, self.action_dim):
                raise ValueError(
                    "action_anchor_index must have shape [A] or [B,A], got "
                    f"{tuple(action_anchor_index.shape)}."
                )
            if route.is_floating_point() or route.dtype == torch.bool:
                raise TypeError("action_anchor_index must use an integer dtype.")
            route = route.long()
        route_valid = (route >= 0) & (route < num_anchors)
        if bool((route < -1).any()) or bool((route >= num_anchors).any()):
            raise ValueError(
                "action_anchor_index entries must be -1 (exact bypass) or a "
                f"valid anchor index in [0,{num_anchors - 1}]."
            )
        return route.clamp_min(0), route_valid

    def cap_residual(
        self,
        residual_raw: Tensor,
        base_action: Tensor,
        action_valid_mask: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Apply the same detached-base per-sample RMS cap as V5.1--V5.4."""

        if residual_raw.shape != base_action.shape:
            raise ValueError(
                "residual_raw and base_action must have identical [B,T,A] shapes."
            )
        if action_valid_mask is None:
            valid = torch.ones_like(residual_raw, dtype=torch.bool)
        else:
            if action_valid_mask.shape != residual_raw.shape:
                raise ValueError(
                    "action_valid_mask must have the same shape as base_action."
                )
            valid = action_valid_mask.to(
                device=residual_raw.device, dtype=torch.bool
            )
        valid_float = valid.float()
        valid_count = valid_float.sum(dim=(1, 2)).clamp_min(1.0)
        residual_rms = (
            (
                residual_raw.float().square().mul(valid_float).sum(dim=(1, 2))
                / valid_count
            )
            .clamp_min(self.eps**2)
            .sqrt()
        )
        base_rms = (
            (
                base_action.detach().float().square().mul(valid_float).sum(dim=(1, 2))
                / valid_count
            )
            .clamp_min(self.eps**2)
            .sqrt()
        )
        limit = self.residual_cap_fraction * base_rms.clamp_min(
            self.base_rms_floor
        )
        cap_scale = torch.minimum(
            torch.ones_like(residual_rms),
            limit / residual_rms.clamp_min(self.eps),
        )
        capped = residual_raw * cap_scale.to(residual_raw.dtype)[:, None, None]
        capped = torch.where(valid, capped, torch.zeros_like(capped))
        saturated = residual_rms > (limit + self.eps)
        return capped, cap_scale, saturated, base_rms, limit

    @classmethod
    def compose_action(
        cls,
        base_action: Tensor,
        residual_capped: Tensor,
        gate: Tensor | float,
    ) -> tuple[Tensor, Tensor]:
        """Compose the correction with exact fallback at a zero gate."""

        expanded_gate = cls._expanded_gate(gate, base_action)
        gated = residual_capped * expanded_gate
        candidate = base_action + gated
        action = torch.where(expanded_gate == 0, base_action, candidate)
        return action, gated

    @staticmethod
    def _rms(value: Tensor, valid: Tensor) -> Tensor:
        weight = valid.to(device=value.device, dtype=torch.float32)
        denominator = weight.flatten(1).sum(dim=1).clamp_min(1.0)
        return (
            (value.float().square() * weight).flatten(1).sum(dim=1)
            / denominator
        ).clamp_min(0.0).sqrt()

    def compose_candidate_actions(
        self,
        *,
        base_action: Tensor,
        candidate_action_per_anchor: Tensor,
        action_anchor_index: Tensor,
        action_route_valid: Tensor,
        gate: Tensor | float = 1.0,
        action_valid_mask: Optional[Tensor] = None,
        diagnostics: Optional[dict[str, Tensor]] = None,
    ) -> TargetActionXYZAdapterOutput:
        """Route frozen-head candidates, then cap and compose their difference."""

        if base_action.ndim != 3 or base_action.shape[-1] != self.action_dim:
            raise ValueError("base_action must have shape [B,T,A].")
        batch_size, horizon, action_dim = base_action.shape
        if (
            candidate_action_per_anchor.ndim != 4
            or candidate_action_per_anchor.shape[0] != batch_size
            or candidate_action_per_anchor.shape[2:] != (horizon, action_dim)
        ):
            raise ValueError(
                "candidate_action_per_anchor must have shape [B,K,T,A], got "
                f"{tuple(candidate_action_per_anchor.shape)}."
            )
        num_anchors = int(candidate_action_per_anchor.shape[1])
        if action_anchor_index.shape != (batch_size, action_dim):
            raise ValueError("action_anchor_index must have shape [B,A].")
        if action_route_valid.shape != (batch_size, action_dim):
            raise ValueError("action_route_valid must have shape [B,A].")
        route = action_anchor_index.to(device=base_action.device, dtype=torch.long)
        if bool((route < 0).any()) or bool((route >= num_anchors).any()):
            raise ValueError("Resolved action_anchor_index is outside [0,K).")
        routed_candidate = candidate_action_per_anchor.permute(0, 2, 3, 1).gather(
            3,
            route[:, None, :, None].expand(-1, horizon, -1, 1),
        ).squeeze(3)
        route_valid = action_route_valid.to(
            device=base_action.device, dtype=torch.bool
        )
        residual_raw = torch.where(
            route_valid[:, None, :],
            routed_candidate - base_action,
            torch.zeros_like(base_action),
        )
        residual_capped, cap_scale, cap_saturated, base_rms, cap_limit = (
            self.cap_residual(
                residual_raw,
                base_action,
                action_valid_mask=action_valid_mask,
            )
        )
        action, residual_gated = self.compose_action(
            base_action, residual_capped, gate
        )
        action_valid = (
            torch.ones_like(base_action, dtype=torch.bool)
            if action_valid_mask is None
            else action_valid_mask.to(device=base_action.device, dtype=torch.bool)
        )
        action_diagnostics = {} if diagnostics is None else dict(diagnostics)
        action_diagnostics.update(
            {
                "base_rms": base_rms.detach(),
                "cap_limit": cap_limit.detach(),
                "residual_raw_rms": self._rms(
                    residual_raw, action_valid
                ).detach(),
                "residual_capped_rms": self._rms(
                    residual_capped, action_valid
                ).detach(),
                "residual_gated_rms": self._rms(
                    residual_gated, action_valid
                ).detach(),
            }
        )
        return TargetActionXYZAdapterOutput(
            action=action,
            residual_raw=residual_raw,
            residual_capped=residual_capped,
            residual_gated=residual_gated,
            cap_scale=cap_scale,
            cap_saturated=cap_saturated,
            diagnostics=action_diagnostics,
        )

    def forward(
        self,
        *,
        base_action_hidden: Tensor,
        current_reference: Tensor,
        current_reference_valid: Tensor,
        agent_position_world: Tensor,
        current_reference_confidence: Optional[Tensor] = None,
        agent_position_valid: Optional[Tensor] = None,
        action_anchor_index: Optional[Tensor] = None,
    ) -> TargetActionXYZHiddenOutput:
        """Return explicit-XYZ hidden deltas for the original frozen head."""

        if base_action_hidden.ndim != 3:
            raise ValueError("base_action_hidden must have shape [B,T,H].")
        batch_size, horizon, hidden_dim = base_action_hidden.shape
        if hidden_dim != self.base_hidden_dim:
            raise ValueError(
                f"Expected base hidden width {self.base_hidden_dim}, got {hidden_dim}."
            )
        if current_reference.ndim != 3 or current_reference.shape[0] != batch_size or current_reference.shape[-1] != 3:
            raise ValueError("current_reference must have shape [B,N,3].")
        num_references = int(current_reference.shape[1])
        if num_references <= 0:
            raise ValueError("current_reference must contain at least one slot.")
        if current_reference_valid.shape != (batch_size, num_references):
            raise ValueError(
                "current_reference_valid must have shape [B,N], got "
                f"{tuple(current_reference_valid.shape)}."
            )
        device = base_action_hidden.device
        if current_reference.device != device:
            raise ValueError(
                "base hidden and current reference must share a device."
            )

        anchors, anchor_valid = self._resolve_anchors(
            agent_position_world,
            agent_position_valid,
            batch_size=batch_size,
            device=device,
        )
        num_anchors = int(anchors.shape[1])
        route, route_declared_valid = self._resolve_action_route(
            action_anchor_index,
            batch_size=batch_size,
            num_anchors=num_anchors,
            device=device,
        )

        reference_finite = torch.isfinite(current_reference).all(dim=-1)
        reference_valid = current_reference_valid.to(
            device=device, dtype=torch.bool
        ) & reference_finite
        if current_reference_confidence is None:
            confidence = torch.ones(
                batch_size,
                num_references,
                device=device,
                dtype=torch.float32,
            )
        else:
            if current_reference_confidence.shape != (
                batch_size,
                num_references,
            ):
                raise ValueError(
                    "current_reference_confidence must have shape [B,N], got "
                    f"{tuple(current_reference_confidence.shape)}."
                )
            confidence = torch.nan_to_num(
                current_reference_confidence.to(device=device).float(),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).clamp(0.0, 1.0)
        reference_valid = reference_valid & (confidence > 0)
        safe_reference = torch.where(
            reference_valid[..., None],
            current_reference,
            torch.zeros_like(current_reference),
        ).float()

        relative = safe_reference[:, None, :, :] - anchors.float()[:, :, None, :]
        effective_valid = (
            reference_valid[:, None, :] & anchor_valid[:, :, None]
        )
        normalized = relative / self.workspace_scale.float().view(1, 1, 1, 3)
        normalized = normalized.clamp(
            -self.coordinate_clip, self.coordinate_clip
        )
        normalized = torch.where(
            effective_valid[..., None], normalized, torch.zeros_like(normalized)
        )

        query = self.query_projection(
            self.query_norm(base_action_hidden.detach())
        )
        memory = self._encode_xyz(normalized, dtype=query.dtype)
        memory = memory * confidence[:, None, :, None].to(memory.dtype)
        flat_memory = memory.reshape(
            batch_size * num_anchors, num_references, self.adapter_dim
        )
        flat_valid = effective_valid.reshape(
            batch_size * num_anchors, num_references
        )
        safe_valid = flat_valid.clone()
        all_invalid = ~safe_valid.any(dim=1)
        if bool(all_invalid.any()):
            safe_valid[all_invalid, 0] = True
            flat_memory = flat_memory.clone()
            flat_memory[all_invalid] = 0
        flat_query = query[:, None].expand(
            -1, num_anchors, -1, -1
        ).reshape(batch_size * num_anchors, horizon, self.adapter_dim)
        context, _ = self.cross_attention(
            flat_query,
            flat_memory,
            flat_memory,
            key_padding_mask=~safe_valid,
            need_weights=False,
        )


        context = torch.where(
            all_invalid[:, None, None], torch.zeros_like(context), context
        )
        context = context + self.adapter_mlp(self.adapter_norm(context))
        hidden_delta = self.hidden_projection(
            self.output_norm(context)
        ).reshape(batch_size, num_anchors, horizon, self.base_hidden_dim)


        selected_anchor_has_reference = effective_valid.any(dim=2).gather(
            1, route
        )
        route_valid = route_declared_valid & selected_anchor_has_reference

        valid_confidence = confidence * reference_valid.float()
        confidence_denominator = reference_valid.float().sum(dim=1).clamp_min(1.0)
        diagnostics = {
            "normalized_relative_xyz": normalized.detach(),
            "effective_reference_valid": effective_valid.detach(),
            "anchor_valid": anchor_valid.detach(),
            "action_anchor_index": route.detach(),
            "action_route_valid": route_valid.detach(),
            "active_anchor_fraction": effective_valid.any(dim=2).float().mean(dim=1).detach(),
            "reference_valid_fraction": reference_valid.float().mean(dim=1).detach(),
            "reference_confidence_mean": (
                valid_confidence.sum(dim=1) / confidence_denominator
            ).detach(),
            "hidden_delta_rms": hidden_delta.detach().float().square().mean(
                dim=(2, 3)
            ).sqrt(),
        }
        return TargetActionXYZHiddenOutput(
            hidden_delta=hidden_delta,
            action_anchor_index=route,
            action_route_valid=route_valid,
            diagnostics=diagnostics,
        )
