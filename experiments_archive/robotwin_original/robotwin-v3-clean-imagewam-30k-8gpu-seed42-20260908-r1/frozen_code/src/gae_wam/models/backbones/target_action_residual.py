"""Target-conditioned residual action expert."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


Tensor = torch.Tensor


@dataclass
class TargetActionResidualOutput:
    """Outputs and diagnostics produced by :class:`TargetActionResidualExpert`."""

    action: Tensor
    conditioned_residual_raw: Tensor
    null_residual_raw: Tensor
    residual_raw: Tensor
    residual_capped: Tensor
    residual_gated: Tensor
    cap_scale: Tensor
    cap_saturated: Tensor
    utility_logit: Tensor
    utility_prob: Tensor


def _normalized_timestep(
    timestep: Optional[Tensor],
    *,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    if timestep is None:
        return torch.zeros(batch_size, device=device, dtype=dtype)
    if timestep.ndim == 0:
        timestep = timestep.reshape(1)
    if timestep.ndim != 1 or timestep.shape[0] not in (1, batch_size):
        raise ValueError(
            "timestep must be a scalar, [1], or [B], got "
            f"{tuple(timestep.shape)} for batch size {batch_size}."
        )
    if timestep.shape[0] == 1 and batch_size > 1:
        timestep = timestep.expand(batch_size)
    return timestep.to(device=device, dtype=dtype)


def _sinusoidal_embedding(timestep: Tensor, width: int) -> Tensor:
    """Small dependency-free timestep embedding with an exact output width."""

    half = width // 2
    if half == 0:
        return timestep[:, None]
    frequencies = torch.exp(
        -math.log(10_000.0)
        * torch.arange(half, device=timestep.device, dtype=torch.float32)
        / max(half - 1, 1)
    )
    angles = timestep.float()[:, None] * frequencies[None]
    embedding = torch.cat((angles.sin(), angles.cos()), dim=-1)
    if embedding.shape[-1] < width:
        embedding = torch.cat((embedding, timestep.float()[:, None]), dim=-1)
    return embedding.to(dtype=timestep.dtype)


class TargetActionResidualExpert(nn.Module):
    """Predict a bounded current-Target3D residual on a base action flow."""

    def __init__(
        self,
        *,
        base_hidden_dim: int,
        target_token_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        residual_cap_fraction: float = 0.05,
        base_rms_floor: float = 1e-3,
        conditional_minus_null_enabled: bool = False,
        geometry_contrast_enabled: bool = False,
        residual_math_version: str = "legacy_v1",
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        for name, value in (
            ("base_hidden_dim", base_hidden_dim),
            ("target_token_dim", target_token_dim),
            ("action_dim", action_dim),
            ("hidden_dim", hidden_dim),
            ("num_layers", num_layers),
            ("num_heads", num_heads),
        ):
            if int(value) <= 0:
                raise ValueError(f"{name} must be positive, got {value}.")
        if int(hidden_dim) % int(num_heads) != 0:
            raise ValueError("hidden_dim must be divisible by num_heads.")
        if not 0.0 <= float(residual_cap_fraction) <= 1.0:
            raise ValueError("residual_cap_fraction must be in [0,1].")
        if float(base_rms_floor) <= 0.0:
            raise ValueError("base_rms_floor must be positive.")
        if float(eps) <= 0.0:
            raise ValueError("eps must be positive.")

        self.base_hidden_dim = int(base_hidden_dim)
        self.target_token_dim = int(target_token_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.residual_cap_fraction = float(residual_cap_fraction)
        self.base_rms_floor = float(base_rms_floor)
        self.conditional_minus_null_enabled = bool(
            conditional_minus_null_enabled
        )
        self.geometry_contrast_enabled = bool(geometry_contrast_enabled)
        self.residual_math_version = str(residual_math_version).strip().lower()
        if self.residual_math_version not in {"legacy_v1", "fp32_delta_v2"}:
            raise ValueError(
                "residual_math_version must be legacy_v1 or fp32_delta_v2."
            )
        if self.geometry_contrast_enabled and not self.conditional_minus_null_enabled:
            raise ValueError(
                "geometry_contrast_enabled requires "
                "conditional_minus_null_enabled."
            )
        if (
            self.geometry_contrast_enabled
            and self.residual_math_version != "fp32_delta_v2"
        ):
            raise ValueError(
                "geometry_contrast_enabled requires residual_math_version="
                "fp32_delta_v2 so the protected conditional difference is not "
                "formed from independently rounded action-head outputs."
            )
        self.eps = float(eps)

        self.base_projection = nn.Sequential(
            nn.LayerNorm(self.base_hidden_dim),
            nn.Linear(self.base_hidden_dim, self.hidden_dim),
        )
        self.target_projection = nn.Sequential(
            nn.LayerNorm(self.target_token_dim),
            nn.Linear(self.target_token_dim, self.hidden_dim),
        )
        self.relative_geometry_projection = nn.Sequential(
            nn.Linear(3, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.timestep_projection = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.layers = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(
                    d_model=self.hidden_dim,
                    nhead=self.num_heads,
                    dim_feedforward=4 * self.hidden_dim,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.hidden_dim)
        self.residual_head = nn.Linear(self.hidden_dim, self.action_dim)


        self.utility_head = nn.Sequential(
            nn.LayerNorm(2 * self.hidden_dim),
            nn.Linear(2 * self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, 1),
        )


        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        base_hidden_dim: int,
        target_token_dim: int,
        action_dim: int,
    ) -> "TargetActionResidualExpert":
        """Build from the flat ``model.target_module`` V5.1 config contract."""

        return cls(
            base_hidden_dim=base_hidden_dim,
            target_token_dim=target_token_dim,
            action_dim=action_dim,
            hidden_dim=int(config.get("target_action_residual_hidden_dim", 256)),
            num_layers=int(config.get("target_action_residual_num_layers", 2)),
            num_heads=int(config.get("target_action_residual_num_heads", 4)),
            residual_cap_fraction=float(
                config.get("target_action_residual_cap_fraction", 0.05)
            ),
            base_rms_floor=float(
                config.get("target_action_residual_base_rms_floor", 1e-3)
            ),
            conditional_minus_null_enabled=bool(
                config.get(
                    "target_action_conditional_minus_null_enabled", False
                )
            ),
            geometry_contrast_enabled=bool(
                config.get("target_action_geometry_contrast_enabled", False)
            ),
            residual_math_version=str(
                config.get("target_action_residual_math_version", "legacy_v1")
            ),
        )

    def _decode_hidden(
        self,
        *,
        query: Tensor,
        memory: Tensor,
        valid: Tensor,
    ) -> Tensor:
        """Decode an action query against a finite, fixed-width memory."""

        safe_valid = valid.clone()
        all_invalid = ~safe_valid.any(dim=1)
        if bool(all_invalid.any().item()):
            safe_valid[all_invalid, 0] = True
            memory = memory.clone()
            memory[all_invalid] = 0
        memory_padding_mask = ~safe_valid
        hidden = query
        for layer in self.layers:
            hidden = layer(
                tgt=hidden,
                memory=memory,
                memory_key_padding_mask=memory_padding_mask,
            )
        return self.final_norm(hidden)

    def _validate_inputs(
        self,
        *,
        base_action_hidden: Tensor,
        current_target_tokens: Tensor,
        base_action: Tensor,
        current_target_valid: Optional[Tensor],
    ) -> tuple[int, int, int, Tensor]:
        if base_action_hidden.ndim != 3:
            raise ValueError("base_action_hidden must have shape [B,T,D].")
        if current_target_tokens.ndim != 3:
            raise ValueError("current_target_tokens must have shape [B,N,D].")
        if base_action.ndim != 3:
            raise ValueError("base_action must have shape [B,T,A].")
        batch_size, horizon, hidden = base_action_hidden.shape
        target_batch, num_tokens, target_width = current_target_tokens.shape
        if hidden != self.base_hidden_dim:
            raise ValueError(
                f"Expected base hidden width {self.base_hidden_dim}, got {hidden}."
            )
        if target_width != self.target_token_dim:
            raise ValueError(
                f"Expected target token width {self.target_token_dim}, got {target_width}."
            )
        if target_batch != batch_size or base_action.shape[:2] != (batch_size, horizon):
            raise ValueError("base hidden, target tokens, and base action must share batch/horizon.")
        if base_action.shape[-1] != self.action_dim:
            raise ValueError(
                f"Expected action dimension {self.action_dim}, got {base_action.shape[-1]}."
            )
        if num_tokens <= 0:
            raise ValueError("current_target_tokens must contain at least one token.")

        if current_target_valid is None:
            valid = torch.ones(
                batch_size,
                num_tokens,
                device=current_target_tokens.device,
                dtype=torch.bool,
            )
        else:
            if current_target_valid.shape != (batch_size, num_tokens):
                raise ValueError(
                    "current_target_valid must have shape "
                    f"{(batch_size, num_tokens)}, got {tuple(current_target_valid.shape)}."
                )
            valid = current_target_valid.to(
                device=current_target_tokens.device, dtype=torch.bool
            )
        return batch_size, horizon, num_tokens, valid

    def _relative_geometry(
        self,
        *,
        current_reference: Optional[Tensor],
        agent_position_world: Optional[Tensor],
        agent_position_valid: Optional[Tensor],
        current_target_valid: Tensor,
        batch_size: int,
        num_tokens: int,
        device: torch.device,
        dtype: torch.dtype,
        preserve_fp32: bool = False,
    ) -> Tensor:


        geometry_dtype = torch.float32 if preserve_fp32 else dtype
        if current_reference is None:
            if agent_position_world is not None or agent_position_valid is not None:
                raise ValueError(
                    "agent positions require current_reference."
                )
            return torch.zeros(
                batch_size, num_tokens, 3, device=device, dtype=geometry_dtype
            )
        if current_reference.shape != (batch_size, num_tokens, 3):
            raise ValueError(
                "current_reference must have shape "
                f"{(batch_size, num_tokens, 3)}, got {tuple(current_reference.shape)}."
            )
        reference = current_reference.to(device=device, dtype=geometry_dtype)


        reference = torch.nan_to_num(
            reference, nan=0.0, posinf=0.0, neginf=0.0
        )
        reference = torch.where(
            current_target_valid[..., None], reference, torch.zeros_like(reference)
        )
        if agent_position_world is None:
            if agent_position_valid is not None:
                raise ValueError(
                    "agent_position_valid requires agent_position_world."
                )
            return reference
        positions = agent_position_world.to(device=device, dtype=geometry_dtype)
        if positions.shape == (batch_size, 3):
            positions = positions[:, None, :]
        elif positions.ndim != 3 or positions.shape[0] != batch_size or positions.shape[2] != 3:
            raise ValueError(
                "agent_position_world must have shape [B,3] or [B,A,3], "
                f"got {tuple(agent_position_world.shape)}."
            )
        num_anchors = int(positions.shape[1])
        if agent_position_valid is None:
            anchor_valid = torch.ones(
                batch_size, num_anchors, device=device, dtype=torch.bool
            )
        else:
            anchor_valid = agent_position_valid
            if anchor_valid.shape == (batch_size,) and num_anchors == 1:
                anchor_valid = anchor_valid[:, None]
            if anchor_valid.shape != (batch_size, num_anchors):
                raise ValueError(
                    "agent_position_valid must have shape [B,A] (or [B] for "
                    f"one anchor), got {tuple(agent_position_valid.shape)}."
                )
            anchor_valid = anchor_valid.to(device=device, dtype=torch.bool)
        anchor_valid = anchor_valid & torch.isfinite(positions).all(dim=-1)

        target_weights = current_target_valid.to(dtype=reference.dtype)
        target_centroid = (reference * target_weights[..., None]).sum(dim=1)
        target_centroid = target_centroid / target_weights.sum(dim=1).clamp_min(1.0)[
            :, None
        ]
        safe_positions = torch.nan_to_num(
            positions, nan=0.0, posinf=0.0, neginf=0.0
        )
        distance = (safe_positions - target_centroid[:, None, :]).float().square().sum(dim=-1)
        distance = distance.masked_fill(~anchor_valid, torch.inf)
        selected_index = distance.argmin(dim=1)
        selected = safe_positions.gather(
            1, selected_index[:, None, None].expand(-1, 1, 3)
        ).squeeze(1)


        any_valid_anchor = anchor_valid.any(dim=1)
        selected = torch.where(
            any_valid_anchor[:, None], selected, torch.zeros_like(selected)
        )
        relative = reference - selected[:, None, :]
        relative = torch.where(
            any_valid_anchor[:, None, None], relative, torch.zeros_like(relative)
        )
        return torch.where(
            current_target_valid[..., None], relative, torch.zeros_like(relative)
        )

    def _project_geometry_increment(self, relative_geometry: Tensor) -> Tensor:
        """Project XYZ as a stable, bias-cancelled FP32 increment."""

        first = self.relative_geometry_projection[0]
        second = self.relative_geometry_projection[2]
        if not isinstance(first, nn.Linear) or not isinstance(second, nn.Linear):
            raise RuntimeError(
                "relative_geometry_projection must remain Linear-SiLU-Linear."
            )
        with torch.autocast(
            device_type=relative_geometry.device.type, enabled=False
        ):
            coordinates = relative_geometry.float()
            first_bias = (
                torch.zeros(
                    first.out_features,
                    device=coordinates.device,
                    dtype=torch.float32,
                )
                if first.bias is None
                else first.bias.float()
            )
            activated = F.silu(
                F.linear(
                    coordinates,
                    first.weight.float(),
                    first_bias,
                )
            )
            zero_activated = F.silu(first_bias).view(1, 1, -1)
            increment = F.linear(
                activated - zero_activated,
                second.weight.float(),
                bias=None,
            )
            if second.bias is not None:
                increment = increment + second.bias.float().view(1, 1, -1) * 0.0
        return increment.to(dtype=relative_geometry.dtype)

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
                "gate must be scalar, [B], [B,1], [B,T], [B,1,1], or [B,T,1]; "
                f"got {tuple(gate_tensor.shape)}."
            )
        if not bool(torch.isfinite(gate_tensor).all().item()):
            raise ValueError("gate must be finite.")
        return gate_tensor.clamp(0.0, 1.0)

    def cap_residual(
        self,
        residual_raw: Tensor,
        base_action: Tensor,
        action_valid_mask: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Apply the per-sample RMS cap using a detached base scale."""

        if residual_raw.shape != base_action.shape:
            raise ValueError("residual_raw and base_action must have identical shapes.")
        if action_valid_mask is None:
            valid = torch.ones_like(residual_raw, dtype=torch.bool)
        else:
            if action_valid_mask.shape != residual_raw.shape:
                raise ValueError(
                    "action_valid_mask must have the same [B,T,A] shape as "
                    "the action tensors."
                )
            valid = action_valid_mask.to(
                device=residual_raw.device, dtype=torch.bool
            )
        raw_float = residual_raw.float()
        base_float = base_action.detach().float()
        valid_float = valid.to(dtype=torch.float32)
        valid_count = valid_float.sum(dim=(1, 2)).clamp_min(1.0)


        residual_rms = (
            (
                (raw_float.square() * valid_float).sum(dim=(1, 2))
                / valid_count
            )
            .clamp_min(self.eps**2)
            .sqrt()
        )
        base_rms = (
            (
                (base_float.square() * valid_float).sum(dim=(1, 2))
                / valid_count
            )
            .clamp_min(self.eps**2)
            .sqrt()
        )
        limit = self.residual_cap_fraction * base_rms.clamp_min(self.base_rms_floor)
        cap_scale = torch.minimum(
            torch.ones_like(residual_rms),
            limit / residual_rms.clamp_min(self.eps),
        )
        capped = residual_raw * cap_scale.to(dtype=residual_raw.dtype)[:, None, None]


        capped = torch.where(valid, capped, torch.zeros_like(capped))
        saturated = residual_rms > (limit + self.eps)
        return capped, cap_scale, saturated

    @classmethod
    def compose_action(
        cls,
        base_action: Tensor,
        residual_capped: Tensor,
        gate: Tensor | float,
    ) -> tuple[Tensor, Tensor]:
        """Compose action and guarantee exact fallback wherever gate is zero."""

        if residual_capped.shape != base_action.shape:
            raise ValueError("residual_capped and base_action must have identical shapes.")
        expanded_gate = cls._expanded_gate(gate, base_action)
        gated = residual_capped * expanded_gate
        candidate = base_action + gated

        action = torch.where(expanded_gate == 0, base_action, candidate)
        return action, gated

    def forward(
        self,
        base_action_hidden: Tensor,
        current_target_tokens: Tensor,
        base_action: Tensor,
        gate: Tensor | float,
        *,
        current_target_valid: Optional[Tensor] = None,
        current_reference: Optional[Tensor] = None,
        agent_position_world: Optional[Tensor] = None,
        agent_position_valid: Optional[Tensor] = None,
        timestep: Optional[Tensor] = None,
        action_valid_mask: Optional[Tensor] = None,
    ) -> TargetActionResidualOutput:
        batch_size, _, num_tokens, valid = self._validate_inputs(
            base_action_hidden=base_action_hidden,
            current_target_tokens=current_target_tokens,
            base_action=base_action,
            current_target_valid=current_target_valid,
        )
        dtype = base_action_hidden.dtype
        device = base_action_hidden.device
        if current_target_tokens.device != device or base_action.device != device:
            raise ValueError("base hidden, target tokens, and base action must share a device.")


        finite_condition = torch.isfinite(current_target_tokens).all(dim=-1)
        if current_reference is not None and current_reference.shape == (
            batch_size,
            num_tokens,
            3,
        ):
            finite_condition = finite_condition & torch.isfinite(
                current_reference
            ).all(dim=-1).to(device=device)
        valid = valid & finite_condition

        query = self.base_projection(base_action_hidden.detach())


        safe_target_tokens = torch.nan_to_num(
            current_target_tokens, nan=0.0, posinf=0.0, neginf=0.0
        )
        safe_target_tokens = torch.where(
            valid[..., None],
            safe_target_tokens,
            torch.zeros_like(safe_target_tokens),
        )
        semantic_memory = self.target_projection(safe_target_tokens)
        relative_geometry = self._relative_geometry(
            current_reference=current_reference,
            agent_position_world=agent_position_world,
            agent_position_valid=agent_position_valid,
            current_target_valid=valid,
            batch_size=batch_size,
            num_tokens=num_tokens,
            device=device,
            dtype=current_target_tokens.dtype,
            preserve_fp32=self.geometry_contrast_enabled,
        )
        if self.geometry_contrast_enabled:


            geometry_increment = self._project_geometry_increment(
                relative_geometry
            ).to(dtype=semantic_memory.dtype)
            memory = semantic_memory + geometry_increment
        else:
            geometry_memory = self.relative_geometry_projection(relative_geometry)
            memory = semantic_memory + geometry_memory

        normalized_timestep = _normalized_timestep(
            timestep,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
        )
        time_embedding = self.timestep_projection(
            _sinusoidal_embedding(normalized_timestep, self.hidden_dim)
        )
        query = query + time_embedding[:, None, :]

        if self.conditional_minus_null_enabled:


            if self.geometry_contrast_enabled:
                null_memory = semantic_memory
                null_valid = valid
            else:
                null_memory = torch.zeros_like(memory)
                null_valid = torch.zeros_like(valid)
                null_valid[:, 0] = True
            paired_hidden = self._decode_hidden(
                query=torch.cat((query, query), dim=0),
                memory=torch.cat((memory, null_memory), dim=0),
                valid=torch.cat((valid, null_valid), dim=0),
            )
            hidden, null_hidden = paired_hidden.chunk(2, dim=0)
            conditioned_residual_raw = self.residual_head(hidden)
            null_residual_raw = self.residual_head(null_hidden)


            if self.residual_math_version == "fp32_delta_v2":
                residual_raw = F.linear(
                    (hidden - null_hidden).float(),
                    self.residual_head.weight.float(),
                    bias=None,
                ).to(dtype=conditioned_residual_raw.dtype)


                residual_raw = residual_raw + self.residual_head.bias.view(
                    1, 1, -1
                ) * 0.0
            else:


                residual_raw = conditioned_residual_raw - null_residual_raw
            utility_hidden = hidden - null_hidden
        else:
            hidden = self._decode_hidden(
                query=query,
                memory=memory,
                valid=valid,
            )
            conditioned_residual_raw = self.residual_head(hidden)
            null_residual_raw = torch.zeros_like(conditioned_residual_raw)
            residual_raw = conditioned_residual_raw
            utility_hidden = hidden
        residual_capped, cap_scale, cap_saturated = self.cap_residual(
            residual_raw, base_action, action_valid_mask
        )
        action, residual_gated = self.compose_action(
            base_action, residual_capped, gate
        )

        valid_weights = valid.to(dtype=memory.dtype)
        target_summary = (memory * valid_weights[..., None]).sum(dim=1)
        target_summary = target_summary / valid_weights.sum(dim=1).clamp_min(1.0)[
            :, None
        ]
        # Utility is an optional routing diagnostic, not a representation
        # objective for the residual expert.  Its self-bootstrapped label is
        # derived from the residual's current off/on advantage and is noisy at
        # initialization.  Stop its BCE gradient at the feature boundary so it
        # cannot dominate or distort the Target-conditioned action trunk.
        utility_features = torch.cat(
            (
                utility_hidden.detach().mean(dim=1),
                target_summary.detach(),
            ),
            dim=-1,
        )
        utility_logit = self.utility_head(utility_features).squeeze(-1)

        return TargetActionResidualOutput(
            action=action,
            conditioned_residual_raw=conditioned_residual_raw,
            null_residual_raw=null_residual_raw,
            residual_raw=residual_raw,
            residual_capped=residual_capped,
            residual_gated=residual_gated,
            cap_scale=cap_scale,
            cap_saturated=cap_saturated,
            utility_logit=utility_logit,
            utility_prob=utility_logit.sigmoid(),
        )
