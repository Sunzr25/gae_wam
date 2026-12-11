from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedTargetKVAdapter(nn.Module):
    """Build reusable, per-layer FLUX.2 K/V caches from target tokens."""

    cache_version = 1

    def __init__(
        self,
        *,
        token_dim: int = 256,
        num_kv_heads: int,
        attn_head_dim: int,
        num_double_layers: int,
        num_single_layers: int,
        uncertainty_temperature: float = 1.0,
        min_visibility: float = 1e-4,
        min_confidence: float = 1e-6,
        pad_missing_future: bool = True,
        layer_stride: int = 1,
        active_layer_indices: Optional[list[int]] = None,
        initial_gate: float = 0.0,
        bounded_gate_min: Optional[float] = None,
        bounded_gate_max: Optional[float] = None,
        normalize_residual: bool = False,
        action_hidden_dim: Optional[int] = None,
        film_enabled: bool = False,
        film_strength: float = 0.05,
        reliability_gate_enabled: bool = False,
        reliability_low: float = 0.20,
        reliability_high: float = 0.55,
        reliability_floor: float = 0.0,
        reliability_apply_to_kv: bool = True,
        reliability_apply_to_film: bool = True,
        semantic_reliability_enabled: bool = False,
        reliability_score_mode: str = "product",
        utilization_decoder_enabled: bool = False,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        if token_dim <= 0:
            raise ValueError(f"`token_dim` must be positive, got {token_dim}.")
        if num_kv_heads <= 0 or attn_head_dim <= 0:
            raise ValueError("`num_kv_heads` and `attn_head_dim` must be positive.")
        if num_double_layers < 0 or num_single_layers < 0:
            raise ValueError("Layer counts cannot be negative.")
        if uncertainty_temperature <= 0:
            raise ValueError("`uncertainty_temperature` must be positive.")

        self.token_dim = int(token_dim)
        self.num_kv_heads = int(num_kv_heads)
        self.attn_head_dim = int(attn_head_dim)
        self.attn_dim = self.num_kv_heads * self.attn_head_dim
        self.num_double_layers = int(num_double_layers)
        self.num_single_layers = int(num_single_layers)
        self.uncertainty_temperature = float(uncertainty_temperature)
        self.min_visibility = float(min_visibility)
        self.min_confidence = float(min_confidence)
        self.pad_missing_future = bool(pad_missing_future)
        self.enabled = bool(enabled)
        self.layer_stride = layer_stride
        self.normalize_residual = bool(normalize_residual)
        self.action_hidden_dim = int(
            self.attn_dim if action_hidden_dim is None else action_hidden_dim
        )
        self.film_enabled = bool(film_enabled)
        self.film_strength = float(film_strength)
        self.reliability_gate_enabled = bool(reliability_gate_enabled)
        self.reliability_low = float(reliability_low)
        self.reliability_high = float(reliability_high)
        self.reliability_floor = float(reliability_floor)
        self.reliability_apply_to_kv = bool(reliability_apply_to_kv)
        self.reliability_apply_to_film = bool(reliability_apply_to_film)
        self.semantic_reliability_enabled = bool(semantic_reliability_enabled)
        self.reliability_score_mode = str(reliability_score_mode).strip().lower()
        self.utilization_decoder_enabled = bool(utilization_decoder_enabled)
        if self.action_hidden_dim <= 0:
            raise ValueError("`action_hidden_dim` must be positive.")
        if not 0.0 <= self.film_strength <= 1.0:
            raise ValueError("`film_strength` must be in [0,1].")
        if not 0.0 <= self.reliability_low < self.reliability_high <= 1.0:
            raise ValueError(
                "reliability thresholds must satisfy "
                "0 <= reliability_low < reliability_high <= 1."
            )
        if not 0.0 <= self.reliability_floor <= 1.0:
            raise ValueError("`reliability_floor` must be in [0,1].")
        if self.reliability_score_mode not in {
            "product",
            "semantic_with_geometry_bypass",
        }:
            raise ValueError(
                "reliability_score_mode must be product or "
                "semantic_with_geometry_bypass."
            )

        self.input_norm = nn.LayerNorm(self.token_dim)
        self.type_embedding = nn.Parameter(torch.zeros(2, self.token_dim))
        nn.init.normal_(self.type_embedding, std=0.02)
        self.shared_k_proj = nn.Linear(self.token_dim, self.attn_dim, bias=False)
        self.shared_v_proj = nn.Linear(self.token_dim, self.attn_dim, bias=False)

        total_layers = self.num_double_layers + self.num_single_layers
        if active_layer_indices is None:
            self.active_layer_indices = None
        else:
            indices = tuple(sorted({int(value) for value in active_layer_indices}))
            if any(value < 0 or value >= total_layers for value in indices):
                raise ValueError(
                    "active_layer_indices must fall within "
                    f"[0,{total_layers}), got {indices}."
                )
            if not indices:
                raise ValueError("active_layer_indices cannot be empty.")
            self.active_layer_indices = indices
        bounded = bounded_gate_min is not None or bounded_gate_max is not None
        if bounded:
            if bounded_gate_min is None or bounded_gate_max is None:
                raise ValueError(
                    "bounded_gate_min and bounded_gate_max must be provided together."
                )
            self.bounded_gate_min = float(bounded_gate_min)
            self.bounded_gate_max = float(bounded_gate_max)
            if not 0.0 <= self.bounded_gate_min < self.bounded_gate_max <= 1.0:
                raise ValueError(
                    "bounded target gates must satisfy 0 <= min < max <= 1."
                )
            if not self.bounded_gate_min <= float(initial_gate) <= self.bounded_gate_max:
                raise ValueError(
                    "initial_gate must lie within the configured bounded gate interval."
                )
            fraction = (
                (float(initial_gate) - self.bounded_gate_min)
                / (self.bounded_gate_max - self.bounded_gate_min)
            )
            fraction = min(max(fraction, 1e-4), 1.0 - 1e-4)
            initial_gate_logit = math.log(fraction / (1.0 - fraction))
        else:
            self.bounded_gate_min = None
            self.bounded_gate_max = None
            if not -0.99 < float(initial_gate) < 0.99:
                raise ValueError("initial_gate must be strictly within (-0.99,0.99).")
            initial_gate_logit = math.atanh(float(initial_gate))
        self.layer_k_scale = nn.Parameter(torch.zeros(total_layers, self.attn_dim))
        self.layer_k_bias = nn.Parameter(torch.zeros(total_layers, self.attn_dim))
        self.layer_v_scale = nn.Parameter(torch.zeros(total_layers, self.attn_dim))
        self.layer_v_bias = nn.Parameter(torch.zeros(total_layers, self.attn_dim))
        self.layer_gates = nn.Parameter(
            torch.full((total_layers,), initial_gate_logit)
        )
        if self.film_enabled:
            self.shared_film_proj = nn.Sequential(
                nn.Linear(self.token_dim, self.token_dim, bias=False),
                nn.SiLU(),
                nn.Linear(
                    self.token_dim,
                    2 * self.action_hidden_dim,
                    bias=False,
                ),
            )
            self.layer_film_scale = nn.Parameter(
                torch.zeros(total_layers, 2 * self.action_hidden_dim)
            )
            self.layer_film_bias = nn.Parameter(
                torch.zeros(total_layers, 2 * self.action_hidden_dim)
            )
        else:
            self.shared_film_proj = None
            self.layer_film_scale = None
            self.layer_film_bias = None
        if self.utilization_decoder_enabled:
            self.utilization_decoder = nn.Sequential(
                nn.LayerNorm(self.action_hidden_dim),
                nn.Linear(self.action_hidden_dim, self.token_dim),
                nn.SiLU(),
                nn.Linear(self.token_dim, 3),
            )
        else:
            self.utilization_decoder = None

    @property
    def layer_stride(self) -> int:
        return self._layer_stride

    @layer_stride.setter
    def layer_stride(self, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"`layer_stride` must be a positive integer, got {value!r}.")
        self._layer_stride = int(value)

    @classmethod
    def from_mot(
        cls,
        mot: nn.Module,
        *,
        token_dim: int = 256,
        **kwargs,
    ) -> "GatedTargetKVAdapter":
        """Create an adapter whose layer layout and attention width match ``mot``."""

        if str(getattr(mot, "block_protocol", "")) != "flux2":
            raise ValueError("GatedTargetKVAdapter currently supports only FLUX.2 MoT.")
        video_expert = mot.mixtures["video"]
        action_expert = mot.mixtures["action"]
        action_hidden_dim = getattr(action_expert, "hidden_dim", None)
        if action_hidden_dim is None:
            action_hidden_dim = getattr(action_expert, "attn_dim", None)
        if action_hidden_dim is None:
            action_heads = getattr(
                action_expert,
                "num_heads",
                getattr(mot, "num_kv_heads", 1),
            )
            action_head_dim = getattr(
                action_expert,
                "attn_head_dim",
                getattr(mot, "attn_head_dim", 1),
            )
            action_hidden_dim = int(action_heads) * int(action_head_dim)
        return cls(
            token_dim=token_dim,
            num_kv_heads=int(mot.num_kv_heads),
            attn_head_dim=int(mot.attn_head_dim),
            num_double_layers=int(getattr(video_expert, "double_layers")),
            num_single_layers=int(getattr(video_expert, "single_layers")),
            action_hidden_dim=int(action_hidden_dim),
            **kwargs,
        )

    def effective_layer_gates(self) -> torch.Tensor:
        """Return the actual residual multipliers used by MoT."""

        if self.bounded_gate_min is None:
            return torch.tanh(self.layer_gates)
        return self.bounded_gate_min + (
            self.bounded_gate_max - self.bounded_gate_min
        ) * torch.sigmoid(self.layer_gates)

    def _validate_tokens(
        self,
        name: str,
        tokens: torch.Tensor,
        batch_size: Optional[int] = None,
    ) -> None:
        if tokens.ndim != 3 or tokens.shape[-1] != self.token_dim:
            raise ValueError(
                f"`{name}` must have shape [B,N,{self.token_dim}], got {tuple(tokens.shape)}."
            )
        if batch_size is not None and tokens.shape[0] != batch_size:
            raise ValueError(f"`{name}` batch size must be {batch_size}, got {tokens.shape[0]}.")

    @staticmethod
    def _visibility_or_ones(
        visibility: Optional[torch.Tensor],
        tokens: torch.Tensor,
    ) -> torch.Tensor:
        if visibility is None:
            return torch.ones(tokens.shape[:2], device=tokens.device, dtype=tokens.dtype)
        if tuple(visibility.shape) != tuple(tokens.shape[:2]):
            raise ValueError(
                f"Visibility must have shape {tuple(tokens.shape[:2])}, got {tuple(visibility.shape)}."
            )
        return visibility.to(device=tokens.device, dtype=tokens.dtype)

    @staticmethod
    def _uncertainty_scalar(
        uncertainty: Optional[torch.Tensor],
        tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if uncertainty is None:
            scalar = torch.zeros(tokens.shape[:2], device=tokens.device, dtype=tokens.dtype)
            finite = torch.ones(tokens.shape[:2], device=tokens.device, dtype=torch.bool)
            return scalar, finite
        if uncertainty.ndim == 2:
            scalar = uncertainty
        elif uncertainty.ndim == 3 and uncertainty.shape[-1] in (1, 3):
            scalar = uncertainty.mean(dim=-1)
        else:
            raise ValueError(
                "Uncertainty must have shape [B,N], [B,N,1], or [B,N,3], "
                f"got {tuple(uncertainty.shape)}."
            )
        if tuple(scalar.shape) != tuple(tokens.shape[:2]):
            raise ValueError(
                f"Uncertainty must start with shape {tuple(tokens.shape[:2])}, "
                f"got {tuple(uncertainty.shape)}."
            )
        scalar = scalar.to(device=tokens.device, dtype=tokens.dtype)
        return scalar, torch.isfinite(scalar)

    def _metadata(
        self,
        tokens: torch.Tensor,
        visibility: Optional[torch.Tensor],
        uncertainty: Optional[torch.Tensor],
        geometry_confidence: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        visibility_value = self._visibility_or_ones(visibility, tokens)
        geometry_value = self._visibility_or_ones(
            geometry_confidence, tokens
        )
        uncertainty_value, uncertainty_finite = self._uncertainty_scalar(uncertainty, tokens)
        token_finite = torch.isfinite(tokens).all(dim=-1)
        visibility_finite = torch.isfinite(visibility_value)
        geometry_finite = torch.isfinite(geometry_value)

        safe_visibility = torch.nan_to_num(
            visibility_value,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)
        safe_uncertainty = torch.nan_to_num(
            uncertainty_value,
            nan=0.0,
            posinf=1e4,
            neginf=0.0,
        ).clamp_min(0.0)
        safe_geometry = torch.nan_to_num(
            geometry_value,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)
        confidence = safe_visibility * safe_geometry * torch.exp(
            -safe_uncertainty / self.uncertainty_temperature
        )
        valid = (
            token_finite
            & visibility_finite
            & geometry_finite
            & uncertainty_finite
            & (safe_visibility > self.min_visibility)
            & (confidence > self.min_confidence)
        )
        return valid, confidence.masked_fill(~valid, 0.0)

    def _typed_tokens(
        self,
        current_tokens: torch.Tensor,
        future_tokens: Optional[torch.Tensor],
        current_visibility: Optional[torch.Tensor],
        future_visibility: Optional[torch.Tensor],
        current_uncertainty: Optional[torch.Tensor],
        future_uncertainty: Optional[torch.Tensor],
        current_geometry_confidence: Optional[torch.Tensor],
        future_geometry_confidence: Optional[torch.Tensor],
        current_token_type: str = "current",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        if current_token_type not in {"current", "future"}:
            raise ValueError(
                "current_token_type must be 'current' or 'future', got "
                f"{current_token_type!r}."
            )
        if current_token_type == "future" and future_tokens is not None:
            raise ValueError(
                "future-typed primary tokens cannot be combined with a second "
                "future_tokens tensor."
            )
        self._validate_tokens("current_tokens", current_tokens)
        batch_size, current_len = current_tokens.shape[:2]
        current_valid, current_confidence = self._metadata(
            current_tokens,
            current_visibility,
            current_uncertainty,
            current_geometry_confidence,
        )
        safe_current = torch.nan_to_num(current_tokens)
        type_index = 0 if current_token_type == "current" else 1
        typed = [safe_current + self.type_embedding[type_index].to(safe_current)]
        valid = [current_valid]
        confidence = [current_confidence]

        if (
            current_token_type == "current"
            and future_tokens is None
            and self.pad_missing_future
        ):
            future_tokens = torch.zeros_like(current_tokens)
            future_visibility = torch.zeros(
                current_tokens.shape[:2],
                device=current_tokens.device,
                dtype=current_tokens.dtype,
            )
            future_uncertainty = None
            future_geometry_confidence = None

        future_len = 0
        if future_tokens is not None:
            self._validate_tokens("future_tokens", future_tokens, batch_size=batch_size)
            future_len = int(future_tokens.shape[1])
            future_valid, future_confidence = self._metadata(
                future_tokens,
                future_visibility,
                future_uncertainty,
                future_geometry_confidence,
            )
            safe_future = torch.nan_to_num(future_tokens)
            typed.append(safe_future + self.type_embedding[1].to(safe_future))
            valid.append(future_valid)
            confidence.append(future_confidence)

        return (
            self.input_norm(torch.cat(typed, dim=1)),
            torch.cat(valid, dim=1),
            torch.cat(confidence, dim=1),
            int(current_len),
            future_len,
        )

    def _layer_cache(
        self,
        base_k: torch.Tensor,
        base_v: torch.Tensor,
        valid: torch.Tensor,
        confidence: torch.Tensor,
        pooled_tokens: torch.Tensor,
        any_valid: torch.Tensor,
        reliability_gain: torch.Tensor,
        layer_idx: int,
    ) -> dict[str, torch.Tensor]:
        k = (
            base_k * (1 + self.layer_k_scale[layer_idx].to(base_k))
            + self.layer_k_bias[layer_idx].to(base_k)
        )
        k = k.view(*k.shape[:2], self.num_kv_heads, self.attn_head_dim)

        k = F.normalize(k.float(), dim=-1, eps=1e-6) * (self.attn_head_dim ** 0.5)
        k = k.to(dtype=base_k.dtype)
        k = k.reshape(*k.shape[:2], self.attn_dim)
        v = (
            base_v * (1 + self.layer_v_scale[layer_idx].to(base_v))
            + self.layer_v_bias[layer_idx].to(base_v)
        )
        cache = {
            "k": k,
            "v": v,
            "valid": valid,
            "confidence": confidence,
            "gate": self.layer_gates[layer_idx],
            "normalize_residual": self.normalize_residual,
        }
        if self.bounded_gate_min is not None:
            cache["gate_min"] = self.bounded_gate_min
            cache["gate_max"] = self.bounded_gate_max
        if self.reliability_gate_enabled and self.reliability_apply_to_kv:


            cache["kv_reliability_gain"] = reliability_gain
        if self.shared_film_proj is not None:
            film = self.shared_film_proj(pooled_tokens)
            film = (
                film
                * (1.0 + self.layer_film_scale[layer_idx].to(film))
                + self.layer_film_bias[layer_idx].to(film)
            )
            film = torch.tanh(film)
            film_rms = film.float().square().mean(
                dim=-1, keepdim=True
            ).add(1e-6).sqrt()


            film = film * (1.0 / film_rms).detach().to(film.dtype)
            film = film * any_valid.to(film.dtype)
            film_scale, film_shift = film.chunk(2, dim=-1)
            cache["film_scale"] = film_scale
            cache["film_shift"] = film_shift
            cache["film_strength"] = self.film_strength
            if self.reliability_gate_enabled and self.reliability_apply_to_film:
                cache["film_reliability_gain"] = reliability_gain
        return cache

    def _current_reliability(
        self,
        valid: torch.Tensor,
        confidence: torch.Tensor,
        *,
        current_len: int,
        semantic_reliability: Optional[torch.Tensor],
        semantic_reliability_enabled_override: Optional[bool] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return geometric/semantic/final scores and post-normalization gain."""

        current_valid = valid[:, :current_len]
        current_confidence = confidence[:, :current_len]
        valid_count = current_valid.float().sum(dim=1, keepdim=True)
        geometry_score = (
            current_confidence.float()
            * current_valid.to(dtype=current_confidence.dtype)
        ).sum(dim=1, keepdim=True) / valid_count.clamp_min(1.0)
        has_valid = valid_count > 0
        geometry_score = torch.where(
            has_valid, geometry_score, torch.zeros_like(geometry_score)
        ).clamp(0.0, 1.0)

        semantic_reliability_enabled = (
            self.semantic_reliability_enabled
            if semantic_reliability_enabled_override is None
            else bool(semantic_reliability_enabled_override)
        )
        if semantic_reliability_enabled:
            if semantic_reliability is None:
                raise ValueError(
                    "semantic_reliability_enabled requires a runtime semantic score."
                )
            semantic_score = semantic_reliability
            if semantic_score.ndim == 1:
                semantic_score = semantic_score[:, None]
            if semantic_score.shape != geometry_score.shape:
                raise ValueError(
                    "semantic reliability must be [B] or [B,1], got "
                    f"{tuple(semantic_score.shape)}."
                )
            semantic_score = torch.nan_to_num(
                semantic_score.float(), nan=0.0, posinf=1.0, neginf=0.0
            ).clamp(0.0, 1.0)
        else:
            semantic_score = torch.ones_like(geometry_score)
        if (
            semantic_reliability_enabled
            and self.reliability_score_mode == "semantic_with_geometry_bypass"
        ):
            score = semantic_score
        else:
            score = geometry_score * semantic_score

        unit_gain = (
            (score - self.reliability_low)
            / (self.reliability_high - self.reliability_low)
        ).clamp(0.0, 1.0)
        gain = self.reliability_floor + (1.0 - self.reliability_floor) * unit_gain
        gain = gain * has_valid.to(dtype=gain.dtype)
        if not self.reliability_gate_enabled:


            gain = has_valid.to(dtype=gain.dtype)
        return (
            geometry_score.to(dtype=confidence.dtype),
            semantic_score.to(dtype=confidence.dtype),
            score.to(dtype=confidence.dtype),
            gain.to(dtype=confidence.dtype),
        )

    def _layer_enabled(self, layer_idx: int) -> bool:
        if self.active_layer_indices is not None:
            return layer_idx in self.active_layer_indices
        return layer_idx % self.layer_stride == 0

    def forward(
        self,
        current_tokens: torch.Tensor,
        *,
        future_tokens: Optional[torch.Tensor] = None,
        current_visibility: Optional[torch.Tensor] = None,
        future_visibility: Optional[torch.Tensor] = None,
        current_uncertainty: Optional[torch.Tensor] = None,
        future_uncertainty: Optional[torch.Tensor] = None,
        current_geometry_confidence: Optional[torch.Tensor] = None,
        future_geometry_confidence: Optional[torch.Tensor] = None,
        current_semantic_reliability: Optional[torch.Tensor] = None,
        current_token_type: str = "current",
        semantic_reliability_enabled_override: Optional[bool] = None,
    ) -> dict[str, object]:
        total_layers = self.num_double_layers + self.num_single_layers
        if current_token_type not in {"current", "future"}:
            raise ValueError(
                "current_token_type must be 'current' or 'future', got "
                f"{current_token_type!r}."
            )
        if not self.enabled:
            layers = [None] * total_layers
            current_len = (
                0 if current_token_type == "future" else int(current_tokens.shape[1])
            )
            future_len = (
                int(current_tokens.shape[1])
                if current_token_type == "future"
                else (0 if future_tokens is None else int(future_tokens.shape[1]))
            )
            return {
                "version": self.cache_version,
                "double": layers[: self.num_double_layers],
                "single": layers[self.num_double_layers :],
                "layer_stride": self.layer_stride,
                "current_len": current_len,
                "future_len": future_len,
                "num_tokens": 0,
            }
        tokens, valid, confidence, current_len, future_len = self._typed_tokens(
            current_tokens,
            future_tokens,
            current_visibility,
            future_visibility,
            current_uncertainty,
            future_uncertainty,
            current_geometry_confidence,
            future_geometry_confidence,
            current_token_type,
        )
        base_k = self.shared_k_proj(tokens)
        base_v = self.shared_v_proj(tokens)
        (
            geometry_reliability_score,
            semantic_reliability_score,
            reliability_score,
            reliability_gain,
        ) = self._current_reliability(
            valid,
            confidence,
            current_len=current_len,
            semantic_reliability=current_semantic_reliability,
            semantic_reliability_enabled_override=(
                semantic_reliability_enabled_override
            ),
        )
        confidence_sum = confidence.sum(dim=1, keepdim=True)
        pooled_tokens = (
            tokens * confidence.unsqueeze(-1)
        ).sum(dim=1) / confidence_sum.clamp_min(self.min_confidence)
        any_valid = valid.any(dim=1, keepdim=True)
        pooled_tokens = torch.where(
            any_valid,
            pooled_tokens,
            torch.zeros_like(pooled_tokens),
        )
        layers = [
            (
                self._layer_cache(
                    base_k,
                    base_v,
                    valid,
                    confidence,
                    pooled_tokens,
                    any_valid,
                    reliability_gain,
                    layer_idx,
                )
                if self._layer_enabled(layer_idx)
                else None
            )
            for layer_idx in range(total_layers)
        ]
        reported_current_len = current_len
        reported_future_len = future_len
        if current_token_type == "future":
            reported_current_len = 0
            reported_future_len = current_len


        for layer in layers:
            if layer is not None:
                layer["current_len"] = reported_current_len
                layer["future_len"] = reported_future_len
        return {
            "version": self.cache_version,
            "double": layers[: self.num_double_layers],
            "single": layers[self.num_double_layers :],
            "layer_stride": self.layer_stride,
            "current_len": reported_current_len,
            "future_len": reported_future_len,
            "num_tokens": int(tokens.shape[1]),
            "reliability_gate_enabled": self.reliability_gate_enabled,
            "geometry_reliability_score": geometry_reliability_score,
            "semantic_reliability_score": semantic_reliability_score,
            "reliability_score": reliability_score,
            "reliability_gain": reliability_gain,
            "reliability_suppressed": (reliability_gain < 0.5).to(
                dtype=reliability_gain.dtype
            ),
        }

    def decode_action_geometry(self, action_hidden: torch.Tensor) -> Optional[torch.Tensor]:
        """Decode target-relative XYZ from final action hidden states."""

        if self.utilization_decoder is None:
            return None
        if action_hidden.ndim != 3 or action_hidden.shape[-1] != self.action_hidden_dim:
            raise ValueError(
                "action_hidden must have shape "
                f"[B,T,{self.action_hidden_dim}], got {tuple(action_hidden.shape)}."
            )
        return self.utilization_decoder(action_hidden.mean(dim=1))
