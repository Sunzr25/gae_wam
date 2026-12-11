"""Training-only full future-state alignment for ImageWAM."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .distributed_reduction import ddp_global_weighted_mean


Tensor = torch.Tensor


def _pool_sequence(tokens: Tensor, output_tokens: int) -> Tensor:
    """Pool a flattened spatial token grid while preserving its order."""

    if tokens.ndim != 3:
        raise ValueError(
            f"full-state tokens must be [B,N,C], got {tuple(tokens.shape)}."
        )
    if output_tokens <= 0:
        raise ValueError("output_tokens must be positive.")
    if int(tokens.shape[1]) == output_tokens:
        return tokens
    return F.adaptive_avg_pool1d(
        tokens.transpose(1, 2), output_tokens
    ).transpose(1, 2)


def _pool_spatial_sequence(
    tokens: Tensor,
    *,
    input_grid: Tuple[int, int],
    output_grid: Tuple[int, int],
) -> Tensor:
    """Pool a flattened row-major image grid without mixing spatial axes."""

    if tokens.ndim != 3:
        raise ValueError(
            f"full-state tokens must be [B,N,C], got {tuple(tokens.shape)}."
        )
    input_height, input_width = map(int, input_grid)
    output_height, output_width = map(int, output_grid)
    if min(input_height, input_width, output_height, output_width) <= 0:
        raise ValueError("input and output grid dimensions must be positive.")
    if input_height * input_width != int(tokens.shape[1]):
        raise ValueError(
            "input_grid does not match the flattened token sequence: "
            f"{input_height}*{input_width} != {tokens.shape[1]}."
        )
    image = tokens.transpose(1, 2).reshape(
        int(tokens.shape[0]),
        int(tokens.shape[2]),
        input_height,
        input_width,
    )
    pooled = F.adaptive_avg_pool2d(image, (output_height, output_width))
    return pooled.flatten(2).transpose(1, 2)


def _sinusoidal_positions(
    length: int,
    width: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    if length <= 0 or width <= 0:
        raise ValueError("positional encoding length and width must be positive.")
    positions = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    even_width = (width + 1) // 2
    frequencies = torch.exp(
        torch.arange(even_width, device=device, dtype=torch.float32)
        * (-torch.log(torch.tensor(10000.0, device=device)) / max(even_width - 1, 1))
    )[None, :]
    angles = positions * frequencies
    encoding = torch.zeros(length, width, device=device, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(angles[:, : encoding[:, 0::2].shape[1]])
    encoding[:, 1::2] = torch.cos(angles[:, : encoding[:, 1::2].shape[1]])
    return encoding.to(dtype=dtype)


class _FullStateTransitionBlock(nn.Module):
    """One self/cross-attention block for action-conditioned state prediction."""

    def __init__(self, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        self.state_norm = nn.LayerNorm(hidden_dim)
        self.state_attention = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.action_norm = nn.LayerNorm(hidden_dim)
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.mlp_norm = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )

    def forward(
        self,
        state: Tensor,
        action: Tensor,
        *,
        action_key_padding_mask: Optional[Tensor],
    ) -> Tensor:
        normalized_state = self.state_norm(state)
        state_update, _ = self.state_attention(
            normalized_state,
            normalized_state,
            normalized_state,
            need_weights=False,
        )
        state = state + state_update
        query = self.action_norm(state)
        action_update, _ = self.cross_attention(
            query,
            action,
            action,
            key_padding_mask=action_key_padding_mask,
            need_weights=False,
        )
        state = state + action_update
        return state + self.mlp(self.mlp_norm(state))


class ActionConditionedFullStatePredictor(nn.Module):
    """Predict a full endpoint latent grid from current state and an action chunk."""

    def __init__(
        self,
        *,
        latent_dim: int,
        action_dim: int,
        state_grid: Tuple[int, int] = (8, 16),
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        if latent_dim <= 0 or action_dim <= 0:
            raise ValueError("latent_dim and action_dim must be positive.")
        if min(map(int, state_grid)) <= 0 or hidden_dim <= 0 or num_layers <= 0:
            raise ValueError("state_grid, hidden_dim and num_layers must be positive.")
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads.")
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.state_grid = tuple(map(int, state_grid))
        self.state_tokens = self.state_grid[0] * self.state_grid[1]
        self.current_projection = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, hidden_dim),
        )
        self.action_projection = nn.Sequential(
            nn.LayerNorm(action_dim),
            nn.Linear(action_dim, hidden_dim),
        )
        self.blocks = nn.ModuleList(
            _FullStateTransitionBlock(hidden_dim, num_heads)
            for _ in range(num_layers)
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, latent_dim)


        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def _transition_residual(
        self,
        current_tokens: Tensor,
        action_tokens: Tensor,
        *,
        input_grid: Tuple[int, int],
        action_validity: Optional[Tensor] = None,
    ) -> Tensor:
        if current_tokens.ndim != 3 or action_tokens.ndim != 3:
            raise ValueError("current and action tokens must both be rank three.")
        if int(current_tokens.shape[0]) != int(action_tokens.shape[0]):
            raise ValueError("current and action tokens must share a batch axis.")
        if int(current_tokens.shape[-1]) != self.latent_dim:
            raise ValueError(
                f"current latent width must be {self.latent_dim}, got "
                f"{current_tokens.shape[-1]}."
            )
        if int(action_tokens.shape[-1]) != self.action_dim:
            raise ValueError(
                f"action width must be {self.action_dim}, got "
                f"{action_tokens.shape[-1]}."
            )
        batch, horizon = map(int, action_tokens.shape[:2])
        current = _pool_spatial_sequence(
            current_tokens,
            input_grid=input_grid,
            output_grid=self.state_grid,
        )


        compute_dtype = self.current_projection[0].weight.dtype
        current = current.to(dtype=compute_dtype)
        action_tokens = action_tokens.to(dtype=compute_dtype)
        hidden = self.current_projection(current)
        action = self.action_projection(action_tokens)
        action = action + _sinusoidal_positions(
            horizon,
            int(action.shape[-1]),
            device=action.device,
            dtype=action.dtype,
        )[None]

        key_padding_mask = None
        if action_validity is not None:
            if tuple(action_validity.shape) != (batch, horizon):
                raise ValueError(
                    "action_validity must have shape [B,H], got "
                    f"{tuple(action_validity.shape)}."
                )
            validity = action_validity.to(device=action.device, dtype=torch.bool)


            all_invalid = ~validity.any(dim=1)
            if bool(all_invalid.any().item()):
                validity = validity.clone()
                validity[all_invalid, 0] = True
                action = action.clone()
                action[all_invalid, 0] = 0.0
            key_padding_mask = ~validity

        for block in self.blocks:
            hidden = block(
                hidden,
                action,
                action_key_padding_mask=key_padding_mask,
            )
        return self.output_projection(self.output_norm(hidden))

    def forward(
        self,
        current_tokens: Tensor,
        action_tokens: Tensor,
        *,
        input_grid: Tuple[int, int],
        action_validity: Optional[Tensor] = None,
    ) -> Tensor:
        """Return current state plus an explicitly action-dependent change."""

        current = _pool_spatial_sequence(
            current_tokens,
            input_grid=input_grid,
            output_grid=self.state_grid,
        )
        conditioned = self._transition_residual(
            current_tokens,
            action_tokens,
            input_grid=input_grid,
            action_validity=action_validity,
        )
        null = self._transition_residual(
            current_tokens,
            torch.zeros_like(action_tokens),
            input_grid=input_grid,
            action_validity=action_validity,
        )
        return current.to(dtype=conditioned.dtype) + conditioned - null


@dataclass
class FullStateAlignmentOutput:
    edit_state: Tensor
    action_state: Tensor
    target_state: Tensor
    total_loss: Tensor
    losses: Dict[str, Tensor] = field(default_factory=dict)
    metrics: Dict[str, Tensor] = field(default_factory=dict)


class FullStateAlignment(nn.Module):
    """Align ImageWAM edit/action predictions to a full future latent state."""

    def __init__(
        self,
        *,
        latent_dim: int,
        action_dim: int,
        state_grid: Tuple[int, int] = (8, 16),
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        edit_weight: float = 1.0,
        action_weight: float = 1.0,
        agreement_weight: float = 0.5,
        huber_beta: float = 0.10,
        global_reduction_enabled: bool = True,
    ) -> None:
        super().__init__()
        for name, value in (
            ("edit_weight", edit_weight),
            ("action_weight", action_weight),
            ("agreement_weight", agreement_weight),
        ):
            if float(value) < 0.0:
                raise ValueError(f"{name} must be non-negative.")
        if huber_beta <= 0.0:
            raise ValueError("huber_beta must be positive.")
        self.latent_dim = int(latent_dim)
        self.state_grid = tuple(map(int, state_grid))
        if min(self.state_grid) <= 0:
            raise ValueError("state_grid dimensions must be positive.")
        self.state_tokens = self.state_grid[0] * self.state_grid[1]
        self.edit_weight = float(edit_weight)
        self.action_weight = float(action_weight)
        self.agreement_weight = float(agreement_weight)
        self.huber_beta = float(huber_beta)
        self.global_reduction_enabled = bool(global_reduction_enabled)
        self.action_predictor = ActionConditionedFullStatePredictor(
            latent_dim=latent_dim,
            action_dim=action_dim,
            state_grid=self.state_grid,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=num_layers,
        )

    def _weighted_mean(self, values: Tensor, sample_weight: Tensor) -> Tensor:
        if values.ndim < 1 or int(values.shape[0]) != int(sample_weight.shape[0]):
            raise ValueError("values and sample_weight must share their batch axis.")
        per_sample = values.float().flatten(1).mean(dim=1)
        return ddp_global_weighted_mean(
            per_sample,
            sample_weight.detach().float(),
            enabled=self.global_reduction_enabled,
        )

    def _error(self, prediction: Tensor, target: Tensor) -> Tensor:
        return F.smooth_l1_loss(
            prediction.float(),
            target.detach().float(),
            reduction="none",
            beta=self.huber_beta,
        )

    def _predict_action_state(
        self,
        context_tokens: Tensor,
        action_tokens: Tensor,
        spatial_shape: Tuple[int, int],
        action_validity: Optional[Tensor],
    ) -> Tensor:
        return self.action_predictor(
            context_tokens,
            action_tokens,
            input_grid=spatial_shape,
            action_validity=action_validity,
        )

    def forward(
        self,
        *,
        context_tokens: Tensor,
        edit_endpoint_tokens: Tensor,
        action_tokens: Tensor,
        target_endpoint_tokens: Tensor,
        spatial_shape: Tuple[int, int],
        action_validity: Optional[Tensor] = None,
        sample_weight: Optional[Tensor] = None,
    ) -> FullStateAlignmentOutput:
        tensors = {
            "context_tokens": context_tokens,
            "edit_endpoint_tokens": edit_endpoint_tokens,
            "action_tokens": action_tokens,
            "target_endpoint_tokens": target_endpoint_tokens,
        }
        if any(value.ndim != 3 for value in tensors.values()):
            shapes = {name: tuple(value.shape) for name, value in tensors.items()}
            raise ValueError(f"all full-state inputs must be rank three: {shapes}.")
        batch = int(context_tokens.shape[0])
        if any(int(value.shape[0]) != batch for value in tensors.values()):
            raise ValueError("all full-state inputs must share their batch axis.")
        if any(
            int(value.shape[-1]) != self.latent_dim
            for name, value in tensors.items()
            if name != "action_tokens"
        ):
            raise ValueError(
                f"image-latent inputs must have width {self.latent_dim}."
            )
        if sample_weight is None:
            sample_weight = torch.ones(
                batch, device=context_tokens.device, dtype=torch.float32
            )
        if tuple(sample_weight.shape) != (batch,):
            raise ValueError("sample_weight must have shape [B].")
        sample_weight = torch.nan_to_num(
            sample_weight.detach().float(), nan=0.0, posinf=0.0, neginf=0.0
        ).clamp(0.0, 1.0)

        edit_state = _pool_spatial_sequence(
            edit_endpoint_tokens,
            input_grid=spatial_shape,
            output_grid=self.state_grid,
        )
        target_state = _pool_spatial_sequence(
            target_endpoint_tokens.detach(),
            input_grid=spatial_shape,
            output_grid=self.state_grid,
        )
        action_state = self._predict_action_state(
            context_tokens,
            action_tokens,
            spatial_shape,
            action_validity,
        )

        edit_error = self._error(edit_state, target_state)
        action_error = self._error(action_state, target_state)
        agreement_error = 0.5 * (
            self._error(edit_state, action_state.detach())
            + self._error(action_state, edit_state.detach())
        )
        edit_loss = self._weighted_mean(edit_error, sample_weight)
        action_loss = self._weighted_mean(action_error, sample_weight)
        agreement_loss = self._weighted_mean(agreement_error, sample_weight)
        total = (
            self.edit_weight * edit_loss
            + self.action_weight * action_loss
            + self.agreement_weight * agreement_loss
        )

        with torch.no_grad():
            if batch > 1:
                shuffled_action = action_tokens.roll(1, dims=0)
                shuffled_validity = (
                    None
                    if action_validity is None
                    else action_validity.roll(1, dims=0)
                )
                shuffled_state = self._predict_action_state(
                    context_tokens,
                    shuffled_action,
                    spatial_shape,
                    shuffled_validity,
                )
                shuffled_error = self._weighted_mean(
                    self._error(shuffled_state, target_state), sample_weight
                )
                shuffled_gap = shuffled_error - action_loss.detach()
                shuffled_valid = sample_weight.gt(0).float().mean()
            else:
                shuffled_error = action_loss.detach() * 0.0
                shuffled_gap = action_loss.detach() * 0.0
                shuffled_valid = action_loss.detach() * 0.0

            null_action = torch.zeros_like(action_tokens)
            null_state = self._predict_action_state(
                context_tokens,
                null_action,
                spatial_shape,
                action_validity,
            )
            null_error = self._weighted_mean(
                self._error(null_state, target_state), sample_weight
            )
            pooled_context = _pool_spatial_sequence(
                context_tokens.detach(),
                input_grid=spatial_shape,
                output_grid=self.state_grid,
            )
            target_change = target_state - pooled_context
            copy_current_error = self._weighted_mean(
                self._error(pooled_context, target_state),
                sample_weight,
            )
            losses = {
                "edit_to_full_state": edit_loss,
                "action_to_full_state": action_loss,
                "edit_action_full_state_agreement": agreement_loss,
                "full_state_total": total,
            }
            metrics: Dict[str, Tensor] = {
                "weight_sum": sample_weight.sum(),
                "valid_fraction": sample_weight.gt(0).float().mean(),
                "target_state_rms": target_state.float().square().mean().sqrt(),
                "target_state_std": target_state.float().std(unbiased=False),
                "target_change_rms": target_change.float().square().mean().sqrt(),
                "copy_current_error": copy_current_error,
                "action_improvement_over_copy": (
                    copy_current_error - action_loss.detach()
                ),
                "edit_state_rms": edit_state.float().square().mean().sqrt(),
                "action_state_rms": action_state.float().square().mean().sqrt(),
                "edit_action_abs_disagreement": self._weighted_mean(
                    (edit_state - action_state).abs(), sample_weight
                ),
                "shuffled_action_error": shuffled_error,
                "true_vs_shuffled_action_gap": shuffled_gap,
                "shuffled_action_valid_fraction": shuffled_valid,
                "null_action_error": null_error,
                "true_vs_null_action_gap": null_error - action_loss.detach(),
            }
            metrics.update(
                {f"loss/{name}": value.detach() for name, value in losses.items()}
            )
            if not all(bool(torch.isfinite(value).all().item()) for value in metrics.values()):
                raise RuntimeError("full-state diagnostics must remain finite.")

        return FullStateAlignmentOutput(
            edit_state=edit_state,
            action_state=action_state,
            target_state=target_state,
            total_loss=total,
            losses=losses,
            metrics=metrics,
        )
