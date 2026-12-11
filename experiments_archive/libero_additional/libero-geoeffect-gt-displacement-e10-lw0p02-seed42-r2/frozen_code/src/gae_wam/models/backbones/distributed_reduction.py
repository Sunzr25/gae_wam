"""Distributed reductions for sparse Target3D training objectives."""

from __future__ import annotations

from typing import Literal, NamedTuple, overload

import torch
import torch.distributed as dist


class GlobalWeightedMeanStats(NamedTuple):
    """Detached reduction statistics suitable for logging and auditing."""

    global_numerator: torch.Tensor
    global_weight: torch.Tensor


@overload
def ddp_global_weighted_mean(
    values: torch.Tensor,
    weights: torch.Tensor,
    *,
    enabled: bool,
    return_stats: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def ddp_global_weighted_mean(
    values: torch.Tensor,
    weights: torch.Tensor,
    *,
    enabled: bool,
    return_stats: Literal[True],
) -> tuple[torch.Tensor, GlobalWeightedMeanStats]: ...


def ddp_global_weighted_mean(
    values: torch.Tensor,
    weights: torch.Tensor,
    *,
    enabled: bool,
    return_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, GlobalWeightedMeanStats]:
    """Return a weighted mean with the correct DDP-averaged gradient."""

    if values.shape != weights.shape:
        raise ValueError("values and weights must have identical shapes.")

    if not enabled:


        local_weights = weights.detach().to(
            device=values.device, dtype=values.dtype
        )
        local_numerator = (values * local_weights).sum()
        local_weight = local_weights.sum().detach()
        mean = local_numerator / local_weight.clamp_min(1.0)
        if not return_stats:
            return mean
        return mean, GlobalWeightedMeanStats(
            global_numerator=local_numerator.detach(),
            global_weight=local_weight,
        )

    compute_values = (
        values
        if values.dtype in (torch.float32, torch.float64)
        else values.float()
    )
    safe_weights = torch.nan_to_num(
        weights.detach().to(device=values.device, dtype=compute_values.dtype),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).clamp_min(0.0)
    positive = safe_weights > 0


    local_sum = torch.where(
        positive,
        compute_values * safe_weights,
        torch.zeros_like(compute_values),
    ).sum()
    local_weight = safe_weights.sum().detach()

    distributed = (
        enabled
        and dist.is_available()
        and dist.is_initialized()
        and dist.get_world_size() > 1
    )
    if not distributed:
        mean = local_sum / local_weight.clamp_min(1.0)
        if not return_stats:
            return mean
        return mean, GlobalWeightedMeanStats(
            global_numerator=local_sum.detach(),
            global_weight=local_weight,
        )

    world_size = dist.get_world_size()
    stats = torch.stack((local_sum.detach(), local_weight))
    dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    global_sum, global_weight = stats.unbind()
    has_valid = (global_weight > 0).to(dtype=local_sum.dtype)
    inverse_weight = has_valid / global_weight.clamp_min(1.0)
    global_value = global_sum * inverse_weight
    local_gradient_scale = float(world_size) * inverse_weight

    mean = global_value + (
        local_sum - local_sum.detach()
    ) * local_gradient_scale
    if not return_stats:
        return mean
    return mean, GlobalWeightedMeanStats(
        global_numerator=global_sum,
        global_weight=global_weight,
    )


def ddp_global_masked_mean(
    values: torch.Tensor,
    mask: torch.Tensor,
    *,
    enabled: bool,
) -> torch.Tensor:
    """Return a masked mean with a true global DDP/ZeRO-1 gradient."""

    if values.ndim != 1 or mask.ndim != 1 or values.shape != mask.shape:
        raise ValueError("values and mask must be aligned 1D tensors.")

    return ddp_global_weighted_mean(
        values,
        mask.to(device=values.device, dtype=torch.float32),
        enabled=enabled,
    )
