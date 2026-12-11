"""Offline-tested GT-label substitution; not enabled by existing training runs."""
from dataclasses import replace

import torch

from .geometric_effect_alignment import GeometryEffectTargets


@torch.no_grad()
def replace_with_gt_world_displacement(
    reconstructed: GeometryEffectTargets,
    *,
    current_position_world: torch.Tensor,
    endpoint_position_world: torch.Tensor,
    gt_pair_valid: torch.Tensor,
    xyz_scale: torch.Tensor,
) -> GeometryEffectTargets:
    """Use (p_GT(endpoint) - p_GT(current)) / parent.xyz_scale on parent support."""
    values = reconstructed.values
    if values.ndim != 2 or values.shape[1] != reconstructed.two_d_dim + 3:
        raise ValueError('Expected [B, two_d_dim + 3] parent targets')
    if reconstructed.weights.shape != values.shape or reconstructed.validity.shape != values.shape:
        raise ValueError('Parent target shapes differ')
    if reconstructed.validity.dtype != torch.bool:
        raise ValueError('Parent validity must be boolean')
    batch = values.shape[0]
    device = values.device
    current = torch.as_tensor(current_position_world, device=device).detach()
    endpoint = torch.as_tensor(endpoint_position_world, device=device).detach()
    valid = torch.as_tensor(gt_pair_valid, device=device)
    if current.shape != (batch, 3) or endpoint.shape != (batch, 3):
        raise ValueError('GT endpoints must both have shape [B,3]')
    if valid.shape != (batch,) or valid.dtype != torch.bool:
        raise ValueError('GT pair validity must be bool [B]')
    scale = torch.as_tensor(xyz_scale, device=device, dtype=torch.float64).detach()
    if scale.shape != (3,) or not torch.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError('Use the three positive finite scales from the parent teacher')
    support = reconstructed.validity[:, reconstructed.three_d_slice]
    required = support.any(dim=-1)
    finite = torch.isfinite(current).all(-1) & torch.isfinite(endpoint).all(-1)
    if (required & ~(valid & finite)).any():
        raise ValueError('GT missing/nonfinite on parent-valid 3D support; do not drop or relabel windows')

    safe = (valid & finite)[:, None]
    current = torch.where(safe, current.double(), 0.)
    endpoint = torch.where(safe, endpoint.double(), 0.)
    delta = ((endpoint - current) / scale).to(values.dtype)
    if (support & ~torch.isfinite(delta)).any():
        raise ValueError('GT displacement is not finite in the teacher dtype')
    substituted = values.detach().clone()
    substituted[:, reconstructed.three_d_slice] = torch.where(support, delta, 0.)
    return replace(
        reconstructed,
        values=substituted,
        weights=reconstructed.weights.detach().clone(),
        validity=reconstructed.validity.clone(),

        metrics=dict(reconstructed.metrics),
    )
