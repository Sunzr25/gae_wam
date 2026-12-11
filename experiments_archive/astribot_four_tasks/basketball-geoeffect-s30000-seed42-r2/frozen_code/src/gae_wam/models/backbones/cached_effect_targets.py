"""Adapter for the explicitly admitted Astribot V1 offline teacher cache."""
import torch

from .geometric_effect_alignment import GeometryEffectTargets


def cached_effect_targets(sample, *, batch_size, device):
    fields = {}
    for name in ("values", "weights", "validity"):
        value = sample["cached_effect_" + name].detach().to(device)
        if tuple(value.shape) != (batch_size, 12):
            raise ValueError(f"cached_effect_{name} must be [B,12]")
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"Nonfinite cached effect {name}")
        fields[name] = value
    if fields["validity"].dtype != torch.bool:
        raise TypeError("Cached validity must be boolean")
    values, weights, valid = fields["values"].float(), fields["weights"].float(), fields["validity"]
    if bool(((weights < 0) | (weights > 1)).any()):
        raise ValueError("Cached confidence must lie in [0,1]")
    return GeometryEffectTargets(
        values=values, weights=weights, validity=valid, two_d_dim=9,
        metrics={"cached_teacher": weights.new_tensor(1.),
                 "uncalibrated_fk_prior": weights.new_tensor(1.),
                 "three_d_enabled": weights.new_tensor(1.),
                 "three_d_pair_valid_fraction": valid[:, 9:].all(1).float().mean(),
                 "three_d_pair_mean_confidence": weights[:, 9:].mean(),
                 "overall_valid_fraction": valid.float().mean(),
                 "overall_weight_sum": weights.sum()})
