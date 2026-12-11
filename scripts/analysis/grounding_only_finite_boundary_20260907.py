"""Isolated candidate boundary; NOT installed in production ImageWAM."""
import torch
from gae_wam.models.backbones.geometric_effect_alignment import (
    GeometricEffectAlignment, GeometryEffectTargets,
)


def finite_teacher_targets(targets):
    finite = torch.isfinite(targets.values.detach())
    return GeometryEffectTargets(
        values=torch.where(finite, targets.values.detach(), torch.zeros_like(targets.values)),
        weights=targets.weights,
        validity=targets.validity.detach() & finite,
        two_d_dim=targets.two_d_dim,
        metrics=targets.metrics,
    )


class FiniteTeacherAlignment(GeometricEffectAlignment):
    def forward(self, *, targets, **kwargs):
        return super().forward(targets=finite_teacher_targets(targets), **kwargs)
