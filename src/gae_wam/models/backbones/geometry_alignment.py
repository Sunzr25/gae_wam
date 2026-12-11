"""Training-only target-centric geometry representation alignment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .distributed_reduction import ddp_global_weighted_mean


Tensor = torch.Tensor


@dataclass
class AlignmentLossResult:
    """A scalar alignment objective and detached finite diagnostics."""

    loss: Tensor
    metrics: Dict[str, Tensor] = field(default_factory=dict)


@dataclass
class GeometryAlignmentOutput:
    """Output of :class:`TargetCentricGeometryAlignment` during training."""

    projected_features: Tensor
    total_loss: Tensor
    losses: Dict[str, Tensor] = field(default_factory=dict)
    metrics: Dict[str, Tensor] = field(default_factory=dict)


def _require_bvpd(name: str, tensor: Tensor) -> tuple[int, int, int, int]:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor.")
    if tensor.ndim != 4:
        raise ValueError(
            f"{name} must have shape [B,V,P,D], got {tuple(tensor.shape)}."
        )
    if not tensor.is_floating_point():
        raise TypeError(f"{name} must have a floating dtype, got {tensor.dtype}.")
    if any(size <= 0 for size in tensor.shape):
        raise ValueError(f"{name} dimensions must be positive.")
    return tuple(int(size) for size in tensor.shape)


def _require_finite(name: str, tensor: Tensor) -> None:


    if not bool(torch.isfinite(tensor.detach()).all().item()):
        raise ValueError(f"{name} must contain only finite values.")


def _require_same_layout(
    name: str,
    tensor: Tensor,
    expected: Sequence[int],
    *,
    device: torch.device,
) -> None:
    if tuple(tensor.shape) != tuple(expected):
        raise ValueError(
            f"{name} must have shape {tuple(expected)}, got {tuple(tensor.shape)}."
        )
    if tensor.device != device:
        raise ValueError(
            f"{name} must be on {device}, got {tensor.device}."
        )


def _unit_interval_weight(
    name: str,
    value: Optional[Tensor],
    leading_shape: Sequence[int],
    *,
    device: torch.device,
    default: float,
) -> Tensor:
    if value is None:
        return torch.full(
            tuple(leading_shape),
            default,
            device=device,
            dtype=torch.float32,
        )
    if value.ndim == len(leading_shape) + 1 and value.shape[-1] == 1:
        value = value.squeeze(-1)
    _require_same_layout(name, value, leading_shape, device=device)
    if not (value.is_floating_point() or value.dtype == torch.bool):
        raise TypeError(
            f"{name} must be floating point or bool, got {value.dtype}."
        )
    value_float = value.detach().float()
    _require_finite(name, value_float)
    if bool(((value_float < 0.0) | (value_float > 1.0)).any().item()):
        raise ValueError(f"{name} values must lie in [0,1].")
    return value_float


def _validity_weight(
    name: str,
    value: Optional[Tensor],
    leading_shape: Sequence[int],
    *,
    device: torch.device,
) -> Tensor:
    if value is None:
        return torch.ones(
            tuple(leading_shape), device=device, dtype=torch.float32
        )
    if value.ndim == len(leading_shape) + 1 and value.shape[-1] == 1:
        value = value.squeeze(-1)
    _require_same_layout(name, value, leading_shape, device=device)
    if value.dtype != torch.bool:
        raise TypeError(f"{name} must have dtype bool, got {value.dtype}.")
    return value.detach().float()


def _compose_weights(
    *,
    leading_shape: Sequence[int],
    device: torch.device,
    target_mask: Optional[Tensor],
    confidence: Optional[Tensor],
    validity: Optional[Tensor],
    prefix: str = "",
) -> Tensor:
    mask = _unit_interval_weight(
        f"{prefix}target_mask",
        target_mask,
        leading_shape,
        device=device,
        default=1.0,
    )
    confidence_weight = _unit_interval_weight(
        f"{prefix}confidence",
        confidence,
        leading_shape,
        device=device,
        default=1.0,
    )
    valid = _validity_weight(
        f"{prefix}validity",
        validity,
        leading_shape,
        device=device,
    )
    return mask * confidence_weight * valid


def _weighted_mean(
    value: Tensor,
    weight: Tensor,
    *,
    eps: float,
    global_reduction_enabled: bool = False,
) -> Tensor:


    if global_reduction_enabled:
        return ddp_global_weighted_mean(
            value.float(),
            weight.detach().float(),
            enabled=True,
        )
    numerator = (value * weight).sum()
    denominator = weight.sum().clamp_min(eps)
    return numerator / denominator


def _weight_metrics(weight: Tensor, *, eps: float) -> Dict[str, Tensor]:
    return {
        "weight_sum": weight.detach().sum(),
        "valid_fraction": (weight.detach() > 0.0).float().mean(),
        "mean_weight": weight.detach().mean(),
        "effective_points": (
            weight.detach().sum().square()
            / weight.detach().square().sum().clamp_min(eps)
        ),
    }


def _stable_rms(features: Tensor, *, eps: float) -> Tensor:
    """Compute per-point RMS without overflowing on large finite features."""

    features_float = features.float()
    maximum = features_float.abs().amax(dim=-1)
    divisor = maximum.clamp_min(eps)
    normalized = features_float / divisor[..., None]
    rms = divisor * normalized.square().mean(dim=-1).sqrt()
    return rms.clamp_min(eps)


def weighted_angular_alignment_loss(
    student_features: Tensor,
    teacher_features: Tensor,
    *,
    target_mask: Optional[Tensor] = None,
    confidence: Optional[Tensor] = None,
    validity: Optional[Tensor] = None,
    detach_teacher: bool = True,
    global_reduction_enabled: bool = False,
    eps: float = 1e-6,
) -> AlignmentLossResult:
    """Mask/confidence/validity-weighted cosine alignment."""

    if eps <= 0.0:
        raise ValueError("eps must be positive.")
    student_shape = _require_bvpd("student_features", student_features)
    teacher_shape = _require_bvpd("teacher_features", teacher_features)
    if teacher_shape != student_shape:
        raise ValueError(
            "student_features and teacher_features must have the same "
            f"[B,V,P,D] shape, got {student_shape} and {teacher_shape}."
        )
    if teacher_features.device != student_features.device:
        raise ValueError("student_features and teacher_features must share a device.")
    _require_finite("student_features", student_features)
    _require_finite("teacher_features", teacher_features)

    leading_shape = student_shape[:-1]
    weight = _compose_weights(
        leading_shape=leading_shape,
        device=student_features.device,
        target_mask=target_mask,
        confidence=confidence,
        validity=validity,
    )
    student_float = student_features.float()
    teacher_float = teacher_features.detach().float() if detach_teacher else teacher_features.float()
    student_unit = F.normalize(student_float, dim=-1, eps=eps)
    teacher_unit = F.normalize(teacher_float, dim=-1, eps=eps)
    cosine = (student_unit * teacher_unit).sum(dim=-1).clamp(-1.0, 1.0)
    point_loss = 1.0 - cosine
    loss = _weighted_mean(
        point_loss,
        weight,
        eps=eps,
        global_reduction_enabled=global_reduction_enabled,
    )

    metrics = _weight_metrics(weight, eps=eps)
    metrics.update(
        {
            "mean_cosine": _weighted_mean(
                cosine.detach(), weight.detach(), eps=eps
            ),
            "mean_angular_error": _weighted_mean(
                point_loss.detach(), weight.detach(), eps=eps
            ),
            "student_rms": _weighted_mean(
                _stable_rms(student_features.detach(), eps=eps),
                weight.detach(),
                eps=eps,
            ),
            "teacher_rms": _weighted_mean(
                _stable_rms(teacher_features.detach(), eps=eps),
                weight.detach(),
                eps=eps,
            ),
        }
    )
    return AlignmentLossResult(loss=loss, metrics=metrics)


def weighted_log_scale_alignment_loss(
    student_features: Tensor,
    teacher_features: Tensor,
    *,
    target_mask: Optional[Tensor] = None,
    confidence: Optional[Tensor] = None,
    validity: Optional[Tensor] = None,
    detach_teacher: bool = True,
    global_reduction_enabled: bool = False,
    huber_beta: float = 0.25,
    eps: float = 1e-6,
) -> AlignmentLossResult:
    """Robustly align feature scale without raw feature-space MSE."""

    if eps <= 0.0:
        raise ValueError("eps must be positive.")
    if huber_beta <= 0.0:
        raise ValueError("huber_beta must be positive.")
    student_shape = _require_bvpd("student_features", student_features)
    teacher_shape = _require_bvpd("teacher_features", teacher_features)
    if teacher_shape != student_shape:
        raise ValueError(
            "student_features and teacher_features must have the same "
            f"[B,V,P,D] shape, got {student_shape} and {teacher_shape}."
        )
    if teacher_features.device != student_features.device:
        raise ValueError("student_features and teacher_features must share a device.")
    _require_finite("student_features", student_features)
    _require_finite("teacher_features", teacher_features)

    weight = _compose_weights(
        leading_shape=student_shape[:-1],
        device=student_features.device,
        target_mask=target_mask,
        confidence=confidence,
        validity=validity,
    )
    student_rms = _stable_rms(student_features, eps=eps)
    teacher_source = teacher_features.detach() if detach_teacher else teacher_features
    teacher_rms = _stable_rms(teacher_source, eps=eps)
    log_ratio = student_rms.log() - teacher_rms.log()
    point_loss = F.smooth_l1_loss(
        log_ratio,
        torch.zeros_like(log_ratio),
        beta=huber_beta,
        reduction="none",
    )
    loss = _weighted_mean(
        point_loss,
        weight,
        eps=eps,
        global_reduction_enabled=global_reduction_enabled,
    )

    metrics = _weight_metrics(weight, eps=eps)
    metrics.update(
        {
            "mean_abs_log_scale_error": _weighted_mean(
                log_ratio.detach().abs(), weight.detach(), eps=eps
            ),
            "mean_scale_ratio": _weighted_mean(
                log_ratio.detach().clamp(-20.0, 20.0).exp(),
                weight.detach(),
                eps=eps,
            ),
        }
    )
    return AlignmentLossResult(loss=loss, metrics=metrics)


def cross_view_correspondence_loss(
    source_features: Tensor,
    corresponding_features: Tensor,
    *,
    source_target_mask: Optional[Tensor] = None,
    corresponding_target_mask: Optional[Tensor] = None,
    source_confidence: Optional[Tensor] = None,
    corresponding_confidence: Optional[Tensor] = None,
    source_validity: Optional[Tensor] = None,
    corresponding_validity: Optional[Tensor] = None,
    correspondence_validity: Optional[Tensor] = None,
    symmetric_stop_gradient: bool = True,
    global_reduction_enabled: bool = False,
    eps: float = 1e-6,
) -> AlignmentLossResult:
    """Align already sampled cross-view feature correspondences."""

    if eps <= 0.0:
        raise ValueError("eps must be positive.")
    source_shape = _require_bvpd("source_features", source_features)
    corresponding_shape = _require_bvpd(
        "corresponding_features", corresponding_features
    )
    if source_shape != corresponding_shape:
        raise ValueError(
            "source_features and corresponding_features must have the same "
            f"[B,V,P,D] shape, got {source_shape} and {corresponding_shape}."
        )
    if source_features.device != corresponding_features.device:
        raise ValueError("correspondence features must share a device.")
    _require_finite("source_features", source_features)
    _require_finite("corresponding_features", corresponding_features)

    leading_shape = source_shape[:-1]
    source_weight = _compose_weights(
        leading_shape=leading_shape,
        device=source_features.device,
        target_mask=source_target_mask,
        confidence=source_confidence,
        validity=source_validity,
        prefix="source_",
    )
    corresponding_weight = _compose_weights(
        leading_shape=leading_shape,
        device=source_features.device,
        target_mask=corresponding_target_mask,
        confidence=corresponding_confidence,
        validity=corresponding_validity,
        prefix="corresponding_",
    )
    pair_validity = _validity_weight(
        "correspondence_validity",
        correspondence_validity,
        leading_shape,
        device=source_features.device,
    )


    pair_weight = (source_weight * corresponding_weight).sqrt() * pair_validity

    source_float = source_features.float()
    corresponding_float = corresponding_features.float()
    if symmetric_stop_gradient:
        source_unit = F.normalize(source_float, dim=-1, eps=eps)
        corresponding_unit = F.normalize(
            corresponding_float.detach(), dim=-1, eps=eps
        )
        reverse_source_unit = F.normalize(
            corresponding_float, dim=-1, eps=eps
        )
        reverse_target_unit = F.normalize(
            source_float.detach(), dim=-1, eps=eps
        )
        forward_cosine = (source_unit * corresponding_unit).sum(dim=-1)
        reverse_cosine = (reverse_source_unit * reverse_target_unit).sum(dim=-1)
        point_loss = 0.5 * (
            1.0 - forward_cosine.clamp(-1.0, 1.0)
            + 1.0
            - reverse_cosine.clamp(-1.0, 1.0)
        )
        metric_cosine = 0.5 * (forward_cosine + reverse_cosine)
    else:
        source_unit = F.normalize(source_float, dim=-1, eps=eps)
        corresponding_unit = F.normalize(
            corresponding_float, dim=-1, eps=eps
        )
        metric_cosine = (source_unit * corresponding_unit).sum(dim=-1)
        point_loss = 1.0 - metric_cosine.clamp(-1.0, 1.0)

    loss = _weighted_mean(
        point_loss,
        pair_weight,
        eps=eps,
        global_reduction_enabled=global_reduction_enabled,
    )
    metrics = _weight_metrics(pair_weight, eps=eps)
    metrics.update(
        {
            "mean_cosine": _weighted_mean(
                metric_cosine.detach().clamp(-1.0, 1.0),
                pair_weight.detach(),
                eps=eps,
            ),
            "mean_angular_error": _weighted_mean(
                point_loss.detach(), pair_weight.detach(), eps=eps
            ),
        }
    )
    return AlignmentLossResult(loss=loss, metrics=metrics)


class GeometryAlignmentProjector(nn.Module):
    """Small MLP mapping a backbone hidden state to teacher feature space."""

    def __init__(
        self,
        *,
        input_dim: int,
        output_dim: int,
        hidden_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or output_dim <= 0:
            raise ValueError("input_dim and output_dim must be positive.")
        if hidden_dim is None:
            hidden_dim = min(max(output_dim, 64), 512)
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.hidden_dim = int(hidden_dim)
        self.input_norm = nn.LayerNorm(self.input_dim)
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.output_dim),
        )

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(self, features: Tensor) -> Tensor:
        shape = _require_bvpd("features", features)
        if shape[-1] != self.input_dim:
            raise ValueError(
                f"features last dimension must be {self.input_dim}, "
                f"got {shape[-1]}."
            )
        _require_finite("features", features)
        projected = self.net(self.input_norm(features))
        _require_finite("projected_features", projected)
        return projected


class TargetCentricGeometryAlignment(nn.Module):
    """Compose teacher and optional cross-view training objectives."""

    def __init__(
        self,
        *,
        student_dim: int,
        teacher_dim: int,
        projector_hidden_dim: Optional[int] = None,
        angular_weight: float = 1.0,
        scale_weight: float = 0.1,
        correspondence_weight: float = 0.0,
        scale_huber_beta: float = 0.25,
        global_reduction_enabled: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        for name, value in (
            ("angular_weight", angular_weight),
            ("scale_weight", scale_weight),
            ("correspondence_weight", correspondence_weight),
        ):
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative.")
        if scale_huber_beta <= 0.0:
            raise ValueError("scale_huber_beta must be positive.")
        if eps <= 0.0:
            raise ValueError("eps must be positive.")
        self.projector = GeometryAlignmentProjector(
            input_dim=student_dim,
            output_dim=teacher_dim,
            hidden_dim=projector_hidden_dim,
        )
        self.angular_weight = float(angular_weight)
        self.scale_weight = float(scale_weight)
        self.correspondence_weight = float(correspondence_weight)
        self.scale_huber_beta = float(scale_huber_beta)
        self.global_reduction_enabled = bool(global_reduction_enabled)
        self.eps = float(eps)

    @staticmethod
    def _prefix_metrics(
        output: Dict[str, Tensor], prefix: str, values: Dict[str, Tensor]
    ) -> None:
        output.update({f"{prefix}/{name}": value for name, value in values.items()})

    def forward(
        self,
        *,
        student_features: Tensor,
        teacher_features: Tensor,
        target_mask: Optional[Tensor] = None,
        confidence: Optional[Tensor] = None,
        validity: Optional[Tensor] = None,
        corresponding_student_features: Optional[Tensor] = None,
        corresponding_target_mask: Optional[Tensor] = None,
        corresponding_confidence: Optional[Tensor] = None,
        corresponding_validity: Optional[Tensor] = None,
        correspondence_validity: Optional[Tensor] = None,
    ) -> GeometryAlignmentOutput:
        projected = self.projector(student_features)
        teacher_shape = _require_bvpd("teacher_features", teacher_features)
        if teacher_shape != tuple(projected.shape):
            raise ValueError(
                "teacher_features must match projected [B,V,P,D], got "
                f"{teacher_shape} and {tuple(projected.shape)}."
            )

        angular = weighted_angular_alignment_loss(
            projected,
            teacher_features,
            target_mask=target_mask,
            confidence=confidence,
            validity=validity,
            detach_teacher=True,
            global_reduction_enabled=self.global_reduction_enabled,
            eps=self.eps,
        )
        scale = weighted_log_scale_alignment_loss(
            projected,
            teacher_features,
            target_mask=target_mask,
            confidence=confidence,
            validity=validity,
            detach_teacher=True,
            global_reduction_enabled=self.global_reduction_enabled,
            huber_beta=self.scale_huber_beta,
            eps=self.eps,
        )

        if corresponding_student_features is None:
            correspondence_loss = projected.sum() * 0.0
            zero = correspondence_loss.detach()
            correspondence_metrics = {
                "weight_sum": zero,
                "valid_fraction": zero,
                "mean_weight": zero,
                "effective_points": zero,
                "mean_cosine": zero,
                "mean_angular_error": zero,
            }
        else:
            corresponding_projected = self.projector(
                corresponding_student_features
            )
            correspondence = cross_view_correspondence_loss(
                projected,
                corresponding_projected,
                source_target_mask=target_mask,
                corresponding_target_mask=corresponding_target_mask,
                source_confidence=confidence,
                corresponding_confidence=corresponding_confidence,
                source_validity=validity,
                corresponding_validity=corresponding_validity,
                correspondence_validity=correspondence_validity,
                symmetric_stop_gradient=True,
                global_reduction_enabled=self.global_reduction_enabled,
                eps=self.eps,
            )
            correspondence_loss = correspondence.loss
            correspondence_metrics = correspondence.metrics

        total = (
            self.angular_weight * angular.loss
            + self.scale_weight * scale.loss
            + self.correspondence_weight * correspondence_loss
        )
        losses = {
            "geometry_angular": angular.loss,
            "geometry_scale": scale.loss,
            "cross_view_correspondence": correspondence_loss,
            "geometry_alignment_total": total,
        }
        metrics: Dict[str, Tensor] = {
            "projector_parameter_count": torch.tensor(
                float(self.projector.parameter_count),
                device=projected.device,
            ),
            "geometry_alignment_active": (
                angular.metrics["weight_sum"] > 0.0
            ).float(),
            "correspondence_active": (
                correspondence_metrics["weight_sum"] > 0.0
            ).float(),
        }
        self._prefix_metrics(metrics, "teacher_angular", angular.metrics)
        self._prefix_metrics(metrics, "teacher_scale", scale.metrics)
        self._prefix_metrics(
            metrics, "cross_view", correspondence_metrics
        )
        metrics.update(
            {f"loss/{name}": value.detach() for name, value in losses.items()}
        )
        if not all(bool(torch.isfinite(value).all().item()) for value in metrics.values()):
            raise RuntimeError("Geometry-alignment diagnostics must remain finite.")
        return GeometryAlignmentOutput(
            projected_features=projected,
            total_loss=total,
            losses=losses,
            metrics=metrics,
        )


__all__ = [
    "AlignmentLossResult",
    "GeometryAlignmentOutput",
    "GeometryAlignmentProjector",
    "TargetCentricGeometryAlignment",
    "cross_view_correspondence_loss",
    "weighted_angular_alignment_loss",
    "weighted_log_scale_alignment_loss",
]
