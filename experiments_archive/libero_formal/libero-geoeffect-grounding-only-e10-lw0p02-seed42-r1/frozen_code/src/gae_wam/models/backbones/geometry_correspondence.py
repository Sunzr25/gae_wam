"""Calibrated, training-only cross-view correspondence helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import torch
import torch.nn.functional as F


Tensor = torch.Tensor


@dataclass
class EpipolarCorrespondenceOutput:
    """One detached-teacher match for every source view/patch slot."""

    corresponding_student_features: Tensor
    corresponding_teacher_features: Tensor
    corresponding_target_mask: Tensor
    corresponding_confidence: Tensor
    correspondence_validity: Tensor
    destination_indices: Tensor
    metrics: Dict[str, Tensor] = field(default_factory=dict)


def _validate_camera_inputs(
    intrinsics: Tensor,
    world_to_camera: Tensor,
) -> tuple[int, int]:
    if intrinsics.ndim != 4 or intrinsics.shape[-2:] != (3, 3):
        raise ValueError(
            "intrinsics must have shape [B,V,3,3], got "
            f"{tuple(intrinsics.shape)}."
        )
    if world_to_camera.ndim != 4 or world_to_camera.shape[-2:] != (4, 4):
        raise ValueError(
            "world_to_camera must have shape [B,V,4,4], got "
            f"{tuple(world_to_camera.shape)}."
        )
    if intrinsics.shape[:2] != world_to_camera.shape[:2]:
        raise ValueError("intrinsics and world_to_camera batch/view axes must match.")
    if intrinsics.device != world_to_camera.device:
        raise ValueError("intrinsics and world_to_camera must share a device.")
    if not intrinsics.is_floating_point() or not world_to_camera.is_floating_point():
        raise TypeError("camera matrices must have floating dtypes.")
    if not bool(torch.isfinite(intrinsics).all().item()):
        raise ValueError("intrinsics must contain only finite values.")
    if not bool(torch.isfinite(world_to_camera).all().item()):
        raise ValueError("world_to_camera must contain only finite values.")
    batch, views = map(int, intrinsics.shape[:2])
    if batch <= 0 or views <= 1:
        raise ValueError("epipolar correspondences require B>0 and at least two views.")
    return batch, views


def _skew(vector: Tensor) -> Tensor:
    """Return the cross-product matrix for ``vector [...,3]``."""

    if vector.shape[-1] != 3:
        raise ValueError("vector must end in dimension 3.")
    x, y, z = vector.unbind(dim=-1)
    zero = torch.zeros_like(x)
    return torch.stack(
        (
            zero,
            -z,
            y,
            z,
            zero,
            -x,
            -y,
            x,
            zero,
        ),
        dim=-1,
    ).reshape(*vector.shape[:-1], 3, 3)


def fundamental_matrices_from_calibration(
    intrinsics: Tensor,
    world_to_camera: Tensor,
    *,
    eps: float = 1e-8,
) -> Tensor:
    """Build directed fundamental matrices ``F[:,src,dst]``."""

    if eps <= 0.0:
        raise ValueError("eps must be positive.")
    batch, views = _validate_camera_inputs(intrinsics, world_to_camera)
    k = intrinsics.float()
    transform = world_to_camera.float()
    rotation = transform[..., :3, :3]
    translation = transform[..., :3, 3]


    relative_rotation = torch.einsum(
        "bwij,bvkj->bvwik", rotation, rotation
    )
    rotated_source_translation = torch.einsum(
        "bvwij,bvj->bvwi", relative_rotation, translation
    )
    relative_translation = translation[:, None, :, :] - rotated_source_translation
    essential = torch.matmul(_skew(relative_translation), relative_rotation)

    k_inverse = torch.linalg.inv(k)
    k_destination_inverse_transpose = k_inverse.transpose(-1, -2)[:, None]
    k_source_inverse = k_inverse[:, :, None]
    fundamental = torch.matmul(
        torch.matmul(k_destination_inverse_transpose, essential),
        k_source_inverse,
    )
    scale = fundamental.square().sum(dim=(-2, -1), keepdim=True).sqrt()
    fundamental = fundamental / scale.clamp_min(eps)
    diagonal = torch.eye(views, device=fundamental.device, dtype=torch.bool)
    fundamental = fundamental.masked_fill(diagonal[None, :, :, None, None], 0.0)
    if fundamental.shape != (batch, views, views, 3, 3):
        raise RuntimeError("internal fundamental-matrix shape error.")
    return fundamental.to(dtype=intrinsics.dtype)


def patch_center_pixels(
    image_sizes: Tensor,
    *,
    grid_height: int,
    grid_width: int,
) -> Tensor:
    """Return homogeneous patch centers as ``[B,V,H*W,3]`` pixels."""

    if image_sizes.ndim != 3 or image_sizes.shape[-1] != 2:
        raise ValueError(
            "image_sizes must be [B,V,2] in (height,width) order, got "
            f"{tuple(image_sizes.shape)}."
        )
    if grid_height <= 0 or grid_width <= 0:
        raise ValueError("grid_height and grid_width must be positive.")
    sizes = image_sizes.float()
    if not bool(torch.isfinite(sizes).all().item()) or bool((sizes <= 0).any().item()):
        raise ValueError("image_sizes must be finite and positive.")
    rows = torch.arange(grid_height, device=sizes.device, dtype=torch.float32)
    cols = torch.arange(grid_width, device=sizes.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(rows, cols, indexing="ij")
    normalized_x = (xx.reshape(-1) + 0.5) / float(grid_width)
    normalized_y = (yy.reshape(-1) + 0.5) / float(grid_height)
    width = sizes[..., 1:2]
    height = sizes[..., 0:1]
    x = width * normalized_x
    y = height * normalized_y
    return torch.stack((x, y, torch.ones_like(x)), dim=-1)


def epipolar_point_distances(
    fundamental: Tensor,
    patch_centers: Tensor,
    *,
    eps: float = 1e-8,
) -> Tensor:
    """Point-to-epipolar-line distances ``[B,Vsrc,Vdst,Psrc,Pdst]``."""

    if eps <= 0.0:
        raise ValueError("eps must be positive.")
    if fundamental.ndim != 5 or fundamental.shape[-2:] != (3, 3):
        raise ValueError("fundamental must be [B,V,V,3,3].")
    if patch_centers.ndim != 4 or patch_centers.shape[-1] != 3:
        raise ValueError("patch_centers must be [B,V,P,3].")
    batch, views, points = map(int, patch_centers.shape[:3])
    if fundamental.shape[:3] != (batch, views, views):
        raise ValueError("fundamental and patch_centers batch/view axes must match.")
    source = patch_centers.float()

    line = torch.einsum("bvwik,bvpk->bvwpi", fundamental.float(), source)
    destination = source[:, None, :, None, :, :]
    numerator = torch.abs((line[..., None, :] * destination).sum(dim=-1))
    denominator = line[..., :2].square().sum(dim=-1).sqrt()[..., None]
    distance = numerator / denominator.clamp_min(eps)
    return torch.nan_to_num(distance, nan=float("inf"), posinf=float("inf"))


def select_masked_epipolar_correspondences(
    student_features: Tensor,
    teacher_features: Tensor,
    *,
    intrinsics: Tensor,
    world_to_camera: Tensor,
    image_sizes: Tensor,
    target_mask: Tensor,
    confidence: Tensor | None = None,
    view_validity: Tensor | None = None,
    grid_height: int,
    grid_width: int,
    epipolar_threshold_px: float = 24.0,
    teacher_distance_threshold: float = 1.25,
    epipolar_score_weight: float = 0.10,
    confidence_temperature: float = 0.25,
    require_mutual: bool = False,
    mask_threshold: float = 0.05,
    eps: float = 1e-8,
) -> EpipolarCorrespondenceOutput:
    """Select mask-restricted matches using geometry and a detached teacher."""

    if student_features.ndim != 4 or teacher_features.ndim != 4:
        raise ValueError("student_features and teacher_features must be [B,V,P,D].")
    if student_features.shape[:3] != teacher_features.shape[:3]:
        raise ValueError("student and teacher [B,V,P] axes must match.")
    batch, views, points = map(int, student_features.shape[:3])
    if points != int(grid_height) * int(grid_width):
        raise ValueError(
            f"P={points} does not match grid {grid_height}x{grid_width}."
        )
    if target_mask.shape != (batch, views, points):
        raise ValueError("target_mask must be [B,V,P].")
    if confidence is None:
        confidence = torch.ones_like(target_mask, dtype=torch.float32)
    if confidence.shape != (batch, views, points):
        raise ValueError("confidence must be [B,V,P].")
    if view_validity is None:
        view_validity = torch.ones(
            batch, views, device=student_features.device, dtype=torch.bool
        )
    if view_validity.shape != (batch, views) or view_validity.dtype != torch.bool:
        raise ValueError("view_validity must be bool [B,V].")
    if image_sizes.shape != (batch, views, 2):
        raise ValueError("image_sizes must be [B,V,2].")
    if any(
        tensor.device != student_features.device
        for tensor in (
            teacher_features,
            intrinsics,
            world_to_camera,
            image_sizes,
            target_mask,
            confidence,
            view_validity,
        )
    ):
        raise ValueError("all correspondence inputs must share a device.")
    for name, value in (
        ("student_features", student_features),
        ("teacher_features", teacher_features),
        ("target_mask", target_mask),
        ("confidence", confidence),
    ):
        if not bool(torch.isfinite(value.detach().float()).all().item()):
            raise ValueError(f"{name} must contain only finite values.")
    for name, value in (
        ("epipolar_threshold_px", epipolar_threshold_px),
        ("teacher_distance_threshold", teacher_distance_threshold),
        ("confidence_temperature", confidence_temperature),
        ("eps", eps),
    ):
        if float(value) <= 0.0:
            raise ValueError(f"{name} must be positive.")
    if epipolar_score_weight < 0.0:
        raise ValueError("epipolar_score_weight must be non-negative.")
    if not 0.0 <= mask_threshold <= 1.0:
        raise ValueError("mask_threshold must be in [0,1].")

    fundamental = fundamental_matrices_from_calibration(
        intrinsics, world_to_camera, eps=eps
    )
    centers = patch_center_pixels(
        image_sizes, grid_height=grid_height, grid_width=grid_width
    )
    epipolar_distance = epipolar_point_distances(
        fundamental, centers, eps=eps
    )

    teacher = F.normalize(teacher_features.detach().float(), dim=-1, eps=eps)
    cosine = torch.einsum("bvpd,bwqd->bvwpq", teacher, teacher)
    teacher_distance = (1.0 - cosine).clamp(0.0, 2.0)

    foreground = target_mask.detach().float() >= float(mask_threshold)
    source_valid = foreground[:, :, None, :, None]
    destination_valid = foreground[:, None, :, None, :]
    view_pair_valid = (
        view_validity[:, :, None, None, None]
        & view_validity[:, None, :, None, None]
    )
    off_diagonal = ~torch.eye(
        views, device=student_features.device, dtype=torch.bool
    )
    candidate = (
        source_valid
        & destination_valid
        & view_pair_valid
        & off_diagonal[None, :, :, None, None]
        & (epipolar_distance <= float(epipolar_threshold_px))
        & (teacher_distance <= float(teacher_distance_threshold))
    )
    score = teacher_distance + float(epipolar_score_weight) * (
        epipolar_distance / float(epipolar_threshold_px)
    )
    score = score.masked_fill(~candidate, float("inf"))
    flattened_score = score.permute(0, 1, 3, 2, 4).reshape(
        batch, views, points, views * points
    )
    best_score, destination_indices = flattened_score.min(dim=-1)
    valid = torch.isfinite(best_score)

    source_global = torch.arange(
        views * points, device=student_features.device
    ).reshape(1, views, points)
    mapping = destination_indices.reshape(batch, views * points)
    reverse_destination = mapping.gather(
        1, destination_indices.reshape(batch, views * points)
    ).reshape(batch, views, points)
    mutual = reverse_destination == source_global
    if require_mutual:
        valid = valid & mutual

    flat_student = student_features.reshape(
        batch, views * points, student_features.shape[-1]
    )
    flat_teacher = teacher_features.detach().reshape(
        batch, views * points, teacher_features.shape[-1]
    )
    flat_mask = target_mask.detach().float().reshape(batch, views * points)
    flat_confidence = confidence.detach().float().reshape(batch, views * points)
    safe_indices = destination_indices.clamp(0, views * points - 1)

    corresponding_student = flat_student.gather(
        1,
        safe_indices.reshape(batch, views * points, 1).expand(
            -1, -1, flat_student.shape[-1]
        ),
    ).reshape(batch, views, points, flat_student.shape[-1])
    corresponding_teacher = flat_teacher.gather(
        1,
        safe_indices.reshape(batch, views * points, 1).expand(
            -1, -1, flat_teacher.shape[-1]
        ),
    ).reshape(batch, views, points, flat_teacher.shape[-1])
    corresponding_mask = flat_mask.gather(
        1, safe_indices.reshape(batch, views * points)
    ).reshape(batch, views, points)
    destination_confidence = flat_confidence.gather(
        1, safe_indices.reshape(batch, views * points)
    ).reshape(batch, views, points)
    source_confidence = confidence.detach().float()
    match_confidence = (
        source_confidence.clamp(0.0, 1.0)
        * destination_confidence.clamp(0.0, 1.0)
    ).sqrt()
    photometric_confidence = torch.exp(
        -best_score.nan_to_num(posinf=1e6) / float(confidence_temperature)
    )
    match_confidence = torch.where(
        valid,
        match_confidence * photometric_confidence,
        torch.zeros_like(match_confidence),
    ).clamp(0.0, 1.0)

    valid_float = valid.float()
    candidate_count = candidate.sum(dim=(2, 4)).float()
    metrics = {
        "valid_fraction": valid_float.mean().detach(),
        "mutual_fraction_of_valid": (
            (mutual & valid).float().sum()
            / valid_float.sum().clamp_min(1.0)
        ).detach(),
        "mean_candidates_per_source": candidate_count.mean().detach(),
        "mean_match_confidence": (
            match_confidence.sum() / valid_float.sum().clamp_min(1.0)
        ).detach(),
        "mean_teacher_distance": (
            teacher_distance.permute(0, 1, 3, 2, 4)
            .reshape(batch, views, points, views * points)
            .gather(-1, safe_indices[..., None])
            .squeeze(-1)
            .masked_fill(~valid, 0.0)
            .sum()
            / valid_float.sum().clamp_min(1.0)
        ).detach(),
        "mean_epipolar_distance_px": (
            epipolar_distance.permute(0, 1, 3, 2, 4)
            .reshape(batch, views, points, views * points)
            .gather(-1, safe_indices[..., None])
            .squeeze(-1)
            .masked_fill(~valid, 0.0)
            .sum()
            / valid_float.sum().clamp_min(1.0)
        ).detach(),
    }
    return EpipolarCorrespondenceOutput(
        corresponding_student_features=corresponding_student,
        corresponding_teacher_features=corresponding_teacher,
        corresponding_target_mask=corresponding_mask,
        corresponding_confidence=match_confidence,
        correspondence_validity=valid,
        destination_indices=destination_indices,
        metrics=metrics,
    )
