"""Non-invasive action plus edited-endpoint inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import torch


@dataclass(frozen=True)
class DiagnosticInferenceOutput:
    action: torch.Tensor
    predicted_endpoint: np.ndarray


def tensor_image_to_uint8(image: torch.Tensor) -> np.ndarray:
    """Convert one ImageWAM ``[-1, 1]`` CHW image to an RGB uint8 array."""

    value = image.detach().float().cpu()
    if value.ndim == 4 and value.shape[0] == 1:
        value = value[0]
    if value.ndim != 3 or value.shape[0] != 3:
        raise ValueError(f"Expected image [3,H,W], got {tuple(value.shape)}.")
    value = ((value.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
    return value.permute(1, 2, 0).contiguous().numpy()


def _clone_infer_value(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.clone()
    return value


def infer_action_and_endpoint(
    model: torch.nn.Module,
    action_kwargs: Mapping[str, Any],
) -> DiagnosticInferenceOutput:
    """Run the exact action path, then independently decode one endpoint."""

    if str(getattr(model, "stack", "")) != "flux2":
        raise ValueError("Future-action targeted replay currently requires stack='flux2'.")
    if not hasattr(model, "infer_video_flux2"):
        raise TypeError("Model does not expose infer_video_flux2.")

    copied = {key: _clone_infer_value(value) for key, value in action_kwargs.items()}
    with torch.no_grad():
        action_output = model.infer_action(**copied)
    action = action_output["action"].detach().float().cpu().clone()

    allowed_video_keys = {
        "prompt",
        "input_image",
        "input_mask",
        "proprio",
        "context",
        "context_mask",
        "num_inference_steps",
        "sigma_shift",
        "seed",
        "rand_device",
        "camera_intrinsics_cv",
        "world_to_camera_cv",
        "view_valid",
        "camera_image_size",
        "initial_target_mask",
    }
    video_kwargs = {
        key: _clone_infer_value(value)
        for key, value in action_kwargs.items()
        if key in allowed_video_keys
    }


    video_kwargs["action_condition"] = action.clone()
    with torch.no_grad():
        endpoint_output = model.infer_video_flux2(**video_kwargs)
    return DiagnosticInferenceOutput(
        action=action,
        predicted_endpoint=tensor_image_to_uint8(endpoint_output["image"]),
    )


def action_equivalence(
    original: torch.Tensor | np.ndarray,
    diagnostic: torch.Tensor | np.ndarray,
) -> dict[str, float]:
    """Return exact-contract error statistics for two action chunks."""

    original_array = np.asarray(
        original.detach().float().cpu().numpy() if torch.is_tensor(original) else original,
        dtype=np.float64,
    )
    diagnostic_array = np.asarray(
        diagnostic.detach().float().cpu().numpy()
        if torch.is_tensor(diagnostic)
        else diagnostic,
        dtype=np.float64,
    )
    if original_array.shape != diagnostic_array.shape:
        raise ValueError(
            "Action-equivalence shape mismatch: "
            f"{original_array.shape} != {diagnostic_array.shape}."
        )
    difference = np.abs(original_array - diagnostic_array)
    return {
        "max_abs_error": float(difference.max(initial=0.0)),
        "mean_abs_error": float(difference.mean()) if difference.size else 0.0,
    }
