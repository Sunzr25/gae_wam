from types import SimpleNamespace

import torch
import torch.nn as nn

from gae_wam.models.backbones.geometric_effect_alignment import (
    GeometricEffectAlignment,
    TargetGeometryEffectTeacher,
)
from gae_wam.models.backbones.imagewam import ImageWAM


def _effect_only_imagewam():
    model = object.__new__(ImageWAM)
    nn.Module.__init__(model)
    model.device = torch.device("cpu")
    model.geometric_effect_enabled = True
    model.geometric_effect_supervision_mode = "geometry_teacher"
    model.geometric_effect_config = {
        "enabled": True,
        "min_views": 2,
        "loss_weight": 0.02,
        "loss_ramp_steps": 10,
        "min_training_sigma": 0.05,
        "max_training_sigma": 0.90,
        "noise_weight_mode": "uniform_in_band",
    }
    model.geometric_effect_teacher = TargetGeometryEffectTeacher(
        max_views=2,
        enable_3d=False,
    )
    model.geometric_effect_module = GeometricEffectAlignment(
        context_dim=4,
        edit_dim=4,
        action_dim=3,
        effect_dim=model.geometric_effect_teacher.effect_dim,
        hidden_dim=16,
    )
    model.train_video_scheduler = SimpleNamespace(num_train_timesteps=1000)
    model.train_action_scheduler = SimpleNamespace(num_train_timesteps=1000)
    model._training_step = 20
    return model


def _direct_alignment_only_imagewam():
    model = object.__new__(ImageWAM)
    nn.Module.__init__(model)
    model.device = torch.device("cpu")
    model.geometric_effect_enabled = True
    model.geometric_effect_supervision_mode = "direct_alignment"
    model.geometric_effect_config = {
        "enabled": True,
        "supervision_mode": "direct_alignment",
        "loss_weight": 0.02,
        "loss_ramp_steps": 10,
        "min_training_sigma": 0.05,
        "max_training_sigma": 0.90,
        "noise_weight_mode": "uniform_in_band",
    }
    model.geometric_effect_teacher = None
    model.geometric_effect_module = GeometricEffectAlignment(
        context_dim=4,
        edit_dim=4,
        action_dim=3,
        effect_dim=12,
        hidden_dim=16,
        edit_weight=0.0,
        action_weight=0.0,
        agreement_weight=0.5,
    )
    model.train_video_scheduler = SimpleNamespace(num_train_timesteps=1000)
    model.train_action_scheduler = SimpleNamespace(num_train_timesteps=1000)
    model._training_step = 20
    return model


def _effect_sample():
    batch, views, steps, height, width = 2, 2, 2, 16, 16
    masks = torch.zeros(batch, views, steps, 1, height, width)
    masks[:, :, 0, :, 4:8, 3:7] = 1.0
    masks[0, :, 1, :, 4:8, 5:9] = 1.0
    masks[1, :, 1, :, 6:10, 3:7] = 1.0
    intrinsics = torch.eye(3).view(1, 1, 1, 3, 3).expand(
        batch, views, steps, -1, -1
    ).clone()
    extrinsics = torch.eye(4).view(1, 1, 1, 4, 4).expand(
        batch, views, steps, -1, -1
    ).clone()
    return {
        "target_masks": masks,
        "target_mask_valid": torch.ones(
            batch, views, steps, dtype=torch.bool
        ),
        "target_mask_confidence": torch.full(
            (batch, views, steps), 0.9
        ),
        "camera_intrinsics_cv": intrinsics,
        "world_to_camera_cv": extrinsics,
        "view_valid": torch.ones(
            batch, views, steps, dtype=torch.bool
        ),
        "camera_image_size": torch.tensor([height, width]).view(
            1, 1, 1, 2
        ).expand(batch, views, steps, -1).clone(),
        "image_is_pad": torch.zeros(batch, steps, dtype=torch.bool),
    }


def _effect_sample_without_camera_calibration():
    sample = _effect_sample()
    for name in (
        "camera_intrinsics_cv",
        "world_to_camera_cv",
        "view_valid",
        "camera_image_size",
    ):
        sample.pop(name)
    return sample


def test_imagewam_effect_loss_uses_predicted_clean_edit_and_action():
    torch.manual_seed(5)
    model = _effect_only_imagewam()
    batch, tokens, horizon = 2, 6, 4
    pred_video = torch.randn(batch, tokens, 4, requires_grad=True)
    pred_action = torch.randn(batch, horizon, 3, requires_grad=True)
    inputs = {
        "ref_image_latents": torch.randn(batch, tokens, 4),
        "action_is_pad": torch.zeros(batch, horizon, dtype=torch.bool),
        "action_dim_is_pad": torch.zeros(batch, 3, dtype=torch.bool),
    }
    loss, metrics = model._geometric_effect_training_loss(
        pred_video=pred_video,
        pred_action=pred_action,
        noisy_latent=torch.randn(batch, tokens, 4),
        noisy_action=torch.randn(batch, horizon, 3),
        timestep_video=torch.full((batch,), 500.0),
        timestep_action=torch.full((batch,), 500.0),
        inputs=inputs,
        sample=_effect_sample_without_camera_calibration(),
    )

    assert loss.requires_grad and torch.isfinite(loss) and float(loss) > 0.0
    assert metrics["geometric_effect/loss_weight"] == 0.02
    assert metrics["geometric_effect/noise_band_valid_fraction"] == 1.0
    assert metrics["geometric_effect/teacher/three_d_enabled"] == 0.0
    loss.backward()
    assert pred_video.grad is not None
    assert pred_action.grad is not None
    assert float(pred_video.grad.abs().sum()) > 0.0
    assert float(pred_action.grad.abs().sum()) > 0.0


def test_imagewam_effect_loss_rejects_a_single_mask_snapshot():
    model = _effect_only_imagewam()
    sample = _effect_sample()
    sample["target_masks"] = sample["target_masks"][:, :, :1]
    try:
        model._geometric_effect_training_loss(
            pred_video=torch.randn(2, 6, 4),
            pred_action=torch.randn(2, 4, 3),
            noisy_latent=torch.randn(2, 6, 4),
            noisy_action=torch.randn(2, 4, 3),
            timestep_video=torch.full((2,), 500.0),
            timestep_action=torch.full((2,), 500.0),
            inputs={
                "ref_image_latents": torch.randn(2, 6, 4),
                "action_is_pad": torch.zeros(2, 4, dtype=torch.bool),
            },
            sample=sample,
        )
    except ValueError as error:
        assert "T>=2" in str(error)
    else:
        raise AssertionError("effect supervision must require two real times")


def test_imagewam_direct_alignment_needs_no_masks_geometry_or_teacher():
    torch.manual_seed(17)
    model = _direct_alignment_only_imagewam()
    batch, tokens, horizon = 2, 6, 4
    pred_video = torch.randn(batch, tokens, 4, requires_grad=True)
    pred_action = torch.randn(batch, horizon, 3, requires_grad=True)
    loss, metrics = model._geometric_effect_training_loss(
        pred_video=pred_video,
        pred_action=pred_action,
        noisy_latent=torch.randn(batch, tokens, 4),
        noisy_action=torch.randn(batch, horizon, 3),
        timestep_video=torch.full((batch,), 500.0),
        timestep_action=torch.full((batch,), 500.0),
        inputs={
            "ref_image_latents": torch.randn(batch, tokens, 4),
            "action_is_pad": torch.zeros(batch, horizon, dtype=torch.bool),
            "action_dim_is_pad": torch.zeros(batch, 3, dtype=torch.bool),
        },
        sample={"image_is_pad": torch.zeros(batch, 2, dtype=torch.bool)},
    )

    assert loss.requires_grad and torch.isfinite(loss) and float(loss) > 0.0
    assert metrics["geometric_effect/direct_alignment_active"] == 1.0
    assert metrics["geometric_effect/teacher_enabled"] == 0.0
    assert not any("teacher/" in name for name in metrics)
    loss.backward()
    assert pred_video.grad is not None
    assert pred_action.grad is not None
    assert float(pred_video.grad.abs().sum()) > 0.0
    assert float(pred_action.grad.abs().sum()) > 0.0
