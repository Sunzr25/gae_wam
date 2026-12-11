from types import SimpleNamespace

import torch
import torch.nn as nn

from gae_wam.models.backbones.geometry_alignment import (
    TargetCentricGeometryAlignment,
)
from gae_wam.models.backbones.imagewam import ImageWAM
from gae_wam.models.backbones.visual_hull_alignment import MaskVisualHullTeacher


def _geometry_sample():
    batch, views, steps, size = 1, 2, 2, 64
    masks = torch.zeros(batch, views, steps, 1, size, size)
    masks[:, :, :, :, 10:54, 10:54] = 1.0
    intrinsics = torch.tensor(
        [[60.0, 0.0, 32.0], [0.0, 60.0, 32.0], [0.0, 0.0, 1.0]]
    ).view(1, 1, 1, 3, 3).expand(batch, views, steps, -1, -1).clone()
    extrinsics = (
        torch.eye(4)
        .view(1, 1, 1, 4, 4)
        .expand(batch, views, steps, -1, -1)
        .clone()
    )
    extrinsics[:, 1, :, 0, 3] = -0.08
    return {
        "video": torch.randn(batch, 3, steps, size, 2 * size),
        "target_masks": masks,
        "target_mask_valid": torch.ones(batch, views, steps, dtype=torch.bool),
        "target_mask_confidence": torch.full((batch, views, steps), 0.9),
        "camera_intrinsics_cv": intrinsics,
        "world_to_camera_cv": extrinsics,
        "view_valid": torch.ones(batch, views, steps, dtype=torch.bool),
        "camera_image_size": torch.full(
            (batch, views, steps, 2), size, dtype=torch.int64
        ),
        "image_is_pad": torch.zeros(batch, steps, dtype=torch.bool),
    }


def _geometry_only_imagewam():
    model = object.__new__(ImageWAM)
    nn.Module.__init__(model)
    model.device = torch.device("cpu")
    model.geometry_alignment_enabled = True
    model.geometry_alignment_config = {
        "enabled": True,
        "view_layout": "horizontal",
        "view_feature_size": [4, 4],
        "fourier_frequencies": 4,
        "fourier_include_input": True,
        "fourier_center_camera0": [0.0, 0.0, 1.0],
        "fourier_scale_camera0": [1.0, 1.0, 1.0],
        "clean_weight_power": 1.0,
        "max_training_sigma": 0.9,
        "loss_weight": 0.02,
        "loss_ramp_steps": 10,
    }
    model.geometry_alignment_module = TargetCentricGeometryAlignment(
        student_dim=16,
        teacher_dim=27,
        projector_hidden_dim=12,
        angular_weight=1.0,
        scale_weight=0.05,
        correspondence_weight=0.25,
    )
    model.geometry_teacher_builder = MaskVisualHullTeacher(
        num_points=4,
        ray_seeds=12,
        depth_candidates=24,
        depth_min=0.4,
        depth_max=1.5,
        min_points_per_row=2,
    )
    model.train_video_scheduler = SimpleNamespace(num_train_timesteps=1000)
    model._training_step = 20
    return model


def test_training_only_geometry_loss_reaches_middle_hidden_and_projector():
    model = _geometry_only_imagewam()

    geometry_hidden = torch.randn(1, 64, 16, requires_grad=True)
    loss, metrics = model._geometry_alignment_training_loss(
        geometry_hidden=geometry_hidden,
        video_pre={"cond_len": 32, "target_len": 32},
        sample=_geometry_sample(),
        timestep_video=torch.tensor([100.0]),
    )

    assert loss.requires_grad and torch.isfinite(loss)
    assert float(loss) > 0.0
    assert metrics["geometry_teacher/row_valid_fraction"] == 1.0
    assert metrics["geometry_alignment/loss_weight"] == 0.02
    loss.backward()
    assert geometry_hidden.grad is not None
    assert torch.isfinite(geometry_hidden.grad).all()
    assert float(geometry_hidden.grad[:, 32:].abs().sum()) > 0.0
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.geometry_alignment_module.parameters()
    )


def test_geometry_loss_rejects_missing_calibration_instead_of_silent_bypass():
    model = _geometry_only_imagewam()
    sample = _geometry_sample()
    del sample["world_to_camera_cv"]
    hidden = torch.randn(1, 64, 16)
    try:
        model._geometry_alignment_training_loss(
            geometry_hidden=hidden,
            video_pre={"cond_len": 32, "target_len": 32},
            sample=sample,
            timestep_video=torch.tensor([100.0]),
        )
    except ValueError as error:
        assert "world_to_camera_cv" in str(error)
    else:
        raise AssertionError("missing calibration must fail closed")
