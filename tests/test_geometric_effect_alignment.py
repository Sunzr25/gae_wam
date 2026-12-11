from types import SimpleNamespace

import torch
import torch.nn as nn

from gae_wam.models.backbones.geometric_effect_alignment import (
    ConditionalDifferenceEffectHead,
    GeometricEffectAlignment,
    GeometryEffectTargets,
    TargetGeometryEffectTeacher,
)


def _teacher_inputs(*, batch=1, views=2, height=16, width=16):
    current = torch.zeros(batch, views, 1, height, width)
    endpoint = torch.zeros_like(current)
    current[:, :, :, 4:8, 3:7] = 1.0
    endpoint[:, :, :, 4:8, 5:9] = 1.0
    intrinsics = torch.eye(3).view(1, 1, 3, 3).expand(
        batch, views, -1, -1
    ).clone()
    world_to_camera = torch.eye(4).view(1, 1, 4, 4).expand(
        batch, views, -1, -1
    ).clone()
    image_sizes = torch.tensor([height, width]).view(1, 1, 2).expand(
        batch, views, -1
    ).clone()
    valid = torch.ones(batch, views, dtype=torch.bool)
    confidence = torch.full((batch, views), 0.8)
    return {
        "current_masks": current,
        "endpoint_masks": endpoint,
        "current_mask_validity": valid.clone(),
        "endpoint_mask_validity": valid.clone(),
        "current_mask_confidence": confidence.clone(),
        "endpoint_mask_confidence": confidence.clone(),
        "current_intrinsics": intrinsics.clone(),
        "endpoint_intrinsics": intrinsics.clone(),
        "current_world_to_camera": world_to_camera.clone(),
        "endpoint_world_to_camera": world_to_camera.clone(),
        "current_image_sizes": image_sizes.clone(),
        "endpoint_image_sizes": image_sizes.clone(),
        "current_view_validity": valid.clone(),
        "endpoint_view_validity": valid.clone(),
    }


def test_effect_teacher_measures_2d_change_and_pads_camera_count():
    inputs = _teacher_inputs()
    teacher = TargetGeometryEffectTeacher(max_views=3, enable_3d=False)
    targets = teacher(**inputs)

    assert targets.values.shape == (1, 12)
    assert targets.weights.shape == (1, 12)
    assert targets.validity.dtype == torch.bool
    expected_du = torch.tensor(4.0 / 15.0)
    torch.testing.assert_close(targets.values[0, 0], expected_du)
    torch.testing.assert_close(targets.values[0, 3], expected_du)
    torch.testing.assert_close(targets.values[0, [1, 2, 4, 5]], torch.zeros(4))
    torch.testing.assert_close(targets.weights[0, :6], torch.full((6,), 0.8))
    torch.testing.assert_close(targets.weights[0, 6:], torch.zeros(6))
    assert bool(targets.validity[0, :6].all())
    assert not bool(targets.validity[0, 6:].any())


def test_effect_teacher_2d_needs_masks_but_not_camera_calibration():
    inputs = _teacher_inputs()
    for name in (
        "current_intrinsics",
        "endpoint_intrinsics",
        "current_world_to_camera",
        "endpoint_world_to_camera",
        "current_image_sizes",
        "endpoint_image_sizes",
        "current_view_validity",
        "endpoint_view_validity",
    ):
        inputs.pop(name)

    teacher = TargetGeometryEffectTeacher(max_views=3, enable_3d=False)
    targets = teacher(**inputs)

    assert bool(targets.validity[0, :6].all())
    assert not bool(targets.validity[0, 6:].any())
    assert float(targets.metrics["three_d_enabled"]) == 0.0


def test_effect_teacher_3d_still_requires_camera_calibration():
    inputs = _teacher_inputs()
    inputs.pop("current_intrinsics")
    teacher = TargetGeometryEffectTeacher(max_views=2, enable_3d=True)

    try:
        teacher(**inputs)
    except ValueError as error:
        assert "current_intrinsics" in str(error)
        assert "calibrated views" in str(error)
    else:
        raise AssertionError("3D effect supervision must require calibration")


class _FakeVisualHull(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, **kwargs):
        del kwargs
        offset = torch.tensor([0.02, 0.04, -0.01]) * self.calls
        self.calls += 1
        xyz = torch.tensor(
            [[[0.00, 0.00, 0.50], [0.10, 0.00, 0.50]]]
        ) + offset.view(1, 1, 3)
        return SimpleNamespace(
            xyz_world=xyz,
            point_validity=torch.ones(1, 2, dtype=torch.bool),
            point_confidence=torch.ones(1, 2),
            metrics={"row_valid_fraction": torch.tensor(1.0)},
        )


def test_effect_teacher_3d_is_relative_displacement_not_absolute_position():
    teacher = TargetGeometryEffectTeacher(
        max_views=2,
        enable_3d=True,
        xyz_scale=(0.20, 0.20, 0.20),
    )
    teacher.visual_hull_teacher = _FakeVisualHull()
    targets = teacher(**_teacher_inputs())

    torch.testing.assert_close(
        targets.values[0, targets.three_d_slice],
        torch.tensor([0.10, 0.20, -0.05]),
    )
    torch.testing.assert_close(
        targets.weights[0, targets.three_d_slice], torch.ones(3)
    )
    assert bool(targets.validity[0, targets.three_d_slice].all())


def test_effect_teacher_cycle_gate_rejects_3d_that_disagrees_with_2d_masks():
    teacher = TargetGeometryEffectTeacher(
        max_views=2,
        enable_3d=True,
        xyz_scale=(0.20, 0.20, 0.20),
        three_d_cycle_consistency_scale=0.01,
        three_d_cycle_min_confidence=0.50,
        three_d_cycle_min_views=2,
    )


    teacher.visual_hull_teacher = _FakeVisualHull()
    targets = teacher(**_teacher_inputs())

    assert bool(targets.validity[0, :6].all())
    assert not bool(targets.validity[0, targets.three_d_slice].any())
    torch.testing.assert_close(
        targets.weights[0, targets.three_d_slice], torch.zeros(3)
    )
    assert float(targets.metrics["three_d_cycle_enabled"]) == 1.0
    assert float(targets.metrics["three_d_cycle_retained_fraction"]) == 0.0


def test_effect_teacher_real_visual_hull_emits_finite_high_confidence_delta():
    batch, views, size = 1, 2, 64
    current = torch.zeros(batch, views, 1, size, size)
    endpoint = torch.zeros_like(current)
    current[:, :, :, 12:52, 12:52] = 1.0
    endpoint[:, :, :, 12:52, 14:54] = 1.0
    intrinsics = torch.tensor(
        [[60.0, 0.0, 32.0], [0.0, 60.0, 32.0], [0.0, 0.0, 1.0]]
    ).view(1, 1, 3, 3).expand(batch, views, -1, -1).clone()
    extrinsics = torch.eye(4).view(1, 1, 4, 4).expand(
        batch, views, -1, -1
    ).clone()
    extrinsics[:, 1, 0, 3] = -0.08
    inputs = {
        "current_masks": current,
        "endpoint_masks": endpoint,
        "current_mask_validity": torch.ones(batch, views, dtype=torch.bool),
        "endpoint_mask_validity": torch.ones(batch, views, dtype=torch.bool),
        "current_mask_confidence": torch.full((batch, views), 0.9),
        "endpoint_mask_confidence": torch.full((batch, views), 0.9),
        "current_intrinsics": intrinsics,
        "endpoint_intrinsics": intrinsics,
        "current_world_to_camera": extrinsics,
        "endpoint_world_to_camera": extrinsics,
        "current_image_sizes": torch.full(
            (batch, views, 2), size, dtype=torch.int64
        ),
        "endpoint_image_sizes": torch.full(
            (batch, views, 2), size, dtype=torch.int64
        ),
        "current_view_validity": torch.ones(batch, views, dtype=torch.bool),
        "endpoint_view_validity": torch.ones(batch, views, dtype=torch.bool),
    }
    teacher = TargetGeometryEffectTeacher(
        max_views=3,
        enable_3d=True,
        visual_hull_num_points=4,
        visual_hull_ray_seeds=12,
        visual_hull_depth_candidates=24,
        visual_hull_depth_min=0.4,
        visual_hull_depth_max=1.5,
        visual_hull_min_points_per_row=2,
    )
    targets = teacher(**inputs)
    delta = targets.values[0, targets.three_d_slice]
    assert bool(targets.validity[0, targets.three_d_slice].all())
    assert float(targets.weights[0, targets.three_d_slice].min()) >= 0.49
    assert torch.isfinite(delta).all()
    assert float(delta[0]) > 0.05


def test_conditional_difference_is_exactly_zero_for_null_condition():
    torch.manual_seed(0)
    head = ConditionalDifferenceEffectHead(
        context_dim=6,
        condition_dim=4,
        effect_dim=5,
        hidden_dim=12,
    )
    context = torch.randn(2, 3, 6)
    null_condition = torch.zeros(2, 4, 4)
    output = head(
        context_tokens=context,
        condition_tokens=null_condition,
    )
    torch.testing.assert_close(output, torch.zeros_like(output), atol=0, rtol=0)

    non_null = head(
        context_tokens=context,
        condition_tokens=torch.randn(2, 4, 4),
    )
    assert float(non_null.abs().sum()) > 0.0


def test_conditional_difference_preserves_condition_magnitude_information():
    torch.manual_seed(2)
    head = ConditionalDifferenceEffectHead(
        context_dim=6,
        condition_dim=4,
        effect_dim=5,
        hidden_dim=12,
    )
    context = torch.randn(2, 3, 6)
    condition = torch.randn(2, 4, 4)
    unit = head(context_tokens=context, condition_tokens=condition)
    scaled = head(context_tokens=context, condition_tokens=3.0 * condition)
    assert not torch.allclose(unit, scaled)


def _targets(batch=2, effect_dim=6):
    values = torch.stack(
        (
            torch.linspace(0.1, 0.6, effect_dim),
            torch.linspace(-0.6, -0.1, effect_dim),
        )
    )[:batch]
    weights = torch.ones_like(values)
    validity = torch.ones_like(values, dtype=torch.bool)
    return GeometryEffectTargets(
        values=values,
        weights=weights,
        validity=validity,
        two_d_dim=3,
    )


def test_effect_alignment_gradients_reach_edit_and_action_but_not_context():
    torch.manual_seed(3)
    module = GeometricEffectAlignment(
        context_dim=8,
        edit_dim=8,
        action_dim=7,
        effect_dim=6,
        hidden_dim=16,
        detach_context=True,
    )
    context = torch.randn(2, 5, 8, requires_grad=True)
    edit = torch.randn(2, 5, 8, requires_grad=True)
    action = torch.randn(2, 4, 7, requires_grad=True)
    output = module(
        context_tokens=context,
        edit_delta_tokens=edit,
        action_tokens=action,
        targets=_targets(),
    )
    output.total_loss.backward()

    assert context.grad is None
    assert edit.grad is not None and float(edit.grad.abs().sum()) > 0.0
    assert action.grad is not None and float(action.grad.abs().sum()) > 0.0
    assert torch.isfinite(output.total_loss)
    assert float(output.metrics["shuffled_action_active_fraction"]) == 1.0


def test_teacher_free_direct_alignment_uses_only_paired_head_agreement():
    torch.manual_seed(13)
    module = GeometricEffectAlignment(
        context_dim=8,
        edit_dim=8,
        action_dim=7,
        effect_dim=12,
        hidden_dim=16,
        edit_weight=0.0,
        action_weight=0.0,
        agreement_weight=0.5,
        detach_context=True,
    )
    context = torch.randn(2, 5, 8, requires_grad=True)
    edit = torch.randn(2, 5, 8, requires_grad=True)
    action = torch.randn(2, 4, 7, requires_grad=True)

    output = module.forward_direct_alignment(
        context_tokens=context,
        edit_delta_tokens=edit,
        action_tokens=action,
        sample_weight=torch.ones(2),
    )
    output.total_loss.backward()

    assert set(output.losses) == {
        "direct_edit_action_agreement",
        "geometric_effect_total",
    }
    assert float(output.metrics["teacher_enabled"]) == 0.0
    assert float(output.total_loss) > 0.0
    assert context.grad is None
    assert edit.grad is not None and float(edit.grad.abs().sum()) > 0.0
    assert action.grad is not None and float(action.grad.abs().sum()) > 0.0


def test_effect_alignment_empty_teacher_is_finite_differentiable_zero():
    module = GeometricEffectAlignment(
        context_dim=4,
        edit_dim=4,
        action_dim=3,
        effect_dim=6,
        hidden_dim=8,
    )
    context = torch.randn(1, 2, 4)
    edit = torch.randn(1, 2, 4, requires_grad=True)
    action = torch.randn(1, 3, 3, requires_grad=True)
    targets = GeometryEffectTargets(
        values=torch.zeros(1, 6),
        weights=torch.zeros(1, 6),
        validity=torch.zeros(1, 6, dtype=torch.bool),
        two_d_dim=3,
    )
    output = module(
        context_tokens=context,
        edit_delta_tokens=edit,
        action_tokens=action,
        targets=targets,
    )
    torch.testing.assert_close(output.total_loss, torch.tensor(0.0))
    output.total_loss.backward()
    assert edit.grad is not None and float(edit.grad.abs().sum()) == 0.0
    assert action.grad is not None and float(action.grad.abs().sum()) == 0.0
    assert all(torch.isfinite(value) for value in output.metrics.values())


def test_effect_teacher_rejects_silent_view_truncation():
    teacher = TargetGeometryEffectTeacher(max_views=1, enable_3d=False)
    try:
        teacher(**_teacher_inputs(views=2))
    except ValueError as error:
        assert "max_views" in str(error)
    else:
        raise AssertionError("teacher must reject more views than preregistered")
