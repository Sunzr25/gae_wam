import pytest
import torch

import gae_wam.models.backbones.geometry_alignment as geometry_alignment_module
from gae_wam.models.backbones.geometry_alignment import (
    GeometryAlignmentProjector,
    TargetCentricGeometryAlignment,
    cross_view_correspondence_loss,
    weighted_angular_alignment_loss,
    weighted_log_scale_alignment_loss,
)


def _features(*, batch=2, views=3, points=5, channels=8, seed=7):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(
        batch, views, points, channels, generator=generator
    )


def test_angular_alignment_is_target_weighted_and_teacher_is_detached():
    student = _features().requires_grad_()
    teacher = student.detach().clone().requires_grad_()
    teacher.data[:, :, -1] *= -1.0
    mask = torch.ones(2, 3, 5)
    mask[:, :, -1] = 0.0
    confidence = torch.full((2, 3, 5), 0.75)
    validity = torch.ones(2, 3, 5, dtype=torch.bool)

    result = weighted_angular_alignment_loss(
        student,
        teacher,
        target_mask=mask,
        confidence=confidence,
        validity=validity,
    )

    torch.testing.assert_close(result.loss, torch.zeros_like(result.loss))
    torch.testing.assert_close(
        result.metrics["mean_cosine"],
        torch.ones_like(result.metrics["mean_cosine"]),
    )
    result.loss.backward()
    assert student.grad is not None
    assert float(student.grad.abs().max()) < 1e-8
    assert teacher.grad is None


def test_angular_alignment_all_invalid_is_differentiable_exact_zero():
    student = _features(batch=1, views=2, points=4).requires_grad_()
    teacher = _features(batch=1, views=2, points=4, seed=8)
    result = weighted_angular_alignment_loss(
        student,
        teacher,
        target_mask=torch.ones(1, 2, 4),
        confidence=torch.ones(1, 2, 4),
        validity=torch.zeros(1, 2, 4, dtype=torch.bool),
    )

    assert result.loss.requires_grad
    torch.testing.assert_close(result.loss, torch.zeros_like(result.loss))
    torch.testing.assert_close(
        result.metrics["weight_sum"],
        torch.zeros_like(result.metrics["weight_sum"]),
    )
    assert all(torch.isfinite(value) for value in result.metrics.values())
    result.loss.backward()
    torch.testing.assert_close(student.grad, torch.zeros_like(student))


def test_sparse_alignment_can_use_true_global_weighted_reduction(monkeypatch):
    calls = []

    def fake_global_mean(values, weights, *, enabled):
        calls.append((values.shape, weights.detach().clone(), enabled))
        return (values * weights).sum() / weights.sum().clamp_min(1.0)

    monkeypatch.setattr(
        geometry_alignment_module,
        "ddp_global_weighted_mean",
        fake_global_mean,
    )
    student = _features(batch=1, views=2, points=3).requires_grad_()
    teacher = _features(batch=1, views=2, points=3, seed=22)
    result = weighted_angular_alignment_loss(
        student,
        teacher,
        validity=torch.ones(1, 2, 3, dtype=torch.bool),
        global_reduction_enabled=True,
    )

    assert len(calls) == 1
    assert calls[0][2] is True
    assert torch.isfinite(result.loss)
    result.loss.backward()
    assert student.grad is not None


def test_log_scale_separates_direction_from_feature_magnitude():
    teacher = _features(batch=1, views=2, points=4)
    student = (2.0 * teacher).requires_grad_()
    validity = torch.ones(1, 2, 4, dtype=torch.bool)

    angular = weighted_angular_alignment_loss(
        student, teacher, validity=validity
    )
    scale = weighted_log_scale_alignment_loss(
        student, teacher, validity=validity
    )

    torch.testing.assert_close(
        angular.loss, torch.zeros_like(angular.loss), atol=2e-7, rtol=0.0
    )
    assert float(scale.loss) > 0.0
    torch.testing.assert_close(
        scale.metrics["mean_abs_log_scale_error"],
        torch.tensor(2.0).log(),
    )
    scale.loss.backward()
    assert student.grad is not None
    assert torch.isfinite(student.grad).all()


def test_log_scale_is_finite_for_large_finite_features():
    teacher = torch.full((1, 2, 3, 4), 1e20)
    student = torch.full((1, 2, 3, 4), 2e20, requires_grad=True)
    result = weighted_log_scale_alignment_loss(student, teacher)
    assert torch.isfinite(result.loss)
    assert all(torch.isfinite(value) for value in result.metrics.values())
    result.loss.backward()
    assert torch.isfinite(student.grad).all()


def test_cross_view_correspondence_is_symmetric_and_filters_either_endpoint():
    source = _features(batch=1, views=2, points=4).requires_grad_()
    matched = source.detach().clone()
    matched[:, :, -1] *= -1.0
    matched.requires_grad_()
    source_mask = torch.ones(1, 2, 4)
    matched_mask = torch.ones(1, 2, 4)
    matched_mask[:, :, -1] = 0.0

    result = cross_view_correspondence_loss(
        source,
        matched,
        source_target_mask=source_mask,
        corresponding_target_mask=matched_mask,
        source_confidence=torch.full((1, 2, 4), 0.8),
        corresponding_confidence=torch.full((1, 2, 4), 0.8),
        source_validity=torch.ones(1, 2, 4, dtype=torch.bool),
        corresponding_validity=torch.ones(1, 2, 4, dtype=torch.bool),
        correspondence_validity=torch.ones(1, 2, 4, dtype=torch.bool),
    )

    torch.testing.assert_close(result.loss, torch.zeros_like(result.loss))
    result.loss.backward()
    assert source.grad is not None
    assert matched.grad is not None
    assert float(source.grad.abs().max()) < 1e-8
    assert float(matched.grad.abs().max()) < 1e-8


def test_cross_view_all_invalid_is_differentiable_for_both_endpoints():
    source = _features(batch=1, views=2, points=3).requires_grad_()
    matched = _features(batch=1, views=2, points=3, seed=9).requires_grad_()
    result = cross_view_correspondence_loss(
        source,
        matched,
        correspondence_validity=torch.zeros(1, 2, 3, dtype=torch.bool),
    )
    torch.testing.assert_close(result.loss, torch.zeros_like(result.loss))
    result.loss.backward()
    torch.testing.assert_close(source.grad, torch.zeros_like(source))
    torch.testing.assert_close(matched.grad, torch.zeros_like(matched))


def test_projector_is_lightweight_and_preserves_bvpd_layout():
    projector = GeometryAlignmentProjector(
        input_dim=16, output_dim=12, hidden_dim=10
    )
    features = _features(channels=16)
    output = projector(features)
    assert output.shape == (2, 3, 5, 12)
    assert projector.parameter_count == sum(
        parameter.numel() for parameter in projector.parameters()
    )
    assert projector.parameter_count < 1_000


def test_composed_module_reports_losses_metrics_and_finite_gradients():
    torch.manual_seed(11)
    module = TargetCentricGeometryAlignment(
        student_dim=16,
        teacher_dim=12,
        projector_hidden_dim=10,
        angular_weight=1.0,
        scale_weight=0.2,
        correspondence_weight=0.1,
    )
    student = _features(channels=16).requires_grad_()
    corresponding = _features(channels=16, seed=12).requires_grad_()
    teacher = _features(channels=12, seed=13).requires_grad_()
    mask = torch.rand(2, 3, 5)
    confidence = torch.rand(2, 3, 5)
    validity = torch.rand(2, 3, 5) > 0.2

    output = module(
        student_features=student,
        teacher_features=teacher,
        target_mask=mask,
        confidence=confidence,
        validity=validity,
        corresponding_student_features=corresponding,
        corresponding_target_mask=mask,
        corresponding_confidence=confidence,
        corresponding_validity=validity,
        correspondence_validity=validity,
    )

    assert output.projected_features.shape == (2, 3, 5, 12)
    assert set(output.losses) == {
        "geometry_angular",
        "geometry_scale",
        "cross_view_correspondence",
        "geometry_alignment_total",
    }
    assert output.total_loss is output.losses["geometry_alignment_total"]
    assert all(torch.isfinite(loss) for loss in output.losses.values())
    assert all(torch.isfinite(metric) for metric in output.metrics.values())
    output.total_loss.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()
    assert corresponding.grad is not None
    assert teacher.grad is None
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in module.projector.parameters()
    )


def test_composed_module_all_invalid_has_zero_loss_and_zero_gradients():
    module = TargetCentricGeometryAlignment(
        student_dim=8,
        teacher_dim=8,
        correspondence_weight=0.1,
    )
    student = _features(batch=1, views=2, points=3).requires_grad_()
    corresponding = _features(
        batch=1, views=2, points=3, seed=9
    ).requires_grad_()
    teacher = _features(batch=1, views=2, points=3, seed=10)
    invalid = torch.zeros(1, 2, 3, dtype=torch.bool)
    output = module(
        student_features=student,
        teacher_features=teacher,
        validity=invalid,
        corresponding_student_features=corresponding,
        corresponding_validity=invalid,
        correspondence_validity=invalid,
    )

    torch.testing.assert_close(
        output.total_loss, torch.zeros_like(output.total_loss)
    )
    assert float(output.metrics["geometry_alignment_active"]) == 0.0
    assert float(output.metrics["correspondence_active"]) == 0.0
    output.total_loss.backward()
    torch.testing.assert_close(student.grad, torch.zeros_like(student))
    torch.testing.assert_close(corresponding.grad, torch.zeros_like(corresponding))


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        ("student_rank", ValueError),
        ("teacher_shape", ValueError),
        ("nan_teacher", ValueError),
        ("bad_confidence", ValueError),
        ("numeric_validity", TypeError),
    ],
)
def test_alignment_rejects_malformed_or_nonfinite_inputs(mutation, error):
    student = _features(batch=1, views=2, points=3)
    teacher = _features(batch=1, views=2, points=3, seed=8)
    confidence = torch.ones(1, 2, 3)
    validity = torch.ones(1, 2, 3, dtype=torch.bool)
    if mutation == "student_rank":
        student = student[:, 0]
    elif mutation == "teacher_shape":
        teacher = teacher[:, :, :-1]
    elif mutation == "nan_teacher":
        teacher[0, 0, 0, 0] = float("nan")
    elif mutation == "bad_confidence":
        confidence[0, 0, 0] = 1.1
    elif mutation == "numeric_validity":
        validity = validity.float()

    with pytest.raises(error):
        weighted_angular_alignment_loss(
            student,
            teacher,
            confidence=confidence,
            validity=validity,
        )
