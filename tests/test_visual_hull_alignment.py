import torch

from gae_wam.models.backbones.visual_hull_alignment import (
    MaskVisualHullTeacher,
    fixed_fourier_position_code,
    sample_view_features_at_grid,
)


def _calibration(batch=1, views=2, image_size=64):
    intrinsic = torch.tensor(
        [
            [60.0, 0.0, image_size / 2],
            [0.0, 60.0, image_size / 2],
            [0.0, 0.0, 1.0],
        ]
    ).view(1, 1, 3, 3).expand(batch, views, -1, -1).clone()
    extrinsic = (
        torch.eye(4).view(1, 1, 4, 4).expand(batch, views, -1, -1).clone()
    )
    for view in range(views):
        extrinsic[:, view, 0, 3] = -0.08 * view
    sizes = torch.full((batch, views, 2), image_size, dtype=torch.int64)
    return intrinsic, extrinsic, sizes


def test_visual_hull_teacher_returns_shared_projectable_points():
    intrinsics, extrinsics, sizes = _calibration()
    masks = torch.zeros(1, 2, 1, 64, 64)
    masks[:, :, :, 12:52, 12:52] = 1.0
    teacher = MaskVisualHullTeacher(
        num_points=4,
        ray_seeds=12,
        depth_candidates=24,
        depth_min=0.4,
        depth_max=1.5,
        min_points_per_row=2,
    )

    output = teacher(
        target_masks=masks,
        mask_validity=torch.ones(1, 2, dtype=torch.bool),
        mask_confidence=torch.full((1, 2), 0.9),
        intrinsics=intrinsics,
        world_to_camera=extrinsics,
        image_sizes=sizes,
        view_validity=torch.ones(1, 2, dtype=torch.bool),
    )

    assert output.xyz_world.shape == (1, 4, 3)
    assert output.projection_grid.shape == (1, 2, 4, 2)
    assert int(output.point_validity.sum()) >= 2
    assert bool(output.view_validity[:, :, output.point_validity[0]].all())
    assert torch.isfinite(output.xyz_world).all()
    assert torch.isfinite(output.point_confidence).all()
    assert float(output.metrics["row_valid_fraction"]) == 1.0


def test_visual_hull_all_invalid_is_finite_and_fail_closed():
    intrinsics, extrinsics, sizes = _calibration()
    teacher = MaskVisualHullTeacher(num_points=4, ray_seeds=4, depth_candidates=8)
    output = teacher(
        target_masks=torch.zeros(1, 2, 1, 32, 32),
        mask_validity=torch.zeros(1, 2, dtype=torch.bool),
        mask_confidence=torch.zeros(1, 2),
        intrinsics=intrinsics,
        world_to_camera=extrinsics,
        image_sizes=sizes,
        view_validity=torch.ones(1, 2, dtype=torch.bool),
    )

    assert not bool(output.point_validity.any())
    assert not bool(output.view_validity.any())
    torch.testing.assert_close(
        output.point_confidence, torch.zeros_like(output.point_confidence)
    )
    assert all(torch.isfinite(value) for value in output.metrics.values())


def test_fixed_fourier_code_is_view_independent_and_has_expected_dim():
    xyz = torch.tensor([[[0.1, -0.2, 0.8], [0.2, 0.1, 1.0]]])
    code = fixed_fourier_position_code(
        xyz,
        center=(0.0, 0.0, 1.0),
        scale=(1.0, 1.0, 1.0),
        num_frequencies=4,
    )
    assert code.shape == (1, 2, 27)
    assert torch.isfinite(code).all()
    torch.testing.assert_close(code, fixed_fourier_position_code(
        xyz,
        center=(0.0, 0.0, 1.0),
        scale=(1.0, 1.0, 1.0),
        num_frequencies=4,
    ))


def test_sample_view_features_preserves_gradient_to_each_view():
    features = torch.randn(1, 2, 4, 4, 6, requires_grad=True)
    grid = torch.tensor(
        [[[[0.0, 0.0], [-1.0, -1.0]], [[0.0, 0.0], [1.0, 1.0]]]]
    )
    sampled = sample_view_features_at_grid(features, grid)
    assert sampled.shape == (1, 2, 2, 6)
    sampled.sum().backward()
    assert features.grad is not None
    assert torch.isfinite(features.grad).all()
    assert bool((features.grad.abs().sum(dim=(2, 3, 4)) > 0).all())
