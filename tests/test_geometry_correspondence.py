import torch

from gae_wam.models.backbones.geometry_correspondence import (
    epipolar_point_distances,
    fundamental_matrices_from_calibration,
    patch_center_pixels,
    select_masked_epipolar_correspondences,
)


def _two_camera_calibration(batch: int = 1):
    intrinsics = torch.tensor(
        [[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]]
    ).view(1, 1, 3, 3).expand(batch, 2, -1, -1).clone()
    world_to_camera = (
        torch.eye(4).view(1, 1, 4, 4).expand(batch, 2, -1, -1).clone()
    )

    world_to_camera[:, 1, 0, 3] = -1.0
    return intrinsics, world_to_camera


def test_fundamental_matrix_obeys_directed_epipolar_constraint():
    intrinsics, world_to_camera = _two_camera_calibration()
    fundamental = fundamental_matrices_from_calibration(
        intrinsics, world_to_camera
    )
    point_world = torch.tensor([0.0, 0.0, 5.0, 1.0])

    pixels = []
    for view in range(2):
        camera = world_to_camera[0, view] @ point_world
        pixel = intrinsics[0, view] @ camera[:3]
        pixels.append(pixel / pixel[2])
    residual_01 = pixels[1] @ fundamental[0, 0, 1] @ pixels[0]
    residual_10 = pixels[0] @ fundamental[0, 1, 0] @ pixels[1]

    torch.testing.assert_close(residual_01, torch.zeros_like(residual_01), atol=1e-5, rtol=0.0)
    torch.testing.assert_close(residual_10, torch.zeros_like(residual_10), atol=1e-5, rtol=0.0)
    torch.testing.assert_close(
        fundamental[0, 0, 0], torch.zeros_like(fundamental[0, 0, 0])
    )


def test_patch_centers_and_epipolar_distance_preserve_horizontal_rows():
    intrinsics, world_to_camera = _two_camera_calibration()
    centers = patch_center_pixels(
        torch.tensor([[[100, 100], [100, 100]]]),
        grid_height=2,
        grid_width=2,
    )
    fundamental = fundamental_matrices_from_calibration(
        intrinsics, world_to_camera
    )
    distance = epipolar_point_distances(fundamental, centers)

    assert centers.shape == (1, 2, 4, 3)

    assert float(distance[0, 0, 1, 0, 0]) < 1e-5
    assert float(distance[0, 0, 1, 0, 2]) > 40.0


def test_selection_uses_other_view_teacher_match_and_keeps_student_gradient():
    intrinsics, world_to_camera = _two_camera_calibration()
    teacher_single = torch.eye(4)
    teacher = torch.stack((teacher_single, teacher_single), dim=0).unsqueeze(0)
    student = torch.arange(1 * 2 * 4 * 3, dtype=torch.float32).reshape(
        1, 2, 4, 3
    ).requires_grad_()
    target_mask = torch.ones(1, 2, 4)
    confidence = torch.full((1, 2, 4), 0.81)

    output = select_masked_epipolar_correspondences(
        student,
        teacher,
        intrinsics=intrinsics,
        world_to_camera=world_to_camera,
        image_sizes=torch.tensor([[[100, 100], [100, 100]]]),
        target_mask=target_mask,
        confidence=confidence,
        view_validity=torch.ones(1, 2, dtype=torch.bool),
        grid_height=2,
        grid_width=2,
        epipolar_threshold_px=1.0,
        teacher_distance_threshold=0.1,
        require_mutual=True,
    )

    assert bool(output.correspondence_validity.all().item())
    expected = torch.stack((student[0, 1], student[0, 0]), dim=0).unsqueeze(0)
    torch.testing.assert_close(output.corresponding_student_features, expected)
    assert float(output.metrics["valid_fraction"]) == 1.0
    assert float(output.metrics["mutual_fraction_of_valid"]) == 1.0
    output.corresponding_student_features.sum().backward()
    assert student.grad is not None
    assert torch.isfinite(student.grad).all()


def test_selection_all_invalid_returns_finite_zero_confidence():
    intrinsics, world_to_camera = _two_camera_calibration()
    student = torch.randn(1, 2, 4, 3, requires_grad=True)
    teacher = torch.randn(1, 2, 4, 5)
    output = select_masked_epipolar_correspondences(
        student,
        teacher,
        intrinsics=intrinsics,
        world_to_camera=world_to_camera,
        image_sizes=torch.tensor([[[100, 100], [100, 100]]]),
        target_mask=torch.zeros(1, 2, 4),
        grid_height=2,
        grid_width=2,
    )

    assert not bool(output.correspondence_validity.any().item())
    torch.testing.assert_close(
        output.corresponding_confidence,
        torch.zeros_like(output.corresponding_confidence),
    )
    assert all(torch.isfinite(value) for value in output.metrics.values())
