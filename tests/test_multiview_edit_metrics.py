import pytest
import torch

from gae_wam.models.backbones.visual_hull_alignment import MaskVisualHullTeacher
from gae_wam.utils.multiview_edit_metrics import (
    calibrated_visual_hull_edit_metrics,
    split_mosaic_views,
)


def _inputs():
    size = 64
    intrinsics = torch.tensor(
        [[60.0, 0.0, 32.0], [0.0, 60.0, 32.0], [0.0, 0.0, 1.0]]
    ).view(1, 3, 3).expand(2, -1, -1).clone()
    extrinsics = torch.eye(4).view(1, 4, 4).expand(2, -1, -1).clone()
    extrinsics[1, 0, 3] = -0.08
    masks = torch.zeros(2, 1, size, size)
    masks[:, :, 10:54, 10:54] = 1.0
    left = torch.zeros(3, size, size)
    right = torch.full((3, size, size), 0.2)
    target = torch.cat((left, right), dim=-1)
    return {
        "target": target,
        "masks": masks,
        "intrinsics": intrinsics,
        "extrinsics": extrinsics,
        "sizes": torch.full((2, 2), size, dtype=torch.int64),
    }


def test_calibrated_metric_is_zero_for_identical_prediction_residuals():
    values = _inputs()
    teacher = MaskVisualHullTeacher(
        num_points=4,
        ray_seeds=12,
        depth_candidates=24,
        depth_min=0.4,
        depth_max=1.5,
        min_points_per_row=2,
    )
    metrics = calibrated_visual_hull_edit_metrics(
        values["target"].clone(),
        values["target"],
        target_masks=values["masks"],
        mask_validity=torch.ones(2, dtype=torch.bool),
        mask_confidence=torch.full((2,), 0.9),
        intrinsics=values["intrinsics"],
        world_to_camera=values["extrinsics"],
        image_sizes=values["sizes"],
        view_validity=torch.ones(2, dtype=torch.bool),
        layout="horizontal",
        predicted_mask=torch.ones(64, 128, dtype=torch.bool),
        teacher=teacher,
    )

    assert metrics["geometry_teacher_valid"] is True
    assert metrics["geometry_teacher_points"] >= 2
    assert metrics["cross_view_residual_disagreement_l1"] == pytest.approx(0.0)
    assert metrics["pred_minus_gt_cross_view_rgb_l1"] == pytest.approx(0.0)
    assert metrics["predicted_mask_probe_support"] == pytest.approx(1.0)
    assert metrics["predicted_mask_all_view_probe_support"] == pytest.approx(1.0)


def test_view_specific_prediction_error_increases_residual_disagreement():
    values = _inputs()
    prediction = values["target"].clone()
    prediction[:, :, 64:] += 0.3
    metrics = calibrated_visual_hull_edit_metrics(
        prediction,
        values["target"],
        target_masks=values["masks"],
        mask_validity=torch.ones(2, dtype=torch.bool),
        mask_confidence=torch.full((2,), 0.9),
        intrinsics=values["intrinsics"],
        world_to_camera=values["extrinsics"],
        image_sizes=values["sizes"],
        view_validity=torch.ones(2, dtype=torch.bool),
        layout="horizontal",
        teacher=MaskVisualHullTeacher(
            num_points=4,
            ray_seeds=12,
            depth_candidates=24,
            depth_min=0.4,
            depth_max=1.5,
            min_points_per_row=2,
        ),
    )
    assert metrics["cross_view_residual_disagreement_l1"] == pytest.approx(
        0.3, abs=1e-5
    )


def test_split_mosaic_supports_libero_and_robotwin_layouts():
    horizontal = torch.randn(3, 32, 64)
    views = split_mosaic_views(horizontal, num_views=2, layout="horizontal")
    assert [tuple(view.shape) for view in views] == [(3, 32, 32), (3, 32, 32)]

    robotwin = torch.randn(3, 48, 40)
    views = split_mosaic_views(robotwin, num_views=3, layout="robotwin")
    assert [tuple(view.shape) for view in views] == [
        (3, 32, 40),
        (3, 16, 20),
        (3, 16, 20),
    ]
