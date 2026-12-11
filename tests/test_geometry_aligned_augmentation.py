from __future__ import annotations

import torch
import torchvision.transforms.functional as transforms_F

from gae_wam.datasets.lerobot.target_geometry import (
    crop_resize_camera_intrinsics,
    rotate_camera_intrinsics,
)
from gae_wam.datasets.lerobot.transforms.image import VideoAugmentation


def _inputs():
    base = torch.linspace(0.0, 1.0, 10 * 12).reshape(1, 10, 12)
    frame = base.expand(3, 10, 12)
    frames = frame.unsqueeze(0).expand(2, -1, -1, -1).clone()
    frames = frames.unsqueeze(0)
    masks = torch.zeros(1, 2, 1, 10, 12)
    masks[:, :, :, 3:8, 5:10] = 1.0
    intrinsics = torch.tensor(
        [[80.0, 0.0, 6.0], [0.0, 90.0, 5.0], [0.0, 0.0, 1.0]]
    ).view(1, 1, 3, 3).expand(1, 2, 3, 3).clone()
    sizes = torch.tensor([10, 12]).view(1, 1, 2).expand(1, 2, 2).clone()
    depth = torch.arange(5 * 6, dtype=torch.float32).reshape(1, 1, 5, 6)
    depth = depth.expand(1, 2, 5, 6).clone()
    return frames, masks, intrinsics, sizes, depth


def test_geometry_aligned_crop_updates_rgb_mask_depth_and_intrinsics():
    frames, masks, intrinsics, sizes, depth = _inputs()
    augmentation = VideoAugmentation(
        p=1.0,
        augment_types=(),
        random_resized_crop={"scale": [0.5, 1.0], "ratio": "preserve"},
        geometry_consistent_spatial=True,
    )
    crop = (2, 3, 6, 8)
    augmentation._sample_random_resized_crop = lambda _: crop

    output = augmentation.forward_geometry_aligned(
        frames,
        masks=masks,
        camera_intrinsics_cv=intrinsics,
        camera_image_size=sizes,
        pseudo_depth=depth,
    )

    expected_mask = transforms_F.resized_crop(
        masks[0],
        *crop,
        size=[10, 12],
        interpolation=transforms_F.InterpolationMode.NEAREST,
        antialias=False,
    )
    torch.testing.assert_close(output["masks"][0], expected_mask)
    expected_intrinsics = crop_resize_camera_intrinsics(
        intrinsics[0],
        crop_top=2,
        crop_left=3,
        crop_height=6,
        crop_width=8,
        output_height=10,
        output_width=12,
    )
    torch.testing.assert_close(output["camera_intrinsics_cv"][0], expected_intrinsics)
    assert output["frames"].shape == frames.shape
    assert output["pseudo_depth"].shape == depth.shape
    assert torch.isfinite(output["pseudo_depth"]).all()

    torch.testing.assert_close(output["frames"][:, 0], output["frames"][:, 1])
    torch.testing.assert_close(output["masks"][:, 0], output["masks"][:, 1])


def test_geometry_aligned_spatial_path_is_explicit():
    frames, masks, intrinsics, sizes, _ = _inputs()
    disabled = VideoAugmentation(
        p=1.0,
        random_resized_crop={"scale": [0.96, 1.0]},
    )
    try:
        disabled.forward_geometry_aligned(
            frames,
            masks=masks,
            camera_intrinsics_cv=intrinsics,
            camera_image_size=sizes,
        )
    except ValueError as error:
        assert "geometry_consistent_spatial=true" in str(error)
    else:
        raise AssertionError("The default-off spatial path must reject aligned labels")


def test_geometry_aligned_rotation_matches_mask_and_projection():
    height = width = 11
    frames = torch.zeros(1, 2, 3, height, width)
    masks = torch.zeros(1, 2, 1, height, width)
    masks[:, :, :, 5, 8] = 1.0
    frames[:, :, :, 5, 8] = 1.0
    intrinsics = torch.eye(3).view(1, 1, 3, 3).expand(1, 2, 3, 3).clone()
    intrinsics[..., 0, 0] = 1.0
    intrinsics[..., 1, 1] = 1.0
    sizes = torch.tensor([height, width]).view(1, 1, 2).expand(1, 2, 2)

    augmentation = VideoAugmentation(
        p=1.0,
        augment_types=(),
        rotate={"degrees": 8.0, "fill": "mean"},
        geometry_consistent_spatial=True,
    )
    augmentation._sample_rotate_angle = lambda _: 90.0
    output = augmentation.forward_geometry_aligned(
        frames,
        masks=masks,
        camera_intrinsics_cv=intrinsics,
        camera_image_size=sizes,
    )

    expected_mask = transforms_F.rotate(
        masks[0],
        angle=90.0,
        interpolation=transforms_F.InterpolationMode.NEAREST,
        fill=0.0,
    )
    torch.testing.assert_close(output["masks"][0], expected_mask)
    transformed = rotate_camera_intrinsics(
        intrinsics[0],
        angle_degrees=90.0,
        image_height=height,
        image_width=width,
    )
    torch.testing.assert_close(output["camera_intrinsics_cv"][0], transformed)

    point = torch.tensor([8.0, 5.0, 1.0])
    projected = transformed[0] @ point
    projected_xy = torch.round(projected[:2] / projected[2]).to(torch.int64)
    mask_yx = torch.nonzero(output["masks"][0, 0, 0] > 0.5)[0]
    torch.testing.assert_close(projected_xy, mask_yx.flip(0))
