import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as transforms_F

from gae_wam.datasets.lerobot.target_geometry import (
    TargetGeometrySidecar,
    compose_dynamic_world_to_camera,
    compose_robotwin_t_layout,
    crop_resize_camera_intrinsics,
    filter_target_actor_segmentation,
    resize_camera_intrinsics,
    rotate_camera_intrinsics,
    write_target_geometry_sidecar,
)


def _camera_arrays(num_frames=5, num_cameras=3):
    intrinsics = np.broadcast_to(
        np.eye(3, dtype=np.float32), (num_frames, num_cameras, 3, 3)
    ).copy()
    intrinsics[..., 0, 0] = 100
    intrinsics[..., 1, 1] = 120
    intrinsics[..., 0, 2] = 40
    intrinsics[..., 1, 2] = 30
    extrinsics = np.broadcast_to(
        np.eye(4, dtype=np.float32), (num_frames, num_cameras, 4, 4)
    ).copy()
    extrinsics[:, :, 0, 3] = np.arange(num_frames)[:, None]
    valid = np.ones((num_frames, num_cameras), dtype=np.bool_)
    return intrinsics, extrinsics, valid


class TargetGeometrySidecarTest(unittest.TestCase):
    def _write(self, root: Path, *, with_depth=False):
        intrinsics, extrinsics, valid = _camera_arrays()
        valid[1, 2] = False
        kwargs = {}
        if with_depth:
            kwargs["pseudo_depth"] = np.ones((5, 3, 4, 6), dtype=np.float32)
            kwargs["pseudo_depth_valid"] = valid.copy()
        write_target_geometry_sidecar(
            root,
            intrinsics=intrinsics,
            world_to_camera=extrinsics,
            view_valid=valid,
            observation_offsets=[0, 2],
            image_sizes_hw=[[60, 80], [60, 80], [60, 80]],
            camera_names=["head", "left", "right"],
            episode_starts=np.asarray([0, 3]),
            episode_ends=np.asarray([3, 5]),
            **kwargs,
        )

    def test_schema_dtype_shape_views_and_resize(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write(Path(tmp), with_depth=True)
            reader = TargetGeometrySidecar(tmp)
            sample = reader.load(
                1,
                num_cameras=2,
                num_steps=2,
                target_sizes_hw=[[120, 160], [30, 40]],
            )
            self.assertEqual(tuple(sample.camera_intrinsics_cv.shape), (2, 2, 3, 3))
            self.assertEqual(sample.camera_intrinsics_cv.dtype, torch.float32)
            self.assertEqual(tuple(sample.world_to_camera_cv.shape), (2, 2, 4, 4))
            self.assertEqual(sample.view_valid.dtype, torch.bool)
            self.assertEqual(tuple(sample.pseudo_depth.shape), (2, 2, 4, 6))
            self.assertEqual(sample.pseudo_depth.dtype, torch.float16)
            self.assertEqual(
                sample.camera_image_size.tolist(),
                [[[120, 160], [120, 160]], [[30, 40], [30, 40]]],
            )
            self.assertEqual(float(sample.camera_intrinsics_cv[0, 0, 0, 0]), 200.0)
            self.assertEqual(float(sample.camera_intrinsics_cv[1, 0, 0, 0]), 50.0)

    def test_endpoint_clamps_to_episode_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write(Path(tmp))
            sample = TargetGeometrySidecar(tmp).load(2, num_cameras=3, num_steps=2)
            torch.testing.assert_close(
                sample.world_to_camera_cv[:, 0],
                sample.world_to_camera_cv[:, 1],
            )
            self.assertEqual(float(sample.world_to_camera_cv[0, 1, 0, 3]), 2.0)

    def test_invalid_view_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write(Path(tmp))
            sample = TargetGeometrySidecar(tmp).load(1, num_cameras=3, num_steps=2)
            self.assertFalse(bool(sample.view_valid[2, 0]))
            self.assertTrue(bool(sample.view_valid[:2].all()))

    def test_validator_rejects_wrong_dtype(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(root)
            np.save(root / "intrinsics.npy", np.load(root / "intrinsics.npy").astype(np.float64))
            with self.assertRaisesRegex(ValueError, "intrinsics must be float32"):
                TargetGeometrySidecar(root)

    def test_missing_sidecar_is_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "manifest"):
                TargetGeometrySidecar(Path(tmp) / "missing")


class CameraGeometryUtilityTest(unittest.TestCase):
    def test_resize_camera_intrinsics(self):
        intrinsics = torch.eye(3).view(1, 1, 3, 3).repeat(2, 3, 1, 1)
        intrinsics[..., 0, 0] = 100
        intrinsics[..., 1, 1] = 200
        scaled = resize_camera_intrinsics(
            intrinsics,
            [[100, 200], [100, 200]],
            [[50, 400], [200, 100]],
        )
        self.assertEqual(float(scaled[0, 0, 0, 0]), 200.0)
        self.assertEqual(float(scaled[0, 0, 1, 1]), 100.0)
        self.assertEqual(float(scaled[1, 0, 0, 0]), 50.0)
        self.assertEqual(float(scaled[1, 0, 1, 1]), 400.0)

    def test_crop_resize_camera_intrinsics_preserves_pixel_transform(self):
        intrinsics = torch.tensor(
            [[100.0, 0.0, 60.0], [0.0, 120.0, 40.0], [0.0, 0.0, 1.0]]
        )
        transformed = crop_resize_camera_intrinsics(
            intrinsics,
            crop_top=10,
            crop_left=20,
            crop_height=60,
            crop_width=80,
            output_height=120,
            output_width=160,
        )
        point_camera = torch.tensor([0.1, -0.05, 1.0])
        original = intrinsics @ point_camera
        original_xy = original[:2] / original[2]
        expected_xy = torch.tensor(
            [
                (original_xy[0] - 20.0) * 2.0,
                (original_xy[1] - 10.0) * 2.0,
            ]
        )
        projected = transformed @ point_camera
        torch.testing.assert_close(projected[:2] / projected[2], expected_xy)

    def test_rotate_camera_intrinsics_matches_counter_clockwise_pixel_transform(self):
        intrinsics = torch.eye(3)
        transformed = rotate_camera_intrinsics(
            intrinsics,
            angle_degrees=90.0,
            image_height=11,
            image_width=11,
        )
        point = torch.tensor([8.0, 5.0, 1.0])
        projected = transformed @ point
        torch.testing.assert_close(projected[:2] / projected[2], torch.tensor([5.0, 2.0]))

    def test_dynamic_extrinsic_composition(self):
        world_to_ee = np.broadcast_to(np.eye(4), (2, 4, 4)).copy()
        world_to_ee[:, 0, 3] = [1, 2]
        ee_to_camera = np.eye(4)
        ee_to_camera[1, 3] = 3
        result = compose_dynamic_world_to_camera(world_to_ee, ee_to_camera)
        np.testing.assert_allclose(result[:, :3, 3], [[1, 3, 0], [2, 3, 0]])

    def test_actor_segmentation_filters_only_explicit_targets(self):
        labels = np.asarray([[0, 2, 7], [5, 2, 1]], dtype=np.int32)
        expected = np.asarray([[False, True, False], [False, True, False]])
        np.testing.assert_array_equal(filter_target_actor_segmentation(labels, [2]), expected)
        palette = np.arange(8 * 3, dtype=np.uint8).reshape(8, 3)
        rgb = palette[labels]
        np.testing.assert_array_equal(
            filter_target_actor_segmentation(rgb, [2], color_palette=palette),
            expected,
        )
        with self.assertRaisesRegex(ValueError, "color_palette"):
            filter_target_actor_segmentation(rgb, [2])

    def test_robotwin_rgb_and_mask_use_identical_t_layout(self):
        views = torch.stack(
            [
                torch.full((2, 1, 12, 16), 1.0),
                torch.full((2, 1, 12, 16), 2.0),
                torch.full((2, 1, 12, 16), 3.0),
            ]
        )
        sizes = [[192, 256], [96, 128], [96, 128]]
        rgb = compose_robotwin_t_layout(
            views,
            sizes,
            interpolation=transforms_F.InterpolationMode.NEAREST,
            antialias=False,
        )
        mask = compose_robotwin_t_layout(
            views,
            sizes,
            interpolation=transforms_F.InterpolationMode.NEAREST,
            antialias=False,
        )
        torch.testing.assert_close(rgb, mask)
        self.assertEqual(tuple(rgb.shape), (2, 1, 288, 256))
        self.assertTrue(bool(torch.all(rgb[:, :, :192] == 1)))
        self.assertTrue(bool(torch.all(rgb[:, :, 192:, :128] == 2)))
        self.assertTrue(bool(torch.all(rgb[:, :, 192:, 128:] == 3)))


if __name__ == "__main__":
    unittest.main()
