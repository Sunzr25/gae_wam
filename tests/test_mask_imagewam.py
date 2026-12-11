import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from gae_wam.datasets.lerobot.processors.imagewam_processor import ImageWAMProcessor
from gae_wam.models.backbones.flux2_video_expert import Flux2VideoExpert
from gae_wam.models.backbones.imagewam import ImageWAM
from scripts.mask.generate_libero_sam3_masks import Episode, select_episodes, select_object_ids


class _FakeFinalLayer(nn.Module):
    def __init__(self, hidden: int, channels: int):
        super().__init__()
        self.linear = nn.Linear(hidden, channels, bias=False)


class _FakeTransformer(nn.Module):
    def __init__(self, channels: int = 4, hidden: int = 8):
        super().__init__()
        self.img_in = nn.Linear(channels, hidden, bias=False)
        self.final_layer = _FakeFinalLayer(hidden, channels)
        self.double_blocks = nn.ModuleList()
        self.single_blocks = nn.ModuleList()
        self.hidden_size = hidden
        self.num_heads = 2
        self.gradient_checkpointing = False
        self.in_channels = channels
        self.out_channels = channels


class Flux2MaskExpansionTest(unittest.TestCase):
    def test_expansion_preserves_rgb_and_zero_initializes_mask(self):
        transformer = _FakeTransformer()
        original_in = transformer.img_in.weight.detach().clone()
        original_out = transformer.final_layer.linear.weight.detach().clone()
        expert = Flux2VideoExpert(transformer, variant="test")

        expert.enable_mask_joint_latents()

        self.assertEqual(transformer.img_in.in_features, 8)
        self.assertEqual(transformer.final_layer.linear.out_features, 8)
        torch.testing.assert_close(transformer.img_in.weight[:, :4], original_in)
        torch.testing.assert_close(transformer.img_in.weight[:, 4:], torch.zeros_like(original_in))
        torch.testing.assert_close(transformer.final_layer.linear.weight[:4], original_out)
        torch.testing.assert_close(transformer.final_layer.linear.weight[4:], torch.zeros_like(original_out))

    def test_legacy_checkpoint_expansion(self):
        transformer = _FakeTransformer()
        expert = Flux2VideoExpert(transformer, variant="test")
        legacy = {
            "mixtures.video.transformer.img_in.weight": transformer.img_in.weight.detach().clone(),
            "mixtures.video.transformer.final_layer.linear.weight": (
                transformer.final_layer.linear.weight.detach().clone()
            ),
        }
        expert.enable_mask_joint_latents()
        adapted = expert.adapt_checkpoint_state_for_mask(legacy, prefix="mixtures.video.")
        self.assertEqual(adapted["mixtures.video.transformer.img_in.weight"].shape, (8, 8))
        self.assertEqual(adapted["mixtures.video.transformer.final_layer.linear.weight"].shape, (8, 8))


class MaskSidecarTest(unittest.TestCase):
    def test_load_resize_and_uint8_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            masks = np.zeros((2, 2, 8, 8), dtype=np.uint8)
            masks[0, 0, 2:6, 2:6] = 255
            np.savez_compressed(
                Path(tmp) / "sample_00000003.npz",
                masks=masks,
                valid=np.ones((2, 2), dtype=np.bool_),
                confidence=np.full((2, 2), 0.9, dtype=np.float32),
            )
            processor = ImageWAMProcessor.__new__(ImageWAMProcessor)
            processor.mask_sidecar_dir = Path(tmp)
            processor.mask_required = True
            processor.mask_filename_template = "sample_{idx:08d}.npz"

            loaded, valid, confidence = processor._load_mask_sidecar(
                3,
                num_cameras=2,
                num_steps=2,
                height=16,
                width=16,
            )
            self.assertEqual(tuple(loaded.shape), (2, 2, 1, 16, 16))
            self.assertEqual(loaded.dtype, torch.float32)
            self.assertTrue(bool(valid.all()))
            torch.testing.assert_close(confidence, torch.full((2, 2), 0.9))
            self.assertEqual(set(torch.unique(loaded).tolist()), {0.0, 1.0})

    def test_packed_store_clamps_future_frame_to_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_masks = np.zeros((5, 2, 8, 8), dtype=np.uint8)
            for frame_idx in range(5):
                raw_masks[frame_idx, :, frame_idx, frame_idx] = 1
            packed = np.packbits(raw_masks, axis=-1, bitorder="big")
            np.save(root / "masks.npy", packed)
            np.save(root / "valid.npy", np.ones((5, 2), dtype=np.bool_))
            np.save(root / "confidence.npy", np.full((5, 2), 0.8, dtype=np.float16))
            np.save(root / "episode_starts.npy", np.asarray([0, 3], dtype=np.int64))
            np.save(root / "episode_ends.npy", np.asarray([3, 5], dtype=np.int64))
            manifest = {
                "format": "packed_frames_v1",
                "status": "complete",
                "num_frames": 5,
                "num_cameras": 2,
                "height": 8,
                "width": 8,
                "observation_offsets": [0, 2],
                "files": {
                    "masks": "masks.npy",
                    "valid": "valid.npy",
                    "confidence": "confidence.npy",
                    "episode_starts": "episode_starts.npy",
                    "episode_ends": "episode_ends.npy",
                },
            }
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            processor = ImageWAMProcessor.__new__(ImageWAMProcessor)
            processor.mask_sidecar_dir = root
            processor.mask_required = True
            processor.mask_sidecar_format = "packed_frames_v1"
            processor.mask_filename_template = "sample_{idx:08d}.npz"
            processor._packed_mask_store = None

            loaded, valid, confidence = processor._load_mask_sidecar(
                2,
                num_cameras=2,
                num_steps=2,
                height=8,
                width=8,
            )
            self.assertTrue(bool(loaded[:, 0, 0, 2, 2].all()))
            self.assertTrue(bool(loaded[:, 1, 0, 2, 2].all()))
            self.assertFalse(bool(loaded[:, 1, 0, 4, 4].any()))
            self.assertTrue(bool(valid.all()))
            torch.testing.assert_close(confidence, torch.full((2, 2), 0.8), atol=5e-4, rtol=0)

    def test_subset_store_maps_original_global_frame_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_indices = np.asarray([0, 1, 2, 7, 8, 9], dtype=np.int64)
            raw_masks = np.zeros((len(source_indices), 1, 8, 8), dtype=np.uint8)
            for stored_index, source_index in enumerate(source_indices):
                raw_masks[stored_index, 0, source_index % 8, source_index % 8] = 1
            np.save(root / "masks.npy", np.packbits(raw_masks, axis=-1, bitorder="big"))
            np.save(root / "valid.npy", np.ones((6, 1), dtype=np.bool_))
            np.save(root / "confidence.npy", np.full((6, 1), 0.9, dtype=np.float16))
            np.save(root / "source_frame_indices.npy", source_indices)
            np.save(root / "episode_starts.npy", np.asarray([0, 3, 7], dtype=np.int64))
            np.save(root / "episode_ends.npy", np.asarray([3, 7, 10], dtype=np.int64))
            np.save(root / "episode_coverage.npy", np.asarray([True, False, True]))
            manifest = {
                "format": "packed_frames_subset_v1",
                "status": "complete",
                "num_frames": 10,
                "num_stored_frames": 6,
                "num_cameras": 1,
                "height": 8,
                "width": 8,
                "observation_offsets": [0, 2],
                "files": {
                    "masks": "masks.npy",
                    "valid": "valid.npy",
                    "confidence": "confidence.npy",
                    "source_frame_indices": "source_frame_indices.npy",
                    "episode_starts": "episode_starts.npy",
                    "episode_ends": "episode_ends.npy",
                    "episode_coverage": "episode_coverage.npy",
                },
            }
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            processor = ImageWAMProcessor.__new__(ImageWAMProcessor)
            processor.mask_sidecar_dir = root
            processor.mask_required = True
            processor.mask_sidecar_format = "packed_frames_subset_v1"
            processor.mask_filename_template = "sample_{idx:08d}.npz"
            processor._packed_mask_store = None
            loaded, valid, _ = processor._load_mask_sidecar(
                7,
                num_cameras=1,
                num_steps=2,
                height=8,
                width=8,
            )
            self.assertTrue(bool(loaded[0, 0, 0, 7, 7]))
            self.assertTrue(bool(loaded[0, 1, 0, 1, 1]))
            self.assertTrue(bool(valid.all()))
            with self.assertRaisesRegex(FileNotFoundError, "does not cover episode"):
                processor._load_mask_sidecar(
                    3,
                    num_cameras=1,
                    num_steps=2,
                    height=8,
                    width=8,
                )


class MaskInputTest(unittest.TestCase):
    def test_missing_mask_becomes_background(self):
        model = ImageWAM.__new__(ImageWAM)
        image = torch.zeros(2, 3, 16, 16)
        mask = ImageWAM._prepare_flux2_mask_image(model, None, image)
        self.assertEqual(tuple(mask.shape), tuple(image.shape))
        self.assertTrue(bool(torch.all(mask == -1.0)))


class MaskViewValidityTest(unittest.TestCase):
    def test_horizontal_mosaic_preserves_per_camera_validity(self):
        sample = {
            "target_masks": torch.zeros(1, 2, 2, 1, 32, 32),
            "target_mask_valid": torch.tensor([[[True, True], [True, False]]]),
        }
        reference = torch.zeros(1, 3, 32, 64)

        validity = ImageWAM._flux2_mask_view_validity_map(
            sample,
            reference_image=reference,
            time_index=-1,
        )

        self.assertEqual(tuple(validity.shape), (1, 1, 32, 64))
        self.assertTrue(bool(validity[..., :32].all()))
        self.assertFalse(bool(validity[..., 32:].any()))

    def test_vertical_mosaic_preserves_per_camera_validity(self):
        sample = {
            "target_masks": torch.zeros(1, 2, 1, 32, 32),
            "target_mask_valid": torch.tensor([[False, True]]),
        }
        reference = torch.zeros(1, 3, 64, 32)

        validity = ImageWAM._flux2_mask_view_validity_map(
            sample,
            reference_image=reference,
            time_index=-1,
        )

        self.assertFalse(bool(validity[..., :32, :].any()))
        self.assertTrue(bool(validity[..., 32:, :].all()))

    def test_robotwin_t_mosaic_preserves_per_camera_validity(self):


        sample = {
            "target_masks": torch.zeros(2, 3, 2, 1, 240, 320),
            "target_mask_valid": torch.tensor(
                [
                    [[True, True], [True, False], [False, True]],
                    [[True, False], [True, True], [True, False]],
                ]
            ),
        }
        reference = torch.zeros(2, 3, 288, 256)

        validity = ImageWAM._flux2_mask_view_validity_map(
            sample,
            reference_image=reference,
            time_index=-1,
        )

        self.assertEqual(tuple(validity.shape), (2, 1, 288, 256))

        self.assertTrue(bool(validity[0, :, :192, :].all()))
        self.assertFalse(bool(validity[0, :, 192:, :128].any()))
        self.assertTrue(bool(validity[0, :, 192:, 128:].all()))

        self.assertFalse(bool(validity[1, :, :192, :].any()))
        self.assertTrue(bool(validity[1, :, 192:, :128].all()))
        self.assertFalse(bool(validity[1, :, 192:, 128:].any()))

    def test_spatial_loss_ignores_invalid_camera_tokens(self):


        pred = torch.zeros(1, 8, 4, requires_grad=True)
        target = torch.zeros_like(pred)
        invalid_token_indices = torch.tensor([2, 3, 6, 7])
        target[:, invalid_token_indices] = 100.0
        validity = torch.zeros(1, 1, 32, 64, dtype=torch.bool)
        validity[..., :32] = True

        loss = ImageWAM._flux2_mask_flow_loss(
            pred,
            target,
            validity,
            torch.ones(1),
        )

        torch.testing.assert_close(loss, torch.zeros_like(loss))
        loss.backward()
        torch.testing.assert_close(pred.grad, torch.zeros_like(pred.grad))

    def test_all_invalid_mask_batch_returns_differentiable_zero(self):
        pred = torch.randn(2, 4, 3, requires_grad=True)
        target = torch.randn_like(pred)

        loss = ImageWAM._flux2_mask_flow_loss(
            pred,
            target,
            torch.zeros(2, dtype=torch.bool),
            torch.ones(2),
        )

        torch.testing.assert_close(loss, torch.zeros_like(loss))
        loss.backward()
        torch.testing.assert_close(pred.grad, torch.zeros_like(pred.grad))

    def test_legacy_sample_validity_keeps_valid_samples_only(self):
        pred = torch.zeros(2, 1, 1)
        target = torch.tensor([[[2.0]], [[10.0]]])
        loss = ImageWAM._flux2_mask_flow_loss(
            pred,
            target,
            torch.tensor([True, False]),
            torch.tensor([0.5, 1.0]),
        )
        torch.testing.assert_close(loss, torch.tensor(2.0))

    def test_joint_mask_noise_preserves_rgb_and_following_rng_stream(self):
        model = ImageWAM.__new__(ImageWAM)
        model.mask_enabled = True
        model.video_expert = type("VideoExpertStub", (), {"rgb_latent_channels": 3})()
        model.device = torch.device("cpu")
        rgb_shape = (2, 4, 3)
        joint_target = torch.zeros(2, 4, 6)

        torch.manual_seed(1729)
        expected_rgb = torch.randn(rgb_shape)
        expected_following = torch.randn(5)

        torch.manual_seed(1729)
        joint_noise = ImageWAM._sample_flux2_training_noise(model, joint_target)
        actual_following = torch.randn(5)

        torch.testing.assert_close(joint_noise[..., :3], expected_rgb)
        torch.testing.assert_close(actual_following, expected_following)

    def test_stochastic_mask_dropout_does_not_advance_base_rng_stream(self):
        model = ImageWAM.__new__(ImageWAM)
        model.mask_enabled = True
        model.mask_dropout_prob = 0.5
        model.training = True
        model.device = torch.device("cpu")
        image = torch.zeros(4, 3, 16, 16)
        sample = {
            "current_mask": torch.ones(4, 1, 16, 16),
            "target_mask": torch.ones(4, 1, 16, 16),
            "target_mask_valid": torch.ones(4, dtype=torch.bool),
        }

        torch.manual_seed(2718)
        expected_following = torch.rand(7)
        torch.manual_seed(2718)
        ImageWAM._get_flux2_training_masks(model, sample, image, image)
        actual_following = torch.rand(7)

        torch.testing.assert_close(actual_following, expected_following)

    def test_mask_inference_uses_same_seeded_rgb_noise_as_base(self):
        base = ImageWAM.__new__(ImageWAM)
        base.mask_enabled = False
        base.video_expert = type("VideoExpertStub", (), {"rgb_latent_channels": 3})()
        base.device = "cpu"
        base.torch_dtype = torch.float32
        mask = ImageWAM.__new__(ImageWAM)
        mask.mask_enabled = True
        mask.video_expert = type("VideoExpertStub", (), {"rgb_latent_channels": 3})()
        mask.device = "cpu"
        mask.torch_dtype = torch.float32

        base_noise = ImageWAM._sample_flux2_inference_noise(
            base,
            torch.zeros(1, 6, 3),
            seed=31415,
            rand_device="cpu",
        )
        joint_noise = ImageWAM._sample_flux2_inference_noise(
            mask,
            torch.zeros(1, 6, 6),
            seed=31415,
            rand_device="cpu",
        )

        torch.testing.assert_close(joint_noise[..., :3], base_noise)
        repeated = ImageWAM._sample_flux2_inference_noise(
            mask,
            torch.zeros(1, 6, 6),
            seed=31415,
            rand_device="cpu",
        )
        torch.testing.assert_close(repeated, joint_noise)


class Sam3InstanceSelectionTest(unittest.TestCase):
    def test_selects_moving_instance(self):
        frames = {}
        for frame_index in range(3):
            static = np.zeros((16, 16), dtype=np.bool_)
            moving = np.zeros((16, 16), dtype=np.bool_)
            static[2:4, 2:4] = True
            moving[8:10, 4 + 3 * frame_index : 6 + 3 * frame_index] = True
            frames[frame_index] = {1: (static, 0.8), 2: (moving, 0.8)}
        self.assertEqual(select_object_ids(frames, "max_motion"), {2})

    def test_selects_largest_instance(self):
        small = np.zeros((16, 16), dtype=np.bool_)
        large = np.zeros((16, 16), dtype=np.bool_)
        small[1:3, 1:3] = True
        large[4:10, 4:10] = True
        frames = {0: {1: (small, 0.8), 2: (large, 0.8)}}
        self.assertEqual(select_object_ids(frames, "max_area"), {2})

    def test_selects_two_moving_instances(self):
        frames = {}
        for frame_index in range(3):
            instances = {}
            for object_id, stride in ((1, 0), (2, 1), (3, 2)):
                mask = np.zeros((16, 16), dtype=np.bool_)
                x = 1 + stride * frame_index
                mask[object_id : object_id + 2, x : x + 2] = True
                instances[object_id] = (mask, 0.8)
            frames[frame_index] = instances
        self.assertEqual(select_object_ids(frames, "top2_motion"), {2, 3})


class Sam3EpisodeSelectionTest(unittest.TestCase):
    def test_task_filter_is_preserved_when_deduplicating(self):
        episodes = [
            Episode("suite", 0, "keep", 1, 0, 1),
            Episode("suite", 1, "drop", 1, 1, 2),
            Episode("suite", 2, "keep", 1, 2, 3),
        ]
        selected = select_episodes(episodes, ["keep"], one_episode_per_task=True)
        self.assertEqual([episode.episode_index for episode in selected], [0])

    def test_episode_selector_intersects_with_task_filter(self):
        episodes = [
            Episode("suite", 0, "keep", 1, 0, 1),
            Episode("suite", 1, "drop", 1, 1, 2),
            Episode("suite", 2, "keep", 1, 2, 3),
        ]
        selected = select_episodes(
            episodes,
            ["keep"],
            one_episode_per_task=False,
            episode_keys={("suite", 2)},
        )
        self.assertEqual([episode.episode_index for episode in selected], [2])

    def test_episode_shards_are_disjoint_and_complete(self):
        episodes = [Episode("suite", index, str(index), 1, index, index + 1) for index in range(7)]
        shards = [
            select_episodes(
                episodes,
                tasks=None,
                one_episode_per_task=False,
                num_shards=3,
                shard_index=shard_index,
            )
            for shard_index in range(3)
        ]
        self.assertEqual(
            sorted(episode.episode_index for shard in shards for episode in shard),
            list(range(7)),
        )
        self.assertTrue(set(shards[0]).isdisjoint(shards[1]))


if __name__ == "__main__":
    unittest.main()
