import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from gae_wam.datasets.lerobot.processors.imagewam_processor import (
    ImageWAMProcessor,
)
from gae_wam.datasets.lerobot.target_geometry import (
    TargetGeometrySidecar,
    crop_resize_camera_intrinsics,
    write_target_geometry_sidecar,
)
from gae_wam.datasets.lerobot.transforms.image import VideoAugmentation
from gae_wam.models.backbones.geometric_effect_alignment import (
    GeometricEffectAlignment,
    GeometryEffectTargets,
)
from gae_wam.models.backbones.geometric_effect_v2 import (
    FastTargetGeometryEffectTeacherV2,
    RelativeTranslationSearchV2,
    resolve_coupling_decision,
    resolve_translation_range_from_statistics,
    select_temporal_fallback,
    summarize_translation_statistics,
)
from gae_wam.models.backbones.imagewam import ImageWAM
from gae_wam.models.backbones.target_geometry import project_world_to_views


REPO_ROOT = Path(__file__).resolve().parents[1]


def _targets(batch: int = 2, effect_dim: int = 6) -> GeometryEffectTargets:
    values = torch.stack(
        (
            torch.linspace(0.1, 0.6, effect_dim),
            torch.linspace(-0.6, -0.1, effect_dim),
        )
    )[:batch]
    return GeometryEffectTargets(
        values=values,
        weights=torch.ones_like(values),
        validity=torch.ones_like(values, dtype=torch.bool),
        two_d_dim=3,
    )


def _alignment_module(**overrides) -> GeometricEffectAlignment:
    kwargs = dict(
        context_dim=8,
        edit_dim=8,
        action_dim=7,
        effect_dim=6,
        hidden_dim=16,
        edit_weight=1.0,
        action_weight=1.0,
        agreement_weight=0.5,
        shuffled_action_weight=0.0,
        detach_context=True,
        global_reduction_enabled=False,
    )
    kwargs.update(overrides)
    return GeometricEffectAlignment(**kwargs)


def test_v1_regression_snapshot_and_checkpoint_keys_are_unchanged():
    torch.manual_seed(20260825)
    module = _alignment_module()
    context = torch.randn(2, 5, 8)
    edit = torch.randn(2, 5, 8)
    action = torch.randn(2, 4, 7)
    output = module(
        context_tokens=context,
        edit_delta_tokens=edit,
        action_tokens=action,
        targets=_targets(),
        sample_weight=torch.tensor([1.0, 0.7]),
    )

    expected = {
        "edit_teacher": 0.3130785822868347,
        "action_teacher": 0.30662357807159424,
        "edit_action_agreement": 0.009213492274284363,
        "shuffled_action_ranking": 0.06631312519311905,
        "geometric_effect_total": 0.6243088841438293,
    }
    for name, value in expected.items():
        torch.testing.assert_close(
            output.losses[name], torch.tensor(value), atol=1.0e-8, rtol=0
        )
    assert not any("ema" in key for key in module.state_dict())
    clone = _alignment_module()
    clone.load_state_dict(module.state_dict(), strict=True)


def test_shared_anchor_removes_direct_pairwise_objective_but_monitors_it():
    torch.manual_seed(7)
    module = _alignment_module()
    output = module(
        context_tokens=torch.randn(1, 5, 8),
        edit_delta_tokens=torch.randn(1, 5, 8),
        action_tokens=torch.randn(1, 4, 7),
        targets=_targets(batch=1),
        geo_loss_mode="shared_anchor",
    )

    expected = output.losses["geo_edit_to_teacher"] + output.losses[
        "geo_action_to_teacher"
    ]
    torch.testing.assert_close(output.total_loss, expected)
    torch.testing.assert_close(
        output.losses["edit_action_agreement"], torch.tensor(0.0)
    )
    assert float(output.metrics["edit_action_disagreement_monitor"]) > 0.0
    for name in (
        "geo_2d_edit",
        "geo_3d_edit",
        "geo_2d_action",
        "geo_3d_action",
    ):
        assert name in output.losses
    assert "effective_weight_2d" in output.metrics
    assert "effective_weight_3d" in output.metrics


def test_shared_anchor_action_gradient_is_independent_of_edit_prediction():
    torch.manual_seed(11)
    first = _alignment_module()
    second = _alignment_module()
    second.load_state_dict(first.state_dict(), strict=True)
    context = torch.randn(1, 5, 8)
    action_a = torch.randn(1, 4, 7, requires_grad=True)
    action_b = action_a.detach().clone().requires_grad_(True)
    output_a = first(
        context_tokens=context,
        edit_delta_tokens=torch.randn(1, 5, 8),
        action_tokens=action_a,
        targets=_targets(batch=1),
        geo_loss_mode="shared_anchor",
    )
    output_b = second(
        context_tokens=context,
        edit_delta_tokens=10.0 * torch.randn(1, 5, 8),
        action_tokens=action_b,
        targets=_targets(batch=1),
        geo_loss_mode="shared_anchor",
    )
    output_a.total_loss.backward()
    output_b.total_loss.backward()
    torch.testing.assert_close(action_a.grad, action_b.grad)


def test_edit_to_action_consistency_stops_gradient_into_edit_branch():
    torch.manual_seed(17)
    module = _alignment_module(
        edit_weight=0.0,
        action_weight=0.0,
        agreement_weight=1.0,
    )
    edit = torch.randn(1, 5, 8, requires_grad=True)
    action = torch.randn(1, 4, 7, requires_grad=True)
    output = module(
        context_tokens=torch.randn(1, 5, 8),
        edit_delta_tokens=edit,
        action_tokens=action,
        targets=_targets(batch=1),
        geo_loss_mode="shared_anchor",
        alignment_mode="edit_to_action",
    )
    output.total_loss.backward()

    assert edit.grad is None or float(edit.grad.abs().sum()) == 0.0
    assert action.grad is not None and float(action.grad.abs().sum()) > 0.0
    assert float(output.metrics["reliability_alignment_source"]) == 1.0


def test_symmetric_and_reliability_gated_alignment_graphs():
    torch.manual_seed(19)
    symmetric = _alignment_module(
        edit_weight=0.0,
        action_weight=0.0,
        agreement_weight=1.0,
    )
    edit = torch.randn(1, 5, 8, requires_grad=True)
    action = torch.randn(1, 4, 7, requires_grad=True)
    output = symmetric(
        context_tokens=torch.randn(1, 5, 8),
        edit_delta_tokens=edit,
        action_tokens=action,
        targets=_targets(batch=1),
        geo_loss_mode="shared_anchor",
        alignment_mode="symmetric",
    )
    output.total_loss.backward()
    assert edit.grad is not None and float(edit.grad.abs().sum()) > 0.0
    assert action.grad is not None and float(action.grad.abs().sum()) > 0.0

    gated = _alignment_module(
        edit_weight=0.0,
        action_weight=0.0,
        agreement_weight=1.0,
    )
    gated.reliability_ema_initialized.fill_(True)
    gated.edit_teacher_loss_ema.fill_(0.1)
    gated.action_teacher_loss_ema.fill_(0.2)
    gated.reliability_ema_decay = 0.999999
    gated_edit = torch.randn(1, 5, 8, requires_grad=True)
    gated_action = torch.randn(1, 4, 7, requires_grad=True)
    output = gated(
        context_tokens=torch.randn(1, 5, 8),
        edit_delta_tokens=gated_edit,
        action_tokens=gated_action,
        targets=_targets(batch=1),
        geo_loss_mode="shared_anchor",
        alignment_mode="reliability_gated",
    )
    output.total_loss.backward()
    assert gated_edit.grad is None or float(gated_edit.grad.abs().sum()) == 0.0
    assert gated_action.grad is not None and float(gated_action.grad.abs().sum()) > 0.0
    assert float(output.metrics["reliability_alignment_source"]) == 1.0


def test_joint_and_staged_coupling_resolve_requested_modes():
    joint = resolve_coupling_decision(
        alignment_mode="current_symmetric",
        coupling_schedule="joint",
        step=10,
        total_steps=100,
    )
    assert joint.alignment_mode == "current_symmetric"
    assert joint.stage == 0
    expected = ((0, "none", 1), (20, "edit_to_action", 2), (60, "reliability_gated", 3))
    for step, mode, stage in expected:
        decision = resolve_coupling_decision(
            alignment_mode="none",
            coupling_schedule="staged",
            step=step,
            total_steps=100,
            stage1_ratio=0.2,
            stage2_ratio=0.3,
            stage3_ratio=0.5,
        )
        assert decision.alignment_mode == mode
        assert decision.stage == stage


def test_translation_range_uses_explicit_existing_statistics(tmp_path):
    summary = summarize_translation_statistics(
        torch.tensor(
            [[0.01, -0.02, 0.03], [0.02, 0.04, -0.01], [0.03, 0.01, 0.02]]
        ),
        quantile=1.0,
    )
    path = tmp_path / "translation_stats.json"
    path.write_text(json.dumps(summary), encoding="utf-8")
    resolved = resolve_translation_range_from_statistics(
        statistics_path=path,
        fallback_range_m=(0.08, 0.08, 0.08),
        scale=1.25,
        minimum_m=0.001,
    )
    torch.testing.assert_close(
        torch.tensor(resolved), torch.tensor([0.0375, 0.05, 0.0375])
    )


def _translation_fixture():
    size = 192
    points = torch.tensor([[[0.0, 0.0, 0.8], [0.002, 0.002, 0.8]]])
    intrinsics = (
        torch.tensor(
            [[180.0, 0.0, 95.5], [0.0, 180.0, 95.5], [0.0, 0.0, 1.0]]
        )
        .view(1, 1, 3, 3)
        .expand(1, 3, -1, -1)
        .clone()
    )
    extrinsics = (
        torch.eye(4).view(1, 1, 4, 4).expand(1, 3, -1, -1).clone()
    )
    extrinsics[:, 1, 0, 3] = -0.20
    extrinsics[:, 2, 1, 3] = -0.20
    sizes = torch.full((1, 3, 2), size, dtype=torch.int64)

    def endpoint_masks(delta):
        pixel, _, _ = project_world_to_views(
            points[:, :1] + torch.tensor(delta).view(1, 1, 3),
            intrinsics,
            extrinsics,
            sizes,
        )
        masks = torch.zeros(1, 3, 1, size, size)
        for view in range(3):
            x = int(round(float(pixel[0, view, 0, 0])))
            y = int(round(float(pixel[0, view, 0, 1])))
            masks[0, view, 0, y - 2 : y + 3, x - 2 : x + 3] = 1.0
        return masks

    return points, intrinsics, extrinsics, sizes, endpoint_masks


def test_relative_translation_recovers_six_axis_directions():
    points, intrinsics, extrinsics, sizes, endpoint_masks = (
        _translation_fixture()
    )
    search = RelativeTranslationSearchV2(
        search_range_m=(0.10, 0.10, 0.10),
        coarse_steps=11,
        fine_steps=5,
        distance_map_size=128,
        distance_boundary_samples=256,
        max_reprojection_error=0.35,
    )
    view_valid = torch.ones(1, 3, dtype=torch.bool)
    cases = (
        (-0.04, 0.0, 0.0),
        (0.04, 0.0, 0.0),
        (0.0, -0.04, 0.0),
        (0.0, 0.04, 0.0),
        (0.0, 0.0, -0.06),
        (0.0, 0.0, 0.06),
    )
    for expected in cases:
        output = search(
            current_points=points,
            point_validity=torch.ones(1, 2, dtype=torch.bool),
            point_confidence=torch.ones(1, 2),
            endpoint_masks=endpoint_masks(expected),
            endpoint_mask_validity=view_valid,
            endpoint_mask_confidence=torch.ones(1, 3),
            endpoint_intrinsics=intrinsics,
            endpoint_world_to_camera=extrinsics,
            endpoint_image_sizes=sizes,
            endpoint_view_validity=view_valid,
            current_mask_quality=torch.ones(1),
        )
        estimate = output.translation_world[0]
        active_axis = next(index for index, value in enumerate(expected) if value)
        assert bool(output.validity[0])
        assert float(estimate[active_axis]) * expected[active_axis] > 0.0
        torch.testing.assert_close(
            estimate[active_axis],
            torch.tensor(expected[active_axis]),
            atol=0.011,
            rtol=0.0,
        )


def test_temporal_fallback_prefers_original_then_nearest_reliable_frame():
    batch, views, candidates, size = 1, 2, 5, 8
    temporal_masks = torch.zeros(batch, views, candidates, 1, size, size)
    temporal_masks[:, :, 3, :, 2:5, 2:5] = 1.0
    temporal_valid = torch.zeros(batch, views, candidates, dtype=torch.bool)
    temporal_valid[:, :, 3] = True
    temporal_confidence = torch.zeros(batch, views, candidates)
    temporal_confidence[:, :, 3] = 0.8
    offsets = (
        torch.tensor([-2, -1, 0, 1, 2])
        .view(1, 1, candidates)
        .expand(batch, views, candidates)
    )
    intrinsics = (
        torch.eye(3)
        .view(1, 1, 1, 3, 3)
        .expand(batch, views, candidates, 3, 3)
        .clone()
    )
    extrinsics = (
        torch.eye(4)
        .view(1, 1, 1, 4, 4)
        .expand(batch, views, candidates, 4, 4)
        .clone()
    )
    sizes = torch.full((batch, views, candidates, 2), size, dtype=torch.int64)
    selection = select_temporal_fallback(
        masks=torch.zeros(batch, views, 1, size, size),
        mask_validity=torch.zeros(batch, views, dtype=torch.bool),
        mask_confidence=torch.zeros(batch, views),
        intrinsics=intrinsics[:, :, 2],
        world_to_camera=extrinsics[:, :, 2],
        image_sizes=sizes[:, :, 2],
        view_validity=torch.zeros(batch, views, dtype=torch.bool),
        temporal_masks=temporal_masks,
        temporal_mask_validity=temporal_valid,
        temporal_mask_confidence=temporal_confidence,
        temporal_intrinsics=intrinsics,
        temporal_world_to_camera=extrinsics,
        temporal_image_sizes=sizes,
        temporal_view_validity=temporal_valid,
        temporal_offsets=offsets,
    )
    assert bool(selection.mask_validity.all())
    assert bool((selection.offsets == 1).all())

    temporal_valid[:, :, 2] = True
    temporal_confidence[:, :, 2] = 0.2
    temporal_masks[:, :, 2, :, 1:3, 1:3] = 1.0
    selection = select_temporal_fallback(
        masks=temporal_masks[:, :, 2],
        mask_validity=temporal_valid[:, :, 2],
        mask_confidence=temporal_confidence[:, :, 2],
        intrinsics=intrinsics[:, :, 2],
        world_to_camera=extrinsics[:, :, 2],
        image_sizes=sizes[:, :, 2],
        view_validity=temporal_valid[:, :, 2],
        temporal_masks=temporal_masks,
        temporal_mask_validity=temporal_valid,
        temporal_mask_confidence=temporal_confidence,
        temporal_intrinsics=intrinsics,
        temporal_world_to_camera=extrinsics,
        temporal_image_sizes=sizes,
        temporal_view_validity=temporal_valid,
        temporal_offsets=offsets,
    )
    assert bool((selection.offsets == 0).all())


def test_existing_sidecars_load_episode_clamped_temporal_candidates(tmp_path):
    frames, cameras = 6, 2
    intrinsics = np.broadcast_to(
        np.eye(3, dtype=np.float32), (frames, cameras, 3, 3)
    ).copy()
    extrinsics = np.broadcast_to(
        np.eye(4, dtype=np.float32), (frames, cameras, 4, 4)
    ).copy()
    extrinsics[:, :, 0, 3] = np.arange(frames)[:, None]
    write_target_geometry_sidecar(
        tmp_path / "geometry",
        intrinsics=intrinsics,
        world_to_camera=extrinsics,
        view_valid=np.ones((frames, cameras), dtype=np.bool_),
        observation_offsets=[0, 2],
        image_sizes_hw=[[8, 8], [8, 8]],
        camera_names=["a", "b"],
        episode_starts=np.asarray([0], dtype=np.int64),
        episode_ends=np.asarray([frames], dtype=np.int64),
    )
    geometry = TargetGeometrySidecar(tmp_path / "geometry").load_temporal(
        1,
        num_cameras=2,
        num_steps=2,
        radius=2,
        target_sizes_hw=[[16, 16], [16, 16]],
    )
    assert geometry.camera_intrinsics_cv.shape == (2, 2, 5, 3, 3)
    assert geometry.world_to_camera_cv.shape == (2, 2, 5, 4, 4)
    assert geometry.frame_offsets[0, 0].tolist() == [-1, -1, 0, 1, 2]
    torch.testing.assert_close(
        geometry.world_to_camera_cv[0, 0, :, 0, 3],
        torch.tensor([0.0, 0.0, 1.0, 2.0, 3.0]),
    )

    raw_masks = np.zeros((frames, cameras, 8, 8), dtype=np.uint8)
    for frame in range(frames):
        raw_masks[frame, :, frame, frame] = 1
    mask_root = tmp_path / "masks"
    mask_root.mkdir()
    np.save(
        mask_root / "masks.npy",
        np.packbits(raw_masks, axis=-1, bitorder="big"),
    )
    np.save(mask_root / "valid.npy", np.ones((frames, cameras), dtype=np.bool_))
    np.save(
        mask_root / "confidence.npy",
        np.full((frames, cameras), 0.8, dtype=np.float16),
    )
    np.save(mask_root / "episode_starts.npy", np.asarray([0], dtype=np.int64))
    np.save(mask_root / "episode_ends.npy", np.asarray([frames], dtype=np.int64))
    manifest = {
        "format": "packed_frames_v1",
        "status": "complete",
        "num_frames": frames,
        "num_cameras": cameras,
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
    (mask_root / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    processor = ImageWAMProcessor.__new__(ImageWAMProcessor)
    processor.mask_sidecar_dir = mask_root
    processor.mask_required = True
    processor.mask_sidecar_format = "packed_frames_v1"
    processor.mask_temporal_radius = 2
    processor._packed_mask_store = None
    masks, validity, confidence, offsets = (
        processor._load_packed_temporal_mask_sidecar(
            1,
            num_cameras=2,
            num_steps=2,
            height=8,
            width=8,
        )
    )
    assert masks.shape == (2, 2, 5, 1, 8, 8)
    assert bool(validity.all())
    assert confidence.shape == (2, 2, 5)
    torch.testing.assert_close(offsets, geometry.frame_offsets)


def test_geometry_augmentation_applies_identical_transform_to_temporal_labels():
    cameras, steps, candidates, height, width = 1, 2, 5, 10, 12
    frames = torch.zeros(cameras, steps, 3, height, width)
    masks = torch.zeros(cameras, steps, 1, height, width)
    masks[:, :, :, 3:8, 5:10] = 1.0
    temporal_masks = masks[:, :, None].expand(
        cameras, steps, candidates, 1, height, width
    ).clone()
    intrinsics = (
        torch.tensor(
            [[80.0, 0.0, 6.0], [0.0, 90.0, 5.0], [0.0, 0.0, 1.0]]
        )
        .view(1, 1, 3, 3)
        .expand(cameras, steps, 3, 3)
        .clone()
    )
    temporal_intrinsics = intrinsics[:, :, None].expand(
        cameras, steps, candidates, 3, 3
    ).clone()
    sizes = torch.tensor([height, width]).view(1, 1, 2).expand(
        cameras, steps, 2
    )
    temporal_sizes = sizes[:, :, None].expand(
        cameras, steps, candidates, 2
    )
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
        temporal_masks=temporal_masks,
        temporal_camera_intrinsics_cv=temporal_intrinsics,
        temporal_camera_image_size=temporal_sizes,
    )
    expected_intrinsics = crop_resize_camera_intrinsics(
        intrinsics[0],
        crop_top=2,
        crop_left=3,
        crop_height=6,
        crop_width=8,
        output_height=height,
        output_width=width,
    )
    torch.testing.assert_close(
        output["temporal_masks"][:, :, 0], output["masks"]
    )
    torch.testing.assert_close(
        output["temporal_camera_intrinsics_cv"][:, :, 0],
        expected_intrinsics.unsqueeze(0),
    )


def test_fast_v2_imagewam_loss_forward_backward_smoke():
    model = object.__new__(ImageWAM)
    torch.nn.Module.__init__(model)
    model.device = torch.device("cpu")
    model.geometric_effect_enabled = True
    model.geometric_effect_supervision_mode = "geometry_teacher"
    model.geometric_effect_teacher_3d_version = "fast_v2"
    model.geometric_effect_geo_loss_mode = "shared_anchor"
    model.geometric_effect_alignment_mode = "none"
    model.geometric_effect_coupling_schedule = "joint"
    model.geometric_effect_stage_ratios = (0.2, 0.3, 0.5)
    model.geometric_effect_config = {
        "enabled": True,
        "min_views": 2,
        "loss_weight": 0.02,
        "loss_ramp_steps": 0,
        "min_training_sigma": 0.05,
        "max_training_sigma": 0.90,
        "noise_weight_mode": "uniform_in_band",
    }
    model.geometric_effect_teacher = FastTargetGeometryEffectTeacherV2(
        max_views=2,
        num_points=4,
        interior_rays=6,
        boundary_rays=4,
        coarse_bins=16,
        fine_bins=8,
        depth_min=0.4,
        depth_max=1.5,
        translation_range_m=(0.08, 0.08, 0.08),
        translation_coarse_steps=5,
        translation_fine_steps=3,
        translation_distance_map_size=32,
        translation_boundary_samples=64,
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
    model._training_step = 10
    model._training_total_steps = 100

    batch, views, steps, size = 1, 2, 2, 64
    masks = torch.zeros(batch, views, steps, 1, size, size)
    masks[:, 0, 0, :, 27:38, 27:38] = 1.0
    masks[:, 1, 0, :, 27:38, 21:32] = 1.0
    masks[:, 0, 1, :, 27:38, 30:41] = 1.0
    masks[:, 1, 1, :, 27:38, 24:35] = 1.0
    intrinsics = (
        torch.tensor(
            [[60.0, 0.0, 31.5], [0.0, 60.0, 31.5], [0.0, 0.0, 1.0]]
        )
        .view(1, 1, 1, 3, 3)
        .expand(batch, views, steps, 3, 3)
        .clone()
    )
    extrinsics = (
        torch.eye(4)
        .view(1, 1, 1, 4, 4)
        .expand(batch, views, steps, 4, 4)
        .clone()
    )
    extrinsics[:, 1, :, 0, 3] = -0.10
    sample = {
        "target_masks": masks,
        "target_mask_valid": torch.ones(
            batch, views, steps, dtype=torch.bool
        ),
        "target_mask_confidence": torch.ones(batch, views, steps),
        "camera_intrinsics_cv": intrinsics,
        "world_to_camera_cv": extrinsics,
        "view_valid": torch.ones(batch, views, steps, dtype=torch.bool),
        "camera_image_size": torch.full(
            (batch, views, steps, 2), size, dtype=torch.int64
        ),
        "image_is_pad": torch.zeros(batch, steps, dtype=torch.bool),
    }
    pred_video = torch.randn(batch, 6, 4, requires_grad=True)
    pred_action = torch.randn(batch, 4, 3, requires_grad=True)
    loss, metrics = model._geometric_effect_training_loss(
        pred_video=pred_video,
        pred_action=pred_action,
        noisy_latent=torch.randn(batch, 6, 4),
        noisy_action=torch.randn(batch, 4, 3),
        timestep_video=torch.full((batch,), 500.0),
        timestep_action=torch.full((batch,), 500.0),
        inputs={
            "ref_image_latents": torch.randn(batch, 6, 4),
            "action_is_pad": torch.zeros(batch, 4, dtype=torch.bool),
            "action_dim_is_pad": torch.zeros(batch, 3, dtype=torch.bool),
        },
        sample=sample,
    )
    assert torch.isfinite(loss) and loss.requires_grad
    assert metrics["geometric_effect/v2_fast_teacher_active"] == 1.0
    assert metrics["geometric_effect/shared_anchor_active"] == 1.0
    loss.backward()
    assert pred_video.grad is not None and torch.isfinite(pred_video.grad).all()
    assert pred_action.grad is not None and torch.isfinite(pred_action.grad).all()


def test_v2_activation_is_explicit_and_v1_defaults_remain_current():
    v1 = OmegaConf.load(
        REPO_ROOT / "configs/model/geoeffect_imagewam_flux2_klein_4b.yaml"
    )
    v2 = OmegaConf.load(
        REPO_ROOT
        / "configs/model/geoeffect_v2_preimplementation_imagewam_flux2_klein_4b.yaml"
    )
    assert v1.geometric_effect.geo_loss.mode == "current"
    assert v1.geometric_effect.teacher_3d.version == "v1"
    assert v1.geometric_effect.alignment.mode == "current_symmetric"
    assert v1.geometric_effect.training.coupling_schedule == "joint"
    assert v2.geometric_effect.geo_loss.mode == "shared_anchor"
    assert v2.geometric_effect.teacher_3d.version == "fast_v2"
    assert v2.geometric_effect.alignment.mode == "none"
    assert not bool(v2.geometric_effect.view_effect.orientation)
    assert not bool(v2.geometric_effect.image_loss.handoff)

    activation_name = "geoeffect_v2_preimplementation"
    task_references = [
        path
        for path in (REPO_ROOT / "configs/task").glob("*.yaml")
        if activation_name in path.read_text(encoding="utf-8")
    ]
    launcher_references = [
        path
        for path in (REPO_ROOT / "scripts").rglob("*.sh")
        if activation_name in path.read_text(encoding="utf-8")
    ]
    assert task_references == []
    assert launcher_references == []


def test_v2_model_and_data_configs_compose_only_when_explicitly_selected():
    GlobalHydra.instance().clear()
    overrides = [
        "task=libero_flux2_klein_4b_base_imagewam",
        "model=geoeffect_v2_preimplementation_imagewam_flux2_klein_4b",
        "data=libero_geoeffect_v2_preimplementation_pair",
        "data.train.dataset_dirs=[/tmp/libero]",
        "data.train.qwen_text_cache_dir=/tmp/qwen",
        "data.train.processor.mask_sidecar_dir=/tmp/masks",
        "data.train.processor.geometry_sidecar_dir=/tmp/geometry",
        "model.flux2_model_path=/tmp/flux.safetensors",
        "model.ae_model_path=/tmp/ae.safetensors",
        "model.qwen3_model_spec=/tmp/qwen-model",
        "model.action_dit_pretrained_path=/tmp/action-init.pt",
    ]
    with initialize_config_dir(
        config_dir=str(REPO_ROOT / "configs"), version_base="1.3"
    ):
        cfg = compose(config_name="train", overrides=overrides)
    assert cfg.model.geometric_effect.geo_loss.mode == "shared_anchor"
    assert cfg.model.geometric_effect.teacher_3d.version == "fast_v2"
    assert cfg.model.geometric_effect.alignment.mode == "none"
    assert cfg.data.train.processor.mask_temporal_radius == 2
