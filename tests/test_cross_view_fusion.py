import torch
import torch.nn as nn
from hydra import compose, initialize_config_dir
from pathlib import Path

from gae_wam.models.backbones.cross_view_fusion import (
    TargetCentricEpipolarFusion,
)
from gae_wam.models.backbones.imagewam import ImageWAM
from gae_wam.models.backbones.target_view_layout import (
    merge_flux2_mosaic_feature_deltas,
    split_flux2_mosaic_features,
)


def _inputs(*, hidden_dim: int = 8):
    features = torch.randn(1, 8, hidden_dim, requires_grad=True)
    masks = torch.ones(1, 2, 1, 32, 32)
    intrinsics = torch.tensor(
        [[40.0, 0.0, 16.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]]
    ).view(1, 1, 3, 3).expand(1, 2, -1, -1).clone()
    world_to_camera = torch.eye(4).view(1, 1, 4, 4).expand(
        1, 2, -1, -1
    ).clone()
    world_to_camera[:, 1, 0, 3] = -0.1
    return {
        "mosaic_features": features,
        "image_height": 32,
        "image_width": 64,
        "num_views": 2,
        "view_layout": "horizontal",
        "view_feature_size": (2, 2),
        "target_masks": masks,
        "mask_validity": torch.ones(1, 2, dtype=torch.bool),
        "mask_confidence": torch.ones(1, 2),
        "intrinsics": intrinsics,
        "world_to_camera": world_to_camera,
        "image_sizes": torch.full((1, 2, 2), 32.0),
        "view_validity": torch.ones(1, 2, dtype=torch.bool),
    }


def _module(hidden_dim: int = 8):
    return TargetCentricEpipolarFusion(
        hidden_dim=hidden_dim,
        attention_dim=8,
        num_heads=2,
        epipolar_threshold_px=20.0,
        geometry_temperature_px=4.0,
        max_candidates=4,
    )


def test_zero_initialized_fusion_is_exact_identity_but_output_path_learns():
    module = _module()
    inputs = _inputs()
    output = module(**inputs, return_attention=True)

    torch.testing.assert_close(output.fused_features, inputs["mosaic_features"])
    torch.testing.assert_close(output.residual, torch.zeros_like(output.residual))
    assert output.attention_probabilities is not None
    assert float(output.metrics["active_query_fraction"]) > 0.0
    assert float(output.metrics["output_projection_weight_rms"]) == 0.0

    output.fused_features.square().sum().backward()
    assert module.output_projection.weight.grad is not None
    assert float(module.output_projection.weight.grad.abs().sum()) > 0.0


def test_attention_reads_only_other_views_and_nonzero_projection_changes_prefix():
    module = _module()
    with torch.no_grad():
        module.output_projection.weight[:8, :8].copy_(0.1 * torch.eye(8))
    inputs = _inputs()
    output = module(**inputs, return_attention=True)

    assert float(output.residual.abs().sum()) > 0.0
    probabilities = output.attention_probabilities
    assert probabilities is not None

    torch.testing.assert_close(
        probabilities[:, :, :4, :4],
        torch.zeros_like(probabilities[:, :, :4, :4]),
    )
    torch.testing.assert_close(
        probabilities[:, :, 4:, 4:],
        torch.zeros_like(probabilities[:, :, 4:, 4:]),
    )


def test_missing_target_mask_or_second_view_is_an_exact_runtime_bypass():
    module = _module()
    with torch.no_grad():
        module.output_projection.weight.fill_(0.1)
    for field in ("target_masks", "view_validity"):
        inputs = _inputs()
        if field == "target_masks":
            inputs[field].zero_()
        else:
            inputs[field][:, 1] = False
            inputs["intrinsics"][:, 1].zero_()
            inputs["world_to_camera"][:, 1].zero_()
            inputs["image_sizes"][:, 1].zero_()
        output = module(**inputs)
        torch.testing.assert_close(
            output.fused_features, inputs["mosaic_features"]
        )
        assert float(output.metrics["active_query_fraction"]) == 0.0


def test_correspondence_labels_train_qk_before_zero_output_path_opens():
    module = _module()
    inputs = _inputs()
    teacher = {
        "supervision_mask_validity": torch.ones(1, 2, dtype=torch.bool),
        "correspondence_projection_grid": torch.tensor(
            [[[[ -1.0, -1.0]], [[1.0, -1.0]]]]
        ),
        "correspondence_view_validity": torch.ones(
            1, 2, 1, dtype=torch.bool
        ),
        "correspondence_point_validity": torch.ones(
            1, 1, dtype=torch.bool
        ),
        "correspondence_point_confidence": torch.ones(1, 1),
        "correspondence_view_support": torch.ones(1, 2, 1),
    }
    output = module(**inputs, **teacher)


    torch.testing.assert_close(output.fused_features, inputs["mosaic_features"])
    assert float(output.metrics["correspondence_positive_pairs"]) == 2.0
    assert float(
        output.metrics["correspondence_positive_candidate_fraction"]
    ) == 1.0
    output.metrics["correspondence_loss"].backward()
    assert float(module.query_projection.weight.grad.abs().sum()) > 0.0
    assert float(module.key_projection.weight.grad.abs().sum()) > 0.0
    assert module.output_projection.weight.grad is None


def test_prompt_dropout_blocks_residual_but_not_training_only_correspondence():
    module = _module()
    with torch.no_grad():
        module.output_projection.weight.fill_(0.1)
    inputs = _inputs()
    inputs["mask_validity"].zero_()
    output = module(
        **inputs,
        supervision_mask_validity=torch.ones(1, 2, dtype=torch.bool),
        correspondence_projection_grid=torch.tensor(
            [[[[ -1.0, -1.0]], [[1.0, -1.0]]]]
        ),
        correspondence_view_validity=torch.ones(1, 2, 1, dtype=torch.bool),
        correspondence_point_validity=torch.ones(1, 1, dtype=torch.bool),
        correspondence_point_confidence=torch.ones(1, 1),
        correspondence_view_support=torch.ones(1, 2, 1),
    )

    torch.testing.assert_close(output.fused_features, inputs["mosaic_features"])
    assert float(output.metrics["runtime_active_query_fraction"]) == 0.0
    assert float(output.metrics["correspondence_positive_pairs"]) == 2.0
    assert float(output.metrics["correspondence_loss"]) > 0.0


def test_max_mask_pooling_preserves_small_object_correspondence_tokens():
    inputs = _inputs()
    inputs["target_masks"].zero_()


    inputs["target_masks"][:, :, :, 3:5, 3:5] = 1.0
    teacher = {
        "supervision_mask_validity": torch.ones(1, 2, dtype=torch.bool),
        "correspondence_projection_grid": torch.tensor(
            [[[[ -0.75, -0.75]], [[-0.75, -0.75]]]]
        ),
        "correspondence_view_validity": torch.ones(
            1, 2, 1, dtype=torch.bool
        ),
        "correspondence_point_validity": torch.ones(
            1, 1, dtype=torch.bool
        ),
        "correspondence_point_confidence": torch.ones(1, 1),
        "correspondence_view_support": torch.ones(1, 2, 1),
    }

    bilinear = _module()
    bilinear_output = bilinear(**inputs, **teacher)
    assert float(bilinear_output.metrics["active_query_fraction"]) == 0.0
    assert float(
        bilinear_output.metrics["correspondence_positive_pairs"]
    ) == 0.0

    occupancy_preserving = TargetCentricEpipolarFusion(
        hidden_dim=8,
        attention_dim=8,
        num_heads=2,
        epipolar_threshold_px=20.0,
        geometry_temperature_px=4.0,
        max_candidates=4,
        mask_pooling_mode="max",
    )
    preserved_output = occupancy_preserving(**inputs, **teacher)
    assert float(preserved_output.metrics["active_query_fraction"]) > 0.0
    assert float(
        preserved_output.metrics["correspondence_positive_pairs"]
    ) == 2.0
    assert float(
        preserved_output.metrics["correspondence_positive_candidate_fraction"]
    ) == 1.0


def test_residual_trust_region_caps_per_sample_relative_rms():
    module = TargetCentricEpipolarFusion(
        hidden_dim=8,
        attention_dim=8,
        num_heads=2,
        epipolar_threshold_px=20.0,
        geometry_temperature_px=4.0,
        max_candidates=4,
        max_relative_residual=0.01,
    )
    with torch.no_grad():
        module.output_projection.weight.fill_(10.0)
    inputs = _inputs()
    output = module(**inputs)
    feature_rms = inputs["mosaic_features"].detach().float().square().mean(
        dim=(1, 2)
    ).sqrt()
    residual_rms = output.residual.detach().float().square().mean(
        dim=(1, 2)
    ).sqrt()
    assert bool((residual_rms <= 0.01001 * feature_rms).all())
    assert float(output.metrics["residual_cap_active_fraction"]) == 1.0


def test_robotwin_split_then_merge_preserves_native_crop_placement():
    features = torch.randn(2, 18 * 16, 4)
    views, native_sizes = split_flux2_mosaic_features(
        features,
        image_height=288,
        image_width=256,
        num_views=3,
        view_layout="robotwin",
        output_size=(12, 16),
    )
    assert tuple(views.shape) == (2, 3, 12, 16, 4)
    assert native_sizes[0].tolist() == [[12, 16], [6, 8], [6, 8]]

    delta = torch.zeros_like(views)
    delta[:, 0].fill_(1.0)
    delta[:, 1].fill_(2.0)
    delta[:, 2].fill_(3.0)
    merged = merge_flux2_mosaic_feature_deltas(
        delta,
        image_height=288,
        image_width=256,
        num_views=3,
        view_layout="robotwin",
        native_feature_sizes=native_sizes,
    ).reshape(2, 18, 16, 4)
    torch.testing.assert_close(merged[:, :12], torch.ones_like(merged[:, :12]))
    torch.testing.assert_close(merged[:, 12:, :8], 2.0 * torch.ones_like(merged[:, 12:, :8]))
    torch.testing.assert_close(merged[:, 12:, 8:], 3.0 * torch.ones_like(merged[:, 12:, 8:]))


def test_imagewam_context_uses_only_current_endpoint_and_mask_dropout_gate():
    model = object.__new__(ImageWAM)
    nn.Module.__init__(model)
    model.device = torch.device("cpu")
    model.cross_view_fusion_enabled = True
    model.cross_view_fusion_module = _module()
    model.cross_view_fusion_config = {
        "enabled": True,
        "block_type": "single",
        "layer": 9,
        "view_layout": "horizontal",
        "view_feature_size": [2, 2],
    }
    masks = torch.zeros(1, 2, 2, 1, 32, 32)
    masks[:, :, 0, :, :16] = 1.0
    masks[:, :, 1, :, 16:] = 1.0
    intrinsics = torch.eye(3).view(1, 1, 1, 3, 3).expand(
        1, 2, 2, -1, -1
    ).clone()
    extrinsics = torch.eye(4).view(1, 1, 1, 4, 4).expand(
        1, 2, 2, -1, -1
    ).clone()
    extrinsics[:, 1, :, 0, 3] = -0.1
    context = model._build_cross_view_fusion_context(
        source_image=torch.randn(1, 3, 32, 64),
        target_masks=masks,
        target_mask_valid=torch.ones(1, 2, 2, dtype=torch.bool),
        target_mask_confidence=torch.ones(1, 2, 2),
        camera_intrinsics_cv=intrinsics,
        world_to_camera_cv=extrinsics,
        view_valid=torch.ones(1, 2, 2, dtype=torch.bool),
        camera_image_size=torch.full((1, 2, 2, 2), 32),
        mask_prompt_present=torch.tensor([False]),
        strict=True,
    )
    assert context is not None
    torch.testing.assert_close(context["target_masks"], masks[:, :, 0])
    assert not bool(context["mask_validity"].any())


def test_libero_and_robotwin_cross_view_configs_are_causal_and_calibrated():
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        libero = compose(
            config_name="train",
            overrides=[
                "task=libero_flux2_klein_4b_mask_epipolar_fusion_smoke_imagewam"
            ],
        )
        robotwin = compose(
            config_name="train",
            overrides=[
                "task=robotwin_flux2_klein_4b_mask_epipolar_fusion_clean_imagewam"
            ],
        )
        libero_v2 = compose(
            config_name="train",
            overrides=[
                "task=libero_flux2_klein_4b_mask_epipolar_correspondence_smoke_imagewam"
            ],
        )
        robotwin_v2 = compose(
            config_name="train",
            overrides=[
                "task=robotwin_flux2_klein_4b_mask_epipolar_correspondence_clean_imagewam"
            ],
        )
    for config in (libero, robotwin):
        assert config.model.mask_enabled is True
        assert config.model.cross_view_fusion.enabled is True
        assert config.model.cross_view_fusion.block_type == "single"
        assert config.model.cross_view_fusion.layer == 9
        assert config.data.train.processor.mask_required is True
        assert config.data.train.processor.geometry_required is True
    assert libero.model.cross_view_fusion.view_layout == "auto"
    assert robotwin.model.cross_view_fusion.view_layout == "robotwin"
    assert list(robotwin.model.cross_view_fusion.view_feature_size) == [12, 16]
    assert libero_v2.model.cross_view_fusion.fusion_type == "target_epipolar_attention_v2"
    assert list(libero_v2.model.cross_view_fusion.view_feature_size) == [16, 16]
    assert libero_v2.model.cross_view_fusion.correspondence_supervision.enabled is True
    assert (
        libero_v2.model.cross_view_fusion.correspondence_supervision.teacher_type
        == "mask_visual_hull_projection_v1"
    )
    assert robotwin_v2.model.cross_view_fusion.view_layout == "robotwin"
    assert list(robotwin_v2.model.cross_view_fusion.view_feature_size) == [12, 16]
