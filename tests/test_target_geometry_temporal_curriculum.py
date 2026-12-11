import pytest
import torch

from gae_wam.models.backbones.target_geometry import (
    TargetGeometryLoss,
    TargetGeometryModule,
    TargetModuleOutput,
    project_world_to_views,
)


NUM_TOKENS = 4
INPUT_DIM = 16
TEXT_DIM = 12


def _cameras(batch: int, views: int = 2, height: int = 80, width: int = 100):
    intrinsic = torch.tensor(
        [
            [80.0, 0.0, width / 2],
            [0.0, 80.0, height / 2],
            [0.0, 0.0, 1.0],
        ]
    )
    intrinsic = intrinsic.view(1, 1, 3, 3).expand(
        batch, views, -1, -1
    ).clone()
    world_to_camera = torch.eye(4).view(1, 1, 4, 4).expand(
        batch, views, -1, -1
    ).clone()
    camera_x = torch.linspace(-0.1, 0.1, views)
    world_to_camera[:, :, 0, 3] = -camera_x
    image_size = torch.tensor((height, width)).view(1, 1, 2).expand(
        batch, views, -1
    ).clone()
    return intrinsic, world_to_camera, image_size


def _inputs(batch: int = 1, views: int = 2):
    features = torch.zeros(batch, views, 6, 8, INPUT_DIM)
    text = torch.zeros(batch, TEXT_DIM)
    intrinsic, transform, size = _cameras(batch=batch, views=views)
    valid = torch.ones(batch, views, dtype=torch.bool)
    return features, text, intrinsic, transform, valid, size


def _module(**overrides) -> TargetGeometryModule:
    config = {
        "mode": "target_3d",
        "num_tokens": NUM_TOKENS,
        "token_dim": 32,
        "num_refine_layers": 0,
        "predict_future_tokens": False,
        "mask_projection_aux": False,
        "workspace_center": (0.0, 0.0, 0.5),
        "workspace_anchor_radius": 0.0,
        "attention_token_offset_scale": 0.0,
        "temporal_reference_mode": "fuse",
        "temporal_previous_max_weight": 0.35,
    }
    config.update(overrides)
    return TargetGeometryModule(INPUT_DIM, TEXT_DIM, config)


def _observed_reference(batch: int) -> torch.Tensor:
    return torch.tensor([0.0, 0.0, 1.0]).view(1, 1, 3).expand(
        batch, NUM_TOKENS, 3
    ).clone()


def _patch_attention_and_triangulation(
    module: TargetGeometryModule,
    inputs,
    *,
    current_valid: bool,
) -> torch.Tensor:
    batch = inputs[0].shape[0]
    observed = _observed_reference(batch)
    _, observed_grid, _ = project_world_to_views(
        observed,
        inputs[2],
        inputs[3],
        inputs[5],
    )
    observed_centers = (observed_grid + 1.0) * 0.5
    module._attention_centers = lambda probabilities: observed_centers.to(
        device=probabilities.device,
        dtype=probabilities.dtype,
    )
    if current_valid:
        module._initial_3d_reference = lambda *args, **kwargs: (
            observed.clone(),
            torch.full((batch, NUM_TOKENS), 2.0),
        )
    else:
        module._initial_3d_reference = lambda *args, **kwargs: (
            torch.full((batch, NUM_TOKENS, 3), -100.0),
            torch.full((batch, NUM_TOKENS), 2.0),
        )
    return observed


def _curriculum_module(
    *,
    current_only: float,
    both_valid: float,
    bridge: float,
    history_confidence: bool = True,
    noise_std: float = 0.0,
    noise_max: float = 0.0,
    seed: int = 17,
) -> TargetGeometryModule:
    return _module(
        temporal_bridge_curriculum_enabled=True,
        temporal_curriculum_current_only_fraction=current_only,
        temporal_curriculum_both_valid_fraction=both_valid,
        temporal_curriculum_bridge_fraction=bridge,
        temporal_curriculum_seed=seed,
        temporal_curriculum_history_age=1.0,
        temporal_history_confidence_enabled=history_confidence,
        temporal_state_noise_std=noise_std,
        temporal_state_noise_max=noise_max,
    ).train()


@pytest.mark.parametrize(
    ("fractions", "expected_curriculum_key", "expected_state_key"),
    (
        ((1.0, 0.0, 0.0), "temporal_curriculum_current_only", "temporal_current_only"),
        ((0.0, 1.0, 0.0), "temporal_curriculum_both_valid", "temporal_both_valid"),
        ((0.0, 0.0, 1.0), "temporal_curriculum_bridge", "temporal_history_bridge"),
    ),
)
def test_curriculum_can_force_each_exact_temporal_state(
    fractions,
    expected_curriculum_key,
    expected_state_key,
) -> None:
    module = _curriculum_module(
        current_only=fractions[0],
        both_valid=fractions[1],
        bridge=fractions[2],
    )
    inputs = _inputs()
    observed = _patch_attention_and_triangulation(
        module, inputs, current_valid=True
    )

    output = module(
        *inputs,
        simulate_previous_state=True,
        training_step=41,
    )

    assert output.auxiliary[expected_curriculum_key].all()
    assert output.auxiliary[expected_state_key].all()
    assert output.auxiliary["temporal_curriculum_eligible"].all()
    assert not output.auxiliary["temporal_curriculum_uncovered"].any()
    assert output.auxiliary["current_reference_geometry_valid"].all()

    if expected_state_key == "temporal_current_only":
        assert output.auxiliary["current_triangulation_valid"].all()
        assert not output.auxiliary["temporal_previous_valid"].any()
        torch.testing.assert_close(output.current_reference, observed)
    elif expected_state_key == "temporal_both_valid":
        assert output.auxiliary["current_triangulation_valid"].all()
        assert output.auxiliary["temporal_previous_valid"].all()
        assert (
            output.auxiliary["temporal_previous_weight"]
            <= module.temporal_previous_max_weight + 1e-6
        ).all()
        torch.testing.assert_close(output.current_reference, observed)
    else:
        assert not output.auxiliary["current_triangulation_valid"].any()
        assert output.auxiliary["triangulation_fallback"].all()
        assert output.auxiliary["temporal_previous_valid"].all()
        torch.testing.assert_close(output.current_reference, observed)
        torch.testing.assert_close(
            output.auxiliary["target_kv_confidence"],
            torch.ones(1, NUM_TOKENS),
        )
        assert output.auxiliary["target_kv_history_confidence_used"].all()


def test_curriculum_matches_requested_ratios_on_valid_rows() -> None:
    batch = 512
    expected = {
        "temporal_curriculum_current_only": 0.15,
        "temporal_curriculum_both_valid": 0.20,
        "temporal_curriculum_bridge": 0.65,
    }
    module = _curriculum_module(
        current_only=expected["temporal_curriculum_current_only"],
        both_valid=expected["temporal_curriculum_both_valid"],
        bridge=expected["temporal_curriculum_bridge"],
        seed=123,
    )
    inputs = _inputs(batch=batch)
    _patch_attention_and_triangulation(module, inputs, current_valid=True)

    output = module(
        *inputs,
        simulate_previous_state=True,
        training_step=99,
    )

    type_masks = [output.auxiliary[key] for key in expected]
    assert output.auxiliary["temporal_curriculum_eligible"].all()
    assert torch.stack(type_masks).sum(dim=0).eq(1).all()
    for key, requested_fraction in expected.items():
        actual_fraction = float(output.auxiliary[key].float().mean())
        assert actual_fraction == pytest.approx(requested_fraction, abs=0.05)


def test_workspace_fallback_is_never_promoted_to_valid_bridge_history() -> None:
    module = _curriculum_module(
        current_only=0.0,
        both_valid=0.0,
        bridge=1.0,
    )
    inputs = _inputs()
    _patch_attention_and_triangulation(module, inputs, current_valid=False)

    output = module(
        *inputs,
        simulate_previous_state=True,
        training_step=5,
    )

    assert torch.isfinite(output.current_reference).all()
    assert not output.auxiliary["temporal_curriculum_eligible"].any()
    assert output.auxiliary["temporal_curriculum_uncovered"].all()
    assert not output.auxiliary["temporal_curriculum_bridge"].any()
    assert not output.auxiliary["temporal_previous_valid"].any()
    assert not output.auxiliary["temporal_history_bridge"].any()
    assert not output.auxiliary["current_reference_geometry_valid"].any()


def _previous_output(
    reference: torch.Tensor,
    *,
    age: float | None = None,
) -> TargetModuleOutput:
    batch = reference.shape[0]
    auxiliary = {
        "current_reference_geometry_valid": torch.ones(
            batch, NUM_TOKENS, dtype=torch.bool
        )
    }
    if age is not None:
        auxiliary["temporal_history_age"] = torch.full(
            (batch, NUM_TOKENS), age
        )
    return TargetModuleOutput(
        current_tokens=torch.zeros(batch, NUM_TOKENS, 32),
        current_reference=reference,
        current_uncertainty=torch.ones(batch, NUM_TOKENS, 3),
        current_visibility=torch.ones(batch, NUM_TOKENS),
        auxiliary=auxiliary,
    )


def test_historical_default_keeps_fixed_fallback_confidence() -> None:
    module = _module().eval()
    inputs = _inputs()
    observed = _patch_attention_and_triangulation(
        module, inputs, current_valid=False
    )

    output = module(
        *inputs,
        previous_target_state=_previous_output(observed),
    )

    assert module.temporal_bridge_curriculum_enabled is False
    assert module.temporal_history_confidence_enabled is False
    assert output.auxiliary["temporal_history_bridge"].all()
    assert output.auxiliary["current_reference_geometry_valid"].all()
    torch.testing.assert_close(output.current_reference, observed)
    torch.testing.assert_close(
        output.auxiliary["target_kv_confidence"],
        torch.full((1, NUM_TOKENS), module.fallback_kv_confidence),
    )
    assert not output.auxiliary["target_kv_history_confidence_used"].any()


def test_bridge_propagates_history_age_and_reports_split_diagnostics() -> None:
    module = _module(temporal_history_confidence_enabled=True).eval()
    inputs = _inputs()
    observed = _patch_attention_and_triangulation(
        module, inputs, current_valid=False
    )

    output = module(
        *inputs,
        previous_target_state=_previous_output(observed, age=3.0),
    )
    diagnostics = TargetGeometryLoss().diagnostics(output)

    assert output.auxiliary["temporal_history_bridge"].all()
    torch.testing.assert_close(
        output.auxiliary["temporal_history_age"],
        torch.full((1, NUM_TOKENS), 4.0),
    )
    torch.testing.assert_close(
        diagnostics["temporal_history_bridge_fraction"], torch.tensor(1.0)
    )
    torch.testing.assert_close(
        diagnostics["temporal_both_valid_fraction"], torch.tensor(0.0)
    )
    torch.testing.assert_close(
        diagnostics["temporal_history_age_mean"], torch.tensor(4.0)
    )
    torch.testing.assert_close(
        diagnostics["temporal_fused_displacement_m"], torch.tensor(0.0)
    )
    torch.testing.assert_close(
        diagnostics["temporal_both_valid_disagreement_m"], torch.tensor(0.0)
    )
    torch.testing.assert_close(
        diagnostics["temporal_history_confidence_mean"], torch.tensor(1.0)
    )


def test_curriculum_randomness_is_repeatable_and_does_not_advance_global_rng() -> None:
    module = _curriculum_module(
        current_only=0.0,
        both_valid=1.0,
        bridge=0.0,
        noise_std=0.01,
        noise_max=0.02,
        seed=777,
    )
    inputs = _inputs(batch=2)
    observed = _patch_attention_and_triangulation(
        module, inputs, current_valid=True
    )
    global_state_before = torch.random.get_rng_state().clone()

    first = module(
        *inputs,
        simulate_previous_state=True,
        training_step=1234,
    )
    global_state_after_first = torch.random.get_rng_state().clone()
    second = module(
        *inputs,
        simulate_previous_state=True,
        training_step=1234,
    )
    global_state_after_second = torch.random.get_rng_state().clone()

    torch.testing.assert_close(global_state_before, global_state_after_first)
    torch.testing.assert_close(global_state_before, global_state_after_second)
    torch.testing.assert_close(
        first.auxiliary["temporal_previous_reference"],
        second.auxiliary["temporal_previous_reference"],
    )
    assert not torch.equal(
        first.auxiliary["temporal_previous_reference"], observed
    )


def test_curriculum_configuration_is_opt_in_and_validated() -> None:
    assert _module().temporal_bridge_curriculum_enabled is False
    with pytest.raises(ValueError, match="must sum to one"):
        _module(
            temporal_curriculum_current_only_fraction=0.1,
            temporal_curriculum_both_valid_fraction=0.1,
            temporal_curriculum_bridge_fraction=0.1,
        )
    with pytest.raises(ValueError, match="requires temporal_reference_mode=fuse"):
        _module(
            temporal_reference_mode="current",
            temporal_bridge_curriculum_enabled=True,
        )
