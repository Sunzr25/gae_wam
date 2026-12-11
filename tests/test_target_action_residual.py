import inspect

import pytest
import torch
import torch.nn.functional as F

from gae_wam.models.backbones.target_action_residual import (
    TargetActionResidualExpert,
)


def _expert(
    *,
    action_dim=7,
    cap=0.05,
    conditional_minus_null=False,
    geometry_contrast=False,
    residual_math_version="legacy_v1",
):
    return TargetActionResidualExpert(
        base_hidden_dim=16,
        target_token_dim=12,
        action_dim=action_dim,
        hidden_dim=16,
        num_layers=2,
        num_heads=4,
        residual_cap_fraction=cap,
        base_rms_floor=1e-3,
        conditional_minus_null_enabled=conditional_minus_null,
        geometry_contrast_enabled=geometry_contrast,
        residual_math_version=residual_math_version,
    )


def _inputs(*, action_dim=7, requires_grad=False):
    return {
        "base_action_hidden": torch.randn(
            2, 5, 16, requires_grad=requires_grad
        ),
        "current_target_tokens": torch.randn(
            2, 4, 12, requires_grad=requires_grad
        ),
        "base_action": torch.randn(2, 5, action_dim),
        "gate": torch.ones(2),
        "current_reference": torch.randn(2, 4, 3),
        "agent_position_world": torch.randn(2, 3),
        "timestep": torch.tensor([0.2, 0.7]),
    }


@pytest.mark.parametrize("action_dim", [7, 14])
def test_zero_initialized_head_is_an_exact_noop(action_dim):
    torch.manual_seed(3)
    expert = _expert(action_dim=action_dim).eval()
    inputs = _inputs(action_dim=action_dim)

    output = expert(**inputs)

    assert torch.count_nonzero(output.residual_raw) == 0
    assert torch.equal(output.action, inputs["base_action"])
    assert output.utility_logit.shape == (2,)
    assert output.utility_prob.shape == (2,)
    assert bool(((0.0 <= output.utility_prob) & (output.utility_prob <= 1.0)).all())


def test_zero_initialized_head_first_backward_has_only_finite_gradients():
    torch.manual_seed(31)
    expert = _expert()
    inputs = _inputs()
    target_action = torch.randn_like(inputs["base_action"])
    utility_target = torch.tensor([0.0, 1.0])

    output = expert(**inputs)
    loss = F.mse_loss(output.action, target_action) + F.binary_cross_entropy_with_logits(
        output.utility_logit, utility_target
    )
    loss.backward()

    missing = []
    nonfinite = []
    for name, parameter in expert.named_parameters():
        if parameter.grad is None:
            missing.append(name)
        elif not bool(torch.isfinite(parameter.grad).all()):
            nonfinite.append(name)
    assert not missing, missing
    assert not nonfinite, nonfinite


def test_gate_zero_is_bitwise_fallback_after_residual_head_learns():
    torch.manual_seed(5)
    expert = _expert().eval()
    with torch.no_grad():
        expert.residual_head.weight.fill_(0.1)
        expert.residual_head.bias.fill_(0.2)
    inputs = _inputs()
    inputs["gate"] = torch.tensor([0.0, 0.5])

    output = expert(**inputs)

    assert torch.equal(output.action[0], inputs["base_action"][0])
    assert torch.count_nonzero(output.residual_gated[0]) == 0
    assert not torch.equal(output.action[1], inputs["base_action"][1])


def test_sample_level_residual_rms_is_capped_at_five_percent():
    expert = _expert(cap=0.05).eval()
    with torch.no_grad():
        expert.residual_head.weight.zero_()
        expert.residual_head.bias.fill_(10.0)
    inputs = _inputs()
    inputs["base_action"] = torch.stack(
        (torch.ones(5, 7), torch.full((5, 7), 2.0))
    )

    output = expert(**inputs)
    residual_rms = output.residual_capped.float().square().mean((1, 2)).sqrt()
    expected_limit = torch.tensor([0.05, 0.10])

    torch.testing.assert_close(residual_rms, expected_limit, atol=1e-6, rtol=1e-5)
    assert output.cap_saturated.tolist() == [True, True]
    assert bool((output.cap_scale < 1.0).all())


def test_residual_cap_ignores_and_zeroes_padded_action_entries():
    expert = _expert(cap=0.05)
    residual = torch.ones(1, 4, 2)
    base = torch.ones_like(residual)
    valid = torch.tensor(
        [[[True, True], [True, True], [False, False], [False, False]]]
    )

    residual[:, 2:] = 1_000.0
    base[:, 2:] = 2_000.0

    capped, scale, saturated = expert.cap_residual(
        residual, base, action_valid_mask=valid
    )

    torch.testing.assert_close(scale, torch.tensor([0.05]))
    torch.testing.assert_close(capped[:, :2], torch.full((1, 2, 2), 0.05))
    assert torch.count_nonzero(capped[:, 2:]) == 0
    assert saturated.tolist() == [True]


def test_conditional_minus_null_cancels_base_only_residual_exactly():
    torch.manual_seed(53)
    legacy = _expert().eval()
    conditional = _expert(conditional_minus_null=True).eval()
    conditional.load_state_dict(legacy.state_dict(), strict=True)
    with torch.no_grad():
        legacy.residual_head.weight.normal_(std=0.1)
        legacy.residual_head.bias.fill_(0.2)
        conditional.load_state_dict(legacy.state_dict(), strict=True)
    inputs = _inputs()
    inputs["current_target_valid"] = torch.zeros(2, 4, dtype=torch.bool)

    legacy_output = legacy(**inputs)
    conditional_output = conditional(**inputs)

    assert torch.count_nonzero(legacy_output.residual_raw) > 0
    assert torch.count_nonzero(conditional_output.residual_raw) == 0
    assert torch.equal(conditional_output.action, inputs["base_action"])
    torch.testing.assert_close(
        conditional_output.conditioned_residual_raw,
        conditional_output.null_residual_raw,
        rtol=0.0,
        atol=0.0,
    )


def test_conditional_minus_null_keeps_target_path_trainable_and_caps_delta():
    torch.manual_seed(59)
    expert = _expert(conditional_minus_null=True, cap=0.05)
    with torch.no_grad():
        expert.residual_head.weight.normal_(std=1.0)
        expert.residual_head.bias.fill_(0.4)
    inputs = _inputs(requires_grad=True)
    output = expert(**inputs)
    base_limit = 0.05 * inputs["base_action"].float().square().mean((1, 2)).sqrt()
    residual_rms = output.residual_capped.float().square().mean((1, 2)).sqrt()

    assert bool((residual_rms <= base_limit + 1e-6).all())
    assert torch.count_nonzero(output.residual_raw) > 0
    output.residual_capped.square().mean().backward()
    assert inputs["base_action_hidden"].grad is None
    assert inputs["current_target_tokens"].grad is not None
    assert float(inputs["current_target_tokens"].grad.abs().sum()) > 0.0


def test_conditional_switch_does_not_change_checkpoint_schema():
    legacy = _expert()
    conditional = _expert(conditional_minus_null=True)

    assert legacy.state_dict().keys() == conditional.state_dict().keys()
    conditional.load_state_dict(legacy.state_dict(), strict=True)


def test_geometry_contrast_is_exactly_zero_without_explicit_geometry():
    torch.manual_seed(67)
    expert = _expert(
        conditional_minus_null=True,
        geometry_contrast=True,
        residual_math_version="fp32_delta_v2",
    ).eval()
    with torch.no_grad():
        expert.residual_head.weight.normal_(std=0.02)
    inputs = _inputs()
    inputs["current_reference"] = torch.zeros(2, 4, 3)
    inputs.pop("agent_position_world")

    output = expert(**inputs)

    assert torch.count_nonzero(output.residual_raw) == 0
    assert torch.equal(output.action, inputs["base_action"])


def test_geometry_contrast_forces_reference_dependent_residual():
    torch.manual_seed(73)
    expert = _expert(
        conditional_minus_null=True,
        geometry_contrast=True,
        residual_math_version="fp32_delta_v2",
    ).eval()
    with torch.no_grad():
        expert.residual_head.weight.normal_(std=0.02)
    inputs = _inputs()
    first = expert(**inputs).residual_raw
    inputs["current_reference"] = inputs["current_reference"] + torch.tensor(
        [0.3, -0.2, 0.1]
    )
    second = expert(**inputs).residual_raw

    assert not torch.equal(first, second)
    assert float((first - second).abs().max()) > 0.0


def test_geometry_contrast_is_agent_frame_translation_invariant():
    torch.manual_seed(79)
    expert = _expert(
        conditional_minus_null=True,
        geometry_contrast=True,
        residual_math_version="fp32_delta_v2",
    ).eval()
    with torch.no_grad():
        expert.residual_head.weight.normal_(std=0.02)
    inputs = _inputs()
    first = expert(**inputs).residual_raw
    translation = torch.tensor([4.0, -3.0, 1.5])
    inputs["current_reference"] = inputs["current_reference"] + translation
    inputs["agent_position_world"] = (
        inputs["agent_position_world"] + translation
    )
    second = expert(**inputs).residual_raw

    torch.testing.assert_close(first, second, rtol=1e-5, atol=1e-7)


def test_geometry_contrast_ignores_nonfinite_invalid_tokens_and_references():
    torch.manual_seed(83)
    expert = _expert(
        conditional_minus_null=True,
        geometry_contrast=True,
        residual_math_version="fp32_delta_v2",
    ).eval()
    with torch.no_grad():
        expert.residual_head.weight.normal_(std=0.02)
    clean = _inputs()
    valid = torch.tensor(
        [[True, False, False, False], [False, False, False, False]]
    )
    clean["current_target_valid"] = valid
    clean["current_target_tokens"] = torch.where(
        valid[..., None],
        clean["current_target_tokens"],
        torch.zeros_like(clean["current_target_tokens"]),
    )
    clean["current_reference"] = torch.where(
        valid[..., None],
        clean["current_reference"],
        torch.zeros_like(clean["current_reference"]),
    )
    poisoned = dict(clean)
    poisoned["current_target_tokens"] = clean["current_target_tokens"].clone()
    poisoned["current_reference"] = clean["current_reference"].clone()
    poisoned["current_target_tokens"][~valid] = float("nan")
    poisoned["current_reference"][~valid] = float("nan")

    clean_output = expert(**clean)
    poisoned_output = expert(**poisoned)

    assert torch.isfinite(poisoned_output.residual_raw).all()
    torch.testing.assert_close(
        poisoned_output.residual_raw,
        clean_output.residual_raw,
        rtol=0.0,
        atol=0.0,
    )
    assert torch.count_nonzero(poisoned_output.residual_raw[1]) == 0


def test_geometry_contrast_has_no_residual_without_a_valid_agent_anchor():
    torch.manual_seed(89)
    expert = _expert(
        action_dim=14,
        conditional_minus_null=True,
        geometry_contrast=True,
        residual_math_version="fp32_delta_v2",
    ).eval()
    with torch.no_grad():
        expert.residual_head.weight.normal_(std=0.02)
    inputs = _inputs(action_dim=14)
    inputs["agent_position_world"] = torch.randn(2, 2, 3)
    inputs["agent_position_valid"] = torch.zeros(2, 2, dtype=torch.bool)

    output = expert(**inputs)

    assert torch.count_nonzero(output.residual_raw) == 0
    assert torch.equal(output.action, inputs["base_action"])


def test_geometry_contrast_closes_a_falsely_valid_nonfinite_condition():
    torch.manual_seed(91)
    expert = _expert(
        conditional_minus_null=True,
        geometry_contrast=True,
        residual_math_version="fp32_delta_v2",
    ).eval()
    with torch.no_grad():
        expert.residual_head.weight.normal_(std=0.02)
    inputs = _inputs()
    inputs["current_target_valid"] = torch.tensor(
        [[True, False, False, False], [True, False, False, False]]
    )
    inputs["current_target_tokens"][:, 0] = float("nan")

    output = expert(**inputs)

    assert torch.isfinite(output.residual_raw).all()
    assert torch.count_nonzero(output.residual_raw) == 0
    assert torch.equal(output.action, inputs["base_action"])


def test_geometry_contrast_backpropagates_to_xyz_and_keeps_fixed_graph():
    torch.manual_seed(97)
    expert = _expert(
        conditional_minus_null=True,
        geometry_contrast=True,
        residual_math_version="fp32_delta_v2",
    )
    with torch.no_grad():
        expert.residual_head.weight.normal_(std=0.02)
    inputs = _inputs(requires_grad=True)
    inputs["current_reference"].requires_grad_(True)
    output = expert(**inputs)

    (
        output.residual_raw.square().mean()
        + output.utility_logit.sum() * 0.0
    ).backward()

    assert inputs["base_action_hidden"].grad is None
    assert inputs["current_target_tokens"].grad is not None
    assert float(inputs["current_target_tokens"].grad.abs().sum()) > 0.0
    assert inputs["current_reference"].grad is not None
    assert float(inputs["current_reference"].grad.abs().sum()) > 0.0
    missing = [
        name
        for name, parameter in expert.named_parameters()
        if parameter.grad is None
    ]
    assert not missing, missing


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA BF16 required")
def test_geometry_increment_survives_bf16_common_output_bias():
    expert = _expert(
        conditional_minus_null=True,
        geometry_contrast=True,
        residual_math_version="fp32_delta_v2",
    ).to(device="cuda", dtype=torch.bfloat16)
    first = expert.relative_geometry_projection[0]
    second = expert.relative_geometry_projection[2]
    with torch.no_grad():
        first.weight.zero_()
        first.bias.zero_()
        second.weight.zero_()
        second.bias.fill_(8192.0)
        for index in range(3):
            first.weight[index, index] = 1.0
            second.weight[index, index] = 1.0
    coordinates = torch.tensor(
        [[[0.25, -0.5, 0.75]]], device="cuda", dtype=torch.bfloat16
    )

    with torch.autocast("cuda", dtype=torch.bfloat16):
        naive = expert.relative_geometry_projection(coordinates) - (
            expert.relative_geometry_projection(torch.zeros_like(coordinates))
        )
        stable = expert._project_geometry_increment(coordinates)


    assert torch.count_nonzero(naive) == 0
    assert torch.isfinite(stable).all()
    assert torch.count_nonzero(stable) > 0


def test_geometry_contrast_requires_conditional_pair():
    with pytest.raises(ValueError, match="requires"):
        _expert(geometry_contrast=True)


def test_geometry_contrast_requires_fp32_delta_math():
    with pytest.raises(ValueError, match="fp32_delta_v2"):
        _expert(
            conditional_minus_null=True,
            geometry_contrast=True,
            residual_math_version="legacy_v1",
        )


def test_conditional_minus_null_keeps_every_parameter_in_backward_graph():
    torch.manual_seed(61)
    expert = _expert(conditional_minus_null=True)
    inputs = _inputs()
    target_action = torch.randn_like(inputs["base_action"])

    output = expert(**inputs)
    loss = F.mse_loss(output.action, target_action)


    loss = loss + output.utility_logit.sum() * 0.0
    loss.backward()

    missing = [
        name
        for name, parameter in expert.named_parameters()
        if parameter.grad is None
    ]
    nonfinite = [
        name
        for name, parameter in expert.named_parameters()
        if parameter.grad is not None
        and not bool(torch.isfinite(parameter.grad).all())
    ]
    assert not missing, missing
    assert not nonfinite, nonfinite


def test_target_branch_detaches_base_hidden_but_trains_target_and_heads():
    torch.manual_seed(7)
    expert = _expert()
    with torch.no_grad():
        expert.residual_head.weight.normal_(std=0.02)
    inputs = _inputs(requires_grad=True)

    output = expert(**inputs)
    loss = output.residual_capped.square().mean() + output.utility_logit.mean()
    loss.backward()

    assert inputs["base_action_hidden"].grad is None
    assert inputs["current_target_tokens"].grad is not None
    assert float(inputs["current_target_tokens"].grad.norm()) > 0.0
    assert expert.residual_head.weight.grad is not None
    assert expert.utility_head[-1].weight.grad is not None


def test_utility_loss_cannot_update_residual_or_target_trunk():
    torch.manual_seed(71)
    expert = _expert()
    inputs = _inputs(requires_grad=True)

    output = expert(**inputs)
    output.utility_logit.sum().backward()

    assert inputs["base_action_hidden"].grad is None
    assert inputs["current_target_tokens"].grad is None
    assert expert.utility_head[-1].weight.grad is not None
    assert expert.base_projection[1].weight.grad is None
    assert expert.target_projection[1].weight.grad is None
    assert expert.residual_head.weight.grad is None


def test_residual_cap_does_not_backpropagate_through_base_action_scale():
    expert = _expert()
    with torch.no_grad():
        expert.residual_head.weight.normal_(std=0.02)
    inputs = _inputs()
    inputs["base_action"] = inputs["base_action"].requires_grad_(True)

    output = expert(**inputs)
    output.residual_capped.square().mean().backward()

    assert inputs["base_action"].grad is None


def test_all_invalid_current_tokens_remain_finite():
    expert = _expert().eval()
    inputs = _inputs()
    inputs["current_target_valid"] = torch.tensor(
        [[False, False, False, False], [True, False, True, False]]
    )

    output = expert(**inputs)

    for value in (
        output.action,
        output.residual_raw,
        output.utility_logit,
        output.utility_prob,
    ):
        assert torch.isfinite(value).all()


def test_robotwin_14d_uses_nearest_valid_bimanual_anchor():
    expert = _expert(action_dim=14).eval()
    reference = torch.tensor(
        [
            [[9.0, 0.0, 0.0], [9.5, 0.0, 0.0], [9.0, 0.5, 0.0], [9.5, 0.5, 0.0]],
            [[9.0, 0.0, 0.0], [9.5, 0.0, 0.0], [9.0, 0.5, 0.0], [9.5, 0.5, 0.0]],
        ]
    )
    anchors = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        ]
    )
    anchor_valid = torch.tensor([[True, True], [False, False]])
    target_valid = torch.ones(2, 4, dtype=torch.bool)

    relative = expert._relative_geometry(
        current_reference=reference,
        agent_position_world=anchors,
        agent_position_valid=anchor_valid,
        current_target_valid=target_valid,
        batch_size=2,
        num_tokens=4,
        device=reference.device,
        dtype=reference.dtype,
    )
    torch.testing.assert_close(relative[0], reference[0] - anchors[0, 1])
    torch.testing.assert_close(relative[1], torch.zeros_like(reference[1]))

    inputs = _inputs(action_dim=14)
    inputs["current_reference"] = reference
    inputs["agent_position_world"] = anchors
    inputs["agent_position_valid"] = anchor_valid
    output = expert(**inputs)
    assert output.action.shape == (2, 5, 14)
    assert torch.isfinite(output.action).all()
    assert torch.isfinite(output.utility_logit).all()


def test_geometry_contrast_preserves_sub_bfloat16_bimanual_coordinates():
    expert = _expert(
        action_dim=14,
        conditional_minus_null=True,
        geometry_contrast=True,
        residual_math_version="fp32_delta_v2",
    ).eval()


    reference = torch.tensor([[[1.001, 0.0, 0.0]]], dtype=torch.float32)
    anchors = torch.tensor(
        [[[1.000, 0.0, 0.0], [2.000, 0.0, 0.0]]], dtype=torch.float32
    )
    assert reference.to(torch.bfloat16)[0, 0, 0].item() == anchors.to(
        torch.bfloat16
    )[0, 0, 0].item()

    relative = expert._relative_geometry(
        current_reference=reference,
        agent_position_world=anchors,
        agent_position_valid=torch.tensor([[True, True]]),
        current_target_valid=torch.tensor([[True]]),
        batch_size=1,
        num_tokens=1,
        device=reference.device,
        dtype=torch.bfloat16,
        preserve_fp32=True,
    )

    assert relative.dtype == torch.float32
    torch.testing.assert_close(
        relative,
        torch.tensor([[[0.001, 0.0, 0.0]]]),
        atol=1e-7,
        rtol=0.0,
    )


def test_from_config_uses_v51_flat_contract():
    expert = TargetActionResidualExpert.from_config(
        {
            "target_action_residual_hidden_dim": 24,
            "target_action_residual_num_layers": 1,
            "target_action_residual_num_heads": 3,
            "target_action_residual_cap_fraction": 0.04,
            "target_action_residual_base_rms_floor": 0.002,
            "target_action_conditional_minus_null_enabled": True,
            "target_action_geometry_contrast_enabled": True,
            "target_action_residual_math_version": "fp32_delta_v2",
        },
        base_hidden_dim=16,
        target_token_dim=12,
        action_dim=14,
    )

    assert expert.hidden_dim == 24
    assert expert.num_layers == 1
    assert expert.num_heads == 3
    assert expert.action_dim == 14
    assert expert.residual_cap_fraction == 0.04
    assert expert.base_rms_floor == 0.002
    assert expert.conditional_minus_null_enabled is True
    assert expert.geometry_contrast_enabled is True
    assert expert.residual_math_version == "fp32_delta_v2"


def test_public_forward_accepts_current_tokens_only():
    parameters = inspect.signature(TargetActionResidualExpert.forward).parameters
    assert "current_target_tokens" in parameters
    assert "future_tokens" not in parameters

    expert = _expert()
    with pytest.raises(TypeError):
        expert(**_inputs(), future_tokens=torch.randn(2, 4, 12))


def test_rejects_invalid_action_dimension_and_gate_shape():
    expert = _expert()
    inputs = _inputs()
    inputs["base_action"] = torch.randn(2, 5, 14)
    with pytest.raises(ValueError, match="action dimension"):
        expert(**inputs)

    inputs = _inputs()
    inputs["gate"] = torch.ones(2, 2, 2)
    with pytest.raises(ValueError, match="gate must be"):
        expert(**inputs)
