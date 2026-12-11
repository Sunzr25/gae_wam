from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from gae_wam.models.backbones.target_action_xyz_adapter import (
    TargetActionXYZAdapter,
)
from gae_wam.models.backbones.action_dit_flux2 import Flux2ActionHead


def _adapter(
    *,
    action_dim: int = 7,
    cap: float = 0.05,
    zero_init_output: bool = False,
) -> TargetActionXYZAdapter:
    torch.manual_seed(7)
    return TargetActionXYZAdapter(
        base_hidden_dim=16,
        action_dim=action_dim,
        adapter_dim=16,
        num_heads=4,
        workspace_scale=(0.5, 0.5, 0.5),
        coordinate_clip=4.0,
        residual_cap_fraction=cap,
        zero_init_output=zero_init_output,
    )


def _single_arm_inputs(*, batch: int = 2, horizon: int = 5, refs: int = 4):
    torch.manual_seed(11)
    return {
        "base_action_hidden": torch.randn(batch, horizon, 16),
        "current_reference": torch.randn(batch, refs, 3) * 0.05
        + torch.tensor([0.2, -0.1, 0.4]),
        "current_reference_valid": torch.ones(batch, refs, dtype=torch.bool),
        "current_reference_confidence": torch.ones(batch, refs),
        "agent_position_world": torch.zeros(batch, 3),
    }


def _frozen_head(action_dim: int) -> nn.Linear:
    torch.manual_seed(19)
    head = nn.Linear(16, action_dim, bias=False)
    head.requires_grad_(False)
    return head


def _head_actions(
    head: nn.Module,
    base_hidden: torch.Tensor,
    hidden_delta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, anchors, horizon, hidden = hidden_delta.shape
    base_action = head(base_hidden)


    candidates = torch.stack(
        [head(base_hidden + hidden_delta[:, index]) for index in range(anchors)],
        dim=1,
    )
    return base_action, candidates


def test_zero_xyz_no_valid_zero_confidence_and_zero_gate_are_exact_bypasses():
    adapter = _adapter()
    inputs = _single_arm_inputs()
    head = _frozen_head(7)

    def assert_post_head_bypass(hidden_output):
        base_action, candidates = _head_actions(
            head, inputs["base_action_hidden"], hidden_output.hidden_delta
        )
        action_output = adapter.compose_candidate_actions(
            base_action=base_action,
            candidate_action_per_anchor=candidates,
            action_anchor_index=hidden_output.action_anchor_index,
            action_route_valid=hidden_output.action_route_valid,
            diagnostics=hidden_output.diagnostics,
        )
        assert torch.equal(
            action_output.residual_raw,
            torch.zeros_like(action_output.residual_raw),
        )
        assert torch.equal(action_output.action, base_action)

    zero_xyz = dict(inputs)
    zero_xyz["current_reference"] = inputs["agent_position_world"][:, None].expand(
        -1, inputs["current_reference"].shape[1], -1
    ).clone()
    output = adapter(**zero_xyz)
    assert torch.equal(output.hidden_delta, torch.zeros_like(output.hidden_delta))
    assert_post_head_bypass(output)

    no_valid = dict(inputs)
    no_valid["current_reference_valid"] = torch.zeros_like(
        inputs["current_reference_valid"]
    )
    output = adapter(**no_valid)
    assert torch.equal(output.hidden_delta, torch.zeros_like(output.hidden_delta))
    assert_post_head_bypass(output)

    no_confidence = dict(inputs)
    no_confidence["current_reference_confidence"] = torch.zeros_like(
        inputs["current_reference_confidence"]
    )
    output = adapter(**no_confidence)
    assert torch.equal(output.hidden_delta, torch.zeros_like(output.hidden_delta))
    assert_post_head_bypass(output)

    output = adapter(**inputs)
    base_action, candidates = _head_actions(
        head, inputs["base_action_hidden"], output.hidden_delta
    )
    action_output = adapter.compose_candidate_actions(
        base_action=base_action,
        candidate_action_per_anchor=candidates,
        action_anchor_index=output.action_anchor_index,
        action_route_valid=output.action_route_valid,
        gate=0.0,
        diagnostics=output.diagnostics,
    )
    assert torch.equal(
        action_output.residual_gated,
        torch.zeros_like(action_output.residual_gated),
    )
    assert torch.equal(action_output.action, base_action)


def test_default_safe_initialization_is_a_noop_but_keeps_head_trainable():
    adapter = _adapter(zero_init_output=True)
    inputs = _single_arm_inputs()
    output = adapter(**inputs)
    assert torch.equal(output.hidden_delta, torch.zeros_like(output.hidden_delta))
    output.hidden_delta.sum().backward()
    assert adapter.hidden_projection.weight.grad is not None
    assert bool(torch.isfinite(adapter.hidden_projection.weight.grad).all())
    assert float(adapter.hidden_projection.weight.grad.abs().sum()) > 0.0


def test_xyz_has_gradient_and_one_centimeter_changes_raw_residual():
    adapter = _adapter(cap=1.0)
    inputs = _single_arm_inputs(batch=1)
    reference = inputs["current_reference"].clone().requires_grad_(True)
    output = adapter(**{**inputs, "current_reference": reference})
    output.hidden_delta.square().sum().backward()
    assert reference.grad is not None
    assert bool(torch.isfinite(reference.grad).all())
    assert float(reference.grad.abs().sum()) > 0.0

    shifted = reference.detach().clone()
    shifted[..., 0] += 0.01
    shifted_output = adapter(**{**inputs, "current_reference": shifted})
    difference = shifted_output.hidden_delta - output.hidden_delta.detach()
    assert bool(torch.isfinite(difference).all())
    assert float(difference.abs().max()) > 0.0


def test_forward_enforces_detached_base_rms_cap():
    adapter = _adapter(cap=0.05)
    inputs = _single_arm_inputs(batch=2)
    with torch.no_grad():
        adapter.hidden_projection.weight.mul_(1e5)
    hidden_output = adapter(**inputs)
    head = _frozen_head(7)
    base_action, candidates = _head_actions(
        head, inputs["base_action_hidden"], hidden_output.hidden_delta
    )
    output = adapter.compose_candidate_actions(
        base_action=base_action,
        candidate_action_per_anchor=candidates,
        action_anchor_index=hidden_output.action_anchor_index,
        action_route_valid=hidden_output.action_route_valid,
        diagnostics=hidden_output.diagnostics,
    )
    valid = torch.ones_like(base_action, dtype=torch.bool)
    capped_rms = adapter._rms(output.residual_capped, valid)
    base_rms = adapter._rms(base_action, valid)
    limit = 0.05 * base_rms.clamp_min(adapter.base_rms_floor)
    assert bool(output.cap_saturated.all())
    torch.testing.assert_close(capped_rms, limit, atol=2e-6, rtol=2e-5)
    assert bool((output.cap_scale < 1.0).all())


def test_two_anchor_routing_is_explicit_finite_and_bypasses_invalid_anchor():
    adapter = _adapter(action_dim=14, cap=1.0)
    batch, horizon, refs = 2, 4, 3
    torch.manual_seed(17)
    base_hidden = torch.randn(batch, horizon, 16)
    base_action = torch.randn(batch, horizon, 14)
    reference = torch.tensor([0.25, 0.0, 0.45]).view(1, 1, 3).expand(
        batch, refs, 3
    ).clone()
    anchors = torch.tensor(
        [
            [[-0.1, 0.0, 0.3], [0.1, 0.0, 0.3]],
            [[-0.2, 0.0, 0.3], [0.2, 0.0, 0.3]],
        ]
    )
    anchor_valid = torch.tensor([[True, False], [True, True]])
    route = torch.tensor([0] * 7 + [1] * 7, dtype=torch.long)
    hidden_output = adapter(
        base_action_hidden=base_hidden,
        current_reference=reference,
        current_reference_valid=torch.ones(batch, refs, dtype=torch.bool),
        current_reference_confidence=torch.ones(batch, refs),
        agent_position_world=anchors,
        agent_position_valid=anchor_valid,
        action_anchor_index=route,
    )
    head = _frozen_head(14)
    base_action, candidates = _head_actions(
        head, base_hidden, hidden_output.hidden_delta
    )
    output = adapter.compose_candidate_actions(
        base_action=base_action,
        candidate_action_per_anchor=candidates,
        action_anchor_index=hidden_output.action_anchor_index,
        action_route_valid=hidden_output.action_route_valid,
        diagnostics=hidden_output.diagnostics,
    )
    assert output.action.shape == (batch, horizon, 14)
    assert output.residual_raw.shape == (batch, horizon, 14)
    assert hidden_output.hidden_delta.shape == (batch, 2, horizon, 16)
    assert output.diagnostics["normalized_relative_xyz"].shape == (
        batch,
        2,
        refs,
        3,
    )
    assert bool(torch.isfinite(output.action).all())
    assert bool(torch.isfinite(output.residual_raw).all())


    assert torch.equal(
        output.residual_raw[0, :, 7:],
        torch.zeros_like(output.residual_raw[0, :, 7:]),
    )
    assert bool(hidden_output.action_route_valid[0, :7].all())
    assert not bool(hidden_output.action_route_valid[0, 7:].any())
    assert bool(hidden_output.action_route_valid[1].all())


def test_multiple_anchors_fail_closed_without_action_route():
    adapter = _adapter(action_dim=14)
    with pytest.raises(ValueError, match="action_anchor_index"):
        adapter(
            base_action_hidden=torch.randn(1, 3, 16),
            current_reference=torch.randn(1, 2, 3),
            current_reference_valid=torch.ones(1, 2, dtype=torch.bool),
            agent_position_world=torch.randn(1, 2, 3),
        )


def test_hidden_delta_is_consumed_by_the_original_frozen_flux2_action_head():
    adapter = _adapter(cap=1.0)
    inputs = _single_arm_inputs(batch=2, horizon=3)
    hidden_output = adapter(**inputs)
    head = Flux2ActionHead(hidden_dim=16, action_dim=7).eval()
    head.requires_grad_(False)
    timestep_vec = torch.randn(2, 16)
    base_action = head(inputs["base_action_hidden"], timestep_vec)
    candidates = torch.stack(
        [
            head(
                inputs["base_action_hidden"] + hidden_output.hidden_delta[:, index],
                timestep_vec,
            )
            for index in range(hidden_output.hidden_delta.shape[1])
        ],
        dim=1,
    )
    action_output = adapter.compose_candidate_actions(
        base_action=base_action,
        candidate_action_per_anchor=candidates,
        action_anchor_index=hidden_output.action_anchor_index,
        action_route_valid=hidden_output.action_route_valid,
        diagnostics=hidden_output.diagnostics,
    )
    assert action_output.action.shape == (2, 3, 7)
    assert float(action_output.residual_raw.abs().sum()) > 0.0
    action_output.residual_raw.square().mean().backward()
    assert any(
        parameter.grad is not None and float(parameter.grad.abs().sum()) > 0.0
        for parameter in adapter.parameters()
    )
    assert all(parameter.grad is None for parameter in head.parameters())
