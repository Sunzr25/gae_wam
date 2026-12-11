from __future__ import annotations

import torch

from gae_wam.models.backbones.action_dit_flux2 import Flux2ActionHead


def test_frozen_action_head_hidden_delta_is_exact_noop_and_keeps_adapter_grad():
    torch.manual_seed(31)
    head = Flux2ActionHead(hidden_dim=16, action_dim=7)
    base = torch.randn(2, 5, 16, requires_grad=True)
    vec = torch.randn(2, 16, requires_grad=True)
    zero = torch.zeros_like(base, requires_grad=True)

    action_delta = head.frozen_hidden_delta(base, zero, vec)

    assert torch.equal(action_delta, torch.zeros_like(action_delta))
    action_delta.sum().backward()
    assert base.grad is None
    assert vec.grad is None
    assert all(parameter.grad is None for parameter in head.parameters())
    assert zero.grad is not None
    assert bool(torch.isfinite(zero.grad).all())
    assert float(zero.grad.abs().sum()) > 0.0


def test_frozen_action_head_hidden_delta_uses_fp32_and_changes_with_hidden():
    torch.manual_seed(37)
    head = Flux2ActionHead(hidden_dim=16, action_dim=7).to(dtype=torch.bfloat16)
    base = torch.randn(1, 4, 16, dtype=torch.bfloat16)
    vec = torch.randn(1, 16, dtype=torch.bfloat16)
    hidden_delta = (
        1e-3 * torch.randn(1, 4, 16, dtype=torch.float32)
    ).requires_grad_(True)

    action_delta = head.frozen_hidden_delta(base, hidden_delta, vec)

    assert action_delta.dtype == torch.float32
    assert bool(torch.isfinite(action_delta).all())
    assert float(action_delta.abs().max()) > 0.0
    action_delta.square().mean().backward()
    assert hidden_delta.grad is not None
    assert bool(torch.isfinite(hidden_delta.grad).all())
    assert float(hidden_delta.grad.abs().sum()) > 0.0
    assert all(parameter.grad is None for parameter in head.parameters())
