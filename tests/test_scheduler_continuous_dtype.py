from __future__ import annotations

import torch

from gae_wam.models.backbones.schedulers.scheduler_continuous import (
    WanContinuousFlowMatchScheduler,
)


def test_step_preserves_bfloat16_state_with_fp32_model_correction() -> None:
    """A late FP32 action correction must not promote recurrent latents."""

    sample = torch.randn(2, 4, 7, dtype=torch.bfloat16)
    model_output = torch.randn(2, 4, 7, dtype=torch.float32)
    delta = torch.tensor(-0.1, dtype=torch.float32)

    updated = WanContinuousFlowMatchScheduler.step(
        model_output,
        delta,
        sample,
    )

    assert updated.dtype == sample.dtype
    expected = sample + model_output.to(sample.dtype) * delta.to(sample.dtype)
    assert torch.equal(updated, expected)


def test_step_preserves_dtype_for_batched_delta() -> None:
    sample = torch.randn(2, 4, 7, dtype=torch.bfloat16)
    model_output = torch.randn(2, 4, 7, dtype=torch.float32)
    delta = torch.tensor([-0.1, -0.2], dtype=torch.float32)

    updated = WanContinuousFlowMatchScheduler.step(
        model_output,
        delta,
        sample,
    )

    assert updated.dtype == sample.dtype
    expected = sample + model_output.to(sample.dtype) * delta.to(
        sample.dtype
    ).view(2, 1, 1)
    assert torch.equal(updated, expected)
