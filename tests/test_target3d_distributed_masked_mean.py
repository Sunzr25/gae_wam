from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest
import torch
import torch.distributed as dist

from gae_wam.models.backbones.distributed_reduction import (
    ddp_global_masked_mean,
    ddp_global_weighted_mean,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER = REPO_ROOT / "tests" / "helpers" / "target3d_global_masked_mean_worker.py"


def test_local_fallback_preserves_mean_and_empty_gradient_graph():
    values = torch.tensor([2.0, 7.0, 11.0], requires_grad=True)
    mask = torch.tensor([False, True, True])
    result = ddp_global_masked_mean(values, mask, enabled=True)
    torch.testing.assert_close(result, torch.tensor(9.0))
    result.backward()
    torch.testing.assert_close(
        values.grad, torch.tensor([0.0, 0.5, 0.5])
    )

    empty_values = torch.tensor([3.0, 5.0], requires_grad=True)
    empty = ddp_global_masked_mean(
        empty_values, torch.zeros(2, dtype=torch.bool), enabled=True
    )
    assert empty.requires_grad
    assert empty.grad_fn is not None
    empty.backward()
    torch.testing.assert_close(empty_values.grad, torch.zeros(2))


def test_enabled_reduction_ignores_masked_nonfinite_values():
    values = torch.tensor([float("nan"), 4.0], requires_grad=True)
    result = ddp_global_masked_mean(
        values, torch.tensor([False, True]), enabled=True
    )
    torch.testing.assert_close(result, torch.tensor(4.0))
    result.backward()
    assert torch.isfinite(values.grad).all()
    torch.testing.assert_close(values.grad, torch.tensor([0.0, 1.0]))


def test_weighted_mean_supports_fractional_confidence_and_empty_weights():
    values = torch.tensor([1.0, 3.0, float("nan")], requires_grad=True)
    weights = torch.tensor([0.25, 0.75, 0.0])
    result, stats = ddp_global_weighted_mean(
        values, weights, enabled=True, return_stats=True
    )
    torch.testing.assert_close(result, torch.tensor(2.5))
    torch.testing.assert_close(stats.global_numerator, torch.tensor(2.5))
    torch.testing.assert_close(stats.global_weight, torch.tensor(1.0))
    assert not stats.global_numerator.requires_grad
    assert not stats.global_weight.requires_grad
    result.backward()
    assert torch.isfinite(values.grad).all()
    torch.testing.assert_close(
        values.grad, torch.tensor([0.25, 0.75, 0.0])
    )

    empty_values = torch.tensor([2.0, 4.0], requires_grad=True)
    empty, empty_stats = ddp_global_weighted_mean(
        empty_values,
        torch.zeros_like(empty_values),
        enabled=True,
        return_stats=True,
    )
    assert empty.requires_grad
    assert empty_stats.global_numerator.item() == 0.0
    assert empty_stats.global_weight.item() == 0.0
    empty.backward()
    torch.testing.assert_close(empty_values.grad, torch.zeros(2))


def test_disabled_weighted_mean_preserves_legacy_local_dtype_arithmetic():
    values = torch.tensor([1.0, 2.0, 4.0], dtype=torch.bfloat16)
    weights = torch.tensor([1.0, 0.0, 1.0])
    result = ddp_global_weighted_mean(values, weights, enabled=False)
    legacy_weights = weights.to(dtype=values.dtype)
    expected = (values * legacy_weights).sum() / legacy_weights.sum().clamp_min(1)
    assert result.dtype == torch.bfloat16
    torch.testing.assert_close(result, expected)


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="PyTorch Gloo distributed backend is unavailable",
)
def test_two_rank_global_mean_matches_concatenated_batch_without_deadlock():
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": os.pathsep.join(
                filter(
                    None,
                    (str(REPO_ROOT / "src"), str(REPO_ROOT), env.get("PYTHONPATH")),
                )
            ),
        }
    )
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        "--nproc-per-node=2",
        "--max-restarts=0",
        str(WORKER),
    ]
    process = subprocess.Popen(
        command,
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        output, _ = process.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            output, _ = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            output, _ = process.communicate()
        pytest.fail(f"2-rank masked-mean test timed out:\n{output}")

    assert process.returncode == 0, output
    assert "TARGET3D_GLOBAL_MASKED_MEAN_OK" in output, output
