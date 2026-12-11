from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "analysis"
    / "audit_target3d_v2_reliability.py"
)
SPEC = importlib.util.spec_from_file_location("target3d_reliability_audit", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_action_delta_reports_absolute_relative_and_max():
    left = torch.tensor([[2.0, 0.0], [0.0, 0.0]])
    right = torch.tensor([[1.0, 0.0], [0.0, 0.0]])

    result = MODULE.action_delta(left, right)

    assert result["absolute_l2"] == pytest.approx(1.0)
    assert result["relative_l2"] == pytest.approx(1.0)
    assert result["max_abs"] == pytest.approx(1.0)


def test_action_delta_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="Action shapes differ"):
        MODULE.action_delta(torch.zeros(2, 3), torch.zeros(3, 2))
