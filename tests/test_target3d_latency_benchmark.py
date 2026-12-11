from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "benchmark"
    / "benchmark_target3d_replan_latency.py"
)
SPEC = importlib.util.spec_from_file_location("target3d_latency_benchmark", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_summarize_latencies_reports_required_percentiles():
    result = MODULE.summarize_latencies([10.0, 20.0, 30.0, 40.0])

    assert result["count"] == 4
    assert result["mean_ms"] == pytest.approx(25.0)
    assert result["p50_ms"] == pytest.approx(25.0)
    assert result["p95_ms"] == pytest.approx(38.5)
    assert result["min_ms"] == 10.0
    assert result["max_ms"] == 40.0


class _DummyTargetModule:
    mode = "target_3d"


class _DummyTargetAdapter:
    layer_stride = 1
    reliability_gate_enabled = False


class _DummyModel:
    target_module_enabled = True
    target_geometry_module = _DummyTargetModule()
    target_kv_adapter = _DummyTargetAdapter()
    target_module_config = {"mode": "target_3d"}


def test_configure_mode_switches_only_target_path():
    model = _DummyModel()

    MODULE._configure_mode(model, "baseline")
    assert model.target_module_enabled is False

    MODULE._configure_mode(model, "target_2d", target_layer_stride=4)
    assert model.target_module_enabled is True
    assert model.target_geometry_module.mode == "target_2d"
    assert model.target_module_config["mode"] == "target_2d"
    assert model.target_kv_adapter.layer_stride == 4

    model.target_module_config = SimpleNamespace(mode="target_2d")
    MODULE._configure_mode(model, "target_3d")
    assert model.target_geometry_module.mode == "target_3d"
    assert model.target_module_config.mode == "target_3d"

    model.target_module_config = {"mode": "target_3d"}
    MODULE._configure_mode(model, "target_3d_rg")
    assert model.target_module_enabled is True
    assert model.target_geometry_module.mode == "target_3d"
    assert model.target_kv_adapter.reliability_gate_enabled is True
    assert model.target_module_config["target_reliability_gate_enabled"] is True
