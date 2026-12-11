from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from scripts.analysis.compare_target3d_v51_residual_eval import (
    CORE_MODES,
    MODES,
    RESIDUAL_DIAGNOSTIC_KEYS,
    compare_v51_modes,
    render_markdown,
)


def _write_mode(
    root: Path,
    *,
    mode: str,
    successes: list[int],
    checkpoint: Path,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(
        json.dumps({"ckpt": str(checkpoint)}), encoding="utf-8"
    )
    model = {
        "name": "v51-fixture",
        "target_module": {
            "enabled": True,
            "target_action_residual_enabled": True,
            "target_kv_enabled": False,
            "target_film_enabled": False,
            "joint_stream_runtime_enabled": False,
            "target_action_utility_runtime_gate_enabled": mode == "routed",
            "target_action_residual_cap_fraction": 0.05,
            "target_action_low_teacher_max": 0.25,
            "target_action_high_teacher_min": 0.60,
            "target_action_mode": mode,
        },
    }
    (root / "model_overrides.yaml").write_text(
        yaml.safe_dump(model), encoding="utf-8"
    )
    result_dir = root / "libero_spatial"
    result_dir.mkdir()
    trials = [18, 19]
    def residual_diagnostics(value: float) -> dict:
        diagnostics = {
            key: {"mean": value, "p50": value, "p95": value}
            for key in RESIDUAL_DIAGNOSTIC_KEYS
        }
        if mode == "off":
            diagnostics["target_action_final_gate_mean"] = {
                "mean": 0.0,
                "p50": 0.0,
                "p95": 0.0,
            }
        return {"replans": 1, **diagnostics}

    result = {
        "task_suite": "libero_spatial",
        "task_id": 0,
        "task_description": "fixture task",
        "total_episodes": 2,
        "successes": len(successes),
        "trial_start": 18,
        "trial_ids": trials,
        "success_episodes": successes,
        "failure_episodes": sorted(set(trials) - set(successes)),
        "evaluation_seed": 42,
        "initial_state_fingerprints": ["state-18", "state-19"],
        "action_mode": mode,
        "action_route": "residual",
        "utility_auc_approved": mode == "routed",
        "utility_auc_approval_checkpoint_fingerprint": (
            "sha256-sampled-v1:fixture" if mode == "routed" else None
        ),
        "action_horizon": 16,
        "replan_steps": 12,
        "mask_provider": "none",
        "save_rollout_video": False,
        "checkpoint_fingerprint": "sha256-sampled-v1:fixture",
        "episode_target3d_diagnostics": [
            residual_diagnostics(0.2),
            residual_diagnostics(0.4),
        ],
        "replan_latency": {"total_seen": 2, "measured": 2, "mean_ms": 10.0},
    }
    (result_dir / "gpu0_task0_results.json").write_text(
        json.dumps(result), encoding="utf-8"
    )


def _fixture(tmp_path: Path) -> tuple[dict[str, Path], Path]:
    checkpoint = tmp_path / "v51.pt"
    checkpoint.write_bytes(b"checkpoint")
    task_file = tmp_path / "tasks.list"
    task_file.write_text("libero_spatial,0\n", encoding="utf-8")
    mode_dirs = {mode: tmp_path / mode for mode in MODES}
    successes = {
        "off": [18],
        "current": [18, 19],
        "routed": [18, 19],
        "ungated": [],
    }
    for mode in MODES:
        _write_mode(
            mode_dirs[mode],
            mode=mode,
            successes=successes[mode],
            checkpoint=checkpoint,
        )
    return mode_dirs, task_file


def test_v51_four_mode_comparison_validates_residual_only_protocol(tmp_path: Path):
    mode_dirs, task_file = _fixture(tmp_path)
    report = compare_v51_modes(
        mode_dirs=mode_dirs,
        expected_task_file=task_file,
        expected_trials=2,
        expected_trial_start=18,
        bootstrap_samples=100,
    )
    assert report["status"] == "PASS"
    assert report["protocol"]["total_episodes"] == 8
    assert report["protocol"]["legacy_target_kv_enabled"] is False
    assert report["protocol"]["future_action_routing_enabled"] is False
    assert report["comparisons"]["current_vs_off"]["delta_percentage_points"] == 50.0
    assert report["comparisons"]["routed_vs_current"]["delta_percentage_points"] == 0.0
    assert report["comparisons"]["routed_vs_ungated"]["delta_percentage_points"] == 100.0
    markdown = render_markdown(report)
    assert "legacy Target3D K/V and FiLM routes are disabled" in markdown


def test_v51_core_comparison_does_not_require_routed_utility(tmp_path: Path):
    mode_dirs, task_file = _fixture(tmp_path)
    report = compare_v51_modes(
        mode_dirs={mode: mode_dirs[mode] for mode in CORE_MODES},
        expected_task_file=task_file,
        expected_trials=2,
        expected_trial_start=18,
        bootstrap_samples=100,
    )
    assert report["status"] == "PASS"
    assert report["protocol"]["modes"] == list(CORE_MODES)
    assert report["protocol"]["mode_count"] == 3
    assert report["protocol"]["total_episodes"] == 6
    assert report["protocol"]["routed_utility_auc_approved"] is None
    assert (
        report["protocol"]["target_action_utility_runtime_gate_policy"]
        == "routed_only"
    )
    assert set(report["comparisons"]) == {
        "current_vs_off",
        "ungated_vs_off",
        "current_vs_ungated",
    }
    markdown = render_markdown(report)
    assert "All 3 modes" in markdown
    assert "# Target3D residual held-out evaluation" in markdown
    assert "same V5.1 checkpoint" not in markdown


def test_v51_comparison_accepts_legacy_always_on_gate_with_utility_head(
    tmp_path: Path,
):
    mode_dirs, task_file = _fixture(tmp_path)
    for mode, root in mode_dirs.items():
        path = root / "model_overrides.yaml"
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
        value["target_module"]["target_action_utility_enabled"] = True
        value["target_module"][
            "target_action_utility_runtime_gate_enabled"
        ] = True
        path.write_text(yaml.safe_dump(value), encoding="utf-8")

    report = compare_v51_modes(
        mode_dirs=mode_dirs,
        expected_task_file=task_file,
        expected_trials=2,
        expected_trial_start=18,
        bootstrap_samples=100,
    )

    assert (
        report["protocol"]["target_action_utility_runtime_gate_policy"]
        == "always_on_legacy"
    )


def test_v51_comparison_rejects_a_mislabeled_legacy_result(tmp_path: Path):
    mode_dirs, task_file = _fixture(tmp_path)
    path = mode_dirs["routed"] / "libero_spatial" / "gpu0_task0_results.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["action_route"] = "legacy_kv"
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="action_route is not residual"):
        compare_v51_modes(
            mode_dirs=mode_dirs,
            expected_task_file=task_file,
            expected_trials=2,
            expected_trial_start=18,
            bootstrap_samples=10,
        )


def test_v51_comparison_rejects_unapproved_routed_utility(tmp_path: Path):
    mode_dirs, task_file = _fixture(tmp_path)
    path = mode_dirs["routed"] / "libero_spatial" / "gpu0_task0_results.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["utility_auc_approved"] = False
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="lacks held-out utility AUC approval"):
        compare_v51_modes(
            mode_dirs=mode_dirs,
            expected_task_file=task_file,
            expected_trials=2,
            expected_trial_start=18,
            bootstrap_samples=10,
        )
