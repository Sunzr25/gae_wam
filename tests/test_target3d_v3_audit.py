from __future__ import annotations

from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from scripts.analysis.audit_target3d_v3_run import build_report


CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"


def test_v3_adapt_config_uses_predicted_reference_and_calibrated_sigma():
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_ROOT)):
        cfg = compose(
            config_name="train",
            overrides=[
                "task=libero_flux2_klein_4b_target3d_v3_adapt_imagewam",
                "data.train.qwen_text_cache_dir=/tmp/qwen",
                "data.train.processor.mask_sidecar_dir=/tmp/masks",
                "data.train.processor.geometry_sidecar_dir=/tmp/geometry",
            ],
        )

    assert cfg.max_steps == 2_000
    assert cfg.model.target_module.semantic_reliability_enabled is True
    assert cfg.model.target_module.semantic_reliability_target_sigma == 0.05
    assert cfg.model.target_module.teacher_forcing_start_ratio == 0.0
    assert cfg.model.target_module.teacher_forcing_end_ratio == 0.0


def _healthy_records(last_step: int = 2_000) -> list[dict[str, float]]:
    records = []
    for step in range(10, last_step + 1, 10):
        record = {
            "step": float(step),
            "max_steps": 2_000.0,
            "loss_action": 0.20 if step <= 800 else 0.18,
            "target/teacher_forcing_ratio": 0.0,
            "target/semantic_reliability_valid_fraction": 0.23,
            "target/semantic_reliability_target_mean": 0.46,
            "target/semantic_reliability_mae": 0.27 if step <= 800 else 0.20,
            "target/semantic_reliability_score_mean": 0.48,
            "target/target_reliability_gain": 0.45,
            "target/target_kv_rms_before_reliability": 0.05,
            "target/target_kv_rms_after_reliability": 0.023,
            "target/teacher_reference_error_m": 0.05,
            "target/mask_near_reference_fraction": 0.64,
            "target/triangulation_fallback_fraction": 0.35,
        }
        if step >= 500 and step % 20 == 0:
            record["target/shuffled_action_loss_gap"] = 0.004
            record["target/shuffled_action_valid_fraction"] = 0.50
        if step >= 500 and step % 20 == 10:
            record["target/safe_bypass_relative_l2"] = 0.04
            record["target/safe_bypass_valid_fraction"] = 0.25
        records.append(record)
    return records


def test_v3_run_audit_passes_when_all_routes_are_observed(tmp_path):
    report = build_report(
        _healthy_records(),
        log_path=tmp_path / "launcher.log",
        expected_steps=2_000,
    )

    assert report["status"] == "pass"
    assert report["decision"] == "GO_TO_HELDOUT_EVAL"
    checks = {item["name"]: item for item in report["checks"]}
    assert checks["high_quality_counterfactual_observed"]["value"] >= 5
    assert checks["low_quality_bypass_observed"]["value"] >= 5


def test_v3_run_audit_waits_for_incomplete_training(tmp_path):
    report = build_report(
        _healthy_records(last_step=1_000),
        log_path=tmp_path / "launcher.log",
        expected_steps=2_000,
    )

    assert report["status"] == "pending"
    assert report["decision"] == "WAIT_FOR_TRAINING"
