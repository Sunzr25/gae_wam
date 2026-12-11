from __future__ import annotations

from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
import numpy as np

from scripts.analysis.audit_target3d_v3_teacher_labels import _prediction_summary
from scripts.analysis.audit_target3d_v4_run import build_report


CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"


def test_v4_config_separates_causal_use_from_reliability_routing():
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_ROOT)):
        cfg = compose(
            config_name="train",
            overrides=[
                "task=libero_flux2_klein_4b_target3d_v4_adapt_imagewam",
                "data.train.qwen_text_cache_dir=/tmp/qwen",
                "data.train.processor.mask_sidecar_dir=/tmp/masks",
                "data.train.processor.geometry_sidecar_dir=/tmp/geometry",
            ],
        )

    target = cfg.model.target_module
    assert cfg.max_steps == 4_000
    assert cfg.batch_size == 6
    assert target.semantic_reliability_feature_version == "v2"
    assert target.semantic_reliability_detach_features is False
    assert target.target_reliability_score_mode == "semantic_with_geometry_bypass"
    assert target.utilization_shuffle_force_ungated is True
    assert target.utilization_shuffle_strategy == "farthest_reference"
    assert target.safe_bypass_enabled is False
    assert target.loss_weights.semantic_reliability_ranking > 0


def test_prediction_summary_measures_ordering_not_only_mae():
    targets = np.asarray([0.05, 0.20, 0.50, 0.75, 0.95])
    ordered = _prediction_summary(
        targets,
        np.asarray([0.10, 0.15, 0.45, 0.80, 0.90]),
        low_threshold=0.25,
        high_threshold=0.60,
    )
    reversed_scores = _prediction_summary(
        targets,
        np.asarray([0.90, 0.80, 0.45, 0.15, 0.10]),
        low_threshold=0.25,
        high_threshold=0.60,
    )

    assert np.isclose(ordered["spearman"], 1.0)
    assert ordered["high_quality_auc"] == 1.0
    assert ordered["high_minus_low_score"] > 0.5
    assert np.isclose(reversed_scores["spearman"], -1.0)
    assert reversed_scores["high_quality_auc"] == 0.0


def _healthy_records(last_step: int = 4_000) -> list[dict[str, float]]:
    records = []
    for step in range(10, last_step + 1, 10):
        record = {
            "step": float(step),
            "max_steps": 4_000.0,
            "loss_action": 0.20 if step <= 1_000 else 0.18,
            "target/teacher_forcing_ratio": 0.0,
            "target/semantic_reliability_valid_fraction": 0.27,
            "target/semantic_reliability_low_fraction": 0.09,
            "target/semantic_reliability_high_fraction": 0.09,
            "target/semantic_reliability_mae": 0.30 if step <= 1_000 else 0.20,
            "target/semantic_reliability_score_separation": 0.12,
            "target/target_reliability_gain": 0.50,
            "target/target_reliability_suppressed": 0.40,
            "target/teacher_reference_error_m": 0.05,
            "target/mask_near_reference_fraction": 0.65,
            "target/triangulation_fallback_fraction": 0.35,
        }
        if step >= 250 and step % 20 == 0:
            record["target/shuffled_action_loss_gap"] = 0.002
            record["target/shuffled_action_valid_fraction"] = 0.50
            record["target/shuffled_reference_distance_m"] = 0.30
        records.append(record)
    return records


def test_v4_log_audit_requires_calibration_and_causal_use(tmp_path):
    report = build_report(
        _healthy_records(),
        log_path=tmp_path / "launcher.log",
        expected_steps=4_000,
    )

    assert report["status"] == "pass"
    assert report["decision"] == "GO_TO_FIXED_TEACHER_AUDIT"


def test_v4_log_audit_rejects_ignored_3d(tmp_path):
    records = _healthy_records()
    for record in records:
        if "target/shuffled_action_loss_gap" in record:
            record["target/shuffled_action_loss_gap"] = 0.0
    report = build_report(
        records,
        log_path=tmp_path / "launcher.log",
        expected_steps=4_000,
    )

    checks = {check["name"]: check for check in report["checks"]}
    assert checks["correct_target_beats_shuffled"]["status"] == "fail"
    assert report["decision"] == "NO_GO"
