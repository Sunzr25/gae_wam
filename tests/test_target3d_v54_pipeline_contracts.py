from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import yaml

from scripts.analysis.audit_target3d_v51_run import build_report
from scripts.analysis.audit_target3d_v54_config import audit


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
V54_PIPELINE = (
    REPO_ROOT
    / "scripts/flux2/run_target3d_v54_geometry_contrast_smoke1000_libero_pipeline.sh"
)


def _check(report, name):
    return next(item for item in report["checks"] if item["name"] == name)


def test_v54_pipeline_classifies_every_required_training_contract():
    text = V54_PIPELINE.read_text(encoding="utf-8")
    assert "triangulated_reference_contract_active" in text
    assert "teacher_reference_set_metric_coverage" in text
    assert "teacher_reference_set_valid_coverage" in text
    assert "teacher_reference_set_chamfer" in text


def test_v54_log_audit_uses_geometry_supervised_denominator(tmp_path: Path):
    log = tmp_path / "launcher.log"
    log.write_text("finite log\n", encoding="utf-8")
    record = {
        "step": 1000.0,
        "window_steps": 100.0,
        "target/action_advantage_sum": 2.0,
        "target/action_supervised_count": 4.0,
        "target/action_high_teacher_count": 1.0,
        "target/action_advantage_positive_count": 3.0,
        "target/action_advantage_mean": 0.5,
        "target/action_advantage_positive_fraction": 0.75,
        "target/action_shuffled_gap_sum": 0.01,
        "target/action_shuffled_active_count": 1.0,
        "target/action_shuffled_positive_count": 1.0,
        "target/action_conditional_minus_null_enabled": 1.0,
        "target/action_target_condition_detached": 1.0,
        "target/action_global_masked_mean_enabled": 1.0,
        "target/action_geometry_contrast_enabled": 1.0,
        "target/action_supervision_scope_is_geometry_valid": 1.0,
        "target/action_require_triangulated_reference": 1.0,
        "target/teacher_reference_error_m": 0.01,
        "target/teacher_reference_set_chamfer_m": 0.02,
        "target/teacher_reference_set_valid_fraction": 0.8,
        "target/mask_near_reference_fraction": 0.9,
        "target/action_cap_saturation_fraction": 0.0,
        "target/action_high_teacher_fraction": 0.1,
    }

    report = build_report(
        [record],
        log_path=log,
        expected_steps=1000,
        require_conditional_minus_null=True,
        require_detached_target_condition=True,
        require_global_masked_mean=True,
        require_geometry_contrast=True,
        require_geometry_valid_supervision=True,
        require_triangulated_reference=True,
        require_teacher_reference_set=True,
        teacher_reference_set_chamfer_max_m=0.045,
    )

    assert _check(report, "same_noise_action_advantage")["value"] == 0.5
    assert _check(report, "action_advantage_coverage")["value"] == 0.75
    assert _check(report, "geometry_contrast_active")["status"] == "pass"
    assert (
        _check(report, "geometry_valid_supervision_active")["status"]
        == "pass"
    )
    assert (
        _check(report, "triangulated_reference_contract_active")["status"]
        == "pass"
    )
    assert (
        _check(report, "teacher_reference_set_metric_coverage")["status"]
        == "pass"
    )
    assert (
        _check(report, "teacher_reference_set_valid_coverage")["status"]
        == "pass"
    )
    assert _check(report, "teacher_reference_set_chamfer")["status"] == "pass"
    assert report["teacher_reference_set_contract"] == {
        "required": True,
        "metric": "target/teacher_reference_set_chamfer_m",
        "tail_finite_coverage": 1.0,
        "tail_valid_fraction": 0.8,
        "chamfer_max_m": 0.045,
        "threshold_status": (
            "initial_conservative_scale; calibrate_with_500_step_run"
        ),
    }


def test_v54_log_audit_fails_closed_on_missing_or_large_teacher_set_metric(
    tmp_path: Path,
):
    log = tmp_path / "launcher.log"
    log.write_text("finite log\n", encoding="utf-8")
    common = {
        "step": 1000.0,
        "window_steps": 100.0,
        "target/action_advantage_mean": 0.01,
        "target/action_advantage_positive_fraction": 1.0,
        "target/action_shuffled_gap": 0.01,
        "target/action_shuffled_positive_fraction": 1.0,
        "target/teacher_reference_error_m": 0.01,
        "target/mask_near_reference_fraction": 0.9,
        "target/action_cap_saturation_fraction": 0.0,
        "target/action_high_teacher_fraction": 0.1,
    }

    missing = build_report(
        [common],
        log_path=log,
        expected_steps=1000,
        require_teacher_reference_set=True,
    )
    assert (
        _check(missing, "teacher_reference_set_metric_coverage")["status"]
        == "fail"
    )
    assert (
        _check(missing, "teacher_reference_set_valid_coverage")["status"]
        == "fail"
    )
    assert _check(missing, "teacher_reference_set_chamfer")["status"] == "fail"

    too_large_record = {
        **common,
        "target/teacher_reference_set_chamfer_m": 0.046,
        "target/teacher_reference_set_valid_fraction": 0.8,
    }
    too_large = build_report(
        [too_large_record],
        log_path=log,
        expected_steps=1000,
        require_teacher_reference_set=True,
        teacher_reference_set_chamfer_max_m=0.045,
    )
    assert (
        _check(too_large, "teacher_reference_set_metric_coverage")["status"]
        == "pass"
    )
    assert (
        _check(too_large, "teacher_reference_set_chamfer")["status"]
        == "fail"
    )


def _resolved_v54(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    base = tmp_path / "base.pt"
    target = tmp_path / "target.pt"
    base.write_bytes(b"base")
    target.write_bytes(b"target")
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        config = compose(
            config_name="train",
            overrides=[
                "task=libero_flux2_klein_4b_target3d_v54_geometry_contrast_warmstart_smoke_imagewam",
                f"resume={base.resolve()}",
                f"target_component_resume={target.resolve()}",
            ],
        )
    candidate = tmp_path / "candidate.yaml"
    candidate.write_text(OmegaConf.to_yaml(config, resolve=True), encoding="utf-8")
    reference = tmp_path / "reference.yaml"
    reference.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "target_module": {
                        "target_action_geometry_contrast_enabled": False
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    return reference, candidate, base, target


def test_v54_config_audit_accepts_exact_warmstart_contract(tmp_path: Path):
    reference, candidate, base, target = _resolved_v54(tmp_path)

    report = audit(
        reference_path=reference,
        candidate_path=candidate,
        expected_base_checkpoint=base,
        expected_target_checkpoint=target,
    )

    assert report["status"] == "PASS"
    assert report["required_flag_transition_valid"] is True
    assert report["unexpected_differences"] == []


def test_v54_config_audit_fails_closed_on_wrong_behavior(tmp_path: Path):
    reference, candidate, base, target = _resolved_v54(tmp_path)
    value = yaml.safe_load(candidate.read_text(encoding="utf-8"))
    value["model"]["target_module"][
        "target_action_geometry_contrast_enabled"
    ] = False
    candidate.write_text(yaml.safe_dump(value), encoding="utf-8")

    report = audit(
        reference_path=reference,
        candidate_path=candidate,
        expected_base_checkpoint=base,
        expected_target_checkpoint=target,
    )

    assert report["status"] == "FAIL"
    assert report["required_flag_enabled"] is False
    assert report["unexpected_differences"]


def test_v54_config_audit_fails_closed_on_disabled_teacher_set_loss(
    tmp_path: Path,
):
    reference, candidate, base, target = _resolved_v54(tmp_path)
    value = yaml.safe_load(candidate.read_text(encoding="utf-8"))
    value["model"]["target_module"]["loss_weights"][
        "teacher_reference_set_matching"
    ] = 0.0
    candidate.write_text(yaml.safe_dump(value), encoding="utf-8")

    report = audit(
        reference_path=reference,
        candidate_path=candidate,
        expected_base_checkpoint=base,
        expected_target_checkpoint=target,
    )

    assert report["status"] == "FAIL"
    assert report["teacher_reference_set_contract"] == {
        "multi_point_enabled": True,
        "set_matching_loss_weight": 0.0,
        "set_matching_loss_enabled": False,
    }
    assert any(
        item["path"].endswith("teacher_reference_set_matching")
        for item in report["unexpected_differences"]
    )
