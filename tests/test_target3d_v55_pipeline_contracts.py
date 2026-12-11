import json
from pathlib import Path
import re

from scripts.analysis.audit_target3d_v51_run import build_report
from scripts.analysis.classify_target3d_smoke_pipeline import classify


REPO_ROOT = Path(__file__).resolve().parents[1]
PIPELINE = (
    REPO_ROOT
    / "scripts/flux2/run_target3d_v55_xyz_adapter_smoke1000_libero_pipeline.sh"
)
AUDIT = (
    REPO_ROOT
    / "scripts/flux2/run_audit_target3d_v55_xyz_adapter_smoke1000_libero.sh"
)
TRAIN = (
    REPO_ROOT
    / "scripts/flux2/run_target3d_v55_xyz_adapter_smoke1000_libero.sh"
)
EVAL = (
    REPO_ROOT
    / "scripts/flux2/run_eval_target3d_v55_xyz_adapter_smoke_libero.sh"
)

CONTRACT_CHECKS = {
    "explicit_xyz_late_adapter_active",
    "learned_target_tokens_excluded",
    "target_condition_stop_gradient_active",
    "global_continuous_weighted_mean_active",
    "wrong_branch_stop_gradient_active",
    "local_reference_training_active",
    "geometry_valid_supervision_active",
    "triangulated_reference_contract_active",
    "high_teacher_observed",
}
SCIENTIFIC_CHECKS = {
    "same_noise_action_advantage",
    "action_advantage_coverage",
    "correct_beats_shuffled",
    "shuffled_ranking_coverage",
    "current_reference_accuracy",
    "teacher_reference_set_metric_coverage",
    "teacher_reference_set_valid_coverage",
    "teacher_reference_set_chamfer",
    "reference_near_mask",
    "residual_cap_not_saturated",
}


def _csv_export(text: str, name: str) -> set[str]:
    match = re.search(rf'^export {re.escape(name)}="([^"]*)"$', text, re.MULTILINE)
    assert match is not None, name
    return {value for value in match.group(1).split(",") if value}


def _v55_record() -> dict[str, float]:
    return {
        "step": 1000.0,
        "window_steps": 100.0,
        "target/action_advantage_sum": 0.04,
        "target/action_supervised_count": 4.0,
        "target/action_advantage_positive_count": 4.0,
        "target/action_shuffled_gap_sum": 0.02,
        "target/action_shuffled_active_count": 2.0,
        "target/action_shuffled_positive_count": 2.0,
        "target/action_xyz_interface_active": 1.0,
        "target/action_xyz_uses_target_tokens": 0.0,
        "target/action_target_condition_detached": 1.0,
        "target/action_xyz_global_weighted_mean_enabled": 1.0,
        "target/action_xyz_pair_wrong_stop_gradient": 1.0,
        "target/action_xyz_local_reference_training_enabled": 1.0,
        "target/action_supervision_scope_is_geometry_valid": 1.0,
        "target/action_require_triangulated_reference": 1.0,
        "target/teacher_reference_error_m": 0.02,
        "target/teacher_reference_set_chamfer_m": 0.03,
        "target/teacher_reference_set_valid_fraction": 0.5,
        "target/mask_near_reference_fraction": 0.8,
        "target/action_cap_saturation_fraction": 0.0,
        "target/action_high_teacher_fraction": 0.1,
    }


def _report(tmp_path: Path) -> dict:
    log = tmp_path / "launcher.log"
    log.write_text("finite V5.5 log\n", encoding="utf-8")
    return build_report(
        [_v55_record()],
        log_path=log,
        expected_steps=1000,
        require_detached_target_condition=True,
        require_geometry_valid_supervision=True,
        require_triangulated_reference=True,
        require_teacher_reference_set=True,
        require_xyz_late_adapter=True,
        require_global_weighted_mean=True,
        require_wrong_branch_stop_gradient=True,
        require_local_reference_training=True,
    )


def test_v55_pipeline_allowlists_exactly_partition_audit_checks(
    tmp_path: Path,
) -> None:
    pipeline = PIPELINE.read_text(encoding="utf-8")
    assert _csv_export(pipeline, "SMOKE_REQUIRED_CONTRACT_CHECKS") == CONTRACT_CHECKS
    assert _csv_export(pipeline, "SMOKE_SCIENTIFIC_CHECKS") == SCIENTIFIC_CHECKS

    report = _report(tmp_path)
    names = {item["name"] for item in report["checks"]}
    assert names == {
        "training_budget_complete",
        "finite_training_log",
        *CONTRACT_CHECKS,
        *SCIENTIFIC_CHECKS,
    }
    assert report["method"] == "target3d_v55_explicit_xyz_adapter"
    assert report["status"] == "pass"


def test_v55_reports_are_accepted_by_generic_classifier(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    log = run_dir / "launcher.log"
    log.write_text("finite V5.5 log\n", encoding="utf-8")
    report = build_report(
        [_v55_record()],
        log_path=log,
        expected_steps=1000,
        require_detached_target_condition=True,
        require_geometry_valid_supervision=True,
        require_triangulated_reference=True,
        require_teacher_reference_set=True,
        require_xyz_late_adapter=True,
        require_global_weighted_mean=True,
        require_wrong_branch_stop_gradient=True,
        require_local_reference_training=True,
    )
    training = tmp_path / "training.json"
    training.write_text(json.dumps(report), encoding="utf-8")

    base = tmp_path / "base.pt"
    proof = run_dir / "step.pt"
    candidate = run_dir / "config.yaml"
    reference = tmp_path / "v54.yaml"
    for path in (base, proof, candidate, reference):
        path.touch()
    frozen = tmp_path / "frozen.json"
    frozen.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "PASS",
                "base_checkpoint": str(base),
                "proof_checkpoint": str(proof),
                "failed_checks": [],
            }
        ),
        encoding="utf-8",
    )
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "PASS",
                "candidate_config": str(candidate),
                "reference_config": str(reference),
                "required_flag_enabled": True,
                "required_flag_transition_valid": True,
                "unexpected_differences": [],
            }
        ),
        encoding="utf-8",
    )

    classification = classify(
        training_gates=training,
        frozen_base_hash=frozen,
        config_contract=config,
        strict_audit_rc=0,
        audit_sentinel_decision="GO",
        expected_run_dir=run_dir,
        expected_steps=1000,
        expected_base_checkpoint=base,
        expected_proof_checkpoint=proof,
        expected_candidate_config=candidate,
        expected_reference_config=reference,
        expected_method="target3d_v55_explicit_xyz_adapter",
        required_contract_checks=CONTRACT_CHECKS,
        scientific_checks=SCIENTIFIC_CHECKS,
    )

    assert classification["workflow_state"] == "completed"
    assert classification["scientific_decision"] == "GO"
    assert classification["validation_errors"] == []


def test_v55_shell_entrypoints_bind_one_checkpoint_and_interface() -> None:
    train = TRAIN.read_text(encoding="utf-8")
    audit = AUDIT.read_text(encoding="utf-8")
    evaluation = EVAL.read_text(encoding="utf-8")
    pipeline = PIPELINE.read_text(encoding="utf-8")

    assert "target3d-v54-geometry-contrast-smoke1000-libero-seed42-r1" in train
    assert "target3d_v55_xyz_adapter_warmstart_smoke_imagewam" in train
    assert "audit_target3d_v55_checkpoint.py" in audit
    assert "audit_target3d_v55_config.py" in audit
    assert "--require-xyz-late-adapter" in audit
    assert "--require-global-weighted-mean" in audit
    assert "--require-wrong-branch-stop-gradient" in audit
    assert "--require-local-reference-training" in audit
    assert "--reference \"${REFERENCE_CONFIG}\"" in audit
    assert "V51_ACTION=core" in evaluation
    assert "target3d_v55_xyz_adapter_smoke" in evaluation
    assert "SMOKE_EXPECTED_AUDIT_METHOD=\"target3d_v55_explicit_xyz_adapter\"" in pipeline
    assert "SMOKE_EVAL_SCRIPT" in pipeline


def test_v55_shell_entrypoints_are_executable() -> None:
    for path in (TRAIN, AUDIT, EVAL, PIPELINE):
        assert path.is_file()
        assert path.stat().st_mode & 0o111

