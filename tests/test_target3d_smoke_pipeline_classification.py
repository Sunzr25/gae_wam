import json
from pathlib import Path

from scripts.analysis.classify_target3d_smoke_pipeline import classify


CONTRACT_CHECKS = (
    "conditional_minus_null_active",
    "target_condition_stop_gradient_active",
    "global_masked_mean_active",
    "high_teacher_observed",
)
SCIENTIFIC_CHECKS = (
    "same_noise_action_advantage",
    "action_advantage_coverage",
    "correct_beats_shuffled",
    "shuffled_ranking_coverage",
    "current_reference_accuracy",
    "reference_near_mask",
    "residual_cap_not_saturated",
)


def _write(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _case(tmp_path: Path, *, scientific_pass: bool = False):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    base = tmp_path / "base.pt"
    proof = run_dir / "step.pt"
    candidate = run_dir / "config.yaml"
    reference = tmp_path / "reference.yaml"
    for path in (base, proof, candidate, reference, run_dir / "launcher.log"):
        path.touch()
    checks = [
        {"name": "training_budget_complete", "status": "pass", "value": 1000},
        {"name": "finite_training_log", "status": "pass", "value": True},
        *[
            {"name": name, "status": "pass", "value": 1.0}
            for name in CONTRACT_CHECKS
        ],
        *[
            {
                "name": name,
                "status": (
                    "fail"
                    if name == "same_noise_action_advantage"
                    and not scientific_pass
                    else "pass"
                ),
                "value": 0.0 if name == "same_noise_action_advantage" else 1.0,
            }
            for name in SCIENTIFIC_CHECKS
        ],
    ]
    training_status = "pass" if scientific_pass else "fail"
    reports = {
        "training_gates": _write(
            tmp_path / "training.json",
            {
                "schema_version": 1,
                "method": "target3d_v51_residual",
                "log": str(run_dir / "launcher.log"),
                "records": 100,
                "tail_records": 10,
                "last_step": 1000,
                "expected_steps": 1000,
                "status": training_status,
                "decision": (
                    "GO_TO_PAIRED_ROLLOUT"
                    if scientific_pass
                    else "NO_GO"
                ),
                "checks": checks,
            },
        ),
        "frozen_base_hash": _write(
            tmp_path / "frozen.json",
            {
                "schema_version": 1,
                "status": "PASS",
                "base_checkpoint": str(base),
                "proof_checkpoint": str(proof),
                "failed_checks": [],
            },
        ),
        "config_contract": _write(
            tmp_path / "config.json",
            {
                "schema_version": 1,
                "status": "PASS",
                "candidate_config": str(candidate),
                "reference_config": str(reference),
                "required_flag_enabled": True,
                "required_flag_transition_valid": True,
                "unexpected_differences": [],
            },
        ),
    }
    expected = {
        "expected_run_dir": run_dir,
        "expected_steps": 1000,
        "expected_base_checkpoint": base,
        "expected_proof_checkpoint": proof,
        "expected_candidate_config": candidate,
        "expected_reference_config": reference,
        "expected_method": "target3d_v51_residual",
        "required_contract_checks": CONTRACT_CHECKS,
        "scientific_checks": SCIENTIFIC_CHECKS,
    }
    return reports, expected


def test_pipeline_classifies_scientific_no_go_as_completed_workflow(tmp_path):
    reports, expected = _case(tmp_path)
    report = classify(
        **reports,
        **expected,
        strict_audit_rc=2,
        audit_sentinel_decision="NO_GO",
    )
    assert report["workflow_state"] == "completed"
    assert report["scientific_decision"] == "NO_GO"
    assert report["failed_scientific_checks"] == [
        "same_noise_action_advantage"
    ]


def test_pipeline_classifies_all_pass_as_go(tmp_path):
    reports, expected = _case(tmp_path, scientific_pass=True)
    report = classify(
        **reports,
        **expected,
        strict_audit_rc=0,
        audit_sentinel_decision="GO",
    )
    assert report["workflow_state"] == "completed"
    assert report["scientific_decision"] == "GO"


def test_pipeline_accepts_optimizer_window_training_schema_v2(tmp_path):
    reports, expected = _case(tmp_path, scientific_pass=True)
    payload = json.loads(reports["training_gates"].read_text())
    payload["schema_version"] = 2
    payload["tail_window_steps"] = 100
    reports["training_gates"].write_text(json.dumps(payload))

    report = classify(
        **reports,
        **expected,
        strict_audit_rc=0,
        audit_sentinel_decision="GO",
    )

    assert report["workflow_state"] == "completed"
    assert report["scientific_decision"] == "GO"


def test_pipeline_rejects_integrity_check_failure(tmp_path):
    reports, expected = _case(tmp_path)
    payload = json.loads(reports["training_gates"].read_text())
    next(
        item
        for item in payload["checks"]
        if item["name"] == "finite_training_log"
    )["status"] = "fail"
    reports["training_gates"].write_text(json.dumps(payload))
    report = classify(
        **reports,
        **expected,
        strict_audit_rc=2,
        audit_sentinel_decision="NO_GO",
    )
    assert report["workflow_state"] == "invalid"
    assert "required integrity check failed" in report["reason"]


def test_pipeline_rejects_wrong_run_binding(tmp_path):
    reports, expected = _case(tmp_path)
    payload = json.loads(reports["frozen_base_hash"].read_text())
    payload["proof_checkpoint"] = str(tmp_path / "another-run.pt")
    reports["frozen_base_hash"].write_text(json.dumps(payload))
    report = classify(
        **reports,
        **expected,
        strict_audit_rc=2,
        audit_sentinel_decision="NO_GO",
    )
    assert report["workflow_state"] == "invalid"
    assert "proof checkpoint path" in report["reason"]


def test_pipeline_rejects_inconsistent_exit_or_sentinel(tmp_path):
    reports, expected = _case(tmp_path)
    report = classify(
        **reports,
        **expected,
        strict_audit_rc=0,
        audit_sentinel_decision="GO",
    )
    assert report["workflow_state"] == "invalid"
    assert report["scientific_decision"] == "INVALID"


def test_pipeline_rejects_missing_unknown_or_nonfinite_scientific_evidence(
    tmp_path,
):
    reports, expected = _case(tmp_path)
    payload = json.loads(reports["training_gates"].read_text())
    payload["checks"] = [
        item
        for item in payload["checks"]
        if item["name"] != "action_advantage_coverage"
    ]
    payload["checks"].append(
        {"name": "unclassified_new_gate", "status": "fail", "value": 0.0}
    )
    next(
        item
        for item in payload["checks"]
        if item["name"] == "same_noise_action_advantage"
    )["value"] = None
    reports["training_gates"].write_text(json.dumps(payload))
    report = classify(
        **reports,
        **expected,
        strict_audit_rc=2,
        audit_sentinel_decision="NO_GO",
    )
    assert report["workflow_state"] == "invalid"
    assert "expected training checks are missing" in report["reason"]
    assert "unknown training checks" in report["reason"]
    assert "no finite observed value" in report["reason"]
