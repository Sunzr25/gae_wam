import json
import os
from pathlib import Path
import socket
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
PIPELINE = REPO_ROOT / "scripts/flux2/run_target3d_smoke_train_audit_pipeline.sh"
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


def _write_executable(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)
    return path


def _fixture(tmp_path: Path, *, completed: bool = True):
    name = "smoke-r1"
    run_dir = tmp_path / "runs" / name
    run_dir.mkdir(parents=True)
    base = tmp_path / "base.pt"
    reference = tmp_path / "reference.yaml"
    proof = run_dir / "step.pt"
    trainer = run_dir / "trainer_state.json"
    for path in (base, reference):
        path.touch()
    train_marker = tmp_path / "train-called"
    audit_marker = tmp_path / "audit-called"
    train_script = _write_executable(
        tmp_path / "train.sh",
        f"#!/usr/bin/env bash\ntouch '{train_marker}'\nexit "
        "${FAKE_TRAIN_RC:-0}\n",
    )
    audit_script = _write_executable(
        tmp_path / "audit.sh",
        f"""#!/usr/bin/env bash
set -euo pipefail
touch '{audit_marker}'
mkdir -p "${{TARGET3D_AUDIT_REPORT_DIR}}"
case "${{FAKE_AUDIT_MODE:-valid}}" in
  valid)
    cp "${{FAKE_REPORT_SOURCE}}/training_gates.json" "${{TARGET3D_AUDIT_REPORT_DIR}}/training_gates.json"
    cp "${{FAKE_REPORT_SOURCE}}/frozen_base_hash.json" "${{TARGET3D_AUDIT_REPORT_DIR}}/frozen_base_hash.json"
    cp "${{FAKE_REPORT_SOURCE}}/config_single_variable.json" "${{TARGET3D_AUDIT_REPORT_DIR}}/config_single_variable.json"
    echo '[v51-audit] NO_GO nested=true'
    echo '[v53-audit] NO_GO reports=fake'
    exit 2
    ;;
  nested-only)
    echo '[v51-audit] NO_GO nested=true'
    exit 2
    ;;
  no-reports)
    echo '[v53-audit] NO_GO reports=missing'
    exit 2
    ;;
esac
""",
    )
    if completed:
        (run_dir / "run_status.txt").write_text(
            f"state=completed\nexit_code=0\nrun_id={name}\n",
            encoding="utf-8",
        )
        (run_dir / "launcher.log").touch()
        (run_dir / "config.yaml").touch()
        proof.touch()
        trainer.write_text(json.dumps({"global_step": 1000}), encoding="utf-8")

    source = tmp_path / "report-source"
    source.mkdir()
    checks = [
        {"name": "training_budget_complete", "status": "pass", "value": 1000},
        {"name": "finite_training_log", "status": "pass", "value": True},
        *[
            {"name": item, "status": "pass", "value": 1.0}
            for item in CONTRACT_CHECKS
        ],
        *[
            {
                "name": item,
                "status": (
                    "fail" if item == "same_noise_action_advantage" else "pass"
                ),
                "value": 0.0 if item == "same_noise_action_advantage" else 1.0,
            }
            for item in SCIENTIFIC_CHECKS
        ],
    ]
    (source / "training_gates.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "method": "target3d_v51_residual",
                "log": str(run_dir / "launcher.log"),
                "records": 100,
                "tail_records": 10,
                "last_step": 1000,
                "expected_steps": 1000,
                "status": "fail",
                "decision": "NO_GO",
                "checks": checks,
            }
        ),
        encoding="utf-8",
    )
    (source / "frozen_base_hash.json").write_text(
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
    (source / "config_single_variable.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "PASS",
                "candidate_config": str(run_dir / "config.yaml"),
                "reference_config": str(reference),
                "required_flag_enabled": True,
                "required_flag_transition_valid": True,
                "unexpected_differences": [],
            }
        ),
        encoding="utf-8",
    )
    env = {
        **os.environ,
        "SMOKE_NAME": name,
        "SMOKE_RUN_DIR": str(run_dir),
        "SMOKE_TRAIN_SCRIPT": str(train_script),
        "SMOKE_AUDIT_SCRIPT": str(audit_script),
        "SMOKE_AUDIT_LABEL": "v53-audit",
        "SMOKE_REPORT_DIR": str(run_dir / "audits/v53"),
        "SMOKE_EXPECTED_CKPT": str(proof),
        "SMOKE_EXPECTED_BASE_CKPT": str(base),
        "SMOKE_EXPECTED_REFERENCE_CONFIG": str(reference),
        "SMOKE_EXPECTED_AUDIT_METHOD": "target3d_v51_residual",
        "SMOKE_TRAINER_STATE": str(trainer),
        "SMOKE_EXPECTED_STEPS": "1000",
        "SMOKE_REQUIRED_CONTRACT_CHECKS": ",".join(CONTRACT_CHECKS),
        "SMOKE_SCIENTIFIC_CHECKS": ",".join(SCIENTIFIC_CHECKS),
        "SMOKE_PYTHON_BIN": sys.executable,
        "FAKE_REPORT_SOURCE": str(source),
    }
    return {
        "name": name,
        "run_dir": run_dir,
        "source": source,
        "train_marker": train_marker,
        "audit_marker": audit_marker,
        "trainer": trainer,
        "env": env,
    }


def _run(case, **updates):
    env = {**case["env"], **{key: str(value) for key, value in updates.items()}}
    return subprocess.run(
        ["bash", str(PIPELINE)],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )


def test_completed_no_go_is_green_and_does_not_retrain(tmp_path):
    case = _fixture(tmp_path)
    result = _run(case, PIPELINE_MODE="audit-only")
    assert result.returncode == 0, result.stdout
    assert not case["train_marker"].exists()
    assert case["audit_marker"].exists()
    report_dir = case["run_dir"] / "audits/v53"
    summary = json.loads(
        (report_dir / "latest_pipeline_attempt/pipeline_summary.json").read_text()
    )
    assert summary["workflow_state"] == "completed"
    assert summary["scientific_decision"] == "NO_GO"
    attempt = Path((report_dir / "latest_pipeline_attempt.txt").read_text().strip())
    assert attempt.parent.name == "pipeline_attempts"
    assert (attempt / "training_gates.json").is_file()
    assert (report_dir / "latest_pipeline_attempt").resolve() == attempt.resolve()


def test_strict_no_go_preserves_scientific_result_but_exits_two(tmp_path):
    case = _fixture(tmp_path)
    result = _run(
        case,
        PIPELINE_MODE="audit-only",
        PIPELINE_STRICT_NO_GO="true",
    )
    assert result.returncode == 2, result.stdout
    status_root = (
        case["run_dir"].parent
        / "_pipeline_status"
        / case["name"]
        / "pipeline_status.txt"
    )
    status = status_root.read_text()
    assert "state=completed" in status
    assert "scientific_decision=NO_GO" in status
    assert "platform_exit_code=2" in status


def test_nested_sentinel_cannot_impersonate_top_level_audit(tmp_path):
    case = _fixture(tmp_path)
    canonical = case["run_dir"] / "audits/v53"
    canonical.mkdir(parents=True)
    for name in (
        "training_gates.json",
        "frozen_base_hash.json",
        "config_single_variable.json",
    ):
        (canonical / name).write_text((case["source"] / name).read_text())
    result = _run(
        case,
        PIPELINE_MODE="audit-only",
        FAKE_AUDIT_MODE="nested-only",
    )
    assert result.returncode == 3, result.stdout
    assert "exactly one top-level terminal sentinel" in result.stdout


def test_missing_attempt_reports_cannot_reuse_canonical_reports(tmp_path):
    case = _fixture(tmp_path)
    canonical = case["run_dir"] / "audits/v53"
    canonical.mkdir(parents=True)
    for name in (
        "training_gates.json",
        "frozen_base_hash.json",
        "config_single_variable.json",
    ):
        (canonical / name).write_text((case["source"] / name).read_text())
    result = _run(
        case,
        PIPELINE_MODE="audit-only",
        FAKE_AUDIT_MODE="no-reports",
    )
    assert result.returncode == 3, result.stdout
    assert "valid complete result" in result.stdout


def test_training_failure_skips_audit(tmp_path):
    case = _fixture(tmp_path, completed=False)
    eval_marker = tmp_path / "eval-called"
    eval_script = _write_executable(
        tmp_path / "eval.sh",
        f"#!/usr/bin/env bash\ntouch '{eval_marker}'\n",
    )
    result = _run(
        case,
        PIPELINE_MODE="auto",
        FAKE_TRAIN_RC="7",
        SMOKE_EVAL_SCRIPT=eval_script,
    )
    assert result.returncode == 7, result.stdout
    assert case["train_marker"].exists()
    assert not case["audit_marker"].exists()
    assert not eval_marker.exists()
    status_path = (
        case["run_dir"].parent
        / "_pipeline_status"
        / case["name"]
        / "pipeline_status.txt"
    )
    status = status_path.read_text()
    assert "audit_state=skipped_training_failed" in status


def test_completed_no_go_runs_optional_evaluation_in_same_pipeline(tmp_path):
    case = _fixture(tmp_path)
    eval_marker = tmp_path / "eval-called"
    eval_script = _write_executable(
        tmp_path / "eval.sh",
        f"#!/usr/bin/env bash\ntouch '{eval_marker}'\nexit 0\n",
    )

    result = _run(
        case,
        PIPELINE_MODE="audit-only",
        SMOKE_EVAL_SCRIPT=eval_script,
    )

    assert result.returncode == 0, result.stdout
    assert eval_marker.exists()
    status_path = (
        case["run_dir"].parent
        / "_pipeline_status"
        / case["name"]
        / "pipeline_status.txt"
    )
    status = status_path.read_text()
    assert "scientific_decision=NO_GO" in status
    assert "eval_state=completed" in status
    assert "eval_exit_code=0" in status


def test_optional_evaluation_failure_is_pipeline_failure(tmp_path):
    case = _fixture(tmp_path)
    eval_script = _write_executable(
        tmp_path / "eval.sh",
        "#!/usr/bin/env bash\nexit 9\n",
    )

    result = _run(
        case,
        PIPELINE_MODE="audit-only",
        SMOKE_EVAL_SCRIPT=eval_script,
    )

    assert result.returncode == 9, result.stdout
    status_path = (
        case["run_dir"].parent
        / "_pipeline_status"
        / case["name"]
        / "pipeline_status.txt"
    )
    status = status_path.read_text()
    assert "state=failed" in status
    assert "phase=evaluation" in status
    assert "eval_state=failed" in status
    assert "eval_exit_code=9" in status


def test_malformed_trainer_state_records_failure_and_skips_audit(tmp_path):
    case = _fixture(tmp_path)
    case["trainer"].write_text("not json", encoding="utf-8")
    result = _run(case, PIPELINE_MODE="audit-only")
    assert result.returncode == 3, result.stdout
    assert not case["audit_marker"].exists()
    status_path = (
        case["run_dir"].parent
        / "_pipeline_status"
        / case["name"]
        / "pipeline_status.txt"
    )
    status = status_path.read_text()
    assert "state=failed" in status
    assert "invalid trainer state" in status


def test_successive_audits_use_distinct_exclusive_attempts(tmp_path):
    case = _fixture(tmp_path)
    first = _run(case, PIPELINE_MODE="audit-only")
    assert first.returncode == 0, first.stdout
    report_dir = case["run_dir"] / "audits/v53"
    first_attempt = Path(
        (report_dir / "latest_pipeline_attempt.txt").read_text().strip()
    )
    second = _run(case, PIPELINE_MODE="audit-only")
    assert second.returncode == 0, second.stdout
    second_attempt = Path(
        (report_dir / "latest_pipeline_attempt.txt").read_text().strip()
    )
    assert first_attempt != second_attempt
    assert first_attempt.is_dir()
    assert second_attempt.is_dir()


def test_plan_only_does_not_overwrite_authoritative_completed_status(
    tmp_path,
):
    case = _fixture(tmp_path)
    completed = _run(case, PIPELINE_MODE="audit-only")
    assert completed.returncode == 0, completed.stdout
    status_dir = (
        case["run_dir"].parent / "_pipeline_status" / case["name"]
    )
    authoritative = status_dir / "pipeline_status.txt"
    completed_status = authoritative.read_text(encoding="utf-8")

    planned = _run(case, PIPELINE_PLAN_ONLY="true")

    assert planned.returncode == 0, planned.stdout
    assert authoritative.read_text(encoding="utf-8") == completed_status
    plan_status = (status_dir / "pipeline_plan_status.txt").read_text(
        encoding="utf-8"
    )
    assert "state=completed" in plan_status
    assert "phase=plan" in plan_status


def test_explicit_recovery_refuses_a_live_local_lock_owner(tmp_path):
    case = _fixture(tmp_path)
    status_dir = (
        case["run_dir"].parent / "_pipeline_status" / case["name"]
    )
    lock_dir = status_dir / "active.lock"
    lock_dir.mkdir(parents=True)
    (lock_dir / "owner.txt").write_text(
        "token=existing\n"
        f"pid={os.getpid()}\n"
        f"host={socket.gethostname()}\n",
        encoding="utf-8",
    )
    result = _run(
        case,
        PIPELINE_MODE="audit-only",
        PIPELINE_RECOVER_STALE_LOCK="true",
    )
    assert result.returncode == 3, result.stdout
    assert "refusing to recover a live local owner" in result.stdout
    assert not case["audit_marker"].exists()
    assert (lock_dir / "owner.txt").is_file()
