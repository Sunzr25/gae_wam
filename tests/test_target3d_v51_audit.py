from pathlib import Path

import pytest

from scripts.analysis.audit_target3d_proof_run import parse_log
from scripts.analysis.audit_target3d_v51_run import build_report


def _write_log(
    path: Path,
    *,
    advantage: float = 0.0008,
    include_global_counts: bool = False,
    early_geometry_transient: bool = False,
    include_v52_contract: bool = False,
    include_v53_contract: bool = False,
    window_steps: int | None = None,
) -> None:
    lines = []
    for step in range(10, 501, 10):
        count_metrics = (
            f"target/action_advantage_sum={advantage * 0.5} "
            "target/action_high_teacher_count=0.5 "
            "target/action_advantage_positive_count=0.35 "
            "target/action_shuffled_gap_sum=0.001 "
            "target/action_shuffled_active_count=0.5 "
            "target/action_shuffled_positive_count=0.45 "
            "target/action_utility_auc_score_sum=1.6 "
            "target/action_utility_auc_pair_count=2.0 "
            if include_global_counts
            else ""
        )
        near_mask = 0.50 if early_geometry_transient and step <= 400 else 0.70
        v52_metrics = (
            "target/action_conditional_minus_null_enabled=1 "
            "target/action_target_condition_detached=1 "
            if include_v52_contract
            else ""
        )
        v53_metrics = (
            "target/action_global_masked_mean_enabled=1 "
            if include_v53_contract
            else ""
        )
        window_metric = (
            f"window_steps={window_steps} "
            if window_steps is not None
            else ""
        )
        lines.append(
            "[train] epoch=0 "
            f"step={step}/500 loss=0.2 loss_action=0.02 "
            f"{window_metric}"
            f"target/action_advantage_mean={advantage} "
            f"{count_metrics}"
            f"{v52_metrics}"
            f"{v53_metrics}"
            "target/action_advantage_positive_fraction=0.70 "
            "target/action_shuffled_gap=0.002 "
            "target/action_shuffled_positive_fraction=0.90 "
            "target/action_utility_auc_batch=0.80 "
            "target/action_utility_auc_valid=1.0 "
            "target/teacher_reference_error_m=0.04 "
            f"target/mask_near_reference_fraction={near_mask} "
            "target/action_cap_saturation_fraction=0.10 "
            "target/action_high_teacher_fraction=0.20\n"
        )
    path.write_text("".join(lines), encoding="utf-8")


def test_v51_audit_passes_only_when_all_proof_gates_pass(tmp_path):
    log = tmp_path / "launcher.log"
    _write_log(log)
    report = build_report(parse_log(log), log_path=log, expected_steps=500)
    assert report["status"] == "pass"
    assert report["decision"] == "GO_TO_PAIRED_ROLLOUT"


def test_v51_audit_fails_action_advantage_gate(tmp_path):
    log = tmp_path / "launcher.log"
    _write_log(log, advantage=-0.001)
    report = build_report(parse_log(log), log_path=log, expected_steps=500)
    assert report["status"] == "fail"
    failed = {item["name"] for item in report["checks"] if item["status"] == "fail"}
    assert "same_noise_action_advantage" in failed


def test_v51_audit_uses_global_sum_count_metrics(tmp_path):
    log = tmp_path / "launcher.log"
    _write_log(log, include_global_counts=True)
    text = log.read_text(encoding="utf-8")
    text = text.replace(
        "target/action_advantage_positive_fraction=0.70",
        "target/action_advantage_positive_fraction=0.10",
    ).replace(
        "target/action_shuffled_positive_fraction=0.90",
        "target/action_shuffled_positive_fraction=0.10",
    )
    log.write_text(text, encoding="utf-8")

    report = build_report(parse_log(log), log_path=log, expected_steps=500)
    checks = {item["name"]: item for item in report["checks"]}
    assert checks["action_advantage_coverage"]["value"] == pytest.approx(0.70)
    assert checks["shuffled_ranking_coverage"]["value"] == pytest.approx(0.90)
    assert report["status"] == "pass"


def test_v51_audit_reports_local_reference_ratios_as_informational(tmp_path):
    log = tmp_path / "launcher.log"
    _write_log(log, window_steps=10)
    text = log.read_text(encoding="utf-8")
    text = text.replace(
        "target/action_high_teacher_fraction=0.20",
        "target/action_high_teacher_fraction=0.20 "
        "target/action_local_reference_probe_enabled=1 "
        "target/action_local_reference_1cm_gap_sum=0.0004 "
        "target/action_local_reference_1cm_positive_count=0.14 "
        "target/action_local_reference_1cm_active_count=0.2 "
        "target/action_local_reference_2cm_gap_sum=0.0008 "
        "target/action_local_reference_2cm_positive_count=0.16 "
        "target/action_local_reference_2cm_active_count=0.2 "
        "target/action_local_reference_5cm_gap_sum=0.0020 "
        "target/action_local_reference_5cm_positive_count=0.18 "
        "target/action_local_reference_5cm_active_count=0.2",
    )
    log.write_text(text, encoding="utf-8")

    report = build_report(parse_log(log), log_path=log, expected_steps=500)
    diagnostics = report["local_reference_diagnostics"]

    assert diagnostics["strict_gate"] is False
    assert diagnostics["enabled_fraction"] == pytest.approx(1.0)
    assert diagnostics["radii"]["1cm"][
        "wrong_minus_correct_loss_gap"
    ] == pytest.approx(0.002)
    assert diagnostics["radii"]["1cm"][
        "positive_coverage"
    ] == pytest.approx(0.7)
    assert diagnostics["radii"]["5cm"][
        "wrong_minus_correct_loss_gap"
    ] == pytest.approx(0.01)


def test_v51_smoke_audit_uses_terminal_ten_records(tmp_path):
    log = tmp_path / "launcher.log"
    _write_log(
        log, early_geometry_transient=True, window_steps=10
    )

    report = build_report(parse_log(log), log_path=log, expected_steps=500)
    assert report["tail_records"] == 10
    assert report["tail_window_steps"] == 100
    assert report["tail_window_complete"] is True
    assert report["tail_start_step"] == 410
    assert report["status"] == "pass"


def test_v51_legacy_point_logs_do_not_claim_unobserved_step_coverage(
    tmp_path,
):
    log = tmp_path / "launcher.log"
    _write_log(log)

    report = build_report(parse_log(log), log_path=log, expected_steps=500)

    assert report["tail_records"] == 50
    assert report["tail_window_steps"] == 50
    assert report["tail_target_steps"] == 100
    assert report["tail_window_complete"] is False
    assert report["legacy_point_sample_records"] == 50


def test_parse_log_rejects_duplicate_training_steps(tmp_path):
    log = tmp_path / "launcher.log"
    _write_log(log)
    first_line = log.read_text(encoding="utf-8").splitlines(keepends=True)[0]
    with log.open("a", encoding="utf-8") as handle:
        handle.write(first_line)

    with pytest.raises(ValueError, match="Duplicate training steps"):
        parse_log(log)


def test_v51_audit_weights_unequal_log_windows_by_optimizer_steps(tmp_path):
    log = tmp_path / "launcher.log"
    common = (
        "target/action_advantage_positive_fraction=0.70 "
        "target/action_shuffled_gap=0.002 "
        "target/action_shuffled_positive_fraction=0.90 "
        "target/teacher_reference_error_m=0.04 "
        "target/mask_near_reference_fraction=0.70 "
        "target/action_cap_saturation_fraction=0.10 "
        "target/action_high_teacher_fraction=0.20"
    )
    first = (
        "[train] epoch=0 step=90/100 loss=0.2 window_steps=90 "
        f"target/action_advantage_mean=0.001 {common}\n"
    )
    second = (
        "[train] epoch=0 step=100/100 loss=0.2 window_steps=10 "
        f"target/action_advantage_mean=-0.001 {common}\n"
    )
    log.write_text(
        first + second,
        encoding="utf-8",
    )

    report = build_report(parse_log(log), log_path=log, expected_steps=100)
    checks = {item["name"]: item for item in report["checks"]}

    assert checks["same_noise_action_advantage"]["value"] == pytest.approx(
        0.0008
    )
    assert report["tail_window_steps"] == 100


def test_v52_audit_requires_logged_structural_contract(tmp_path):
    log = tmp_path / "launcher.log"
    _write_log(log, include_v52_contract=True)

    report = build_report(
        parse_log(log),
        log_path=log,
        expected_steps=500,
        require_conditional_minus_null=True,
        require_detached_target_condition=True,
    )
    checks = {item["name"]: item for item in report["checks"]}
    assert checks["conditional_minus_null_active"]["status"] == "pass"
    assert checks["target_condition_stop_gradient_active"]["status"] == "pass"
    assert report["status"] == "pass"

    marker = "target/action_conditional_minus_null_enabled=1 "
    prefix, separator, suffix = log.read_text(encoding="utf-8").rpartition(
        marker
    )
    assert separator == marker
    partial_text = prefix + suffix
    log.write_text(partial_text, encoding="utf-8")
    partial = build_report(
        parse_log(log),
        log_path=log,
        expected_steps=500,
        require_conditional_minus_null=True,
        require_detached_target_condition=True,
    )
    partial_checks = {item["name"]: item for item in partial["checks"]}
    assert partial_checks["conditional_minus_null_active"]["status"] == "fail"

    _write_log(log, include_v52_contract=False)
    missing = build_report(
        parse_log(log),
        log_path=log,
        expected_steps=500,
        require_conditional_minus_null=True,
        require_detached_target_condition=True,
    )
    failed = {
        item["name"]
        for item in missing["checks"]
        if item["status"] == "fail"
    }
    assert failed == {
        "conditional_minus_null_active",
        "target_condition_stop_gradient_active",
    }


def test_v53_audit_requires_global_masked_mean_on_every_tail_record(tmp_path):
    log = tmp_path / "launcher.log"
    _write_log(
        log,
        include_v52_contract=True,
        include_v53_contract=True,
    )
    report = build_report(
        parse_log(log),
        log_path=log,
        expected_steps=500,
        require_conditional_minus_null=True,
        require_detached_target_condition=True,
        require_global_masked_mean=True,
    )
    checks = {item["name"]: item for item in report["checks"]}
    assert checks["global_masked_mean_active"]["status"] == "pass"

    marker = "target/action_global_masked_mean_enabled=1 "
    prefix, separator, suffix = log.read_text(encoding="utf-8").rpartition(
        marker
    )
    assert separator == marker
    log.write_text(prefix + suffix, encoding="utf-8")
    partial = build_report(
        parse_log(log),
        log_path=log,
        expected_steps=500,
        require_global_masked_mean=True,
    )
    partial_checks = {item["name"]: item for item in partial["checks"]}
    assert partial_checks["global_masked_mean_active"]["status"] == "fail"
