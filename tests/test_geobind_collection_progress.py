from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import scripts.analysis.summarize_geobind_collection_progress as progress


TASK = "beat_block_hammer"


@pytest.fixture
def lightweight_validation(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    raw_validations: list[Path] = []
    monkeypatch.setattr(progress, "validate_pair_manifest", lambda manifest: None)
    monkeypatch.setattr(
        progress,
        "validate_bound_raw_artifacts",
        lambda group, manifest: raw_validations.append(Path(group)),
    )
    monkeypatch.setattr(
        progress,
        "_normalize_candidate_context",
        lambda context, **identity: dict(context),
    )
    return raw_validations


def _candidate_context(
    *,
    task_scope: list[str],
    candidate_index: int,
) -> dict[str, Any]:
    return {
        "preregistration": {"format": "test_preregistration"},
        "collection_preregistration_match": False,
        "candidate_seed_pool_count": 100,
        "candidate_seed_pool_sha256": "a" * 64,
        "candidate_index_for_task": candidate_index,
        "candidate_considered_ordinal_for_task": candidate_index + 1,
        "target_successful_seeds_per_task": 20,
        "task_collection_scope": task_scope,
        "task_collection_scope_sha256": "b" * 64,
    }


def _v2_pair(
    task: str,
    seed: int,
    *,
    primary_eligible: bool = True,
    attempt_scientific: bool = True,
    task_scope: list[str] | None = None,
    mode: str = "fresh_collection",
) -> dict[str, Any]:
    return {
        "format": progress.PAIR_FORMAT,
        "status": "complete",
        "task_name": task,
        "seed": seed,
        "shared_base_seed": seed,
        "base_group_id": f"{task}:seed-{seed:06d}",
        "task_config_sha256": "c" * 64,
        "task_context_hash": "d" * 64,
        "role_schema_hash": "e" * 64,
        "non_intervention_scene_fingerprint": "f" * 64,
        "scene_nuisance_hash": "0" * 64,
        "core_complete": True,
        "completion_level": "core_complete_optional_stress_failed_or_not_requested",
        "primary_causal_eligible": primary_eligible,
        "attempt_provenance": {
            "format": progress.ATTEMPT_PROVENANCE_FORMAT,
            "mode": mode,
            "attempt_id": f"pair-{task}-{seed}",
            "scientific_eligible": attempt_scientific,
            "candidate_context": _candidate_context(
                task_scope=task_scope or [task], candidate_index=seed
            ),
        },
    }


def _legacy_pair(task: str, seed: int) -> dict[str, Any]:
    return {
        "format": progress.LEGACY_PAIR_FORMAT,
        "status": "complete",
        "task_name": task,
        "seed": seed,
        "shared_base_seed": seed,
        "base_group_id": f"{task}:seed-{seed:06d}",
        "task_config_sha256": "c" * 64,
        "task_context_hash": "d" * 64,
        "role_schema_hash": "e" * 64,
        "non_intervention_scene_fingerprint": "f" * 64,
        "scene_nuisance_hash": "0" * 64,
    }


def _write_pair(root: Path, manifest: dict[str, Any]) -> Path:
    group = (
        root
        / str(manifest["task_name"])
        / f"seed_{int(manifest['shared_base_seed']):06d}"
    )
    group.mkdir(parents=True)
    path = group / "pair_manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def _v3_failure(
    task: str,
    seed: int,
    *,
    category: str = "planner_task_failure",
    task_scope: list[str] | None = None,
    attempt_suffix: str = "",
) -> dict[str, Any]:
    attempt_id = f"failure-{task}-{seed}{attempt_suffix}"
    disposition = progress._FAILURE_DISPOSITIONS[category]
    return {
        "format": progress.FAILURE_RECEIPT_FORMAT,
        "status": disposition["status"],
        "complete": False,
        "scientific_evidence": False,
        "resume_terminal": disposition["resume_terminal"],
        "retry_policy": disposition["retry_policy"],
        "development_retry_terminal_failure_override": False,
        "prior_terminal_failure_receipts": [],
        "task_name": task,
        "seed": seed,
        "attempt_id": attempt_id,
        "failure_category": category,
        "failure_stage": "task_success_check",
        "failed_branch": "g_shift",
        "planned_branch_order": ["base", "sham_replan", "m_shift", "g_shift"],
        "actual_branch_attempt_order": ["base", "sham_replan", "m_shift"],
        "completed_branches_before_failure": ["base", "sham_replan"],
        "pair_manifest_written": False,
        "final_group_created": False,
        "temporary_group_removed": True,
        "candidate_context": _candidate_context(
            task_scope=task_scope or [task], candidate_index=seed
        ),
    }


def _v2_historical_failure(task: str, seed: int) -> dict[str, Any]:
    receipt = _v3_failure(task, seed)
    receipt["format"] = progress.CONTEXT_BOUND_FAILURE_RECEIPT_FORMAT
    receipt["status"] = "failed_candidate_terminal"
    receipt["resume_terminal"] = True
    receipt.pop("retry_policy")
    context = receipt["candidate_context"]
    context["preregistration"] = {
        "format": "robotwin2_geobind_candidate_preregistration_v1",
        "protocol_id": "historical_test_protocol_v1",
        "relative_path": "configs/eval/historical_test_preregistration_v1.json",
        "sha256": "9" * 64,
        "ordered_candidate_seeds_sha256": context[
            "candidate_seed_pool_sha256"
        ],
    }
    context["task_collection_scope_sha256"] = progress.stable_fingerprint(
        context["task_collection_scope"]
    )
    return receipt


def _write_failure(root: Path, receipt: dict[str, Any]) -> Path:
    directory = (
        root
        / "_failures"
        / str(receipt["task_name"])
        / f"seed_{int(receipt['seed']):06d}"
    )
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"attempt_{receipt['attempt_id']}.failure.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    return path


def test_summary_counts_complete_eligibility_per_declared_task(
    tmp_path: Path,
    lightweight_validation: list[Path],
) -> None:
    scope = list(progress.PRIMARY_SCIENTIFIC_TASKS)
    _write_pair(tmp_path, _v2_pair(TASK, 1, task_scope=scope))
    _write_pair(
        tmp_path,
        _v2_pair(TASK, 2, primary_eligible=False, task_scope=scope),
    )
    _write_pair(
        tmp_path,
        _v2_pair(
            TASK,
            3,
            attempt_scientific=False,
            task_scope=scope,
            mode="development_retry_terminal_failure",
        ),
    )
    other_task = "handover_block"
    _write_pair(tmp_path, _v2_pair(other_task, 4, task_scope=scope))

    report = progress.summarize_collection_progress(tmp_path)

    assert report["task_scope"] == {
        "source": "candidate_context",
        "tasks": scope,
        "primary_scientific_tasks": scope,
    }
    assert report["totals"]["complete"] == 4
    assert report["totals"]["scientific_eligible"] == 2
    assert report["totals"]["primary_ineligible"] == 1
    assert report["totals"]["provenance_ineligible"] == 1
    assert report["tasks"][TASK]["complete_seeds"] == [1, 2, 3]
    assert report["tasks"][TASK]["scientific_eligible_seeds"] == [1]
    assert report["tasks"][TASK]["primary_ineligible_seeds"] == [2]
    assert report["tasks"][TASK]["provenance_ineligible_seeds"] == [3]
    assert report["tasks"]["place_cans_plasticbox"]["complete"] == 0
    assert len(lightweight_validation) == 4

    progress.summarize_collection_progress(tmp_path, validate_bound_raw=False)
    assert len(lightweight_validation) == 4


def test_empty_actual_task_directory_defines_nonprimary_scope(
    tmp_path: Path,
    lightweight_validation: list[Path],
) -> None:
    actual_task = "custom_development_task"
    (tmp_path / actual_task).mkdir()

    report = progress.summarize_collection_progress(tmp_path)

    assert report["task_scope"]["source"] == "observed_artifacts"
    assert report["task_scope"]["tasks"] == [actual_task]
    assert report["tasks"][actual_task]["complete"] == 0


def test_temp_legacy_rebuilt_and_v1_v2_receipts_never_count_as_success(
    tmp_path: Path,
    lightweight_validation: list[Path],
) -> None:
    canonical = _write_pair(tmp_path, _legacy_pair(TASK, 7))
    rebuilt = _v2_pair(
        TASK,
        7,
        attempt_scientific=False,
        mode="development_rebuild_from_completed_group",
    )
    (canonical.parent / "pair_manifest.rebuilt_v2.json").write_text(
        json.dumps(rebuilt), encoding="utf-8"
    )

    temporary = tmp_path / TASK / ".seed_000008.tmp-live"
    branch = temporary / "base"
    branch.mkdir(parents=True)
    (branch / "branch_manifest.json").write_text(
        json.dumps(
            {"task_name": TASK, "seed": 8, "branch_id": "base"}
        ),
        encoding="utf-8",
    )
    _write_failure(tmp_path, _v3_failure(TASK, 9))

    legacy_failure = {
        "format": progress.LEGACY_FAILURE_RECEIPT_FORMAT,
        "status": "failed_candidate",
        "complete": False,
        "scientific_evidence": False,
        "task_name": TASK,
        "seed": 10,
        "attempt_id": "legacy-10",
        "failed_branch": "base",
        "pair_manifest_written": False,
        "final_group_created": False,
    }
    _write_failure(tmp_path, legacy_failure)
    _write_failure(tmp_path, _v2_historical_failure(TASK, 11))

    report = progress.summarize_collection_progress(
        tmp_path, validate_bound_raw=False
    )

    assert report["totals"]["complete"] == 0
    assert report["totals"]["legacy_pairs_ignored"] == 1
    assert report["totals"]["rebuilt_pairs_ignored"] == 1
    assert report["totals"]["historical_failure_receipts_ignored"] == 2
    assert report["totals"]["in_progress"] == 1
    assert report["totals"]["terminal_failures"] == 1
    assert report["totals"]["failure_categories"] == {
        "planner_task_failure": 1
    }
    assert report["tasks"][TASK]["in_progress_seeds"] == [8]
    assert report["tasks"][TASK]["terminal_failure_seeds"] == [9]
    assert {
        row["format"]
        for row in report["ignored_artifacts"]["historical_failure_receipts"]
    } == {
        progress.LEGACY_FAILURE_RECEIPT_FORMAT,
        progress.CONTEXT_BOUND_FAILURE_RECEIPT_FORMAT,
    }
    assert report["in_progress_groups"][0]["completed_branch_manifests"] == [
        "base"
    ]
    assert lightweight_validation == []


def test_canonical_development_rebuild_is_validated_but_not_complete(
    tmp_path: Path,
    lightweight_validation: list[Path],
) -> None:
    _write_pair(
        tmp_path,
        _v2_pair(
            TASK,
            4,
            attempt_scientific=False,
            mode="development_rebuild_from_completed_group",
        ),
    )

    report = progress.summarize_collection_progress(tmp_path)

    assert report["totals"]["complete"] == 0
    assert report["totals"]["rebuilt_pairs_ignored"] == 1
    assert len(lightweight_validation) == 1


def test_rebuilt_only_group_is_reported_but_not_complete(
    tmp_path: Path,
    lightweight_validation: list[Path],
) -> None:
    manifest = _v2_pair(
        TASK,
        6,
        attempt_scientific=False,
        mode="development_rebuild_from_completed_group",
    )
    group = tmp_path / TASK / "seed_000006"
    group.mkdir(parents=True)
    (group / "pair_manifest.rebuilt_v2.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    report = progress.summarize_collection_progress(tmp_path)

    assert report["totals"]["complete"] == 0
    assert report["totals"]["rebuilt_pairs_ignored"] == 1
    assert len(lightweight_validation) == 1


@pytest.mark.parametrize("other_state", ["temporary", "failure"])
def test_final_plus_another_state_fails_closed(
    tmp_path: Path,
    lightweight_validation: list[Path],
    other_state: str,
) -> None:
    _write_pair(tmp_path, _v2_pair(TASK, 1))
    if other_state == "temporary":
        (tmp_path / TASK / ".seed_000001.tmp-live").mkdir()
    else:
        _write_failure(tmp_path, _v3_failure(TASK, 1))

    with pytest.raises(progress.CollectionProgressError, match="contradictory"):
        progress.summarize_collection_progress(
            tmp_path, validate_bound_raw=False
        )


def test_type_aware_failure_states_and_retryable_history_coexistence(
    tmp_path: Path,
    lightweight_validation: list[Path],
) -> None:
    _write_failure(tmp_path, _v3_failure(TASK, 1))

    _write_failure(
        tmp_path,
        _v3_failure(TASK, 2, category="infrastructure_failure"),
    )
    (tmp_path / TASK / ".seed_000002.tmp-retry").mkdir(parents=True)

    _write_failure(
        tmp_path,
        _v3_failure(TASK, 3, category="infrastructure_failure"),
    )
    _write_pair(tmp_path, _v2_pair(TASK, 3))

    _write_failure(
        tmp_path,
        _v3_failure(TASK, 4, category="protocol_failure"),
    )

    _write_failure(
        tmp_path,
        _v3_failure(
            TASK,
            5,
            category="infrastructure_failure",
            attempt_suffix="-infra",
        ),
    )
    _write_failure(
        tmp_path,
        _v3_failure(TASK, 5, attempt_suffix="-planner"),
    )

    report = progress.summarize_collection_progress(
        tmp_path, validate_bound_raw=False
    )

    assert report["totals"] == {
        "complete": 1,
        "scientific_eligible": 1,
        "scientific_ineligible": 0,
        "primary_ineligible": 0,
        "provenance_ineligible": 0,
        "terminal_failures": 2,
        "terminal_failure_receipts": 2,
        "retryable_failures": 3,
        "retryable_failure_receipts": 3,
        "blocking_failures": 1,
        "blocking_failure_receipts": 1,
        "failure_categories": {
            "infrastructure_failure": 3,
            "planner_task_failure": 2,
            "protocol_failure": 1,
        },
        "in_progress": 1,
        "legacy_pairs_ignored": 0,
        "rebuilt_pairs_ignored": 0,
        "historical_failure_receipts_ignored": 0,
    }
    assert report["tasks"][TASK]["terminal_failure_seeds"] == [1, 5]
    assert report["tasks"][TASK]["retryable_failure_seeds"] == [2, 3, 5]
    assert report["tasks"][TASK]["blocking_failure_seeds"] == [4]
    assert report["tasks"][TASK]["complete_seeds"] == [3]
    assert report["tasks"][TASK]["in_progress_seeds"] == [2]
    assert [row["seed"] for row in report["terminal_failures"]] == [1, 5]
    assert [row["seed"] for row in report["retryable_failures"]] == [2, 3, 5]
    assert [row["seed"] for row in report["blocking_failures"]] == [4]
    assert lightweight_validation == []


@pytest.mark.parametrize("later_state", ["final", "temporary"])
def test_protocol_blocking_receipt_conflicts_with_later_state(
    tmp_path: Path,
    lightweight_validation: list[Path],
    later_state: str,
) -> None:
    _write_failure(
        tmp_path,
        _v3_failure(TASK, 1, category="protocol_failure"),
    )
    if later_state == "final":
        _write_pair(tmp_path, _v2_pair(TASK, 1))
    else:
        (tmp_path / TASK / ".seed_000001.tmp-retry").mkdir(parents=True)

    with pytest.raises(progress.CollectionProgressError, match="contradictory"):
        progress.summarize_collection_progress(
            tmp_path, validate_bound_raw=False
        )


def test_terminal_and_blocking_receipts_for_same_candidate_fail_closed(
    tmp_path: Path,
    lightweight_validation: list[Path],
) -> None:
    _write_failure(
        tmp_path,
        _v3_failure(TASK, 1, attempt_suffix="-planner"),
    )
    _write_failure(
        tmp_path,
        _v3_failure(
            TASK,
            1,
            category="protocol_failure",
            attempt_suffix="-protocol",
        ),
    )

    with pytest.raises(progress.CollectionProgressError, match="contradictory"):
        progress.summarize_collection_progress(
            tmp_path, validate_bound_raw=False
        )


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("status", "failed_candidate_terminal"),
        ("resume_terminal", True),
        ("retry_policy", "no_retry_without_explicit_development_override"),
    ],
)
def test_v3_failure_type_disposition_mismatch_fails_closed(
    tmp_path: Path,
    lightweight_validation: list[Path],
    field: str,
    bad_value: Any,
) -> None:
    receipt = _v3_failure(TASK, 1, category="infrastructure_failure")
    receipt[field] = bad_value
    _write_failure(tmp_path, receipt)

    with pytest.raises(
        progress.CollectionProgressError,
        match="type-aware failure disposition",
    ):
        progress.summarize_collection_progress(
            tmp_path, validate_bound_raw=False
        )


def test_multiple_temporary_attempts_for_one_seed_fail_closed(
    tmp_path: Path,
    lightweight_validation: list[Path],
) -> None:
    task_root = tmp_path / TASK
    (task_root / ".seed_000005.tmp-first").mkdir(parents=True)
    (task_root / ".seed_000005.tmp-second").mkdir()

    with pytest.raises(progress.CollectionProgressError, match="Multiple temporary"):
        progress.summarize_collection_progress(tmp_path)


def test_payload_identity_conflict_fails_closed(
    tmp_path: Path,
    lightweight_validation: list[Path],
) -> None:
    path = _write_pair(tmp_path, _v2_pair(TASK, 1))
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["task_name"] = "handover_block"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(progress.CollectionProgressError, match="identity disagrees"):
        progress.summarize_collection_progress(
            tmp_path, validate_bound_raw=False
        )


def test_canonical_and_alternate_pair_identity_conflict_fails_closed(
    tmp_path: Path,
    lightweight_validation: list[Path],
) -> None:
    canonical = _write_pair(tmp_path, _v2_pair(TASK, 1))
    alternate = json.loads(canonical.read_text(encoding="utf-8"))
    alternate["task_context_hash"] = "9" * 64
    (canonical.parent / "pair_manifest.rebuilt_v2.json").write_text(
        json.dumps(alternate), encoding="utf-8"
    )

    with pytest.raises(progress.CollectionProgressError, match="immutable"):
        progress.summarize_collection_progress(
            tmp_path, validate_bound_raw=False
        )


def test_pair_and_bound_raw_validation_errors_are_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_pair(tmp_path, _v2_pair(TASK, 1))
    monkeypatch.setattr(
        progress,
        "validate_pair_manifest",
        lambda manifest: (_ for _ in ()).throw(ValueError("bad pair")),
    )
    with pytest.raises(progress.CollectionProgressError, match="bad pair"):
        progress.summarize_collection_progress(
            tmp_path, validate_bound_raw=False
        )

    monkeypatch.setattr(progress, "validate_pair_manifest", lambda manifest: None)
    monkeypatch.setattr(
        progress,
        "validate_bound_raw_artifacts",
        lambda group, manifest: (_ for _ in ()).throw(ValueError("bad raw")),
    )
    with pytest.raises(progress.CollectionProgressError, match="bad raw"):
        progress.summarize_collection_progress(tmp_path)


def test_atomic_output_replaces_only_after_success(tmp_path: Path) -> None:
    output = tmp_path / "progress.json"
    output.write_text('{"old": true}\n', encoding="utf-8")

    with pytest.raises(TypeError):
        progress.atomic_write_json(output, {"bad": object()})
    assert json.loads(output.read_text(encoding="utf-8")) == {"old": True}
    assert not list(tmp_path.glob(".progress.json.tmp-*"))

    progress.atomic_write_json(output, {"complete": 3})
    assert json.loads(output.read_text(encoding="utf-8")) == {"complete": 3}
    assert not list(tmp_path.glob(".progress.json.tmp-*"))


def test_main_writes_optional_output_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = {"format": progress.PROGRESS_FORMAT, "totals": {"complete": 2}}
    monkeypatch.setattr(
        progress,
        "summarize_collection_progress",
        lambda root, validate_bound_raw=True: report,
    )
    output = tmp_path / "reports" / "progress.json"

    assert progress.main(
        [
            "--collection-root",
            str(tmp_path),
            "--output",
            str(output),
            "--no-validate-bound-raw",
        ]
    ) == 0

    assert json.loads(output.read_text(encoding="utf-8")) == report
    assert json.loads(capsys.readouterr().out) == report
