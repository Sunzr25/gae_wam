from __future__ import annotations

import copy
from pathlib import Path

import pytest

from scripts.data import generate_robotwin2_matched_interventions as core
from scripts.data import generate_robotwin2_geobind_calibration as calibration
from scripts.analysis import merge_geobind_magnitude_calibration as merger


REPO_ROOT = Path(__file__).resolve().parents[1]
PREREGISTRATION = (
    REPO_ROOT
    / "configs"
    / "eval"
    / "geobind_robotwin_magnitude_calibration_v1.json"
)


@pytest.fixture()
def preregistration():
    payload, binding = calibration.load_calibration_preregistration(
        PREREGISTRATION
    )
    return payload, binding


def test_calibration_schedule_is_40_atomic_bundles_balanced_over_8_shards(
    preregistration,
):
    payload, _ = preregistration
    schedule = calibration.calibration_bundle_schedule(payload)
    assert len(schedule) == 40
    assert [item["global_ordinal"] for item in schedule] == list(range(40))
    assignments = [
        calibration.assigned_calibration_bundles(
            payload, shard_index=index, num_shards=8
        )
        for index in range(8)
    ]
    assert [len(items) for items in assignments] == [5] * 8
    assert sorted(
        item["bundle_id"] for items in assignments for item in items
    ) == sorted(item["bundle_id"] for item in schedule)
    for index, items in enumerate(assignments):
        assert all(item["global_ordinal"] % 8 == index for item in items)
        assert [item["task"] for item in items] == payload["tasks"]


def test_cyclic_latin_order_balances_each_branch_over_eight_ordinals():
    orders = [calibration.planned_branch_order(index) for index in range(8)]
    assert all(sorted(order) == sorted(calibration.CANONICAL_BRANCH_KEYS) for order in orders)
    for position in range(8):
        assert {
            order[position] for order in orders
        } == set(calibration.CANONICAL_BRANCH_KEYS)


@pytest.mark.parametrize("task_name", ["move_pillbottle_pad", "place_container_plate"])
def test_replacement_branches_pin_1_2_4cm_and_m_y_g_x(task_name):
    specs = calibration._branch_specs(task_name, seed=3)
    for magnitude_m in calibration.CANONICAL_MAGNITUDES_M:
        m = specs[calibration._branch_key("m_shift", magnitude_m)]
        g = specs[calibration._branch_key("g_shift", magnitude_m)]
        assert m["magnitude_m"] == magnitude_m
        assert g["magnitude_m"] == magnitude_m
        assert m["intervention"].kind == "M_SHIFT"
        assert g["intervention"].kind == "G_SHIFT"
        assert [index for index, value in enumerate(m["intervention"].delta_xyz) if value] == [1]
        assert [index for index, value in enumerate(g["intervention"].delta_xyz) if value] == [0]
        assert abs(m["intervention"].delta_xyz[1]) == magnitude_m
        assert abs(g["intervention"].delta_xyz[0]) == magnitude_m


def test_new_shard_manifest_is_development_only_and_strict(preregistration):
    payload, binding = preregistration
    manifest = calibration.new_shard_manifest(
        payload, binding, shard_index=2, num_shards=8
    )
    assert manifest["scientific_evidence"] is False
    assert manifest["selection_only"] is True
    assert manifest["status"] == "initialized"
    assert manifest["totals"]["assigned_bundle_count"] == 5
    assert manifest["totals"]["assigned_branch_count"] == 40
    calibration.validate_calibration_shard_manifest(
        manifest,
        preregistration=payload,
        preregistration_sha256=binding["sha256"],
    )

    tampered = copy.deepcopy(manifest)
    tampered["scientific_evidence"] = True
    with pytest.raises(ValueError, match="never be scientific"):
        calibration.validate_calibration_shard_manifest(
            tampered,
            preregistration=payload,
            preregistration_sha256=binding["sha256"],
        )


def test_planner_failure_is_terminal_for_branch_but_does_not_raise(
    tmp_path, preregistration
):
    payload, binding = preregistration
    manifest = calibration.new_shard_manifest(
        payload, binding, shard_index=0, num_shards=8
    )
    bundle = manifest["bundles"][0]
    key = bundle["planned_branch_order"][0]
    state = bundle["branches"][key]

    def failed_collector(**_kwargs):
        error = core.PlannerTaskFailure("official plan returned false")
        error.geobind_failure_stage = "planner_success_check"
        raise error

    calibration._collect_one_branch(
        output_root=tmp_path,
        manifest=manifest,
        bundle=bundle,
        state=state,
        task_factory=lambda: object(),
        config={},
        collector=failed_collector,
    )
    assert state["status"] == "planner_task_failure"
    assert state["attempt_count"] == 1
    attempt = state["attempts"][0]
    assert attempt["failure_subtype"] == "motion_plan_failed_unknown"
    receipt = tmp_path / attempt["receipt_relative_path"]
    assert receipt.is_file()
    assert all(
        bundle["branches"][other]["status"] == "not_attempted"
        for other in bundle["planned_branch_order"][1:]
    )


def test_infrastructure_failure_aborts_and_remains_retryable(
    tmp_path, preregistration
):
    payload, binding = preregistration
    manifest = calibration.new_shard_manifest(
        payload, binding, shard_index=0, num_shards=8
    )
    bundle = manifest["bundles"][0]
    state = bundle["branches"][bundle["planned_branch_order"][0]]

    def failed_collector(**_kwargs):
        raise OSError(28, "No space left on device")

    with pytest.raises(OSError):
        calibration._collect_one_branch(
            output_root=tmp_path,
            manifest=manifest,
            bundle=bundle,
            state=state,
            task_factory=lambda: object(),
            config={},
            collector=failed_collector,
        )
    assert state["status"] == "infrastructure_failure"
    assert state["attempts"][-1]["failure_subtype"] == "storage_exhausted"


def _verified_no_grasp_exception() -> AssertionError:
    action_namespace: dict[str, object] = {}
    exec(
        compile(
            "def __init__():\n"
            "    raise AssertionError('target_pose cannot be None for move action.')\n",
            "/tmp/trusted/envs/utils/action.py",
            "exec",
        ),
        action_namespace,
    )
    base_namespace: dict[str, object] = {}
    exec(
        compile(
            "def grasp_actor(action_constructor):\n"
            "    action_constructor()\n",
            "/tmp/trusted/envs/_base_task.py",
            "exec",
        ),
        base_namespace,
    )
    try:
        base_namespace["grasp_actor"](action_namespace["__init__"])
    except AssertionError as error:
        return error
    raise AssertionError("test did not produce the expected exception")


def test_no_grasp_classification_is_narrow_and_preserves_near_misses():
    verified = _verified_no_grasp_exception()
    category, stage = core._classify_collection_failure(
        verified, "official_expert_play_once"
    )
    assert (category, stage) == (
        "planner_task_failure",
        "official_expert_play_once",
    )
    assert core._collection_failure_subtype(
        verified,
        failure_category=category,
        failure_stage=stage,
    ) == "grasp_pose_unavailable"

    near_miss = AssertionError("target_pose cannot be None for move action.")
    category, stage = core._classify_collection_failure(
        near_miss, "official_expert_play_once"
    )
    assert category == "protocol_failure"
    assert core._collection_failure_subtype(
        near_miss,
        failure_category=category,
        failure_stage=stage,
    ) == "assertion_failed_unknown"


def test_preregistration_rejects_axis_or_seed_protocol_drift(preregistration):
    payload, _ = preregistration
    axis_drift = copy.deepcopy(payload)
    axis_drift["intervention_axes_by_task"]["move_pillbottle_pad"]["G_SHIFT"] = 2
    with pytest.raises(ValueError, match="axes drifted"):
        calibration.validate_calibration_preregistration(axis_drift)

    seed_drift = copy.deepcopy(payload)
    seed_drift["candidate_seed_schedule"]["seeds"][-1] = 100
    with pytest.raises(ValueError, match="disjointness"):
        calibration.validate_calibration_preregistration(seed_drift)

    gate_drift = copy.deepcopy(payload)
    gate_drift["selection_gate"]["minimum_complete_groups_of_8"] = 4
    with pytest.raises(ValueError, match="selection gate drifted"):
        calibration.validate_calibration_preregistration(gate_drift)


def test_shard_manifest_survives_sorted_json_round_trip(
    tmp_path, preregistration
):
    payload, binding = preregistration
    manifest = calibration.new_shard_manifest(
        payload,
        binding,
        shard_index=0,
        num_shards=8,
    )

    calibration._publish_manifest(tmp_path, manifest)
    reloaded = calibration._read_json(
        tmp_path / calibration.SHARD_MANIFEST_NAME
    )

    calibration.validate_calibration_shard_manifest(
        reloaded,
        preregistration=payload,
        preregistration_sha256=binding["sha256"],
    )
    assert list(reloaded["bundles"][0]["branches"]) != reloaded["bundles"][0][
        "planned_branch_order"
    ]


def test_eight_shard_merge_preserves_exact_denominator_with_failures(
    tmp_path, preregistration
):
    payload, binding = preregistration
    for shard_index in range(8):
        shard_root = tmp_path / "shards" / f"shard_{shard_index:02d}"
        manifest = calibration.new_shard_manifest(
            payload,
            binding,
            shard_index=shard_index,
            num_shards=8,
        )
        for bundle in manifest["bundles"]:
            for state in bundle["branches"].values():
                attempt_id = (
                    f"s{shard_index}_{bundle['global_ordinal']}_"
                    f"{state['planned_order_index']}"
                )
                error = core.PlannerTaskFailure("synthetic planner failure")
                receipt, receipt_payload = calibration._write_failure_receipt(
                    shard_root,
                    manifest=manifest,
                    bundle=bundle,
                    state=state,
                    attempt_id=attempt_id,
                    category="planner_task_failure",
                    subtype="motion_plan_failed_unknown",
                    stage="planner_success_check",
                    error=error,
                    temporary_path=None,
                    temporary_removed=True,
                )
                state["attempts"].append(
                    calibration._attempt_record_from_receipt(
                        receipt,
                        receipt_payload,
                        output_root=shard_root,
                    )
                )
                state["attempt_count"] = 1
                state["status"] = "planner_task_failure"
        calibration._publish_manifest(shard_root, manifest)

    merged = merger.merge_calibration(
        calibration_root=tmp_path,
        preregistration_path=PREREGISTRATION,
        expected_num_shards=8,
    )

    assert merged["candidate_denominator"]["bundle_count"] == 40
    assert merged["candidate_denominator"]["branch_attempt_slots"] == 320
    assert merged["totals"]["branch_status_counts"] == {
        "planner_task_failure": 320
    }
    assert merged["totals"]["bound_planner_failure_receipt_count"] == 320
    assert len(
        {
            item["bundle_id"]
            for item in merged["candidate_denominator"]["bundle_identities"]
        }
    ) == 40

    first_receipt = next((tmp_path / "shards" / "shard_00" / "_failures").rglob(
        "*.failure.json"
    ))
    first_receipt.write_text(first_receipt.read_text() + " ")
    with pytest.raises(ValueError, match="receipt hash changed"):
        merger.merge_calibration(
            calibration_root=tmp_path,
            preregistration_path=PREREGISTRATION,
            expected_num_shards=8,
        )


def test_existing_shard_identity_must_match_requested_cli(preregistration):
    payload, binding = preregistration
    manifest = calibration.new_shard_manifest(
        payload, binding, shard_index=0, num_shards=8
    )
    calibration._validate_requested_shard_identity(
        manifest, shard_index=0, num_shards=8
    )
    with pytest.raises(ValueError, match="identity differs"):
        calibration._validate_requested_shard_identity(
            manifest, shard_index=0, num_shards=4
        )
    with pytest.raises(ValueError, match="identity differs"):
        calibration._validate_requested_shard_identity(
            manifest, shard_index=1, num_shards=8
        )


def _fake_base_result(bundle, state):
    nuisance = {"fake": "nuisance"}
    return core.BranchResult(
        branch_id=state["branch_id"],
        seed=int(bundle["seed"]),
        task_name=bundle["task"],
        expert_invocation_id="fake-invocation",
        expert_plan_id="fake-plan",
        expert_replanned=True,
        replan_provenance=core.REPLAN_PROVENANCE,
        intervention_kind=state["branch_kind"],
        intervention_applied=False,
        role_delta_xyz_actual=[],
        trajectory_sha256="a" * 64,
        num_role_frames=17,
        non_intervention_scene_fingerprint="b" * 64,
        need_plan=True,
        official_expert_entrypoint="play_once",
        action_path_reused=False,
        intervention_axis=-1,
        intervention_direction=0.0,
        intervention_axis_name=None,
        intervention_direction_name=None,
        intervention=None,
        intervention_audit=None,
        collection_protocol_version=2,
        settle_protocol=core.S0_SETTLE_PROTOCOL,
        post_operation_check_stable_calls=1,
        post_operation_stable=True,
        branch_order_protocol=calibration.BRANCH_ORDER_PROTOCOL,
        planned_order_index=state["planned_order_index"],
        actual_attempt_index=state["planned_order_index"],
        nuisance_capture_protocol=core.NUISANCE_CAPTURE_PROTOCOL,
        pre_operation_nuisance_snapshot=nuisance,
        pre_operation_nuisance_fingerprint=core.stable_fingerprint(nuisance),
        post_settle_nuisance_snapshot=nuisance,
        post_settle_nuisance_fingerprint=core.stable_fingerprint(nuisance),
    )


@pytest.mark.parametrize(
    ("category", "expected_status", "collector_called"),
    [
        ("planner_task_failure", "planner_task_failure", False),
        ("infrastructure_failure", "complete", True),
    ],
)
def test_orphan_failure_receipt_is_reconciled_before_retry(
    tmp_path,
    preregistration,
    monkeypatch,
    category,
    expected_status,
    collector_called,
):
    payload, binding = preregistration
    manifest = calibration.new_shard_manifest(
        payload, binding, shard_index=0, num_shards=8
    )
    bundle = manifest["bundles"][0]
    state = bundle["branches"][bundle["planned_branch_order"][0]]
    assert state["branch_kind"] == "base"
    error = (
        core.PlannerTaskFailure("planner failed")
        if category == "planner_task_failure"
        else OSError(28, "No space left on device")
    )
    receipt, _ = calibration._write_failure_receipt(
        tmp_path,
        manifest=manifest,
        bundle=bundle,
        state=state,
        attempt_id=f"orphan-{category}",
        category=category,
        subtype=(
            "motion_plan_failed_unknown"
            if category == "planner_task_failure"
            else "storage_exhausted"
        ),
        stage="planner_success_check",
        error=error,
        temporary_path=None,
        temporary_removed=True,
    )
    receipt_sha256 = calibration._file_sha256(receipt)
    orphan_temporary = (
        tmp_path
        / "bundles"
        / bundle["task"]
        / f"seed_{bundle['seed']:06d}"
        / "branches"
        / f".{state['branch_id']}.attempt-orphan-{category}.tmp"
    )
    orphan_temporary.mkdir(parents=True)
    calls = []
    fake = _fake_base_result(bundle, state)

    def collector(**kwargs):
        calls.append(kwargs["branch_id"])
        kwargs["output_dir"].mkdir(parents=True)
        (kwargs["output_dir"] / "branch_manifest.json").write_text("{}\n")
        return fake

    monkeypatch.setattr(
        core,
        "_load_and_audit_completed_branch",
        lambda _path: (fake, {}),
    )
    calibration._collect_one_branch(
        output_root=tmp_path,
        manifest=manifest,
        bundle=bundle,
        state=state,
        task_factory=lambda: object(),
        config={},
        collector=collector,
    )

    assert state["status"] == expected_status
    assert bool(calls) is collector_called
    assert state["attempts"][0]["failure_category"] == category
    assert not orphan_temporary.exists()
    assert calibration._file_sha256(receipt) == receipt_sha256


def test_merger_rejects_raw_branch_bound_to_the_wrong_state(
    tmp_path, preregistration, monkeypatch
):
    payload, binding = preregistration
    manifest = calibration.new_shard_manifest(
        payload, binding, shard_index=0, num_shards=8
    )
    bundle = manifest["bundles"][0]
    base_state = bundle["branches"]["base"]
    wrong_state = bundle["branches"]["m_shift_01cm"]
    wrong = _fake_base_result(bundle, base_state)
    branch_root = (
        tmp_path
        / "bundles"
        / bundle["task"]
        / f"seed_{bundle['seed']:06d}"
        / "branches"
        / wrong_state["branch_id"]
    )
    branch_root.mkdir(parents=True)
    branch_manifest = branch_root / "branch_manifest.json"
    branch_manifest.write_text("{}\n")
    wrong_state.update(
        {
            "status": "complete",
            "attempt_count": 1,
            "attempts": [
                {
                    "attempt_id": "wrong-binding",
                    "status": "complete",
                    "failure_category": None,
                    "failure_subtype": None,
                    "failure_stage": None,
                    "receipt_relative_path": None,
                    "receipt_sha256": None,
                    "recorded_at_utc": "2026-08-10T00:00:00+00:00",
                }
            ],
            "branch_relative_path": branch_root.relative_to(tmp_path).as_posix(),
            "branch_manifest_sha256": calibration._file_sha256(branch_manifest),
            "result_summary": calibration._result_summary(wrong),
        }
    )
    monkeypatch.setattr(
        core,
        "_load_and_audit_completed_branch",
        lambda _path: (wrong, {}),
    )


    bundle["branches"] = {
        "m_shift_01cm": wrong_state,
        **{
            key: value
            for key, value in bundle["branches"].items()
            if key != "m_shift_01cm"
        },
    }

    with pytest.raises(ValueError, match="disagrees with plan"):
        merger._audit_shard_artifacts(tmp_path, manifest)
