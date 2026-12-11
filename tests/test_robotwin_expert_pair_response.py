from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
import pytest

from scripts.analysis import audit_robotwin_expert_pair_response as audit_module
from scripts.analysis.audit_robotwin_expert_pair_response import (
    ACTION_HORIZON,
    IK_MODE_DOMINANCE_THRESHOLD,
    MIN_BOOTSTRAP_GROUPS,
    PAIR_FORMAT,
    PRIMARY_ESTIMAND,
    SOURCE_TRAJECTORY_ESTIMAND,
    TRAJECTORY_ESTIMAND,
    _frame0_observation_validation,
    _primary_sample_rows,
    _scientific_manifest_contract,
    _trajectory_rows,
    response_row_from_delta,
    summarize_rows,
)
from scripts.data.generate_robotwin2_matched_interventions import (
    ASSIGNMENT_PROVENANCE,
    NUISANCE_CAPTURE_PROTOCOL,
    ROLE_SIDECAR_DIRECTORY,
    stable_fingerprint,
)
from scripts.data.robotwin_role_sidecar import ROLE_SIDECAR_FORMAT


ACTION_STD = np.ones(14, dtype=np.float64)


def _row(
    kind: str,
    value: float,
    *,
    task: str = "task_a",
    seed: int = 0,
    dimension: int | None = None,
    eligible: bool = True,
):
    delta = np.zeros((ACTION_HORIZON, 14), dtype=np.float64)
    if dimension is None:
        delta[:] = value
    else:
        delta[:, dimension] = value
    return response_row_from_delta(
        task_id=task,
        shared_base_seed=seed,
        intervention_kind=kind,
        delta=delta,
        action_std=ACTION_STD,
        estimand=PRIMARY_ESTIMAND,
        source_estimand=PRIMARY_ESTIMAND,
        primary_eligible=eligible,
        sample_pair_uid=f"{task}:{seed}:{kind}:frame0",
        sham_adjusted_delta=delta if kind in {"m_shift", "g_shift"} else None,
    )


def _trajectory_row(kind: str, value: float, *, crosses: bool | None):
    delta = np.full((ACTION_HORIZON, 14), value, dtype=np.float64)
    return response_row_from_delta(
        task_id="task_a",
        shared_base_seed=0,
        intervention_kind=kind,
        delta=delta,
        action_std=ACTION_STD,
        estimand=TRAJECTORY_ESTIMAND,
        source_estimand=SOURCE_TRAJECTORY_ESTIMAND,
        primary_eligible=False,
        primary_ineligibility_reasons=("post_treatment_trajectory_divergence",),
        sample_pair_uid=f"trajectory:{kind}",
        base_frame_index=5,
        changed_frame_index=6,
        base_action_chunk_crosses_event=crosses,
        changed_action_chunk_crosses_event=False if crosses is not None else None,
    )


def test_summary_separates_m_and_g_and_uses_paired_sham_subtraction():
    rows = [
        _row("sham_replan", 0.1),
        _row("m_shift", 0.5),
        _row("g_shift", 0.2),
        _row("sham_replan", 0.2, seed=1),
        _row("m_shift", 0.8, seed=1),
        _row("g_shift", 0.1, seed=1),
    ]
    result = summarize_rows(rows)
    primary = result["primary_initial_state_layout_response"]
    m_delta = primary["per_kind"]["m_shift"]["sham_subtracted_delta"]
    g_delta = primary["per_kind"]["g_shift"]["sham_subtracted_delta"]
    assert m_delta["distribution"]["mean"] == pytest.approx(0.5)
    assert g_delta["distribution"]["mean"] == pytest.approx(0.0)
    assert all("ratio" not in key for key in primary)


def test_zero_sham_is_valid_and_never_used_as_a_denominator():
    result = summarize_rows(
        [_row("sham_replan", 0.0), _row("m_shift", 0.4), _row("g_shift", 0.2)]
    )
    primary = result["primary_initial_state_layout_response"]
    assert primary["per_kind"]["m_shift"]["sham_subtracted_delta"][
        "distribution"
    ]["mean"] == pytest.approx(0.4)
    assert primary["per_kind"]["g_shift"]["sham_subtracted_delta"][
        "distribution"
    ]["mean"] == pytest.approx(0.2)


def test_small_sample_bootstrap_is_explicitly_unavailable():
    rows = []
    for seed in range(MIN_BOOTSTRAP_GROUPS - 1):
        rows.extend(
            [
                _row("sham_replan", 0.0, seed=seed),
                _row("m_shift", 0.1, seed=seed),
                _row("g_shift", 0.1, seed=seed),
            ]
        )
    ci = summarize_rows(rows)["primary_initial_state_layout_response"]["per_kind"][
        "m_shift"
    ]["sham_subtracted_delta"]["bootstrap_mean_ci95"]
    assert ci == {
        "available": False,
        "reason": "insufficient_independent_task_seed_groups",
        "independent_groups": MIN_BOOTSTRAP_GROUPS - 1,
        "minimum_independent_groups": MIN_BOOTSTRAP_GROUPS,
        "confidence_level": 0.95,
        "mean": pytest.approx(0.1),
        "lower": None,
        "upper": None,
    }


def test_bootstrap_becomes_available_at_preregistered_minimum():
    rows = []
    for seed in range(MIN_BOOTSTRAP_GROUPS):
        task = "task_a" if seed % 2 == 0 else "task_b"
        rows.extend(
            [
                _row("sham_replan", 0.0, task=task, seed=seed),
                _row("m_shift", 0.2, task=task, seed=seed),
                _row("g_shift", 0.1, task=task, seed=seed),
            ]
        )
    ci = summarize_rows(rows)["primary_initial_state_layout_response"]["per_kind"][
        "m_shift"
    ]["sham_subtracted_delta"]["bootstrap_mean_ci95"]
    assert ci["available"] is True
    assert ci["independent_groups"] == MIN_BOOTSTRAP_GROUPS
    assert ci["lower"] == pytest.approx(0.2)
    assert ci["upper"] == pytest.approx(0.2)


def test_frame0_g_is_reported_but_not_a_positive_signal_hard_gate():
    rows = []
    for seed in range(MIN_BOOTSTRAP_GROUPS):
        rows.extend(
            (
                _row("sham_replan", 0.2, seed=seed),
                _row("m_shift", 0.3, seed=seed),
                _row("g_shift", 0.1, seed=seed),
            )
        )
    criteria = audit_module._signal_criteria(summarize_rows(rows))
    assert criteria["m_shift"]["required_for_ready_decision"] is True
    assert criteria["m_shift"]["positive_sham_subtracted_lower_ci"] is True
    assert criteria["g_shift"]["required_for_ready_decision"] is False
    assert criteria["g_shift"]["positive_sham_subtracted_lower_ci"] is False
    assert criteria["g_shift"]["analysis_role"] == (
        "planning_locality_diagnostic_no_required_sign"
    )


def test_per_dimension_and_arm_energy_expose_ik_mode_dominance():
    row = _row("m_shift", 2.0, dimension=4)
    assert row.dominant_dimension == 4
    assert row.max_dimension_energy_fraction == pytest.approx(1.0)
    assert row.max_dimension_energy_fraction > IK_MODE_DOMINANCE_THRESHOLD
    assert row.ik_mode_dominated is True
    assert row.left_joint_energy_fraction == pytest.approx(1.0)
    assert row.right_joint_energy_fraction == pytest.approx(0.0)
    energy = summarize_rows(
        [_row("sham_replan", 0.0), row, _row("g_shift", 1.0, dimension=8)]
    )["primary_initial_state_layout_response"]["per_kind"]["m_shift"]["energy"]
    assert energy["dominant_dimension"] == 4
    assert energy["ik_mode_dominated"] is True


def test_physical_energy_uses_controlled_vector_residual_not_raw_base_delta():
    raw_delta = np.zeros((ACTION_HORIZON, 14), dtype=np.float64)
    raw_delta[:, 4] = 5.0
    controlled_delta = np.zeros((ACTION_HORIZON, 14), dtype=np.float64)
    controlled_delta[:, 8] = 1.0
    m_row = response_row_from_delta(
        task_id="task_a",
        shared_base_seed=0,
        intervention_kind="m_shift",
        delta=raw_delta,
        sham_adjusted_delta=controlled_delta,
        action_std=ACTION_STD,
        estimand=PRIMARY_ESTIMAND,
        source_estimand=PRIMARY_ESTIMAND,
        primary_eligible=True,
    )
    summary = summarize_rows(
        [_row("sham_replan", 0.0), m_row, _row("g_shift", 1.0)]
    )
    payload = summary["primary_initial_state_layout_response"]["per_kind"][
        "m_shift"
    ]
    assert m_row.dominant_dimension == 4
    assert payload["energy"]["dominant_dimension"] == 8
    assert payload["energy"]["definition"] == (
        "energy_of_action_kind_minus_action_sham_at_frame0"
    )
    assert payload["controlled_vector_residual"][
        "nonnegative_rms_is_not_a_significance_test"
    ] is True


def test_trajectory_rows_are_total_effects_and_record_event_crossing():
    summary = summarize_rows(
        [_row("sham_replan", 0), _row("m_shift", 1), _row("g_shift", 1)],
        [_trajectory_row("m_shift", 3.0, crosses=True)],
    )
    payload = summary["trajectory_total_effect_auxiliary"]["m_shift"]
    assert payload["action_chunk_crosses_event"] == {"true": 1}
    assert payload["local_jacobian_interpretation_allowed"] is False


def _write_action_hdf5(
    root: Path,
    branch_id: str,
    actions: np.ndarray,
    *,
    rgb_value: int = 0,
    intrinsic_offset: float = 0.0,
) -> None:
    path = root / branch_id / "data" / "episode0.hdf5"
    path.parent.mkdir(parents=True)
    image = Image.new("RGB", (8, 6), color=(rgb_value, 0, 0))
    encoded_buffer = BytesIO()
    image.save(encoded_buffer, format="PNG")
    encoded = np.frombuffer(encoded_buffer.getvalue(), dtype=np.uint8)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("joint_action/vector", data=actions)
        for side in ("left", "right"):
            handle.create_dataset(
                f"endpose/{side}_endpose", data=np.zeros((actions.shape[0], 7))
            )
            handle.create_dataset(
                f"endpose/{side}_gripper", data=np.zeros(actions.shape[0])
            )
        camera = handle.require_group("observation/head_camera")
        rgb = camera.create_dataset(
            "rgb", (actions.shape[0],), dtype=h5py.vlen_dtype(np.dtype("uint8"))
        )
        for index in range(actions.shape[0]):
            rgb[index] = encoded
        intrinsic = np.repeat(np.eye(3)[None], actions.shape[0], axis=0)
        intrinsic[:, 0, 0] += intrinsic_offset
        camera.create_dataset("intrinsic_cv", data=intrinsic)
        camera.create_dataset(
            "extrinsic_cv",
            data=np.repeat(np.eye(4, dtype=np.float64)[None, :3], actions.shape[0], axis=0),
        )
        camera.create_dataset(
            "cam2world_gl",
            data=np.repeat(np.eye(4, dtype=np.float64)[None], actions.shape[0], axis=0),
        )


def _sample_member(branch: str, pair_member: int, kind: str, *, frame: int = 0):
    return {
        "pair_member": pair_member,
        "branch_id": branch,
        "intervention_kind": "base" if pair_member == 0 else kind,
        "frame_index": frame,
        "action_horizon": ACTION_HORIZON,
        "expert_action_offset": 1,
        "action_chunk_start_frame": frame + 1,
        "action_chunk_end_exclusive": frame + 17,
        "action_chunk_complete": True,
        "branch_num_role_frames": 20,
        "action_chunk_crosses_event": False,
    }


def _minimal_primary_manifest(task: str, kind: str, *, frame: int = 0):
    members = [
        _sample_member("base", 0, kind, frame=frame),
        _sample_member(f"{kind}_branch", 1, kind, frame=frame),
    ]
    sample = {
        "estimand": PRIMARY_ESTIMAND,
        "anchor_stage": "rollout_frame0_post_common_settle_pre_action",
        "primary_eligible": True,
        "intervention_kind": kind,
        "sample_pair_uid": f"{task}:0:{kind}:frame0",
        "event_index": 0,
        "phase_index": 0,
        "progress_bin": 0,
        "members": members,
    }
    return {
        "format": PAIR_FORMAT,
        "task_name": task,
        "shared_base_seed": 0,
        "pairs": [{"intervention_kind": kind, "members": members}],
        "aligned_samples": [sample],
    }


@pytest.mark.parametrize(
    ("task", "kind", "expected_reason"),
    [
        ("scan_object", "g_shift", "scan_object_virtual_g_shift_is_not_rgb_observable"),
        ("beat_block_hammer", "mirror_lr", "actor_x_stress_is_not_a_primary_estimand"),
    ],
)
def test_scan_virtual_g_and_actor_x_stress_are_never_primary(
    tmp_path: Path, task: str, kind: str, expected_reason: str
):
    actions = np.zeros((20, 14), dtype=np.float64)
    _write_action_hdf5(tmp_path, "base", actions)
    _write_action_hdf5(tmp_path, f"{kind}_branch", actions, rgb_value=1)
    manifest = _minimal_primary_manifest(task, kind)
    rows = _primary_sample_rows(
        manifest,
        group_root=tmp_path,
        action_std=ACTION_STD,
        action_cache={},
        scientific_contract=True,
        observation_validation={
            "per_kind": {kind: {"scientific_valid": True, "reasons": []}}
        },
    )
    assert rows[0].primary_eligible is False
    assert expected_reason in rows[0].primary_ineligibility_reasons


def test_primary_row_uses_exact_joint_action_1_to_17_slice(tmp_path: Path):
    base_actions = np.zeros((20, 14), dtype=np.float64)
    changed_actions = np.zeros((20, 14), dtype=np.float64)
    changed_actions[0] = 1000.0
    changed_actions[1:17] = 2.0
    changed_actions[17:] = 999.0
    _write_action_hdf5(tmp_path, "base", base_actions)
    _write_action_hdf5(tmp_path, "m_shift_branch", changed_actions, rgb_value=2)
    manifest = _minimal_primary_manifest("beat_block_hammer", "m_shift")
    row = _primary_sample_rows(
        manifest,
        group_root=tmp_path,
        action_std=ACTION_STD,
        action_cache={},
        scientific_contract=True,
        observation_validation={
            "per_kind": {"m_shift": {"scientific_valid": True, "reasons": []}}
        },
    )[0]
    assert row.base_frame_index == 0
    assert row.changed_frame_index == 0
    assert row.normalized_rms == pytest.approx(2.0)


def test_primary_row_rejects_any_nonzero_frame(tmp_path: Path):
    actions = np.zeros((20, 14), dtype=np.float64)
    _write_action_hdf5(tmp_path, "base", actions)
    _write_action_hdf5(tmp_path, "m_shift_branch", actions, rgb_value=2)
    manifest = _minimal_primary_manifest("beat_block_hammer", "m_shift", frame=1)
    with pytest.raises(ValueError, match="frame_index==0"):
        _primary_sample_rows(
            manifest,
            group_root=tmp_path,
            action_std=ACTION_STD,
            action_cache={},
            scientific_contract=True,
            observation_validation={
                "per_kind": {"m_shift": {"scientific_valid": True, "reasons": []}}
            },
        )


def test_v2_later_row_requires_cross_event_metadata(tmp_path: Path):
    actions = np.zeros((20, 14), dtype=np.float64)
    _write_action_hdf5(tmp_path, "base", actions)
    _write_action_hdf5(tmp_path, "m_shift_branch", actions, rgb_value=2)
    members = [
        _sample_member("base", 0, "m_shift"),
        _sample_member("m_shift_branch", 1, "m_shift"),
    ]
    del members[0]["action_chunk_crosses_event"]
    manifest = {
        "format": PAIR_FORMAT,
        "task_name": "beat_block_hammer",
        "shared_base_seed": 0,
        "aligned_samples": [
            {
                "estimand": SOURCE_TRAJECTORY_ESTIMAND,
                "intervention_kind": "m_shift",
                "sample_pair_uid": "later",
                "event_index": 0,
                "phase_index": 0,
                "progress_bin": 1,
                "members": members,
            }
        ],
    }
    with pytest.raises(ValueError, match="action_chunk_crosses_event"):
        _trajectory_rows(
            manifest,
            group_root=tmp_path,
            action_std=ACTION_STD,
            action_cache={},
        )


def _nuisance_snapshot():
    return {
        "format": NUISANCE_CAPTURE_PROTOCOL,
        "camera_capture_protocol": audit_module.CAMERA_CAPTURE_PROTOCOL,
        "task_name": "beat_block_hammer",
        "task_class": "fake.Task",
        "task_config_sha256": "a" * 64,
        "robot": {
            "left": {"qpos": [0.0], "entity_name": "left", "active_joint_names": ["j"]},
            "right": {"qpos": [0.0], "entity_name": "right", "active_joint_names": ["j"]},
        },
        "cameras": {
            "head_camera": {
                "intrinsic_cv": np.eye(3).tolist(),
                "extrinsic_cv": np.eye(4)[:3].tolist(),
                "cam2world_gl": np.eye(4).tolist(),
            }
        },
        "actors": [{"scene_id": 1, "name": "a", "pose": {"p": [0, 0, 0], "q_wxyz": [1, 0, 0, 0]}, "task_attributes": []}],
        "articulations": [
            {"binding": "left", "name": "left", "qpos": [0], "qlimits": [[-1, 1]], "link_scene_ids": [2], "link_names": ["l"]},
            {"binding": "right", "name": "right", "qpos": [0], "qlimits": [[-1, 1]], "link_scene_ids": [3], "link_names": ["r"]},
        ],
        "virtual_task_state": {},
        "model_identity": {"task_actor_bindings": [], "task_info": {}},
    }


def _scientific_contract_manifest():
    snapshot = _nuisance_snapshot()
    fingerprint = stable_fingerprint(snapshot)

    def branch(branch_id: str):
        return {
            "branch_id": branch_id,
            "nuisance_capture_protocol": NUISANCE_CAPTURE_PROTOCOL,
            "pre_operation_nuisance_snapshot": snapshot,
            "pre_operation_nuisance_fingerprint": fingerprint,
            "post_settle_nuisance_snapshot": snapshot,
            "post_settle_nuisance_fingerprint": fingerprint,
        }

    return {
        "format": PAIR_FORMAT,
        "assignment_provenance": ASSIGNMENT_PROVENANCE,
        "primary_causal_eligible": True,
        "attempt_provenance": {
            "format": audit_module.ATTEMPT_PROVENANCE_FORMAT,
            "mode": "fresh_collection",
            "development_retry_terminal_failure_override": False,
            "prior_terminal_failure_receipts": [],
            "scientific_eligible": True,
        },
        "role_sidecar_contract": {
            "format": ROLE_SIDECAR_FORMAT,
            "directory": ROLE_SIDECAR_DIRECTORY,
        },
        "base": branch("base"),
        "sham": branch("sham"),
        "variants": [branch("m"), branch("g")],
    }


def test_scientific_contract_requires_canonical_filename_and_bound_v2_snapshots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        audit_module,
        "validate_bound_raw_artifacts",
        lambda *_args, **_kwargs: {"validated": True},
    )
    manifest = _scientific_contract_manifest()
    valid, reasons = _scientific_manifest_contract(
        tmp_path / "pair_manifest.json", manifest
    )
    assert valid is True
    assert reasons == []
    valid, reasons = _scientific_manifest_contract(
        tmp_path / "pair_manifest.rebuilt_v2.json", manifest
    )
    assert valid is False
    assert "scientific_manifest_must_be_canonical_pair_manifest_json" in reasons

    retry_manifest = json.loads(json.dumps(manifest))
    retry_manifest["attempt_provenance"].update(
        {
            "mode": "development_retry_terminal_failure",
            "development_retry_terminal_failure_override": True,
            "prior_terminal_failure_receipts": ["failure.json"],
            "scientific_eligible": False,
        }
    )
    valid, reasons = _scientific_manifest_contract(
        tmp_path / "pair_manifest.json", retry_manifest
    )
    assert valid is False
    assert "collection_attempt_is_development_retry_or_rebuild" in reasons
    del manifest["base"]["post_settle_nuisance_snapshot"]
    valid, reasons = _scientific_manifest_contract(
        tmp_path / "pair_manifest.json", manifest
    )
    assert valid is False
    assert "base:post_settle_full_nuisance_snapshot_missing" in reasons


def _observation_manifest(root: Path, *, physical_same_rgb: bool = False):
    actions = np.zeros((20, 14), dtype=np.float64)
    for branch, rgb in (
        ("base", 0),
        ("sham", 0),
        ("m", 0 if physical_same_rgb else 1),
        ("g", 2),
    ):
        _write_action_hdf5(root, branch, actions, rgb_value=rgb)

    def payload(branch_id: str, kind: str):
        return {"branch_id": branch_id, "intervention_kind": kind}

    def pair(branch_id: str, kind: str):
        return {
            "intervention_kind": kind,
            "members": [payload("base", "base"), payload(branch_id, kind)],
        }

    return {
        "base": payload("base", "base"),
        "sham": payload("sham", "sham_replan"),
        "variants": [payload("m", "m_shift"), payload("g", "g_shift")],
        "pairs": [
            pair("sham", "sham_replan"),
            pair("m", "m_shift"),
            pair("g", "g_shift"),
        ],
    }


def test_frame0_hdf5_validation_does_not_require_physical_rgb_equality(
    tmp_path: Path,
):
    report = _frame0_observation_validation(
        _observation_manifest(tmp_path), tmp_path, scientific_contract=False
    )
    m_rgb = report["per_kind"]["m_shift"]["rgb"]
    assert m_rgb["hash_differs_from_base"] is True
    assert m_rgb["physical_rgb_equality_required"] is False
    assert "physical_intervention_not_rgb_observable_at_frame0" not in report[
        "per_kind"
    ]["m_shift"]["reasons"]
    assert report["per_kind"]["sham_replan"]["rgb"]["hash_differs_from_base"] is False
    assert report["scientific_valid"] is False
    assert "full_nuisance_snapshot_unavailable_in_development_v1" in report[
        "per_kind"
    ]["m_shift"]["reasons"]


def test_scientific_frame0_validation_binds_full_qpos_and_hdf5_crosschecks(
    tmp_path: Path,
):
    manifest = _observation_manifest(tmp_path)
    snapshot = _nuisance_snapshot()
    for branch in [manifest["base"], manifest["sham"], *manifest["variants"]]:
        branch["post_settle_nuisance_snapshot"] = snapshot
    for pair in manifest["pairs"]:
        pair["nuisance_diff_audit"] = {
            "passed": True,
            "pre_operation_exact_match": True,
            "undeclared_actor_changes": [],
        }
    report = _frame0_observation_validation(
        manifest, tmp_path, scientific_contract=True
    )
    assert report["scientific_valid"] is True
    for kind in ("sham_replan", "m_shift", "g_shift"):
        assert report["per_kind"][kind]["scientific_valid"] is True
        assert report["per_kind"][kind]["full_nuisance_snapshot_bound"] is True
        assert report["per_kind"][kind][
            "policy_state_joint_action_vector_0_max_abs_difference"
        ] == 0.0


def test_unobservable_physical_frame0_rgb_is_explicitly_invalid(tmp_path: Path):
    report = _frame0_observation_validation(
        _observation_manifest(tmp_path, physical_same_rgb=True),
        tmp_path,
        scientific_contract=False,
    )
    assert "physical_intervention_not_rgb_observable_at_frame0" in report[
        "per_kind"
    ]["m_shift"]["reasons"]


def test_v1_requires_explicit_development_flag(tmp_path: Path, monkeypatch):
    path = tmp_path / "pair_manifest.json"
    path.write_text(
        json.dumps(
            {
                "format": audit_module.LEGACY_PAIR_FORMAT,
                "task_name": "beat_block_hammer",
                "shared_base_seed": 0,
            }
        )
    )
    monkeypatch.setattr(audit_module, "validate_pair_manifest", lambda _: None)
    with pytest.raises(ValueError, match="--development-allow-v1"):
        audit_module._rows_from_manifest(
            path,
            action_std=ACTION_STD,
            action_cache={},
            development_allow_v1=False,
        )
    monkeypatch.setattr(
        audit_module,
        "_frame0_observation_validation",
        lambda *args, **kwargs: {"scientific_valid": False, "per_kind": {}},
    )
    monkeypatch.setattr(audit_module, "_primary_sample_rows", lambda *args, **kwargs: [])
    monkeypatch.setattr(audit_module, "_trajectory_rows", lambda *args, **kwargs: [])
    _, primary, trajectory, contract = audit_module._rows_from_manifest(
        path,
        action_std=ACTION_STD,
        action_cache={},
        development_allow_v1=True,
    )
    assert primary == []
    assert trajectory == []
    assert contract["scientific_canonical"] is False
    assert "scientific_manifest_format_is_not_v2" in contract[
        "scientific_contract_reasons"
    ]


def test_audit_ready_requires_collection_manifest_itself_to_be_scientific_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A bound pair set cannot override a development-only collection ledger."""

    manifest_paths: list[Path] = []
    for task in audit_module.PRIMARY_SCIENTIFIC_TASKS:
        for seed in range(20):
            path = tmp_path / task / f"seed_{seed:06d}" / "pair_manifest.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {
                        "format": PAIR_FORMAT,
                        "task_name": task,
                        "shared_base_seed": seed,
                    }
                ),
                encoding="utf-8",
            )
            manifest_paths.append(path)

    dataset_stats = tmp_path / "dataset_stats.json"
    dataset_stats.write_text(
        json.dumps({"action": {"default": {"global_std": [1.0] * 14}}}),
        encoding="utf-8",
    )
    collection_manifest = tmp_path / "collection_manifest.json"
    collection_manifest.write_text("{}\n", encoding="utf-8")

    def fake_rows_from_manifest(path: Path, **_kwargs):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        return (
            manifest,
            [],
            [],
            {
                "scientific_canonical": True,
                "scientific_contract_reasons": [],
                "frame0_observation_validation": {"scientific_valid": True},
            },
        )

    signal_criteria = {
        kind: {
            "positive_sham_subtracted_lower_ci": True,
            "aggregate_not_single_dimension_mode_dominated": True,
        }
        for kind in audit_module.PHYSICAL_KINDS
    }
    monkeypatch.setattr(
        audit_module,
        "validate_bound_collection_manifest",
        lambda *_args, **_kwargs: {
            "scientific_ready": False,
            "selection_population": audit_module.SCIENTIFIC_SELECTION_POPULATION,
            "scientific_eligible_groups": len(manifest_paths),
        },
    )
    monkeypatch.setattr(audit_module, "_rows_from_manifest", fake_rows_from_manifest)
    monkeypatch.setattr(audit_module, "summarize_rows", lambda *_args: {})
    monkeypatch.setattr(
        audit_module, "_signal_criteria", lambda _summary: signal_criteria
    )

    report = audit_module.audit(
        manifest_paths,
        dataset_stats=dataset_stats,
        collection_manifest=collection_manifest,
        development_allow_unpinned_dataset_stats=True,
    )

    assert report["collection_manifest"]["scientific_ready"] is False
    assert report["coverage"]["complete_scientific_grid"] is True
    assert report["scientific_canonical"] is False
    assert report["dataset_stats"]["official_release_match"] is False
    assert report["decision"] == "DEVELOPMENT_ONLY_NOT_SCIENTIFIC_READY"


def test_unpinned_but_well_formed_dataset_stats_are_rejected_by_default(
    tmp_path: Path,
):
    dataset_stats = tmp_path / "dataset_stats.json"
    dataset_stats.write_text(
        json.dumps({"action": {"default": {"global_std": [1.0] * 14}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not the pinned official"):
        audit_module.audit(
            [tmp_path / "not_reached_pair_manifest.json"],
            dataset_stats=dataset_stats,
        )
    assert audit_module.CANONICAL_DATASET_STATS_SHA256 == (
        "7a02c46cfc8c5e746c0afbe41fca73f723eda34cbc083f8ca54f76d8f7468095"
    )
