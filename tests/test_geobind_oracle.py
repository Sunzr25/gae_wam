from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gae_wam.models.backbones.geobind_oracle import (
    ConditionalRelationResidual,
    build_raw_xyz_features,
    build_role_condition_features,
    build_typed_relation_features,
    keep_relation_metadata_only,
    paired_response_metrics,
    symmetric_fixed_context_response,
)
from scripts.analysis.run_geobind_oracle_gate import (
    CANONICAL_PROVENANCE,
    CANONICAL_REPLAN_PROVENANCE,
    ORACLE_SCHEMA_VERSION,
    SCIENTIFIC_FROZEN_CACHE_FIELDS,
    _bootstrap_mean_ci,
    _controlled_action_diagnostics,
    _controlled_pair_indices,
    load_oracle_archive,
    make_split,
    run_gate,
)
from scripts.data.generate_robotwin2_matched_interventions import (
    ASSIGNMENT_PROVENANCE as CANONICAL_ASSIGNMENT_PROVENANCE,
    PAIR_FORMAT,
)
from scripts.data.robotwin_role_sidecar import (
    ROLE_SIDECAR_FORMAT,
    ROLE_SIDECAR_VERSION,
)
from scripts.data.produce_geobind_frozen_cache import (
    ACTION_TARGET_SEMANTICS,
    BASE_ACTION_SEMANTICS,
    BASE_ACTION_SOURCE,
    BASE_HIDDEN_POOLING,
    CACHE_PROVENANCE as FROZEN_CACHE_PROVENANCE,
    CANONICAL_ACTION_HORIZON,
    CANONICAL_CHECKPOINT_SHA256,
    CANONICAL_DATASET_STATS_SHA256,
    CANONICAL_QWEN_CONTEXT_LEN,
    CANONICAL_RELEASE_REPOSITORY,
    CANONICAL_RELEASE_REVISION,
    CANONICAL_RELEASE_CONFIG_SHA256,
    CANONICAL_ROBOTWIN_CAMERA_LAYOUT,
    COLLECTION_FORMAT,
    COLLECTION_MANIFEST_NAME,
    EXPERT_ACTION_OFFSET,
    EXPERT_ACTION_SOURCE,
    HIDDEN_CAPTURE,
    IMAGE_DECODE_SEMANTICS,
    INSTRUCTION_PROVENANCE,
    OBSERVATION_HASH_SEMANTICS,
    REQUIRED_ACTION_DIM,
)


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _canonical_hash(payload) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def test_raw_xyz_is_metric_signed_and_nan_safe():
    xyz = torch.tensor(
        [[[0.10, -0.20, 0.30], [float("nan"), 7.0, 8.0]]]
    )
    valid = torch.tensor([[True, True]])
    encoded = build_raw_xyz_features(
        xyz, valid, workspace_scale=torch.tensor([0.5, 1.0, 2.0])
    )
    torch.testing.assert_close(
        encoded,
        torch.tensor([[0.20, -0.20, 0.15, 0.0, 0.0, 0.0, 1.0, 0.0]]),
    )


def test_typed_edges_use_semantic_assignments_not_slot_arm_alignment():
    eef = torch.tensor([[[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    manipuland = torch.tensor([[[0.8, 0.2, 0.0], [0.0, 0.0, 0.0]]])
    goal = torch.tensor([[[0.8, 0.6, 0.0], [0.0, 0.0, 0.0]]])
    feature = build_typed_relation_features(
        eef_xyz=eef,
        eef_valid=torch.tensor([[True, True]]),
        manipuland_xyz=manipuland,
        manipuland_valid=torch.tensor([[True, False]]),
        goal_xyz=goal,
        goal_valid=torch.tensor([[True, False]]),

        manipuland_eef_assignment=torch.tensor(
            [[[False, True], [False, False]]]
        ),
        manipuland_goal_assignment=torch.tensor(
            [[[True, False], [False, False]]]
        ),
    )
    assert feature.shape == (1, 40)
    eef_edges = feature[0, :12].reshape(2, 2, 3)
    goal_edges = feature[0, 12:24].reshape(2, 2, 3)
    torch.testing.assert_close(eef_edges[0, 0], torch.zeros(3))
    torch.testing.assert_close(eef_edges[0, 1], torch.tensor([-0.2, 0.2, 0.0]))
    torch.testing.assert_close(goal_edges[0, 0], torch.tensor([0.0, 0.4, 0.0]))
    assert int((feature[0, 32:] > 0).sum()) == 2


def test_handover_can_activate_both_eef_edges_and_null_geometry_is_exact_zero():
    common = {
        "eef_xyz": torch.tensor([[[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]]]),
        "eef_valid": torch.ones(1, 2, dtype=torch.bool),
        "manipuland_xyz": torch.tensor([[[0.0, 0.0, 0.0], [float("nan")] * 3]]),
        "manipuland_valid": torch.tensor([[True, False]]),
        "goal_xyz": torch.tensor([[[0.0, 0.4, 0.0], [float("nan")] * 3]]),
        "goal_valid": torch.tensor([[True, False]]),
    }
    handover = build_typed_relation_features(
        **common,
        manipuland_eef_assignment=torch.tensor(
            [[[True, True], [False, False]]]
        ),
        manipuland_goal_assignment=torch.zeros(1, 2, 2, dtype=torch.bool),
    )
    validity = handover[0, 32:].reshape(2, 4)
    assert validity[0, :2].tolist() == [1.0, 1.0]

    inactive = build_typed_relation_features(
        **common,
        manipuland_eef_assignment=torch.zeros(1, 2, 2, dtype=torch.bool),
        manipuland_goal_assignment=torch.zeros(1, 2, 2, dtype=torch.bool),
    )
    assert torch.equal(inactive, torch.zeros_like(inactive))


def test_context_condition_is_separate_and_conditional_null_is_exact():
    condition = build_role_condition_features(
        torch.tensor([[0.1, float("nan")]]),
        torch.tensor([[True, True]]),
        torch.tensor([2.0]),
    )
    torch.testing.assert_close(
        condition, torch.tensor([[0.1, 0.0, 1.0, 0.0, 2.0]])
    )

    torch.manual_seed(3)
    model = ConditionalRelationResidual(
        context_dim=5, relation_dim=40, action_dim=4, hidden_dim=16
    )
    context = torch.randn(3, 5)
    relation = torch.randn(3, 40, requires_grad=True)
    null = model(context, torch.zeros_like(relation))
    assert torch.equal(null, torch.zeros_like(null))
    loss = model(context, relation).square().sum()
    loss.backward()
    assert relation.grad is not None
    assert float(relation.grad.abs().sum()) > 0.0


def test_fixed_context_response_cannot_use_context_change_as_intervention():
    torch.manual_seed(31)
    model = ConditionalRelationResidual(
        context_dim=5, relation_dim=40, action_dim=4, hidden_dim=16
    )
    context = torch.randn(2, 5) * 10.0
    relation = torch.randn(1, 40).repeat(2, 1)
    pairs = torch.tensor([[0, 1]])


    observational_delta = model(context[1:], relation[1:]) - model(
        context[:1], relation[:1]
    )
    assert float(observational_delta.abs().sum()) > 0.0

    symmetric, in_base, in_intervention = symmetric_fixed_context_response(
        model, context, relation, pairs
    )
    assert torch.equal(symmetric, torch.zeros_like(symmetric))
    assert torch.equal(in_base, torch.zeros_like(in_base))
    assert torch.equal(in_intervention, torch.zeros_like(in_intervention))

    changed = relation.clone()
    changed[1, 0] += 0.25
    symmetric, _, _ = symmetric_fixed_context_response(
        model, context, changed, pairs
    )
    assert float(symmetric.abs().sum()) > 0.0


def test_meta_only_control_preserves_validity_but_removes_metric_values():
    relation = torch.randn(3, 40)
    relation[:, -8:] = torch.randint(0, 2, (3, 8)).float()
    meta = keep_relation_metadata_only(relation)
    assert torch.equal(meta[:, :32], torch.zeros_like(meta[:, :32]))
    assert torch.equal(meta[:, -8:], relation[:, -8:])


def test_perfect_paired_response_metrics():
    target = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 2.0], [0.0, 0.0], [3.0, 4.0]]
    )
    pairs = torch.tensor([[0, 1], [2, 3], [4, 5]])
    metrics = paired_response_metrics(target, target, pairs)
    assert metrics.pair_count == 3
    assert metrics.cosine_coverage == pytest.approx(1.0)
    assert metrics.cosine_mean == pytest.approx(1.0)
    assert metrics.element_r2 == pytest.approx(1.0)
    assert metrics.magnitude_r2 == pytest.approx(1.0)


def _scientific_archive(path, *, reused_plan: bool = False) -> None:
    rng = np.random.default_rng(7)
    tasks = [f"task_{index}" for index in range(4)]
    seeds_per_task = 20
    kinds = ("m_shift", "g_shift", "mirror_lr", "sham_replan")
    pairs_per_task = seeds_per_task * len(kinds)
    n = len(tasks) * pairs_per_task * 2
    task_id = np.empty(n, dtype="U16")
    sample_id = np.empty(n, dtype="U32")
    episode_id = np.empty(n, dtype=np.int64)
    pair_id = np.empty(n, dtype=np.int64)
    pair_member = np.empty(n, dtype=np.int64)
    intervention_kind = np.empty(n, dtype="U16")
    expert_plan_id = np.empty(n, dtype="U32")
    replan_provenance = np.full(n, CANONICAL_REPLAN_PROVENANCE, dtype="U48")
    intervention_applied = np.zeros(n, dtype=bool)
    expert_replanned = np.ones(n, dtype=bool)
    action_path_reused = np.zeros(n, dtype=bool)
    role_delta_xyz_actual = np.zeros((n, 2, 3), dtype=np.float32)
    role_delta_valid = np.zeros((n, 2), dtype=bool)
    base_group_id = np.empty(n, dtype="U32")
    branch_pair_uid = np.empty(n, dtype="U64")
    event_index = np.zeros(n, dtype=np.int64)
    phase_index = np.zeros(n, dtype=np.int64)
    progress_bin = np.zeros(n, dtype=np.int64)
    phase_progress = np.zeros(n, dtype=np.float32)
    frame_index = np.zeros(n, dtype=np.int64)
    estimand = np.full(n, "initial_state_layout_response", dtype="U40")
    primary_eligible = np.zeros(n, dtype=np.bool_)
    anchor_stage = np.full(
        n,
        "rollout_frame0_post_common_settle_pre_action",
        dtype="U56",
    )
    action_chunk_crosses_event = np.zeros(n, dtype=np.bool_)
    action_chunk_crosses_event_known = np.ones(n, dtype=np.bool_)
    scene_nuisance_hash = np.empty(n, dtype="U64")
    task_context_hash = np.empty(n, dtype="U64")
    role_schema_hash = np.full(n, _hash("role-schema-v1"), dtype="U64")
    assignment_provenance = np.full(
        n, CANONICAL_ASSIGNMENT_PROVENANCE, dtype="U64"
    )
    intervention_axis = np.full(n, -1, dtype=np.int64)
    intervention_direction = np.zeros(n, dtype=np.float32)

    eef_xyz = np.zeros((n, 2, 3), dtype=np.float32)
    eef_xyz[:, 0, 0] = -0.25
    eef_xyz[:, 1, 0] = 0.25
    eef_valid = np.ones((n, 2), dtype=bool)
    manipuland_xyz = np.full((n, 2, 3), np.nan, dtype=np.float32)
    manipuland_valid = np.zeros((n, 2), dtype=bool)
    goal_xyz = np.full((n, 2, 3), np.nan, dtype=np.float32)
    goal_valid = np.zeros((n, 2), dtype=bool)
    manipuland_eef_assignment = np.zeros((n, 2, 2), dtype=bool)
    manipuland_goal_assignment = np.zeros((n, 2, 2), dtype=bool)
    base_action = np.zeros(
        (n, CANONICAL_ACTION_HORIZON, REQUIRED_ACTION_DIM), dtype=np.float32
    )
    action_target = np.zeros_like(base_action)

    row = 0
    pair = 0
    for task_index, task in enumerate(tasks):
        for seed_index in range(seeds_per_task):
            base_manip = np.asarray(
                [-0.10 + 0.002 * seed_index, -0.06 + 0.01 * task_index, 0.35],
                dtype=np.float32,
            )
            fixed_goal = np.asarray([0.15, 0.20, 0.35], dtype=np.float32)
            group = f"{task}:seed-{seed_index}"
            for kind in kinds:
                axis = {
                    "m_shift": 1,
                    "g_shift": 0,
                    "mirror_lr": 0,
                    "sham_replan": -1,
                }[kind]
                direction = 0.0 if kind == "sham_replan" else 1.0
                pair_uid = f"{group}:{kind}:event-0:frame-0"
                for member in (0, 1):
                    current = row
                    sample_id[current] = f"{task}-{seed_index}-{kind}-{member}"
                    task_id[current] = task
                    episode_id[current] = seed_index
                    base_group_id[current] = group
                    branch_pair_uid[current] = pair_uid
                    pair_id[current] = pair
                    pair_member[current] = member
                    intervention_kind[current] = "base" if member == 0 else kind
                    primary_eligible[current] = kind != "mirror_lr"
                    plan_suffix = (
                        "base"
                        if member == 0
                        else f"changed-{kind}"
                    )
                    if reused_plan and member == 1 and pair == 0:
                        plan_suffix = "base"
                    expert_plan_id[current] = f"plan-{group}-{plan_suffix}"
                    intervention_applied[current] = (
                        member == 1 and kind != "sham_replan"
                    )
                    scene_nuisance_hash[current] = _hash(f"scene-{group}")
                    task_context_hash[current] = _hash(f"context-{task}")
                    intervention_axis[current] = axis
                    intervention_direction[current] = direction
                    manip = base_manip.copy()
                    goal = fixed_goal.copy()
                    if member == 1 and kind == "m_shift":
                        manip[1] += 0.04
                        role_delta_xyz_actual[current, 0, 1] = 0.04
                        role_delta_valid[current, 0] = True
                    elif member == 1 and kind == "g_shift":
                        goal[0] += 0.04
                        role_delta_xyz_actual[current, 0, 0] = 0.04
                        role_delta_valid[current, 0] = True
                    elif member == 1 and kind == "mirror_lr":
                        before_x = manip[0]
                        manip[0] *= -1.0
                        goal[0] *= -1.0
                        role_delta_xyz_actual[current, 0, 0] = manip[0] - before_x
                        role_delta_valid[current, 0] = True
                    manipuland_xyz[current, 0] = manip
                    manipuland_valid[current, 0] = True
                    goal_xyz[current, 0] = goal
                    goal_valid[current, 0] = True
                    manipuland_eef_assignment[current, 0, 0] = True
                    manipuland_goal_assignment[current, 0, 0] = True

                    response = np.asarray(
                        [
                            2.0 * (manip[1] - eef_xyz[current, 0, 1]),
                            2.0 * (goal[0] - manip[0]),
                        ],
                        dtype=np.float32,
                    )
                    action_target[current] = np.tile(
                        response, (CANONICAL_ACTION_HORIZON, REQUIRED_ACTION_DIM // 2)
                    )
                    row += 1
                pair += 1

    selected_pair_manifests = [
        {
            "relative_path": (
                f"{task}/seed_{seed_index:06d}/"
                "pair_manifest.json"
            ),
            "sha256": _hash(f"{task}:{seed_index}:pair-manifest"),
        }
        for task in tasks
        for seed_index in range(seeds_per_task)
    ]
    pair_manifest_name = "pair_manifest.json"
    pair_manifest_selection_sha256 = _canonical_hash(
        {
            "pair_manifest_name": pair_manifest_name,
            "selected_pair_manifests": selected_pair_manifests,
        }
    )

    np.savez_compressed(
        path,
        schema_version=np.asarray(ORACLE_SCHEMA_VERSION, dtype=np.int64),
        provenance=np.asarray(CANONICAL_PROVENANCE),
        scientific_canonical=np.asarray(True, dtype=np.bool_),
        collection_manifest_bound=np.asarray(True, dtype=np.bool_),
        collection_manifest_name=np.asarray(COLLECTION_MANIFEST_NAME),
        collection_manifest_sha256=np.asarray(_hash("collection-manifest")),
        collection_manifest_format=np.asarray(COLLECTION_FORMAT),
        collection_scientific_ready=np.asarray(True, dtype=np.bool_),
        collection_pair_manifest_selection_sha256=np.asarray(
            pair_manifest_selection_sha256
        ),
        collector_pair_format=np.asarray(PAIR_FORMAT),
        role_sidecar_format=np.asarray(ROLE_SIDECAR_FORMAT),
        role_sidecar_version=np.asarray(ROLE_SIDECAR_VERSION, dtype=np.int64),
        sample_id=sample_id,
        task_id=task_id,
        episode_id=episode_id,
        base_group_id=base_group_id,
        branch_pair_uid=branch_pair_uid,
        pair_id=pair_id,
        pair_member=pair_member,
        intervention_kind=intervention_kind,
        expert_replanned=expert_replanned,
        expert_plan_id=expert_plan_id,
        replan_provenance=replan_provenance,
        intervention_applied=intervention_applied,
        action_path_reused=action_path_reused,
        role_delta_xyz_actual=role_delta_xyz_actual,
        role_delta_valid=role_delta_valid,
        event_index=event_index,
        phase_index=phase_index,
        progress_bin=progress_bin,
        phase_progress=phase_progress,
        frame_index=frame_index,
        estimand=estimand,
        primary_eligible=primary_eligible,
        anchor_stage=anchor_stage,
        action_chunk_crosses_event=action_chunk_crosses_event,
        action_chunk_crosses_event_known=action_chunk_crosses_event_known,
        scene_nuisance_hash=scene_nuisance_hash,
        task_context_hash=task_context_hash,
        role_schema_hash=role_schema_hash,
        assignment_provenance=assignment_provenance,
        intervention_axis=intervention_axis,
        intervention_direction=intervention_direction,
        base_hidden=rng.normal(size=(n, 4)).astype(np.float32) * 1e-3,
        base_action=base_action,
        action_target=action_target,
        raw_xyz=np.zeros((n, 2, 3), dtype=np.float32),
        raw_xyz_valid=np.zeros((n, 2), dtype=bool),
        eef_xyz=eef_xyz,
        eef_valid=eef_valid,
        manipuland_xyz=manipuland_xyz,
        manipuland_valid=manipuland_valid,
        goal_xyz=goal_xyz,
        goal_valid=goal_valid,
        manipuland_eef_assignment=manipuland_eef_assignment,
        manipuland_goal_assignment=manipuland_goal_assignment,
        gripper_state=np.zeros((n, 2), dtype=np.float32),
        gripper_valid=np.ones((n, 2), dtype=bool),
        phase=np.zeros(n, dtype=np.float32),
        workspace_scale=np.asarray([0.5, 0.5, 0.5], dtype=np.float32),
        frozen_cache_provenance=np.asarray(FROZEN_CACHE_PROVENANCE),
        frozen_cache_sha256=np.asarray(_hash("frozen-cache")),
        frozen_checkpoint_sha256=np.asarray(CANONICAL_CHECKPOINT_SHA256),
        action_normalization_sha256=np.asarray(CANONICAL_DATASET_STATS_SHA256),
        base_action_source=np.asarray(BASE_ACTION_SOURCE),
        base_action_semantics=np.asarray(BASE_ACTION_SEMANTICS),
        expert_action_source=np.asarray(EXPERT_ACTION_SOURCE),
        base_hidden_pooling=np.asarray(BASE_HIDDEN_POOLING),
        hidden_capture=np.asarray(HIDDEN_CAPTURE),
        observation_hash_semantics=np.asarray(OBSERVATION_HASH_SEMANTICS),
        action_target_semantics=np.asarray(ACTION_TARGET_SEMANTICS),
        image_decode_semantics=np.asarray(IMAGE_DECODE_SEMANTICS),
        action_horizon=np.asarray(CANONICAL_ACTION_HORIZON, dtype=np.int64),
        expert_action_offset=np.asarray(EXPERT_ACTION_OFFSET, dtype=np.int64),
        action_dim=np.asarray(REQUIRED_ACTION_DIM, dtype=np.int64),
        qwen_context_len=np.asarray(CANONICAL_QWEN_CONTEXT_LEN, dtype=np.int64),
        robotwin_camera_layout=np.asarray(CANONICAL_ROBOTWIN_CAMERA_LAYOUT),
        release_config_sha256=np.asarray(CANONICAL_RELEASE_CONFIG_SHA256),
        flux2_model_sha256=np.asarray(_hash("flux2-model")),
        ae_model_sha256=np.asarray(_hash("ae-model")),
        flux2_source_sha256=np.asarray(_hash("flux2-source")),
        qwen3_model_sha256=np.asarray(_hash("qwen3-model")),
        instruction_manifest_sha256=np.asarray(_hash("instruction-manifest")),
        instruction_provenance=np.asarray(INSTRUCTION_PROVENANCE),
        inference_config_sha256=np.asarray(_hash("inference-config")),
        canonical_release_repository=np.asarray(CANONICAL_RELEASE_REPOSITORY),
        canonical_release_revision=np.asarray(CANONICAL_RELEASE_REVISION),
        pair_manifest_name=np.asarray(pair_manifest_name),
        pair_manifest_selection_sha256=np.asarray(
            pair_manifest_selection_sha256
        ),
        selected_pair_manifest_relative_path=np.asarray(
            [record["relative_path"] for record in selected_pair_manifests]
        ),
        selected_pair_manifest_sha256=np.asarray(
            [record["sha256"] for record in selected_pair_manifests]
        ),
    )


def _rewrite_npz(source, target, *, remove=(), **updates) -> None:
    with np.load(source, allow_pickle=False) as archive:
        payload = {
            name: archive[name].copy()
            for name in archive.files
            if name not in set(remove)
        }
    payload.update(updates)
    np.savez_compressed(target, **payload)


def test_scientific_frozen_cache_contract_rejects_missing_or_wrong_metadata(
    tmp_path,
):
    archive = tmp_path / "oracle.npz"
    _scientific_archive(archive)

    missing = tmp_path / "missing_metadata.npz"
    _rewrite_npz(archive, missing, remove={"hidden_capture"})
    with pytest.raises(ValueError, match="missing frozen-cache evidence"):
        load_oracle_archive(missing, scientific=True)

    bad_cases = (
        ("cache_provenance", {"frozen_cache_provenance": np.asarray("wrong")}, "frozen_cache_provenance"),
        ("checkpoint_pin", {"frozen_checkpoint_sha256": np.asarray(_hash("wrong"))}, "expected pinned"),
        ("stats_pin", {"action_normalization_sha256": np.asarray(_hash("wrong"))}, "expected pinned"),
        ("release_pin", {"release_config_sha256": np.asarray(_hash("wrong"))}, "expected pinned"),
        ("action_semantics", {"base_action_semantics": np.asarray("normalized")}, "base_action_semantics"),
        (
            "instruction_provenance",
            {"instruction_provenance": np.asarray("task_name_fallback")},
            "instruction_provenance",
        ),
        (
            "observation_semantics",
            {"observation_hash_semantics": np.asarray("wrong")},
            "observation_hash_semantics",
        ),
        (
            "image_decode_semantics",
            {"image_decode_semantics": np.asarray("wrong")},
            "image_decode_semantics",
        ),
        (
            "release_repository",
            {"canonical_release_repository": np.asarray("wrong/repository")},
            "canonical_release_repository",
        ),
        (
            "release_revision",
            {"canonical_release_revision": np.asarray("0" * 40)},
            "canonical_release_revision",
        ),
        ("horizon", {"action_horizon": np.asarray(15)}, "action_horizon=15"),
        ("horizon_type", {"action_horizon": np.asarray(16.5)}, "integer scalar"),
        ("qwen_length", {"qwen_context_len": np.asarray(127)}, "qwen_context_len=127"),
        (
            "manifest_name",
            {"pair_manifest_name": np.asarray("pair_manifest.rebuilt_v2.json")},
            "canonical collector manifest",
        ),
    )
    for label, updates, message in bad_cases:
        invalid = tmp_path / f"bad_{label}.npz"
        _rewrite_npz(archive, invalid, **updates)
        with pytest.raises((ValueError, TypeError), match=message):
            load_oracle_archive(invalid, scientific=True)


def test_scientific_contract_rejects_shape_hidden_alignment_and_hash_forgery(
    tmp_path,
):
    archive = tmp_path / "oracle.npz"
    _scientific_archive(archive)
    with np.load(archive, allow_pickle=False) as stored:
        base_action = stored["base_action"].copy()
        action_target = stored["action_target"].copy()
        n = len(stored["sample_id"])

    bad_shape = tmp_path / "bad_shape.npz"
    _rewrite_npz(
        archive,
        bad_shape,
        base_action=base_action[:, 0, :2],
        action_target=action_target[:, 0, :2],
    )
    with pytest.raises(ValueError, match="exact shape"):
        load_oracle_archive(bad_shape, scientific=True)

    constant_hidden = tmp_path / "constant_hidden.npz"
    _rewrite_npz(
        archive, constant_hidden, base_hidden=np.zeros((n, 4), dtype=np.float32)
    )
    with pytest.raises(ValueError, match="nonconstant frozen ImageWAM"):
        load_oracle_archive(constant_hidden, scientific=True)

    bad_bin = tmp_path / "bad_bin.npz"
    _rewrite_npz(
        archive,
        bad_bin,
        progress_bin=np.full(n, 4, dtype=np.int64),
        phase_progress=np.full(n, 0.4, dtype=np.float32),
        frame_index=np.ones(n, dtype=np.int64),
        estimand=np.full(n, "trajectory_total_effect_auxiliary", dtype="U40"),
        primary_eligible=np.zeros(n, dtype=np.bool_),
        anchor_stage=np.full(
            n, "semantic_event_progress_alignment", dtype="U40"
        ),
    )
    with pytest.raises(ValueError, match="pre-registered bins"):
        load_oracle_archive(bad_bin, scientific=True)

    bad_phase = tmp_path / "bad_phase.npz"
    phase = np.zeros(n, dtype=np.float32)
    phase[0] = 1.0
    _rewrite_npz(archive, bad_phase, phase=phase)
    with pytest.raises(ValueError, match="phase must equal phase_index"):
        load_oracle_archive(bad_phase, scientific=True)

    bad_assignment = tmp_path / "bad_assignment.npz"
    _rewrite_npz(
        archive,
        bad_assignment,
        assignment_provenance=np.full(n, "invented", dtype="U8"),
    )
    with pytest.raises(ValueError, match="canonical value"):
        load_oracle_archive(bad_assignment, scientific=True)

    malformed_hash = tmp_path / "malformed_hash.npz"
    role_hashes = np.full(n, _hash("role-schema-v1"), dtype="U64")
    role_hashes[0] = "not-a-sha256"
    _rewrite_npz(archive, malformed_hash, role_schema_hash=role_hashes)
    with pytest.raises(ValueError, match="lowercase SHA-256"):
        load_oracle_archive(malformed_hash, scientific=True)

    bad_selection = tmp_path / "bad_selection.npz"
    _rewrite_npz(
        archive,
        bad_selection,
        pair_manifest_selection_sha256=np.asarray(_hash("forged-selection")),
    )
    with pytest.raises(ValueError, match="disagrees with selected records"):
        load_oracle_archive(bad_selection, scientific=True)


def test_development_mode_keeps_legacy_action_and_metadata_compatibility(tmp_path):
    scientific_archive = tmp_path / "scientific.npz"
    _scientific_archive(scientific_archive)
    with np.load(scientific_archive, allow_pickle=False) as stored:
        base_action = stored["base_action"][:, 0, :2].copy()
        action_target = stored["action_target"][:, 0, :2].copy()
        n = len(stored["sample_id"])
    development_archive = tmp_path / "development.npz"
    _rewrite_npz(
        scientific_archive,
        development_archive,
        remove=SCIENTIFIC_FROZEN_CACHE_FIELDS,
        schema_version=np.asarray(1, dtype=np.int64),
        provenance=np.asarray("development-fixture"),
        base_hidden=np.zeros((n, 4), dtype=np.float32),
        base_action=base_action,
        action_target=action_target,
    )
    data = load_oracle_archive(development_archive, scientific=False)
    assert data.n == n
    assert data.base_action.shape == (n, 2)


def test_scientific_contract_and_pair_split_are_fail_closed(tmp_path):
    archive = tmp_path / "oracle.npz"
    _scientific_archive(archive)
    data = load_oracle_archive(archive, scientific=True)
    assert data.n == 640
    assert data.relation_features.shape == (640, 40)
    split = make_split(data, mode="task", seed=42)
    pair_sets = [set(data.pair_id[index].tolist()) for index in (split.train, split.validation, split.test)]
    assert not (pair_sets[0] & pair_sets[1])
    assert not (pair_sets[0] & pair_sets[2])
    assert not (pair_sets[1] & pair_sets[2])

    named = make_split(
        data,
        mode="task",
        seed=42,
        test_task="task_3",
        validation_task="task_2",
    )
    assert set(data.task_id[named.test]) == {"task_3"}
    assert set(data.task_id[named.validation]) == {"task_2"}

    reused = tmp_path / "reused.npz"
    _scientific_archive(reused, reused_plan=True)
    with pytest.raises(ValueError, match="reused one expert plan id"):
        load_oracle_archive(reused, scientific=True)

    crossed_seed = tmp_path / "crossed_seed.npz"
    changed_episode = data.episode_id.copy()
    changed_episode[1] += 1
    _rewrite_npz(archive, crossed_seed, episode_id=changed_episode)
    with pytest.raises(ValueError, match="crosses source episode/seed"):
        load_oracle_archive(crossed_seed, scientific=True)

    misaligned = tmp_path / "misaligned.npz"
    changed_progress = data.phase_progress.copy()
    changed_progress[1] = 0.75
    _rewrite_npz(archive, misaligned, phase_progress=changed_progress)
    with pytest.raises(ValueError, match="quantization of phase_progress"):
        load_oracle_archive(misaligned, scientific=True)

    missing_sham = tmp_path / "missing_sham.npz"
    with np.load(archive, allow_pickle=False) as stored:
        stored_groups = stored["base_group_id"].astype(str)
        stored_pair_uids = stored["branch_pair_uid"].astype(str)
        keep = ~(
            (stored_groups == "task_0:seed-0")
            & (np.char.find(stored_pair_uids, "sham_replan") >= 0)
        )
        missing_payload = {
            name: (
                stored[name][keep].copy()
                if stored[name].ndim >= 1 and stored[name].shape[0] == len(keep)
                else stored[name].copy()
            )
            for name in stored.files
        }
    np.savez_compressed(missing_sham, **missing_payload)
    with pytest.raises(ValueError, match="lacks matched branches"):
        load_oracle_archive(missing_sham, scientific=True)

    crossed_primary = tmp_path / "crossed_primary.npz"
    crossings = data.action_chunk_crosses_event.copy()
    crossings[:2] = True
    _rewrite_npz(
        archive,
        crossed_primary,
        action_chunk_crosses_event=crossings,
    )
    with pytest.raises(ValueError, match="cannot be primary"):
        load_oracle_archive(crossed_primary, scientific=True)


def test_mirror_is_optional_and_controlled_pairs_match_sham_by_base_group(
    tmp_path,
):
    archive = tmp_path / "oracle.npz"
    _scientific_archive(archive)
    without_mirror = tmp_path / "without_mirror.npz"
    with np.load(archive, allow_pickle=False) as stored:
        keep = ~np.isin(stored["intervention_kind"].astype(str), ["mirror_lr"])

        mirror_pair_ids = set(stored["pair_id"][~keep].tolist())
        keep = ~np.isin(stored["pair_id"], list(mirror_pair_ids))
        payload = {
            name: (
                stored[name][keep].copy()
                if stored[name].ndim >= 1 and stored[name].shape[0] == len(keep)
                else stored[name].copy()
            )
            for name in stored.files
        }
    np.savez_compressed(without_mirror, **payload)
    data = load_oracle_archive(without_mirror, scientific=True)
    assert data.n == 480
    subset = np.flatnonzero(data.task_id == "task_0")
    pairs, kinds = _controlled_pair_indices(data, subset)
    assert pairs.shape == (40, 2)
    assert set(kinds.tolist()) == {"m_shift", "g_shift"}
    assert set(data.intervention_kind[pairs[:, 0]].tolist()) == {"sham_replan"}
    assert np.array_equal(
        data.base_group_id[pairs[:, 0]], data.base_group_id[pairs[:, 1]]
    )


def test_low_n_bootstrap_is_unavailable_and_dominant_dimension_is_warning_only():
    low, high = _bootstrap_mean_ci(
        np.asarray([1.0, 2.0]),
        np.asarray(["one-group", "one-group"]),
        seed=7,
    )
    assert np.isnan(low) and np.isnan(high)

    target = torch.zeros(2, CANONICAL_ACTION_HORIZON * REQUIRED_ACTION_DIM)
    target[:, 0] = 1.0
    diagnostics = _controlled_action_diagnostics(target)
    assert diagnostics["top_dimension_energy_fraction"] == pytest.approx(1.0)
    assert diagnostics["warnings"]
    assert "sensitivity_only" in diagnostics["warnings"][0]


def test_scientific_runner_rejects_development_split_and_zero_pair_weight(tmp_path):
    archive = tmp_path / "oracle.npz"
    _scientific_archive(archive)
    common = dict(
        archive=archive,
        allow_noncanonical_provenance=False,
        seed=13,
        contract_only=False,
        device="cpu",
        steps=1,
        batch_size=8,
        pair_batch_size=4,
        hidden_dim=8,
        learning_rate=1e-3,
        weights_dir=None,
    )
    with pytest.raises(ValueError, match="task-held-out"):
        run_gate(
            SimpleNamespace(
                **common,
                split_mode="episode",
                test_task=None,
                validation_task=None,
                pair_weight=1.0,
            )
        )
    with pytest.raises(ValueError, match="pair-weight > 0"):
        run_gate(
            SimpleNamespace(
                **common,
                split_mode="task",
                test_task="task_3",
                validation_task="task_2",
                pair_weight=0.0,
            )
        )


def test_small_oracle_gate_separates_typed_relation_from_empty_raw_control(tmp_path):
    archive = tmp_path / "oracle.npz"
    _scientific_archive(archive)
    report = run_gate(
        SimpleNamespace(
            archive=archive,
            allow_noncanonical_provenance=False,
            split_mode="task",
            seed=13,
            contract_only=False,
            device="cpu",
            steps=300,
            batch_size=32,
            pair_batch_size=16,
            pair_weight=1.0,
            hidden_dim=32,
            learning_rate=3e-3,
            weights_dir=None,
            test_task="task_3",
            validation_task="task_2",
        )
    )
    assert report["contract"]["status"] == "PASS"
    assert report["arms"]["A2_interventional_relation"]["checks"][
        "exact_null_fallback"
    ]
    response = report["arms"]["A2_interventional_relation"]["metrics"][
        "response"
    ]
    assert response["cosine_mean"] is not None


    comparison = report["comparison"]
    assert comparison["A2_minus_A1_response_cosine"] > 0.0
    assert comparison["A2_minus_meta_response_cosine"] > 0.1
    a2 = report["arms"]["A2_interventional_relation"]
    assert not any(name.startswith("g_shift") for name in a2["checks"])
    g_control = a2["metrics"]["g_frame0_negative_control"]
    assert not g_control["is_hard_gate"]
    assert (
        a2["metrics"]["controlled_action_diagnostics_by_intervention"][
            "m_shift"
        ]["per_action_dimension_rms"]
        is not None
    )
