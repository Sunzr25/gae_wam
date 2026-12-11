from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import scripts.data.produce_geobind_frozen_cache as cache_producer
from scripts.data.generate_robotwin2_matched_interventions import (
    ASSIGNMENT_PROVENANCE,
    CANDIDATE_DENOMINATOR_FORMAT,
    CORE_CHANGED_BRANCH_KINDS,
    DEFAULT_TASK_CONFIG,
    MOVE_EVENT_SCHEMA_VERSION,
    PAIR_FORMAT,
    PRIMARY_SCIENTIFIC_TASKS,
    ROLE_SIDECAR_DIRECTORY,
    SCIENTIFIC_SELECTION_POPULATION,
    scientific_preregistration_status,
    stable_fingerprint,
)
from scripts.data.robotwin_role_sidecar import (
    ROLE_SIDECAR_FORMAT,
    ROLE_SIDECAR_VERSION,
)
from scripts.data.produce_geobind_frozen_cache import (
    AlignmentContract,
    CACHE_SCHEMA_VERSION,
    CACHE_PROVENANCE,
    CANONICAL_ARM_NEUTRAL_INSTRUCTIONS,
    CANONICAL_CHECKPOINT_SHA256,
    CANONICAL_DATASET_STATS_SHA256,
    CANONICAL_RELEASE_CONFIG_SHA256,
    DEVELOPMENT_CACHE_PROVENANCE,
    COLLECTION_FORMAT,
    CollectionBinding,
    FrozenImageWAMPredictor,
    InstructionManifest,
    _cache_payload,
    _discover_pair_manifests,
    _validate_cache_archive,
    expert_action_window,
    canonical_instruction_row,
    load_instruction_manifest,
    load_collection_binding,
    sha256_file,
    validate_selected_pair_manifest,
)


def test_instruction_manifest_requires_exact_task_episode_rows(tmp_path: Path) -> None:
    path = tmp_path / "instructions.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "provenance": "robotwin_matched_arm_neutral_instruction_v1",
                "canonicalization": "geobind_arm_neutral_task_text_v1",
                "pair_manifest_name": "pair_manifest.json",
                "pair_manifests": [
                    {
                        "relative_path": "handover_block/seed_000007/pair_manifest.json",
                        "sha256": "0" * 64,
                    }
                ],
                "instructions": [
                    {
                        "task_id": "handover_block",
                        "episode_id": 7,
                        "instruction": "Pick up and hand over the red block, then place it on the blue pad.",
                        "source": "third_party/RoboTwin/description/task_instruction/handover_block.json#/full_description",
                        "arm_neutral": True,
                        "template": "use the left arm to grasp the red block on the table, handover it to the right arm and place it on the blue pad",
                        "bindings": {},
                        "canonicalization": "geobind_arm_neutral_task_text_v1",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    manifest = load_instruction_manifest(path)
    assert manifest.resolve("handover_block", 7).instruction.startswith("Pick")
    with pytest.raises(KeyError, match="no exact instruction"):
        manifest.resolve("handover_block", 8)


def test_arm_neutral_instructions_cover_every_primary_scientific_task() -> None:
    assert set(PRIMARY_SCIENTIFIC_TASKS) <= set(
        CANONICAL_ARM_NEUTRAL_INSTRUCTIONS
    )
    row = canonical_instruction_row("place_cans_plasticbox", 17)
    assert row["instruction"] == (
        "Pick up the two cans and place both cans into the plastic box."
    )
    assert row["arm_neutral"] is True
    assert row["bindings"] == {}


def test_instruction_manifest_rejects_duplicate_or_unattributed_text(
    tmp_path: Path,
) -> None:
    path = tmp_path / "instructions.json"
    row = {
        "task_id": "handover_block",
        "episode_id": 7,
        "instruction": "Pick up and hand over the red block, then place it on the blue pad.",
        "source": "third_party/RoboTwin/description/task_instruction/handover_block.json#/full_description",
        "arm_neutral": True,
        "template": "use the left arm to grasp the red block on the table, handover it to the right arm and place it on the blue pad",
        "bindings": {},
        "canonicalization": "geobind_arm_neutral_task_text_v1",
    }
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "provenance": "robotwin_matched_arm_neutral_instruction_v1",
                "canonicalization": "geobind_arm_neutral_task_text_v1",
                "pair_manifest_name": "pair_manifest.json",
                "pair_manifests": [
                    {
                        "relative_path": "handover_block/seed_000007/pair_manifest.json",
                        "sha256": "0" * 64,
                    }
                ],
                "instructions": [row, row],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate instruction"):
        load_instruction_manifest(path)

    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "provenance": "robotwin_matched_arm_neutral_instruction_v1",
                "canonicalization": "geobind_arm_neutral_task_text_v1",
                "pair_manifest_name": "pair_manifest.json",
                "pair_manifests": [
                    {
                        "relative_path": "handover_block/seed_000007/pair_manifest.json",
                        "sha256": "0" * 64,
                    }
                ],
                "instructions": [{**row, "source": ""}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="source"):
        load_instruction_manifest(path)


def test_pair_manifest_selection_is_explicit_and_never_falls_back(
    tmp_path: Path,
) -> None:
    group = tmp_path / "beat_block_hammer" / "seed_000001"
    group.mkdir(parents=True)
    canonical = group / "pair_manifest.json"
    rebuilt = group / "pair_manifest.rebuilt_v2.json"
    canonical.write_text("legacy", encoding="utf-8")
    rebuilt.write_text("strict", encoding="utf-8")

    assert _discover_pair_manifests(tmp_path) == [canonical.resolve()]
    assert _discover_pair_manifests(
        tmp_path, pair_manifest_name="pair_manifest.rebuilt_v2.json"
    ) == [rebuilt.resolve()]

    rebuilt.unlink()
    with pytest.raises(FileNotFoundError, match="no alternate-manifest fallback"):
        _discover_pair_manifests(
            tmp_path, pair_manifest_name="pair_manifest.rebuilt_v2.json"
        )
    with pytest.raises(ValueError, match="safe JSON basename"):
        _discover_pair_manifests(tmp_path, pair_manifest_name="../pair_manifest.json")


def test_scientific_manifest_contract_is_v2_and_legacy_is_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cache_producer, "validate_pair_manifest", lambda _: None)
    role_hash = "a" * 64
    manifest = {
        "format": PAIR_FORMAT,
        "attempt_provenance": {"scientific_eligible": True},
        "primary_causal_eligible": True,
        "role_schema_hash": role_hash,
        "role_sidecar_contract": {
            "format": ROLE_SIDECAR_FORMAT,
            "schema_version": ROLE_SIDECAR_VERSION,
            "directory": ROLE_SIDECAR_DIRECTORY,
            "move_event_schema_version": MOVE_EVENT_SCHEMA_VERSION,
            "move_event_schema_sha256": "b" * 64,
            "assignment_provenance": ASSIGNMENT_PROVENANCE,
            "role_schema_hash": role_hash,
        },
    }
    canonical = tmp_path / "pair_manifest.json"
    assert validate_selected_pair_manifest(
        canonical,
        manifest,
        selected_manifest_name="pair_manifest.json",
        allow_development_legacy_pairs=False,
    )

    missing_contract = {"format": PAIR_FORMAT, "role_schema_hash": role_hash}
    with pytest.raises(ValueError, match="not a canonical scientific"):
        validate_selected_pair_manifest(
            canonical,
            missing_contract,
            selected_manifest_name="pair_manifest.json",
            allow_development_legacy_pairs=False,
        )
    assert not validate_selected_pair_manifest(
        canonical,
        missing_contract,
        selected_manifest_name="pair_manifest.json",
        allow_development_legacy_pairs=True,
    )
    assert not validate_selected_pair_manifest(
        tmp_path / "pair_manifest.rebuilt_v2.json",
        manifest,
        selected_manifest_name="pair_manifest.rebuilt_v2.json",
        allow_development_legacy_pairs=True,
    )


def test_ready_collection_binds_exact_scientific_eligible_pair_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cache_producer, "validate_pair_manifest", lambda _: None)
    validated_collections: list[object] = []
    monkeypatch.setattr(
        cache_producer,
        "validate_collection_manifest",
        lambda payload: validated_collections.append(payload),
    )
    monkeypatch.setattr(
        cache_producer,
        "validate_bound_collection_manifest",
        lambda *_args, **_kwargs: {"scientific_ready": True},
    )
    group = tmp_path / "task_a" / "seed_000004"
    group.mkdir(parents=True)
    role_hash = "a" * 64
    pair_payload = {
        "format": PAIR_FORMAT,
        "attempt_provenance": {"scientific_eligible": True},
        "primary_causal_eligible": True,
        "role_schema_hash": role_hash,
        "role_sidecar_contract": {
            "format": ROLE_SIDECAR_FORMAT,
            "schema_version": ROLE_SIDECAR_VERSION,
            "directory": ROLE_SIDECAR_DIRECTORY,
            "move_event_schema_version": MOVE_EVENT_SCHEMA_VERSION,
            "move_event_schema_sha256": "b" * 64,
            "assignment_provenance": ASSIGNMENT_PROVENANCE,
            "role_schema_hash": role_hash,
        },
        "base_group_id": "task_a:seed-000004",
        "task_name": "task_a",
        "shared_base_seed": 4,
    }
    pair_path = group / "pair_manifest.json"
    pair_path.write_text(json.dumps(pair_payload), encoding="utf-8")
    collection_path = tmp_path / "collection_manifest.json"
    collection_path.write_text(
        json.dumps(
            {
                "format": COLLECTION_FORMAT,
                "scientific_ready": True,
                "groups": [
                    {
                        "base_group_id": "task_a:seed-000004",
                        "task": "task_a",
                        "seed": 4,
                        "relative_path": "task_a/seed_000004",
                        "pair_manifest_relative_path": (
                            "task_a/seed_000004/pair_manifest.json"
                        ),
                        "pair_manifest_sha256": sha256_file(pair_path),
                        "scientific_eligible": True,
                    },
                    {"scientific_eligible": False},
                ],
            }
        ),
        encoding="utf-8",
    )
    binding = load_collection_binding(
        pair_root=tmp_path,
        collection_manifest_path=collection_path,
        pair_manifest_name="pair_manifest.json",
        require_scientific_ready=True,
    )
    assert binding is not None
    assert binding.pair_manifest_paths == (pair_path.resolve(),)
    assert [row["relative_path"] for row in binding.pair_manifest_records] == [
        "task_a/seed_000004/pair_manifest.json"
    ]
    assert len(validated_collections) == 1

    collection = json.loads(collection_path.read_text(encoding="utf-8"))
    collection["groups"][0]["pair_manifest_sha256"] = "0" * 64
    collection_path.write_text(json.dumps(collection), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA mismatch"):
        load_collection_binding(
            pair_root=tmp_path,
            collection_manifest_path=collection_path,
            pair_manifest_name="pair_manifest.json",
            require_scientific_ready=True,
        )
    assert len(validated_collections) == 2


def test_development_collection_still_requires_complete_candidate_denominator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Development can omit a collection, but cannot supply a partial one."""

    monkeypatch.setattr(cache_producer, "validate_pair_manifest", lambda _: None)
    bound_calls: list[tuple[Path, tuple[Path, ...]]] = []

    def record_bound_collection(path: Path, paths: list[Path]):
        bound_calls.append((Path(path), tuple(Path(item) for item in paths)))
        return {"scientific_ready": False}

    monkeypatch.setattr(
        cache_producer,
        "validate_bound_collection_manifest",
        record_bound_collection,
    )
    task = "task_a"
    seed = 4
    group = tmp_path / task / f"seed_{seed:06d}"
    group.mkdir(parents=True)
    role_hash = "a" * 64
    pair_payload = {
        "format": PAIR_FORMAT,
        "attempt_provenance": {"scientific_eligible": True},
        "primary_causal_eligible": True,
        "role_schema_hash": role_hash,
        "role_sidecar_contract": {
            "format": ROLE_SIDECAR_FORMAT,
            "schema_version": ROLE_SIDECAR_VERSION,
            "directory": ROLE_SIDECAR_DIRECTORY,
            "move_event_schema_version": MOVE_EVENT_SCHEMA_VERSION,
            "move_event_schema_sha256": "b" * 64,
            "assignment_provenance": ASSIGNMENT_PROVENANCE,
            "role_schema_hash": role_hash,
        },
        "base_group_id": f"{task}:seed-{seed:06d}",
        "task_name": task,
        "shared_base_seed": seed,
        "task_config_sha256": stable_fingerprint({}),
    }
    pair_path = group / "pair_manifest.json"
    pair_path.write_text(json.dumps(pair_payload), encoding="utf-8")
    pair_sha = sha256_file(pair_path)
    pair_relative = f"{task}/seed_{seed:06d}/pair_manifest.json"
    outcome = {
        "task": task,
        "seed": seed,
        "status": "newly_collected_complete_v2",
        "reason": "strict v2 group completed",
        "pair_manifest_relative_path": pair_relative,
        "pair_manifest_sha256": pair_sha,
        "scientific_eligible": True,
        "primary_causal_eligible": True,
    }
    runtime_config_hashes = {
        task: str(pair_payload["task_config_sha256"])
    }
    preregistration = scientific_preregistration_status(
        tasks=[task],
        seeds=[seed],
        task_config=DEFAULT_TASK_CONFIG,
        magnitude_m=0.04,
        runtime_task_config_sha256_by_task=runtime_config_hashes,
    )
    collection = {
        "format": COLLECTION_FORMAT,
        "tasks": [task],
        "task_config": DEFAULT_TASK_CONFIG,
        "runtime_task_config_sha256_by_task": runtime_config_hashes,
        "requested_translation_m": 0.04,
        "preregistration": preregistration,
        "scientific_selection_population": SCIENTIFIC_SELECTION_POPULATION,
        "candidate_seed_pool": {
            "seeds": [seed],
            "count": 1,
            "minimum": seed,
            "maximum": seed,
            "sha256": stable_fingerprint([seed]),
        },
        "candidate_denominator": {
            "format": CANDIDATE_DENOMINATOR_FORMAT,
            "all_candidates": [outcome],
            "num_tasks": 1,
            "num_candidate_seeds_per_task": 1,
            "num_task_seed_candidates": 1,
            "status_counts_by_task": {
                task: {"newly_collected_complete_v2": 1}
            },
            "scientific_acceptance_rate_by_task": {task: 1.0},
        },
        "candidate_failures": [],
        "num_failed_candidate_seeds": 0,
        "groups": [
            {
                "base_group_id": pair_payload["base_group_id"],
                "task": task,
                "seed": seed,
                "relative_path": f"{task}/seed_{seed:06d}",
                "pair_manifest_relative_path": pair_relative,
                "pair_manifest_sha256": pair_sha,
                "format": PAIR_FORMAT,
                "status": "complete",
                "core_complete": True,
                "primary_causal_eligible": True,
                "scientific_eligible": True,
                "changed_branch_kinds": sorted(CORE_CHANGED_BRANCH_KINDS),
            }
        ],
        "task_seed_counts": {task: 1},
        "candidate_considered_by_task": {task: 1},
        "num_complete_groups": 1,
        "num_scientific_eligible_groups": 1,
        "num_primary_ineligible_complete_groups": 0,
        "num_independent_base_groups": 1,
        "target_successful_seeds_per_task": 1,
        "target_reached_by_task": {task: True},
        "target_reached": True,
        "development_retry_terminal_failures": False,
        "scientific_ready": False,
        "scientific_contract": {
            "selection_population": SCIENTIFIC_SELECTION_POPULATION,
            "candidate_denominator_reporting_required": True,
            "runtime_task_config_sha256_by_task": runtime_config_hashes,
            "candidate_failure_policy": preregistration[
                "candidate_failure_policy"
            ],
            "preregistration": {
                key: preregistration[key]
                for key in (
                    "format",
                    "protocol_id",
                    "relative_path",
                    "sha256",
                    "ordered_candidate_seeds_sha256",
                )
            },
        },
    }
    collection_path = tmp_path / "collection_manifest.json"
    collection_path.write_text(json.dumps(collection), encoding="utf-8")

    binding = load_collection_binding(
        pair_root=tmp_path,
        collection_manifest_path=collection_path,
        pair_manifest_name="pair_manifest.json",
        require_scientific_ready=False,
    )
    assert binding is not None
    assert binding.scientific_ready is False
    assert binding.pair_manifest_paths == (pair_path.resolve(),)
    assert bound_calls == [
        (collection_path.resolve(), (pair_path.resolve(),))
    ]

    collection["candidate_denominator"]["all_candidates"] = []
    collection_path.write_text(json.dumps(collection), encoding="utf-8")
    with pytest.raises(ValueError, match="denominator has the wrong cardinality"):
        load_collection_binding(
            pair_root=tmp_path,
            collection_manifest_path=collection_path,
            pair_manifest_name="pair_manifest.json",
            require_scientific_ready=False,
        )


class _HookHead:
    def __init__(self) -> None:
        self._hook = None

    def register_forward_pre_hook(self, hook):
        assert self._hook is None
        self._hook = hook

        class _Handle:
            def remove(inner_self) -> None:
                self._hook = None

        return _Handle()

    def emit(self, tokens: torch.Tensor) -> None:
        assert self._hook is not None
        self._hook(self, (tokens, torch.zeros(tokens.shape[0], tokens.shape[-1])))


class _FakePolicy:
    def __init__(self) -> None:
        self.num_inference_steps = 2
        self.action_horizon = 3
        self.seed = 19
        self.model = SimpleNamespace(
            stack="flux2",
            target_module_enabled=False,
            action_expert=SimpleNamespace(head=_HookHead()),
            eval=lambda: None,
            requires_grad_=lambda flag: None,
            last_checkpoint_load_audit={
                "source": "mot",
                "missing_keys": [],
                "unexpected_keys": [],
                "proprio_encoder": "loaded_strict",
            },
        )

    def _infer_action_chunk(self, observation, instruction):
        del observation, instruction
        self.model.action_expert.head.emit(torch.zeros(1, 3, 4))
        final = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
        self.model.action_expert.head.emit(final)
        return np.arange(6, dtype=np.float32).reshape(3, 2)


def test_predictor_captures_only_final_post_mot_pre_head_tokens() -> None:
    predictor = FrozenImageWAMPredictor(_FakePolicy())
    action, hidden = predictor.predict({}, "real instruction")
    assert action.shape == (3, 2)
    np.testing.assert_array_equal(
        hidden,
        np.arange(12, dtype=np.float32).reshape(3, 4).mean(axis=0),
    )


def test_predictor_rejects_target3d_or_changed_solver_call_structure() -> None:
    mask_policy = _FakePolicy()
    mask_policy.model.mask_enabled = True
    with pytest.raises(ValueError, match="mask-conditioned"):
        FrozenImageWAMPredictor(mask_policy)

    target_policy = _FakePolicy()
    target_policy.model.target_module_enabled = True
    target_policy.model.target_module_config = {"mode": "target_3d"}
    with pytest.raises(ValueError, match="base ImageWAM"):
        FrozenImageWAMPredictor(target_policy)

    policy = _FakePolicy()
    policy.num_inference_steps = 3
    predictor = FrozenImageWAMPredictor(policy)
    with pytest.raises(RuntimeError, match="action-head calls"):
        predictor.predict({}, "real instruction")


def test_cache_payload_is_exporter_compatible_and_hash_bound(tmp_path: Path) -> None:
    source = tmp_path / "checkpoint.pt"
    source.write_bytes(b"real checkpoint bytes")
    checkpoint_sha = sha256_file(source)
    instruction_manifest = InstructionManifest(
        sha256="7" * 64,
        provenance="robotwin_matched_arm_neutral_instruction_v1",
        pair_manifest_name="pair_manifest.json",
        pair_manifest_sha256_by_relative_path={"task_a/seed_000004/pair_manifest.json": "1" * 64},
        by_task_episode={},
    )
    rows = [
        {
            "cache_key": "task_a:4:base:0",
            "task_id": "task_a",
            "episode_id": 4,
            "branch_id": "base",
            "base_group_id": "task_a:seed-000004",
            "frame_index": 0,
            "trajectory_sha256": "1" * 64,
            "observation_sha256": "2" * 64,
            "task_context_hash": "3" * 64,
            "instruction_sha256": "4" * 64,
            "instruction_source": "robotwin task template",
            "prompt_sha256": "5" * 64,
            "inference_task_context_hash": "f" * 64,
            "source_hdf5_sha256": "6" * 64,
            "source_trajectory_file_sha256": "8" * 64,
            "source_branch_manifest_sha256": "7" * 64,
            "source_role_sidecar_sha256": "e" * 64,
            "source_role_sidecar_manifest_sha256": "d" * 64,
            "role_schema_hash": "c" * 64,
            "scientific_canonical": True,
            "alignment_contracts": (
                AlignmentContract(
                    sample_pair_uid="task-a-seed4-m-frame0",
                    pair_member=0,
                    base_group_id="task_a:seed-000004",
                    pair_intervention_kind="m_shift",
                    member_intervention_kind="base",
                    estimand="initial_state_layout_response",
                    primary_eligible=True,
                    anchor_stage=(
                        "rollout_frame0_post_common_settle_pre_action"
                    ),
                    action_chunk_crosses_event=False,
                    action_chunk_crosses_event_known=True,
                ),
            ),
            "base_hidden": np.asarray([0.0, 1.0], dtype=np.float32),
            "base_action": np.zeros((16, 14), dtype=np.float32),
            "action_target": np.ones((16, 14), dtype=np.float32),
        },
        {
            "cache_key": "task_a:4:m_shift:0",
            "task_id": "task_a",
            "episode_id": 4,
            "branch_id": "m_shift",
            "base_group_id": "task_a:seed-000004",
            "frame_index": 0,
            "trajectory_sha256": "9" * 64,
            "observation_sha256": "a" * 64,
            "task_context_hash": "3" * 64,
            "instruction_sha256": "4" * 64,
            "instruction_source": "robotwin task template",
            "prompt_sha256": "5" * 64,
            "inference_task_context_hash": "f" * 64,
            "source_hdf5_sha256": "b" * 64,
            "source_trajectory_file_sha256": "c" * 64,
            "source_branch_manifest_sha256": "7" * 64,
            "source_role_sidecar_sha256": "e" * 64,
            "source_role_sidecar_manifest_sha256": "d" * 64,
            "role_schema_hash": "c" * 64,
            "scientific_canonical": True,
            "alignment_contracts": (
                AlignmentContract(
                    sample_pair_uid="task-a-seed4-m-frame0",
                    pair_member=1,
                    base_group_id="task_a:seed-000004",
                    pair_intervention_kind="m_shift",
                    member_intervention_kind="m_shift",
                    estimand="initial_state_layout_response",
                    primary_eligible=True,
                    anchor_stage=(
                        "rollout_frame0_post_common_settle_pre_action"
                    ),
                    action_chunk_crosses_event=False,
                    action_chunk_crosses_event_known=True,
                ),
            ),
            "base_hidden": np.asarray([2.0, 3.0], dtype=np.float32),
            "base_action": np.zeros((16, 14), dtype=np.float32),
            "action_target": np.ones((16, 14), dtype=np.float32),
        },
    ]
    payload = _cache_payload(
        rows,
        pair_manifest_name="pair_manifest.json",
        selected_pair_manifests=[
            {
                "relative_path": "task_a/seed_000004/pair_manifest.json",
                "sha256": "1" * 64,
            }
        ],
        checkpoint_sha256=CANONICAL_CHECKPOINT_SHA256,
        action_normalization_sha256=CANONICAL_DATASET_STATS_SHA256,
        instruction_manifest=instruction_manifest,
        inference_config_sha256="e" * 64,
        checkpoint_step=123,
        release_config_sha256=CANONICAL_RELEASE_CONFIG_SHA256,
        flux2_model_sha256="a" * 64,
        ae_model_sha256="b" * 64,
        flux2_source_sha256="c" * 64,
        qwen3_model_sha256="0" * 64,
        collection_binding=CollectionBinding(
            path=tmp_path / "collection_manifest.json",
            sha256="9" * 64,
            format=COLLECTION_FORMAT,
            scientific_ready=True,
            pair_manifest_paths=(),
            pair_manifest_records=(
                {
                    "relative_path": "task_a/seed_000004/pair_manifest.json",
                    "sha256": "1" * 64,
                },
            ),
        ),
    )
    output = tmp_path / "cache.npz"
    np.savez_compressed(output, **payload)
    arrays = _validate_cache_archive(output)
    assert int(arrays["schema_version"]) == CACHE_SCHEMA_VERSION
    assert bool(arrays["scientific_canonical"])
    assert arrays["estimand"].tolist() == [
        "initial_state_layout_response",
        "initial_state_layout_response",
    ]
    assert checkpoint_sha == sha256_file(source)
    assert arrays["checkpoint_sha256"].item() == CANONICAL_CHECKPOINT_SHA256
    assert arrays["base_action"].shape == (2, 16, 14)
    assert arrays["qwen3_model_sha256"].item() == "0" * 64
    assert payload["hidden_capture"].item().startswith("last_denoise")

    development_payload = {**payload}
    development_payload["provenance"] = np.asarray(DEVELOPMENT_CACHE_PROVENANCE)
    development_payload["scientific_canonical"] = np.asarray(False, dtype=np.bool_)
    development_output = tmp_path / "development_cache.npz"
    np.savez_compressed(development_output, **development_payload)
    with pytest.raises(ValueError, match="provenance"):
        _validate_cache_archive(
            development_output, expected_provenance=CACHE_PROVENANCE
        )
    _validate_cache_archive(
        development_output,
        expected_provenance=DEVELOPMENT_CACHE_PROVENANCE,
    )


def test_expert_window_uses_next_state_and_never_tail_pads() -> None:
    window = expert_action_window(frame_index=2, action_horizon=3, frame_count=6)
    assert (window.start, window.stop) == (3, 6)
    with pytest.raises(ValueError, match="next-state action window"):
        expert_action_window(frame_index=3, action_horizon=3, frame_count=6)


def test_canonical_instruction_rows_are_fixed_and_arm_neutral() -> None:
    expected = {
        "beat_block_hammer": "Pick up the hammer and strike the block.",
        "handover_block": "Pick up and hand over the red block, then place it on the blue pad.",
        "scan_object": "Pick up the scanner and the object, then scan the object.",
        "put_object_cabinet": "Open the cabinet drawer and place the object inside.",
    }
    for task_id, text in expected.items():
        row = canonical_instruction_row(task_id, 9)
        assert row["instruction"] == text
        assert row["arm_neutral"] is True
        assert row["source"].endswith("#/full_description")
        assert " left arm " not in f" {text.lower()} "
        assert " right arm " not in f" {text.lower()} "
