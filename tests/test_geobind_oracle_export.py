from __future__ import annotations

import numpy as np
import pytest

from scripts.data.export_geobind_oracle_archive import (
    ACTION_TARGET_SEMANTICS,
    BASE_ACTION_SEMANTICS,
    BASE_ACTION_SOURCE,
    BASE_HIDDEN_POOLING,
    CACHE_SCHEMA_VERSION,
    CACHE_PROVENANCE,
    COLLECTION_FORMAT,
    COLLECTION_MANIFEST_NAME,
    CANONICAL_CHECKPOINT_SHA256,
    CANONICAL_DATASET_STATS_SHA256,
    CANONICAL_RELEASE_REPOSITORY,
    CANONICAL_RELEASE_REVISION,
    CANONICAL_RELEASE_CONFIG_SHA256,
    EXPERT_ACTION_SOURCE,
    HIDDEN_CAPTURE,
    IMAGE_DECODE_SEMANTICS,
    INSTRUCTION_PROVENANCE,
    LEGACY_CACHE_PROVENANCE,
    OBSERVATION_HASH_SEMANTICS,
    _assert_verified_sources_unchanged,
    _canonical_hash,
    _verify_source_digest,
    export_archive,
    frozen_cache_key,
    load_frozen_cache,
    sha256_file,
)


def _cache(path, **updates) -> None:
    task_id = np.asarray(["task_a", "task_a"])
    episode_id = np.asarray([0, 0], dtype=np.int64)
    branch_id = np.asarray(["base", "m_shift"])
    frame_index = np.asarray([0, 0], dtype=np.int64)
    selected_pair_manifests = [
        {
            "relative_path": "task_a/seed_000000/pair_manifest.json",
            "sha256": "9" * 64,
        }
    ]
    selection_sha = _canonical_hash(
        {
            "pair_manifest_name": "pair_manifest.json",
            "selected_pair_manifests": selected_pair_manifests,
        }
    )
    payload = {
        "schema_version": np.asarray(CACHE_SCHEMA_VERSION, dtype=np.int64),
        "provenance": np.asarray(CACHE_PROVENANCE),
        "scientific_canonical": np.asarray(True, dtype=np.bool_),
        "collection_manifest_bound": np.asarray(True, dtype=np.bool_),
        "collection_manifest_name": np.asarray(COLLECTION_MANIFEST_NAME),
        "collection_manifest_sha256": np.asarray("0" * 64),
        "collection_manifest_format": np.asarray(COLLECTION_FORMAT),
        "collection_scientific_ready": np.asarray(True, dtype=np.bool_),
        "collection_pair_manifest_selection_sha256": np.asarray(selection_sha),
        "checkpoint_sha256": np.asarray(CANONICAL_CHECKPOINT_SHA256),
        "action_normalization_sha256": np.asarray(
            CANONICAL_DATASET_STATS_SHA256
        ),
        "base_action_source": np.asarray(BASE_ACTION_SOURCE),
        "base_action_semantics": np.asarray(BASE_ACTION_SEMANTICS),
        "expert_action_source": np.asarray(EXPERT_ACTION_SOURCE),
        "base_hidden_pooling": np.asarray(BASE_HIDDEN_POOLING),
        "hidden_capture": np.asarray(HIDDEN_CAPTURE),
        "observation_hash_semantics": np.asarray(OBSERVATION_HASH_SEMANTICS),
        "action_target_semantics": np.asarray(ACTION_TARGET_SEMANTICS),
        "image_decode_semantics": np.asarray(IMAGE_DECODE_SEMANTICS),
        "action_horizon": np.asarray(16, dtype=np.int64),
        "expert_action_offset": np.asarray(1, dtype=np.int64),
        "action_dim": np.asarray(14, dtype=np.int64),
        "qwen_context_len": np.asarray(128, dtype=np.int64),
        "robotwin_camera_layout": np.asarray("compact_288x256"),
        "release_config_sha256": np.asarray(CANONICAL_RELEASE_CONFIG_SHA256),
        "flux2_model_sha256": np.asarray("2" * 64),
        "ae_model_sha256": np.asarray("3" * 64),
        "flux2_source_sha256": np.asarray("4" * 64),
        "qwen3_model_sha256": np.asarray("5" * 64),
        "instruction_manifest_sha256": np.asarray("6" * 64),
        "instruction_provenance": np.asarray(INSTRUCTION_PROVENANCE),
        "inference_config_sha256": np.asarray("7" * 64),
        "canonical_release_repository": np.asarray(CANONICAL_RELEASE_REPOSITORY),
        "canonical_release_revision": np.asarray(CANONICAL_RELEASE_REVISION),
        "pair_manifest_name": np.asarray("pair_manifest.json"),
        "pair_manifest_selection_sha256": np.asarray(selection_sha),
        "selected_pair_manifest_relative_path": np.asarray(
            [row["relative_path"] for row in selected_pair_manifests]
        ),
        "selected_pair_manifest_sha256": np.asarray(
            [row["sha256"] for row in selected_pair_manifests]
        ),
        "cache_key": np.asarray(
            [
                frozen_cache_key(task_id[i], episode_id[i], branch_id[i], frame_index[i])
                for i in range(2)
            ]
        ),
        "task_id": task_id,
        "episode_id": episode_id,
        "branch_id": branch_id,
        "base_group_id": np.asarray(
            ["task_a:seed-000000", "task_a:seed-000000"]
        ),
        "frame_index": frame_index,
        "trajectory_sha256": np.asarray(["c" * 64, "d" * 64]),
        "observation_sha256": np.asarray(["e" * 64, "f" * 64]),
        "task_context_hash": np.asarray(["1" * 64, "1" * 64]),
        "instruction_sha256": np.asarray(["2" * 64, "2" * 64]),
        "instruction_source": np.asarray(["robotwin task template"] * 2),
        "prompt_sha256": np.asarray(["3" * 64, "3" * 64]),
        "inference_task_context_hash": np.asarray(["4" * 64, "4" * 64]),
        "source_hdf5_sha256": np.asarray(["a" * 64, "b" * 64]),
        "source_trajectory_file_sha256": np.asarray(["c" * 64, "d" * 64]),
        "source_branch_manifest_sha256": np.asarray(["e" * 64, "f" * 64]),
        "source_role_sidecar_sha256": np.asarray(["8" * 64, "9" * 64]),
        "source_role_sidecar_manifest_sha256": np.asarray(
            ["a" * 64, "b" * 64]
        ),
        "role_schema_hash": np.asarray(["c" * 64, "c" * 64]),
        "action_chunk_complete": np.ones(2, dtype=bool),
        "row_scientific_canonical": np.ones(2, dtype=np.bool_),
        "alignment_cache_key": np.asarray(
            [
                frozen_cache_key(task_id[i], episode_id[i], branch_id[i], frame_index[i])
                for i in range(2)
            ]
        ),
        "sample_pair_uid": np.asarray(["pair-m-frame0", "pair-m-frame0"]),
        "pair_member": np.asarray([0, 1], dtype=np.int8),
        "alignment_base_group_id": np.asarray(
            ["task_a:seed-000000", "task_a:seed-000000"]
        ),
        "pair_intervention_kind": np.asarray(["m_shift", "m_shift"]),
        "member_intervention_kind": np.asarray(["base", "m_shift"]),
        "estimand": np.asarray(
            ["initial_state_layout_response"] * 2
        ),
        "primary_eligible": np.ones(2, dtype=np.bool_),
        "anchor_stage": np.asarray(
            ["rollout_frame0_post_common_settle_pre_action"] * 2
        ),
        "action_chunk_crosses_event": np.zeros(2, dtype=np.bool_),
        "action_chunk_crosses_event_known": np.ones(2, dtype=np.bool_),
        "base_hidden": np.asarray([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32),
        "base_action": np.zeros((2, 16, 14), dtype=np.float32),
        "action_target": np.ones((2, 16, 14), dtype=np.float32),
    }
    payload.update(updates)
    np.savez_compressed(path, **payload)


def test_frozen_cache_contract_is_real_source_and_key_bound(tmp_path):
    path = tmp_path / "cache.npz"
    _cache(path)
    cache = load_frozen_cache(path)
    assert cache.checkpoint_sha256 == CANONICAL_CHECKPOINT_SHA256
    assert set(cache.row_by_key) == {"task_a:0:base:0", "task_a:0:m_shift:0"}
    assert cache.scientific_canonical
    assert len(cache.alignment_contracts) == 2


def test_legacy_cache_is_development_only_and_never_implicitly_promoted(tmp_path):
    path = tmp_path / "legacy_cache.npz"
    _cache(
        path,
        schema_version=np.asarray(1, dtype=np.int64),
        provenance=np.asarray(LEGACY_CACHE_PROVENANCE),
    )
    with pytest.raises(ValueError, match="development-only"):
        load_frozen_cache(path)
    cache = load_frozen_cache(path, allow_development_legacy=True)
    assert cache.schema_version == 1
    assert not cache.scientific_canonical


def test_frozen_cache_rejects_placeholder_and_incomplete_chunks(tmp_path):
    missing_source = tmp_path / "missing_source.npz"
    valid = tmp_path / "valid.npz"
    _cache(valid)
    with np.load(valid, allow_pickle=False) as archive:
        without_sidecar = {
            name: np.asarray(archive[name]).copy()
            for name in archive.files
            if name != "source_role_sidecar_sha256"
        }
    np.savez_compressed(missing_source, **without_sidecar)
    with pytest.raises(ValueError, match="missing fields.*source_role_sidecar"):
        load_frozen_cache(missing_source)

    constant = tmp_path / "constant.npz"
    _cache(constant, base_hidden=np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="placeholder"):
        load_frozen_cache(constant)

    incomplete = tmp_path / "incomplete.npz"
    _cache(incomplete, action_chunk_complete=np.asarray([True, False]))
    with pytest.raises(ValueError, match="complete.*action chunk"):
        load_frozen_cache(incomplete)

    wrong_source = tmp_path / "wrong_source.npz"
    _cache(wrong_source, base_action_source=np.asarray("synthetic"))
    with pytest.raises(ValueError, match="base_action_source"):
        load_frozen_cache(wrong_source)


def test_frozen_cache_rejects_manifest_binding_or_recipe_mismatch(tmp_path):
    wrong_binding = tmp_path / "wrong_binding.npz"
    _cache(wrong_binding, pair_manifest_selection_sha256=np.asarray("8" * 64))
    with pytest.raises(ValueError, match="binding|selection"):
        load_frozen_cache(wrong_binding)

    wrong_horizon = tmp_path / "wrong_horizon.npz"
    _cache(wrong_horizon, action_horizon=np.asarray(15, dtype=np.int64))
    with pytest.raises(ValueError, match="action_horizon"):
        load_frozen_cache(wrong_horizon)

    valid = tmp_path / "valid_for_export.npz"
    _cache(valid)
    with pytest.raises(ValueError, match="pair_manifest_name disagrees"):
        export_archive(
            pair_root=tmp_path,
            pair_manifest_name="pair_manifest.rebuilt_v2.json",
            frozen_cache_path=valid,
            output=tmp_path / "must_not_exist.npz",
            workspace_scale=np.ones(3, dtype=np.float32),
        )
    assert not (tmp_path / "must_not_exist.npz").exists()


def test_source_digest_binding_detects_mutation(tmp_path):
    source = tmp_path / "frames.npz"
    source.write_bytes(b"audited role sidecar")
    verified = {}
    _verify_source_digest(
        source,
        sha256_file(source),
        "source_role_sidecar_sha256",
        verified,
    )
    source.write_bytes(b"mutated role sidecar")
    with pytest.raises(RuntimeError, match="changed during archive export"):
        _assert_verified_sources_unchanged(verified)
