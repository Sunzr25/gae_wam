#!/usr/bin/env python3
"""Run the frozen-base GeoBind A0--A3 identifiability gates."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from gae_wam.models.backbones.geobind_oracle import (
    ConditionalRelationResidual,
    action_response_metrics,
    build_future_relation_delta,
    build_raw_xyz_features,
    build_role_condition_features,
    build_typed_relation_features,
    keep_relation_metadata_only,
    symmetric_fixed_context_response,
)
from gae_wam.utils.atomic_io import atomic_json_dump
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
    DEVELOPMENT_ANCHOR_STAGE,
    DEVELOPMENT_ESTIMAND,
    EXPERT_ACTION_OFFSET,
    EXPERT_ACTION_SOURCE,
    HIDDEN_CAPTURE,
    IMAGE_DECODE_SEMANTICS,
    INSTRUCTION_PROVENANCE,
    OBSERVATION_HASH_SEMANTICS,
    REQUIRED_ACTION_DIM,
)


ORACLE_SCHEMA_VERSION = 3
CANONICAL_PROVENANCE = "robotwin_expert_replanned_v2"
REQUIRED_FIELDS = {
    "schema_version",
    "provenance",
    "sample_id",
    "task_id",
    "episode_id",
    "pair_id",
    "pair_member",
    "intervention_kind",
    "expert_replanned",
    "base_hidden",
    "base_action",
    "action_target",
    "raw_xyz",
    "raw_xyz_valid",
    "eef_xyz",
    "eef_valid",
    "manipuland_xyz",
    "manipuland_valid",
    "goal_xyz",
    "goal_valid",
    "manipuland_eef_assignment",
    "manipuland_goal_assignment",
    "gripper_state",
    "gripper_valid",
}
SCIENTIFIC_EVIDENCE_FIELDS = {
    "expert_plan_id",
    "replan_provenance",
    "intervention_applied",
    "action_path_reused",
    "role_delta_xyz_actual",
    "role_delta_valid",
}
SCIENTIFIC_ALIGNMENT_FIELDS = {
    "base_group_id",
    "branch_pair_uid",
    "event_index",
    "phase_index",
    "progress_bin",
    "phase_progress",
    "frame_index",
    "scene_nuisance_hash",
    "task_context_hash",
    "role_schema_hash",
    "assignment_provenance",
    "intervention_axis",
    "intervention_direction",
    "phase",
    "estimand",
    "primary_eligible",
    "anchor_stage",
    "action_chunk_crosses_event",
    "action_chunk_crosses_event_known",
}
SCIENTIFIC_FROZEN_CACHE_FIELDS = {
    "frozen_cache_provenance",
    "frozen_cache_sha256",
    "frozen_checkpoint_sha256",
    "action_normalization_sha256",
    "base_action_source",
    "base_action_semantics",
    "expert_action_source",
    "base_hidden_pooling",
    "hidden_capture",
    "observation_hash_semantics",
    "action_target_semantics",
    "image_decode_semantics",
    "action_horizon",
    "expert_action_offset",
    "action_dim",
    "qwen_context_len",
    "robotwin_camera_layout",
    "release_config_sha256",
    "flux2_model_sha256",
    "ae_model_sha256",
    "flux2_source_sha256",
    "qwen3_model_sha256",
    "instruction_manifest_sha256",
    "instruction_provenance",
    "inference_config_sha256",
    "canonical_release_repository",
    "canonical_release_revision",
    "pair_manifest_name",
    "pair_manifest_selection_sha256",
    "selected_pair_manifest_relative_path",
    "selected_pair_manifest_sha256",
    "scientific_canonical",
    "collection_manifest_bound",
    "collection_manifest_name",
    "collection_manifest_sha256",
    "collection_manifest_format",
    "collection_scientific_ready",
    "collection_pair_manifest_selection_sha256",
    "collector_pair_format",
    "role_sidecar_format",
    "role_sidecar_version",
}
PHYSICAL_INTERVENTIONS = {"m_shift", "g_shift"}
STRESS_INTERVENTIONS = {"mirror_lr"}
SHAM_INTERVENTION = "sham_replan"
PAIRED_INTERVENTIONS = PHYSICAL_INTERVENTIONS | {SHAM_INTERVENTION}
SUPPORTED_INTERVENTIONS = PAIRED_INTERVENTIONS | STRESS_INTERVENTIONS
CANONICAL_REPLAN_PROVENANCE = "fresh_official_play_once_need_plan_true"
MIN_SCIENTIFIC_SEEDS_PER_TASK = 20
MAX_PHASE_PROGRESS_MISMATCH = 0.10
SCIENTIFIC_PROGRESS_BINS = (1, 5, 8)


SCIENTIFIC_PAIR_MANIFEST_NAME = "pair_manifest.json"
PRIMARY_ESTIMAND = "initial_state_layout_response"
PRIMARY_ANCHOR_STAGE = "rollout_frame0_post_common_settle_pre_action"
AUXILIARY_ESTIMAND = "trajectory_total_effect_auxiliary"
AUXILIARY_ANCHOR_STAGE = "semantic_event_progress_alignment"


def _scalar(value: np.ndarray, name: str) -> Any:
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f"{name} must be scalar, got shape {array.shape}.")
    return array.reshape(()).item()


def _strings(value: np.ndarray, name: str, n: int | None = None) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 1 or (n is not None and array.shape != (n,)):
        raise ValueError(f"{name} must have shape [N].")
    if array.dtype.kind not in {"U", "S"}:
        raise TypeError(f"{name} must use a fixed-width string dtype.")
    return array.astype(str)


def _numeric(
    value: np.ndarray,
    name: str,
    *,
    shape: tuple[int | None, ...],
    finite: bool = True,
) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != len(shape):
        raise ValueError(f"{name} must be rank {len(shape)}, got {array.shape}.")
    for actual, expected in zip(array.shape, shape, strict=True):
        if expected is not None and actual != expected:
            raise ValueError(f"{name} has invalid shape {array.shape}.")
    if not np.issubdtype(array.dtype, np.number) and array.dtype != np.bool_:
        raise TypeError(f"{name} must be numeric or boolean.")
    if finite and not bool(np.isfinite(array).all()):
        raise ValueError(f"{name} contains non-finite values.")
    return array


def _sha256(value: Any, name: str) -> str:
    result = str(value)
    if len(result) != 64 or any(
        character not in "0123456789abcdef" for character in result
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 string.")
    return result


def _canonical_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_scientific_frozen_cache_metadata(archive: Any) -> None:
    missing = sorted(SCIENTIFIC_FROZEN_CACHE_FIELDS - set(archive.files))
    if missing:
        raise ValueError(
            "scientific archive missing frozen-cache evidence fields: "
            f"{missing}"
        )

    exact_strings = {
        "frozen_cache_provenance": FROZEN_CACHE_PROVENANCE,
        "base_action_source": BASE_ACTION_SOURCE,
        "base_action_semantics": BASE_ACTION_SEMANTICS,
        "expert_action_source": EXPERT_ACTION_SOURCE,
        "base_hidden_pooling": BASE_HIDDEN_POOLING,
        "hidden_capture": HIDDEN_CAPTURE,
        "observation_hash_semantics": OBSERVATION_HASH_SEMANTICS,
        "action_target_semantics": ACTION_TARGET_SEMANTICS,
        "image_decode_semantics": IMAGE_DECODE_SEMANTICS,
        "instruction_provenance": INSTRUCTION_PROVENANCE,
        "robotwin_camera_layout": CANONICAL_ROBOTWIN_CAMERA_LAYOUT,
        "canonical_release_repository": CANONICAL_RELEASE_REPOSITORY,
        "canonical_release_revision": CANONICAL_RELEASE_REVISION,
        "collector_pair_format": PAIR_FORMAT,
        "role_sidecar_format": ROLE_SIDECAR_FORMAT,
    }
    for name, expected in exact_strings.items():
        actual = str(_scalar(archive[name], name))
        if actual != expected:
            raise ValueError(f"{name}={actual!r}, expected {expected!r}.")

    exact_ints = {
        "action_horizon": CANONICAL_ACTION_HORIZON,
        "expert_action_offset": EXPERT_ACTION_OFFSET,
        "action_dim": REQUIRED_ACTION_DIM,
        "qwen_context_len": CANONICAL_QWEN_CONTEXT_LEN,
        "role_sidecar_version": ROLE_SIDECAR_VERSION,
    }
    for name, expected in exact_ints.items():
        value = np.asarray(archive[name])
        if not np.issubdtype(value.dtype, np.integer) or value.dtype == np.bool_:
            raise TypeError(f"{name} must be an integer scalar.")
        actual = int(_scalar(value, name))
        if actual != expected:
            raise ValueError(f"{name}={actual}, expected {expected}.")
    scientific_canonical = np.asarray(archive["scientific_canonical"])
    if (
        scientific_canonical.shape != ()
        or scientific_canonical.dtype != np.bool_
        or not bool(scientific_canonical.item())
    ):
        raise ValueError(
            "scientific archive must declare scientific_canonical=true"
        )
    for name in (
        "collection_manifest_bound",
        "collection_scientific_ready",
    ):
        value = np.asarray(archive[name])
        if value.shape != () or value.dtype != np.bool_ or not bool(value.item()):
            raise ValueError(f"scientific archive requires {name}=true")
    collection_name = str(
        _scalar(archive["collection_manifest_name"], "collection_manifest_name")
    )
    if collection_name != COLLECTION_MANIFEST_NAME:
        raise ValueError(
            "scientific archive must bind canonical collection_manifest.json"
        )
    collection_format = str(
        _scalar(
            archive["collection_manifest_format"],
            "collection_manifest_format",
        )
    )
    if collection_format != COLLECTION_FORMAT:
        raise ValueError("scientific archive collection format is not v2")
    _sha256(
        _scalar(
            archive["collection_manifest_sha256"],
            "collection_manifest_sha256",
        ),
        "collection_manifest_sha256",
    )

    exact_hashes = {
        "frozen_checkpoint_sha256": CANONICAL_CHECKPOINT_SHA256,
        "action_normalization_sha256": CANONICAL_DATASET_STATS_SHA256,
        "release_config_sha256": CANONICAL_RELEASE_CONFIG_SHA256,
    }
    hash_fields = (
        "frozen_cache_sha256",
        "frozen_checkpoint_sha256",
        "action_normalization_sha256",
        "release_config_sha256",
        "flux2_model_sha256",
        "ae_model_sha256",
        "flux2_source_sha256",
        "qwen3_model_sha256",
        "instruction_manifest_sha256",
        "inference_config_sha256",
    )
    for name in hash_fields:
        actual = _sha256(_scalar(archive[name], name), name)
        expected = exact_hashes.get(name)
        if expected is not None and actual != expected:
            raise ValueError(f"{name}={actual!r}, expected pinned {expected!r}.")

    manifest_name = str(_scalar(archive["pair_manifest_name"], "pair_manifest_name"))
    if manifest_name != SCIENTIFIC_PAIR_MANIFEST_NAME:
        raise ValueError(
            "scientific pair_manifest_name must be the canonical collector "
            f"manifest {SCIENTIFIC_PAIR_MANIFEST_NAME!r}."
        )
    manifest_basename = Path(manifest_name)
    if (
        not manifest_name
        or manifest_basename.name != manifest_name
        or manifest_name in {".", ".."}
        or not manifest_name.endswith(".json")
    ):
        raise ValueError("pair_manifest_name must be one safe JSON basename.")
    manifest_paths = _strings(
        archive["selected_pair_manifest_relative_path"],
        "selected_pair_manifest_relative_path",
    )
    manifest_hashes = _strings(
        archive["selected_pair_manifest_sha256"],
        "selected_pair_manifest_sha256",
        len(manifest_paths),
    )
    if len(manifest_paths) == 0:
        raise ValueError("scientific pair-manifest selection must not be empty.")
    records: list[dict[str, str]] = []
    for index, (relative_text, digest) in enumerate(
        zip(manifest_paths.tolist(), manifest_hashes.tolist(), strict=True)
    ):
        relative = Path(str(relative_text))
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or relative.name != manifest_name
            or relative.as_posix() != str(relative_text)
        ):
            raise ValueError(
                "selected pair-manifest paths must be normalized relative paths "
                f"ending in {manifest_name!r}."
            )
        records.append(
            {
                "relative_path": str(relative_text),
                "sha256": _sha256(
                    digest, f"selected_pair_manifest_sha256[{index}]"
                ),
            }
        )
    if len({record["relative_path"] for record in records}) != len(records):
        raise ValueError("selected pair-manifest paths must be unique.")
    if records != sorted(records, key=lambda record: record["relative_path"]):
        raise ValueError("selected pair-manifest records must be path sorted.")
    expected_selection = _canonical_hash(
        {
            "pair_manifest_name": manifest_name,
            "selected_pair_manifests": records,
        }
    )
    declared_selection = _sha256(
        _scalar(
            archive["pair_manifest_selection_sha256"],
            "pair_manifest_selection_sha256",
        ),
        "pair_manifest_selection_sha256",
    )
    if declared_selection != expected_selection:
        raise ValueError(
            "pair_manifest_selection_sha256 disagrees with selected records."
        )
    collection_selection = _sha256(
        _scalar(
            archive["collection_pair_manifest_selection_sha256"],
            "collection_pair_manifest_selection_sha256",
        ),
        "collection_pair_manifest_selection_sha256",
    )
    if collection_selection != declared_selection:
        raise ValueError(
            "collection scientific-eligible pair set disagrees with archive selection"
        )


@dataclass
class OracleData:
    sample_id: np.ndarray
    task_id: np.ndarray
    episode_id: np.ndarray
    base_group_id: np.ndarray
    branch_pair_uid: np.ndarray
    pair_id: np.ndarray
    pair_member: np.ndarray
    intervention_kind: np.ndarray
    expert_replanned: np.ndarray
    base_context: torch.Tensor
    base_action: torch.Tensor
    action_target: torch.Tensor
    raw_features: torch.Tensor
    relation_features: torch.Tensor
    future_features: torch.Tensor | None
    future_horizon_steps: int | None
    future_dt_seconds: float | None
    phase: np.ndarray
    event_index: np.ndarray
    phase_index: np.ndarray
    progress_bin: np.ndarray
    phase_progress: np.ndarray
    frame_index: np.ndarray
    estimand: np.ndarray
    primary_eligible: np.ndarray
    anchor_stage: np.ndarray
    action_chunk_crosses_event: np.ndarray
    action_chunk_crosses_event_known: np.ndarray
    scene_nuisance_hash: np.ndarray
    task_context_hash: np.ndarray
    role_schema_hash: np.ndarray
    assignment_provenance: np.ndarray
    intervention_axis: np.ndarray
    intervention_direction: np.ndarray
    gripper_state: np.ndarray
    gripper_valid: np.ndarray
    provenance: str
    scientific_canonical: bool
    collection_manifest_sha256: str | None

    @property
    def n(self) -> int:
        return int(self.base_context.shape[0])


def load_oracle_archive(
    path: Path,
    *,
    scientific: bool = True,
) -> OracleData:
    if not path.is_file():
        raise FileNotFoundError(f"oracle archive does not exist: {path}")
    with np.load(path, allow_pickle=False) as archive:
        missing = sorted(REQUIRED_FIELDS - set(archive.files))
        if missing:
            raise ValueError(f"oracle archive missing fields: {missing}")
        schema_version = int(_scalar(archive["schema_version"], "schema_version"))
        if schema_version not in {1, 2, ORACLE_SCHEMA_VERSION}:
            raise ValueError(f"unsupported schema_version {schema_version}")
        if scientific and schema_version != ORACLE_SCHEMA_VERSION:
            raise ValueError(
                f"scientific mode requires schema_version={ORACLE_SCHEMA_VERSION}."
            )
        provenance = str(_scalar(archive["provenance"], "provenance"))
        if scientific and provenance != CANONICAL_PROVENANCE:
            raise ValueError(
                "scientific mode requires provenance "
                f"{CANONICAL_PROVENANCE!r}, got {provenance!r}."
            )
        if scientific:
            missing_evidence = sorted(
                (SCIENTIFIC_EVIDENCE_FIELDS | SCIENTIFIC_ALIGNMENT_FIELDS)
                - set(archive.files)
            )
            if missing_evidence:
                raise ValueError(
                    "scientific archive missing replan evidence fields: "
                    f"{missing_evidence}"
                )
            _validate_scientific_frozen_cache_metadata(archive)
        scientific_canonical = (
            bool(_scalar(archive["scientific_canonical"], "scientific_canonical"))
            if "scientific_canonical" in archive.files
            else False
        )
        if scientific and not scientific_canonical:
            raise ValueError("scientific mode requires scientific_canonical=true")
        collection_manifest_sha256 = (
            str(
                _scalar(
                    archive["collection_manifest_sha256"],
                    "collection_manifest_sha256",
                )
            )
            if "collection_manifest_sha256" in archive.files
            and str(
                _scalar(
                    archive["collection_manifest_sha256"],
                    "collection_manifest_sha256",
                )
            )
            else None
        )

        sample_id = _strings(archive["sample_id"], "sample_id")
        n = int(sample_id.shape[0])
        if n == 0 or len(set(sample_id.tolist())) != n:
            raise ValueError("sample_id must be non-empty and unique.")
        task_id = _strings(archive["task_id"], "task_id", n)
        intervention_kind = _strings(
            archive["intervention_kind"], "intervention_kind", n
        )
        episode_id = _numeric(
            archive["episode_id"], "episode_id", shape=(n,)
        ).astype(np.int64)
        base_group_id = (
            _strings(archive["base_group_id"], "base_group_id", n)
            if "base_group_id" in archive.files
            else np.asarray(
                [f"{task}:{episode}" for task, episode in zip(task_id, episode_id, strict=True)]
            )
        )
        branch_pair_uid = (
            _strings(archive["branch_pair_uid"], "branch_pair_uid", n)
            if "branch_pair_uid" in archive.files
            else np.asarray([f"development:{value}" for value in archive["pair_id"]])
        )
        pair_id = _numeric(archive["pair_id"], "pair_id", shape=(n,)).astype(
            np.int64
        )
        pair_member = _numeric(
            archive["pair_member"], "pair_member", shape=(n,)
        ).astype(np.int64)
        expert_replanned = _numeric(
            archive["expert_replanned"], "expert_replanned", shape=(n,)
        ).astype(bool)
        expert_plan_id = (
            _strings(archive["expert_plan_id"], "expert_plan_id", n)
            if "expert_plan_id" in archive.files
            else np.full(n, "development-unknown", dtype="U19")
        )
        replan_provenance = (
            _strings(
                archive["replan_provenance"], "replan_provenance", n
            )
            if "replan_provenance" in archive.files
            else np.full(n, "development-unknown", dtype="U19")
        )
        intervention_applied = (
            _numeric(
                archive["intervention_applied"],
                "intervention_applied",
                shape=(n,),
            ).astype(bool)
            if "intervention_applied" in archive.files
            else np.zeros(n, dtype=bool)
        )
        action_path_reused = (
            _numeric(
                archive["action_path_reused"],
                "action_path_reused",
                shape=(n,),
            ).astype(bool)
            if "action_path_reused" in archive.files
            else np.zeros(n, dtype=bool)
        )
        role_delta_xyz_actual = (
            _numeric(
                archive["role_delta_xyz_actual"],
                "role_delta_xyz_actual",
                shape=(n, 2, 3),
            ).astype(np.float32)
            if "role_delta_xyz_actual" in archive.files
            else np.zeros((n, 2, 3), dtype=np.float32)
        )
        role_delta_valid = (
            _numeric(
                archive["role_delta_valid"],
                "role_delta_valid",
                shape=(n, 2),
            ).astype(bool)
            if "role_delta_valid" in archive.files
            else np.zeros((n, 2), dtype=bool)
        )
        if not bool(np.isin(pair_member, (-1, 0, 1)).all()):
            raise ValueError("pair_member must contain only -1, 0, or 1.")
        if bool(((pair_id < 0) != (pair_member < 0)).any()):
            raise ValueError("unpaired samples must use pair_id=pair_member=-1.")

        base_hidden_np = _numeric(
            archive["base_hidden"], "base_hidden", shape=(n, None)
        ).astype(np.float32)
        if scientific:
            hidden_varies = base_hidden_np.shape[1] > 0 and bool(
                (np.ptp(base_hidden_np.astype(np.float64), axis=0) > 1e-10).any()
            )
            if not hidden_varies:
                raise ValueError(
                    "scientific base_hidden must be nonconstant frozen ImageWAM "
                    "features across samples."
                )
        base_action_np = np.asarray(archive["base_action"])
        action_target_np = np.asarray(archive["action_target"])
        if (
            base_action_np.shape != action_target_np.shape
            or base_action_np.ndim < 2
            or base_action_np.shape[0] != n
        ):
            raise ValueError(
                "base_action and action_target must share shape [N,...]."
            )
        if scientific and base_action_np.shape != (
            n,
            CANONICAL_ACTION_HORIZON,
            REQUIRED_ACTION_DIM,
        ):
            raise ValueError(
                "scientific base_action/action_target must have exact shape "
                f"[N,{CANONICAL_ACTION_HORIZON},{REQUIRED_ACTION_DIM}], got "
                f"{base_action_np.shape}."
            )
        if not bool(np.isfinite(base_action_np).all()) or not bool(
            np.isfinite(action_target_np).all()
        ):
            raise ValueError("base_action/action_target must be finite.")
        base_action_np = base_action_np.reshape(n, -1).astype(np.float32)
        action_target_np = action_target_np.reshape(n, -1).astype(np.float32)

        raw_xyz_np = _numeric(
            archive["raw_xyz"],
            "raw_xyz",
            shape=(n, None, 3),
            finite=False,
        ).astype(np.float32)
        raw_valid_np = _numeric(
            archive["raw_xyz_valid"],
            "raw_xyz_valid",
            shape=raw_xyz_np.shape[:2],
        ).astype(bool)
        role_values: dict[str, np.ndarray] = {}
        for prefix in ("eef", "manipuland", "goal"):
            role_values[f"{prefix}_xyz"] = _numeric(
                archive[f"{prefix}_xyz"],
                f"{prefix}_xyz",
                shape=(n, 2, 3),
                finite=False,
            ).astype(np.float32)
            role_values[f"{prefix}_valid"] = _numeric(
                archive[f"{prefix}_valid"],
                f"{prefix}_valid",
                shape=(n, 2),
            ).astype(bool)
        gripper_np = _numeric(
            archive["gripper_state"],
            "gripper_state",
            shape=(n, 2),
            finite=False,
        ).astype(np.float32)
        gripper_valid_np = _numeric(
            archive["gripper_valid"], "gripper_valid", shape=(n, 2)
        ).astype(bool)
        assignment_values = {
            name: _numeric(
                archive[name], name, shape=(n, 2, 2)
            ).astype(bool)
            for name in (
                "manipuland_eef_assignment",
                "manipuland_goal_assignment",
            )
        }
        phase_np = (
            _numeric(archive["phase"], "phase", shape=(n,)).astype(np.float32)
            if "phase" in archive.files
            else np.zeros(n, dtype=np.float32)
        )
        event_index = (
            _numeric(archive["event_index"], "event_index", shape=(n,)).astype(np.int64)
            if "event_index" in archive.files
            else np.zeros(n, dtype=np.int64)
        )
        phase_index = (
            _numeric(archive["phase_index"], "phase_index", shape=(n,)).astype(np.int64)
            if "phase_index" in archive.files
            else np.zeros(n, dtype=np.int64)
        )
        progress_bin = (
            _numeric(archive["progress_bin"], "progress_bin", shape=(n,)).astype(np.int64)
            if "progress_bin" in archive.files
            else np.zeros(n, dtype=np.int64)
        )
        phase_progress = (
            _numeric(archive["phase_progress"], "phase_progress", shape=(n,)).astype(np.float32)
            if "phase_progress" in archive.files
            else np.zeros(n, dtype=np.float32)
        )
        if bool(((phase_progress < 0.0) | (phase_progress > 1.0)).any()):
            raise ValueError("phase_progress must lie in [0,1].")
        frame_index = (
            _numeric(archive["frame_index"], "frame_index", shape=(n,)).astype(
                np.int64
            )
            if "frame_index" in archive.files
            else np.full(n, -1, dtype=np.int64)
        )
        estimand = (
            _strings(archive["estimand"], "estimand", n)
            if "estimand" in archive.files
            else np.full(n, DEVELOPMENT_ESTIMAND, dtype="U32")
        )
        primary_eligible = (
            _numeric(
                archive["primary_eligible"],
                "primary_eligible",
                shape=(n,),
            ).astype(bool)
            if "primary_eligible" in archive.files
            else np.zeros(n, dtype=bool)
        )
        anchor_stage = (
            _strings(archive["anchor_stage"], "anchor_stage", n)
            if "anchor_stage" in archive.files
            else np.full(n, DEVELOPMENT_ANCHOR_STAGE, dtype="U32")
        )
        action_chunk_crosses_event = (
            _numeric(
                archive["action_chunk_crosses_event"],
                "action_chunk_crosses_event",
                shape=(n,),
            ).astype(bool)
            if "action_chunk_crosses_event" in archive.files
            else np.zeros(n, dtype=bool)
        )
        action_chunk_crosses_event_known = (
            _numeric(
                archive["action_chunk_crosses_event_known"],
                "action_chunk_crosses_event_known",
                shape=(n,),
            ).astype(bool)
            if "action_chunk_crosses_event_known" in archive.files
            else np.zeros(n, dtype=bool)
        )
        if scientific:
            initial = estimand == PRIMARY_ESTIMAND
            auxiliary = estimand == AUXILIARY_ESTIMAND
            if not bool((initial | auxiliary).all()):
                raise ValueError("scientific archive contains an unknown estimand")
            if not bool(action_chunk_crosses_event_known.all()):
                raise ValueError(
                    "scientific archive has unknown action-chunk event crossings"
                )
            if bool((primary_eligible & ~initial).any()):
                raise ValueError(
                    "only initial_state_layout_response may be primary eligible"
                )
            if bool((primary_eligible & action_chunk_crosses_event).any()):
                raise ValueError(
                    "an action chunk that crosses an event cannot be primary eligible"
                )
            if bool((initial & (frame_index != 0)).any()):
                raise ValueError("initial-state estimands must use frame_index=0")
            if not bool(
                ((~initial) | (anchor_stage == PRIMARY_ANCHOR_STAGE)).all()
            ) or not bool(
                ((~auxiliary) | (anchor_stage == AUXILIARY_ANCHOR_STAGE)).all()
            ):
                raise ValueError("estimand/anchor_stage contract mismatch")
        scene_nuisance_hash = (
            _strings(archive["scene_nuisance_hash"], "scene_nuisance_hash", n)
            if "scene_nuisance_hash" in archive.files
            else np.full(n, "development-unknown", dtype="U19")
        )
        task_context_hash = (
            _strings(archive["task_context_hash"], "task_context_hash", n)
            if "task_context_hash" in archive.files
            else np.full(n, "development-unknown", dtype="U19")
        )
        role_schema_hash = (
            _strings(archive["role_schema_hash"], "role_schema_hash", n)
            if "role_schema_hash" in archive.files
            else np.full(n, "development-unknown", dtype="U19")
        )
        assignment_provenance = (
            _strings(archive["assignment_provenance"], "assignment_provenance", n)
            if "assignment_provenance" in archive.files
            else np.full(n, "development-unknown", dtype="U19")
        )
        if scientific:
            if bool((event_index < 0).any()) or bool((phase_index < 0).any()):
                raise ValueError(
                    "scientific event_index and phase_index must be nonnegative."
                )
            auxiliary_rows = estimand == AUXILIARY_ESTIMAND
            if not bool(
                (
                    (~auxiliary_rows)
                    | np.isin(progress_bin, SCIENTIFIC_PROGRESS_BINS)
                ).all()
            ):
                raise ValueError(
                    "scientific auxiliary progress_bin must contain only the "
                    f"pre-registered bins {list(SCIENTIFIC_PROGRESS_BINS)}."
                )
            if not bool(
                np.allclose(phase_np, phase_index, rtol=0.0, atol=1e-7)
            ):
                raise ValueError(
                    "scientific phase must equal phase_index for every sample."
                )
            expected_progress_bin = np.minimum(
                (phase_progress * 10.0).astype(np.int16), 9
            )
            if not bool(np.array_equal(progress_bin, expected_progress_bin)):
                raise ValueError(
                    "scientific progress_bin must be the 10-bin quantization of "
                    "phase_progress."
                )
            for name, values in (
                ("scene_nuisance_hash", scene_nuisance_hash),
                ("task_context_hash", task_context_hash),
                ("role_schema_hash", role_schema_hash),
            ):
                for index, value in enumerate(values.tolist()):
                    _sha256(value, f"{name}[{index}]")
            if not bool(
                (assignment_provenance == CANONICAL_ASSIGNMENT_PROVENANCE).all()
            ):
                raise ValueError(
                    "scientific assignment_provenance must equal the canonical "
                    f"value {CANONICAL_ASSIGNMENT_PROVENANCE!r}."
                )
        intervention_axis = (
            _numeric(archive["intervention_axis"], "intervention_axis", shape=(n,)).astype(np.int64)
            if "intervention_axis" in archive.files
            else np.full(n, -1, dtype=np.int64)
        )
        intervention_direction = (
            _numeric(
                archive["intervention_direction"],
                "intervention_direction",
                shape=(n,),
            ).astype(np.float32)
            if "intervention_direction" in archive.files
            else np.zeros(n, dtype=np.float32)
        )
        if bool(~np.isin(intervention_axis, (-1, 0, 1, 2)).all()):
            raise ValueError("intervention_axis must be -1, 0, 1, or 2.")
        workspace_scale_np = (
            _numeric(
                archive["workspace_scale"],
                "workspace_scale",
                shape=(3,),
            ).astype(np.float32)
            if "workspace_scale" in archive.files
            else np.ones(3, dtype=np.float32)
        )
        if bool((workspace_scale_np <= 0).any()):
            raise ValueError("workspace_scale must be positive.")

        # A0 is derived from the exact same EEF/manipuland/goal nodes as A1.
        # The archive raw_xyz is still shape/finite-audited above for backwards
        # compatibility, but cannot give A0 a weaker or different point set.
        same_node_xyz = np.concatenate(
            [
                role_values["eef_xyz"],
                role_values["manipuland_xyz"],
                role_values["goal_xyz"],
            ],
            axis=1,
        )
        same_node_valid = np.concatenate(
            [
                role_values["eef_valid"],
                role_values["manipuland_valid"],
                role_values["goal_valid"],
            ],
            axis=1,
        )
        raw_features = build_raw_xyz_features(
            torch.from_numpy(same_node_xyz),
            torch.from_numpy(same_node_valid),
            workspace_scale=torch.from_numpy(workspace_scale_np),
        )
        relation_features = build_typed_relation_features(
            eef_xyz=torch.from_numpy(role_values["eef_xyz"]),
            eef_valid=torch.from_numpy(role_values["eef_valid"]),
            manipuland_xyz=torch.from_numpy(role_values["manipuland_xyz"]),
            manipuland_valid=torch.from_numpy(role_values["manipuland_valid"]),
            goal_xyz=torch.from_numpy(role_values["goal_xyz"]),
            goal_valid=torch.from_numpy(role_values["goal_valid"]),
            manipuland_eef_assignment=torch.from_numpy(
                assignment_values["manipuland_eef_assignment"]
            ),
            manipuland_goal_assignment=torch.from_numpy(
                assignment_values["manipuland_goal_assignment"]
            ),
            workspace_scale=torch.from_numpy(workspace_scale_np),
        )
        role_condition = build_role_condition_features(
            torch.from_numpy(gripper_np),
            torch.from_numpy(gripper_valid_np),
            torch.from_numpy(phase_np),
        )
        base_context = torch.cat(
            [torch.from_numpy(base_hidden_np), role_condition], dim=-1
        )

        future_fields = {
            "future_eef_xyz",
            "future_eef_valid",
            "future_manipuland_xyz",
            "future_manipuland_valid",
            "future_goal_xyz",
            "future_goal_valid",
            "future_manipuland_eef_assignment",
            "future_manipuland_goal_assignment",
        }
        present_future = future_fields & set(archive.files)
        if present_future and present_future != future_fields:
            raise ValueError(
                "future role fields must be all present or all absent; present="
                f"{sorted(present_future)}"
            )
        future_features: torch.Tensor | None = None
        future_horizon_steps: int | None = None
        future_dt_seconds: float | None = None
        if present_future:
            if scientific and not {
                "future_horizon_steps",
                "future_dt_seconds",
            } <= set(archive.files):
                raise ValueError(
                    "scientific A3 fields require fixed future_horizon_steps "
                    "and future_dt_seconds."
                )
            if "future_horizon_steps" in archive.files:
                future_horizon_steps = int(
                    _scalar(archive["future_horizon_steps"], "future_horizon_steps")
                )
                if future_horizon_steps <= 0:
                    raise ValueError("future_horizon_steps must be positive.")
            if "future_dt_seconds" in archive.files:
                future_dt_seconds = float(
                    _scalar(archive["future_dt_seconds"], "future_dt_seconds")
                )
                if not math.isfinite(future_dt_seconds) or future_dt_seconds <= 0:
                    raise ValueError("future_dt_seconds must be positive and finite.")
            future_values: dict[str, np.ndarray] = {}
            for prefix in ("eef", "manipuland", "goal"):
                future_values[f"{prefix}_xyz"] = _numeric(
                    archive[f"future_{prefix}_xyz"],
                    f"future_{prefix}_xyz",
                    shape=(n, 2, 3),
                    finite=False,
                ).astype(np.float32)
                future_values[f"{prefix}_valid"] = _numeric(
                    archive[f"future_{prefix}_valid"],
                    f"future_{prefix}_valid",
                    shape=(n, 2),
                ).astype(bool)
            future_relation = build_typed_relation_features(
                eef_xyz=torch.from_numpy(future_values["eef_xyz"]),
                eef_valid=torch.from_numpy(future_values["eef_valid"]),
                manipuland_xyz=torch.from_numpy(future_values["manipuland_xyz"]),
                manipuland_valid=torch.from_numpy(
                    future_values["manipuland_valid"]
                ),
                goal_xyz=torch.from_numpy(future_values["goal_xyz"]),
                goal_valid=torch.from_numpy(future_values["goal_valid"]),
                manipuland_eef_assignment=torch.from_numpy(
                    _numeric(
                        archive["future_manipuland_eef_assignment"],
                        "future_manipuland_eef_assignment",
                        shape=(n, 2, 2),
                    ).astype(bool)
                ),
                manipuland_goal_assignment=torch.from_numpy(
                    _numeric(
                        archive["future_manipuland_goal_assignment"],
                        "future_manipuland_goal_assignment",
                        shape=(n, 2, 2),
                    ).astype(bool)
                ),
                workspace_scale=torch.from_numpy(workspace_scale_np),
            )


            future_valid = future_relation[:, -8:].bool().any(dim=-1)
            future_features = build_future_relation_delta(
                relation_features, future_relation, future_valid
            )

    _validate_pairs(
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
        scientific=scientific,
    )
    if scientific:
        if len(set(task_id.tolist())) < 4:
            raise ValueError("scientific task-holdout mode requires at least 4 tasks.")
        _validate_scientific_design(
            task_id=task_id,
            episode_id=episode_id,
            base_group_id=base_group_id,
            pair_member=pair_member,
            intervention_kind=intervention_kind,
            estimand=estimand,
            primary_eligible=primary_eligible,
            anchor_stage=anchor_stage,
            action_chunk_crosses_event=action_chunk_crosses_event,
            action_chunk_crosses_event_known=action_chunk_crosses_event_known,
        )

    return OracleData(
        sample_id=sample_id,
        task_id=task_id,
        episode_id=episode_id,
        base_group_id=base_group_id,
        branch_pair_uid=branch_pair_uid,
        pair_id=pair_id,
        pair_member=pair_member,
        intervention_kind=intervention_kind,
        expert_replanned=expert_replanned,
        base_context=base_context,
        base_action=torch.from_numpy(base_action_np),
        action_target=torch.from_numpy(action_target_np),
        raw_features=raw_features,
        relation_features=relation_features,
        future_features=future_features,
        future_horizon_steps=future_horizon_steps,
        future_dt_seconds=future_dt_seconds,
        phase=phase_np,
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
        gripper_state=gripper_np,
        gripper_valid=gripper_valid_np,
        provenance=provenance,
        scientific_canonical=scientific_canonical,
        collection_manifest_sha256=collection_manifest_sha256,
    )


def _validate_pairs(
    *,
    task_id: np.ndarray,
    episode_id: np.ndarray,
    base_group_id: np.ndarray,
    branch_pair_uid: np.ndarray,
    pair_id: np.ndarray,
    pair_member: np.ndarray,
    intervention_kind: np.ndarray,
    expert_replanned: np.ndarray,
    expert_plan_id: np.ndarray,
    replan_provenance: np.ndarray,
    intervention_applied: np.ndarray,
    action_path_reused: np.ndarray,
    role_delta_xyz_actual: np.ndarray,
    role_delta_valid: np.ndarray,
    event_index: np.ndarray,
    phase_index: np.ndarray,
    progress_bin: np.ndarray,
    phase_progress: np.ndarray,
    frame_index: np.ndarray,
    estimand: np.ndarray,
    primary_eligible: np.ndarray,
    anchor_stage: np.ndarray,
    action_chunk_crosses_event: np.ndarray,
    action_chunk_crosses_event_known: np.ndarray,
    scene_nuisance_hash: np.ndarray,
    task_context_hash: np.ndarray,
    role_schema_hash: np.ndarray,
    assignment_provenance: np.ndarray,
    intervention_axis: np.ndarray,
    intervention_direction: np.ndarray,
    scientific: bool,
) -> None:
    uid_to_pair: dict[str, int] = {}
    for value in sorted(set(pair_id[pair_id >= 0].tolist())):
        indices = np.flatnonzero(pair_id == value)
        if len(indices) != 2 or set(pair_member[indices].tolist()) != {0, 1}:
            raise ValueError(f"pair {value} must contain exactly members 0 and 1.")
        if len(set(task_id[indices].tolist())) != 1:
            raise ValueError(f"pair {value} crosses task identity.")
        if len(set(episode_id[indices].tolist())) != 1:
            raise ValueError(f"pair {value} crosses source episode/seed identity.")
        for name, values in (
            ("base_group_id", base_group_id),
            ("branch_pair_uid", branch_pair_uid),
            ("event_index", event_index),
            ("phase_index", phase_index),
            ("progress_bin", progress_bin),
            ("frame_index", frame_index),
            ("estimand", estimand),
            ("primary_eligible", primary_eligible),
            ("anchor_stage", anchor_stage),
            ("action_chunk_crosses_event", action_chunk_crosses_event),
            (
                "action_chunk_crosses_event_known",
                action_chunk_crosses_event_known,
            ),
            ("scene_nuisance_hash", scene_nuisance_hash),
            ("task_context_hash", task_context_hash),
            ("role_schema_hash", role_schema_hash),
            ("assignment_provenance", assignment_provenance),
            ("intervention_axis", intervention_axis),
            ("intervention_direction", intervention_direction),
        ):
            if len(set(values[indices].tolist())) != 1:
                raise ValueError(f"pair {value} mismatches {name}.")
        if float(np.ptp(phase_progress[indices])) > MAX_PHASE_PROGRESS_MISMATCH:
            raise ValueError(
                f"pair {value} phase_progress differs by more than "
                f"{MAX_PHASE_PROGRESS_MISMATCH}."
            )
        uid = str(branch_pair_uid[indices[0]])
        if not uid or uid in {"development-unknown", "unknown"}:
            raise ValueError(f"pair {value} lacks a branch_pair_uid.")
        previous = uid_to_pair.setdefault(uid, int(value))
        if previous != int(value):
            raise ValueError(
                f"branch_pair_uid {uid!r} aliases pair ids {previous} and {value}."
            )
        ordered = sorted(indices, key=lambda index: int(pair_member[index]))
        base_index, intervention_index = ordered
        if intervention_kind[base_index] != "base":
            raise ValueError(
                f"pair {value} member 0 must use intervention_kind='base'."
            )
        kind = str(intervention_kind[intervention_index])
        if kind == "base":
            raise ValueError(f"pair {value} member 1 must be an intervention.")
        if scientific:
            for name, values in (
                ("base_group_id", base_group_id),
                ("scene_nuisance_hash", scene_nuisance_hash),
                ("task_context_hash", task_context_hash),
                ("role_schema_hash", role_schema_hash),
                ("assignment_provenance", assignment_provenance),
            ):
                value_string = str(values[base_index]).strip()
                if not value_string or "unknown" in value_string.lower():
                    raise ValueError(f"pair {value} lacks scientific {name}.")
            if kind not in SUPPORTED_INTERVENTIONS:
                raise ValueError(
                    f"pair {value} uses unsupported intervention {kind!r}."
                )
            if not bool(action_chunk_crosses_event_known[indices].all()):
                raise ValueError(
                    f"pair {value} has unknown action-chunk event crossings."
                )
            if kind == "mirror_lr" and bool(primary_eligible[indices].any()):
                raise ValueError(
                    f"mirror stress pair {value} cannot be primary eligible."
                )
            if not bool(expert_replanned[indices].all()):
                raise ValueError(
                    f"physical pair {value} ({kind}) was not expert replanned."
                )
            if expert_plan_id[base_index] == expert_plan_id[intervention_index]:
                raise ValueError(
                    f"physical pair {value} reused one expert plan id."
                )
            if not bool(
                (
                    replan_provenance[indices]
                    == CANONICAL_REPLAN_PROVENANCE
                ).all()
            ):
                raise ValueError(
                    f"physical pair {value} lacks canonical replan provenance."
                )
            if bool(action_path_reused[indices].any()):
                raise ValueError(
                    f"physical pair {value} declares a reused action path."
                )
            if bool(intervention_applied[base_index]):
                raise ValueError(f"pair {value} marks its base as intervened.")
            delta = role_delta_xyz_actual[intervention_index]
            delta_valid = role_delta_valid[intervention_index]
            if kind == SHAM_INTERVENTION:
                if bool(intervention_applied[intervention_index]):
                    raise ValueError(f"sham pair {value} applies a physical change.")
                if bool(delta_valid.any()) or float(np.abs(delta).max()) > 1e-8:
                    raise ValueError(f"sham pair {value} declares a role delta.")
                if int(intervention_axis[intervention_index]) != -1 or abs(
                    float(intervention_direction[intervention_index])
                ) > 1e-8:
                    raise ValueError(f"sham pair {value} declares an axis/direction.")
            else:
                if not bool(intervention_applied[intervention_index]):
                    raise ValueError(f"physical pair {value} was not applied.")
                if not bool(delta_valid.any()) or float(
                    np.linalg.norm(delta[delta_valid], axis=-1).max()
                ) <= 1e-4:
                    raise ValueError(
                        f"physical pair {value} has no measured non-zero role delta."
                    )
                if int(intervention_axis[intervention_index]) not in (0, 1, 2):
                    raise ValueError(f"physical pair {value} lacks a valid axis.")
                if abs(float(intervention_direction[intervention_index])) < 1e-8:
                    raise ValueError(f"physical pair {value} lacks a direction.")
                if kind != "mirror_lr":
                    axis = int(intervention_axis[intervention_index])
                    signed_delta = delta[delta_valid, axis] * float(
                        intervention_direction[intervention_index]
                    )
                    if not bool((signed_delta > 1e-4).any()):
                        raise ValueError(
                            f"physical pair {value} role delta contradicts its "
                            "declared axis/direction."
                        )


def _validate_scientific_design(
    *,
    task_id: np.ndarray,
    episode_id: np.ndarray,
    base_group_id: np.ndarray,
    pair_member: np.ndarray,
    intervention_kind: np.ndarray,
    estimand: np.ndarray,
    primary_eligible: np.ndarray,
    anchor_stage: np.ndarray,
    action_chunk_crosses_event: np.ndarray,
    action_chunk_crosses_event_known: np.ndarray,
) -> None:
    """Require independent seed coverage, not a large number of correlated frames."""

    task_to_groups: dict[str, set[str]] = {}
    group_to_kinds: dict[str, set[str]] = {}
    group_to_episode: dict[str, set[int]] = {}
    group_to_task: dict[str, set[str]] = {}
    effective_primary = (
        primary_eligible
        & (estimand == PRIMARY_ESTIMAND)
        & (anchor_stage == PRIMARY_ANCHOR_STAGE)
        & action_chunk_crosses_event_known
        & ~action_chunk_crosses_event
    )
    changed = np.flatnonzero((pair_member == 1) & effective_primary)
    for index in changed:
        group = str(base_group_id[index])
        task = str(task_id[index])
        task_to_groups.setdefault(task, set()).add(group)
        group_to_kinds.setdefault(group, set()).add(str(intervention_kind[index]))
        group_to_episode.setdefault(group, set()).add(int(episode_id[index]))
        group_to_task.setdefault(group, set()).add(task)
    required_kinds = set(PAIRED_INTERVENTIONS)
    for group, kinds in group_to_kinds.items():
        if len(group_to_episode[group]) != 1 or len(group_to_task[group]) != 1:
            raise ValueError(f"base group {group!r} crosses task or seed identity.")
        missing = required_kinds - kinds
        if missing:
            raise ValueError(
                f"base group {group!r} lacks matched branches: {sorted(missing)}"
            )
    for task in sorted(set(task_id.tolist())):
        groups = task_to_groups.get(str(task), set())
        if len(groups) < MIN_SCIENTIFIC_SEEDS_PER_TASK:
            raise ValueError(
                f"task {task!r} has {len(groups)} independent seeds; scientific "
                f"mode requires {MIN_SCIENTIFIC_SEEDS_PER_TASK}."
            )


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    description: dict[str, Any]


def make_split(
    data: OracleData,
    *,
    mode: str,
    seed: int,
    test_task: str | None = None,
    validation_task: str | None = None,
) -> Split:
    rng = random.Random(seed)
    if mode == "task":
        groups = sorted(set(data.task_id.tolist()))
        if len(groups) < 3:
            raise ValueError("task split requires at least three tasks.")
        if (test_task is None) != (validation_task is None):
            raise ValueError(
                "test_task and validation_task must be specified together."
            )
        if test_task is not None:
            if test_task == validation_task:
                raise ValueError("test_task and validation_task must differ.")
            unknown = {str(test_task), str(validation_task)} - set(groups)
            if unknown:
                raise ValueError(f"requested split contains unknown tasks: {unknown}")
            test_groups = {str(test_task)}
            validation_groups = {str(validation_task)}
            train_groups = set(groups) - test_groups - validation_groups
        else:
            rng.shuffle(groups)
            test_groups = {groups[0]}
            validation_groups = {groups[1]}
            train_groups = set(groups[2:])
        train = np.flatnonzero(np.isin(data.task_id, list(train_groups)))
        validation = np.flatnonzero(
            np.isin(data.task_id, list(validation_groups))
        )
        test = np.flatnonzero(np.isin(data.task_id, list(test_groups)))
        description = {
            "mode": mode,
            "train_tasks": sorted(train_groups),
            "validation_tasks": sorted(validation_groups),
            "test_tasks": sorted(test_groups),
        }
    elif mode == "episode":


        group_keys = data.base_group_id.astype(str)
        groups = sorted(set(group_keys.tolist()))
        if len(groups) < 5:
            raise ValueError("episode split requires at least five independent groups.")
        rng.shuffle(groups)
        n_test = max(1, int(round(0.2 * len(groups))))
        n_validation = max(1, int(round(0.2 * len(groups))))
        test_groups = set(groups[:n_test])
        validation_groups = set(groups[n_test : n_test + n_validation])
        train_groups = set(groups[n_test + n_validation :])
        train = np.flatnonzero(np.isin(group_keys, list(train_groups)))
        validation = np.flatnonzero(
            np.isin(group_keys, list(validation_groups))
        )
        test = np.flatnonzero(np.isin(group_keys, list(test_groups)))
        description = {
            "mode": mode,
            "train_group_count": len(train_groups),
            "validation_group_count": len(validation_groups),
            "test_group_count": len(test_groups),
        }
    else:
        raise ValueError(f"unknown split mode {mode!r}")
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("split produced an empty train/validation/test partition.")
    partitions = (train, validation, test)
    for left in range(len(partitions)):
        left_pairs = set(data.pair_id[partitions[left]].tolist()) - {-1}
        for right in range(left + 1, len(partitions)):
            right_pairs = set(data.pair_id[partitions[right]].tolist()) - {-1}
            overlap = left_pairs & right_pairs
            if overlap:
                raise ValueError(
                    "matched pair leakage across split partitions: "
                    f"{sorted(overlap)[:5]}"
                )
            left_groups = set(data.base_group_id[partitions[left]].tolist())
            right_groups = set(data.base_group_id[partitions[right]].tolist())
            group_overlap = left_groups & right_groups
            if group_overlap:
                raise ValueError(
                    "task×seed/base_group leakage across split partitions: "
                    f"{sorted(group_overlap)[:5]}"
                )
    return Split(train, validation, test, description)


def _pair_indices(pair_id: np.ndarray, member: np.ndarray, subset: np.ndarray) -> np.ndarray:
    allowed = set(map(int, subset.tolist()))
    pairs: list[tuple[int, int]] = []
    for value in sorted(set(pair_id[subset][pair_id[subset] >= 0].tolist())):
        indices = [index for index in np.flatnonzero(pair_id == value) if index in allowed]
        if len(indices) != 2:
            continue
        ordered = sorted(indices, key=lambda index: int(member[index]))
        pairs.append((ordered[0], ordered[1]))
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def _pair_kind_by_row(data: OracleData) -> np.ndarray:
    """Broadcast each changed member's kind to both rows of its pair."""

    kinds = np.full(data.n, "unpaired", dtype="U24")
    for value in sorted(set(data.pair_id[data.pair_id >= 0].tolist())):
        indices = np.flatnonzero(data.pair_id == value)
        changed = indices[data.pair_member[indices] == 1]
        if len(indices) != 2 or len(changed) != 1:
            raise ValueError(f"pair {value} is not a complete two-row pair")
        kinds[indices] = str(data.intervention_kind[changed[0]])
    return kinds


def _effective_primary_mask(data: OracleData) -> np.ndarray:
    """Primary A2 rows: frame0 core pairs with a single-event target chunk."""

    pair_kinds = _pair_kind_by_row(data)
    return (
        data.primary_eligible
        & (data.estimand == PRIMARY_ESTIMAND)
        & (data.anchor_stage == PRIMARY_ANCHOR_STAGE)
        & (data.frame_index == 0)
        & data.action_chunk_crosses_event_known
        & ~data.action_chunk_crosses_event
        & np.isin(pair_kinds, sorted(PAIRED_INTERVENTIONS))
    )


def _primary_indices(data: OracleData, subset: np.ndarray) -> np.ndarray:
    mask = _effective_primary_mask(data)
    return np.asarray([index for index in subset if mask[index]], dtype=np.int64)


def _primary_relation_pair_indices(
    data: OracleData, subset: np.ndarray
) -> np.ndarray:
    mask = _effective_primary_mask(data)
    pairs = _pair_indices(data.pair_id, data.pair_member, subset)
    return np.asarray(
        [pair for pair in pairs if bool(mask[pair].all())], dtype=np.int64
    ).reshape(-1, 2)


def _controlled_pair_indices(
    data: OracleData,
    subset: np.ndarray,
    *,
    physical_kinds: tuple[str, ...] = ("m_shift", "g_shift"),
) -> tuple[np.ndarray, np.ndarray]:
    """Match each physical changed row to the frame0 sham changed row."""

    allowed = set(map(int, subset.tolist()))
    effective = _effective_primary_mask(data)
    by_group: dict[str, dict[str, list[int]]] = {}
    for index in np.flatnonzero((data.pair_member == 1) & effective):
        if int(index) not in allowed:
            continue
        group = str(data.base_group_id[index])
        kind = str(data.intervention_kind[index])
        by_group.setdefault(group, {}).setdefault(kind, []).append(int(index))
    controlled: list[tuple[int, int]] = []
    kinds: list[str] = []
    for group in sorted(by_group):
        rows = by_group[group]
        sham = rows.get(SHAM_INTERVENTION, [])
        if len(sham) != 1:
            raise ValueError(
                f"primary base group {group!r} requires exactly one matched sham"
            )
        for kind in physical_kinds:
            physical = rows.get(kind, [])
            if len(physical) != 1:
                raise ValueError(
                    f"primary base group {group!r} requires exactly one {kind} row"
                )
            controlled.append((sham[0], physical[0]))
            kinds.append(kind)
    return (
        np.asarray(controlled, dtype=np.int64).reshape(-1, 2),
        np.asarray(kinds),
    )


def _matched_shuffle(
    data: OracleData,
    subset: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    local = {int(global_index): position for position, global_index in enumerate(subset)}
    shuffled = np.full(len(subset), -1, dtype=np.int64)
    validity = data.relation_features[:, -8:].numpy()
    for position, global_index in enumerate(subset):
        candidates = [
            int(candidate)
            for candidate in subset
            if candidate != global_index
            and data.task_id[candidate] == data.task_id[global_index]
            and data.event_index[candidate] == data.event_index[global_index]
            and data.phase_index[candidate] == data.phase_index[global_index]
            and data.progress_bin[candidate] == data.progress_bin[global_index]
            and data.intervention_kind[candidate]
            == data.intervention_kind[global_index]
            and np.array_equal(validity[candidate], validity[global_index])
            and np.array_equal(
                data.gripper_valid[candidate], data.gripper_valid[global_index]
            )
            and np.allclose(
                np.nan_to_num(data.gripper_state[candidate]),
                np.nan_to_num(data.gripper_state[global_index]),
                atol=0.05,
                rtol=0.0,
            )
            and data.base_group_id[candidate] != data.base_group_id[global_index]
            and (
                data.pair_id[global_index] < 0
                or data.pair_id[candidate] != data.pair_id[global_index]
            )
        ]
        if candidates:
            shuffled[position] = local[int(rng.choice(candidates))]
    valid = shuffled >= 0
    return shuffled, valid


def _bootstrap_mean_ci(
    values: np.ndarray,
    groups: np.ndarray,
    *,
    seed: int,
    draws: int = 2000,
) -> tuple[float, float]:
    finite = np.isfinite(values)
    values = values[finite]
    groups = groups[finite]
    unique = np.unique(groups)
    if len(values) == 0 or len(unique) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(draws, dtype=np.float64)


    grouped = {key: float(values[groups == key].mean()) for key in unique}
    for draw in range(draws):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        means[draw] = np.asarray([grouped[key] for key in sampled]).mean()
    return tuple(map(float, np.quantile(means, [0.025, 0.975])))


def _cluster_mean_map(values: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    finite = np.isfinite(values)
    output: dict[str, float] = {}
    for group in np.unique(groups[finite]):
        selected = values[finite & (groups == group)]
        if len(selected):
            output[str(group)] = float(selected.mean())
    return output


def _paired_cluster_difference_ci(
    left: Mapping[str, float],
    right: Mapping[str, float],
    *,
    seed: int,
    draws: int = 2000,
) -> tuple[float, float, float, int]:
    keys = sorted(set(left) & set(right))
    if not keys:
        return float("nan"), float("nan"), float("nan"), 0
    differences = np.asarray([left[key] - right[key] for key in keys])
    groups = np.asarray(keys)
    low, high = _bootstrap_mean_ci(
        differences, groups, seed=seed, draws=draws
    )
    return float(differences.mean()), low, high, len(keys)


def _response_summary(
    predicted: torch.Tensor,
    target: torch.Tensor,
    groups: np.ndarray,
    *,
    seed: int,
) -> dict[str, Any]:
    metrics = action_response_metrics(predicted, target)
    if len(predicted) == 0:
        return {
            **{
                key: _finite_float(value) if isinstance(value, float) else value
                for key, value in asdict(metrics).items()
            },
            "independent_seed_count": 0,
            "cosine_bootstrap_95ci": [None, None],
            "mse": None,
            "predicted_rms": None,
            "target_rms": None,
            "bootstrap_available": False,
            "bootstrap_unavailable_reason": "fewer_than_two_independent_groups",
        }
    pred_norm = torch.linalg.vector_norm(predicted.float(), dim=-1)
    target_norm = torch.linalg.vector_norm(target.float(), dim=-1)
    valid = torch.isfinite(pred_norm) & torch.isfinite(target_norm) & (target_norm > 1e-8)
    pair_cosine = torch.full_like(target_norm, torch.nan)
    pair_cosine[valid] = (
        (predicted[valid] * target[valid]).sum(dim=-1)
        / pred_norm[valid].clamp_min(1e-8)
        / target_norm[valid].clamp_min(1e-8)
    )
    cosine_low, cosine_high = _bootstrap_mean_ci(
        pair_cosine.numpy(), groups, seed=seed
    )
    return {
        **{
            key: _finite_float(value) if isinstance(value, float) else value
            for key, value in asdict(metrics).items()
        },
        "independent_seed_count": len(set(groups.tolist())),
        "cosine_bootstrap_95ci": [
            _finite_float(cosine_low),
            _finite_float(cosine_high),
        ],
        "bootstrap_available": len(set(groups.tolist())) >= 2,
        "bootstrap_unavailable_reason": (
            None
            if len(set(groups.tolist())) >= 2
            else "fewer_than_two_independent_groups"
        ),
        "mse": float(F.mse_loss(predicted, target)),
        "predicted_rms": float(torch.sqrt(predicted.float().square().mean())),
        "target_rms": float(torch.sqrt(target.float().square().mean())),
    }


def _finite_float(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def _controlled_action_diagnostics(
    controlled_target: torch.Tensor,
) -> dict[str, Any]:
    """Report controlled residual energy without turning sensitivity into filtering."""

    if len(controlled_target) == 0:
        return {
            "per_action_dimension_rms": None,
            "left_arm_rms": None,
            "right_arm_rms": None,
            "left_gripper_rms": None,
            "right_gripper_rms": None,
            "gripper_energy_fraction": None,
            "top_dimension_energy_fraction": None,
            "top_dimension_index": None,
            "warnings": ["controlled_residual_unavailable"],
        }
    shaped = controlled_target.float().reshape(
        -1, CANONICAL_ACTION_HORIZON, REQUIRED_ACTION_DIM
    )
    per_dim_energy = shaped.square().sum(dim=(0, 1))
    total_energy = float(per_dim_energy.sum())
    per_dim_rms = torch.sqrt(shaped.square().mean(dim=(0, 1)))

    def rms(columns: slice | list[int]) -> float:
        return float(torch.sqrt(shaped[..., columns].square().mean()))

    top_index = int(torch.argmax(per_dim_energy))
    top_fraction = float(per_dim_energy[top_index] / max(total_energy, 1e-12))
    gripper_energy = float(per_dim_energy[[6, 13]].sum())
    warnings: list[str] = []
    if top_fraction > 0.80:
        warnings.append(
            "top_action_dimension_energy_fraction_exceeds_0.80; sensitivity_only"
        )
    return {
        "per_action_dimension_rms": per_dim_rms.tolist(),
        "left_arm_rms": rms(slice(0, 6)),
        "left_gripper_rms": rms([6]),
        "right_arm_rms": rms(slice(7, 13)),
        "right_gripper_rms": rms([13]),
        "gripper_energy_fraction": gripper_energy / max(total_energy, 1e-12),
        "top_dimension_energy_fraction": top_fraction,
        "top_dimension_index": top_index,
        "warnings": warnings,
    }


def _train_arm(
    *,
    name: str,
    data: OracleData,
    relation: torch.Tensor,
    split: Split,
    steps: int,
    batch_size: int,
    pair_batch_size: int,
    pair_weight: float,
    hidden_dim: int,
    learning_rate: float,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    torch.manual_seed(seed)
    context = data.base_context.float()
    target_residual = (data.action_target - data.base_action).float()
    train_primary_np = (
        _primary_indices(data, split.train)
        if data.scientific_canonical
        else split.train
    )
    validation_primary_np = (
        _primary_indices(data, split.validation)
        if data.scientific_canonical
        else split.validation
    )
    test_primary_np = (
        _primary_indices(data, split.test)
        if data.scientific_canonical
        else split.test
    )
    if min(
        len(train_primary_np), len(validation_primary_np), len(test_primary_np)
    ) == 0:
        raise ValueError("primary estimand selection produced an empty split")
    context_mean = context[train_primary_np].mean(dim=0)
    context_std = context[train_primary_np].std(
        dim=0, unbiased=False
    ).clamp_min(1e-4)
    action_scale = target_residual[train_primary_np].std(
        dim=0, unbiased=False
    ).clamp_min(1e-4)
    normalized_context = (context - context_mean) / context_std
    normalized_target = target_residual / action_scale
    model = ConditionalRelationResidual(
        context_dim=context.shape[1],
        relation_dim=relation.shape[1],
        action_dim=target_residual.shape[1],
        hidden_dim=hidden_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)


    factual_generator = torch.Generator(device="cpu").manual_seed(seed + 17)
    pair_generator = torch.Generator(device="cpu").manual_seed(seed + 29)
    train_indices = torch.from_numpy(train_primary_np)
    train_pairs_np = (
        _controlled_pair_indices(data, split.train)[0]
        if data.scientific_canonical
        else _pair_indices(data.pair_id, data.pair_member, split.train)
    )
    train_pairs = torch.from_numpy(train_pairs_np)
    validation_pairs_np = (
        _controlled_pair_indices(data, split.validation)[0]
        if data.scientific_canonical
        else _pair_indices(data.pair_id, data.pair_member, split.validation)
    )
    validation_pairs = torch.from_numpy(validation_pairs_np)
    best_validation = float("inf")
    best_validation_factual = float("inf")
    best_validation_response = float("nan")
    best_state: dict[str, torch.Tensor] | None = None
    model.train()
    for step in range(steps):
        sampled = train_indices[
            torch.randint(
                len(train_indices),
                (min(batch_size, len(train_indices)),),
                generator=factual_generator,
            )
        ]
        prediction = model(
            normalized_context[sampled].to(device), relation[sampled].to(device)
        )
        loss = F.mse_loss(prediction, normalized_target[sampled].to(device))
        if pair_weight > 0.0 and len(train_pairs) > 0:
            pair_rows = train_pairs[
                torch.randint(
                    len(train_pairs),
                    (min(pair_batch_size, len(train_pairs)),),
                    generator=pair_generator,
                )
            ]
            base_rows = pair_rows[:, 0]
            intervention_rows = pair_rows[:, 1]
            target_response = (
                normalized_target[intervention_rows]
                - normalized_target[base_rows]
            ).to(device)
            flat_pair_rows = pair_rows.reshape(-1)
            local_pair_rows = torch.arange(
                flat_pair_rows.numel(), device=device, dtype=torch.long
            ).reshape(-1, 2)
            _, response_in_base_context, response_in_intervention_context = (
                symmetric_fixed_context_response(
                    model,
                    normalized_context[flat_pair_rows].to(device),
                    relation[flat_pair_rows].to(device),
                    local_pair_rows,
                )
            )
            response_loss = 0.5 * (
                F.mse_loss(response_in_base_context, target_response)
                + F.mse_loss(response_in_intervention_context, target_response)
            )
            loss = loss + pair_weight * response_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if step == steps - 1 or (step + 1) % max(1, steps // 20) == 0:
            model.eval()
            with torch.no_grad():
                validation_prediction = model(
                    normalized_context[validation_primary_np].to(device),
                    relation[validation_primary_np].to(device),
                )
                validation_factual_loss = F.mse_loss(
                    validation_prediction,
                    normalized_target[validation_primary_np].to(device),
                ).item()
                validation_response_loss = 0.0
                if pair_weight > 0.0 and len(validation_pairs) > 0:
                    validation_flat = validation_pairs.reshape(-1)
                    validation_local = torch.arange(
                        validation_flat.numel(), device=device, dtype=torch.long
                    ).reshape(-1, 2)
                    _, response_base, response_changed = (
                        symmetric_fixed_context_response(
                            model,
                            normalized_context[validation_flat].to(device),
                            relation[validation_flat].to(device),
                            validation_local,
                        )
                    )
                    validation_target_response = (
                        normalized_target[validation_pairs[:, 1]]
                        - normalized_target[validation_pairs[:, 0]]
                    ).to(device)
                    validation_response_loss = 0.5 * (
                        F.mse_loss(response_base, validation_target_response)
                        + F.mse_loss(response_changed, validation_target_response)
                    ).item()
                validation_objective = (
                    validation_factual_loss
                    + pair_weight * validation_response_loss
                )
            if validation_objective < best_validation:
                best_validation = validation_objective
                best_validation_factual = validation_factual_loss
                best_validation_response = validation_response_loss
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
            model.train()
    if best_state is None:
        raise RuntimeError(f"{name} did not produce a finite validation state.")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        normalized_prediction = model(
            normalized_context.to(device), relation.to(device)
        ).cpu()
        predicted_residual = normalized_prediction * action_scale
        null_residual = model(
            normalized_context[: min(32, data.n)].to(device),
            torch.zeros_like(relation[: min(32, data.n)]).to(device),
        ).cpu()
    exact_null_fallback = bool(torch.equal(null_residual, torch.zeros_like(null_residual)))
    test = torch.from_numpy(test_primary_np)
    off_error = ((data.base_action[test] - data.action_target[test]) ** 2).mean(dim=-1)
    on_action = data.base_action[test] + predicted_residual[test]
    on_error = ((on_action - data.action_target[test]) ** 2).mean(dim=-1)
    advantage = off_error - on_error
    bootstrap_groups = data.base_group_id[test_primary_np]
    ci_low, ci_high = _bootstrap_mean_ci(
        advantage.numpy(), bootstrap_groups, seed=seed + 101
    )
    advantage_by_group = _cluster_mean_map(
        advantage.numpy(), bootstrap_groups
    )
    off_by_group = _cluster_mean_map(off_error.numpy(), bootstrap_groups)
    on_by_group = _cluster_mean_map(on_error.numpy(), bootstrap_groups)
    relative_reduction_by_group = {
        group: advantage_value / max(off_by_group[group], 1e-8)
        for group, advantage_value in advantage_by_group.items()
        if group in off_by_group
    }

    shuffled_local, shuffle_valid_np = _matched_shuffle(
        data, test_primary_np, seed=seed + 211
    )
    shuffle_valid = torch.from_numpy(shuffle_valid_np)
    wrong_geometry_gap: torch.Tensor | None = None
    wrong_action_gap: torch.Tensor | None = None
    if bool(shuffle_valid.any()):
        factual_global = test[shuffle_valid]
        wrong_relation_global = test[torch.from_numpy(shuffled_local[shuffle_valid_np])]
        with torch.no_grad():
            wrong_residual = model(
                normalized_context[factual_global].to(device),
                relation[wrong_relation_global].to(device),
            ).cpu() * action_scale
        wrong_action = data.base_action[factual_global] + wrong_residual
        wrong_error = (
            (wrong_action - data.action_target[factual_global]) ** 2
        ).mean(dim=-1)
        correct_subset_error = on_error[shuffle_valid]
        wrong_geometry_gap = wrong_error - correct_subset_error
        wrong_target = data.action_target[wrong_relation_global]
        wrong_target_error = ((on_action[shuffle_valid] - wrong_target) ** 2).mean(
            dim=-1
        )
        wrong_action_gap = wrong_target_error - correct_subset_error

    def pair_response(
        pairs_np: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(pairs_np) == 0:
            empty = target_residual.new_zeros((0, target_residual.shape[1]))
            return empty, empty.clone(), empty.clone(), empty.clone()
        pair_rows = torch.from_numpy(pairs_np)
        flat = pair_rows.reshape(-1)
        local = torch.arange(
            flat.numel(), device=device, dtype=torch.long
        ).reshape(-1, 2)
        with torch.no_grad():
            predicted, response_left, response_right = (
                symmetric_fixed_context_response(
                    model,
                    normalized_context[flat].to(device),
                    relation[flat].to(device),
                    local,
                )
            )
        predicted = predicted.cpu() * action_scale
        response_left = response_left.cpu() * action_scale
        response_right = response_right.cpu() * action_scale
        target = target_residual[pair_rows[:, 1]] - target_residual[pair_rows[:, 0]]
        return predicted, target, response_left, response_right

    if data.scientific_canonical:
        controlled_pairs_np, controlled_kinds = _controlled_pair_indices(
            data, split.test
        )
        relation_pairs_np = _primary_relation_pair_indices(data, split.test)
    else:
        relation_pairs_np = _pair_indices(
            data.pair_id, data.pair_member, split.test
        )
        relation_kinds_all = data.intervention_kind[relation_pairs_np[:, 1]]
        physical = np.isin(relation_kinds_all, sorted(PHYSICAL_INTERVENTIONS))
        controlled_pairs_np = relation_pairs_np[physical]
        controlled_kinds = relation_kinds_all[physical]

    (
        controlled_predicted,
        controlled_target,
        controlled_left_context,
        controlled_right_context,
    ) = pair_response(controlled_pairs_np)
    controlled_groups = (
        data.base_group_id[controlled_pairs_np[:, 1]]
        if len(controlled_pairs_np)
        else np.asarray([], dtype="U1")
    )
    response_context_symmetry_mse = (
        float(F.mse_loss(controlled_left_context, controlled_right_context))
        if len(controlled_pairs_np)
        else float("nan")
    )
    controlled_response_pooled_diagnostic = _response_summary(
        controlled_predicted,
        controlled_target,
        controlled_groups,
        seed=seed + 307,
    )
    controlled_by_kind: dict[str, dict[str, Any]] = {}
    controlled_diagnostics_by_kind: dict[str, dict[str, Any]] = {}
    for kind_index, kind in enumerate(sorted(PHYSICAL_INTERVENTIONS)):
        selected_np = controlled_kinds == kind
        selected = torch.from_numpy(selected_np)
        controlled_by_kind[kind] = _response_summary(
            controlled_predicted[selected],
            controlled_target[selected],
            controlled_groups[selected_np],
            seed=seed + 401 + kind_index,
        )
        controlled_diagnostics_by_kind[kind] = _controlled_action_diagnostics(
            controlled_target[selected]
        )

    (
        relation_predicted,
        relation_target,
        _,
        _,
    ) = pair_response(relation_pairs_np)
    relation_kinds = (
        data.intervention_kind[relation_pairs_np[:, 1]]
        if len(relation_pairs_np)
        else np.asarray([], dtype="U1")
    )
    relation_groups = (
        data.base_group_id[relation_pairs_np[:, 1]]
        if len(relation_pairs_np)
        else np.asarray([], dtype="U1")
    )
    relation_response_by_kind: dict[str, dict[str, Any]] = {}
    for kind_index, kind in enumerate(sorted(PAIRED_INTERVENTIONS)):
        selected_np = relation_kinds == kind
        selected = torch.from_numpy(selected_np)
        relation_response_by_kind[kind] = _response_summary(
            relation_predicted[selected],
            relation_target[selected],
            relation_groups[selected_np],
            seed=seed + 501 + kind_index,
        )
    sham_response = relation_response_by_kind[SHAM_INTERVENTION]


    response = controlled_by_kind["m_shift"]
    scalar_noise_floor_difference = {
        kind: (
            relation_response_by_kind[kind]["target_rms"]
            - (sham_response["target_rms"] or 0.0)
            if relation_response_by_kind[kind]["target_rms"] is not None
            else None
        )
        for kind in sorted(PHYSICAL_INTERVENTIONS)
    }
    m_selected_np = controlled_kinds == "m_shift"
    m_selected = torch.from_numpy(m_selected_np)
    m_predicted = controlled_predicted[m_selected]
    m_target = controlled_target[m_selected]
    m_groups = controlled_groups[m_selected_np]
    if len(m_predicted):
        pred_norm = torch.linalg.vector_norm(m_predicted, dim=-1)
        target_norm = torch.linalg.vector_norm(m_target, dim=-1)
        cosine_valid = target_norm > 1e-8
        controlled_cosine = torch.full_like(target_norm, torch.nan)
        controlled_cosine[cosine_valid] = (
            (
                m_predicted[cosine_valid]
                * m_target[cosine_valid]
            ).sum(-1)
            / pred_norm[cosine_valid].clamp_min(1e-8)
            / target_norm[cosine_valid].clamp_min(1e-8)
        )
        response_cosine_by_group = _cluster_mean_map(
            controlled_cosine.numpy(), m_groups
        )
    else:
        response_cosine_by_group = {}

    total_response_metrics_by_kind: dict[str, dict[str, float | None]] = {}
    for kind in sorted(PHYSICAL_INTERVENTIONS):
        selected_np = relation_kinds == kind
        selected = torch.from_numpy(selected_np)
        if bool(selected.any()):
            pair_rows = torch.from_numpy(relation_pairs_np)[selected]
            expert_total_response = (
                data.action_target[pair_rows[:, 1]]
                - data.action_target[pair_rows[:, 0]]
            )
            base_total_response = (
                data.base_action[pair_rows[:, 1]]
                - data.base_action[pair_rows[:, 0]]
            )
            all_adapted_action = data.base_action + predicted_residual
            adapted_total_response = (
                all_adapted_action[pair_rows[:, 1]]
                - all_adapted_action[pair_rows[:, 0]]
            )
            total_response_metrics_by_kind[kind] = {
                "base_mse_to_expert": float(
                    F.mse_loss(base_total_response, expert_total_response)
                ),
                "adapted_mse_to_expert": float(
                    F.mse_loss(adapted_total_response, expert_total_response)
                ),
                "expert_rms": float(
                    torch.sqrt(expert_total_response.square().mean())
                ),
            }
        else:
            total_response_metrics_by_kind[kind] = {
                "base_mse_to_expert": None,
                "adapted_mse_to_expert": None,
                "expert_rms": None,
            }

    mean_advantage = (
        float(np.mean(list(advantage_by_group.values())))
        if advantage_by_group
        else float("nan")
    )
    positive_coverage = (
        float(np.mean([value > 0 for value in advantage_by_group.values()]))
        if advantage_by_group
        else 0.0
    )
    mean_off = float(np.mean(list(off_by_group.values()))) if off_by_group else float("nan")
    mean_on = float(np.mean(list(on_by_group.values()))) if on_by_group else float("nan")
    relative_error_reduction = mean_advantage / max(mean_off, 1e-8)
    wrong_geometry_mean = (
        float(wrong_geometry_gap.mean())
        if wrong_geometry_gap is not None
        else float("nan")
    )
    wrong_geometry_coverage = (
        float((wrong_geometry_gap > 0).float().mean())
        if wrong_geometry_gap is not None
        else 0.0
    )
    wrong_action_mean = (
        float(wrong_action_gap.mean())
        if wrong_action_gap is not None
        else float("nan")
    )
    wrong_action_coverage = (
        float((wrong_action_gap > 0).float().mean())
        if wrong_action_gap is not None
        else 0.0
    )
    m_shift = controlled_by_kind["m_shift"]
    g_shift = controlled_by_kind["g_shift"]
    response_ci_low = response["cosine_bootstrap_95ci"][0]
    checks = {
        "exact_null_fallback": exact_null_fallback,
        "relative_action_error_reduction": relative_error_reduction >= 0.02,
        "action_advantage_cluster_ci": math.isfinite(ci_low) and ci_low > 0.0,
        "positive_coverage": positive_coverage >= 0.60,
        "wrong_geometry_gap": wrong_geometry_mean > 0.0,
        "wrong_geometry_coverage": wrong_geometry_coverage >= 0.80,
        "strict_shuffle_coverage": float(shuffle_valid.float().mean()) >= 0.80,
        "m_shift_seed_count": response["independent_seed_count"] >= 20,
        "m_shift_controlled_response_cosine": (
            response["cosine_mean"] >= 0.50
            if response["cosine_mean"] is not None
            else False
        ),
        "m_shift_controlled_response_cosine_cluster_ci": (
            response_ci_low is not None and response_ci_low > 0.0
        ),
        "m_shift_controlled_response_cosine_coverage": (
            response["cosine_coverage"] >= 0.80
        ),
        "m_shift_controlled_response_element_r2": (
            response["element_r2"] >= 0.20
            if response["element_r2"] is not None
            else False
        ),
        "m_shift_minimum_direction_check": (
            m_shift["independent_seed_count"] >= 20
            and m_shift["cosine_mean"] is not None
            and m_shift["cosine_mean"] >= 0.20
        ),
    }
    report = {
        "name": name,
        "status": "GO" if all(checks.values()) else "NO_GO",
        "train_steps": steps,
        "pair_loss_weight": pair_weight,
        "best_validation_composite": best_validation,
        "best_validation_factual_normalized_mse": best_validation_factual,
        "best_validation_response_normalized_mse": _finite_float(
            best_validation_response
        ),
        "test_sample_count": len(test_primary_np),
        "raw_test_partition_sample_count": len(split.test),
        "excluded_nonprimary_test_sample_count": (
            len(split.test) - len(test_primary_np)
        ),
        "metrics": {
            "action_advantage_mean": mean_advantage,
            "action_advantage_bootstrap_95ci": [ci_low, ci_high],
            "action_advantage_bootstrap_unit": "shared_base_task_episode",
            "action_advantage_by_shared_base": advantage_by_group,
            "relative_action_error_reduction_by_shared_base": (
                relative_reduction_by_group
            ),
            "relative_action_error_reduction": relative_error_reduction,
            "positive_coverage": positive_coverage,
            "off_mse": mean_off,
            "on_mse": mean_on,
            "wrong_geometry_gap_mean": _finite_float(wrong_geometry_mean),
            "wrong_geometry_coverage": wrong_geometry_coverage,
            "wrong_action_gap_mean": _finite_float(wrong_action_mean),
            "wrong_action_coverage": wrong_action_coverage,
            "shuffle_coverage": float(shuffle_valid.float().mean()),
            "response": response,
            "m_causal_gate_controlled_response": response,
            "controlled_response_by_physical_intervention": controlled_by_kind,
            "controlled_response_pooled_diagnostic_only": (
                controlled_response_pooled_diagnostic
            ),
            "controlled_action_diagnostics_by_intervention": (
                controlled_diagnostics_by_kind
            ),
            "relation_response_vs_base_by_intervention": (
                relation_response_by_kind
            ),
            "g_frame0_negative_control": {
                "role": "observability_expected_near_zero_negative_control",
                "controlled_response": g_shift,
                "is_hard_gate": False,
                "interpretation": (
                    "A weak or near-zero frame0 G response does not fail GeoBind; "
                    "final G utility requires a policy G-ablation rollout."
                ),
            },
            "sham_replan_noise_floor": {
                "relation_response_vs_base": sham_response,
                "is_hard_gate": False,
            },
            "relation_target_rms_minus_sham_noise_floor_by_intervention": (
                scalar_noise_floor_difference
            ),
            "response_cosine_by_shared_base": response_cosine_by_group,
            "total_action_pair_response_by_intervention": (
                total_response_metrics_by_kind
            ),
            "response_mode": (
                "controlled_vector_residual_y_physical_minus_y_sham; "
                "y=expert_action_minus_frozen_base_action"
            ),
            "relation_response_mode": (
                "separate_vector_response_y_intervention_minus_y_base"
            ),
            "response_context_symmetry_mse": _finite_float(
                response_context_symmetry_mse
            ),
        },
        "checks": checks,
    }
    state = {
        "model": best_state,
        "context_mean": context_mean,
        "context_std": context_std,
        "action_scale": action_scale,
    }
    return report, state


def run_gate(args: argparse.Namespace) -> dict[str, Any]:
    scientific = not args.allow_noncanonical_provenance
    if scientific:
        if args.split_mode != "task":
            raise ValueError(
                "scientific evidence requires task-held-out evaluation; "
                "episode split is development-only."
            )
        if getattr(args, "test_task", None) is None or getattr(
            args, "validation_task", None
        ) is None:
            raise ValueError(
                "scientific mode requires explicit --test-task and "
                "--validation-task; run all four held-out folds for a paper claim."
            )
        if not args.contract_only and args.pair_weight <= 0.0:
            raise ValueError("scientific A2 requires --pair-weight > 0.")
    data = load_oracle_archive(args.archive, scientific=scientific)
    split = make_split(
        data,
        mode=args.split_mode,
        seed=args.seed,
        test_task=getattr(args, "test_task", None),
        validation_task=getattr(args, "validation_task", None),
    )
    effective_primary = _effective_primary_mask(data)
    primary_changed = effective_primary & (data.pair_member == 1)
    primary_group_count_by_task = {
        task: len(
            set(
                data.base_group_id[
                    primary_changed & (data.task_id == task)
                ].tolist()
            )
        )
        for task in sorted(set(data.task_id.tolist()))
    }
    primary_pair_count_by_intervention = {
        kind: len(
            set(
                data.pair_id[
                    primary_changed & (data.intervention_kind == kind)
                ].tolist()
            )
        )
        for kind in sorted(PAIRED_INTERVENTIONS)
    }
    contract = {
        "schema_version": ORACLE_SCHEMA_VERSION,
        "status": "PASS",
        "archive": str(args.archive.resolve()),
        "provenance": data.provenance,
        "scientific_canonical": data.scientific_canonical,
        "collection_manifest_sha256": data.collection_manifest_sha256,
        "sample_count": data.n,
        "effective_primary_sample_count": int(effective_primary.sum()),
        "auxiliary_sample_count": int(
            (data.estimand == AUXILIARY_ESTIMAND).sum()
        ),
        "cross_event_sample_count": int(data.action_chunk_crosses_event.sum()),
        "stress_only_pair_count": len(
            {
                int(value)
                for value, kind in zip(
                    data.pair_id, data.intervention_kind, strict=True
                )
                if value >= 0 and kind in STRESS_INTERVENTIONS
            }
        ),
        "task_count": len(set(data.task_id.tolist())),
        "physical_pair_count": len(
            {
                int(value)
                for value, kind in zip(
                    data.pair_id, data.intervention_kind, strict=True
                )
                if value >= 0 and kind in PHYSICAL_INTERVENTIONS
            }
        ),
        "sham_pair_count": len(
            {
                int(value)
                for value, kind in zip(
                    data.pair_id, data.intervention_kind, strict=True
                )
                if value >= 0 and kind == SHAM_INTERVENTION
            }
        ),
        "primary_pair_count_by_intervention": (
            primary_pair_count_by_intervention
        ),
        "independent_seed_count_by_task": primary_group_count_by_task,
        "paired_interventions": sorted(PAIRED_INTERVENTIONS),
        "stress_interventions": sorted(STRESS_INTERVENTIONS),
        "primary_estimand": PRIMARY_ESTIMAND,
        "primary_anchor_stage": PRIMARY_ANCHOR_STAGE,
        "primary_action_chunk_policy": "known_non_crossing_event_only",
        "m_shift_role": "frame0_causal_hard_gate",
        "g_shift_role": (
            "frame0_observability_expected_near_zero_negative_control"
        ),
        "g_shift_is_hard_gate": False,
        "final_g_value_evidence": "policy_g_ablation_rollout",
        "auxiliary_policy": "diagnostic_or_imitation_only_never_primary_gate",
        "a0_source": "same_eef_manipuland_goal_nodes_absolute_xyz",
        "action_dim": int(data.base_action.shape[1]),
        "context_dim": int(data.base_context.shape[1]),
        "raw_relation_dim": int(data.raw_features.shape[1]),
        "typed_relation_dim": int(data.relation_features.shape[1]),
        "future_available": data.future_features is not None,
        "future_horizon_steps": data.future_horizon_steps,
        "future_dt_seconds": data.future_dt_seconds,
        "split": split.description,
        "split_sizes": {
            "train": len(split.train),
            "validation": len(split.validation),
            "test": len(split.test),
        },
        "primary_split_sizes": {
            "train": len(_primary_indices(data, split.train)),
            "validation": len(_primary_indices(data, split.validation)),
            "test": len(_primary_indices(data, split.test)),
        },
    }
    if args.contract_only:
        return {"contract": contract, "decision": "CONTRACT_ONLY", "arms": {}}
    device = torch.device(args.device)
    arms: dict[str, Any] = {}
    states: dict[str, dict[str, torch.Tensor]] = {}
    specifications = [
        ("A0_same_node_absolute_xyz", data.raw_features, 0.0),
        (
            "A1_meta_only",
            keep_relation_metadata_only(data.relation_features),
            0.0,
        ),
        ("A1_typed_current_relation", data.relation_features, 0.0),
        ("A2_interventional_relation", data.relation_features, args.pair_weight),
    ]
    if data.future_features is not None:
        specifications.append(
            (
                "A3_oracle_future_relation",
                torch.cat(
                    [data.relation_features, data.future_features], dim=-1
                ),
                args.pair_weight,
            )
        )
    for name, relation, pair_weight in specifications:
        report, state = _train_arm(
            name=name,
            data=data,
            relation=relation,
            split=split,
            steps=args.steps,
            batch_size=args.batch_size,
            pair_batch_size=args.pair_batch_size,
            pair_weight=pair_weight,
            hidden_dim=args.hidden_dim,
            learning_rate=args.learning_rate,


            seed=args.seed,
            device=device,
        )
        arms[name] = report
        states[name] = state
    a0 = arms["A0_same_node_absolute_xyz"]["metrics"]
    meta = arms["A1_meta_only"]["metrics"]
    a1 = arms["A1_typed_current_relation"]["metrics"]
    a2 = arms["A2_interventional_relation"]["metrics"]
    a1_response = a1["response"]
    meta_response = meta["response"]
    a2_response = a2["response"]
    a1_cosine = a1_response["cosine_mean"]
    a2_cosine = a2_response["cosine_mean"]
    meta_cosine = meta_response["cosine_mean"]
    a2_a0_advantage = _paired_cluster_difference_ci(
        a2["relative_action_error_reduction_by_shared_base"],
        a0["relative_action_error_reduction_by_shared_base"],
        seed=args.seed + 701,
    )
    a2_a1_advantage = _paired_cluster_difference_ci(
        a2["relative_action_error_reduction_by_shared_base"],
        a1["relative_action_error_reduction_by_shared_base"],
        seed=args.seed + 703,
    )
    a2_meta_advantage = _paired_cluster_difference_ci(
        a2["relative_action_error_reduction_by_shared_base"],
        meta["relative_action_error_reduction_by_shared_base"],
        seed=args.seed + 705,
    )
    a2_a1_response = _paired_cluster_difference_ci(
        a2["response_cosine_by_shared_base"],
        a1["response_cosine_by_shared_base"],
        seed=args.seed + 707,
    )
    a2_meta_response = _paired_cluster_difference_ci(
        a2["response_cosine_by_shared_base"],
        meta["response_cosine_by_shared_base"],
        seed=args.seed + 709,
    )

    def _difference_payload(value: tuple[float, float, float, int]) -> dict[str, Any]:
        mean, low, high, count = value
        return {
            "mean": _finite_float(mean),
            "cluster_bootstrap_95ci": [
                _finite_float(low),
                _finite_float(high),
            ],
            "shared_cluster_count": count,
        }

    comparison = {
        "A2_minus_A0_action_advantage": (
            a2["action_advantage_mean"] - a0["action_advantage_mean"]
        ),
        "A2_advantage_ci_lower_positive": (
            a2["action_advantage_bootstrap_95ci"][0] > 0
        ),
        "A2_GO_and_A0_NO_GO": (
            arms["A2_interventional_relation"]["status"] == "GO"
            and arms["A0_same_node_absolute_xyz"]["status"] != "GO"
        ),
        "A2_minus_A1_action_advantage": (
            a2["action_advantage_mean"] - a1["action_advantage_mean"]
        ),
        "A2_minus_A1_response_cosine": (
            a2_cosine - a1_cosine
            if a2_cosine is not None and a1_cosine is not None
            else None
        ),
        "A2_minus_meta_response_cosine": (
            a2_cosine - meta_cosine
            if a2_cosine is not None and meta_cosine is not None
            else None
        ),
        "A2_minus_A0_relative_error_reduction_paired": _difference_payload(
            a2_a0_advantage
        ),
        "A2_minus_A1_relative_error_reduction_paired": _difference_payload(
            a2_a1_advantage
        ),
        "A2_minus_meta_relative_error_reduction_paired": _difference_payload(
            a2_meta_advantage
        ),
        "A2_minus_A1_response_cosine_paired": _difference_payload(
            a2_a1_response
        ),
        "A2_minus_meta_response_cosine_paired": _difference_payload(
            a2_meta_response
        ),
    }
    representation_go = bool(
        a2_a0_advantage[0] >= 0.02
        and a2_a0_advantage[1] > 0.0
        and a2_meta_advantage[1] > 0.0
        and a2_meta_response[0] >= 0.05
        and a2_meta_response[1] > 0.0
    )
    interventional_go = bool(
        args.pair_weight > 0.0
        and arms["A2_interventional_relation"]["status"] == "GO"
        and a2_a1_advantage[0] >= 0.01
        and a2_a1_advantage[1] > 0.0
        and a2_a1_response[0] >= 0.05
        and a2_a1_response[1] > 0.0
    )
    if representation_go and interventional_go:
        decision = "GO_ORACLE_SIGNAL_ONE_FOLD"
    elif representation_go:
        decision = "RELATION_REPRESENTATION_ONLY_PAIR_LOSS_NO_ADDED_VALUE"
    else:
        decision = "NO_GO_ORACLE_SIGNAL"
    comparison["representation_go"] = representation_go
    comparison["interventional_supervision_go"] = interventional_go
    if "A3_oracle_future_relation" in arms:
        comparison["A3_minus_A2_action_advantage"] = (
            arms["A3_oracle_future_relation"]["metrics"][
                "action_advantage_mean"
            ]
            - a2["action_advantage_mean"]
        )
    if args.weights_dir is not None:
        args.weights_dir.mkdir(parents=True, exist_ok=True)
        for name, state in states.items():
            torch.save(state, args.weights_dir / f"{name}.pt")
    return {
        "contract": contract,
        "decision": decision,
        "comparison": comparison,
        "arms": arms,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--contract-only", action="store_true")
    parser.add_argument(
        "--allow-noncanonical-provenance",
        action="store_true",
        help="Development/tests only; output is not a scientific gate.",
    )
    parser.add_argument("--split-mode", choices=("task", "episode"), default="task")
    parser.add_argument(
        "--test-task",
        help="Explicit held-out task; requires --validation-task and task split.",
    )
    parser.add_argument(
        "--validation-task",
        help="Explicit validation task; requires --test-task and task split.",
    )
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--pair-batch-size", type=int, default=64)
    parser.add_argument("--pair-weight", type=float, default=1.0)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.split_mode != "task" and (
        args.test_task is not None or args.validation_task is not None
    ):
        parser.error("--test-task/--validation-task require --split-mode task")
    for name in ("steps", "batch_size", "pair_batch_size", "hidden_dim"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not math.isfinite(args.pair_weight) or args.pair_weight < 0:
        parser.error("--pair-weight must be finite and non-negative")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be positive and finite")
    return args


def main() -> int:
    args = parse_args()
    try:
        report = run_gate(args)
        atomic_json_dump(args.output, report, indent=2)
    except (OSError, ValueError, RuntimeError, TypeError) as error:
        failure = {
            "contract": {"status": "FAIL", "archive": str(args.archive)},
            "decision": "BLOCKED_INVALID_INPUT",
            "error": str(error),
        }
        try:
            atomic_json_dump(args.output, failure, indent=2)
        except OSError:
            pass
        print(json.dumps(failure, indent=2, ensure_ascii=False))
        return 2
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
