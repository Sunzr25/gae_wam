#!/usr/bin/env python3
"""Export a fail-closed GeoBind scientific-v2 oracle archive."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Mapping

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from scripts.data.generate_robotwin2_matched_interventions import (
    ASSIGNMENT_PROVENANCE as CANONICAL_ASSIGNMENT_PROVENANCE,
    PAIR_FORMAT,
    ROLE_SIDECAR_DIRECTORY,
    validate_pair_manifest,
)
from scripts.data.robotwin_role_sidecar import (
    ROLE_SIDECAR_FORMAT,
    ROLE_SIDECAR_VERSION,
)
from scripts.data.produce_geobind_frozen_cache import (
    ACTION_TARGET_SEMANTICS,
    BASE_ACTION_SEMANTICS,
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
    CollectionBinding,
    DEFAULT_PAIR_MANIFEST_NAME,
    CACHE_PROVENANCE,
    CACHE_SCHEMA_VERSION,
    DEVELOPMENT_ANCHOR_STAGE,
    DEVELOPMENT_CACHE_PROVENANCE,
    DEVELOPMENT_ESTIMAND,
    EXPERT_ACTION_OFFSET,
    HIDDEN_CAPTURE,
    IMAGE_DECODE_SEMANTICS,
    INSTRUCTION_PROVENANCE,
    OBSERVATION_HASH_SEMANTICS,
    REQUIRED_ACTION_DIM,
    LEGACY_CACHE_PROVENANCE,
    LEGACY_DEVELOPMENT_CACHE_PROVENANCE,
    _discover_pair_manifests,
    _pair_manifest_records,
    _validate_pair_manifest_name,
    _validate_pair_manifest_relative_path,
    _validate_cache_archive,
    validate_selected_pair_manifest,
    load_collection_binding,
    sha256_file,
)


ORACLE_SCHEMA_VERSION = 3
CANONICAL_PROVENANCE = "robotwin_expert_replanned_v2"
DEVELOPMENT_PROVENANCE = "robotwin_expert_replanned_development_v3"
BASE_ACTION_SOURCE = "frozen_imagewam_checkpoint_inference"
EXPERT_ACTION_SOURCE = "official_play_once_saved_trajectory"
BASE_HIDDEN_POOLING = "mean_valid_action_tokens_v1"
LEGACY_CACHE_REQUIRED = {
    "schema_version",
    "provenance",
    "checkpoint_sha256",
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
    "cache_key",
    "task_id",
    "episode_id",
    "branch_id",
    "frame_index",
    "trajectory_sha256",
    "observation_sha256",
    "task_context_hash",
    "source_hdf5_sha256",
    "source_trajectory_file_sha256",
    "source_branch_manifest_sha256",
    "source_role_sidecar_sha256",
    "action_chunk_complete",
    "base_hidden",
    "base_action",
    "action_target",
}
CACHE_REQUIRED = LEGACY_CACHE_REQUIRED | {
    "scientific_canonical",
    "collection_manifest_bound",
    "collection_manifest_name",
    "collection_manifest_sha256",
    "collection_manifest_format",
    "collection_scientific_ready",
    "collection_pair_manifest_selection_sha256",
    "base_group_id",
    "role_schema_hash",
    "source_role_sidecar_manifest_sha256",
    "row_scientific_canonical",
    "alignment_cache_key",
    "sample_pair_uid",
    "pair_member",
    "alignment_base_group_id",
    "pair_intervention_kind",
    "member_intervention_kind",
    "estimand",
    "primary_eligible",
    "anchor_stage",
    "action_chunk_crosses_event",
    "action_chunk_crosses_event_known",
}
ROLE_ARRAYS = (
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
    "phase",
    "phase_index",
    "event_index",
    "phase_progress",
    "progress_bin",
)
ROLE_V2_ACTION_ARRAYS = (
    "raw_move_index",
    "action_chunk_event_index",
    "action_chunk_complete",
    "action_chunk_crosses_event",
    "action_chunk_event_transition_count",
)


def _scalar(array: np.ndarray, name: str) -> Any:
    value = np.asarray(array)
    if value.size != 1:
        raise ValueError(f"{name} must be scalar.")
    return value.reshape(()).item()


def _strings(array: np.ndarray, name: str, n: int | None = None) -> np.ndarray:
    value = np.asarray(array)
    if value.ndim != 1 or (n is not None and value.shape != (n,)):
        raise ValueError(f"{name} must have shape [N].")
    if value.dtype.kind not in {"U", "S"}:
        raise TypeError(f"{name} must be a fixed-width string array.")
    return value.astype(str)


def _sha256_string(value: Any, name: str) -> str:
    result = str(value)
    if len(result) != 64 or any(character not in "0123456789abcdef" for character in result):
        raise ValueError(f"{name} must be a lowercase SHA-256 string.")
    return result


def _verify_source_digest(
    path: Path,
    declared: Any,
    label: str,
    verified: dict[Path, str],
) -> None:
    expected = _sha256_string(declared, label)
    resolved = path.resolve()
    previous = verified.get(resolved)
    if previous is not None:
        if previous != expected:
            raise ValueError(
                f"{resolved} has conflicting cached source digests: "
                f"{previous} vs {expected}"
            )
        return
    computed = sha256_file(resolved)
    if computed != expected:
        raise ValueError(
            f"{label} disagrees with current source file {resolved}: "
            f"cache={expected}, computed={computed}"
        )
    verified[resolved] = computed


def _assert_verified_sources_unchanged(verified: Mapping[Path, str]) -> None:
    for path, expected in verified.items():
        computed = sha256_file(path)
        if computed != expected:
            raise RuntimeError(
                f"source file changed during archive export: {path}; "
                f"before={expected}, after={computed}"
            )


def frozen_cache_key(task_id: str, episode_id: int, branch_id: str, frame_index: int) -> str:
    return f"{task_id}:{int(episode_id)}:{branch_id}:{int(frame_index)}"


@dataclass(frozen=True)
class FrozenCache:
    row_by_key: dict[str, int]
    arrays: dict[str, np.ndarray]
    checkpoint_sha256: str
    action_normalization_sha256: str
    pair_manifest_name: str
    pair_manifest_selection_sha256: str
    selected_pair_manifests: tuple[dict[str, str], ...]
    schema_version: int
    scientific_canonical: bool
    alignment_contracts: frozenset[tuple[Any, ...]]
    collection_manifest_bound: bool
    collection_manifest_sha256: str | None


def load_frozen_cache(
    path: Path, *, allow_development_legacy: bool = False
) -> FrozenCache:
    if not path.is_file():
        raise FileNotFoundError(f"frozen cache does not exist: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if "schema_version" not in archive.files:
            raise ValueError("frozen cache missing schema_version")
        schema_version = int(_scalar(archive["schema_version"], "schema_version"))
        if schema_version == CACHE_SCHEMA_VERSION:
            required = CACHE_REQUIRED
        elif schema_version == 1 and allow_development_legacy:
            required = LEGACY_CACHE_REQUIRED
        elif schema_version == 1:
            raise ValueError(
                "legacy frozen cache schema_version=1 is development-only; "
                "enable the explicit development legacy flag"
            )
        else:
            raise ValueError(f"unsupported frozen cache schema_version={schema_version}")
        missing = sorted(required - set(archive.files))
        if missing:
            raise ValueError(f"frozen cache missing fields: {missing}")
        provenance = str(_scalar(archive["provenance"], "provenance"))
        if schema_version == CACHE_SCHEMA_VERSION:
            scientific_canonical = bool(
                _scalar(archive["scientific_canonical"], "scientific_canonical")
            )
            collection_manifest_bound = bool(
                _scalar(
                    archive["collection_manifest_bound"],
                    "collection_manifest_bound",
                )
            )
            collection_manifest_sha256 = (
                _sha256_string(
                    _scalar(
                        archive["collection_manifest_sha256"],
                        "collection_manifest_sha256",
                    ),
                    "collection_manifest_sha256",
                )
                if collection_manifest_bound
                else None
            )
            expected_cache_provenance = (
                CACHE_PROVENANCE
                if scientific_canonical
                else DEVELOPMENT_CACHE_PROVENANCE
            )
        else:
            scientific_canonical = False
            collection_manifest_bound = False
            collection_manifest_sha256 = None
            expected_cache_provenance = provenance
            if provenance not in {
                LEGACY_CACHE_PROVENANCE,
                LEGACY_DEVELOPMENT_CACHE_PROVENANCE,
            }:
                raise ValueError(
                    f"unsupported legacy cache provenance={provenance!r}"
                )
        scalar_contract = {
            "provenance": expected_cache_provenance,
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
        }
        for name, expected in scalar_contract.items():
            actual = str(_scalar(archive[name], name))
            if actual != expected:
                raise ValueError(f"{name}={actual!r}, expected {expected!r}.")
        checkpoint_sha256 = _sha256_string(
            _scalar(archive["checkpoint_sha256"], "checkpoint_sha256"),
            "checkpoint_sha256",
        )
        action_normalization_sha256 = _sha256_string(
            _scalar(
                archive["action_normalization_sha256"],
                "action_normalization_sha256",
            ),
            "action_normalization_sha256",
        )
        if checkpoint_sha256 != CANONICAL_CHECKPOINT_SHA256:
            raise ValueError("checkpoint_sha256 is not the pinned RoboTwin release.")
        if action_normalization_sha256 != CANONICAL_DATASET_STATS_SHA256:
            raise ValueError(
                "action_normalization_sha256 is not the pinned RoboTwin release."
            )
        for name in (
            "release_config_sha256",
            "flux2_model_sha256",
            "ae_model_sha256",
            "flux2_source_sha256",
            "qwen3_model_sha256",
            "instruction_manifest_sha256",
            "inference_config_sha256",
        ):
            value = _sha256_string(_scalar(archive[name], name), name)
            if name == "release_config_sha256" and value != CANONICAL_RELEASE_CONFIG_SHA256:
                raise ValueError(
                    "release_config_sha256 is not the pinned RoboTwin release."
                )
        for name, expected in (
            ("action_horizon", CANONICAL_ACTION_HORIZON),
            ("expert_action_offset", EXPERT_ACTION_OFFSET),
            ("action_dim", REQUIRED_ACTION_DIM),
            ("qwen_context_len", CANONICAL_QWEN_CONTEXT_LEN),
        ):
            actual = int(_scalar(archive[name], name))
            if actual != expected:
                raise ValueError(f"{name}={actual}, expected {expected}.")
        pair_manifest_name = _validate_pair_manifest_name(
            _scalar(archive["pair_manifest_name"], "pair_manifest_name")
        )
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
            raise ValueError("selected pair manifest binding must not be empty.")
        selected_pair_manifests = tuple(
            {
                "relative_path": _validate_pair_manifest_relative_path(
                    relative_path, pair_manifest_name
                ),
                "sha256": _sha256_string(
                    manifest_hashes[index],
                    f"selected_pair_manifest_sha256[{index}]",
                ),
            }
            for index, relative_path in enumerate(manifest_paths.tolist())
        )
        if len({row["relative_path"] for row in selected_pair_manifests}) != len(
            selected_pair_manifests
        ):
            raise ValueError("selected pair manifest paths must be unique.")
        if list(selected_pair_manifests) != sorted(
            selected_pair_manifests, key=lambda row: row["relative_path"]
        ):
            raise ValueError("selected pair manifest records must be path sorted.")
        pair_manifest_selection_sha256 = _sha256_string(
            _scalar(
                archive["pair_manifest_selection_sha256"],
                "pair_manifest_selection_sha256",
            ),
            "pair_manifest_selection_sha256",
        )
        expected_selection_sha = _canonical_hash(
            {
                "pair_manifest_name": pair_manifest_name,
                "selected_pair_manifests": list(selected_pair_manifests),
            }
        )
        if pair_manifest_selection_sha256 != expected_selection_sha:
            raise ValueError(
                "pair_manifest_selection_sha256 disagrees with selected records."
            )
        keys = _strings(archive["cache_key"], "cache_key")
        n = len(keys)
        if n == 0 or len(set(keys.tolist())) != n:
            raise ValueError("cache_key must be non-empty and unique.")
        arrays = {name: np.asarray(archive[name]).copy() for name in archive.files}
    if schema_version == CACHE_SCHEMA_VERSION:
        _validate_cache_archive(
            path,
            expected_provenance=(
                CACHE_PROVENANCE
                if scientific_canonical
                else DEVELOPMENT_CACHE_PROVENANCE
            ),
        )
    row_string_names = [
        "task_id",
        "branch_id",
        "trajectory_sha256",
        "observation_sha256",
        "task_context_hash",
        "source_hdf5_sha256",
        "source_trajectory_file_sha256",
        "source_branch_manifest_sha256",
        "source_role_sidecar_sha256",
    ]
    if schema_version == CACHE_SCHEMA_VERSION:
        row_string_names.extend(
            [
                "base_group_id",
                "role_schema_hash",
                "source_role_sidecar_manifest_sha256",
            ]
        )
    for name in row_string_names:
        arrays[name] = _strings(arrays[name], name, n)
    digest_names = [
        "trajectory_sha256",
        "observation_sha256",
        "task_context_hash",
        "source_hdf5_sha256",
        "source_trajectory_file_sha256",
        "source_branch_manifest_sha256",
        "source_role_sidecar_sha256",
    ]
    if schema_version == CACHE_SCHEMA_VERSION:
        digest_names.extend(
            ["role_schema_hash", "source_role_sidecar_manifest_sha256"]
        )
    for name in digest_names:
        for index, value in enumerate(arrays[name]):
            _sha256_string(value, f"{name}[{index}]")
    for name in ("episode_id", "frame_index"):
        value = np.asarray(arrays[name])
        if value.shape != (n,) or not np.issubdtype(value.dtype, np.integer):
            raise ValueError(f"{name} must be integer [N].")
        arrays[name] = value.astype(np.int64)
    complete = np.asarray(arrays["action_chunk_complete"])
    if complete.shape != (n,) or complete.dtype != np.bool_ or not bool(complete.all()):
        raise ValueError("every exported cache row must have a complete action chunk.")
    for name in ("base_hidden", "base_action", "action_target"):
        value = np.asarray(arrays[name])
        if value.shape[0] != n or value.ndim < 2 or not np.issubdtype(value.dtype, np.number):
            raise ValueError(f"{name} must be numeric [N,...].")
        if not bool(np.isfinite(value).all()):
            raise ValueError(f"{name} contains non-finite values.")
        arrays[name] = value.astype(np.float32)
    if arrays["base_hidden"].ndim != 2:
        raise ValueError("base_hidden must be pooled to [N,D].")
    expected_action_shape = (n, CANONICAL_ACTION_HORIZON, REQUIRED_ACTION_DIM)
    if (
        arrays["base_action"].shape != expected_action_shape
        or arrays["action_target"].shape != expected_action_shape
    ):
        raise ValueError(
            "base_action/action_target must have canonical shape "
            f"{expected_action_shape}."
        )
    if float(np.std(arrays["base_hidden"])) <= 1e-10:
        raise ValueError("base_hidden is constant; refuse a likely placeholder cache.")
    for index, key in enumerate(keys):
        expected = frozen_cache_key(
            arrays["task_id"][index],
            int(arrays["episode_id"][index]),
            arrays["branch_id"][index],
            int(arrays["frame_index"][index]),
        )
        if key != expected:
            raise ValueError(f"cache_key[{index}]={key!r}, expected {expected!r}.")
    alignment_contracts: frozenset[tuple[Any, ...]]
    if schema_version == CACHE_SCHEMA_VERSION:
        alignment_contracts = frozenset(
            zip(
                arrays["alignment_cache_key"].astype(str).tolist(),
                arrays["sample_pair_uid"].astype(str).tolist(),
                arrays["pair_member"].astype(int).tolist(),
                arrays["alignment_base_group_id"].astype(str).tolist(),
                arrays["pair_intervention_kind"].astype(str).tolist(),
                arrays["member_intervention_kind"].astype(str).tolist(),
                arrays["estimand"].astype(str).tolist(),
                arrays["primary_eligible"].astype(bool).tolist(),
                arrays["anchor_stage"].astype(str).tolist(),
                arrays["action_chunk_crosses_event"].astype(bool).tolist(),
                arrays["action_chunk_crosses_event_known"].astype(bool).tolist(),
                strict=True,
            )
        )
        if len(alignment_contracts) != len(arrays["alignment_cache_key"]):
            raise ValueError("frozen cache alignment contracts are not unique")
    else:
        arrays["base_group_id"] = np.asarray(
            [
                f"{task}:seed-{int(episode):06d}"
                for task, episode in zip(
                    arrays["task_id"], arrays["episode_id"], strict=True
                )
            ]
        )
        arrays["row_scientific_canonical"] = np.zeros(n, dtype=np.bool_)
        alignment_contracts = frozenset()
    return FrozenCache(
        row_by_key={key: index for index, key in enumerate(keys.tolist())},
        arrays=arrays,
        checkpoint_sha256=checkpoint_sha256,
        action_normalization_sha256=action_normalization_sha256,
        pair_manifest_name=pair_manifest_name,
        pair_manifest_selection_sha256=pair_manifest_selection_sha256,
        selected_pair_manifests=selected_pair_manifests,
        schema_version=schema_version,
        scientific_canonical=scientific_canonical,
        alignment_contracts=alignment_contracts,
        collection_manifest_bound=collection_manifest_bound,
        collection_manifest_sha256=collection_manifest_sha256,
    )


def _canonical_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _stable_int64(value: str) -> int:
    number = int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big")
    return number & ((1 << 63) - 1)


def _axis_direction(member: Mapping[str, Any]) -> tuple[int, float]:
    kind = str(member["intervention_kind"])
    axis = member.get("intervention_axis")
    direction = member.get("intervention_direction")
    if kind in {"base", "sham_replan"}:


        if axis is None and direction is None:
            return -1, 0.0
        try:
            axis_value = int(axis)
            direction_value = float(direction)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"invalid no-intervention axis/direction in {member}"
            ) from error
        if axis_value != -1 or direction_value != 0.0:
            raise ValueError(
                f"{kind} must declare intervention axis/direction as -1/0."
            )
        return axis_value, direction_value
    axis_map = {"x": 0, "y": 1, "z": 2}
    direction_map = {"positive": 1.0, "negative": -1.0, "reflection": -1.0}
    if isinstance(axis, str):
        axis = axis_map.get(axis)
    if isinstance(direction, str):
        direction = direction_map.get(direction)
    try:
        axis_value = int(axis)
        direction_value = float(direction)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid intervention axis/direction in {member}") from error
    if axis_value not in (0, 1, 2) or not math.isfinite(direction_value) or direction_value == 0:
        raise ValueError("physical intervention lacks canonical axis/direction.")
    return axis_value, direction_value


def _role_delta(member: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    output = np.zeros((2, 3), dtype=np.float32)
    valid = np.zeros(2, dtype=np.bool_)
    changes = member.get("role_delta_xyz_actual")
    kind = str(member["intervention_kind"])
    if kind in {"base", "sham_replan"}:
        if changes not in (None, []):
            raise ValueError(f"{kind} must not declare role deltas.")
        return output, valid
    if not isinstance(changes, list) or not changes:
        raise ValueError(f"{kind} must carry measured role deltas.")
    for slot, change in enumerate(changes[:2]):
        if not isinstance(change, Mapping) or "delta_xyz_actual" not in change:
            raise ValueError("role delta change lacks delta_xyz_actual.")
        delta = np.asarray(change["delta_xyz_actual"], dtype=np.float32)
        if delta.shape != (3,) or not bool(np.isfinite(delta).all()):
            raise ValueError("role delta must be finite xyz.")
        output[slot] = delta
        valid[slot] = True
    return output, valid


def _load_role_frames(
    path: Path, *, scientific_v2: bool
) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"role sidecar missing: {path}")
    with np.load(path, allow_pickle=False) as archive:
        required = set(ROLE_ARRAYS)
        if scientific_v2:
            required.update(ROLE_V2_ACTION_ARRAYS)
        missing = sorted(required - set(archive.files))
        if missing:
            raise ValueError(f"role sidecar {path} missing fields: {missing}")
        arrays = {name: np.asarray(archive[name]).copy() for name in required}
    lengths = {len(value) for value in arrays.values()}
    if len(lengths) != 1 or next(iter(lengths)) <= 0:
        raise ValueError(f"role sidecar {path} has inconsistent lengths.")
    return arrays


def _discover_manifests(
    pair_root: Path,
    *,
    pair_manifest_name: str = DEFAULT_PAIR_MANIFEST_NAME,
) -> list[Path]:
    return _discover_pair_manifests(
        pair_root, pair_manifest_name=pair_manifest_name
    )


def export_archive(
    *,
    pair_root: Path,
    pair_manifest_name: str,
    collection_manifest_path: Path | None = None,
    frozen_cache_path: Path,
    output: Path,
    workspace_scale: np.ndarray,
    allow_development_small: bool = False,
    allow_development_legacy: bool = False,
) -> dict[str, Any]:
    scale = np.asarray(workspace_scale, dtype=np.float32)
    if scale.shape != (3,) or not bool(np.isfinite(scale).all()) or bool((scale <= 0).any()):
        raise ValueError("workspace_scale must be three positive finite values.")
    pair_root = Path(pair_root).expanduser().resolve()
    manifest_name = _validate_pair_manifest_name(pair_manifest_name)
    frozen_cache_path = Path(frozen_cache_path).expanduser().resolve()
    frozen_cache_sha256 = sha256_file(frozen_cache_path)
    development_output = bool(
        allow_development_small or allow_development_legacy
    )
    cache = load_frozen_cache(
        frozen_cache_path,
        allow_development_legacy=allow_development_legacy,
    )
    if not development_output and not cache.scientific_canonical:
        raise ValueError(
            "scientific export requires a canonical cache produced from collector v2"
        )
    if sha256_file(frozen_cache_path) != frozen_cache_sha256:
        raise RuntimeError("frozen cache changed while it was being validated")
    if cache.pair_manifest_name != manifest_name:
        raise ValueError(
            "frozen cache pair_manifest_name disagrees with explicit exporter "
            f"selection: {cache.pair_manifest_name!r} != {manifest_name!r}"
        )
    if not development_output and manifest_name != DEFAULT_PAIR_MANIFEST_NAME:
        raise ValueError(
            "scientific export requires canonical pair_manifest.json"
        )
    collection_binding = load_collection_binding(
        pair_root=pair_root,
        collection_manifest_path=collection_manifest_path,
        pair_manifest_name=manifest_name,
        require_scientific_ready=not development_output,
    )
    if cache.collection_manifest_bound:
        if collection_binding is None:
            raise ValueError(
                "the frozen cache is collection-bound; exporter requires the same "
                "--collection-manifest"
            )
        if (
            collection_binding.sha256 != cache.collection_manifest_sha256
            or str(
                _scalar(
                    cache.arrays["collection_manifest_name"],
                    "collection_manifest_name",
                )
            )
            != collection_binding.path.name
            or str(
                _scalar(
                    cache.arrays["collection_manifest_format"],
                    "collection_manifest_format",
                )
            )
            != collection_binding.format
        ):
            raise ValueError(
                "exporter collection manifest disagrees with frozen-cache binding"
            )
    elif not development_output:
        raise ValueError("scientific export requires a collection-bound cache")
    records: list[dict[str, Any]] = []
    role_cache: dict[Path, dict[str, np.ndarray]] = {}
    role_manifest_cache: dict[Path, Mapping[str, Any]] = {}
    verified_source_digests: dict[Path, str] = {}
    used_cache_keys: set[str] = set()
    manifests = (
        list(collection_binding.pair_manifest_paths)
        if collection_binding is not None
        else _discover_manifests(pair_root, pair_manifest_name=manifest_name)
    )
    selected_pair_manifests = (
        list(collection_binding.pair_manifest_records)
        if collection_binding is not None
        else _pair_manifest_records(pair_root, manifests)
    )
    if selected_pair_manifests != list(cache.selected_pair_manifests):
        raise ValueError(
            "selected pair manifest paths/SHA-256 values disagree with the frozen cache"
        )
    selection_sha = _canonical_hash(
        {
            "pair_manifest_name": manifest_name,
            "selected_pair_manifests": selected_pair_manifests,
        }
    )
    if selection_sha != cache.pair_manifest_selection_sha256:
        raise ValueError("selected pair manifest binding hash disagrees with cache")
    if cache.collection_manifest_bound and str(
        _scalar(
            cache.arrays["collection_pair_manifest_selection_sha256"],
            "collection_pair_manifest_selection_sha256",
        )
    ) != selection_sha:
        raise ValueError(
            "collection pair-manifest selection disagrees with frozen cache"
        )
    all_manifests_canonical = True
    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_scientific_canonical = validate_selected_pair_manifest(
            manifest_path,
            manifest,
            selected_manifest_name=manifest_name,
            allow_development_legacy_pairs=allow_development_legacy,
        )
        all_manifests_canonical = (
            all_manifests_canonical and manifest_scientific_canonical
        )
        manifest_assignment_provenance = str(
            manifest.get("assignment_provenance", "")
        )
        if (
            manifest_scientific_canonical
            and manifest_assignment_provenance
            != CANONICAL_ASSIGNMENT_PROVENANCE
        ):
            raise ValueError(
                f"{manifest_path} assignment_provenance is not canonical: "
                f"{manifest_assignment_provenance!r}"
            )
        group_root = manifest_path.parent
        role_schema_hash = str(
            manifest.get("role_schema_hash") or _canonical_hash(manifest["role_schema"])
        )
        _sha256_string(role_schema_hash, "role_schema_hash")
        role_sidecar_contract = manifest.get("role_sidecar_contract")
        if manifest_scientific_canonical and not isinstance(
            role_sidecar_contract, Mapping
        ):
            raise ValueError(f"{manifest_path} lacks a v2 role-sidecar contract")
        base_group_id = str(
            manifest.get("base_group_id")
            or f"{manifest['task_name']}:{int(manifest['shared_base_seed'])}"
        )
        for aligned in manifest["aligned_samples"]:
            if manifest_scientific_canonical:
                estimand = str(aligned["estimand"])
                declared_primary_eligible = bool(aligned["primary_eligible"])
                primary_eligible = bool(
                    declared_primary_eligible and not development_output
                )
                anchor_stage = str(aligned["anchor_stage"])
            else:
                estimand = DEVELOPMENT_ESTIMAND
                declared_primary_eligible = False
                primary_eligible = False
                anchor_stage = DEVELOPMENT_ANCHOR_STAGE
            aligned_assignment_provenance = str(
                aligned.get("assignment_provenance", "")
            )
            if aligned_assignment_provenance != manifest_assignment_provenance:
                raise ValueError(
                    "aligned assignment_provenance disagrees with pair manifest"
                )
            sample_pair_uid = str(aligned["sample_pair_uid"])
            sample_pair_id = _stable_int64(sample_pair_uid)
            if int(aligned["pair_id"]) != sample_pair_id:
                raise ValueError(
                    f"{sample_pair_uid} pair_id is not its stable content id."
                )
            if str(aligned["branch_pair_uid"]) != sample_pair_uid:
                raise ValueError(
                    f"{sample_pair_uid} branch_pair_uid must identify the aligned pair."
                )
            members = sorted(aligned["members"], key=lambda item: int(item["pair_member"]))
            if [int(item["pair_member"]) for item in members] != [0, 1]:
                raise ValueError(f"{sample_pair_uid} does not contain members 0/1.")
            for member in members:
                member_assignment_provenance = str(
                    member.get("assignment_provenance", "")
                )
                if member_assignment_provenance != aligned_assignment_provenance:
                    raise ValueError(
                        "member assignment_provenance disagrees with aligned pair"
                    )
                task = str(member["task_id"])
                episode = int(member["episode_id"])
                branch = str(member["branch_id"])
                frame = int(member["frame_index"])
                key = frozen_cache_key(task, episode, branch, frame)
                if key not in cache.row_by_key:
                    raise ValueError(
                        f"frozen cache lacks real observation/action row {key!r}."
                    )
                cache_row = cache.row_by_key[key]
                used_cache_keys.add(key)
                if cache.arrays["trajectory_sha256"][cache_row] != member["trajectory_sha256"]:
                    raise ValueError(f"{key} trajectory hash disagrees with expert branch.")
                if manifest_scientific_canonical:
                    crosses_event = member.get("action_chunk_crosses_event")
                    if not isinstance(crosses_event, bool):
                        raise TypeError(
                            f"{key} action_chunk_crosses_event must be bool"
                        )
                    crosses_event_known = True
                    if estimand == "initial_state_layout_response" and frame != 0:
                        raise ValueError(
                            f"{key} initial-state estimand must use frame_index=0"
                        )
                    if declared_primary_eligible and bool(crosses_event):
                        raise ValueError(
                            f"{key} cross-event action chunk cannot be primary"
                        )
                    if declared_primary_eligible and str(
                        aligned["intervention_kind"]
                    ) not in {"sham_replan", "m_shift", "g_shift"}:
                        raise ValueError(
                            f"{key} stress intervention cannot be primary"
                        )
                else:
                    crosses_event = False
                    crosses_event_known = False
                alignment_identity = (
                    key,
                    sample_pair_uid,
                    int(member["pair_member"]),
                    base_group_id,
                    str(aligned["intervention_kind"]),
                    str(member["intervention_kind"]),
                    estimand,
                    declared_primary_eligible,
                    anchor_stage,
                    bool(crosses_event),
                    crosses_event_known,
                )
                if cache.schema_version == CACHE_SCHEMA_VERSION and (
                    alignment_identity not in cache.alignment_contracts
                ):
                    raise ValueError(
                        f"frozen cache lacks exact aligned v2 contract for {key} / "
                        f"{sample_pair_uid} member={member['pair_member']}"
                    )
                branch_root = (group_root / branch).resolve()
                if branch_root.parent != group_root.resolve():
                    raise ValueError(f"{key} branch_id escapes its seed group")
                role_sidecar_directory = (
                    ROLE_SIDECAR_DIRECTORY
                    if manifest_scientific_canonical
                    else Path(str(member["role_sidecar"])).name
                )
                expected_role_sidecar = f"{branch}/{role_sidecar_directory}"
                if str(member["role_sidecar"]) != expected_role_sidecar:
                    raise ValueError(
                        f"{key} role_sidecar must be {expected_role_sidecar!r}"
                    )
                role_root = (branch_root / role_sidecar_directory).resolve()
                if role_root.parent != branch_root:
                    raise ValueError(f"{key} role-sidecar directory escapes branch")
                role_path = (role_root / "frames.npz").resolve()
                _verify_source_digest(
                    role_path,
                    cache.arrays["source_role_sidecar_sha256"][cache_row],
                    f"{key}.source_role_sidecar_sha256",
                    verified_source_digests,
                )
                if cache.schema_version == CACHE_SCHEMA_VERSION:
                    _verify_source_digest(
                        role_root / "manifest.json",
                        cache.arrays[
                            "source_role_sidecar_manifest_sha256"
                        ][cache_row],
                        f"{key}.source_role_sidecar_manifest_sha256",
                        verified_source_digests,
                    )
                    cached_role_schema_hash = str(
                        cache.arrays["role_schema_hash"][cache_row]
                    )
                    if cached_role_schema_hash != role_schema_hash:
                        raise ValueError(
                            f"{key} cached role_schema_hash disagrees with the "
                            "selected pair manifest"
                        )
                sidecar_manifest_path = role_root / "manifest.json"
                if manifest_scientific_canonical:
                    if sidecar_manifest_path not in role_manifest_cache:
                        sidecar_payload = json.loads(
                            sidecar_manifest_path.read_text(encoding="utf-8")
                        )
                        if not isinstance(sidecar_payload, Mapping):
                            raise TypeError(
                                f"role-sidecar manifest must be an object: "
                                f"{sidecar_manifest_path}"
                            )
                        role_manifest_cache[sidecar_manifest_path] = sidecar_payload
                    sidecar_payload = role_manifest_cache[sidecar_manifest_path]
                    expected_sidecar = {
                        "format": ROLE_SIDECAR_FORMAT,
                        "schema_version": ROLE_SIDECAR_VERSION,
                        "status": "complete",
                        "task_name": task,
                        "seed": episode,
                        "branch_id": branch,
                        "move_event_schema_version": role_sidecar_contract[
                            "move_event_schema_version"
                        ],
                        "move_event_schema_sha256": role_sidecar_contract[
                            "move_event_schema_sha256"
                        ],
                        "role_schema_sha256": role_schema_hash,
                    }
                    for field, expected in expected_sidecar.items():
                        if sidecar_payload.get(field) != expected:
                            raise ValueError(
                                f"{sidecar_manifest_path} {field}="
                                f"{sidecar_payload.get(field)!r}, expected "
                                f"{expected!r}"
                            )
                _verify_source_digest(
                    branch_root / "branch_manifest.json",
                    cache.arrays["source_branch_manifest_sha256"][cache_row],
                    f"{key}.source_branch_manifest_sha256",
                    verified_source_digests,
                )
                _verify_source_digest(
                    branch_root / "data" / "episode0.hdf5",
                    cache.arrays["source_hdf5_sha256"][cache_row],
                    f"{key}.source_hdf5_sha256",
                    verified_source_digests,
                )
                _verify_source_digest(
                    branch_root / "_traj_data" / "episode0.pkl",
                    cache.arrays["source_trajectory_file_sha256"][cache_row],
                    f"{key}.source_trajectory_file_sha256",
                    verified_source_digests,
                )
                if role_path not in role_cache:
                    role_cache[role_path] = _load_role_frames(
                        role_path,
                        scientific_v2=manifest_scientific_canonical,
                    )
                roles = role_cache[role_path]
                if frame < 0 or frame >= len(roles["event_index"]):
                    raise ValueError(f"{key} role frame is out of range.")
                for name, expected in (
                    ("event_index", int(member["event_index"])),
                    ("phase_index", int(member["phase_index"])),
                    ("progress_bin", int(member["progress_bin"])),
                ):
                    if int(roles[name][frame]) != expected:
                        raise ValueError(f"{key} sidecar {name} disagrees with alignment.")
                if not np.isclose(
                    float(roles["phase_progress"][frame]),
                    float(member["phase_progress"]),
                    atol=1e-7,
                ):
                    raise ValueError(f"{key} sidecar phase_progress disagrees.")
                if manifest_scientific_canonical and (
                    not bool(roles["action_chunk_complete"][frame])
                    or bool(roles["action_chunk_crosses_event"][frame])
                    != bool(crosses_event)
                ):
                    raise ValueError(
                        f"{key} sidecar action-event crossing disagrees with manifest"
                    )


                axis, direction = _axis_direction(aligned)
                delta, delta_valid = _role_delta(member)
                declared_task_context = manifest.get("task_context_hash")
                cached_task_context = str(
                    cache.arrays["task_context_hash"][cache_row]
                )
                if (
                    declared_task_context is not None
                    and str(declared_task_context) != cached_task_context
                ):
                    raise ValueError(
                        f"{key} task-context hash disagrees with pair manifest."
                    )
                scene_hash = str(
                    member.get("scene_nuisance_hash")
                    or member.get("non_intervention_scene_fingerprint")
                )
                _sha256_string(scene_hash, "scene_nuisance_hash")
                record = {
                    "sample_id": str(member["sample_id"]),
                    "task_id": task,
                    "episode_id": episode,
                    "base_group_id": base_group_id,
                    "branch_pair_uid": str(aligned["branch_pair_uid"]),
                    "pair_id": sample_pair_id,
                    "pair_member": int(member["pair_member"]),
                    "intervention_kind": str(member["intervention_kind"]),
                    "expert_replanned": bool(member["expert_replanned"]),
                    "expert_plan_id": str(member["expert_plan_id"]),
                    "replan_provenance": str(member["replan_provenance"]),
                    "intervention_applied": bool(member["intervention_applied"]),
                    "action_path_reused": bool(member["action_path_reused"]),
                    "role_delta_xyz_actual": delta,
                    "role_delta_valid": delta_valid,
                    "event_index": int(member["event_index"]),
                    "phase_index": int(member["phase_index"]),
                    "progress_bin": int(member["progress_bin"]),
                    "phase_progress": float(member["phase_progress"]),
                    "frame_index": frame,
                    "estimand": estimand,
                    "primary_eligible": primary_eligible,
                    "anchor_stage": anchor_stage,
                    "action_chunk_crosses_event": bool(crosses_event),
                    "action_chunk_crosses_event_known": crosses_event_known,
                    "scene_nuisance_hash": scene_hash,
                    "task_context_hash": cached_task_context,
                    "source_hdf5_sha256": str(
                        cache.arrays["source_hdf5_sha256"][cache_row]
                    ),
                    "source_trajectory_file_sha256": str(
                        cache.arrays["source_trajectory_file_sha256"][cache_row]
                    ),
                    "source_branch_manifest_sha256": str(
                        cache.arrays["source_branch_manifest_sha256"][cache_row]
                    ),
                    "source_role_sidecar_sha256": str(
                        cache.arrays["source_role_sidecar_sha256"][cache_row]
                    ),
                    "role_schema_hash": role_schema_hash,
                    "assignment_provenance": member_assignment_provenance,
                    "intervention_axis": axis,
                    "intervention_direction": direction,
                    "base_hidden": cache.arrays["base_hidden"][cache_row],
                    "base_action": cache.arrays["base_action"][cache_row],
                    "action_target": cache.arrays["action_target"][cache_row],
                    **{name: roles[name][frame] for name in ROLE_ARRAYS},
                }
                record["raw_xyz"] = np.concatenate(
                    [record["eef_xyz"], record["manipuland_xyz"], record["goal_xyz"]],
                    axis=0,
                )
                record["raw_xyz_valid"] = np.concatenate(
                    [record["eef_valid"], record["manipuland_valid"], record["goal_valid"]],
                    axis=0,
                )
                records.append(record)
    if not records:
        raise ValueError("matched manifests produced no aligned records.")
    sample_ids = [record["sample_id"] for record in records]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("aligned sample_id values are not unique.")
    if sha256_file(frozen_cache_path) != frozen_cache_sha256:
        raise RuntimeError("frozen cache changed during archive export")
    _assert_verified_sources_unchanged(verified_source_digests)
    if collection_binding is not None:
        current_collection_binding = load_collection_binding(
            pair_root=pair_root,
            collection_manifest_path=collection_binding.path,
            pair_manifest_name=manifest_name,
            require_scientific_ready=not development_output,
        )
        if current_collection_binding is None:
            raise RuntimeError("bound collection disappeared during export")
        if current_collection_binding.sha256 != collection_binding.sha256:
            raise RuntimeError("collection manifest changed during archive export")
        selected_after_export = list(
            current_collection_binding.pair_manifest_records
        )
    else:
        selected_after_export = _pair_manifest_records(
            pair_root,
            _discover_manifests(
                pair_root, pair_manifest_name=manifest_name
            ),
        )
    if selected_after_export != selected_pair_manifests:
        raise RuntimeError("selected pair manifests changed during archive export")
    fields = (
        "sample_id",
        "task_id",
        "episode_id",
        "base_group_id",
        "branch_pair_uid",
        "pair_id",
        "pair_member",
        "intervention_kind",
        "expert_replanned",
        "expert_plan_id",
        "replan_provenance",
        "intervention_applied",
        "action_path_reused",
        "role_delta_xyz_actual",
        "role_delta_valid",
        "event_index",
        "phase_index",
        "progress_bin",
        "phase_progress",
        "frame_index",
        "estimand",
        "primary_eligible",
        "anchor_stage",
        "action_chunk_crosses_event",
        "action_chunk_crosses_event_known",
        "scene_nuisance_hash",
        "task_context_hash",
        "source_hdf5_sha256",
        "source_trajectory_file_sha256",
        "source_branch_manifest_sha256",
        "source_role_sidecar_sha256",
        "role_schema_hash",
        "assignment_provenance",
        "intervention_axis",
        "intervention_direction",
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
        "phase",
    )
    payload = {name: np.asarray([record[name] for record in records]) for name in fields}
    payload.update(
        {
            "schema_version": np.asarray(
                ORACLE_SCHEMA_VERSION, dtype=np.int64
            ),
            "provenance": np.asarray(
                CANONICAL_PROVENANCE
                if not development_output
                else DEVELOPMENT_PROVENANCE
            ),
            "scientific_canonical": np.asarray(
                bool(
                    not development_output
                    and cache.scientific_canonical
                    and all_manifests_canonical
                ),
                dtype=np.bool_,
            ),
            "collection_manifest_bound": np.asarray(
                collection_binding is not None, dtype=np.bool_
            ),
            "collection_manifest_name": np.asarray(
                collection_binding.path.name
                if collection_binding is not None
                else ""
            ),
            "collection_manifest_sha256": np.asarray(
                collection_binding.sha256
                if collection_binding is not None
                else ""
            ),
            "collection_manifest_format": np.asarray(
                collection_binding.format
                if collection_binding is not None
                else ""
            ),
            "collection_scientific_ready": np.asarray(
                bool(
                    collection_binding is not None
                    and collection_binding.scientific_ready
                ),
                dtype=np.bool_,
            ),
            "collection_pair_manifest_selection_sha256": np.asarray(
                selection_sha if collection_binding is not None else ""
            ),
            "collector_pair_format": np.asarray(
                PAIR_FORMAT if all_manifests_canonical else "development_legacy"
            ),
            "role_sidecar_format": np.asarray(
                ROLE_SIDECAR_FORMAT
                if all_manifests_canonical
                else "development_legacy"
            ),
            "role_sidecar_version": np.asarray(
                ROLE_SIDECAR_VERSION if all_manifests_canonical else -1,
                dtype=np.int64,
            ),
            "workspace_scale": scale,
            "frozen_cache_provenance": np.asarray(
                str(_scalar(cache.arrays["provenance"], "provenance"))
            ),
            "frozen_cache_sha256": np.asarray(frozen_cache_sha256),
            "frozen_checkpoint_sha256": np.asarray(cache.checkpoint_sha256),
            "action_normalization_sha256": np.asarray(
                cache.action_normalization_sha256
            ),
            "base_action_source": np.asarray(
                str(_scalar(cache.arrays["base_action_source"], "base_action_source"))
            ),
            "base_action_semantics": np.asarray(
                str(
                    _scalar(
                        cache.arrays["base_action_semantics"],
                        "base_action_semantics",
                    )
                )
            ),
            "expert_action_source": np.asarray(
                str(
                    _scalar(
                        cache.arrays["expert_action_source"],
                        "expert_action_source",
                    )
                )
            ),
            "base_hidden_pooling": np.asarray(
                str(
                    _scalar(
                        cache.arrays["base_hidden_pooling"],
                        "base_hidden_pooling",
                    )
                )
            ),
            "hidden_capture": np.asarray(
                str(_scalar(cache.arrays["hidden_capture"], "hidden_capture"))
            ),
            "observation_hash_semantics": np.asarray(
                str(
                    _scalar(
                        cache.arrays["observation_hash_semantics"],
                        "observation_hash_semantics",
                    )
                )
            ),
            "action_target_semantics": np.asarray(
                str(
                    _scalar(
                        cache.arrays["action_target_semantics"],
                        "action_target_semantics",
                    )
                )
            ),
            "image_decode_semantics": np.asarray(
                str(
                    _scalar(
                        cache.arrays["image_decode_semantics"],
                        "image_decode_semantics",
                    )
                )
            ),
            "action_horizon": np.asarray(CANONICAL_ACTION_HORIZON, dtype=np.int64),
            "expert_action_offset": np.asarray(EXPERT_ACTION_OFFSET, dtype=np.int64),
            "action_dim": np.asarray(REQUIRED_ACTION_DIM, dtype=np.int64),
            "qwen_context_len": np.asarray(
                CANONICAL_QWEN_CONTEXT_LEN, dtype=np.int64
            ),
            "robotwin_camera_layout": np.asarray(
                CANONICAL_ROBOTWIN_CAMERA_LAYOUT
            ),
            "canonical_release_repository": np.asarray(
                CANONICAL_RELEASE_REPOSITORY
            ),
            "canonical_release_revision": np.asarray(
                CANONICAL_RELEASE_REVISION
            ),
            "release_config_sha256": np.asarray(
                str(
                    _scalar(
                        cache.arrays["release_config_sha256"],
                        "release_config_sha256",
                    )
                )
            ),
            "flux2_model_sha256": np.asarray(
                str(
                    _scalar(
                        cache.arrays["flux2_model_sha256"],
                        "flux2_model_sha256",
                    )
                )
            ),
            "ae_model_sha256": np.asarray(
                str(_scalar(cache.arrays["ae_model_sha256"], "ae_model_sha256"))
            ),
            "flux2_source_sha256": np.asarray(
                str(
                    _scalar(
                        cache.arrays["flux2_source_sha256"],
                        "flux2_source_sha256",
                    )
                )
            ),
            "qwen3_model_sha256": np.asarray(
                str(
                    _scalar(
                        cache.arrays["qwen3_model_sha256"],
                        "qwen3_model_sha256",
                    )
                )
            ),
            "instruction_manifest_sha256": np.asarray(
                str(
                    _scalar(
                        cache.arrays["instruction_manifest_sha256"],
                        "instruction_manifest_sha256",
                    )
                )
            ),
            "instruction_provenance": np.asarray(
                str(
                    _scalar(
                        cache.arrays["instruction_provenance"],
                        "instruction_provenance",
                    )
                )
            ),
            "inference_config_sha256": np.asarray(
                str(
                    _scalar(
                        cache.arrays["inference_config_sha256"],
                        "inference_config_sha256",
                    )
                )
            ),
            "pair_manifest_name": np.asarray(manifest_name),
            "pair_manifest_selection_sha256": np.asarray(selection_sha),
            "selected_pair_manifest_relative_path": np.asarray(
                [record["relative_path"] for record in selected_pair_manifests]
            ),
            "selected_pair_manifest_sha256": np.asarray(
                [record["sha256"] for record in selected_pair_manifests]
            ),
        }
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite oracle archive: {output}")
    temporary_handle = tempfile.NamedTemporaryFile(
        prefix=f".{output.name}.", suffix=".npz", dir=output.parent, delete=False
    )
    temporary_path = Path(temporary_handle.name)
    temporary_handle.close()
    try:
        np.savez_compressed(temporary_path, **payload)
        from scripts.analysis.run_geobind_oracle_gate import load_oracle_archive

        load_oracle_archive(
            temporary_path, scientific=not development_output
        )
        os.replace(temporary_path, output)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    unused_cache = sorted(set(cache.row_by_key) - used_cache_keys)
    return {
        "schema_version": 1,
        "status": "PASS",
        "scientific": not development_output,
        "scientific_canonical": bool(payload["scientific_canonical"].item()),
        "output": str(output.resolve()),
        "pair_manifest_name": manifest_name,
        "collection_manifest": (
            str(collection_binding.path) if collection_binding is not None else None
        ),
        "collection_manifest_sha256": (
            collection_binding.sha256 if collection_binding is not None else None
        ),
        "collection_scientific_ready": bool(
            collection_binding is not None
            and collection_binding.scientific_ready
        ),
        "pair_manifest_selection_sha256": selection_sha,
        "selected_pair_manifests": selected_pair_manifests,
        "manifest_count": len(manifests),
        "sample_count": len(records),
        "sample_pair_count": len(records) // 2,
        "task_count": len(set(payload["task_id"].tolist())),
        "used_frozen_cache_rows": len(used_cache_keys),
        "unused_frozen_cache_rows": len(unused_cache),
        "unused_frozen_cache_key_preview": unused_cache[:20],
        "frozen_checkpoint_sha256": cache.checkpoint_sha256,
        "frozen_cache_sha256": frozen_cache_sha256,
        "action_normalization_sha256": cache.action_normalization_sha256,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-root", type=Path, required=True)
    parser.add_argument(
        "--pair-manifest-name",
        default=DEFAULT_PAIR_MANIFEST_NAME,
        help=(
            "Exact pair-manifest basename selected by the frozen-cache producer. "
            "Alternate manifests are never chosen automatically."
        ),
    )
    parser.add_argument("--frozen-cache", type=Path, required=True)
    parser.add_argument(
        "--collection-manifest",
        type=Path,
        help=(
            "Required for scientific output and for any collection-bound cache."
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--workspace-scale",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=(0.5, 0.5, 0.5),
    )
    parser.add_argument(
        "--allow-development-small",
        action="store_true",
        help="Emit explicitly non-scientific provenance for a real small smoke.",
    )
    parser.add_argument(
        "--allow-development-legacy",
        action="store_true",
        help=(
            "Explicitly allow a legacy-v1 cache or alternate/rebuilt pair "
            "manifest. Output is marked scientific_canonical=false and all "
            "legacy alignments are primary_eligible=false."
        ),
    )
    args = parser.parse_args()
    report_path = args.report or args.output.with_suffix(".report.json")
    try:
        report = export_archive(
            pair_root=args.pair_root,
            pair_manifest_name=args.pair_manifest_name,
            collection_manifest_path=args.collection_manifest,
            frozen_cache_path=args.frozen_cache,
            output=args.output,
            workspace_scale=np.asarray(args.workspace_scale),
            allow_development_small=args.allow_development_small,
            allow_development_legacy=args.allow_development_legacy,
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError, TypeError, KeyError) as error:
        failure = {
            "schema_version": 1,
            "status": "FAIL",
            "output": str(args.output),
            "pair_manifest_name": args.pair_manifest_name,
            "error": str(error),
        }
        try:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(
                json.dumps(failure, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        except OSError:
            pass
        print(json.dumps(failure, indent=2, ensure_ascii=False))
        return 2
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
