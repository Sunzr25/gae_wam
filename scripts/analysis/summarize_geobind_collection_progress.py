#!/usr/bin/env python3
"""Summarize a live GeoBind collection without creating a collection manifest."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence
import uuid


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from scripts.data.generate_robotwin2_matched_interventions import (  # noqa: E402
    ATTEMPT_PROVENANCE_FORMAT,
    CONTEXT_BOUND_FAILURE_RECEIPT_FORMAT,
    FAILURE_RECEIPT_FORMAT,
    LEGACY_FAILURE_RECEIPT_FORMAT,
    LEGACY_PAIR_FORMAT,
    PAIR_FORMAT,
    PRIMARY_SCIENTIFIC_TASKS,
    _normalize_candidate_context,
    stable_fingerprint,
    validate_bound_raw_artifacts,
    validate_pair_manifest,
)


PROGRESS_FORMAT = "robotwin2_geobind_collection_progress_v2"
CANONICAL_PAIR_MANIFEST_NAME = "pair_manifest.json"
_SEED_DIRECTORY_RE = re.compile(r"seed_([0-9]{6})\Z")
_TEMPORARY_DIRECTORY_RE = re.compile(r"\.seed_([0-9]{6})\.tmp-(.+)\Z")
_FAILURE_RECEIPT_RE = re.compile(r"attempt_(.+)\.failure\.json\Z")
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_FAILURE_CATEGORIES = (
    "infrastructure_failure",
    "planner_task_failure",
    "protocol_failure",
)
_FAILURE_DISPOSITIONS: dict[str, dict[str, Any]] = {
    "planner_task_failure": {
        "kind": "terminal",
        "status": "failed_candidate_terminal",
        "resume_terminal": True,
        "retry_policy": "no_retry_without_explicit_development_override",
    },
    "infrastructure_failure": {
        "kind": "retryable",
        "status": "failed_attempt_retryable",
        "resume_terminal": False,
        "retry_policy": "abort_run_then_retry_same_candidate_after_recovery",
    },
    "protocol_failure": {
        "kind": "blocking",
        "status": "failed_protocol_blocking",
        "resume_terminal": False,
        "retry_policy": "abort_collection_until_protocol_is_resolved",
    },
}
_COLLECTION_IDENTITY_CONTEXT_FIELDS = (
    "preregistration",
    "collection_preregistration_match",
    "candidate_seed_pool_count",
    "candidate_seed_pool_sha256",
    "target_successful_seeds_per_task",
    "task_collection_scope",
    "task_collection_scope_sha256",
)
_PAIR_IDENTITY_FIELDS = (
    "base_group_id",
    "task_config_sha256",
    "task_context_hash",
    "role_schema_hash",
    "non_intervention_scene_fingerprint",
    "scene_nuisance_hash",
)


class CollectionProgressError(ValueError):
    """Raised when the live collection cannot be summarized unambiguously."""


@dataclass(frozen=True)
class _Inventory:
    task_directories: tuple[str, ...]
    final_groups: tuple[str, ...]
    temporary_groups: tuple[str, ...]
    pair_files: tuple[tuple[str, int, int], ...]
    failure_receipts: tuple[tuple[str, int, int], ...]


def _require_plain_directory(path: Path, description: str) -> None:
    if path.is_symlink():
        raise CollectionProgressError(f"{description} may not be a symlink: {path}")
    if not path.is_dir():
        raise CollectionProgressError(f"{description} is not a directory: {path}")


def _file_inventory_record(path: Path, root: Path) -> tuple[str, int, int]:
    if path.is_symlink():
        raise CollectionProgressError(f"Collection JSON may not be a symlink: {path}")
    stat = path.stat()
    if not path.is_file():
        raise CollectionProgressError(f"Collection JSON is not a regular file: {path}")
    return (path.relative_to(root).as_posix(), int(stat.st_size), int(stat.st_mtime_ns))


def _take_inventory(root: Path) -> _Inventory:
    """Capture the names that define task/seed state at one instant."""

    final_groups: list[str] = []
    temporary_groups: list[str] = []
    pair_paths: list[Path] = []
    task_directories: list[str] = []

    for task_directory in sorted(root.iterdir(), key=lambda item: item.name):
        if task_directory.name == "_failures" or not task_directory.is_dir():
            continue
        if task_directory.is_symlink():
            raise CollectionProgressError(
                f"Task directory may not be a symlink: {task_directory}"
            )
        task_directories.append(task_directory.name)
        for entry in sorted(task_directory.iterdir(), key=lambda item: item.name):
            if entry.name.startswith("seed_"):
                if _SEED_DIRECTORY_RE.fullmatch(entry.name) is None:
                    raise CollectionProgressError(
                        f"Malformed final seed directory name: {entry}"
                    )
                _require_plain_directory(entry, "Final seed group")
                final_groups.append(entry.relative_to(root).as_posix())
                pair_paths.extend(sorted(entry.glob("pair_manifest*.json")))
            elif entry.name.startswith(".seed_"):
                if _TEMPORARY_DIRECTORY_RE.fullmatch(entry.name) is None:
                    raise CollectionProgressError(
                        f"Malformed temporary seed directory name: {entry}"
                    )
                _require_plain_directory(entry, "Temporary seed group")
                temporary_groups.append(entry.relative_to(root).as_posix())
                temporary_pair = entry / CANONICAL_PAIR_MANIFEST_NAME
                if temporary_pair.exists():
                    pair_paths.append(temporary_pair)

    failure_paths: list[Path] = []
    failure_root = root / "_failures"
    if failure_root.exists():
        _require_plain_directory(failure_root, "Failure receipt root")
        failure_paths = sorted(failure_root.glob("*/*/*.failure.json"))

    return _Inventory(
        task_directories=tuple(sorted(task_directories)),
        final_groups=tuple(sorted(final_groups)),
        temporary_groups=tuple(sorted(temporary_groups)),
        pair_files=tuple(
            sorted(_file_inventory_record(path, root) for path in pair_paths)
        ),
        failure_receipts=tuple(
            sorted(_file_inventory_record(path, root) for path in failure_paths)
        ),
    )


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in pairs:
        if key in payload:
            raise CollectionProgressError(f"Duplicate JSON key: {key!r}")
        payload[key] = value
    return payload


def _read_json_mapping(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise CollectionProgressError(f"Expected a regular JSON file: {path}")
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise CollectionProgressError(
            f"Cannot read JSON mapping {path}: {error}"
        ) from error
    if not isinstance(payload, dict):
        raise CollectionProgressError(f"Expected a JSON mapping: {path}")
    return payload


def _path_identity(task_name: str, seed_name: str, path: Path) -> tuple[str, int]:
    if not task_name or task_name in {".", "..", "_failures"}:
        raise CollectionProgressError(f"Invalid task identity in path: {path}")
    match = _SEED_DIRECTORY_RE.fullmatch(seed_name)
    if match is None:
        raise CollectionProgressError(
            f"Invalid canonical seed identity in path: {path}"
        )
    return task_name, int(match.group(1))


def _temporary_path_identity(path: Path) -> tuple[str, int]:
    match = _TEMPORARY_DIRECTORY_RE.fullmatch(path.name)
    if match is None:
        raise CollectionProgressError(
            f"Invalid temporary seed identity in path: {path}"
        )
    return path.parent.name, int(match.group(1))


def _require_payload_identity(
    payload: Mapping[str, Any],
    *,
    task_name: str,
    seed: int,
    path: Path,
    pair_manifest: bool,
) -> None:
    payload_seed = (
        payload.get("shared_base_seed") if pair_manifest else payload.get("seed")
    )
    if (
        payload.get("task_name") != task_name
        or isinstance(payload_seed, bool)
        or not isinstance(payload_seed, int)
        or payload_seed != seed
    ):
        raise CollectionProgressError(
            f"Artifact identity disagrees with path task={task_name!r}, "
            f"seed={seed}: {path}"
        )
    if pair_manifest and payload.get("seed") != seed:
        raise CollectionProgressError(
            f"Pair manifest seed/shared_base_seed identity mismatch: {path}"
        )
    if pair_manifest and payload.get("base_group_id") != (
        f"{task_name}:seed-{seed:06d}"
    ):
        raise CollectionProgressError(
            f"Pair manifest base_group_id disagrees with its path: {path}"
        )


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _validate_historical_v2_candidate_context(
    context: Mapping[str, Any],
    *,
    identity: tuple[str, int],
    path: Path,
) -> None:
    """Validate old context structurally without rebinding it to current prereg."""

    expected_keys = {
        "preregistration",
        "collection_preregistration_match",
        "candidate_seed_pool_count",
        "candidate_seed_pool_sha256",
        "candidate_index_for_task",
        "candidate_considered_ordinal_for_task",
        "target_successful_seeds_per_task",
        "task_collection_scope",
        "task_collection_scope_sha256",
    }
    if set(context) != expected_keys:
        raise CollectionProgressError(
            f"Historical v2 candidate context has unexpected fields: {path}"
        )
    preregistration = context.get("preregistration")
    if not isinstance(preregistration, Mapping):
        raise CollectionProgressError(
            f"Historical v2 candidate context lacks preregistration: {path}"
        )
    for field in ("format", "protocol_id", "relative_path"):
        if not isinstance(preregistration.get(field), str) or not preregistration[field]:
            raise CollectionProgressError(
                f"Historical v2 preregistration has invalid {field}: {path}"
            )
    preregistration_sha = preregistration.get("sha256")
    pool_sha = context.get("candidate_seed_pool_sha256")
    ordered_sha = preregistration.get("ordered_candidate_seeds_sha256")
    if not all(
        isinstance(value, str) and _SHA256_RE.fullmatch(value)
        for value in (preregistration_sha, pool_sha, ordered_sha)
    ) or ordered_sha != pool_sha:
        raise CollectionProgressError(
            f"Historical v2 candidate context has invalid digest binding: {path}"
        )
    if not isinstance(context.get("collection_preregistration_match"), bool):
        raise CollectionProgressError(
            f"Historical v2 candidate context has invalid match flag: {path}"
        )
    pool_count = context.get("candidate_seed_pool_count")
    candidate_index = context.get("candidate_index_for_task")
    ordinal = context.get("candidate_considered_ordinal_for_task")
    target = context.get("target_successful_seeds_per_task")
    if (
        isinstance(pool_count, bool)
        or not isinstance(pool_count, int)
        or pool_count <= 0
        or isinstance(candidate_index, bool)
        or not isinstance(candidate_index, int)
        or candidate_index < 0
        or candidate_index >= pool_count
        or ordinal != candidate_index + 1
        or isinstance(target, bool)
        or not isinstance(target, int)
        or target <= 0
    ):
        raise CollectionProgressError(
            f"Historical v2 candidate index/target is invalid: {path}"
        )
    scope = context.get("task_collection_scope")
    if (
        not isinstance(scope, list)
        or not scope
        or not all(isinstance(task, str) and task for task in scope)
        or len(scope) != len(set(scope))
        or identity[0] not in scope
        or context.get("task_collection_scope_sha256")
        != stable_fingerprint(scope)
    ):
        raise CollectionProgressError(
            f"Historical v2 task scope binding is invalid: {path}"
        )


class _IdentityRegistry:
    """Cross-check attempt IDs and candidate-denominator identity."""

    def __init__(self) -> None:
        self.collection_context: dict[str, Any] | None = None
        self.task_scope: tuple[str, ...] | None = None
        self.candidate_index_identity: dict[tuple[str, int], int] = {}
        self.identity_candidate_index: dict[tuple[str, int], int] = {}
        self.attempt_identities: dict[str, tuple[str, int]] = {}
        self.pair_identities: dict[tuple[str, int], dict[str, Any]] = {}

    def add_attempt_id(
        self, attempt_id: Any, *, identity: tuple[str, int], path: Path
    ) -> None:
        if not isinstance(attempt_id, str) or not attempt_id:
            raise CollectionProgressError(
                f"Artifact lacks a non-empty attempt_id: {path}"
            )
        previous = self.attempt_identities.get(attempt_id)
        if previous is not None and previous != identity:
            raise CollectionProgressError(
                f"attempt_id {attempt_id!r} is reused by {previous} and "
                f"{identity}: {path}"
            )
        self.attempt_identities[attempt_id] = identity

    def add_candidate_context(
        self,
        context: Mapping[str, Any],
        *,
        identity: tuple[str, int],
        path: Path,
        normalize: bool,
    ) -> None:
        task_name, seed = identity
        if normalize:
            try:
                normalized = _normalize_candidate_context(
                    context, task_name=task_name, seed=seed
                )
            except (KeyError, TypeError, ValueError) as error:
                raise CollectionProgressError(
                    f"Invalid candidate context in {path}: {error}"
                ) from error
            if dict(context) != normalized:
                raise CollectionProgressError(
                    f"Candidate context is not canonical: {path}"
                )
            context = normalized

        collection_context = {
            field: context.get(field) for field in _COLLECTION_IDENTITY_CONTEXT_FIELDS
        }
        if self.collection_context is None:
            self.collection_context = collection_context
            scope = collection_context.get("task_collection_scope")
            if not isinstance(scope, list) or not all(
                isinstance(task, str) and task for task in scope
            ):
                raise CollectionProgressError(
                    f"Candidate context has an invalid task scope: {path}"
                )
            self.task_scope = tuple(scope)
        elif collection_context != self.collection_context:
            raise CollectionProgressError(
                f"Conflicting collection candidate-denominator identity: {path}"
            )

        candidate_index = context.get("candidate_index_for_task")
        if isinstance(candidate_index, bool) or not isinstance(candidate_index, int):
            raise CollectionProgressError(f"Invalid candidate index in {path}")
        indexed_identity = (task_name, candidate_index)
        prior_seed = self.candidate_index_identity.get(indexed_identity)
        if prior_seed is not None and prior_seed != seed:
            raise CollectionProgressError(
                f"Candidate index {indexed_identity} maps to seeds {prior_seed} "
                f"and {seed}"
            )
        prior_index = self.identity_candidate_index.get(identity)
        if prior_index is not None and prior_index != candidate_index:
            raise CollectionProgressError(
                f"Candidate identity {identity} maps to indices {prior_index} and "
                f"{candidate_index}"
            )
        self.candidate_index_identity[indexed_identity] = seed
        self.identity_candidate_index[identity] = candidate_index

    def add_pair_manifest(
        self, manifest: Mapping[str, Any], *, identity: tuple[str, int], path: Path
    ) -> None:
        pair_identity = {field: manifest.get(field) for field in _PAIR_IDENTITY_FIELDS}
        previous_pair_identity = self.pair_identities.get(identity)
        if (
            previous_pair_identity is not None
            and previous_pair_identity != pair_identity
        ):
            raise CollectionProgressError(
                f"Pair manifests disagree on immutable group identity: {path}"
            )
        self.pair_identities[identity] = pair_identity
        if manifest.get("format") != PAIR_FORMAT:
            return
        attempt = manifest.get("attempt_provenance")
        if not isinstance(attempt, Mapping) or attempt.get("format") != (
            ATTEMPT_PROVENANCE_FORMAT
        ):
            raise CollectionProgressError(f"Invalid v2 attempt provenance: {path}")
        mode = attempt.get("mode")
        if mode in {"fresh_collection", "development_retry_terminal_failure"}:
            self.add_attempt_id(
                attempt.get("attempt_id"), identity=identity, path=path
            )
            context = attempt.get("candidate_context")
            if not isinstance(context, Mapping):
                raise CollectionProgressError(
                    f"Pair manifest lacks candidate context: {path}"
                )


            self.add_candidate_context(
                context, identity=identity, path=path, normalize=False
            )
        elif mode != "development_rebuild_from_completed_group":
            raise CollectionProgressError(
                f"Unknown v2 collection attempt mode: {path}"
            )


def _validate_pair_file(
    path: Path,
    *,
    identity: tuple[str, int],
    validate_bound_raw: bool,
) -> dict[str, Any]:
    manifest = _read_json_mapping(path)
    try:
        validate_pair_manifest(manifest)
    except Exception as error:
        raise CollectionProgressError(
            f"Pair manifest failed validate_pair_manifest: {path}: {error}"
        ) from error
    _require_payload_identity(
        manifest,
        task_name=identity[0],
        seed=identity[1],
        path=path,
        pair_manifest=True,
    )
    if manifest.get("format") == PAIR_FORMAT and validate_bound_raw:
        try:
            validate_bound_raw_artifacts(path.parent, manifest)
        except Exception as error:
            raise CollectionProgressError(
                f"Pair manifest failed bound raw-artifact validation: {path}: {error}"
            ) from error
    return manifest


def _scan_final_groups(
    root: Path,
    inventory: _Inventory,
    *,
    validate_bound_raw: bool,
    registry: _IdentityRegistry,
) -> tuple[
    dict[tuple[str, int], dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    final_states: dict[tuple[str, int], dict[str, Any]] = {}
    complete_groups: list[dict[str, Any]] = []
    legacy_pairs: list[dict[str, Any]] = []
    rebuilt_pairs: list[dict[str, Any]] = []

    for relative_group in inventory.final_groups:
        group = root / relative_group
        identity = _path_identity(group.parent.name, group.name, group)
        if identity in final_states:
            raise CollectionProgressError(f"Duplicate final group identity: {identity}")
        canonical = group / CANONICAL_PAIR_MANIFEST_NAME
        alternate_paths = sorted(
            path for path in group.glob("pair_manifest*.json") if path != canonical
        )
        for alternate_path in alternate_paths:
            alternate = _validate_pair_file(
                alternate_path,
                identity=identity,
                validate_bound_raw=validate_bound_raw,
            )
            registry.add_pair_manifest(
                alternate, identity=identity, path=alternate_path
            )
            rebuilt_pairs.append(
                {
                    "task": identity[0],
                    "seed": identity[1],
                    "relative_path": _relative(alternate_path, root),
                    "format": alternate.get("format"),
                    "reason": "noncanonical_pair_manifest_basename",
                }
            )

        if not canonical.is_file():
            if not alternate_paths:
                raise CollectionProgressError(
                    f"Published final group lacks any pair manifest: {group}"
                )


            final_states[identity] = {
                "kind": "noncanonical_only",
                "task": identity[0],
                "seed": identity[1],
            }
            continue

        manifest = _validate_pair_file(
            canonical,
            identity=identity,
            validate_bound_raw=validate_bound_raw,
        )
        registry.add_pair_manifest(manifest, identity=identity, path=canonical)

        manifest_format = manifest.get("format")
        attempt = manifest.get("attempt_provenance")
        attempt_mode = attempt.get("mode") if isinstance(attempt, Mapping) else None
        if manifest_format == LEGACY_PAIR_FORMAT:
            record = {
                "task": identity[0],
                "seed": identity[1],
                "relative_path": _relative(canonical, root),
                "format": manifest_format,
                "reason": "legacy_v1_is_not_a_canonical_v2_success",
            }
            legacy_pairs.append(record)
            final_states[identity] = {"kind": "legacy", **record}
            continue
        if manifest_format != PAIR_FORMAT:
            raise CollectionProgressError(f"Unknown validated pair format: {canonical}")
        if (
            attempt_mode == "development_rebuild_from_completed_group"
            or "rebuild_provenance" in manifest
        ):
            record = {
                "task": identity[0],
                "seed": identity[1],
                "relative_path": _relative(canonical, root),
                "format": manifest_format,
                "reason": "development_rebuild_is_not_a_collection_success",
            }
            rebuilt_pairs.append(record)
            final_states[identity] = {"kind": "rebuilt", **record}
            continue

        primary_eligible = manifest.get("primary_causal_eligible") is True
        attempt_scientific = bool(
            isinstance(attempt, Mapping)
            and attempt.get("scientific_eligible") is True
        )
        scientific_eligible = primary_eligible and attempt_scientific
        record = {
            "task": identity[0],
            "seed": identity[1],
            "relative_path": _relative(canonical, root),
            "format": manifest_format,
            "completion_level": manifest.get("completion_level"),
            "primary_causal_eligible": primary_eligible,
            "attempt_scientific_eligible": attempt_scientific,
            "scientific_eligible": scientific_eligible,
            "bound_raw_artifacts_validated": bool(validate_bound_raw),
        }
        complete_groups.append(record)
        final_states[identity] = {"kind": "complete", **record}

    return final_states, complete_groups, legacy_pairs, rebuilt_pairs


def _validate_temporary_identity_files(
    temporary: Path,
    *,
    identity: tuple[str, int],
    validate_bound_raw: bool,
    registry: _IdentityRegistry,
) -> tuple[list[str], list[str], bool]:
    branches_present: list[str] = []
    completed_branch_manifests: list[str] = []
    for entry in sorted(temporary.iterdir(), key=lambda item: item.name):
        if not entry.is_dir() or entry.name == "_branch_failures":
            continue
        if entry.is_symlink():
            raise CollectionProgressError(
                f"Temporary branch may not be a symlink: {entry}"
            )
        branches_present.append(entry.name)
        branch_manifest_path = entry / "branch_manifest.json"
        if not branch_manifest_path.exists():
            continue
        branch_manifest = _read_json_mapping(branch_manifest_path)
        _require_payload_identity(
            branch_manifest,
            task_name=identity[0],
            seed=identity[1],
            path=branch_manifest_path,
            pair_manifest=False,
        )
        branch_id = branch_manifest.get("branch_id")
        if not isinstance(branch_id, str) or not branch_id or branch_id != entry.name:
            raise CollectionProgressError(
                f"Temporary branch_manifest branch_id disagrees with its path: "
                f"{branch_manifest_path}"
            )
        completed_branch_manifests.append(branch_id)

    temporary_pair = temporary / CANONICAL_PAIR_MANIFEST_NAME
    pair_manifest_present = temporary_pair.is_file()
    if pair_manifest_present:
        manifest = _validate_pair_file(
            temporary_pair,
            identity=identity,
            validate_bound_raw=validate_bound_raw,
        )
        if manifest.get("format") != PAIR_FORMAT:
            raise CollectionProgressError(
                f"Temporary collection group contains a legacy pair: {temporary_pair}"
            )
        registry.add_pair_manifest(manifest, identity=identity, path=temporary_pair)
    return branches_present, completed_branch_manifests, pair_manifest_present


def _scan_temporary_groups(
    root: Path,
    inventory: _Inventory,
    *,
    validate_bound_raw: bool,
    registry: _IdentityRegistry,
) -> tuple[dict[tuple[str, int], dict[str, Any]], list[dict[str, Any]]]:
    states: dict[tuple[str, int], dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    for relative_group in inventory.temporary_groups:
        temporary = root / relative_group
        identity = _temporary_path_identity(temporary)
        if identity in states:
            raise CollectionProgressError(
                f"Multiple temporary attempts exist for task/seed {identity}"
            )
        branches, completed_branches, pair_present = _validate_temporary_identity_files(
            temporary,
            identity=identity,
            validate_bound_raw=validate_bound_raw,
            registry=registry,
        )
        record = {
            "task": identity[0],
            "seed": identity[1],
            "relative_path": _relative(temporary, root),
            "branches_present": branches,
            "completed_branch_manifests": completed_branches,
            "pair_manifest_present_but_unpublished": pair_present,
        }
        states[identity] = record
        records.append(record)
    return states, records


def _validate_failure_receipt(
    path: Path,
    *,
    identity: tuple[str, int],
    registry: _IdentityRegistry,
) -> tuple[dict[str, Any], str | None]:
    receipt = _read_json_mapping(path)
    _require_payload_identity(
        receipt,
        task_name=identity[0],
        seed=identity[1],
        path=path,
        pair_manifest=False,
    )
    match = _FAILURE_RECEIPT_RE.fullmatch(path.name)
    attempt_id = receipt.get("attempt_id")
    if (
        match is None
        or not isinstance(attempt_id, str)
        or not attempt_id
        or match.group(1) != attempt_id
    ):
        raise CollectionProgressError(
            f"Failure receipt attempt_id disagrees with its filename: {path}"
        )
    receipt_format = receipt.get("format")
    if receipt_format == LEGACY_FAILURE_RECEIPT_FORMAT:
        if (
            receipt.get("status") != "failed_candidate"
            or receipt.get("complete") is not False
            or receipt.get("scientific_evidence") is not False
            or not isinstance(receipt.get("failed_branch"), str)
            or not receipt["failed_branch"]
            or receipt.get("pair_manifest_written") is not False
            or receipt.get("final_group_created") is not False
        ):
            raise CollectionProgressError(
                f"Invalid v1 historical failure receipt status: {path}"
            )
        registry.add_attempt_id(attempt_id, identity=identity, path=path)
        return receipt, None

    if receipt_format not in {
        CONTEXT_BOUND_FAILURE_RECEIPT_FORMAT,
        FAILURE_RECEIPT_FORMAT,
    }:
        raise CollectionProgressError(f"Unknown failure receipt format: {path}")

    category = receipt.get("failure_category")
    if (
        receipt.get("complete") is not False
        or receipt.get("scientific_evidence") is not False
        or category not in _FAILURE_CATEGORIES
        or not isinstance(receipt.get("failure_stage"), str)
        or not receipt["failure_stage"]
        or not isinstance(receipt.get("failed_branch"), str)
        or not receipt["failed_branch"]
        or receipt.get("pair_manifest_written") is not False
        or receipt.get("final_group_created") is not False
    ):
        raise CollectionProgressError(f"Invalid failure receipt payload: {path}")

    if receipt_format == CONTEXT_BOUND_FAILURE_RECEIPT_FORMAT:
        if (
            receipt.get("status") != "failed_candidate_terminal"
            or receipt.get("resume_terminal") is not True
        ):
            raise CollectionProgressError(
                f"Invalid v2 historical failure disposition: {path}"
            )
    else:
        expected = _FAILURE_DISPOSITIONS[str(category)]
        if (
            receipt.get("status") != expected["status"]
            or receipt.get("resume_terminal") is not expected["resume_terminal"]
            or receipt.get("retry_policy") != expected["retry_policy"]
        ):
            raise CollectionProgressError(
                f"Invalid v3 type-aware failure disposition: {path}"
            )

    registry.add_attempt_id(attempt_id, identity=identity, path=path)
    context = receipt.get("candidate_context")
    if not isinstance(context, Mapping):
        raise CollectionProgressError(
            f"Context-bound failure receipt lacks candidate context: {path}"
        )
    if receipt_format == CONTEXT_BOUND_FAILURE_RECEIPT_FORMAT:
        _validate_historical_v2_candidate_context(
            context, identity=identity, path=path
        )
        return receipt, None

    registry.add_candidate_context(
        context, identity=identity, path=path, normalize=True
    )
    return receipt, str(_FAILURE_DISPOSITIONS[str(category)]["kind"])


def _scan_failure_receipts(
    root: Path,
    inventory: _Inventory,
    *,
    registry: _IdentityRegistry,
) -> tuple[
    dict[str, dict[tuple[str, int], list[tuple[Path, dict[str, Any]]]]],
    dict[str, list[dict[str, Any]]],
    list[dict[str, Any]],
]:
    failures: dict[
        str, dict[tuple[str, int], list[tuple[Path, dict[str, Any]]]]
    ] = {
        "terminal": defaultdict(list),
        "retryable": defaultdict(list),
        "blocking": defaultdict(list),
    }
    historical_receipts: list[dict[str, Any]] = []

    for relative_path, _size, _mtime_ns in inventory.failure_receipts:
        path = root / relative_path
        seed_directory = path.parent
        task_directory = seed_directory.parent
        _require_plain_directory(task_directory, "Failure task directory")
        _require_plain_directory(seed_directory, "Failure seed directory")
        identity = _path_identity(task_directory.name, seed_directory.name, path)
        receipt, disposition = _validate_failure_receipt(
            path, identity=identity, registry=registry
        )
        if disposition is None:
            historical_receipts.append(
                {
                    "task": identity[0],
                    "seed": identity[1],
                    "relative_path": relative_path,
                    "format": receipt.get("format"),
                    "reason": "failure_receipt_v1_or_v2_is_ignored_history",
                }
            )
            continue
        failures[disposition][identity].append((path, receipt))

    records: dict[str, list[dict[str, Any]]] = {
        "terminal": [],
        "retryable": [],
        "blocking": [],
    }
    normalized_states: dict[
        str, dict[tuple[str, int], list[tuple[Path, dict[str, Any]]]]
    ] = {}
    for disposition, disposition_states in failures.items():
        normalized_states[disposition] = dict(disposition_states)
        for identity, receipt_rows in sorted(disposition_states.items()):
            records[disposition].append(
                {
                    "disposition": disposition,
                    "task": identity[0],
                    "seed": identity[1],
                    "receipt_count": len(receipt_rows),
                    "failure_categories": sorted(
                        {
                            str(receipt["failure_category"])
                            for _, receipt in receipt_rows
                        }
                    ),
                    "failure_stages": sorted(
                        {
                            str(receipt["failure_stage"])
                            for _, receipt in receipt_rows
                        }
                    ),
                    "failed_branches": sorted(
                        {
                            str(receipt["failed_branch"])
                            for _, receipt in receipt_rows
                        }
                    ),
                    "receipts": [
                        _relative(path, root) for path, _ in receipt_rows
                    ],
                }
            )
    return normalized_states, records, historical_receipts


def _assert_mutually_exclusive_states(
    final_states: Mapping[tuple[str, int], Any],
    temporary_states: Mapping[tuple[str, int], Any],
    terminal_states: Mapping[tuple[str, int], Any],
    blocking_states: Mapping[tuple[str, int], Any],
) -> None:
    state_sets = {
        "final": set(final_states),
        "temporary": set(temporary_states),
        "terminal_failure": set(terminal_states),
        "blocking_failure": set(blocking_states),
    }
    conflicts: dict[tuple[str, int], list[str]] = defaultdict(list)
    for state_name, identities in state_sets.items():
        for identity in identities:
            conflicts[identity].append(state_name)
    contradictory = {
        identity: states
        for identity, states in conflicts.items()
        if len(states) > 1
    }
    if contradictory:
        raise CollectionProgressError(
            f"Task/seed appears in contradictory collection states: {contradictory}"
        )


def _ordered_tasks(
    registry: _IdentityRegistry,
    *,
    observed_tasks: set[str],
) -> tuple[list[str], str]:
    if registry.task_scope is not None:
        declared = list(registry.task_scope)
        extras = sorted(observed_tasks - set(declared))
        return declared + extras, (
            "candidate_context"
            if not extras
            else "candidate_context_with_ignored_artifact_tasks"
        )
    if observed_tasks:
        primary = [task for task in PRIMARY_SCIENTIFIC_TASKS if task in observed_tasks]
        extras = sorted(observed_tasks - set(primary))
        return primary + extras, "observed_artifacts"
    return list(PRIMARY_SCIENTIFIC_TASKS), "primary_scientific_default"


def _task_summaries(
    tasks: Sequence[str],
    *,
    complete_groups: Sequence[Mapping[str, Any]],
    terminal_failures: Sequence[Mapping[str, Any]],
    retryable_failures: Sequence[Mapping[str, Any]],
    blocking_failures: Sequence[Mapping[str, Any]],
    in_progress_groups: Sequence[Mapping[str, Any]],
    legacy_pairs: Sequence[Mapping[str, Any]],
    rebuilt_pairs: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    for task in tasks:
        complete = [row for row in complete_groups if row["task"] == task]
        scientific = [row for row in complete if row["scientific_eligible"] is True]
        primary_ineligible = [
            row for row in complete if row["primary_causal_eligible"] is False
        ]
        provenance_ineligible = [
            row
            for row in complete
            if row["primary_causal_eligible"] is True
            and row["attempt_scientific_eligible"] is False
        ]
        terminal = [row for row in terminal_failures if row["task"] == task]
        retryable = [row for row in retryable_failures if row["task"] == task]
        blocking = [row for row in blocking_failures if row["task"] == task]
        failures = terminal + retryable + blocking
        in_progress = [row for row in in_progress_groups if row["task"] == task]
        category_seeds: dict[str, list[int]] = {}
        for category in _FAILURE_CATEGORIES:
            seeds = sorted(
                int(row["seed"])
                for row in failures
                if category in row["failure_categories"]
            )
            if seeds:
                category_seeds[category] = seeds
        summaries[task] = {
            "complete": len(complete),
            "complete_seeds": sorted(int(row["seed"]) for row in complete),
            "scientific_eligible": len(scientific),
            "scientific_eligible_seeds": sorted(
                int(row["seed"]) for row in scientific
            ),
            "scientific_ineligible": len(complete) - len(scientific),
            "scientific_ineligible_seeds": sorted(
                int(row["seed"])
                for row in complete
                if row["scientific_eligible"] is False
            ),
            "primary_ineligible": len(primary_ineligible),
            "primary_ineligible_seeds": sorted(
                int(row["seed"]) for row in primary_ineligible
            ),
            "provenance_ineligible": len(provenance_ineligible),
            "provenance_ineligible_seeds": sorted(
                int(row["seed"]) for row in provenance_ineligible
            ),
            "terminal_failures": len(terminal),
            "terminal_failure_seeds": sorted(
                int(row["seed"]) for row in terminal
            ),
            "terminal_failure_receipts": sum(
                int(row["receipt_count"]) for row in terminal
            ),
            "retryable_failures": len(retryable),
            "retryable_failure_seeds": sorted(
                int(row["seed"]) for row in retryable
            ),
            "retryable_failure_receipts": sum(
                int(row["receipt_count"]) for row in retryable
            ),
            "blocking_failures": len(blocking),
            "blocking_failure_seeds": sorted(
                int(row["seed"]) for row in blocking
            ),
            "blocking_failure_receipts": sum(
                int(row["receipt_count"]) for row in blocking
            ),
            "failure_categories": {
                category: len(seeds)
                for category, seeds in sorted(category_seeds.items())
            },
            "failure_seeds_by_category": dict(sorted(category_seeds.items())),
            "in_progress": len(in_progress),
            "in_progress_seeds": sorted(int(row["seed"]) for row in in_progress),
            "legacy_pairs_ignored": sum(row["task"] == task for row in legacy_pairs),
            "rebuilt_pairs_ignored": sum(row["task"] == task for row in rebuilt_pairs),
        }
    return summaries


def summarize_collection_progress(
    collection_root: str | Path,
    *,
    validate_bound_raw: bool = True,
) -> dict[str, Any]:
    """Return a fail-closed snapshot of one live GeoBind collection root."""

    root = Path(collection_root).expanduser().resolve()
    _require_plain_directory(root, "Collection root")
    initial_inventory = _take_inventory(root)
    registry = _IdentityRegistry()

    final_states, complete_groups, legacy_pairs, rebuilt_pairs = _scan_final_groups(
        root,
        initial_inventory,
        validate_bound_raw=validate_bound_raw,
        registry=registry,
    )
    temporary_states, in_progress_groups = _scan_temporary_groups(
        root,
        initial_inventory,
        validate_bound_raw=validate_bound_raw,
        registry=registry,
    )
    failure_states, failure_records, historical_receipts = _scan_failure_receipts(
        root, initial_inventory, registry=registry
    )
    _assert_mutually_exclusive_states(
        final_states,
        temporary_states,
        failure_states["terminal"],
        failure_states["blocking"],
    )
    terminal_failures = failure_records["terminal"]
    retryable_failures = failure_records["retryable"]
    blocking_failures = failure_records["blocking"]

    final_inventory = _take_inventory(root)
    if final_inventory != initial_inventory:
        raise CollectionProgressError(
            "Collection state changed while it was being scanned; retry for an "
            "atomic snapshot"
        )

    observed_tasks = {
        identity[0]
        for states in (
            final_states,
            temporary_states,
            failure_states["terminal"],
            failure_states["retryable"],
            failure_states["blocking"],
        )
        for identity in states
    }
    observed_tasks.update(initial_inventory.task_directories)
    observed_tasks.update(str(row["task"]) for row in historical_receipts)
    tasks, task_scope_source = _ordered_tasks(
        registry, observed_tasks=observed_tasks
    )
    task_summaries = _task_summaries(
        tasks,
        complete_groups=complete_groups,
        terminal_failures=terminal_failures,
        retryable_failures=retryable_failures,
        blocking_failures=blocking_failures,
        in_progress_groups=in_progress_groups,
        legacy_pairs=legacy_pairs,
        rebuilt_pairs=rebuilt_pairs,
    )

    category_totals: Counter[str] = Counter()
    for row in terminal_failures + retryable_failures + blocking_failures:
        category_totals.update(row["failure_categories"])
    totals = {
        "complete": len(complete_groups),
        "scientific_eligible": sum(
            row["scientific_eligible"] is True for row in complete_groups
        ),
        "scientific_ineligible": sum(
            row["scientific_eligible"] is False for row in complete_groups
        ),
        "primary_ineligible": sum(
            row["primary_causal_eligible"] is False for row in complete_groups
        ),
        "provenance_ineligible": sum(
            row["primary_causal_eligible"] is True
            and row["attempt_scientific_eligible"] is False
            for row in complete_groups
        ),
        "terminal_failures": len(terminal_failures),
        "terminal_failure_receipts": sum(
            int(row["receipt_count"]) for row in terminal_failures
        ),
        "retryable_failures": len(retryable_failures),
        "retryable_failure_receipts": sum(
            int(row["receipt_count"]) for row in retryable_failures
        ),
        "blocking_failures": len(blocking_failures),
        "blocking_failure_receipts": sum(
            int(row["receipt_count"]) for row in blocking_failures
        ),
        "failure_categories": dict(sorted(category_totals.items())),
        "in_progress": len(in_progress_groups),
        "legacy_pairs_ignored": len(legacy_pairs),
        "rebuilt_pairs_ignored": len(rebuilt_pairs),
        "historical_failure_receipts_ignored": len(historical_receipts),
    }
    return {
        "format": PROGRESS_FORMAT,
        "status": "snapshot",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "collection_root": str(root),
        "validation": {
            "canonical_pair_manifest_name": CANONICAL_PAIR_MANIFEST_NAME,
            "pair_manifest_validator": "validate_pair_manifest",
            "bound_raw_artifacts": bool(validate_bound_raw),
            "temporary_groups_count_as_complete": False,
            "legacy_or_rebuilt_pairs_count_as_complete": False,
            "failure_receipt_v1_v2_count_as_scientific_state": False,
            "retryable_failure_history_may_coexist_with_later_state": True,
        },
        "task_scope": {
            "source": task_scope_source,
            "tasks": tasks,
            "primary_scientific_tasks": list(PRIMARY_SCIENTIFIC_TASKS),
        },
        "totals": totals,
        "tasks": task_summaries,
        "complete_groups": sorted(
            complete_groups, key=lambda row: (str(row["task"]), int(row["seed"]))
        ),
        "terminal_failures": terminal_failures,
        "retryable_failures": retryable_failures,
        "blocking_failures": blocking_failures,
        "in_progress_groups": sorted(
            in_progress_groups,
            key=lambda row: (str(row["task"]), int(row["seed"])),
        ),
        "ignored_artifacts": {
            "legacy_pair_manifests": sorted(
                legacy_pairs,
                key=lambda row: (
                    str(row["task"]),
                    int(row["seed"]),
                    str(row["relative_path"]),
                ),
            ),
            "rebuilt_or_noncanonical_pair_manifests": sorted(
                rebuilt_pairs,
                key=lambda row: (
                    str(row["task"]),
                    int(row["seed"]),
                    str(row["relative_path"]),
                ),
            ),
            "historical_failure_receipts": sorted(
                historical_receipts,
                key=lambda row: (
                    str(row["task"]),
                    int(row["seed"]),
                    str(row["relative_path"]),
                ),
            ),
        },
    }


def summarize_geobind_collection_progress(
    collection_root: str | Path,
    *,
    validate_bound_raw: bool = True,
) -> dict[str, Any]:
    """Descriptive alias matching the command name."""

    return summarize_collection_progress(
        collection_root, validate_bound_raw=validate_bound_raw
    )


def atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    """Publish JSON with one same-directory ``os.replace`` operation."""

    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
    )
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--collection-root",
        type=Path,
        required=True,
        help="GeoBind collection directory to scan read-only.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON destination; it is published atomically.",
    )
    raw_group = parser.add_mutually_exclusive_group()
    raw_group.add_argument(
        "--validate-bound-raw",
        dest="validate_bound_raw",
        action="store_true",
        help="Recompute bound raw artifact hashes/contracts (default).",
    )
    raw_group.add_argument(
        "--no-validate-bound-raw",
        "--skip-bound-raw-validation",
        dest="validate_bound_raw",
        action="store_false",
        help="Validate pair manifests but skip expensive bound raw artifact checks.",
    )
    parser.set_defaults(validate_bound_raw=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = summarize_collection_progress(
        args.collection_root,
        validate_bound_raw=bool(args.validate_bound_raw),
    )
    if args.output is not None:
        atomic_write_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
