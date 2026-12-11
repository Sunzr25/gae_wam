#!/usr/bin/env python3
"""Audit RoboTwin expert response to an initial target-layout intervention."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence

import h5py
import numpy as np
from PIL import Image


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
for import_root in (REPOSITORY_ROOT, REPOSITORY_ROOT / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from gae_wam.utils.atomic_io import atomic_json_dump
from scripts.data.generate_robotwin2_matched_interventions import (
    ACTION_HORIZON,
    ALIGNMENT_PROGRESS_BINS,
    ASSIGNMENT_PROVENANCE,
    ATTEMPT_PROVENANCE_FORMAT,
    CAMERA_CAPTURE_PROTOCOL,
    EXPERT_ACTION_OFFSET,
    LEGACY_PAIR_FORMAT,
    NUISANCE_CAPTURE_PROTOCOL,
    PAIR_FORMAT,
    PRIMARY_SCIENTIFIC_TASKS,
    ROLE_SIDECAR_DIRECTORY,
    SCIENTIFIC_SELECTION_POPULATION,
    stable_fingerprint,
    validate_bound_raw_artifacts,
    validate_bound_collection_manifest,
    validate_pair_manifest,
)
from scripts.data.robotwin_role_sidecar import ROLE_SIDECAR_FORMAT


FORMAT = "robotwin2_geobind_initial_state_layout_response_audit_v2"
ACTION_DATASET = "joint_action/vector"
PRIMARY_ESTIMAND = "initial_state_layout_response"
SOURCE_TRAJECTORY_ESTIMAND = "trajectory_total_effect_auxiliary"
TRAJECTORY_ESTIMAND = "trajectory_total_effect"
PRIMARY_KINDS = ("sham_replan", "m_shift", "g_shift")
PHYSICAL_KINDS = ("m_shift", "g_shift")
POSITIVE_SIGNAL_GATE_KINDS = ("m_shift",)
FRAME0_DIAGNOSTIC_KINDS = ("g_shift",)
OPTIONAL_STRESS_KIND = "mirror_lr"
ALL_CHANGED_KINDS = (*PRIMARY_KINDS, OPTIONAL_STRESS_KIND)
MIN_BOOTSTRAP_GROUPS = 8
BOOTSTRAP_RESAMPLES = 10_000
IK_MODE_DOMINANCE_THRESHOLD = 0.8
CANONICAL_DATASET_STATS_SHA256 = (
    "7a02c46cfc8c5e746c0afbe41fca73f723eda34cbc083f8ca54f76d8f7468095"
)
CAMERA_MATRIX_NAMES = ("intrinsic_cv", "extrinsic_cv", "cam2world_gl")
ROBOT_FRAME0_DATASETS = (
    "endpose/left_endpose",
    "endpose/left_gripper",
    "endpose/right_endpose",
    "endpose/right_gripper",
)
LEFT_JOINT_INDICES = tuple(range(0, 6))
RIGHT_JOINT_INDICES = tuple(range(7, 13))
ARM_JOINT_INDICES = (*LEFT_JOINT_INDICES, *RIGHT_JOINT_INDICES)
GRIPPER_INDICES = (6, 13)


@dataclass(frozen=True)
class ResponseRow:
    task_id: str
    shared_base_seed: int
    intervention_kind: str
    estimand: str
    analysis_role: str
    source_estimand: str
    primary_eligible: bool
    primary_ineligibility_reasons: tuple[str, ...]
    event_index: int | None
    phase_index: int | None
    progress_bin: int | None
    sample_pair_uid: str
    base_frame_index: int
    changed_frame_index: int
    action_chunk_crosses_event: bool | None
    base_action_chunk_crosses_event: bool | None
    changed_action_chunk_crosses_event: bool | None
    raw_rms: float
    normalized_rms: float
    arm_raw_rms: float
    gripper_raw_rms: float
    first_step_raw_rms: float
    normalized_dimension_mse: tuple[float, ...]
    normalized_dimension_energy_fraction: tuple[float, ...]
    dominant_dimension: int | None
    max_dimension_energy_fraction: float
    ik_mode_dominated: bool
    left_side_energy_fraction: float
    right_side_energy_fraction: float
    left_joint_energy_fraction: float
    right_joint_energy_fraction: float
    gripper_energy_fraction: float
    sham_adjusted_normalized_rms: float | None
    sham_adjusted_dimension_mse: tuple[float, ...] | None
    sham_adjusted_dimension_energy_fraction: tuple[float, ...] | None
    sham_adjusted_dominant_dimension: int | None
    sham_adjusted_max_dimension_energy_fraction: float | None
    sham_adjusted_ik_mode_dominated: bool | None
    sham_adjusted_left_side_energy_fraction: float | None
    sham_adjusted_right_side_energy_fraction: float | None
    sham_adjusted_left_joint_energy_fraction: float | None
    sham_adjusted_right_joint_energy_fraction: float | None
    sham_adjusted_gripper_energy_fraction: float | None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _bytes_sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _read_dataset_stats_once(path: Path) -> tuple[np.ndarray, str]:
    raw = path.expanduser().resolve().read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    try:
        value = payload["action"]["default"]["global_std"]
    except (KeyError, TypeError) as error:
        raise ValueError(
            "dataset stats must contain action.default.global_std"
        ) from error
    std = np.asarray(value, dtype=np.float64)
    if std.shape != (14,) or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("action.default.global_std must be 14 finite positive values")
    return std, _bytes_sha256(raw)


def _finite_positive_action_std(path: Path) -> np.ndarray:
    """Compatibility helper for callers that only need the validated vector."""

    return _read_dataset_stats_once(path)[0]


def _safe_branch_hdf5(group_root: Path, branch_id: str) -> Path:
    candidate = (group_root / branch_id / "data" / "episode0.hdf5").resolve()
    try:
        candidate.relative_to(group_root.resolve())
    except ValueError as error:
        raise ValueError(f"branch_id escapes its group: {branch_id!r}") from error
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    return candidate


def _load_actions(
    group_root: Path,
    branch_id: str,
    cache: dict[tuple[Path, str], np.ndarray],
) -> np.ndarray:
    key = (group_root.resolve(), branch_id)
    if key in cache:
        return cache[key]
    path = _safe_branch_hdf5(group_root, branch_id)
    with h5py.File(path, "r") as handle:
        if ACTION_DATASET not in handle:
            raise ValueError(f"{path} lacks {ACTION_DATASET}")
        actions = np.asarray(handle[ACTION_DATASET], dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != 14 or not np.isfinite(actions).all():
        raise ValueError(f"{path}:{ACTION_DATASET} must be finite [F,14]")
    cache[key] = actions
    return actions


def _member_chunk(
    group_root: Path,
    member: Mapping[str, Any],
    cache: dict[tuple[Path, str], np.ndarray],
    *,
    require_contract_metadata: bool,
) -> np.ndarray:
    frame = int(member["frame_index"])
    start = frame + EXPERT_ACTION_OFFSET
    stop = start + ACTION_HORIZON
    if frame < 0:
        raise ValueError("frame_index must be non-negative")
    if require_contract_metadata:
        if int(member.get("expert_action_offset", -1)) != EXPERT_ACTION_OFFSET:
            raise ValueError("aligned member has the wrong expert_action_offset")
        if int(member.get("action_chunk_start_frame", -1)) != start:
            raise ValueError("aligned member has the wrong action chunk start")
        if int(member.get("action_chunk_end_exclusive", -1)) != stop:
            raise ValueError("aligned member has the wrong action chunk stop")
        if member.get("action_chunk_complete") is not True:
            raise ValueError("aligned member action chunk is not complete")
    actions = _load_actions(group_root, str(member["branch_id"]), cache)
    declared_frames = member.get("branch_num_role_frames")
    if declared_frames is not None and int(declared_frames) != actions.shape[0]:
        raise ValueError("manifest/HDF5 frame-count mismatch")
    chunk = actions[start:stop]
    if chunk.shape != (ACTION_HORIZON, 14):
        raise ValueError(
            f"incomplete native action target for {member.get('sample_id')}: "
            f"slice [{start}:{stop}] produced {chunk.shape}"
        )
    return chunk


def _rms(value: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(value, dtype=np.float64))))


def _energy_diagnostics(normalized_delta: np.ndarray) -> dict[str, Any]:
    dimension_mse = np.mean(np.square(normalized_delta), axis=0)
    total_energy = float(dimension_mse.sum())
    if total_energy > 0:
        fractions = dimension_mse / total_energy
        dominant = int(np.argmax(fractions))
        max_fraction = float(fractions[dominant])
    else:
        fractions = np.zeros(14, dtype=np.float64)
        dominant = None
        max_fraction = 0.0
    return {
        "dimension_mse": tuple(float(value) for value in dimension_mse),
        "fractions": tuple(float(value) for value in fractions),
        "dominant": dominant,
        "max_fraction": max_fraction,
        "ik_mode_dominated": bool(max_fraction > IK_MODE_DOMINANCE_THRESHOLD),
        "left_side": float(fractions[:7].sum()),
        "right_side": float(fractions[7:].sum()),
        "left_joint": float(fractions[list(LEFT_JOINT_INDICES)].sum()),
        "right_joint": float(fractions[list(RIGHT_JOINT_INDICES)].sum()),
        "gripper": float(fractions[list(GRIPPER_INDICES)].sum()),
    }


def response_row_from_delta(
    *,
    task_id: str,
    shared_base_seed: int,
    intervention_kind: str,
    delta: np.ndarray,
    action_std: np.ndarray,
    estimand: str,
    source_estimand: str,
    primary_eligible: bool,
    primary_ineligibility_reasons: Sequence[str] = (),
    sample_pair_uid: str = "",
    base_frame_index: int = 0,
    changed_frame_index: int = 0,
    event_index: int | None = 0,
    phase_index: int | None = 0,
    progress_bin: int | None = None,
    base_action_chunk_crosses_event: bool | None = None,
    changed_action_chunk_crosses_event: bool | None = None,
    sham_adjusted_delta: np.ndarray | None = None,
) -> ResponseRow:
    """Build one immutable row and all energy diagnostics from a [16,14] delta."""

    delta = np.asarray(delta, dtype=np.float64)
    action_std = np.asarray(action_std, dtype=np.float64)
    if delta.shape != (ACTION_HORIZON, 14) or not np.isfinite(delta).all():
        raise ValueError(f"delta must be finite [{ACTION_HORIZON},14]")
    if action_std.shape != (14,) or np.any(action_std <= 0):
        raise ValueError("action_std must be 14 positive values")
    normalized = delta / action_std[None, :]
    energy = _energy_diagnostics(normalized)
    sham_energy: dict[str, Any] | None = None
    sham_normalized_rms: float | None = None
    if sham_adjusted_delta is not None:
        sham_adjusted_delta = np.asarray(sham_adjusted_delta, dtype=np.float64)
        if sham_adjusted_delta.shape != (ACTION_HORIZON, 14) or not np.isfinite(
            sham_adjusted_delta
        ).all():
            raise ValueError(
                f"sham_adjusted_delta must be finite [{ACTION_HORIZON},14]"
            )
        sham_normalized = sham_adjusted_delta / action_std[None, :]
        sham_normalized_rms = _rms(sham_normalized)
        sham_energy = _energy_diagnostics(sham_normalized)
    crosses = (
        None
        if base_action_chunk_crosses_event is None
        or changed_action_chunk_crosses_event is None
        else bool(
            base_action_chunk_crosses_event
            or changed_action_chunk_crosses_event
        )
    )
    return ResponseRow(
        task_id=str(task_id),
        shared_base_seed=int(shared_base_seed),
        intervention_kind=str(intervention_kind),
        estimand=str(estimand),
        analysis_role=(
            "stress"
            if estimand == PRIMARY_ESTIMAND
            and intervention_kind == OPTIONAL_STRESS_KIND
            else "primary"
            if estimand == PRIMARY_ESTIMAND
            else "auxiliary"
        ),
        source_estimand=str(source_estimand),
        primary_eligible=bool(primary_eligible),
        primary_ineligibility_reasons=tuple(primary_ineligibility_reasons),
        event_index=event_index,
        phase_index=phase_index,
        progress_bin=progress_bin,
        sample_pair_uid=str(sample_pair_uid),
        base_frame_index=int(base_frame_index),
        changed_frame_index=int(changed_frame_index),
        action_chunk_crosses_event=crosses,
        base_action_chunk_crosses_event=base_action_chunk_crosses_event,
        changed_action_chunk_crosses_event=changed_action_chunk_crosses_event,
        raw_rms=_rms(delta),
        normalized_rms=_rms(normalized),
        arm_raw_rms=_rms(delta[:, ARM_JOINT_INDICES]),
        gripper_raw_rms=_rms(delta[:, GRIPPER_INDICES]),
        first_step_raw_rms=_rms(delta[0]),
        normalized_dimension_mse=energy["dimension_mse"],
        normalized_dimension_energy_fraction=energy["fractions"],
        dominant_dimension=energy["dominant"],
        max_dimension_energy_fraction=energy["max_fraction"],
        ik_mode_dominated=energy["ik_mode_dominated"],
        left_side_energy_fraction=energy["left_side"],
        right_side_energy_fraction=energy["right_side"],
        left_joint_energy_fraction=energy["left_joint"],
        right_joint_energy_fraction=energy["right_joint"],
        gripper_energy_fraction=energy["gripper"],
        sham_adjusted_normalized_rms=sham_normalized_rms,
        sham_adjusted_dimension_mse=(
            None if sham_energy is None else sham_energy["dimension_mse"]
        ),
        sham_adjusted_dimension_energy_fraction=(
            None if sham_energy is None else sham_energy["fractions"]
        ),
        sham_adjusted_dominant_dimension=(
            None if sham_energy is None else sham_energy["dominant"]
        ),
        sham_adjusted_max_dimension_energy_fraction=(
            None if sham_energy is None else sham_energy["max_fraction"]
        ),
        sham_adjusted_ik_mode_dominated=(
            None if sham_energy is None else sham_energy["ik_mode_dominated"]
        ),
        sham_adjusted_left_side_energy_fraction=(
            None if sham_energy is None else sham_energy["left_side"]
        ),
        sham_adjusted_right_side_energy_fraction=(
            None if sham_energy is None else sham_energy["right_side"]
        ),
        sham_adjusted_left_joint_energy_fraction=(
            None if sham_energy is None else sham_energy["left_joint"]
        ),
        sham_adjusted_right_joint_energy_fraction=(
            None if sham_energy is None else sham_energy["right_joint"]
        ),
        sham_adjusted_gripper_energy_fraction=(
            None if sham_energy is None else sham_energy["gripper"]
        ),
    )


def _encoded_rgb_bytes(value: Any) -> bytes:
    if isinstance(value, (bytes, bytearray, np.bytes_)):
        return bytes(value)
    array = np.asarray(value)
    if array.dtype == np.uint8 and array.ndim == 1:
        return array.tobytes()
    raise TypeError(f"Unsupported encoded RGB storage: dtype={array.dtype}, shape={array.shape}")


def _decode_rgb_shape(value: bytes) -> tuple[int, int, int]:
    with Image.open(BytesIO(value)) as image:
        image.load()
        width, height = image.size
        if width <= 0 or height <= 0:
            raise ValueError("decoded RGB has an empty spatial shape")
        return int(height), int(width), 3


def _frame0_hdf5_record(path: Path) -> dict[str, Any]:
    """Read only audit-critical frame0 data; no rollout or simulator import."""

    with h5py.File(path, "r") as handle:
        if ACTION_DATASET not in handle or handle[ACTION_DATASET].shape[0] < 17:
            raise ValueError(f"{path} lacks a complete frame0 expert target")
        policy_state = np.asarray(handle[ACTION_DATASET][0], dtype=np.float64)
        if policy_state.shape != (14,) or not np.isfinite(policy_state).all():
            raise ValueError(f"{path} has invalid {ACTION_DATASET}[0]")
        if "observation" not in handle:
            raise ValueError(f"{path} lacks observation cameras")
        camera_names = sorted(
            name
            for name, group in handle["observation"].items()
            if isinstance(group, h5py.Group) and "rgb" in group
        )
        if not camera_names:
            raise ValueError(f"{path} contains no frame0 RGB camera")
        cameras: dict[str, Any] = {}
        for camera_name in camera_names:
            group = handle[f"observation/{camera_name}"]
            missing = [name for name in CAMERA_MATRIX_NAMES if name not in group]
            if missing:
                raise ValueError(f"{path}:{camera_name} lacks camera matrices {missing}")
            if group["rgb"].shape[0] <= 0:
                raise ValueError(f"{path}:{camera_name} has no RGB frame0")
            encoded = _encoded_rgb_bytes(group["rgb"][0])
            shape = _decode_rgb_shape(encoded)
            matrices = {
                name: np.asarray(group[name][0], dtype=np.float64)
                for name in CAMERA_MATRIX_NAMES
            }
            expected_shapes = {
                "intrinsic_cv": (3, 3),
                "extrinsic_cv": (3, 4),
                "cam2world_gl": (4, 4),
            }
            if any(
                matrices[name].shape != expected_shapes[name]
                or not np.isfinite(matrices[name]).all()
                for name in CAMERA_MATRIX_NAMES
            ):
                raise ValueError(f"{path}:{camera_name} has invalid frame0 K/T")
            cameras[camera_name] = {
                "rgb_sha256": _bytes_sha256(encoded),
                "rgb_decoded_shape": shape,
                "matrices": matrices,
            }
        robot: dict[str, np.ndarray] = {}
        for dataset in ROBOT_FRAME0_DATASETS:
            if dataset not in handle or handle[dataset].shape[0] <= 0:
                raise ValueError(f"{path} lacks frame0 robot nuisance dataset {dataset}")
            value = np.asarray(handle[dataset][0], dtype=np.float64)
            if not np.isfinite(value).all():
                raise ValueError(f"{path}:{dataset}[0] is non-finite")
            robot[dataset] = value
    return {
        "path": str(path),
        "policy_state": policy_state,
        "cameras": cameras,
        "robot": robot,
    }


def _max_abs_difference(left: np.ndarray, right: np.ndarray) -> float | None:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.shape != right.shape:
        return None
    return float(np.max(np.abs(left - right))) if left.size else 0.0


def _scientific_manifest_contract(
    manifest_path: Path, manifest: Mapping[str, Any]
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if manifest_path.name != "pair_manifest.json":
        reasons.append("scientific_manifest_must_be_canonical_pair_manifest_json")
    if manifest.get("format") != PAIR_FORMAT:
        reasons.append("scientific_manifest_format_is_not_v2")
    if manifest.get("assignment_provenance") != ASSIGNMENT_PROVENANCE:
        reasons.append("scientific_assignment_provenance_is_not_role_sidecar_v2")
    if manifest.get("primary_causal_eligible") is not True:
        reasons.append("frame0_core_action_chunk_crosses_official_move_event")
    attempt = manifest.get("attempt_provenance")
    if (
        not isinstance(attempt, Mapping)
        or attempt.get("format") != ATTEMPT_PROVENANCE_FORMAT
        or attempt.get("mode") != "fresh_collection"
        or attempt.get("development_retry_terminal_failure_override") is not False
        or attempt.get("prior_terminal_failure_receipts") != []
        or attempt.get("scientific_eligible") is not True
    ):
        reasons.append("collection_attempt_is_development_retry_or_rebuild")
    sidecar = manifest.get("role_sidecar_contract")
    if not isinstance(sidecar, Mapping):
        reasons.append("role_sidecar_v2_contract_missing")
    else:
        if sidecar.get("format") != ROLE_SIDECAR_FORMAT:
            reasons.append("role_sidecar_format_is_not_v2")
        if sidecar.get("directory") != ROLE_SIDECAR_DIRECTORY:
            reasons.append("role_sidecar_directory_is_not_v2")
    branches = [manifest.get("base"), manifest.get("sham")]
    variants = manifest.get("variants")
    if isinstance(variants, list):
        branches.extend(variants)
    else:
        reasons.append("variant_branch_payloads_missing")
    for branch in branches:
        if not isinstance(branch, Mapping):
            reasons.append("invalid_branch_payload")
            continue
        branch_id = str(branch.get("branch_id", "<unknown>"))
        if branch.get("nuisance_capture_protocol") != NUISANCE_CAPTURE_PROTOCOL:
            reasons.append(f"{branch_id}:full_nuisance_capture_protocol_missing")
            continue
        for stage in ("pre_operation", "post_settle"):
            snapshot = branch.get(f"{stage}_nuisance_snapshot")
            fingerprint = branch.get(f"{stage}_nuisance_fingerprint")
            if not isinstance(snapshot, Mapping):
                reasons.append(f"{branch_id}:{stage}_full_nuisance_snapshot_missing")
            elif (
                not isinstance(fingerprint, str)
                or len(fingerprint) != 64
                or stable_fingerprint(snapshot) != fingerprint
            ):
                reasons.append(f"{branch_id}:{stage}_full_nuisance_hash_invalid")
    if manifest.get("format") == PAIR_FORMAT:
        try:
            validate_bound_raw_artifacts(manifest_path.resolve().parent, manifest)
        except Exception as error:
            reasons.append(
                "raw_artifact_hash_or_schema_validation_failed:"
                f"{type(error).__name__}:{error}"
            )
    return not reasons, reasons


def _branch_payloads(manifest: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    payloads: dict[str, Mapping[str, Any]] = {}
    candidates = [manifest.get("base"), manifest.get("sham")]
    variants = manifest.get("variants")
    if isinstance(variants, list):
        candidates.extend(variants)
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            continue
        branch_id = str(candidate.get("branch_id", ""))
        if not branch_id or branch_id in payloads:
            raise ValueError(f"invalid or duplicate branch payload {branch_id!r}")
        payloads[branch_id] = candidate
    return payloads


def _frame0_observation_validation(
    manifest: Mapping[str, Any], group_root: Path, *, scientific_contract: bool
) -> dict[str, Any]:
    """Cross-check bound simulator nuisance state against persisted frame0 HDF5."""

    payloads = _branch_payloads(manifest)
    records = {
        branch_id: _frame0_hdf5_record(_safe_branch_hdf5(group_root, branch_id))
        for branch_id in payloads
    }
    base_id = str(manifest["base"]["branch_id"])
    base = records[base_id]
    pair_by_kind = {
        str(pair["intervention_kind"]): pair
        for pair in manifest.get("pairs", [])
        if isinstance(pair, Mapping)
    }
    per_kind: dict[str, Any] = {}
    all_core_valid = True
    for kind in ALL_CHANGED_KINDS:
        pair = pair_by_kind.get(kind)
        if pair is None:
            if kind != OPTIONAL_STRESS_KIND:
                all_core_valid = False
            continue
        members = pair.get("members")
        if not isinstance(members, list) or len(members) != 2:
            raise ValueError(f"{kind} pair lacks two branch members")
        changed_member = next(
            (member for member in members if member.get("intervention_kind") == kind),
            None,
        )
        if not isinstance(changed_member, Mapping):
            raise ValueError(f"{kind} pair has no changed branch member")
        changed_id = str(changed_member["branch_id"])
        changed = records[changed_id]
        reasons: list[str] = []
        base_cameras = set(base["cameras"])
        changed_cameras = set(changed["cameras"])
        camera_max_abs: dict[str, dict[str, float | None]] = {}
        rgb_shape_match = base_cameras == changed_cameras
        rgb_hash_differs = False
        if base_cameras != changed_cameras:
            reasons.append("frame0_camera_set_mismatch")
        for camera_name in sorted(base_cameras & changed_cameras):
            base_camera = base["cameras"][camera_name]
            changed_camera = changed["cameras"][camera_name]
            if base_camera["rgb_decoded_shape"] != changed_camera["rgb_decoded_shape"]:
                rgb_shape_match = False
                reasons.append(f"{camera_name}:frame0_rgb_shape_mismatch")
            if base_camera["rgb_sha256"] != changed_camera["rgb_sha256"]:
                rgb_hash_differs = True
            camera_max_abs[camera_name] = {}
            for matrix_name in CAMERA_MATRIX_NAMES:
                difference = _max_abs_difference(
                    base_camera["matrices"][matrix_name],
                    changed_camera["matrices"][matrix_name],
                )
                camera_max_abs[camera_name][matrix_name] = difference
                if difference is None or difference > 1e-6:
                    reasons.append(f"{camera_name}:{matrix_name}_mismatch")
        if kind == "sham_replan" and rgb_hash_differs:
            reasons.append("sham_frame0_rgb_bytes_differ")
        if kind in PHYSICAL_KINDS and not rgb_hash_differs:
            reasons.append("physical_intervention_not_rgb_observable_at_frame0")
        policy_state_max_abs = _max_abs_difference(
            base["policy_state"], changed["policy_state"]
        )
        if policy_state_max_abs is None or policy_state_max_abs > 1e-8:
            reasons.append("frame0_policy_state_mismatch")
        robot_max_abs: dict[str, float | None] = {}
        for dataset in ROBOT_FRAME0_DATASETS:
            difference = _max_abs_difference(
                base["robot"][dataset], changed["robot"][dataset]
            )
            robot_max_abs[dataset] = difference
            if difference is None or difference > 1e-8:
                reasons.append(f"frame0_robot_nuisance_mismatch:{dataset}")

        full_nuisance_bound = False
        nuisance_audit = pair.get("nuisance_diff_audit")
        if scientific_contract:
            if not isinstance(nuisance_audit, Mapping):
                reasons.append("nuisance_diff_audit_missing")
            elif (
                nuisance_audit.get("passed") is not True
                or nuisance_audit.get("pre_operation_exact_match") is not True
                or nuisance_audit.get("undeclared_actor_changes") != []
            ):
                reasons.append("nuisance_diff_audit_failed")
            else:
                full_nuisance_bound = True

            base_snapshot = manifest["base"].get("post_settle_nuisance_snapshot")
            changed_snapshot = payloads[changed_id].get(
                "post_settle_nuisance_snapshot"
            )
            if not isinstance(base_snapshot, Mapping) or not isinstance(
                changed_snapshot, Mapping
            ):
                reasons.append("post_settle_full_nuisance_snapshot_missing")
            else:
                for branch_label, snapshot, record in (
                    ("base", base_snapshot, base),
                    (changed_id, changed_snapshot, changed),
                ):
                    cameras = snapshot.get("cameras")
                    if not isinstance(cameras, Mapping) or set(cameras) != set(
                        record["cameras"]
                    ):
                        reasons.append(f"{branch_label}:snapshot_camera_set_mismatch")
                        continue
                    for camera_name in sorted(cameras):
                        for matrix_name in CAMERA_MATRIX_NAMES:
                            difference = _max_abs_difference(
                                np.asarray(cameras[camera_name][matrix_name]),
                                record["cameras"][camera_name]["matrices"][matrix_name],
                            )
                            if difference is None or difference > 2e-6:
                                reasons.append(
                                    f"{branch_label}:{camera_name}:{matrix_name}_snapshot_hdf5_mismatch"
                                )
                    robot_snapshot = snapshot.get("robot")
                    if not isinstance(robot_snapshot, Mapping) or any(
                        np.asarray(robot_snapshot.get(side, {}).get("qpos", [])).size
                        == 0
                        for side in ("left", "right")
                    ):
                        reasons.append(f"{branch_label}:full_robot_qpos_missing")
        else:
            reasons.append("full_nuisance_snapshot_unavailable_in_development_v1")

        status = (
            "valid"
            if not reasons
            else (
                "unavailable"
                if any("unavailable" in reason or "missing" in reason for reason in reasons)
                else "invalid"
            )
        )
        if kind in PRIMARY_KINDS and reasons:
            all_core_valid = False
        per_kind[kind] = {
            "status": status,
            "scientific_valid": not reasons,
            "reasons": sorted(set(reasons)),
            "base_branch_id": base_id,
            "changed_branch_id": changed_id,
            "rgb": {
                "all_cameras_present_and_decodable": True,
                "shape_match": rgb_shape_match,
                "hash_differs_from_base": rgb_hash_differs,
                "physical_rgb_equality_required": False,
                "sham_rgb_equality_required": kind == "sham_replan",
                "decoded_shapes": {
                    camera_name: list(changed["cameras"][camera_name]["rgb_decoded_shape"])
                    for camera_name in sorted(changed_cameras)
                },
            },
            "camera_matrix_max_abs_difference": camera_max_abs,
            "policy_state_joint_action_vector_0_max_abs_difference": (
                policy_state_max_abs
            ),
            "eef_gripper_max_abs_difference": robot_max_abs,
            "full_nuisance_snapshot_bound": full_nuisance_bound,
        }
    return {
        "status": "valid" if all_core_valid else "invalid_or_unavailable",
        "scientific_valid": all_core_valid,
        "frame_index": 0,
        "policy_state_crosscheck": f"{ACTION_DATASET}[0]",
        "physical_rgb_bytes_may_differ": True,
        "per_kind": per_kind,
    }


def _sorted_members(sample: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    members = sample.get("members")
    if not isinstance(members, list) or len(members) != 2:
        raise ValueError("every response sample must contain exactly two members")
    base, changed = sorted(members, key=lambda item: int(item["pair_member"]))
    if str(base.get("intervention_kind")) != "base":
        raise ValueError("pair member 0 must be the base branch")
    if str(changed.get("intervention_kind")) != str(sample["intervention_kind"]):
        raise ValueError("pair member 1 intervention disagrees with its pair")
    return base, changed


def _event_crossing(member: Mapping[str, Any]) -> bool | None:
    value = member.get("action_chunk_crosses_event")
    return bool(value) if isinstance(value, (bool, np.bool_)) else None


def _primary_sample_rows(
    manifest: Mapping[str, Any],
    *,
    group_root: Path,
    action_std: np.ndarray,
    action_cache: dict[tuple[Path, str], np.ndarray],
    scientific_contract: bool,
    observation_validation: Mapping[str, Any],
) -> list[ResponseRow]:
    explicit = [
        sample
        for sample in manifest.get("aligned_samples", [])
        if isinstance(sample, Mapping)
        and sample.get("estimand") == PRIMARY_ESTIMAND
    ]
    manifest_is_v2 = manifest.get("format") == PAIR_FORMAT
    if manifest_is_v2:
        by_kind = defaultdict(list)
        for sample in explicit:
            by_kind[str(sample.get("intervention_kind"))].append(sample)
        expected = {
            str(pair["intervention_kind"])
            for pair in manifest.get("pairs", [])
            if isinstance(pair, Mapping)
        }
        if any(len(by_kind[kind]) != 1 for kind in expected):
            raise ValueError(
                "Scientific v2 requires exactly one explicit frame0 initial-response "
                "sample for every completed branch pair"
            )
        primary_samples: list[Mapping[str, Any]] = explicit
    else:


        primary_samples = []
        for pair in manifest.get("pairs", []):
            if not isinstance(pair, Mapping):
                continue
            members = []
            for member in pair.get("members", []):
                member = dict(member)
                member["frame_index"] = 0
                members.append(member)
            primary_samples.append(
                {
                    "estimand": PRIMARY_ESTIMAND,
                    "anchor_stage": "legacy_hdf5_frame0_reconstruction",
                    "primary_eligible": False,
                    "intervention_kind": pair["intervention_kind"],
                    "sample_pair_uid": f"{pair.get('pair_uid', pair.get('branch_pair_uid'))}:frame0-development",
                    "event_index": 0,
                    "phase_index": 0,
                    "progress_bin": None,
                    "members": members,
                }
            )

    prepared: list[
        tuple[
            Mapping[str, Any],
            Mapping[str, Any],
            Mapping[str, Any],
            np.ndarray,
            np.ndarray,
        ]
    ] = []
    changed_chunk_by_kind: dict[str, np.ndarray] = {}
    for sample in primary_samples:
        kind = str(sample["intervention_kind"])
        base, changed = _sorted_members(sample)
        base_frame = int(base["frame_index"])
        changed_frame = int(changed["frame_index"])
        if base_frame != 0 or changed_frame != 0:
            raise ValueError(
                f"{PRIMARY_ESTIMAND} must compare branch frame_index==0, got "
                f"{base_frame}/{changed_frame}"
            )
        base_chunk = _member_chunk(
            group_root,
            base,
            action_cache,
            require_contract_metadata=manifest_is_v2,
        )
        changed_chunk = _member_chunk(
            group_root,
            changed,
            action_cache,
            require_contract_metadata=manifest_is_v2,
        )
        changed_chunk_by_kind[kind] = changed_chunk
        prepared.append((sample, base, changed, base_chunk, changed_chunk))

    sham_chunk = changed_chunk_by_kind.get("sham_replan")
    rows: list[ResponseRow] = []
    for sample, base, changed, base_chunk, changed_chunk in prepared:
        kind = str(sample["intervention_kind"])
        base_frame = int(base["frame_index"])
        changed_frame = int(changed["frame_index"])
        reasons: list[str] = []
        source_eligible = sample.get("primary_eligible") is True
        if _event_crossing(base) is True or _event_crossing(changed) is True:
            reasons.append("frame0_action_chunk_crosses_official_move_event")
        if kind == OPTIONAL_STRESS_KIND:
            reasons.append("actor_x_stress_is_not_a_primary_estimand")
        if str(manifest["task_name"]) == "scan_object" and kind == "g_shift":
            reasons.append("scan_object_virtual_g_shift_is_not_rgb_observable")
        if kind not in PRIMARY_KINDS:
            reasons.append("intervention_kind_is_not_primary")
        if str(manifest["task_name"]) not in PRIMARY_SCIENTIFIC_TASKS:
            reasons.append("task_is_not_in_primary_scientific_benchmark")
        if not scientific_contract:
            reasons.append("manifest_is_not_canonical_scientific_v2")
        validation = observation_validation.get("per_kind", {}).get(kind, {})
        if validation.get("scientific_valid") is not True:
            reasons.extend(validation.get("reasons", ["frame0_validation_unavailable"]))
        if manifest_is_v2 and not source_eligible:
            reasons.append("collector_marks_sample_primary_ineligible")
        if kind in PHYSICAL_KINDS and sham_chunk is None:
            reasons.append("matched_sham_frame0_action_chunk_missing")
        rows.append(
            response_row_from_delta(
                task_id=str(manifest["task_name"]),
                shared_base_seed=int(manifest["shared_base_seed"]),
                intervention_kind=kind,
                delta=changed_chunk - base_chunk,
                action_std=action_std,
                estimand=PRIMARY_ESTIMAND,
                source_estimand=str(sample.get("estimand", PRIMARY_ESTIMAND)),
                primary_eligible=not reasons,
                primary_ineligibility_reasons=sorted(set(reasons)),
                sample_pair_uid=str(sample["sample_pair_uid"]),
                base_frame_index=base_frame,
                changed_frame_index=changed_frame,
                event_index=int(sample.get("event_index", 0)),
                phase_index=int(sample.get("phase_index", 0)),
                progress_bin=(
                    None
                    if sample.get("progress_bin") is None
                    else int(sample["progress_bin"])
                ),
                base_action_chunk_crosses_event=_event_crossing(base),
                changed_action_chunk_crosses_event=_event_crossing(changed),
                sham_adjusted_delta=(
                    changed_chunk - sham_chunk
                    if kind in PHYSICAL_KINDS and sham_chunk is not None
                    else None
                ),
            )
        )
    return rows


def _trajectory_rows(
    manifest: Mapping[str, Any],
    *,
    group_root: Path,
    action_std: np.ndarray,
    action_cache: dict[tuple[Path, str], np.ndarray],
) -> list[ResponseRow]:
    rows: list[ResponseRow] = []
    manifest_is_v2 = manifest.get("format") == PAIR_FORMAT
    for sample in manifest.get("aligned_samples", []):
        if not isinstance(sample, Mapping):
            continue
        source_estimand = sample.get("estimand")
        if source_estimand == PRIMARY_ESTIMAND:
            continue
        if manifest_is_v2 and source_estimand != SOURCE_TRAJECTORY_ESTIMAND:
            raise ValueError(f"v2 aligned sample has unknown estimand {source_estimand!r}")
        base, changed = _sorted_members(sample)
        base_chunk = _member_chunk(
            group_root, base, action_cache, require_contract_metadata=True
        )
        changed_chunk = _member_chunk(
            group_root, changed, action_cache, require_contract_metadata=True
        )
        base_crosses = _event_crossing(base)
        changed_crosses = _event_crossing(changed)
        if manifest_is_v2 and (base_crosses is None or changed_crosses is None):
            raise ValueError("v2 trajectory row lacks action_chunk_crosses_event")
        rows.append(
            response_row_from_delta(
                task_id=str(manifest["task_name"]),
                shared_base_seed=int(manifest["shared_base_seed"]),
                intervention_kind=str(sample["intervention_kind"]),
                delta=changed_chunk - base_chunk,
                action_std=action_std,
                estimand=TRAJECTORY_ESTIMAND,
                source_estimand=(
                    str(source_estimand)
                    if source_estimand is not None
                    else "legacy_semantic_progress_alignment"
                ),
                primary_eligible=False,
                primary_ineligibility_reasons=(
                    "post_treatment_trajectory_divergence",
                    "not_a_local_action_jacobian",
                ),
                sample_pair_uid=str(sample["sample_pair_uid"]),
                base_frame_index=int(base["frame_index"]),
                changed_frame_index=int(changed["frame_index"]),
                event_index=int(sample["event_index"]),
                phase_index=int(sample["phase_index"]),
                progress_bin=int(sample["progress_bin"]),
                base_action_chunk_crosses_event=base_crosses,
                changed_action_chunk_crosses_event=changed_crosses,
            )
        )
    return rows


def _rows_from_manifest(
    manifest_path: Path,
    *,
    action_std: np.ndarray,
    action_cache: dict[tuple[Path, str], np.ndarray],
    development_allow_v1: bool,
) -> tuple[dict[str, Any], list[ResponseRow], list[ResponseRow], dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_pair_manifest(manifest)
    is_v1 = manifest.get("format") == LEGACY_PAIR_FORMAT
    if is_v1 and not development_allow_v1:
        raise ValueError(
            "Legacy v1 pair manifests are development-only; pass "
            "--development-allow-v1 explicitly to audit them"
        )
    scientific_contract, contract_reasons = _scientific_manifest_contract(
        manifest_path, manifest
    )
    group_root = manifest_path.resolve().parent
    observation_validation = _frame0_observation_validation(
        manifest, group_root, scientific_contract=scientific_contract
    )
    primary_rows = _primary_sample_rows(
        manifest,
        group_root=group_root,
        action_std=action_std,
        action_cache=action_cache,
        scientific_contract=scientific_contract,
        observation_validation=observation_validation,
    )
    trajectory_rows = _trajectory_rows(
        manifest,
        group_root=group_root,
        action_std=action_std,
        action_cache=action_cache,
    )
    contract = {
        "scientific_canonical": scientific_contract,
        "scientific_contract_reasons": contract_reasons,
        "frame0_observation_validation": observation_validation,
    }
    return manifest, primary_rows, trajectory_rows, contract


def _distribution(values: Iterable[float]) -> dict[str, float | int | None]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {"count": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def _aggregate_energy(
    rows: Sequence[ResponseRow], *, sham_adjusted: bool = False
) -> dict[str, Any]:
    energy_definition = (
        "energy_of_action_kind_minus_action_sham_at_frame0"
        if sham_adjusted
        else "energy_of_action_changed_minus_action_base"
    )
    if not rows:
        return {
            "available": False,
            "definition": energy_definition,
            "normalized_dimension_energy_fraction": [None] * 14,
            "dominant_dimension": None,
            "max_dimension_energy_fraction": None,
            "ik_mode_dominated": None,
            "ik_mode_dominated_group_fraction": None,
            "left_side_energy_fraction": None,
            "right_side_energy_fraction": None,
            "left_joint_energy_fraction": None,
            "right_joint_energy_fraction": None,
            "gripper_energy_fraction": None,
        }
    if sham_adjusted and any(row.sham_adjusted_dimension_mse is None for row in rows):
        return {
            "available": False,
            "reason": "matched_sham_action_tensor_unavailable",
            "definition": energy_definition,
            "normalized_dimension_energy_fraction": [None] * 14,
            "dominant_dimension": None,
            "max_dimension_energy_fraction": None,
            "ik_mode_dominated": None,
            "ik_mode_dominated_group_fraction": None,
            "left_side_energy_fraction": None,
            "right_side_energy_fraction": None,
            "left_joint_energy_fraction": None,
            "right_joint_energy_fraction": None,
            "gripper_energy_fraction": None,
        }
    dimension_mse = np.asarray(
        [
            row.sham_adjusted_dimension_mse
            if sham_adjusted
            else row.normalized_dimension_mse
            for row in rows
        ],
        dtype=np.float64,
    ).sum(axis=0)
    total = float(dimension_mse.sum())
    fractions = dimension_mse / total if total > 0 else np.zeros(14)
    dominant = int(np.argmax(fractions)) if total > 0 else None
    max_fraction = float(fractions[dominant]) if dominant is not None else 0.0
    return {
        "available": True,
        "definition": energy_definition,
        "normalized_dimension_energy_fraction": [float(value) for value in fractions],
        "dominant_dimension": dominant,
        "max_dimension_energy_fraction": max_fraction,
        "ik_mode_dominance_threshold": IK_MODE_DOMINANCE_THRESHOLD,
        "ik_mode_dominated": bool(max_fraction > IK_MODE_DOMINANCE_THRESHOLD),
        "ik_mode_dominated_group_fraction": float(
            np.mean(
                [
                    row.sham_adjusted_ik_mode_dominated
                    if sham_adjusted
                    else row.ik_mode_dominated
                    for row in rows
                ]
            )
        ),
        "left_side_energy_fraction": float(fractions[:7].sum()),
        "right_side_energy_fraction": float(fractions[7:].sum()),
        "left_joint_energy_fraction": float(
            fractions[list(LEFT_JOINT_INDICES)].sum()
        ),
        "right_joint_energy_fraction": float(
            fractions[list(RIGHT_JOINT_INDICES)].sum()
        ),
        "gripper_energy_fraction": float(fractions[list(GRIPPER_INDICES)].sum()),
    }


def _bootstrap_mean_ci(
    records: Sequence[tuple[str, float]], *, seed: int = 0
) -> dict[str, Any]:
    """Task-stratified cluster bootstrap over independent task x seed groups."""

    if len(records) < MIN_BOOTSTRAP_GROUPS:
        return {
            "available": False,
            "reason": "insufficient_independent_task_seed_groups",
            "independent_groups": len(records),
            "minimum_independent_groups": MIN_BOOTSTRAP_GROUPS,
            "confidence_level": 0.95,
            "mean": float(np.mean([value for _, value in records])) if records else None,
            "lower": None,
            "upper": None,
        }
    by_task: dict[str, np.ndarray] = {}
    for task in sorted({task for task, _ in records}):
        by_task[task] = np.asarray(
            [value for candidate, value in records if candidate == task],
            dtype=np.float64,
        )
    rng = np.random.default_rng(seed)
    samples = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float64)
    for index in range(BOOTSTRAP_RESAMPLES):
        draws = [
            values[rng.integers(0, values.size, size=values.size)]
            for values in by_task.values()
        ]
        samples[index] = np.concatenate(draws).mean()
    values = np.asarray([value for _, value in records], dtype=np.float64)
    return {
        "available": True,
        "method": "task_stratified_task_seed_cluster_bootstrap",
        "independent_groups": len(records),
        "minimum_independent_groups": MIN_BOOTSTRAP_GROUPS,
        "tasks": len(by_task),
        "resamples": BOOTSTRAP_RESAMPLES,
        "rng_seed": seed,
        "confidence_level": 0.95,
        "mean": float(values.mean()),
        "lower": float(np.quantile(samples, 0.025)),
        "upper": float(np.quantile(samples, 0.975)),
    }


def summarize_rows(
    primary_rows: Sequence[ResponseRow],
    trajectory_rows: Sequence[ResponseRow] = (),
    stress_rows: Sequence[ResponseRow] = (),
) -> dict[str, Any]:
    """Summarize primary paired responses without any sham-denominator ratio."""

    if any(row.estimand != PRIMARY_ESTIMAND for row in primary_rows):
        raise ValueError("primary_rows contains another estimand")
    if any(row.estimand != TRAJECTORY_ESTIMAND for row in trajectory_rows):
        raise ValueError("trajectory_rows contains another estimand")
    if any(
        row.estimand != PRIMARY_ESTIMAND
        or row.intervention_kind != OPTIONAL_STRESS_KIND
        or row.primary_eligible
        for row in stress_rows
    ):
        raise ValueError("stress_rows contains a primary row or another kind")
    by_group_kind: dict[tuple[str, int, str], list[ResponseRow]] = defaultdict(list)
    by_kind: dict[str, list[ResponseRow]] = defaultdict(list)
    for row in primary_rows:
        by_group_kind[
            (row.task_id, row.shared_base_seed, row.intervention_kind)
        ].append(row)
        by_kind[row.intervention_kind].append(row)
    duplicates = {
        key: len(rows) for key, rows in by_group_kind.items() if len(rows) != 1
    }
    if duplicates:
        raise ValueError(f"primary response must be one row per task x seed x kind: {duplicates}")

    groups = sorted({(row.task_id, row.shared_base_seed) for row in primary_rows})
    group_records: list[dict[str, Any]] = []
    sham_subtracted: dict[str, list[tuple[str, float]]] = defaultdict(list)
    sham_subtracted_by_task: dict[tuple[str, str], list[float]] = defaultdict(list)
    for task_id, seed in groups:
        record: dict[str, Any] = {
            "task_id": task_id,
            "shared_base_seed": seed,
        }
        sham_rows = by_group_kind.get((task_id, seed, "sham_replan"), [])
        sham = sham_rows[0].normalized_rms if sham_rows else None
        record["sham_replan_normalized_rms"] = sham
        for kind in PHYSICAL_KINDS:
            selected = by_group_kind.get((task_id, seed, kind), [])
            response = selected[0].normalized_rms if selected else None
            delta = response - sham if response is not None and sham is not None else None
            record[f"{kind}_normalized_rms"] = response
            record[f"{kind}_minus_sham_normalized_rms"] = delta
            if delta is not None:
                sham_subtracted[kind].append((task_id, float(delta)))
                sham_subtracted_by_task[(kind, task_id)].append(float(delta))
        group_records.append(record)

    per_kind: dict[str, Any] = {}
    for kind in PRIMARY_KINDS:
        selected = by_kind.get(kind, [])
        eligible = [row for row in selected if row.primary_eligible]
        payload: dict[str, Any] = {
            "all_development_and_scientific_rows": {
                "raw_rms": _distribution(row.raw_rms for row in selected),
                "normalized_rms": _distribution(
                    row.normalized_rms for row in selected
                ),
            },
            "scientific_primary_eligible_rows": len(eligible),
            "energy": _aggregate_energy(
                selected, sham_adjusted=kind in PHYSICAL_KINDS
            ),
            "by_task": {},
        }
        if kind in PHYSICAL_KINDS:
            records = sham_subtracted.get(kind, [])
            payload["sham_subtracted_delta"] = {
                "definition": (
                    f"RMS(action_{kind}-action_base) - "
                    "RMS(action_sham-action_base)"
                ),
                "interpretation": "paired scalar response above the sham replanning noise floor",
                "distribution": _distribution(value for _, value in records),
                "bootstrap_mean_ci95": _bootstrap_mean_ci(records),
                "by_task": {
                    task: _distribution(
                        sham_subtracted_by_task.get((kind, task), [])
                    )
                    for task in sorted({row.task_id for row in selected})
                },
            }
            payload["controlled_vector_residual"] = {
                "definition": (
                    f"(action_{kind}-action_base) - "
                    "(action_sham-action_base) = action_physical-action_sham"
                ),
                "normalized_rms": _distribution(
                    row.sham_adjusted_normalized_rms
                    for row in selected
                    if row.sham_adjusted_normalized_rms is not None
                ),
                "nonnegative_rms_is_not_a_significance_test": True,
                "used_for_per_dimension_and_arm_energy": True,
            }
        for task in sorted({row.task_id for row in selected}):
            task_rows = [row for row in selected if row.task_id == task]
            payload["by_task"][task] = {
                "normalized_rms": _distribution(
                    row.normalized_rms for row in task_rows
                ),
                "energy": _aggregate_energy(
                    task_rows, sham_adjusted=kind in PHYSICAL_KINDS
                ),
            }
        per_kind[kind] = payload

    trajectory_by_kind: dict[str, list[ResponseRow]] = defaultdict(list)
    for row in trajectory_rows:
        trajectory_by_kind[row.intervention_kind].append(row)
    auxiliary = {
        kind: {
            "normalized_rms": _distribution(
                row.normalized_rms for row in trajectory_by_kind.get(kind, [])
            ),
            "action_chunk_crosses_event": Counter(
                "unavailable" if row.action_chunk_crosses_event is None else str(row.action_chunk_crosses_event).lower()
                for row in trajectory_by_kind.get(kind, [])
            ),
            "interpretation": "total effect of the initial intervention after post-treatment trajectory divergence",
            "local_jacobian_interpretation_allowed": False,
        }
        for kind in ALL_CHANGED_KINDS
    }
    for payload in auxiliary.values():
        payload["action_chunk_crosses_event"] = dict(
            payload["action_chunk_crosses_event"]
        )

    return {
        "primary_initial_state_layout_response": {
            "per_kind": per_kind,
            "per_task_seed": group_records,
            "independent_unit": "task_x_shared_base_seed",
        },
        "optional_actor_x_stress": {
            "primary_eligible": False,
            "normalized_rms": _distribution(
                row.normalized_rms for row in stress_rows
            ),
            "energy": _aggregate_energy(stress_rows),
        },
        "trajectory_total_effect_auxiliary": auxiliary,
    }


def _signal_criteria(summary: Mapping[str, Any]) -> dict[str, Any]:
    per_kind = summary["primary_initial_state_layout_response"]["per_kind"]
    criteria: dict[str, Any] = {}
    for kind in PHYSICAL_KINDS:
        payload = per_kind[kind]
        ci = payload["sham_subtracted_delta"]["bootstrap_mean_ci95"]
        energy = payload["energy"]
        criteria[kind] = {
            "analysis_role": (
                "positive_signal_hard_gate"
                if kind in POSITIVE_SIGNAL_GATE_KINDS
                else "planning_locality_diagnostic_no_required_sign"
            ),
            "required_for_ready_decision": kind in POSITIVE_SIGNAL_GATE_KINDS,
            "bootstrap_available": ci["available"],
            "positive_sham_subtracted_lower_ci": bool(
                ci["available"] and ci["lower"] > 0
            ),
            "aggregate_not_single_dimension_mode_dominated": (
                energy["ik_mode_dominated"] is False
            ),
            "dominant_dimension": energy["dominant_dimension"],
            "max_dimension_energy_fraction": energy[
                "max_dimension_energy_fraction"
            ],
        }
    return criteria


def audit(
    manifest_paths: Sequence[Path],
    *,
    dataset_stats: Path,
    collection_manifest: Path | None = None,
    development_allow_v1: bool = False,
    development_allow_unpinned_dataset_stats: bool = False,
) -> dict[str, Any]:
    if not manifest_paths:
        raise ValueError("at least one --pair-manifest is required")
    action_std, dataset_stats_sha256 = _read_dataset_stats_once(dataset_stats)
    dataset_stats_is_canonical = (
        dataset_stats_sha256 == CANONICAL_DATASET_STATS_SHA256
    )
    if (
        not dataset_stats_is_canonical
        and not development_allow_unpinned_dataset_stats
    ):
        raise ValueError(
            "dataset stats SHA is not the pinned official ImageWAM RoboTwin "
            "release; use --development-allow-unpinned-dataset-stats only "
            "for a diagnostic report that can never become READY"
        )
    action_cache: dict[tuple[Path, str], np.ndarray] = {}
    primary_rows: list[ResponseRow] = []
    stress_rows: list[ResponseRow] = []
    trajectory_rows: list[ResponseRow] = []
    inputs: list[dict[str, Any]] = []
    identities: set[tuple[str, int]] = set()
    all_scientific_canonical = True
    all_frame0_valid = True
    if not dataset_stats_is_canonical:
        all_scientific_canonical = False
    if collection_manifest is None:
        collection_evidence = {
            "available": False,
            "scientific_pair_set_bound": False,
            "reason": "collection_manifest_required_for_scientific_ready",
        }
        all_scientific_canonical = False
    else:
        collection_evidence = {
            "available": True,
            "scientific_pair_set_bound": True,
            **validate_bound_collection_manifest(
                collection_manifest, manifest_paths
            ),
        }
    for path in manifest_paths:
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        manifest, new_primary, new_trajectory, contract = _rows_from_manifest(
            resolved,
            action_std=action_std,
            action_cache=action_cache,
            development_allow_v1=development_allow_v1,
        )
        identity = (str(manifest["task_name"]), int(manifest["shared_base_seed"]))
        if identity in identities:
            raise ValueError(f"duplicate task x seed manifest: {identity}")
        identities.add(identity)
        primary_rows.extend(
            row for row in new_primary if row.intervention_kind in PRIMARY_KINDS
        )
        stress_rows.extend(
            row
            for row in new_primary
            if row.intervention_kind == OPTIONAL_STRESS_KIND
        )
        trajectory_rows.extend(new_trajectory)
        all_scientific_canonical &= bool(contract["scientific_canonical"])
        all_frame0_valid &= bool(
            contract["frame0_observation_validation"]["scientific_valid"]
        )
        inputs.append(
            {
                "path": str(resolved),
                "sha256": _sha256(resolved),
                "task_id": identity[0],
                "shared_base_seed": identity[1],
                "manifest_format": manifest["format"],
                "scientific_canonical": contract["scientific_canonical"],
                "scientific_contract_reasons": contract[
                    "scientific_contract_reasons"
                ],
                "frame0_observation_validation": contract[
                    "frame0_observation_validation"
                ],
                "primary_rows": sum(
                    row.intervention_kind in PRIMARY_KINDS for row in new_primary
                ),
                "optional_actor_x_stress_rows": sum(
                    row.intervention_kind == OPTIONAL_STRESS_KIND
                    for row in new_primary
                ),
                "trajectory_total_effect_rows": len(new_trajectory),
            }
        )

    counts = Counter(task for task, _ in identities)
    required_tasks = tuple(PRIMARY_SCIENTIFIC_TASKS)
    complete_scientific_grid = set(counts) == set(required_tasks) and all(
        counts[task] >= 20 for task in required_tasks
    )
    summary = summarize_rows(primary_rows, trajectory_rows, stress_rows)
    signal_criteria = _signal_criteria(summary)
    all_required_ci_positive = all(
        signal_criteria[kind]["positive_sham_subtracted_lower_ci"]
        for kind in POSITIVE_SIGNAL_GATE_KINDS
    )
    dominance_warnings = [
        f"{kind}_response_energy_is_aggregate_single_dimension_mode_dominated"
        for kind in PHYSICAL_KINDS
        if not signal_criteria[kind][
            "aggregate_not_single_dimension_mode_dominated"
        ]
    ]
    all_primary_rows_eligible = all(
        row.primary_eligible
        for row in primary_rows
        if row.intervention_kind in PRIMARY_KINDS
    )
    scientific_ready = (
        collection_evidence.get("available") is True
        and collection_evidence.get("scientific_pair_set_bound") is True
        and collection_evidence.get("scientific_ready") is True
        and all_scientific_canonical
        and all_frame0_valid
        and all_primary_rows_eligible
        and complete_scientific_grid
        and dataset_stats_is_canonical
    )
    if not scientific_ready:
        decision = "DEVELOPMENT_ONLY_NOT_SCIENTIFIC_READY"
    elif not all_required_ci_positive:
        decision = "NO_GO_M_NOT_POSITIVE_ABOVE_SHAM"
    else:
        decision = "READY_FOR_ORACLE_CACHE_AND_GATE"
    return {
        "format": FORMAT,
        "decision": decision,
        "scope": "input_data_gate_not_policy_evaluation",
        "scientific_canonical": all_scientific_canonical,
        "development_allow_v1": bool(development_allow_v1),
        "development_allow_unpinned_dataset_stats": bool(
            development_allow_unpinned_dataset_stats
        ),
        "warnings": dominance_warnings,
        "contract": {
            "primary_estimand": PRIMARY_ESTIMAND,
            "primary_anchor": "rollout_frame0_post_common_settle_pre_action",
            "action_dataset": ACTION_DATASET,
            "expert_action_offset": EXPERT_ACTION_OFFSET,
            "action_horizon": ACTION_HORIZON,
            "source_slice": "joint_action/vector[1:17]",
            "normalization": "official_release_action_global_zscore_std",
            "independent_unit": "task_x_shared_base_seed",
            "selection_population": SCIENTIFIC_SELECTION_POPULATION,
            "complete_candidate_denominator_required": True,
            "m_and_g_reported_separately": True,
            "positive_signal_hard_gate_kinds": list(
                POSITIVE_SIGNAL_GATE_KINDS
            ),
            "frame0_diagnostic_no_required_sign_kinds": list(
                FRAME0_DIAGNOSTIC_KINDS
            ),
            "g_frame0_interpretation": (
                "planning-locality diagnostic because official play_once experts "
                "plan primitives lazily; final goal may not affect the first grasp chunk"
            ),
            "g_value_requires_policy_ablation_rollout": True,
            "sham_subtraction": "within_task_x_seed_response_difference",
            "ratio_to_sham_computed": False,
            "trajectory_rows_estimand": TRAJECTORY_ESTIMAND,
            "trajectory_rows_are_local_jacobian": False,
            "mirror_primary_eligible": False,
            "scan_object_virtual_g_primary_eligible": False,
            "minimum_bootstrap_groups": MIN_BOOTSTRAP_GROUPS,
            "ik_mode_dominance_threshold": IK_MODE_DOMINANCE_THRESHOLD,
            "ik_mode_dominance_is_diagnostic_not_a_hard_gate": True,
        },
        "dataset_stats": {
            "path": str(dataset_stats.expanduser().resolve()),
            "sha256": dataset_stats_sha256,
            "expected_sha256": CANONICAL_DATASET_STATS_SHA256,
            "official_release_match": dataset_stats_is_canonical,
        },
        "collection_manifest": collection_evidence,
        "inputs": inputs,
        "coverage": {
            "tasks": dict(sorted(counts.items())),
            "independent_task_seed_groups": len(identities),
            "primary_frame0_rows": len(primary_rows),
            "optional_actor_x_stress_rows": len(stress_rows),
            "trajectory_total_effect_rows": len(trajectory_rows),
            "required_tasks": list(required_tasks),
            "minimum_seeds_per_task": 20,
            "complete_scientific_grid": complete_scientific_grid,
            "all_frame0_observations_scientifically_valid": all_frame0_valid,
            "all_primary_rows_eligible": all_primary_rows_eligible,
        },
        "signal_criteria": signal_criteria,
        "summary": summary,
        "primary_rows": [asdict(row) for row in primary_rows],
        "optional_actor_x_stress_rows": [asdict(row) for row in stress_rows],
        "trajectory_total_effect_rows": [asdict(row) for row in trajectory_rows],
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-manifest", type=Path, action="append", required=True)
    parser.add_argument(
        "--collection-manifest",
        type=Path,
        help=(
            "Canonical collection_manifest.json binding the complete candidate "
            "denominator and exact scientific pair set; required for READY"
        ),
    )
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument(
        "--development-allow-unpinned-dataset-stats",
        action="store_true",
        help=(
            "Permit a non-release stats file for diagnostics; the report is "
            "forced to DEVELOPMENT_ONLY and can never become READY"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--development-allow-v1",
        action="store_true",
        help="Permit legacy v1 diagnostics; the report remains scientific_canonical=false",
    )
    parser.add_argument(
        "--require-scientific-ready",
        action="store_true",
        help="Exit 2 unless the canonical v2 frame0 gate passes",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    report = audit(
        args.pair_manifest,
        dataset_stats=args.dataset_stats,
        collection_manifest=args.collection_manifest,
        development_allow_v1=args.development_allow_v1,
        development_allow_unpinned_dataset_stats=(
            args.development_allow_unpinned_dataset_stats
        ),
    )
    atomic_json_dump(args.output, report, indent=2)
    print(json.dumps(report, indent=2))
    if (
        args.require_scientific_ready
        and report["decision"] != "READY_FOR_ORACLE_CACHE_AND_GATE"
    ):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
