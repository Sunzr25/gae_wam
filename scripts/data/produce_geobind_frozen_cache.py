#!/usr/bin/env python3
"""Produce the real frozen-ImageWAM cache consumed by the GeoBind exporter."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from PIL import Image
import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from scripts.data.generate_robotwin2_matched_interventions import (
    ASSIGNMENT_PROVENANCE,
    COLLECTION_FORMAT,
    PAIR_FORMAT,
    REPLAN_PROVENANCE,
    ROLE_SIDECAR_DIRECTORY,
    trajectory_fingerprint,
    validate_bound_collection_manifest,
    validate_collection_manifest,
    validate_pair_manifest,
)
from scripts.data.robotwin_role_sidecar import (
    MOVE_EVENT_SCHEMA_VERSION,
    ROLE_SIDECAR_FORMAT,
    ROLE_SIDECAR_VERSION,
)


CACHE_SCHEMA_VERSION = 2
CACHE_PROVENANCE = "frozen_imagewam_aligned_cache_v2"
DEVELOPMENT_CACHE_PROVENANCE = "frozen_imagewam_aligned_cache_development_v2"
LEGACY_CACHE_PROVENANCE = "frozen_imagewam_aligned_cache_v1"
LEGACY_DEVELOPMENT_CACHE_PROVENANCE = (
    "frozen_imagewam_aligned_cache_development_v1"
)
BASE_ACTION_SOURCE = "frozen_imagewam_checkpoint_inference"
BASE_ACTION_SEMANTICS = "denormalized_robotwin_qpos_v1"
EXPERT_ACTION_SOURCE = "official_play_once_saved_trajectory"
BASE_HIDDEN_POOLING = "mean_valid_action_tokens_v1"
INSTRUCTION_PROVENANCE = "robotwin_matched_arm_neutral_instruction_v1"
INSTRUCTION_CANONICALIZATION = "geobind_arm_neutral_task_text_v1"
CANONICAL_ARM_NEUTRAL_INSTRUCTIONS = {
    "beat_block_hammer": "Pick up the hammer and strike the block.",
    "handover_block": (
        "Pick up and hand over the red block, then place it on the blue pad."
    ),
    "place_cans_plasticbox": (
        "Pick up the two cans and place both cans into the plastic box."
    ),
    "scan_object": "Pick up the scanner and the object, then scan the object.",
    "put_object_cabinet": "Open the cabinet drawer and place the object inside.",
}
HIDDEN_CAPTURE = "last_denoise_post_mot_pre_action_head_mean_valid_tokens_v1"
OBSERVATION_HASH_SEMANTICS = (
    "raw_hdf5_jpeg_bytes_plus_float32_joint_state_and_cache_identity_v1"
)
ACTION_TARGET_SEMANTICS = (
    "official_hdf5_joint_action_vector_next_state_through_horizon_v1"
)


IMAGE_DECODE_SEMANTICS = "pil_rgb_then_reverse_to_robotwin_cv2_numeric_array_v1"
PROMPT_TEMPLATE = (
    "A video recorded from a robot's point of view executing the following "
    "instruction: {task}"
)
CAMERA_NAMES = ("head_camera", "left_camera", "right_camera")
REQUIRED_ACTION_DIM = 14
CANONICAL_ACTION_HORIZON = 16
EXPERT_ACTION_OFFSET = 1
CANONICAL_QWEN_CONTEXT_LEN = 128
CANONICAL_ROBOTWIN_CAMERA_LAYOUT = "compact_288x256"
CANONICAL_RELEASE_REPOSITORY = "yuyangalin/ImageWAM-FLUX.2-4B-RoboTwin"
CANONICAL_RELEASE_REVISION = "ca99fe8a80bb4d7252b733996772347ba361d4f1"
CANONICAL_CHECKPOINT_SHA256 = (
    "f405b144f14bfb7a82ad6e4fea70d266b5526c9bb4e1e985a6e03f0c18da50f1"
)
CANONICAL_CHECKPOINT_SIZE = 9_035_500_409
CANONICAL_DATASET_STATS_SHA256 = (
    "7a02c46cfc8c5e746c0afbe41fca73f723eda34cbc083f8ca54f76d8f7468095"
)
CANONICAL_RELEASE_CONFIG_SHA256 = (
    "44d3cd107cdf9015061b7300e045c79f641f827fd7f9e0c85a6278a11504772e"
)
DEFAULT_PAIR_MANIFEST_NAME = "pair_manifest.json"
COLLECTION_MANIFEST_NAME = "collection_manifest.json"
DEVELOPMENT_ESTIMAND = "development_legacy_unspecified"
DEVELOPMENT_ANCHOR_STAGE = "development_legacy_unspecified"


def frozen_cache_key(
    task_id: str, episode_id: int, branch_id: str, frame_index: int
) -> str:
    return f"{task_id}:{int(episode_id)}:{branch_id}:{int(frame_index)}"


def sha256_file(path: Path, *, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """Hash one real file without loading a multi-gigabyte checkpoint in RAM."""

    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"required file does not exist: {resolved}")
    if resolved.stat().st_size <= 0:
        raise ValueError(f"required file is empty: {resolved}")
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_source_tree(path: Path) -> str:
    """Hash executable FLUX.2 source while excluding VCS/cache/generated files."""

    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"FLUX.2 source directory does not exist: {root}")
    excluded_parts = {".git", ".cache", "__pycache__", ".pytest_cache"}
    files = sorted(
        candidate
        for candidate in root.rglob("*")
        if candidate.is_file()
        and not any(part in excluded_parts for part in candidate.relative_to(root).parts)
        and candidate.suffix
        in {".py", ".toml", ".json", ".yaml", ".yml", ".md", ".txt"}
    )
    if not files:
        raise ValueError(f"FLUX.2 source tree contains no auditable source files: {root}")
    digest = hashlib.sha256()
    for candidate in files:
        relative = candidate.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "little"))
        digest.update(relative)
        digest.update(bytes.fromhex(sha256_file(candidate)))
    return digest.hexdigest()


def sha256_model_directory(path: Path) -> str:
    """Hash a local pretrained-model snapshot, including every weight shard."""

    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"pretrained model directory does not exist: {root}")
    excluded_parts = {
        ".git",
        ".cache",
        "__pycache__",
        "._____temp",
        ".pytest_cache",
    }
    files = sorted(
        candidate
        for candidate in root.rglob("*")
        if candidate.is_file()
        and not any(part in excluded_parts for part in candidate.relative_to(root).parts)
        and candidate.name not in {".msc", ".mv"}
    )
    if not files or not any(path.suffix == ".safetensors" for path in files):
        raise ValueError(f"model directory lacks safetensors weights: {root}")
    digest = hashlib.sha256()
    for candidate in files:
        relative = candidate.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "little"))
        digest.update(relative)
        digest.update(candidate.stat().st_size.to_bytes(8, "little"))
        digest.update(bytes.fromhex(sha256_file(candidate)))
    return digest.hexdigest()


def _validate_qwen3_4b_directory(path: Path) -> dict[str, Any]:
    """Fail closed on a complete local Qwen3-4B snapshot, not any HF model."""

    root = Path(path).expanduser().resolve()
    config_path = root / "config.json"
    index_path = root / "model.safetensors.index.json"
    tokenizer_path = root / "tokenizer.json"
    for required in (config_path, index_path, tokenizer_path):
        if not required.is_file() or required.stat().st_size <= 0:
            raise FileNotFoundError(f"Qwen3-4B snapshot asset is missing: {required}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": 2560,
        "num_hidden_layers": 36,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "vocab_size": 151936,
    }
    mismatches = {
        name: {"actual": config.get(name), "expected": wanted}
        for name, wanted in expected.items()
        if config.get(name) != wanted
    }
    if mismatches:
        raise ValueError(f"local model is not the Qwen3-4B release: {mismatches}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, Mapping) or not weight_map:
        raise ValueError("Qwen3-4B safetensors index has no weight_map")
    referenced_shards = {str(value) for value in weight_map.values()}
    if any(Path(name).name != name or not name.endswith(".safetensors") for name in referenced_shards):
        raise ValueError("Qwen3-4B index contains an unsafe weight shard path")
    for shard_name in referenced_shards:
        shard = root / shard_name
        if not shard.is_file() or shard.stat().st_size <= 0:
            raise FileNotFoundError(f"Qwen3-4B weight shard is missing: {shard}")
    actual_shards = {candidate.name for candidate in root.glob("*.safetensors")}
    if actual_shards != referenced_shards:
        raise ValueError(
            "Qwen3-4B safetensors files disagree with model index: "
            f"actual={sorted(actual_shards)}, referenced={sorted(referenced_shards)}"
        )
    return {
        "model_type": config["model_type"],
        "architecture": config["architectures"][0],
        "hidden_size": int(config["hidden_size"]),
        "num_hidden_layers": int(config["num_hidden_layers"]),
        "weight_shards": sorted(referenced_shards),
    }


def _canonical_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_sha256(value: Any, name: str) -> str:
    result = str(value)
    if len(result) != 64 or any(char not in "0123456789abcdef" for char in result):
        raise ValueError(f"{name} must be a lowercase SHA-256 string")
    return result


def _atomic_json(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class InstructionEntry:
    task_id: str
    episode_id: int
    instruction: str
    source: str
    arm_neutral: bool
    template: str
    bindings: Mapping[str, str]
    canonicalization: str

    @property
    def sha256(self) -> str:
        return _canonical_hash(
            {
                "task_id": self.task_id,
                "episode_id": self.episode_id,
                "instruction": self.instruction,
                "source": self.source,
                "arm_neutral": self.arm_neutral,
                "template": self.template,
                "bindings": dict(sorted(self.bindings.items())),
                "canonicalization": self.canonicalization,
            }
        )


@dataclass(frozen=True)
class InstructionManifest:
    sha256: str
    provenance: str
    pair_manifest_name: str
    pair_manifest_sha256_by_relative_path: Mapping[str, str]
    by_task_episode: Mapping[tuple[str, int], InstructionEntry]

    def resolve(self, task_id: str, episode_id: int) -> InstructionEntry:
        key = (str(task_id), int(episode_id))
        if key not in self.by_task_episode:
            raise KeyError(
                "no exact instruction for aligned task/episode "
                f"{key[0]!r}/{key[1]}; task-name fallback is forbidden"
            )
        return self.by_task_episode[key]


@dataclass(frozen=True)
class CollectionBinding:
    path: Path
    sha256: str
    format: str
    scientific_ready: bool
    pair_manifest_paths: tuple[Path, ...]
    pair_manifest_records: tuple[dict[str, str], ...]


def _validate_pair_manifest_name(value: Any) -> str:
    name = str(value).strip()
    if (
        not name
        or name in {".", ".."}
        or Path(name).name != name
        or not name.endswith(".json")
        or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for character in name)
    ):
        raise ValueError(
            "pair_manifest_name must be one safe JSON basename, e.g. "
            "'pair_manifest.json' or 'pair_manifest.rebuilt_v2.json'"
        )
    return name


def _validate_pair_manifest_relative_path(value: Any, manifest_name: str) -> str:
    text = str(value)
    relative = Path(text)
    if (
        not text
        or relative.is_absolute()
        or ".." in relative.parts
        or relative.name != manifest_name
        or relative.as_posix() != text
    ):
        raise ValueError(
            f"pair manifest path must be a normalized relative path ending in "
            f"{manifest_name!r}: {text!r}"
        )
    return text


def load_collection_binding(
    *,
    pair_root: Path,
    collection_manifest_path: Path | None,
    pair_manifest_name: str,
    require_scientific_ready: bool,
) -> CollectionBinding | None:
    """Bind the selected pair set to one collection-level readiness proof."""

    root = Path(pair_root).expanduser().resolve()
    manifest_name = _validate_pair_manifest_name(pair_manifest_name)
    if collection_manifest_path is None:
        if require_scientific_ready:
            raise ValueError(
                "scientific mode requires --collection-manifest; standalone pair "
                "manifests are development-only"
            )
        return None
    collection_path = Path(collection_manifest_path).expanduser().resolve()
    if not collection_path.is_file():
        raise FileNotFoundError(
            f"collection manifest does not exist: {collection_path}"
        )
    if require_scientific_ready and (
        collection_path.name != COLLECTION_MANIFEST_NAME
        or collection_path.parent != root
    ):
        raise ValueError(
            "scientific collection manifest must be the canonical "
            f"{root / COLLECTION_MANIFEST_NAME}"
        )
    raw = collection_path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, Mapping):
        raise TypeError("collection manifest must be a JSON object")


    validate_collection_manifest(payload)
    ready = payload.get("scientific_ready")
    if not isinstance(ready, bool):
        raise TypeError("collection scientific_ready must be bool")
    if require_scientific_ready and not ready:
        raise ValueError(
            "scientific collection is not READY: scientific_ready must be true"
        )
    if require_scientific_ready and manifest_name != DEFAULT_PAIR_MANIFEST_NAME:
        raise ValueError(
            "scientific collection requires canonical pair_manifest.json"
        )
    groups = payload.get("groups")
    if not isinstance(groups, list):
        raise TypeError("collection groups must be a list")
    records: list[dict[str, str]] = []
    paths: list[Path] = []
    seen_group_ids: set[str] = set()
    for index, group in enumerate(groups):
        if not isinstance(group, Mapping):
            raise TypeError(f"collection groups[{index}] must be an object")
        eligible = group.get("scientific_eligible")
        if not isinstance(eligible, bool):
            raise TypeError(
                f"collection groups[{index}].scientific_eligible must be bool"
            )
        if not eligible:
            continue
        group_id = str(group.get("base_group_id", "")).strip()
        if not group_id or group_id in seen_group_ids:
            raise ValueError(
                f"collection groups[{index}] has empty/duplicate base_group_id"
            )
        seen_group_ids.add(group_id)
        group_relative_text = str(group.get("relative_path", ""))
        group_relative = Path(group_relative_text)
        if (
            not group_relative_text
            or group_relative.is_absolute()
            or ".." in group_relative.parts
            or group_relative.as_posix() != group_relative_text
        ):
            raise ValueError(
                f"collection groups[{index}].relative_path is unsafe"
            )
        pair_relative = _validate_pair_manifest_relative_path(
            group.get("pair_manifest_relative_path", ""), manifest_name
        )
        expected_pair_relative = (
            group_relative / manifest_name
        ).as_posix()
        if pair_relative != expected_pair_relative:
            raise ValueError(
                f"collection groups[{index}] pair_manifest_relative_path="
                f"{pair_relative!r}, expected {expected_pair_relative!r}"
            )
        declared_sha = _require_sha256(
            group.get("pair_manifest_sha256"),
            f"collection groups[{index}].pair_manifest_sha256",
        )
        pair_path = (root / pair_relative).resolve()
        try:
            pair_path.relative_to(root)
        except ValueError as error:
            raise ValueError(
                f"collection group pair manifest escapes pair_root: {pair_path}"
            ) from error
        if not pair_path.is_file():
            raise FileNotFoundError(
                f"collection-bound pair manifest is missing: {pair_path}"
            )
        computed_sha = sha256_file(pair_path)
        if computed_sha != declared_sha:
            raise ValueError(
                f"collection groups[{index}] pair manifest SHA mismatch: "
                f"declared={declared_sha}, computed={computed_sha}"
            )
        pair_payload = json.loads(pair_path.read_text(encoding="utf-8"))
        if not isinstance(pair_payload, Mapping):
            raise TypeError(f"pair manifest must be an object: {pair_path}")
        validate_selected_pair_manifest(
            pair_path,
            pair_payload,
            selected_manifest_name=manifest_name,
            allow_development_legacy_pairs=False,
        )
        if (
            pair_payload.get("base_group_id") != group_id
            or pair_payload.get("task_name") != group.get("task")
            or int(pair_payload.get("shared_base_seed", -1))
            != int(group.get("seed", -2))
        ):
            raise ValueError(
                f"collection group identity disagrees with {pair_path}"
            )
        records.append({"relative_path": pair_relative, "sha256": declared_sha})
        paths.append(pair_path)
    if not records:
        raise ValueError(
            "collection has no scientific_eligible=true pair-manifest groups"
        )
    order = np.argsort([record["relative_path"] for record in records])
    records = [records[int(index)] for index in order]
    paths = [paths[int(index)] for index in order]
    if len({record["relative_path"] for record in records}) != len(records):
        raise ValueError("collection pair-manifest paths must be unique")


    validate_bound_collection_manifest(collection_path, paths)
    return CollectionBinding(
        path=collection_path,
        sha256=hashlib.sha256(raw).hexdigest(),
        format=COLLECTION_FORMAT,
        scientific_ready=ready,
        pair_manifest_paths=tuple(paths),
        pair_manifest_records=tuple(records),
    )


def _scientific_manifest_contract_errors(
    manifest_path: Path,
    manifest: Mapping[str, Any],
    *,
    selected_manifest_name: str,
) -> list[str]:
    """Return explicit reasons a selected manifest is not scientific v2."""

    errors: list[str] = []
    if selected_manifest_name != DEFAULT_PAIR_MANIFEST_NAME:
        errors.append(
            "selected pair manifest basename must be canonical pair_manifest.json"
        )
    if manifest_path.name != DEFAULT_PAIR_MANIFEST_NAME:
        errors.append(
            f"selected file basename is {manifest_path.name!r}, expected "
            f"{DEFAULT_PAIR_MANIFEST_NAME!r}"
        )
    if manifest.get("format") != PAIR_FORMAT:
        errors.append(
            f"format={manifest.get('format')!r}, expected collector v2 {PAIR_FORMAT!r}"
        )
    if manifest.get("attempt_provenance", {}).get("scientific_eligible") is not True:
        errors.append(
            "attempt_provenance.scientific_eligible must be true"
        )
    if manifest.get("primary_causal_eligible") is not True:
        errors.append("primary_causal_eligible must be true")
    role_hash = manifest.get("role_schema_hash")
    contract = manifest.get("role_sidecar_contract")
    if not isinstance(contract, Mapping):
        errors.append("role_sidecar_contract is missing")
        return errors
    exact = {
        "format": ROLE_SIDECAR_FORMAT,
        "schema_version": ROLE_SIDECAR_VERSION,
        "directory": ROLE_SIDECAR_DIRECTORY,
        "move_event_schema_version": MOVE_EVENT_SCHEMA_VERSION,
        "assignment_provenance": ASSIGNMENT_PROVENANCE,
        "role_schema_hash": role_hash,
    }
    for name, expected in exact.items():
        if contract.get(name) != expected:
            errors.append(
                f"role_sidecar_contract.{name}={contract.get(name)!r}, "
                f"expected {expected!r}"
            )
    move_hash = contract.get("move_event_schema_sha256")
    if not isinstance(move_hash, str) or len(move_hash) != 64 or any(
        character not in "0123456789abcdef" for character in move_hash
    ):
        errors.append(
            "role_sidecar_contract.move_event_schema_sha256 must be lowercase SHA-256"
        )
    return errors


def validate_selected_pair_manifest(
    manifest_path: Path,
    manifest: Mapping[str, Any],
    *,
    selected_manifest_name: str,
    allow_development_legacy_pairs: bool,
) -> bool:
    """Validate a pair manifest and return whether it is scientific canonical."""

    validate_pair_manifest(manifest)
    errors = _scientific_manifest_contract_errors(
        manifest_path,
        manifest,
        selected_manifest_name=selected_manifest_name,
    )
    if errors and not allow_development_legacy_pairs:
        raise ValueError(
            f"{manifest_path} is not a canonical scientific collector-v2 "
            "manifest: " + "; ".join(errors)
        )
    return not errors


def load_instruction_manifest(path: Path) -> InstructionManifest:
    resolved = Path(path).expanduser().resolve()
    raw = resolved.read_bytes()
    if not raw:
        raise ValueError(f"instruction manifest is empty: {resolved}")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid UTF-8 JSON instruction manifest: {resolved}") from error
    if not isinstance(payload, Mapping):
        raise TypeError("instruction manifest must be a JSON object")
    if int(payload.get("schema_version", -1)) != 1:
        raise ValueError("instruction manifest schema_version must be 1")
    provenance = str(payload.get("provenance", ""))
    if provenance != INSTRUCTION_PROVENANCE:
        raise ValueError(
            f"instruction manifest provenance={provenance!r}, expected "
            f"{INSTRUCTION_PROVENANCE!r}"
        )
    if payload.get("canonicalization") != INSTRUCTION_CANONICALIZATION:
        raise ValueError(
            "instruction manifest canonicalization must be "
            f"{INSTRUCTION_CANONICALIZATION!r}"
        )
    pair_manifest_name = _validate_pair_manifest_name(
        payload.get("pair_manifest_name", "")
    )
    pair_manifest_rows = payload.get("pair_manifests")
    if not isinstance(pair_manifest_rows, list) or not pair_manifest_rows:
        raise ValueError(
            "instruction manifest must bind a non-empty pair_manifests list"
        )
    pair_manifest_hashes: dict[str, str] = {}
    for index, pair_row in enumerate(pair_manifest_rows):
        if not isinstance(pair_row, Mapping):
            raise TypeError(f"pair_manifests[{index}] must be an object")
        relative_path = _validate_pair_manifest_relative_path(
            pair_row.get("relative_path", ""), pair_manifest_name
        )
        pair_sha = _require_sha256(
            pair_row.get("sha256"), f"pair_manifests[{index}].sha256"
        )
        if relative_path in pair_manifest_hashes:
            raise ValueError(f"duplicate pair manifest binding: {relative_path}")
        pair_manifest_hashes[relative_path] = pair_sha
    rows = payload.get("instructions")
    if not isinstance(rows, list) or not rows:
        raise ValueError("instruction manifest must contain non-empty instructions")
    by_key: dict[tuple[str, int], InstructionEntry] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"instructions[{index}] must be an object")
        task_id = str(row.get("task_id", "")).strip()
        instruction = str(row.get("instruction", "")).strip()
        source = str(row.get("source", "")).strip()
        template = str(row.get("template", ""))
        bindings_raw = row.get("bindings")
        if not task_id:
            raise ValueError(f"instructions[{index}].task_id is empty")
        if not instruction:
            raise ValueError(f"instructions[{index}].instruction is empty")
        if not source:
            raise ValueError(f"instructions[{index}].source is required")
        if not template:
            raise ValueError(f"instructions[{index}].template is required")
        if not isinstance(bindings_raw, Mapping) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in bindings_raw.items()
        ):
            raise ValueError(f"instructions[{index}].bindings must be string->string")
        bindings = dict(bindings_raw)
        if row.get("arm_neutral") is not True:
            raise ValueError(
                f"instructions[{index}].arm_neutral must be explicitly true"
            )
        lowered_instruction = f" {instruction.lower()} "
        arm_specific_terms = (
            " left arm ",
            " right arm ",
            " left hand ",
            " right hand ",
        )
        if any(term in lowered_instruction for term in arm_specific_terms):
            raise ValueError(
                f"instructions[{index}] contains an arm-specific direction"
            )
        try:
            episode_id = int(row["episode_id"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"instructions[{index}].episode_id must be an integer"
            ) from error
        if episode_id < 0:
            raise ValueError(f"instructions[{index}].episode_id must be non-negative")
        key = (task_id, episode_id)
        if key in by_key:
            raise ValueError(f"duplicate instruction for {task_id!r}/{episode_id}")
        expected_prefix = (
            "third_party/RoboTwin/description/task_instruction/"
            f"{task_id}.json#/"
        )
        if not source.startswith(expected_prefix):
            raise ValueError(
                f"instructions[{index}].source must reference {expected_prefix}..."
            )
        pointer = source[len(expected_prefix) :]
        source_path = REPOSITORY_ROOT / expected_prefix.removesuffix("#/")
        official = json.loads(source_path.read_text(encoding="utf-8"))
        if pointer != "full_description":
            raise ValueError(
                f"instructions[{index}].source must point to full_description"
            )
        official_template = official.get("full_description")
        if template != official_template:
            raise ValueError(
                f"instructions[{index}].template disagrees with official RoboTwin JSON"
            )
        canonicalization = str(row.get("canonicalization", ""))
        if canonicalization != INSTRUCTION_CANONICALIZATION:
            raise ValueError(
                f"instructions[{index}].canonicalization must be "
                f"{INSTRUCTION_CANONICALIZATION!r}"
            )
        if bindings:
            raise ValueError(
                f"instructions[{index}].bindings must be empty for fixed matched text"
            )
        expected_instruction = CANONICAL_ARM_NEUTRAL_INSTRUCTIONS.get(task_id)
        if expected_instruction is None:
            raise ValueError(
                f"instructions[{index}] task is outside the canonical matched pilot"
            )
        if instruction != expected_instruction:
            raise ValueError(
                f"instructions[{index}].instruction must equal the fixed arm-neutral "
                f"canonical text {expected_instruction!r}"
            )
        by_key[key] = InstructionEntry(
            task_id=task_id,
            episode_id=episode_id,
            instruction=instruction,
            source=source,
            arm_neutral=True,
            template=template,
            bindings=bindings,
            canonicalization=canonicalization,
        )
    return InstructionManifest(
        sha256=hashlib.sha256(raw).hexdigest(),
        provenance=provenance,
        pair_manifest_name=pair_manifest_name,
        pair_manifest_sha256_by_relative_path=pair_manifest_hashes,
        by_task_episode=by_key,
    )


def canonical_instruction_row(task_id: str, episode_id: int) -> dict[str, Any]:
    """Build one fixed arm-neutral row from an auditable RoboTwin task source."""

    task = str(task_id)
    if task not in CANONICAL_ARM_NEUTRAL_INSTRUCTIONS:
        raise KeyError(f"no canonical matched instruction for {task!r}")
    source_relative = (
        "third_party/RoboTwin/description/task_instruction/"
        f"{task}.json"
    )
    source_path = REPOSITORY_ROOT / source_relative
    source_payload = json.loads(source_path.read_text(encoding="utf-8"))
    return {
        "task_id": task,
        "episode_id": int(episode_id),
        "instruction": CANONICAL_ARM_NEUTRAL_INSTRUCTIONS[task],
        "source": f"{source_relative}#/full_description",
        "template": str(source_payload["full_description"]),
        "bindings": {},
        "canonicalization": INSTRUCTION_CANONICALIZATION,
        "arm_neutral": True,
    }


def write_instruction_manifest_from_pairs(
    *,
    pair_root: Path,
    output: Path,
    pair_manifest_name: str = DEFAULT_PAIR_MANIFEST_NAME,
    collection_manifest_path: Path | None = None,
    allow_development_legacy_pairs: bool = False,
) -> dict[str, Any]:
    """Generate the required prompt manifest without hand-authored JSON."""

    pair_root = Path(pair_root).expanduser().resolve()
    pair_manifest_name = _validate_pair_manifest_name(pair_manifest_name)
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite instruction manifest: {output}")
    assignments: set[tuple[str, int]] = set()
    manifest_canonical_flags: list[bool] = []
    collection_binding = load_collection_binding(
        pair_root=pair_root,
        collection_manifest_path=collection_manifest_path,
        pair_manifest_name=pair_manifest_name,
        require_scientific_ready=not allow_development_legacy_pairs,
    )
    manifests = (
        list(collection_binding.pair_manifest_paths)
        if collection_binding is not None
        else _discover_pair_manifests(
            pair_root, pair_manifest_name=pair_manifest_name
        )
    )
    manifest_records = (
        list(collection_binding.pair_manifest_records)
        if collection_binding is not None
        else _pair_manifest_records(pair_root, manifests)
    )
    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_canonical_flags.append(
            validate_selected_pair_manifest(
                manifest_path,
                manifest,
                selected_manifest_name=pair_manifest_name,
                allow_development_legacy_pairs=allow_development_legacy_pairs,
            )
        )
        assignments.add(
            (str(manifest["task_name"]), int(manifest["shared_base_seed"]))
        )
    rows = [
        canonical_instruction_row(task_id, episode_id)
        for task_id, episode_id in sorted(assignments)
    ]
    payload = {
        "schema_version": 1,
        "provenance": INSTRUCTION_PROVENANCE,
        "canonicalization": INSTRUCTION_CANONICALIZATION,
        "pair_manifest_name": pair_manifest_name,
        "pair_manifests": manifest_records,
        "scientific_canonical": bool(
            not allow_development_legacy_pairs
            and collection_binding is not None
            and collection_binding.scientific_ready
            and all(manifest_canonical_flags)
        ),
        "collection_manifest_name": (
            collection_binding.path.name if collection_binding is not None else ""
        ),
        "collection_manifest_sha256": (
            collection_binding.sha256 if collection_binding is not None else ""
        ),
        "policy": (
            "one fixed arm-neutral prompt per task across every seed and matched "
            "branch; source is the task's RoboTwin full_description"
        ),
        "instructions": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.pending")
    try:
        _atomic_json(payload, temporary)
        loaded = load_instruction_manifest(temporary)
        if set(loaded.by_task_episode) != assignments:
            raise RuntimeError("instruction manifest self-check assignment mismatch")
        if (
            loaded.pair_manifest_name != pair_manifest_name
            or dict(loaded.pair_manifest_sha256_by_relative_path)
            != {
                record["relative_path"]: record["sha256"]
                for record in manifest_records
            }
        ):
            raise RuntimeError("instruction manifest self-check pair binding mismatch")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "schema_version": 1,
        "status": "PASS",
        "output": str(output),
        "manifest_sha256": loaded.sha256,
        "pair_manifest_name": pair_manifest_name,
        "selected_pair_manifests": manifest_records,
        "pair_manifest_count": len(manifests),
        "scientific_canonical": bool(
            not allow_development_legacy_pairs
            and collection_binding is not None
            and collection_binding.scientific_ready
            and all(manifest_canonical_flags)
        ),
        "collection_manifest": (
            str(collection_binding.path) if collection_binding is not None else None
        ),
        "collection_manifest_sha256": (
            collection_binding.sha256 if collection_binding is not None else None
        ),
        "instruction_count": len(rows),
        "task_count": len({task for task, _ in assignments}),
    }


@dataclass(frozen=True)
class AlignmentContract:
    sample_pair_uid: str
    pair_member: int
    base_group_id: str
    pair_intervention_kind: str
    member_intervention_kind: str
    estimand: str
    primary_eligible: bool
    anchor_stage: str
    action_chunk_crosses_event: bool
    action_chunk_crosses_event_known: bool


@dataclass(frozen=True)
class AlignedSourceSpec:
    cache_key: str
    task_id: str
    episode_id: int
    branch_id: str
    frame_index: int
    event_index: int
    phase_index: int
    progress_bin: int
    phase_progress: float
    trajectory_sha256: str
    task_context_hash: str
    role_schema_hash: str
    move_event_schema_sha256: str
    role_sidecar_directory: str
    scientific_canonical: bool
    alignment_contracts: tuple[AlignmentContract, ...]
    instruction: InstructionEntry
    group_root: Path
    pair_manifest_path: Path


@dataclass(frozen=True)
class BranchAudit:
    task_id: str
    episode_id: int
    branch_id: str
    branch_root: Path
    hdf5_path: Path
    trajectory_path: Path
    sidecar_path: Path
    sidecar_manifest_path: Path
    frame_count: int
    hdf5_sha256: str
    trajectory_file_sha256: str
    branch_manifest_sha256: str
    sidecar_sha256: str
    sidecar_manifest_sha256: str


def _discover_pair_manifests(
    pair_root: Path,
    *,
    pair_manifest_name: str = DEFAULT_PAIR_MANIFEST_NAME,
) -> list[Path]:
    root = Path(pair_root).expanduser().resolve()
    manifest_name = _validate_pair_manifest_name(pair_manifest_name)
    manifests = sorted(root.glob(f"*/seed_*/{manifest_name}"))
    if not manifests and (root / manifest_name).is_file():
        manifests = [root / manifest_name]
    if not manifests:
        raise FileNotFoundError(
            f"no explicitly selected {manifest_name!r} below {root}; "
            "no alternate-manifest fallback is permitted"
        )
    return [path.resolve() for path in manifests]


def _pair_manifest_records(
    pair_root: Path, manifests: Sequence[Path]
) -> list[dict[str, str]]:
    root = Path(pair_root).expanduser().resolve()
    records: list[dict[str, str]] = []
    for manifest_path in manifests:
        resolved = Path(manifest_path).resolve()
        try:
            relative = resolved.relative_to(root).as_posix()
        except ValueError as error:
            raise ValueError(
                f"selected pair manifest escapes pair_root: {resolved}"
            ) from error
        records.append(
            {
                "relative_path": relative,
                "sha256": sha256_file(resolved),
            }
        )
    return records


def _safe_branch_root(group_root: Path, branch_id: str) -> Path:
    if not branch_id or branch_id in {".", ".."}:
        raise ValueError(f"invalid branch_id={branch_id!r}")
    root = group_root.resolve()
    candidate = (root / branch_id).resolve()
    if candidate.parent != root:
        raise ValueError(f"branch_id escapes matched seed group: {branch_id!r}")
    return candidate


def collect_aligned_specs(
    pair_root: Path,
    instruction_manifest: InstructionManifest,
    *,
    pair_manifest_name: str = DEFAULT_PAIR_MANIFEST_NAME,
    collection_binding: CollectionBinding | None = None,
    allow_development_legacy_pairs: bool = False,
) -> tuple[list[AlignedSourceSpec], list[Path]]:
    root = Path(pair_root).expanduser().resolve()
    manifest_name = _validate_pair_manifest_name(pair_manifest_name)
    if collection_binding is None and not allow_development_legacy_pairs:
        raise ValueError(
            "scientific aligned-spec collection requires a READY "
            "collection_manifest.json binding"
        )
    if instruction_manifest.pair_manifest_name != manifest_name:
        raise ValueError(
            "instruction manifest was generated for pair manifest name "
            f"{instruction_manifest.pair_manifest_name!r}, not {manifest_name!r}"
        )
    manifests = (
        list(collection_binding.pair_manifest_paths)
        if collection_binding is not None
        else _discover_pair_manifests(root, pair_manifest_name=manifest_name)
    )
    selected_records = (
        list(collection_binding.pair_manifest_records)
        if collection_binding is not None
        else _pair_manifest_records(root, manifests)
    )
    selected_hashes = {
        record["relative_path"]: record["sha256"] for record in selected_records
    }
    if selected_hashes != dict(
        instruction_manifest.pair_manifest_sha256_by_relative_path
    ):
        raise ValueError(
            "selected pair manifests/path hashes disagree with the instruction "
            "manifest; regenerate the instruction manifest with the same explicit "
            "--pair-manifest-name"
        )
    by_key: dict[str, AlignedSourceSpec] = {}
    used_instruction_keys: set[tuple[str, int]] = set()
    for manifest_path in manifests:
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw.decode("utf-8"))
        scientific_canonical = validate_selected_pair_manifest(
            manifest_path,
            manifest,
            selected_manifest_name=manifest_name,
            allow_development_legacy_pairs=allow_development_legacy_pairs,
        )
        group_root = manifest_path.parent.resolve()
        declared_task = str(manifest["task_name"])
        declared_episode = int(manifest["shared_base_seed"])
        base_group_id = str(
            manifest.get("base_group_id")
            or f"{declared_task}:seed-{declared_episode:06d}"
        )
        if not base_group_id:
            raise ValueError(f"{manifest_path} has no base_group_id")
        task_context_hash = _require_sha256(
            manifest["task_context_hash"], "pair_manifest.task_context_hash"
        )
        role_schema_hash = _require_sha256(
            manifest["role_schema_hash"], "pair_manifest.role_schema_hash"
        )
        move_event_schema_sha256 = (
            _require_sha256(
                manifest["role_sidecar_contract"]["move_event_schema_sha256"],
                "pair_manifest.role_sidecar_contract.move_event_schema_sha256",
            )
            if scientific_canonical
            else ""
        )
        instruction = instruction_manifest.resolve(declared_task, declared_episode)
        used_instruction_keys.add((declared_task, declared_episode))
        for aligned in manifest["aligned_samples"]:
            if scientific_canonical:
                for name in ("estimand", "primary_eligible", "anchor_stage"):
                    if name not in aligned:
                        raise ValueError(
                            f"{manifest_path} aligned sample lacks required v2 {name}"
                        )
                if not isinstance(aligned["primary_eligible"], bool):
                    raise TypeError("aligned primary_eligible must be bool")
                estimand = str(aligned["estimand"])
                primary_eligible = aligned["primary_eligible"]
                anchor_stage = str(aligned["anchor_stage"])
            else:
                estimand = DEVELOPMENT_ESTIMAND
                primary_eligible = False
                anchor_stage = DEVELOPMENT_ANCHOR_STAGE
            pair_intervention_kind = str(aligned["intervention_kind"])
            sample_pair_uid = str(aligned["sample_pair_uid"])
            for member in aligned["members"]:
                task_id = str(member["task_id"])
                episode_id = int(member["episode_id"])
                branch_id = str(member["branch_id"])
                frame_index = int(member["frame_index"])
                if task_id != declared_task or episode_id != declared_episode:
                    raise ValueError(
                        f"aligned member task/episode disagrees with {manifest_path}"
                    )
                if frame_index < 0:
                    raise ValueError("aligned frame_index must be non-negative")
                _safe_branch_root(group_root, branch_id)
                sidecar_text = str(member.get("role_sidecar", ""))
                expected_sidecar = f"{branch_id}/{ROLE_SIDECAR_DIRECTORY}"
                if scientific_canonical and sidecar_text != expected_sidecar:
                    raise ValueError(
                        f"{task_id}/{episode_id}/{branch_id} role_sidecar must be "
                        f"{expected_sidecar!r}"
                    )
                sidecar_relative = Path(sidecar_text)
                if (
                    sidecar_relative.is_absolute()
                    or ".." in sidecar_relative.parts
                    or len(sidecar_relative.parts) != 2
                    or sidecar_relative.parts[0] != branch_id
                ):
                    raise ValueError(
                        f"{task_id}/{episode_id}/{branch_id} has unsafe role_sidecar "
                        f"path {sidecar_text!r}"
                    )
                role_sidecar_directory = sidecar_relative.parts[1]
                trajectory_sha = _require_sha256(
                    member["trajectory_sha256"], "aligned trajectory_sha256"
                )
                member_context = _require_sha256(
                    member["task_context_hash"], "aligned task_context_hash"
                )
                if member_context != task_context_hash:
                    raise ValueError("aligned task_context_hash disagrees with manifest")
                if scientific_canonical:
                    if (
                        member.get("estimand") != estimand
                        or member.get("primary_eligible") is not primary_eligible
                        or member.get("anchor_stage") != anchor_stage
                        or member.get("base_group_id") != base_group_id
                        or member.get("role_schema_hash") != role_schema_hash
                    ):
                        raise ValueError(
                            "scientific aligned member estimand/group/role contract "
                            "disagrees with its pair"
                        )
                    crosses_event = member.get("action_chunk_crosses_event")
                    if not isinstance(crosses_event, bool):
                        raise TypeError(
                            "scientific action_chunk_crosses_event must be bool"
                        )
                    crosses_event_known = True
                else:
                    crosses_event = False
                    crosses_event_known = False
                alignment_contract = AlignmentContract(
                    sample_pair_uid=sample_pair_uid,
                    pair_member=int(member["pair_member"]),
                    base_group_id=base_group_id,
                    pair_intervention_kind=pair_intervention_kind,
                    member_intervention_kind=str(member["intervention_kind"]),
                    estimand=estimand,
                    primary_eligible=bool(primary_eligible),
                    anchor_stage=anchor_stage,
                    action_chunk_crosses_event=bool(crosses_event),
                    action_chunk_crosses_event_known=crosses_event_known,
                )
                key = frozen_cache_key(task_id, episode_id, branch_id, frame_index)
                spec = AlignedSourceSpec(
                    cache_key=key,
                    task_id=task_id,
                    episode_id=episode_id,
                    branch_id=branch_id,
                    frame_index=frame_index,
                    event_index=int(member["event_index"]),
                    phase_index=int(member["phase_index"]),
                    progress_bin=int(member["progress_bin"]),
                    phase_progress=float(member["phase_progress"]),
                    trajectory_sha256=trajectory_sha,
                    task_context_hash=task_context_hash,
                    role_schema_hash=role_schema_hash,
                    move_event_schema_sha256=move_event_schema_sha256,
                    role_sidecar_directory=role_sidecar_directory,
                    scientific_canonical=scientific_canonical,
                    alignment_contracts=(alignment_contract,),
                    instruction=instruction,
                    group_root=group_root,
                    pair_manifest_path=manifest_path.resolve(),
                )
                previous = by_key.get(key)
                if previous is not None:
                    if replace(previous, alignment_contracts=()) != replace(
                        spec, alignment_contracts=()
                    ):
                        raise ValueError(
                            f"duplicate cache key has conflicting source metadata: {key}"
                        )
                    contracts = tuple(
                        sorted(
                            {
                                *previous.alignment_contracts,
                                *spec.alignment_contracts,
                            },
                            key=lambda item: (
                                item.sample_pair_uid,
                                item.pair_member,
                                item.pair_intervention_kind,
                            ),
                        )
                    )
                    by_key[key] = replace(
                        previous, alignment_contracts=contracts
                    )
                else:
                    by_key[key] = spec
    if not by_key:
        raise ValueError("pair manifests contain no aligned source rows")
    unused_instructions = sorted(
        set(instruction_manifest.by_task_episode) - used_instruction_keys
    )
    if unused_instructions:
        raise ValueError(
            "instruction manifest contains assignments outside pair_root; "
            f"first={unused_instructions[:10]}"
        )
    return [by_key[key] for key in sorted(by_key)], manifests


def _import_h5py():
    try:
        import h5py
    except ImportError as error:
        raise RuntimeError(
            "h5py is required to read official RoboTwin branch trajectories"
        ) from error
    return h5py


def expert_action_window(
    frame_index: int, action_horizon: int, frame_count: int
) -> slice:
    """Map a raw observation frame to the official LeRobot action window."""

    frame = int(frame_index)
    horizon = int(action_horizon)
    count = int(frame_count)
    if frame < 0 or horizon <= 0 or count <= 0:
        raise ValueError("frame, horizon and frame_count must be valid positive bounds")
    start = frame + 1
    stop = start + horizon
    if stop > count:
        raise ValueError(
            f"frame={frame} lacks a complete {horizon}-step next-state action "
            f"window in frame_count={count}"
        )
    return slice(start, stop)


def _load_branch_json(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"branch manifest must be a JSON object: {path}")
    return payload, hashlib.sha256(raw).hexdigest()


def _audit_branch(
    specs: Sequence[AlignedSourceSpec],
    *,
    action_horizon: int,
) -> BranchAudit:
    if not specs:
        raise ValueError("cannot audit an empty branch")
    first = specs[0]
    branch_root = _safe_branch_root(first.group_root, first.branch_id)
    for spec in specs:
        if (
            spec.group_root != first.group_root
            or spec.task_id != first.task_id
            or spec.episode_id != first.episode_id
            or spec.branch_id != first.branch_id
            or spec.trajectory_sha256 != first.trajectory_sha256
        ):
            raise ValueError("branch audit received inconsistent aligned specs")

    branch_manifest_path = branch_root / "branch_manifest.json"
    hdf5_path = branch_root / "data" / "episode0.hdf5"
    trajectory_path = branch_root / "_traj_data" / "episode0.pkl"
    sidecar_root = branch_root / first.role_sidecar_directory
    sidecar_path = sidecar_root / "frames.npz"
    sidecar_manifest_path = sidecar_root / "manifest.json"
    for path in (
        branch_manifest_path,
        hdf5_path,
        trajectory_path,
        sidecar_path,
        sidecar_manifest_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"required official branch artifact is missing: {path}")

    branch, branch_manifest_sha = _load_branch_json(branch_manifest_path)
    exact = {
        "task_name": first.task_id,
        "seed": first.episode_id,
        "branch_id": first.branch_id,
        "trajectory_sha256": first.trajectory_sha256,
        "expert_replanned": True,
        "replan_provenance": REPLAN_PROVENANCE,
        "need_plan": True,
        "official_expert_entrypoint": "play_once",
        "action_path_reused": False,
    }
    for name, expected in exact.items():
        if branch.get(name) != expected:
            raise ValueError(
                f"{branch_manifest_path} {name}={branch.get(name)!r}, "
                f"expected {expected!r}"
            )

    with trajectory_path.open("rb") as handle:
        trajectory = pickle.load(handle)
    if not isinstance(trajectory, Mapping):
        raise TypeError(f"saved trajectory must be a mapping: {trajectory_path}")
    if "left_joint_path" not in trajectory or "right_joint_path" not in trajectory:
        raise ValueError(f"saved trajectory lacks left/right joint paths: {trajectory_path}")
    computed_trajectory = trajectory_fingerprint(
        trajectory["left_joint_path"], trajectory["right_joint_path"]
    )
    if computed_trajectory != first.trajectory_sha256:
        raise ValueError(
            f"saved trajectory fingerprint disagrees with branch manifest: {trajectory_path}"
        )

    sidecar_manifest_raw = sidecar_manifest_path.read_bytes()
    sidecar_manifest = json.loads(sidecar_manifest_raw.decode("utf-8"))
    if not isinstance(sidecar_manifest, Mapping):
        raise TypeError(f"role-sidecar manifest must be an object: {sidecar_manifest_path}")
    if first.scientific_canonical:
        exact_sidecar = {
            "format": ROLE_SIDECAR_FORMAT,
            "schema_version": ROLE_SIDECAR_VERSION,
            "status": "complete",
            "task_name": first.task_id,
            "seed": first.episode_id,
            "branch_id": first.branch_id,
            "move_event_schema_version": MOVE_EVENT_SCHEMA_VERSION,
            "move_event_schema_sha256": first.move_event_schema_sha256,
            "role_schema_sha256": first.role_schema_hash,
        }
        for name, expected in exact_sidecar.items():
            if sidecar_manifest.get(name) != expected:
                raise ValueError(
                    f"{sidecar_manifest_path} {name}="
                    f"{sidecar_manifest.get(name)!r}, expected {expected!r}"
                )

    with np.load(sidecar_path, allow_pickle=False) as sidecar:
        required_sidecar = {
            "event_index",
            "phase_index",
            "progress_bin",
            "phase_progress",
        }
        if first.scientific_canonical:
            required_sidecar |= {
                "raw_move_index",
                "action_chunk_event_index",
                "action_chunk_complete",
                "action_chunk_crosses_event",
                "action_chunk_event_transition_count",
            }
        missing_sidecar = sorted(required_sidecar - set(sidecar.files))
        if missing_sidecar:
            raise ValueError(f"{sidecar_path} missing arrays: {missing_sidecar}")
        sidecar_lengths = {len(np.asarray(sidecar[name])) for name in required_sidecar}
        if len(sidecar_lengths) != 1 or next(iter(sidecar_lengths)) <= 0:
            raise ValueError(f"invalid role-sidecar lengths: {sidecar_lengths}")
        frame_count = next(iter(sidecar_lengths))
        for spec in specs:
            if spec.frame_index >= frame_count:
                raise ValueError(f"{spec.cache_key} frame is outside role sidecar")
            for name, expected in (
                ("event_index", spec.event_index),
                ("phase_index", spec.phase_index),
                ("progress_bin", spec.progress_bin),
            ):
                if int(sidecar[name][spec.frame_index]) != expected:
                    raise ValueError(f"{spec.cache_key} sidecar {name} disagrees")
            if not np.isclose(
                float(sidecar["phase_progress"][spec.frame_index]),
                spec.phase_progress,
                atol=1e-7,
            ):
                raise ValueError(f"{spec.cache_key} sidecar phase_progress disagrees")
            if spec.scientific_canonical:
                declared_crossings = {
                    contract.action_chunk_crosses_event
                    for contract in spec.alignment_contracts
                }
                if len(declared_crossings) != 1:
                    raise ValueError(
                        f"{spec.cache_key} has conflicting aligned action-event "
                        "crossing declarations"
                    )
                if (
                    not bool(sidecar["action_chunk_complete"][spec.frame_index])
                    or bool(sidecar["action_chunk_crosses_event"][spec.frame_index])
                    != next(iter(declared_crossings))
                ):
                    raise ValueError(
                        f"{spec.cache_key} v2 sidecar action-event contract disagrees"
                    )

    if (
        int(branch.get("num_role_frames", -1)) != frame_count
        or int(sidecar_manifest.get("num_frames", -1)) != frame_count
    ):
        raise ValueError(
            f"{branch_manifest_path} num_role_frames disagrees with role sidecar"
        )
    h5py = _import_h5py()
    required_hdf5 = ["joint_action/vector"] + [
        f"observation/{camera}/rgb" for camera in CAMERA_NAMES
    ]
    with h5py.File(hdf5_path, "r") as episode:
        missing_hdf5 = [name for name in required_hdf5 if name not in episode]
        if missing_hdf5:
            raise ValueError(f"{hdf5_path} missing datasets: {missing_hdf5}")
        lengths = {name: int(episode[name].shape[0]) for name in required_hdf5}
        if set(lengths.values()) != {frame_count}:
            raise ValueError(
                f"HDF5/sidecar frame counts disagree for {branch_root}: {lengths}, "
                f"sidecar={frame_count}"
            )
        action_shape = tuple(episode["joint_action/vector"].shape)
        if len(action_shape) != 2 or action_shape[1] != REQUIRED_ACTION_DIM:
            raise ValueError(
                f"joint_action/vector must be [F,{REQUIRED_ACTION_DIM}], got "
                f"{action_shape} in {hdf5_path}"
            )
        incomplete = []
        for spec in specs:
            try:
                expert_action_window(spec.frame_index, action_horizon, frame_count)
            except ValueError:
                incomplete.append(spec.cache_key)
        if incomplete:
            raise ValueError(
                f"{len(incomplete)} aligned rows lack a complete {action_horizon}-step "
                "official expert chunk; no padding or frame substitution is allowed; "
                f"first={incomplete[:5]}"
            )
        for spec in specs:
            window = expert_action_window(
                spec.frame_index, action_horizon, frame_count
            )
            action = np.asarray(
                episode["joint_action/vector"][window],
                dtype=np.float32,
            )
            if action.shape != (action_horizon, REQUIRED_ACTION_DIM) or not bool(
                np.isfinite(action).all()
            ):
                raise ValueError(f"{spec.cache_key} has an invalid expert action chunk")
            for camera in CAMERA_NAMES:
                encoded = bytes(
                    episode[f"observation/{camera}/rgb"][spec.frame_index]
                )
                if not encoded:
                    raise ValueError(f"{spec.cache_key} has empty {camera} JPEG bytes")

    return BranchAudit(
        task_id=first.task_id,
        episode_id=first.episode_id,
        branch_id=first.branch_id,
        branch_root=branch_root,
        hdf5_path=hdf5_path,
        trajectory_path=trajectory_path,
        sidecar_path=sidecar_path,
        sidecar_manifest_path=sidecar_manifest_path,
        frame_count=frame_count,
        hdf5_sha256=sha256_file(hdf5_path),
        trajectory_file_sha256=sha256_file(trajectory_path),
        branch_manifest_sha256=branch_manifest_sha,
        sidecar_sha256=sha256_file(sidecar_path),
        sidecar_manifest_sha256=hashlib.sha256(sidecar_manifest_raw).hexdigest(),
    )


def audit_source_branches(
    specs: Sequence[AlignedSourceSpec],
    *,
    action_horizon: int,
) -> dict[tuple[Path, str], BranchAudit]:
    if int(action_horizon) <= 0:
        raise ValueError("action_horizon must be positive")
    grouped: dict[tuple[Path, str], list[AlignedSourceSpec]] = defaultdict(list)
    for spec in specs:
        grouped[(spec.group_root, spec.branch_id)].append(spec)
    audits: dict[tuple[Path, str], BranchAudit] = {}
    for key in sorted(grouped, key=lambda item: (str(item[0]), item[1])):
        audits[key] = _audit_branch(
            sorted(grouped[key], key=lambda spec: spec.frame_index),
            action_horizon=int(action_horizon),
        )
    return audits


def _assert_branch_audit_unchanged(audit: BranchAudit) -> None:
    expected = {
        audit.hdf5_path: audit.hdf5_sha256,
        audit.trajectory_path: audit.trajectory_file_sha256,
        audit.branch_root / "branch_manifest.json": audit.branch_manifest_sha256,
        audit.sidecar_path: audit.sidecar_sha256,
        audit.sidecar_manifest_path: audit.sidecar_manifest_sha256,
    }
    changed: dict[str, dict[str, str]] = {}
    for path, wanted in expected.items():
        computed = sha256_file(path)
        if computed != wanted:
            changed[str(path)] = {"computed": computed, "audited": wanted}
    if changed:
        raise RuntimeError(f"source branch changed after preflight audit: {changed}")


def _decode_robotwin_rgb(encoded: bytes, *, source: str) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(encoded)) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    except Exception as error:
        raise ValueError(f"could not decode official RoboTwin JPEG {source}") from error
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError(f"decoded RGB must be [H,W,3], got {rgb.shape} for {source}")


    return np.ascontiguousarray(rgb[..., ::-1])


def _observation_hash(
    spec: AlignedSourceSpec,
    *,
    encoded_images: Mapping[str, bytes],
    state: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    fields: list[tuple[str, bytes]] = [
        ("semantics", OBSERVATION_HASH_SEMANTICS.encode("utf-8")),
        ("cache_key", spec.cache_key.encode("utf-8")),
    ]
    fields.extend((f"{camera}.jpeg", encoded_images[camera]) for camera in CAMERA_NAMES)
    canonical_state = np.ascontiguousarray(state, dtype="<f4")
    fields.append(("joint_action.vector.float32_le", canonical_state.tobytes()))
    for name, value in fields:
        name_bytes = name.encode("utf-8")
        digest.update(len(name_bytes).to_bytes(8, "little"))
        digest.update(name_bytes)
        digest.update(len(value).to_bytes(8, "little"))
        digest.update(value)
    return digest.hexdigest()


def iter_source_rows(
    specs: Sequence[AlignedSourceSpec],
    audits: Mapping[tuple[Path, str], BranchAudit],
    *,
    action_horizon: int,
) -> Iterator[tuple[AlignedSourceSpec, BranchAudit, dict[str, Any], np.ndarray, str]]:
    h5py = _import_h5py()
    grouped: dict[tuple[Path, str], list[AlignedSourceSpec]] = defaultdict(list)
    for spec in specs:
        grouped[(spec.group_root, spec.branch_id)].append(spec)
    for key in sorted(grouped, key=lambda item: (str(item[0]), item[1])):
        audit = audits[key]
        _assert_branch_audit_unchanged(audit)
        with h5py.File(audit.hdf5_path, "r") as episode:
            for spec in sorted(grouped[key], key=lambda item: item.frame_index):
                encoded_images = {
                    camera: bytes(
                        episode[f"observation/{camera}/rgb"][spec.frame_index]
                    )
                    for camera in CAMERA_NAMES
                }
                state = np.asarray(
                    episode["joint_action/vector"][spec.frame_index],
                    dtype=np.float32,
                )
                window = expert_action_window(
                    spec.frame_index, action_horizon, audit.frame_count
                )
                target = np.asarray(
                    episode["joint_action/vector"][window],
                    dtype=np.float32,
                )
                if state.shape != (REQUIRED_ACTION_DIM,) or target.shape != (
                    action_horizon,
                    REQUIRED_ACTION_DIM,
                ):
                    raise ValueError(f"{spec.cache_key} action/state shape changed after audit")
                if not bool(np.isfinite(state).all() and np.isfinite(target).all()):
                    raise ValueError(f"{spec.cache_key} action/state contains non-finite data")
                observation = {
                    "observation": {
                        camera: {
                            "rgb": _decode_robotwin_rgb(
                                encoded_images[camera],
                                source=f"{audit.hdf5_path}:{camera}:{spec.frame_index}",
                            )
                        }
                        for camera in CAMERA_NAMES
                    },
                    "joint_action": {"vector": state},
                }
                yield (
                    spec,
                    audit,
                    observation,
                    target,
                    _observation_hash(
                        spec, encoded_images=encoded_images, state=state
                    ),
                )
        _assert_branch_audit_unchanged(audit)


class FrozenImageWAMPredictor:
    """Capture canonical base FLUX.2 action and its final action-token hidden."""

    def __init__(self, policy: Any) -> None:
        self.policy = policy
        model = policy.model
        if str(getattr(model, "stack", "")).lower() != "flux2":
            raise ValueError("frozen cache producer supports canonical FLUX.2 ImageWAM only")
        if bool(getattr(model, "mask_enabled", False)):
            raise ValueError(
                "cache base action must come from unmodified base ImageWAM; "
                "mask-conditioned models are forbidden"
            )
        if bool(getattr(model, "target_module_enabled", False)) or any(
            getattr(model, name, None) is not None
            for name in (
                "target_geometry_module",
                "target_action_residual_expert",
                "target_action_xyz_adapter",
            )
        ):
            raise ValueError(
                "cache base action must come from base ImageWAM; Target3D/target "
                "modules are forbidden"
            )
        if getattr(policy, "seed", None) is None:
            raise ValueError("frozen ImageWAM inference requires an explicit seed")
        if int(getattr(policy, "num_inference_steps", 0)) <= 0:
            raise ValueError("num_inference_steps must be positive")
        if int(getattr(policy, "action_horizon", 0)) <= 0:
            raise ValueError("action_horizon must be positive")
        head = getattr(getattr(model, "action_expert", None), "head", None)
        if head is None or not hasattr(head, "register_forward_pre_hook"):
            raise TypeError("FLUX.2 action_expert.head does not support hidden capture")
        load_audit = getattr(model, "last_checkpoint_load_audit", None)
        if not isinstance(load_audit, Mapping):
            raise RuntimeError("model did not expose a checkpoint load audit")
        if (
            load_audit.get("source") != "mot"
            or list(load_audit.get("missing_keys", ()))
            or list(load_audit.get("unexpected_keys", ()))
            or load_audit.get("proprio_encoder") != "loaded_strict"
        ):
            raise RuntimeError(
                "canonical checkpoint did not load a complete MoT/proprio state: "
                f"{dict(load_audit)}"
            )
        self.checkpoint_load_audit = dict(load_audit)
        model.eval()
        model.requires_grad_(False)

    def predict(
        self, observation: Mapping[str, Any], instruction: str
    ) -> tuple[np.ndarray, np.ndarray]:
        if not str(instruction).strip():
            raise ValueError("instruction must be non-empty")
        count = 0
        final_tokens = None

        def capture_head_input(module: Any, args: tuple[Any, ...]) -> None:
            del module
            nonlocal count, final_tokens
            if not args:
                raise RuntimeError("action-head hook received no token input")
            tokens = args[0]
            if getattr(tokens, "ndim", None) != 3:
                raise RuntimeError(
                    f"action-head tokens must be [B,T,H], got "
                    f"{getattr(tokens, 'shape', None)}"
                )
            count += 1
            final_tokens = tokens.detach().to(device="cpu").float().clone()

        head = self.policy.model.action_expert.head
        handle = head.register_forward_pre_hook(capture_head_input)
        try:
            action = self.policy._infer_action_chunk(
                observation=dict(observation), instruction=str(instruction)
            )
        finally:
            handle.remove()
        expected_calls = int(self.policy.num_inference_steps)
        if count != expected_calls:
            raise RuntimeError(
                f"captured {count} action-head calls, expected {expected_calls}; "
                "refuse an ambiguous hidden definition"
            )
        if final_tokens is None:
            raise RuntimeError("no final action hidden was captured")
        tokens = final_tokens.numpy()
        expected_horizon = int(self.policy.action_horizon)
        if tokens.shape[0] != 1 or tokens.shape[1] != expected_horizon:
            raise RuntimeError(
                f"final action tokens must be [1,{expected_horizon},H], got {tokens.shape}"
            )
        hidden = tokens[0].mean(axis=0, dtype=np.float32)
        action_array = np.asarray(action, dtype=np.float32)
        if action_array.ndim != 2 or action_array.shape[0] != expected_horizon:
            raise RuntimeError(
                f"base action must be [{expected_horizon},D], got {action_array.shape}"
            )
        if not bool(np.isfinite(action_array).all() and np.isfinite(hidden).all()):
            raise ValueError("frozen ImageWAM action/hidden contains non-finite values")
        return action_array, hidden


def _cache_payload(
    rows: Sequence[Mapping[str, Any]],
    *,
    pair_manifest_name: str,
    selected_pair_manifests: Sequence[Mapping[str, str]],
    checkpoint_sha256: str,
    action_normalization_sha256: str,
    instruction_manifest: InstructionManifest,
    inference_config_sha256: str,
    checkpoint_step: int,
    release_config_sha256: str,
    flux2_model_sha256: str,
    ae_model_sha256: str,
    flux2_source_sha256: str,
    qwen3_model_sha256: str,
    collection_binding: CollectionBinding | None,
    cache_provenance: str = CACHE_PROVENANCE,
) -> dict[str, np.ndarray]:
    if not rows:
        raise ValueError("cannot write an empty frozen cache")
    if cache_provenance not in {CACHE_PROVENANCE, DEVELOPMENT_CACHE_PROVENANCE}:
        raise ValueError(f"unsupported cache provenance: {cache_provenance!r}")
    manifest_name = _validate_pair_manifest_name(pair_manifest_name)
    normalized_manifest_records: list[dict[str, str]] = []
    seen_manifest_paths: set[str] = set()
    for index, record in enumerate(selected_pair_manifests):
        if not isinstance(record, Mapping):
            raise TypeError(f"selected_pair_manifests[{index}] must be a mapping")
        relative_path = _validate_pair_manifest_relative_path(
            record.get("relative_path", ""), manifest_name
        )
        manifest_sha = _require_sha256(
            record.get("sha256"), f"selected_pair_manifests[{index}].sha256"
        )
        if relative_path in seen_manifest_paths:
            raise ValueError(f"duplicate selected pair manifest: {relative_path}")
        seen_manifest_paths.add(relative_path)
        normalized_manifest_records.append(
            {"relative_path": relative_path, "sha256": manifest_sha}
        )
    normalized_manifest_records.sort(key=lambda record: record["relative_path"])
    if not normalized_manifest_records:
        raise ValueError("selected_pair_manifests must not be empty")
    pair_manifest_selection_sha = _canonical_hash(
        {
            "pair_manifest_name": manifest_name,
            "selected_pair_manifests": normalized_manifest_records,
        }
    )
    if cache_provenance == CACHE_PROVENANCE:
        if collection_binding is None or not collection_binding.scientific_ready:
            raise ValueError(
                "scientific cache provenance requires a READY collection manifest"
            )
        if list(collection_binding.pair_manifest_records) != (
            normalized_manifest_records
        ):
            raise ValueError(
                "collection scientific-eligible pair set disagrees with cache set"
            )
    collection_bound = collection_binding is not None
    collection_manifest_name = (
        collection_binding.path.name if collection_binding is not None else ""
    )
    collection_manifest_sha256 = (
        collection_binding.sha256 if collection_binding is not None else ""
    )
    if collection_binding is not None:
        if collection_manifest_name != COLLECTION_MANIFEST_NAME:
            raise ValueError("collection manifest must use its canonical basename")
        _require_sha256(
            collection_manifest_sha256, "collection_manifest_sha256"
        )
    _require_sha256(checkpoint_sha256, "checkpoint_sha256")
    _require_sha256(action_normalization_sha256, "action_normalization_sha256")
    _require_sha256(instruction_manifest.sha256, "instruction_manifest.sha256")
    _require_sha256(inference_config_sha256, "inference_config_sha256")
    for name, value in (
        ("release_config_sha256", release_config_sha256),
        ("flux2_model_sha256", flux2_model_sha256),
        ("ae_model_sha256", ae_model_sha256),
        ("flux2_source_sha256", flux2_source_sha256),
        ("qwen3_model_sha256", qwen3_model_sha256),
    ):
        _require_sha256(value, name)
    for name, actual, expected in (
        ("checkpoint_sha256", checkpoint_sha256, CANONICAL_CHECKPOINT_SHA256),
        (
            "action_normalization_sha256",
            action_normalization_sha256,
            CANONICAL_DATASET_STATS_SHA256,
        ),
        (
            "release_config_sha256",
            release_config_sha256,
            CANONICAL_RELEASE_CONFIG_SHA256,
        ),
    ):
        if actual != expected:
            raise ValueError(f"{name} must equal pinned canonical SHA {expected}")
    string_fields = (
        "cache_key",
        "task_id",
        "branch_id",
        "base_group_id",
        "trajectory_sha256",
        "observation_sha256",
        "task_context_hash",
        "instruction_sha256",
        "instruction_source",
        "prompt_sha256",
        "inference_task_context_hash",
        "source_hdf5_sha256",
        "source_trajectory_file_sha256",
        "source_branch_manifest_sha256",
        "source_role_sidecar_sha256",
        "source_role_sidecar_manifest_sha256",
        "role_schema_hash",
    )
    alignment_rows: list[dict[str, Any]] = []
    all_sources_canonical = True
    for index, row in enumerate(rows):
        for name in (
            "trajectory_sha256",
            "observation_sha256",
            "task_context_hash",
            "instruction_sha256",
            "prompt_sha256",
            "inference_task_context_hash",
            "source_hdf5_sha256",
            "source_trajectory_file_sha256",
            "source_branch_manifest_sha256",
            "source_role_sidecar_sha256",
            "source_role_sidecar_manifest_sha256",
            "role_schema_hash",
        ):
            _require_sha256(row[name], f"rows[{index}].{name}")
        source_canonical = row.get("scientific_canonical")
        if not isinstance(source_canonical, bool):
            raise TypeError(f"rows[{index}].scientific_canonical must be bool")
        all_sources_canonical = all_sources_canonical and source_canonical
        contracts = row.get("alignment_contracts")
        if not isinstance(contracts, (list, tuple)) or not contracts:
            raise ValueError(f"rows[{index}].alignment_contracts must be non-empty")
        for contract_index, contract in enumerate(contracts):
            normalized = (
                asdict(contract)
                if isinstance(contract, AlignmentContract)
                else dict(contract)
                if isinstance(contract, Mapping)
                else None
            )
            if normalized is None:
                raise TypeError(
                    f"rows[{index}].alignment_contracts[{contract_index}] invalid"
                )
            required_contract = {
                "sample_pair_uid",
                "pair_member",
                "base_group_id",
                "pair_intervention_kind",
                "member_intervention_kind",
                "estimand",
                "primary_eligible",
                "anchor_stage",
                "action_chunk_crosses_event",
                "action_chunk_crosses_event_known",
            }
            if set(normalized) != required_contract:
                raise ValueError(
                    f"rows[{index}] alignment contract fields disagree: "
                    f"{sorted(set(normalized) ^ required_contract)}"
                )
            if (
                not isinstance(normalized["primary_eligible"], bool)
                or not isinstance(normalized["action_chunk_crosses_event"], bool)
                or not isinstance(
                    normalized["action_chunk_crosses_event_known"], bool
                )
                or int(normalized["pair_member"]) not in (0, 1)
                or normalized["base_group_id"] != row["base_group_id"]
            ):
                raise ValueError(f"rows[{index}] has an invalid alignment contract")
            if not source_canonical and normalized["primary_eligible"]:
                raise ValueError(
                    "development legacy sources must force primary_eligible=false"
                )
            alignment_rows.append(
                {"alignment_cache_key": row["cache_key"], **normalized}
            )
        hidden = np.asarray(row["base_hidden"])
        base_action = np.asarray(row["base_action"])
        action_target = np.asarray(row["action_target"])
        if hidden.ndim != 1 or hidden.size <= 0:
            raise ValueError(f"rows[{index}].base_hidden must be non-empty [D]")
        if base_action.shape != (
            CANONICAL_ACTION_HORIZON,
            REQUIRED_ACTION_DIM,
        ):
            raise ValueError(
                f"rows[{index}].base_action must be "
                f"[{CANONICAL_ACTION_HORIZON},{REQUIRED_ACTION_DIM}]"
            )
        if action_target.shape != base_action.shape:
            raise ValueError(f"rows[{index}].action_target shape disagrees")
        if not bool(
            np.isfinite(hidden).all()
            and np.isfinite(base_action).all()
            and np.isfinite(action_target).all()
        ):
            raise ValueError(f"rows[{index}] contains non-finite model data")
    if cache_provenance == CACHE_PROVENANCE and not all_sources_canonical:
        raise ValueError(
            "scientific cache provenance requires only canonical collector-v2 sources"
        )
    alignment_rows.sort(
        key=lambda item: (
            str(item["alignment_cache_key"]),
            str(item["sample_pair_uid"]),
            int(item["pair_member"]),
        )
    )
    alignment_identities = {
        (
            row["alignment_cache_key"],
            row["sample_pair_uid"],
            int(row["pair_member"]),
        )
        for row in alignment_rows
    }
    if len(alignment_identities) != len(alignment_rows):
        raise ValueError("alignment contracts must be unique")
    payload: dict[str, np.ndarray] = {
        "schema_version": np.asarray(CACHE_SCHEMA_VERSION, dtype=np.int64),
        "provenance": np.asarray(cache_provenance),
        "scientific_canonical": np.asarray(
            cache_provenance == CACHE_PROVENANCE and all_sources_canonical,
            dtype=np.bool_,
        ),
        "collection_manifest_bound": np.asarray(
            collection_bound, dtype=np.bool_
        ),
        "collection_manifest_name": np.asarray(collection_manifest_name),
        "collection_manifest_sha256": np.asarray(
            collection_manifest_sha256
        ),
        "collection_manifest_format": np.asarray(
            collection_binding.format if collection_binding is not None else ""
        ),
        "collection_scientific_ready": np.asarray(
            bool(
                collection_binding is not None
                and collection_binding.scientific_ready
            ),
            dtype=np.bool_,
        ),
        "collection_pair_manifest_selection_sha256": np.asarray(
            pair_manifest_selection_sha if collection_bound else ""
        ),
        "checkpoint_sha256": np.asarray(checkpoint_sha256),
        "action_normalization_sha256": np.asarray(action_normalization_sha256),
        "base_action_source": np.asarray(BASE_ACTION_SOURCE),
        "base_action_semantics": np.asarray(BASE_ACTION_SEMANTICS),
        "expert_action_source": np.asarray(EXPERT_ACTION_SOURCE),
        "base_hidden_pooling": np.asarray(BASE_HIDDEN_POOLING),
        "hidden_capture": np.asarray(HIDDEN_CAPTURE),
        "observation_hash_semantics": np.asarray(OBSERVATION_HASH_SEMANTICS),
        "action_target_semantics": np.asarray(ACTION_TARGET_SEMANTICS),
        "image_decode_semantics": np.asarray(IMAGE_DECODE_SEMANTICS),
        "action_horizon": np.asarray(CANONICAL_ACTION_HORIZON, dtype=np.int64),
        "expert_action_offset": np.asarray(EXPERT_ACTION_OFFSET, dtype=np.int64),
        "action_dim": np.asarray(REQUIRED_ACTION_DIM, dtype=np.int64),
        "qwen_context_len": np.asarray(
            CANONICAL_QWEN_CONTEXT_LEN, dtype=np.int64
        ),
        "robotwin_camera_layout": np.asarray(CANONICAL_ROBOTWIN_CAMERA_LAYOUT),
        "instruction_manifest_sha256": np.asarray(instruction_manifest.sha256),
        "instruction_provenance": np.asarray(instruction_manifest.provenance),
        "pair_manifest_name": np.asarray(manifest_name),
        "pair_manifest_selection_sha256": np.asarray(
            pair_manifest_selection_sha
        ),
        "selected_pair_manifest_relative_path": np.asarray(
            [record["relative_path"] for record in normalized_manifest_records]
        ),
        "selected_pair_manifest_sha256": np.asarray(
            [record["sha256"] for record in normalized_manifest_records]
        ),
        "inference_config_sha256": np.asarray(inference_config_sha256),
        "checkpoint_step": np.asarray(int(checkpoint_step), dtype=np.int64),
        "canonical_release_repository": np.asarray(CANONICAL_RELEASE_REPOSITORY),
        "canonical_release_revision": np.asarray(CANONICAL_RELEASE_REVISION),
        "release_config_sha256": np.asarray(release_config_sha256),
        "flux2_model_sha256": np.asarray(flux2_model_sha256),
        "ae_model_sha256": np.asarray(ae_model_sha256),
        "flux2_source_sha256": np.asarray(flux2_source_sha256),
        "qwen3_model_sha256": np.asarray(qwen3_model_sha256),
        "episode_id": np.asarray([row["episode_id"] for row in rows], dtype=np.int64),
        "frame_index": np.asarray([row["frame_index"] for row in rows], dtype=np.int64),
        "action_chunk_complete": np.ones(len(rows), dtype=np.bool_),
        "row_scientific_canonical": np.asarray(
            [bool(row["scientific_canonical"]) for row in rows], dtype=np.bool_
        ),
        "base_hidden": np.stack([row["base_hidden"] for row in rows]).astype(
            np.float32
        ),
        "base_action": np.stack([row["base_action"] for row in rows]).astype(
            np.float32
        ),
        "action_target": np.stack([row["action_target"] for row in rows]).astype(
            np.float32
        ),
    }
    payload.update(
        {
            name: np.asarray([str(row[name]) for row in rows])
            for name in string_fields
        }
    )
    payload.update(
        {
            "alignment_cache_key": np.asarray(
                [row["alignment_cache_key"] for row in alignment_rows]
            ),
            "sample_pair_uid": np.asarray(
                [row["sample_pair_uid"] for row in alignment_rows]
            ),
            "pair_member": np.asarray(
                [row["pair_member"] for row in alignment_rows], dtype=np.int8
            ),
            "alignment_base_group_id": np.asarray(
                [row["base_group_id"] for row in alignment_rows]
            ),
            "pair_intervention_kind": np.asarray(
                [row["pair_intervention_kind"] for row in alignment_rows]
            ),
            "member_intervention_kind": np.asarray(
                [row["member_intervention_kind"] for row in alignment_rows]
            ),
            "estimand": np.asarray([row["estimand"] for row in alignment_rows]),
            "primary_eligible": np.asarray(
                [row["primary_eligible"] for row in alignment_rows], dtype=np.bool_
            ),
            "anchor_stage": np.asarray(
                [row["anchor_stage"] for row in alignment_rows]
            ),
            "action_chunk_crosses_event": np.asarray(
                [row["action_chunk_crosses_event"] for row in alignment_rows],
                dtype=np.bool_,
            ),
            "action_chunk_crosses_event_known": np.asarray(
                [row["action_chunk_crosses_event_known"] for row in alignment_rows],
                dtype=np.bool_,
            ),
        }
    )
    return payload


def _validate_cache_archive(
    path: Path, *, expected_provenance: str = CACHE_PROVENANCE
) -> dict[str, np.ndarray]:
    """Self-validate the exact cache subset consumed by the exporter."""

    required = {
        "schema_version",
        "provenance",
        "scientific_canonical",
        "collection_manifest_bound",
        "collection_manifest_name",
        "collection_manifest_sha256",
        "collection_manifest_format",
        "collection_scientific_ready",
        "collection_pair_manifest_selection_sha256",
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
        "base_group_id",
        "frame_index",
        "trajectory_sha256",
        "observation_sha256",
        "task_context_hash",
        "role_schema_hash",
        "source_hdf5_sha256",
        "source_trajectory_file_sha256",
        "source_branch_manifest_sha256",
        "source_role_sidecar_sha256",
        "source_role_sidecar_manifest_sha256",
        "action_chunk_complete",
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
        "base_hidden",
        "base_action",
        "action_target",
    }
    with np.load(path, allow_pickle=False) as archive:
        missing = sorted(required - set(archive.files))
        if missing:
            raise ValueError(f"frozen cache self-check missing fields: {missing}")
        arrays = {name: np.asarray(archive[name]).copy() for name in archive.files}
    if (
        int(np.asarray(arrays["schema_version"]).reshape(()).item())
        != CACHE_SCHEMA_VERSION
    ):
        raise ValueError(
            f"frozen cache schema_version must be {CACHE_SCHEMA_VERSION}; "
            "legacy caches are development-only"
        )
    scientific_canonical = np.asarray(arrays["scientific_canonical"])
    if scientific_canonical.shape != () or scientific_canonical.dtype != np.bool_:
        raise TypeError("scientific_canonical must be a bool scalar")
    expected_scientific = expected_provenance == CACHE_PROVENANCE
    if bool(scientific_canonical.item()) != expected_scientific:
        raise ValueError("scientific_canonical disagrees with cache provenance/mode")
    collection_bound = np.asarray(arrays["collection_manifest_bound"])
    collection_ready = np.asarray(arrays["collection_scientific_ready"])
    for name, value in (
        ("collection_manifest_bound", collection_bound),
        ("collection_scientific_ready", collection_ready),
    ):
        if value.shape != () or value.dtype != np.bool_:
            raise TypeError(f"{name} must be a bool scalar")
    collection_name = str(
        np.asarray(arrays["collection_manifest_name"]).reshape(()).item()
    )
    collection_format = str(
        np.asarray(arrays["collection_manifest_format"]).reshape(()).item()
    )
    collection_sha = str(
        np.asarray(arrays["collection_manifest_sha256"]).reshape(()).item()
    )
    collection_selection_sha = str(
        np.asarray(
            arrays["collection_pair_manifest_selection_sha256"]
        ).reshape(()).item()
    )
    if bool(collection_bound.item()):
        if collection_name != COLLECTION_MANIFEST_NAME:
            raise ValueError("bound collection manifest basename is not canonical")
        if collection_format != COLLECTION_FORMAT:
            raise ValueError("bound collection manifest format is not v2")
        _require_sha256(collection_sha, "collection_manifest_sha256")
        _require_sha256(
            collection_selection_sha,
            "collection_pair_manifest_selection_sha256",
        )
    elif any((collection_name, collection_format, collection_sha, collection_selection_sha)):
        raise ValueError("unbound collection metadata must be empty")
    if expected_scientific and (
        not bool(collection_bound.item())
        or not bool(collection_ready.item())
    ):
        raise ValueError(
            "scientific cache requires a bound scientific-ready collection"
        )
    for name, expected in (
        ("provenance", expected_provenance),
        ("base_action_source", BASE_ACTION_SOURCE),
        ("base_action_semantics", BASE_ACTION_SEMANTICS),
        ("expert_action_source", EXPERT_ACTION_SOURCE),
        ("base_hidden_pooling", BASE_HIDDEN_POOLING),
        ("hidden_capture", HIDDEN_CAPTURE),
        ("observation_hash_semantics", OBSERVATION_HASH_SEMANTICS),
        ("action_target_semantics", ACTION_TARGET_SEMANTICS),
        ("image_decode_semantics", IMAGE_DECODE_SEMANTICS),
        ("instruction_provenance", INSTRUCTION_PROVENANCE),
        ("robotwin_camera_layout", CANONICAL_ROBOTWIN_CAMERA_LAYOUT),
        ("canonical_release_repository", CANONICAL_RELEASE_REPOSITORY),
        ("canonical_release_revision", CANONICAL_RELEASE_REVISION),
    ):
        actual = str(np.asarray(arrays[name]).reshape(()).item())
        if actual != expected:
            raise ValueError(f"{name}={actual!r}, expected {expected!r}")
    for name in (
        "checkpoint_sha256",
        "action_normalization_sha256",
        "release_config_sha256",
        "flux2_model_sha256",
        "ae_model_sha256",
        "flux2_source_sha256",
        "qwen3_model_sha256",
        "instruction_manifest_sha256",
        "inference_config_sha256",
    ):
        _require_sha256(np.asarray(arrays[name]).reshape(()).item(), name)
    exact_hashes = {
        "checkpoint_sha256": CANONICAL_CHECKPOINT_SHA256,
        "action_normalization_sha256": CANONICAL_DATASET_STATS_SHA256,
        "release_config_sha256": CANONICAL_RELEASE_CONFIG_SHA256,
    }
    for name, expected in exact_hashes.items():
        actual = str(np.asarray(arrays[name]).reshape(()).item())
        if actual != expected:
            raise ValueError(f"{name}={actual!r}, expected pinned {expected!r}")
    for name, expected in (
        ("action_horizon", CANONICAL_ACTION_HORIZON),
        ("expert_action_offset", EXPERT_ACTION_OFFSET),
        ("action_dim", REQUIRED_ACTION_DIM),
        ("qwen_context_len", CANONICAL_QWEN_CONTEXT_LEN),
    ):
        actual = int(np.asarray(arrays[name]).reshape(()).item())
        if actual != expected:
            raise ValueError(f"{name}={actual}, expected {expected}")
    manifest_name = _validate_pair_manifest_name(
        np.asarray(arrays["pair_manifest_name"]).reshape(()).item()
    )
    if expected_scientific and manifest_name != DEFAULT_PAIR_MANIFEST_NAME:
        raise ValueError(
            "scientific cache must bind canonical pair_manifest.json"
        )
    manifest_paths = np.asarray(arrays["selected_pair_manifest_relative_path"])
    manifest_hashes = np.asarray(arrays["selected_pair_manifest_sha256"])
    if (
        manifest_paths.ndim != 1
        or manifest_paths.dtype.kind not in {"U", "S"}
        or manifest_hashes.shape != manifest_paths.shape
        or manifest_hashes.dtype.kind not in {"U", "S"}
        or len(manifest_paths) == 0
    ):
        raise ValueError("selected pair manifest paths/hashes must be string [M]")
    normalized_records = []
    for index, (relative_path, manifest_sha) in enumerate(
        zip(manifest_paths.astype(str), manifest_hashes.astype(str))
    ):
        normalized_records.append(
            {
                "relative_path": _validate_pair_manifest_relative_path(
                    relative_path, manifest_name
                ),
                "sha256": _require_sha256(
                    manifest_sha, f"selected_pair_manifest_sha256[{index}]"
                ),
            }
        )
    if len({record["relative_path"] for record in normalized_records}) != len(
        normalized_records
    ):
        raise ValueError("selected pair manifest relative paths must be unique")
    if normalized_records != sorted(
        normalized_records, key=lambda record: record["relative_path"]
    ):
        raise ValueError("selected pair manifest records must be path sorted")
    expected_selection_sha = _canonical_hash(
        {
            "pair_manifest_name": manifest_name,
            "selected_pair_manifests": normalized_records,
        }
    )
    declared_selection_sha = _require_sha256(
        np.asarray(arrays["pair_manifest_selection_sha256"]).reshape(()).item(),
        "pair_manifest_selection_sha256",
    )
    if declared_selection_sha != expected_selection_sha:
        raise ValueError("pair_manifest_selection_sha256 disagrees with bound records")
    if bool(collection_bound.item()) and (
        collection_selection_sha != declared_selection_sha
    ):
        raise ValueError(
            "collection pair-manifest selection disagrees with cache selection"
        )
    keys = np.asarray(arrays["cache_key"])
    if keys.ndim != 1 or keys.dtype.kind not in {"U", "S"} or len(keys) == 0:
        raise ValueError("cache_key must be a non-empty fixed-width string [N]")
    key_strings = keys.astype(str)
    n = len(key_strings)
    if len(set(key_strings.tolist())) != n:
        raise ValueError("cache_key must be unique")
    row_string_fields = (
        "task_id",
        "branch_id",
        "base_group_id",
        "trajectory_sha256",
        "observation_sha256",
        "task_context_hash",
        "instruction_sha256",
        "instruction_source",
        "prompt_sha256",
        "inference_task_context_hash",
        "source_hdf5_sha256",
        "source_trajectory_file_sha256",
        "source_branch_manifest_sha256",
        "source_role_sidecar_sha256",
        "source_role_sidecar_manifest_sha256",
        "role_schema_hash",
    )
    for name in row_string_fields:
        value = np.asarray(arrays[name])
        if value.shape != (n,) or value.dtype.kind not in {"U", "S"}:
            raise ValueError(f"{name} must be fixed-width string [N]")
    for name in (
        "trajectory_sha256",
        "observation_sha256",
        "task_context_hash",
        "instruction_sha256",
        "prompt_sha256",
        "inference_task_context_hash",
        "source_hdf5_sha256",
        "source_trajectory_file_sha256",
        "source_branch_manifest_sha256",
        "source_role_sidecar_sha256",
        "source_role_sidecar_manifest_sha256",
        "role_schema_hash",
    ):
        for index, value in enumerate(np.asarray(arrays[name]).astype(str)):
            _require_sha256(value, f"{name}[{index}]")
    if any(not value for value in np.asarray(arrays["instruction_source"]).astype(str)):
        raise ValueError("instruction_source rows must be non-empty")
    for name in ("episode_id", "frame_index"):
        value = np.asarray(arrays[name])
        if value.shape != (n,) or not np.issubdtype(value.dtype, np.integer):
            raise ValueError(f"{name} must be integer [N]")
    for index, key in enumerate(key_strings):
        expected = frozen_cache_key(
            str(arrays["task_id"][index]),
            int(arrays["episode_id"][index]),
            str(arrays["branch_id"][index]),
            int(arrays["frame_index"][index]),
        )
        if key != expected:
            raise ValueError(f"cache_key[{index}]={key!r}, expected {expected!r}")
    complete = np.asarray(arrays["action_chunk_complete"])
    if complete.shape != (n,) or complete.dtype != np.bool_ or not bool(complete.all()):
        raise ValueError("every cache row must contain a complete expert action chunk")
    row_canonical = np.asarray(arrays["row_scientific_canonical"])
    if row_canonical.shape != (n,) or row_canonical.dtype != np.bool_:
        raise TypeError("row_scientific_canonical must be bool [N]")
    if expected_scientific and not bool(row_canonical.all()):
        raise ValueError("scientific cache contains a noncanonical source row")

    alignment_string_fields = (
        "alignment_cache_key",
        "sample_pair_uid",
        "alignment_base_group_id",
        "pair_intervention_kind",
        "member_intervention_kind",
        "estimand",
        "anchor_stage",
    )
    alignment_keys = np.asarray(arrays["alignment_cache_key"])
    if alignment_keys.ndim != 1 or alignment_keys.dtype.kind not in {"U", "S"}:
        raise ValueError("alignment_cache_key must be fixed-width string [K]")
    k = len(alignment_keys)
    if k == 0:
        raise ValueError("cache must bind at least one aligned pair member")
    for name in alignment_string_fields:
        value = np.asarray(arrays[name])
        if value.shape != (k,) or value.dtype.kind not in {"U", "S"}:
            raise ValueError(f"{name} must be fixed-width string [K]")
    pair_member = np.asarray(arrays["pair_member"])
    if (
        pair_member.shape != (k,)
        or not np.issubdtype(pair_member.dtype, np.integer)
        or not bool(np.isin(pair_member, (0, 1)).all())
    ):
        raise ValueError("pair_member must be integer {0,1} [K]")
    for name in (
        "primary_eligible",
        "action_chunk_crosses_event",
        "action_chunk_crosses_event_known",
    ):
        value = np.asarray(arrays[name])
        if value.shape != (k,) or value.dtype != np.bool_:
            raise TypeError(f"{name} must be bool [K]")
    alignment_key_strings = alignment_keys.astype(str)
    sample_pair_uids = np.asarray(arrays["sample_pair_uid"]).astype(str)
    identities = set(
        zip(
            alignment_key_strings.tolist(),
            sample_pair_uids.tolist(),
            pair_member.astype(int).tolist(),
            strict=True,
        )
    )
    if len(identities) != k:
        raise ValueError("alignment contracts must be unique")
    key_to_row = {key: index for index, key in enumerate(key_strings.tolist())}
    if set(alignment_key_strings.tolist()) != set(key_strings.tolist()):
        raise ValueError("alignment table must cover exactly every cache key")
    for index, cache_key in enumerate(alignment_key_strings):
        row_index = key_to_row[cache_key]
        if str(arrays["alignment_base_group_id"][index]) != str(
            arrays["base_group_id"][row_index]
        ):
            raise ValueError("alignment/cache base_group_id mismatch")
        member_kind = str(arrays["member_intervention_kind"][index])
        pair_kind = str(arrays["pair_intervention_kind"][index])
        if (int(pair_member[index]) == 0 and member_kind != "base") or (
            int(pair_member[index]) == 1 and member_kind != pair_kind
        ):
            raise ValueError("alignment member kind disagrees with pair_member")
    estimand = np.asarray(arrays["estimand"]).astype(str)
    anchor_stage = np.asarray(arrays["anchor_stage"]).astype(str)
    primary_eligible = np.asarray(arrays["primary_eligible"])
    crosses_known = np.asarray(arrays["action_chunk_crosses_event_known"])
    pair_kinds = np.asarray(arrays["pair_intervention_kind"]).astype(str)
    if expected_scientific:
        if not bool(crosses_known.all()):
            raise ValueError("scientific cache has unknown action-event crossings")
        initial = estimand == "initial_state_layout_response"
        auxiliary = estimand == "trajectory_total_effect_auxiliary"
        if not bool((initial | auxiliary).all()):
            raise ValueError("scientific cache has an unknown estimand")
        if not bool(
            (
                (~initial)
                | (
                    anchor_stage
                    == "rollout_frame0_post_common_settle_pre_action"
                )
            ).all()
        ) or not bool(
            (
                (~auxiliary)
                | (anchor_stage == "semantic_event_progress_alignment")
            ).all()
        ):
            raise ValueError("scientific cache estimand/anchor_stage mismatch")
        if bool((primary_eligible & ~initial).any()) or bool(
            (
                primary_eligible
                & ~np.isin(pair_kinds, ("sham_replan", "m_shift", "g_shift"))
            ).any()
        ):
            raise ValueError("scientific primary eligibility is invalid")
        crosses_event = np.asarray(arrays["action_chunk_crosses_event"])
        if bool((primary_eligible & crosses_event).any()):
            raise ValueError(
                "scientific primary eligibility cannot include an action chunk "
                "that crosses an event"
            )
        row_indices = np.asarray(
            [key_to_row[key] for key in alignment_key_strings], dtype=np.int64
        )
        if bool((initial & (np.asarray(arrays["frame_index"])[row_indices] != 0)).any()):
            raise ValueError(
                "initial_state_layout_response must be anchored at frame_index=0"
            )
    else:
        legacy_rows = ~row_canonical[
            np.asarray([key_to_row[key] for key in alignment_key_strings])
        ]
        if bool(primary_eligible[legacy_rows].any()):
            raise ValueError("legacy development alignments cannot be primary eligible")
    for name in ("base_hidden", "base_action", "action_target"):
        value = np.asarray(arrays[name])
        if value.shape[0] != n or value.ndim < 2 or not np.issubdtype(
            value.dtype, np.number
        ):
            raise ValueError(f"{name} must be numeric [N,...]")
        if not bool(np.isfinite(value).all()):
            raise ValueError(f"{name} contains non-finite values")
    if arrays["base_hidden"].ndim != 2:
        raise ValueError("base_hidden must be pooled [N,D]")
    expected_action_shape = (
        n,
        CANONICAL_ACTION_HORIZON,
        REQUIRED_ACTION_DIM,
    )
    if (
        arrays["base_action"].shape != expected_action_shape
        or arrays["action_target"].shape != expected_action_shape
    ):
        raise ValueError(
            f"base_action/action_target must be {expected_action_shape}, got "
            f"{arrays['base_action'].shape}/{arrays['action_target'].shape}"
        )
    if float(np.std(arrays["base_hidden"])) <= 1e-10:
        raise ValueError("base_hidden is constant; likely placeholder data")
    return arrays


def _validate_dataset_stats(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise TypeError("dataset stats must be a JSON object")
    for family in ("state", "action"):
        default = payload.get(family, {}).get("default")
        if not isinstance(default, Mapping):
            raise ValueError(f"dataset stats missing {family}.default")
        mean = np.asarray(default.get("global_mean"), dtype=np.float64)
        std = np.asarray(default.get("global_std"), dtype=np.float64)
        if mean.shape != (REQUIRED_ACTION_DIM,) or std.shape != (
            REQUIRED_ACTION_DIM,
        ):
            raise ValueError(
                f"dataset stats {family}.default global mean/std must be "
                f"[{REQUIRED_ACTION_DIM}]"
            )
        if not bool(np.isfinite(mean).all() and np.isfinite(std).all()):
            raise ValueError(f"dataset stats {family}.default contains non-finite values")
        if bool((std <= 0).any()):
            raise ValueError(f"dataset stats {family}.default std must be positive")
    return dict(payload)


def _validate_release_config(path: Path, *, action_horizon: int) -> dict[str, Any]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CANONICAL_RELEASE_CONFIG_SHA256:
        raise ValueError(
            "release config is not the pinned canonical RoboTwin release config "
            f"from {CANONICAL_RELEASE_REPOSITORY}@{CANONICAL_RELEASE_REVISION}"
        )
    payload = yaml.safe_load(raw)
    if not isinstance(payload, Mapping):
        raise TypeError("release config must be a YAML mapping")
    try:
        train = payload["data"]["train"]
        val = payload["data"]["val"]
        model = payload["model"]
        processor = train["processor"]
    except (KeyError, TypeError) as error:
        raise ValueError("release config lacks data.train/data.val/model/processor") from error
    expected = {
        "data.train.num_frames": (train.get("num_frames"), 17),
        "data.train.concat_multi_camera": (
            train.get("concat_multi_camera"),
            "robotwin",
        ),
        "data.train.robotwin_camera_layout": (
            train.get("robotwin_camera_layout"),
            "compact_288x256",
        ),
        "data.train.qwen_context_len": (train.get("qwen_context_len"), 128),
        "data.train.context_len": (train.get("context_len"), 128),
        "data.val.qwen_context_len": (val.get("qwen_context_len"), 128),
        "data.val.context_len": (val.get("context_len"), 128),
        "processor.action_output_dim": (
            processor.get("action_output_dim"),
            REQUIRED_ACTION_DIM,
        ),
        "processor.proprio_output_dim": (
            processor.get("proprio_output_dim"),
            REQUIRED_ACTION_DIM,
        ),
        "model.variant": (model.get("variant"), "klein-base-4b"),
        "model.qwen_context_len": (model.get("qwen_context_len"), 128),
        "model.proprio_dim": (model.get("proprio_dim"), REQUIRED_ACTION_DIM),
        "model.action_dit_config.action_dim": (
            model.get("action_dit_config", {}).get("action_dim"),
            REQUIRED_ACTION_DIM,
        ),
        "model.action_dit_config.hidden_dim": (
            model.get("action_dit_config", {}).get("hidden_dim"),
            1024,
        ),
    }
    mismatches = {
        name: {"actual": actual, "expected": wanted}
        for name, (actual, wanted) in expected.items()
        if actual != wanted
    }
    if mismatches:
        raise ValueError(f"canonical release config contract mismatch: {mismatches}")
    configured_horizon = int(train["num_frames"]) - 1
    if int(action_horizon) != configured_horizon:
        raise ValueError(
            f"action_horizon={action_horizon} disagrees with canonical release "
            f"horizon={configured_horizon}"
        )
    model_target = str(model.get("_target_", ""))
    if model_target != "fastwam.runtime.create_fastwam_flux2_klein":
        raise ValueError(f"unexpected canonical release model target: {model_target!r}")
    if model.get("qwen3_model_spec") != "Qwen/Qwen3-4B":
        raise ValueError("canonical release must use Qwen/Qwen3-4B")
    return dict(payload)


def preflight(
    *,
    pair_root: Path,
    pair_manifest_name: str,
    checkpoint: Path,
    dataset_stats: Path,
    release_config: Path,
    flux2_model_path: Path,
    ae_model_path: Path,
    flux2_src_path: Path,
    qwen3_model_path: Path,
    instruction_manifest_path: Path,
    collection_manifest_path: Path | None,
    action_horizon: int,
    sim_task: str,
    robotwin_camera_layout: str,
    expected_checkpoint_sha256: str | None = None,
    expected_dataset_stats_sha256: str | None = None,
    allow_development_legacy_pairs: bool = False,
    require_scientific_collection: bool = True,
) -> tuple[
    dict[str, Any],
    list[AlignedSourceSpec],
    dict[tuple[Path, str], BranchAudit],
    InstructionManifest,
    CollectionBinding | None,
]:
    if int(action_horizon) <= 0:
        raise ValueError("action_horizon must be positive")
    sim_task_name = str(sim_task).strip()
    lowered_task = sim_task_name.lower()
    if not sim_task_name or "robotwin" not in lowered_task or "base" not in lowered_task:
        raise ValueError("sim_task must explicitly select a RoboTwin base ImageWAM recipe")
    if any(token in lowered_task for token in ("target3d", "residual", "adapter")):
        raise ValueError("sim_task must not select a target-conditioned recipe")
    if str(robotwin_camera_layout) != "compact_288x256":
        raise ValueError(
            "canonical RoboTwin release requires robotwin_camera_layout="
            "'compact_288x256'"
        )
    checkpoint = Path(checkpoint).expanduser().resolve()
    dataset_stats = Path(dataset_stats).expanduser().resolve()
    release_config = Path(release_config).expanduser().resolve()
    flux2_model_path = Path(flux2_model_path).expanduser().resolve()
    ae_model_path = Path(ae_model_path).expanduser().resolve()
    flux2_src_path = Path(flux2_src_path).expanduser().resolve()
    qwen3_model_path = Path(qwen3_model_path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint is not a file: {checkpoint}")
    if checkpoint.stat().st_size != CANONICAL_CHECKPOINT_SIZE:
        raise ValueError(
            f"checkpoint size={checkpoint.stat().st_size}, expected pinned RoboTwin "
            f"release size={CANONICAL_CHECKPOINT_SIZE}; partial/action-init/LIBERO "
            "weights are forbidden"
        )
    if not dataset_stats.is_file():
        raise FileNotFoundError(f"dataset stats are not a file: {dataset_stats}")
    if not release_config.is_file():
        raise FileNotFoundError(f"release config is not a file: {release_config}")
    if not flux2_model_path.is_file():
        raise FileNotFoundError(f"FLUX.2 base weights are not a file: {flux2_model_path}")
    if not ae_model_path.is_file():
        raise FileNotFoundError(f"FLUX.2 autoencoder weights are not a file: {ae_model_path}")
    if not flux2_src_path.is_dir():
        raise FileNotFoundError(f"FLUX.2 source is not a directory: {flux2_src_path}")
    if not qwen3_model_path.is_dir():
        raise FileNotFoundError(f"Qwen3-4B model is not a directory: {qwen3_model_path}")
    _validate_release_config(release_config, action_horizon=action_horizon)
    pair_root = Path(pair_root).expanduser().resolve()
    pair_manifest_name = _validate_pair_manifest_name(pair_manifest_name)
    collection_binding = load_collection_binding(
        pair_root=pair_root,
        collection_manifest_path=collection_manifest_path,
        pair_manifest_name=pair_manifest_name,
        require_scientific_ready=require_scientific_collection,
    )
    instruction_manifest = load_instruction_manifest(instruction_manifest_path)
    specs, manifests = collect_aligned_specs(
        pair_root,
        instruction_manifest,
        pair_manifest_name=pair_manifest_name,
        collection_binding=collection_binding,
        allow_development_legacy_pairs=(
            allow_development_legacy_pairs
            or not require_scientific_collection
        ),
    )
    pair_manifest_records = (
        list(collection_binding.pair_manifest_records)
        if collection_binding is not None
        else _pair_manifest_records(pair_root, manifests)
    )
    _validate_dataset_stats(dataset_stats)
    audits = audit_source_branches(specs, action_horizon=action_horizon)
    checkpoint_sha = sha256_file(checkpoint)
    stats_sha = sha256_file(dataset_stats)
    release_config_sha = sha256_file(release_config)
    flux2_model_sha = sha256_file(flux2_model_path)
    ae_model_sha = sha256_file(ae_model_path)
    flux2_source_sha = sha256_source_tree(flux2_src_path)
    qwen3_model_audit = _validate_qwen3_4b_directory(qwen3_model_path)
    qwen3_model_sha = sha256_model_directory(qwen3_model_path)
    if checkpoint_sha != CANONICAL_CHECKPOINT_SHA256:
        raise ValueError(
            f"checkpoint SHA={checkpoint_sha}, expected official RoboTwin release "
            f"SHA={CANONICAL_CHECKPOINT_SHA256}; action-init and LIBERO checkpoints "
            "are forbidden"
        )
    if stats_sha != CANONICAL_DATASET_STATS_SHA256:
        raise ValueError(
            f"dataset-stats SHA={stats_sha}, expected official RoboTwin release "
            f"SHA={CANONICAL_DATASET_STATS_SHA256}"
        )
    if release_config_sha != CANONICAL_RELEASE_CONFIG_SHA256:
        raise ValueError("release config changed after canonical validation")
    if expected_checkpoint_sha256 is not None:
        expected = _require_sha256(
            expected_checkpoint_sha256, "expected_checkpoint_sha256"
        )
        if checkpoint_sha != expected:
            raise ValueError(
                f"checkpoint SHA mismatch: computed={checkpoint_sha}, expected={expected}"
            )
    if expected_dataset_stats_sha256 is not None:
        expected = _require_sha256(
            expected_dataset_stats_sha256, "expected_dataset_stats_sha256"
        )
        if stats_sha != expected:
            raise ValueError(
                f"dataset-stats SHA mismatch: computed={stats_sha}, expected={expected}"
            )
    report = {
        "schema_version": 1,
        "status": "PASS",
        "mode": "preflight",
        "pair_root": str(pair_root),
        "pair_manifest_name": pair_manifest_name,
        "collection_manifest": (
            str(collection_binding.path) if collection_binding is not None else None
        ),
        "collection_manifest_name": (
            collection_binding.path.name if collection_binding is not None else None
        ),
        "collection_manifest_sha256": (
            collection_binding.sha256 if collection_binding is not None else None
        ),
        "collection_manifest_format": (
            collection_binding.format if collection_binding is not None else None
        ),
        "collection_scientific_ready": bool(
            collection_binding is not None
            and collection_binding.scientific_ready
        ),
        "selected_pair_manifests": pair_manifest_records,
        "manifest_count": len(manifests),
        "aligned_cache_row_count": len(specs),
        "branch_count": len(audits),
        "task_count": len({spec.task_id for spec in specs}),
        "episode_count": len({(spec.task_id, spec.episode_id) for spec in specs}),
        "action_horizon": int(action_horizon),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha,
        "canonical_release_repository": CANONICAL_RELEASE_REPOSITORY,
        "canonical_release_revision": CANONICAL_RELEASE_REVISION,
        "dataset_stats": str(dataset_stats),
        "action_normalization_sha256": stats_sha,
        "release_config": str(release_config),
        "release_config_sha256": release_config_sha,
        "flux2_model_path": str(flux2_model_path),
        "flux2_model_sha256": flux2_model_sha,
        "ae_model_path": str(ae_model_path),
        "ae_model_sha256": ae_model_sha,
        "flux2_src_path": str(flux2_src_path),
        "flux2_source_sha256": flux2_source_sha,
        "qwen3_model_path": str(qwen3_model_path),
        "qwen3_model_sha256": qwen3_model_sha,
        "qwen3_model_audit": qwen3_model_audit,
        "qwen_context_len": 128,
        "qwen_context_owner": "ImageWAM FLUX.2 text encoder (processor has no text context)",
        "instruction_manifest": str(
            Path(instruction_manifest_path).expanduser().resolve()
        ),
        "instruction_manifest_sha256": instruction_manifest.sha256,
        "sim_task": sim_task_name,
        "complete_action_chunks": True,
        "scientific_canonical": bool(
            require_scientific_collection
            and not allow_development_legacy_pairs
            and collection_binding is not None
            and collection_binding.scientific_ready
            and all(spec.scientific_canonical for spec in specs)
        ),
        "allow_development_legacy_pairs": bool(
            allow_development_legacy_pairs
        ),
        "model_loaded": False,
    }
    return report, specs, audits, instruction_manifest, collection_binding


def _load_real_policy(
    *,
    checkpoint: Path,
    dataset_stats: Path,
    release_config: Path,
    flux2_model_path: Path,
    ae_model_path: Path,
    flux2_src_path: Path,
    qwen3_model_path: Path,
    sim_cfg_name: str,
    sim_task: str,
    device: str,
    mixed_precision: str,
    action_horizon: int,
    num_inference_steps: int,
    seed: int,
    rand_device: str,
    robotwin_camera_layout: str,
) -> Any:
    try:
        from experiments.robotwin.imagewam_policy.deploy_policy import get_model
        from gae_wam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
    except ImportError as error:
        raise RuntimeError(
            "ImageWAM deployment dependencies are unavailable in this environment"
        ) from error
    if DEFAULT_PROMPT != PROMPT_TEMPLATE:
        raise RuntimeError("producer prompt template drifted from ImageWAM deployment")
    release_payload = yaml.safe_load(Path(release_config).read_text(encoding="utf-8"))
    release_model = release_payload["model"]
    copied_model_keys = (
        "variant",
        "qwen3_model_spec",
        "qwen_context_len",
        "proprio_dim",
        "mot_checkpoint_mixed_attn",
        "mot_gqa_implementation",
        "mot_force_flash_attention",
        "pack_proprio_after_text",
        "flux2_lora_config",
        "action_dit_config",
        "video_scheduler",
        "action_scheduler",
        "loss",
    )
    model_overrides = {key: release_model[key] for key in copied_model_keys}
    model_overrides.update(
        {
            "flux2_src_path": str(Path(flux2_src_path).resolve()),
            "flux2_model_path": str(Path(flux2_model_path).resolve()),
            "ae_model_path": str(Path(ae_model_path).resolve()),
            "qwen3_model_spec": str(Path(qwen3_model_path).resolve()),


            "action_dit_pretrained_path": None,
            "load_text_encoder": True,
        }
    )
    policy = get_model(
        {
            "sim_cfg_name": str(sim_cfg_name),
            "sim_task": str(sim_task),
            "ckpt_setting": str(checkpoint),
            "dataset_stats_path": str(dataset_stats),
            "device": str(device),
            "mixed_precision": str(mixed_precision),
            "action_horizon": int(action_horizon),
            "replan_steps": int(action_horizon),
            "num_inference_steps": int(num_inference_steps),
            "seed": int(seed),
            "rand_device": str(rand_device),
            "text_cfg_scale": 1.0,
            "negative_prompt": "",
            "tiled": False,
            "timing_enabled": False,
            "robotwin_camera_layout": str(robotwin_camera_layout),
            "target3d_runtime": {},
            "model_overrides": model_overrides,
        }
    )
    if int(policy.action_horizon) != int(action_horizon):
        raise RuntimeError("loaded policy action horizon disagrees with producer")
    if int(policy.num_inference_steps) != int(num_inference_steps):
        raise RuntimeError("loaded policy inference steps disagree with producer")
    if int(getattr(policy.model, "qwen_context_len", -1)) != 128:
        raise RuntimeError("loaded policy did not preserve release qwen_context_len=128")
    processor = getattr(policy, "processor", None)
    runtime_contract = {
        "model.qwen_context_len": int(
            getattr(policy.model, "qwen_context_len", -1)
        ),
        "processor.action_output_dim": int(
            getattr(processor, "action_output_dim", -1)
        ),
        "processor.proprio_output_dim": int(
            getattr(processor, "proprio_output_dim", -1)
        ),
        "processor.num_obs_steps": int(getattr(processor, "num_obs_steps", -1)),
        "processor.image_obs_steps": int(
            getattr(processor, "image_obs_steps", -1)
        ),
        "processor.num_output_cameras": int(
            getattr(processor, "num_output_cameras", -1)
        ),
        "policy.num_video_frames": int(getattr(policy, "_num_video_frames", -1)),
        "policy.robotwin_camera_layout": str(
            getattr(policy, "robotwin_camera_layout", "")
        ),
    }
    expected_runtime_contract = {
        "model.qwen_context_len": 128,
        "processor.action_output_dim": REQUIRED_ACTION_DIM,
        "processor.proprio_output_dim": REQUIRED_ACTION_DIM,
        "processor.num_obs_steps": 17,
        "processor.image_obs_steps": 2,
        "processor.num_output_cameras": 3,
        "policy.num_video_frames": 17,
        "policy.robotwin_camera_layout": "compact_288x256",
    }
    runtime_mismatches = {
        name: {"actual": runtime_contract[name], "expected": expected}
        for name, expected in expected_runtime_contract.items()
        if runtime_contract[name] != expected
    }
    if runtime_mismatches:
        raise RuntimeError(
            f"loaded release processor/model contract mismatch: {runtime_mismatches}"
        )
    policy.frozen_cache_runtime_audit = {
        **runtime_contract,
        "qwen_context_owner": (
            "ImageWAM FLUX.2 text encoder; ImageWAMProcessor has no text-context "
            "configuration"
        ),
    }
    return policy


def produce_cache(
    *,
    pair_root: Path,
    pair_manifest_name: str,
    checkpoint: Path,
    dataset_stats: Path,
    release_config: Path,
    flux2_model_path: Path,
    ae_model_path: Path,
    flux2_src_path: Path,
    qwen3_model_path: Path,
    instruction_manifest_path: Path,
    collection_manifest_path: Path | None,
    output: Path,
    sim_cfg_name: str,
    sim_task: str,
    device: str,
    mixed_precision: str,
    action_horizon: int,
    num_inference_steps: int,
    seed: int,
    rand_device: str,
    robotwin_camera_layout: str,
    expected_checkpoint_sha256: str | None = None,
    expected_dataset_stats_sha256: str | None = None,
    development_max_rows: int | None = None,
    allow_development_legacy_pairs: bool = False,
) -> dict[str, Any]:
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite frozen cache: {output}")
    development = (
        development_max_rows is not None or allow_development_legacy_pairs
    )
    (
        preflight_report,
        specs,
        audits,
        instruction_manifest,
        collection_binding,
    ) = preflight(
        pair_root=pair_root,
        pair_manifest_name=pair_manifest_name,
        checkpoint=checkpoint,
        dataset_stats=dataset_stats,
        release_config=release_config,
        flux2_model_path=flux2_model_path,
        ae_model_path=ae_model_path,
        flux2_src_path=flux2_src_path,
        qwen3_model_path=qwen3_model_path,
        instruction_manifest_path=instruction_manifest_path,
        collection_manifest_path=collection_manifest_path,
        action_horizon=action_horizon,
        sim_task=sim_task,
        robotwin_camera_layout=robotwin_camera_layout,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        expected_dataset_stats_sha256=expected_dataset_stats_sha256,
        allow_development_legacy_pairs=allow_development_legacy_pairs,
        require_scientific_collection=not development,
    )
    if development_max_rows is not None:
        if int(development_max_rows) <= 0:
            raise ValueError("development_max_rows must be positive")
        specs = specs[: int(development_max_rows)]
        if not specs:
            raise ValueError("development row selection is empty")
    cache_provenance = (
        DEVELOPMENT_CACHE_PROVENANCE if development else CACHE_PROVENANCE
    )
    inference_config = {
        "schema_version": 1,
        "sim_cfg_name": str(sim_cfg_name),
        "sim_task": str(sim_task),
        "device": str(device),
        "mixed_precision": str(mixed_precision),
        "action_horizon": int(action_horizon),
        "num_inference_steps": int(num_inference_steps),
        "seed": int(seed),
        "rand_device": str(rand_device),
        "robotwin_camera_layout": str(robotwin_camera_layout),
        "text_cfg_scale": 1.0,
        "negative_prompt": "",
        "tiled": False,
        "prompt_template": PROMPT_TEMPLATE,
        "hidden_capture": HIDDEN_CAPTURE,
        "checkpoint_sha256": preflight_report["checkpoint_sha256"],
        "action_normalization_sha256": preflight_report[
            "action_normalization_sha256"
        ],
        "instruction_manifest_sha256": instruction_manifest.sha256,
        "pair_manifest_name": preflight_report["pair_manifest_name"],
        "selected_pair_manifests": preflight_report["selected_pair_manifests"],
        "collection_manifest_sha256": preflight_report[
            "collection_manifest_sha256"
        ],
        "canonical_release_repository": CANONICAL_RELEASE_REPOSITORY,
        "canonical_release_revision": CANONICAL_RELEASE_REVISION,
        "release_config_sha256": preflight_report["release_config_sha256"],
        "flux2_model_sha256": preflight_report["flux2_model_sha256"],
        "ae_model_sha256": preflight_report["ae_model_sha256"],
        "flux2_source_sha256": preflight_report["flux2_source_sha256"],
        "qwen3_model_sha256": preflight_report["qwen3_model_sha256"],
        "qwen_context_len": 128,
        "development_max_rows": (
            int(development_max_rows) if development else None
        ),
        "allow_development_legacy_pairs": bool(
            allow_development_legacy_pairs
        ),
        "cache_provenance": cache_provenance,
    }
    policy = _load_real_policy(
        checkpoint=Path(checkpoint).expanduser().resolve(),
        dataset_stats=Path(dataset_stats).expanduser().resolve(),
        release_config=Path(release_config).expanduser().resolve(),
        flux2_model_path=Path(flux2_model_path).expanduser().resolve(),
        ae_model_path=Path(ae_model_path).expanduser().resolve(),
        flux2_src_path=Path(flux2_src_path).expanduser().resolve(),
        qwen3_model_path=Path(qwen3_model_path).expanduser().resolve(),
        sim_cfg_name=sim_cfg_name,
        sim_task=sim_task,
        device=device,
        mixed_precision=mixed_precision,
        action_horizon=action_horizon,
        num_inference_steps=num_inference_steps,
        seed=seed,
        rand_device=rand_device,
        robotwin_camera_layout=robotwin_camera_layout,
    )
    predictor = FrozenImageWAMPredictor(policy)
    runtime_audit = getattr(policy, "frozen_cache_runtime_audit", None)
    if not isinstance(runtime_audit, Mapping):
        raise RuntimeError("loaded policy did not expose its frozen-cache runtime audit")
    inference_config["checkpoint_load_audit"] = predictor.checkpoint_load_audit
    inference_config["runtime_contract"] = dict(runtime_audit)
    inference_config_sha = _canonical_hash(inference_config)
    rows: list[dict[str, Any]] = []
    determinism_checked = False
    for spec, audit, observation, target, observation_sha in iter_source_rows(
        specs, audits, action_horizon=action_horizon
    ):
        base_action, base_hidden = predictor.predict(
            observation, spec.instruction.instruction
        )
        if base_action.shape != target.shape:
            raise ValueError(
                f"{spec.cache_key} base/expert action shapes disagree: "
                f"{base_action.shape} vs {target.shape}"
            )
        if not determinism_checked:
            repeat_action, repeat_hidden = predictor.predict(
                observation, spec.instruction.instruction
            )
            if not (
                np.array_equal(base_action, repeat_action)
                and np.array_equal(base_hidden, repeat_hidden)
            ):
                raise RuntimeError(
                    "fixed-seed frozen inference was not exactly repeatable on the "
                    "first aligned row"
                )
            determinism_checked = True
        prompt = PROMPT_TEMPLATE.format(task=spec.instruction.instruction)
        rows.append(
            {
                "cache_key": spec.cache_key,
                "task_id": spec.task_id,
                "episode_id": spec.episode_id,
                "branch_id": spec.branch_id,
                "base_group_id": spec.alignment_contracts[0].base_group_id,
                "frame_index": spec.frame_index,
                "trajectory_sha256": spec.trajectory_sha256,
                "observation_sha256": observation_sha,
                "task_context_hash": spec.task_context_hash,
                "instruction_sha256": spec.instruction.sha256,
                "instruction_source": spec.instruction.source,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "inference_task_context_hash": _canonical_hash(
                    {
                        "pair_task_context_hash": spec.task_context_hash,
                        "instruction_sha256": spec.instruction.sha256,
                        "instruction_source": spec.instruction.source,
                        "arm_neutral": spec.instruction.arm_neutral,
                    }
                ),
                "source_hdf5_sha256": audit.hdf5_sha256,
                "source_trajectory_file_sha256": audit.trajectory_file_sha256,
                "source_branch_manifest_sha256": audit.branch_manifest_sha256,
                "source_role_sidecar_sha256": audit.sidecar_sha256,
                "source_role_sidecar_manifest_sha256": (
                    audit.sidecar_manifest_sha256
                ),
                "role_schema_hash": spec.role_schema_hash,
                "scientific_canonical": spec.scientific_canonical,
                "alignment_contracts": spec.alignment_contracts,
                "base_hidden": base_hidden,
                "base_action": base_action,
                "action_target": target,
            }
        )
    if len(rows) != len(specs):
        raise RuntimeError("source iterator did not produce every aligned cache row")
    pair_root_resolved = Path(pair_root).expanduser().resolve()
    if collection_binding is not None:
        current_collection_binding = load_collection_binding(
            pair_root=pair_root_resolved,
            collection_manifest_path=collection_binding.path,
            pair_manifest_name=preflight_report["pair_manifest_name"],
            require_scientific_ready=not development,
        )
        if current_collection_binding is None:
            raise RuntimeError("bound collection disappeared during inference")
        selected_now = list(current_collection_binding.pair_manifest_records)
        if current_collection_binding.sha256 != collection_binding.sha256:
            raise RuntimeError("collection manifest changed during frozen inference")
    else:
        selected_now = _pair_manifest_records(
            pair_root_resolved,
            _discover_pair_manifests(
                pair_root_resolved,
                pair_manifest_name=preflight_report["pair_manifest_name"],
            ),
        )
    if selected_now != preflight_report["selected_pair_manifests"]:
        raise RuntimeError("selected pair manifests changed during frozen inference")
    if sha256_file(Path(instruction_manifest_path)) != instruction_manifest.sha256:
        raise RuntimeError("instruction manifest changed during frozen inference")
    checkpoint_step_value = getattr(policy, "loaded_checkpoint_step", None)
    checkpoint_step = -1 if checkpoint_step_value is None else int(checkpoint_step_value)
    payload = _cache_payload(
        rows,
        pair_manifest_name=preflight_report["pair_manifest_name"],
        selected_pair_manifests=preflight_report["selected_pair_manifests"],
        checkpoint_sha256=preflight_report["checkpoint_sha256"],
        action_normalization_sha256=preflight_report[
            "action_normalization_sha256"
        ],
        instruction_manifest=instruction_manifest,
        inference_config_sha256=inference_config_sha,
        checkpoint_step=checkpoint_step,
        release_config_sha256=preflight_report["release_config_sha256"],
        flux2_model_sha256=preflight_report["flux2_model_sha256"],
        ae_model_sha256=preflight_report["ae_model_sha256"],
        flux2_source_sha256=preflight_report["flux2_source_sha256"],
        qwen3_model_sha256=preflight_report["qwen3_model_sha256"],
        collection_binding=collection_binding,
        cache_provenance=cache_provenance,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        prefix=f".{output.name}.", suffix=".npz", dir=output.parent, delete=False
    )
    temporary = Path(handle.name)
    handle.close()
    try:
        np.savez_compressed(temporary, **payload)
        validated = _validate_cache_archive(
            temporary, expected_provenance=cache_provenance
        )
        if set(validated["cache_key"].astype(str).tolist()) != {
            spec.cache_key for spec in specs
        }:
            raise RuntimeError("self-validated cache key set disagrees with manifests")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        **preflight_report,
        "mode": "produce",
        "output": str(output),
        "cache_row_count": len(rows),
        "hidden_dim": int(payload["base_hidden"].shape[1]),
        "action_shape": list(payload["base_action"].shape[1:]),
        "checkpoint_step": checkpoint_step,
        "checkpoint_load_audit": predictor.checkpoint_load_audit,
        "runtime_contract": dict(runtime_audit),
        "inference_config_sha256": inference_config_sha,
        "determinism_checked": determinism_checked,
        "model_loaded": True,
        "development": development,
        "exporter_compatible": not development,
        "cache_provenance": cache_provenance,
        "scientific_canonical": bool(payload["scientific_canonical"].item()),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-root", type=Path, required=True)
    parser.add_argument(
        "--pair-manifest-name",
        default=DEFAULT_PAIR_MANIFEST_NAME,
        help=(
            "Exact manifest basename to consume in every selected seed group. "
            "Defaults to pair_manifest.json; alternate files are never auto-selected."
        ),
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument(
        "--release-config",
        type=Path,
        help="Pinned official config.yaml; defaults to CHECKPOINT/../config.yaml.",
    )
    parser.add_argument(
        "--flux2-model-path",
        type=Path,
        default=os.environ.get("FLUX2_MODEL_PATH"),
        help="FLUX.2 klein-base-4B safetensors (or FLUX2_MODEL_PATH).",
    )
    parser.add_argument(
        "--ae-model-path",
        type=Path,
        default=os.environ.get("FLUX2_AE_MODEL_PATH"),
        help="FLUX.2 autoencoder safetensors (or FLUX2_AE_MODEL_PATH).",
    )
    parser.add_argument(
        "--flux2-src-path",
        type=Path,
        default=os.environ.get("FLUX2_SRC_PATH"),
        help="Pinned FLUX.2 source checkout (or FLUX2_SRC_PATH).",
    )
    parser.add_argument(
        "--qwen3-model-path",
        type=Path,
        default=os.environ.get("FLUX2_QWEN3_MODEL_PATH"),
        help="Local Qwen3-4B snapshot (or FLUX2_QWEN3_MODEL_PATH).",
    )
    parser.add_argument("--instruction-manifest", type=Path, required=True)
    parser.add_argument(
        "--collection-manifest",
        type=Path,
        help=(
            "Required for scientific output. Must be the pair root's READY "
            "collection_manifest.json; standalone pairs are development-only."
        ),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--sim-cfg-name", default="sim_robotwin.yaml")
    parser.add_argument(
        "--sim-task",
        required=True,
        help="Explicit canonical RoboTwin base recipe, e.g. robotwin_flux2_klein_4b_base_clean_imagewam.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mixed-precision", choices=("no", "fp16", "bf16"), default="bf16")
    parser.add_argument("--action-horizon", type=int, default=16)
    parser.add_argument("--num-inference-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rand-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--robotwin-camera-layout",
        choices=("compact_288x256", "legacy_384x320"),
        default="compact_288x256",
    )
    parser.add_argument("--expected-checkpoint-sha256")
    parser.add_argument("--expected-dataset-stats-sha256")
    parser.add_argument(
        "--development-max-rows",
        type=int,
        help=(
            "Run real inference on only N audited rows. The output uses explicit "
            "development provenance and is rejected by the scientific exporter."
        ),
    )
    parser.add_argument(
        "--allow-development-legacy-pairs",
        action="store_true",
        help=(
            "Explicitly consume a legacy-v1 or alternate/rebuilt pair manifest. "
            "The resulting cache is marked noncanonical and cannot support a "
            "scientific conclusion. No manifest fallback is performed."
        ),
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Hash and validate every source artifact without loading the model or writing a cache.",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    if not args.preflight_only and args.output is None:
        print("--output is required unless --preflight-only is set", file=sys.stderr)
        return 2
    report_path = args.report
    if report_path is None and args.output is not None:
        report_path = args.output.with_suffix(".report.json")
    release_config = args.release_config or args.checkpoint.parent / "config.yaml"
    try:
        missing_assets = [
            name
            for name, value in (
                ("--flux2-model-path/FLUX2_MODEL_PATH", args.flux2_model_path),
                ("--ae-model-path/FLUX2_AE_MODEL_PATH", args.ae_model_path),
                ("--flux2-src-path/FLUX2_SRC_PATH", args.flux2_src_path),
                (
                    "--qwen3-model-path/FLUX2_QWEN3_MODEL_PATH",
                    args.qwen3_model_path,
                ),
            )
            if value is None
        ]
        if missing_assets:
            raise ValueError(
                "missing canonical base assets: " + ", ".join(missing_assets)
            )
        if args.preflight_only:
            report, _, _, _, _ = preflight(
                pair_root=args.pair_root,
                pair_manifest_name=args.pair_manifest_name,
                checkpoint=args.checkpoint,
                dataset_stats=args.dataset_stats,
                release_config=release_config,
                flux2_model_path=args.flux2_model_path,
                ae_model_path=args.ae_model_path,
                flux2_src_path=args.flux2_src_path,
                qwen3_model_path=args.qwen3_model_path,
                instruction_manifest_path=args.instruction_manifest,
                collection_manifest_path=args.collection_manifest,
                action_horizon=args.action_horizon,
                sim_task=args.sim_task,
                robotwin_camera_layout=args.robotwin_camera_layout,
                expected_checkpoint_sha256=args.expected_checkpoint_sha256,
                expected_dataset_stats_sha256=args.expected_dataset_stats_sha256,
                allow_development_legacy_pairs=(
                    args.allow_development_legacy_pairs
                ),
                require_scientific_collection=not (
                    args.allow_development_legacy_pairs
                    or args.development_max_rows is not None
                ),
            )
        else:
            report = produce_cache(
                pair_root=args.pair_root,
                pair_manifest_name=args.pair_manifest_name,
                checkpoint=args.checkpoint,
                dataset_stats=args.dataset_stats,
                release_config=release_config,
                flux2_model_path=args.flux2_model_path,
                ae_model_path=args.ae_model_path,
                flux2_src_path=args.flux2_src_path,
                qwen3_model_path=args.qwen3_model_path,
                instruction_manifest_path=args.instruction_manifest,
                collection_manifest_path=args.collection_manifest,
                output=args.output,
                sim_cfg_name=args.sim_cfg_name,
                sim_task=args.sim_task,
                device=args.device,
                mixed_precision=args.mixed_precision,
                action_horizon=args.action_horizon,
                num_inference_steps=args.num_inference_steps,
                seed=args.seed,
                rand_device=args.rand_device,
                robotwin_camera_layout=args.robotwin_camera_layout,
                expected_checkpoint_sha256=args.expected_checkpoint_sha256,
                expected_dataset_stats_sha256=args.expected_dataset_stats_sha256,
                development_max_rows=args.development_max_rows,
                allow_development_legacy_pairs=(
                    args.allow_development_legacy_pairs
                ),
            )
    except Exception as error:
        report = {
            "schema_version": 1,
            "status": "FAIL",
            "mode": "preflight" if args.preflight_only else "produce",
            "error_type": type(error).__name__,
            "error": str(error),
        }
        if report_path is not None:
            try:
                _atomic_json(report, report_path)
            except OSError:
                pass
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 2
    if report_path is not None:
        _atomic_json(report, report_path)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
