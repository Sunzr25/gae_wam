#!/usr/bin/env python3
"""Read-only, machine-readable audit for the GeoBind RoboTwin Day-10 gate."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any, Callable, Sequence
import zipfile

import yaml

from scripts.geometry.export_robotwin2_official_raw import (
    OFFICIAL_HF_REPO_ID,
    OFFICIAL_HF_REVISION,
    OFFICIAL_TASK_NAMES,
    _archive_relative_path,
    _episode_members,
    _resolve_local_archive,
)
from scripts.setup.prepare_robotwin2_day10_assets import PRIORITY_CLEAN_TASKS


FORMAT_NAME = "robotwin2_geobind_day10_gate_v1"
EXPECTED_VENDOR_COMMIT = "bf44be51cf5717a5595ce59447f2cf5263d2aa95"
EXPECTED_UNIFIED_FILES = 470
EXPECTED_UNIFIED_BYTES = 79_475_158_565
GATE_NAMES = ("base", "priority", "day10")


class GateError(RuntimeError):
    pass


@dataclass
class Check:
    name: str
    status: str
    message: str
    details: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "message": self.message,
            "details": self.details,
        }


class Auditor:
    def __init__(self) -> None:
        self.checks: dict[str, Check] = {}

    def run(self, name: str, function: Callable[[], dict[str, Any]]) -> None:
        try:
            details = function()
        except Exception as error:
            self.checks[name] = Check(
                name=name,
                status="fail",
                message=f"{type(error).__name__}: {error}",
                details={},
            )
        else:
            self.checks[name] = Check(
                name=name, status="pass", message="ready", details=details
            )


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise GateError(f"Expected JSON object: {path}")
    return value


def _receipts(path: Path) -> dict[str, Any]:
    value = _read_json(path)
    if value.get("format") != "robotwin2_file_receipts_v1":
        raise GateError(f"Unsupported receipt format: {path}")
    if value.get("repo_id") != OFFICIAL_HF_REPO_ID:
        raise GateError("Receipt repository ID differs from the frozen protocol.")
    if value.get("revision") != OFFICIAL_HF_REVISION:
        raise GateError("Receipt revision differs from the frozen protocol.")
    files = value.get("files")
    if not isinstance(files, dict):
        raise GateError("Receipt file has no files mapping.")
    return files


def _require_receipt(path: Path, receipts: dict[str, Any], remote_path: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    record = receipts.get(str(path.resolve()))
    if not isinstance(record, dict):
        raise GateError(f"No pinned integrity receipt for {path}")
    stat = path.stat()
    expected = {
        "remote_path": remote_path,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    for key, value in expected.items():
        if record.get(key) != value:
            raise GateError(
                f"Stale integrity receipt for {path}: {key}={record.get(key)!r}, "
                f"expected {value!r}."
            )
    sha256 = record.get("sha256")
    if not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise GateError(f"Invalid SHA-256 receipt for {path}")
    return {"bytes": stat.st_size, "sha256": sha256}


def inspect_objects(robotwin_root: Path, receipts: dict[str, Any]) -> dict[str, Any]:
    assets = robotwin_root / "assets"
    _require_receipt(assets / "objects.zip", receipts, "objects.zip")
    descriptions = robotwin_root / "description" / "objects_description"
    expected = sorted(
        path.name
        for path in descriptions.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    if len(expected) != 117:
        raise GateError(f"Expected 117 object descriptions, found {len(expected)}.")
    missing: list[str] = []
    empty: list[str] = []
    for name in expected:
        root = assets / "objects" / name
        if not root.is_dir():
            missing.append(name)
        elif not any(path.is_file() for path in root.rglob("*")):
            empty.append(name)
    if missing or empty:
        raise GateError(
            f"Object bundles incomplete: present={len(expected) - len(missing)} "
            f"missing={missing[:12]} empty={empty[:12]}"
        )
    return {
        "expected_bundles": 117,
        "present_bundles": 117,
        "objects_zip": str(assets / "objects.zip"),
    }


def inspect_assets(robotwin_root: Path, receipts: dict[str, Any]) -> dict[str, Any]:
    assets = robotwin_root / "assets"
    archive_details = {}
    for name in ("background_texture.zip", "embodiments.zip"):
        archive_details[name] = _require_receipt(
            assets / name, receipts, name
        )
    texture_root = assets / "background_texture"
    texture_files = (
        sum(1 for path in texture_root.rglob("*") if path.is_file())
        if texture_root.is_dir()
        else 0
    )
    if texture_files <= 0:
        raise GateError(f"No extracted background textures: {texture_root}")
    embodiment = assets / "embodiments" / "aloha-agilex"
    required = (
        embodiment / "config.yml",
        embodiment / "urdf" / "arx5_description_isaac.urdf",
    )
    missing = [str(path) for path in required if not path.is_file()]
    mesh_files = (
        sum(1 for path in (embodiment / "meshes").rglob("*") if path.is_file())
        if (embodiment / "meshes").is_dir()
        else 0
    )
    if missing or mesh_files <= 0:
        raise GateError(
            f"ALOHA embodiment incomplete: missing={missing}, mesh_files={mesh_files}"
        )
    return {
        "background_texture_files": texture_files,
        "aloha_mesh_files": mesh_files,
        "archive_receipts": archive_details,
    }


def inspect_asset_extraction(path: Path) -> dict[str, Any]:
    value = _read_json(path)
    if value.get("format") != "robotwin2_asset_extraction_v1":
        raise GateError(f"Unsupported asset-extraction report: {path}")
    if value.get("status") != "complete":
        raise GateError(f"Asset extraction is not complete: {value.get('status')!r}")
    if value.get("repo_id") != OFFICIAL_HF_REPO_ID:
        raise GateError("Asset extraction repository ID differs from the protocol.")
    if value.get("revision") != OFFICIAL_HF_REVISION:
        raise GateError("Asset extraction revision differs from the protocol.")
    archives = value.get("archives")
    if not isinstance(archives, dict) or set(archives) != {
        "objects.zip",
        "background_texture.zip",
        "embodiments.zip",
    }:
        raise GateError("Asset extraction must cover all three pinned archives.")
    for name, record in archives.items():
        if not isinstance(record, dict):
            raise GateError(f"Invalid extraction record for {name}.")
        validated = int(record.get("crc_validated_files", 0))
        created = int(record.get("created_files", -1))
        reused = int(record.get("reused_files", -1))
        if validated <= 0 or validated != created + reused:
            raise GateError(
                f"Extraction CRC coverage is incomplete for {name}: "
                f"validated={validated}, created={created}, reused={reused}."
            )
    inventory = value.get("asset_inventory")
    if not isinstance(inventory, dict):
        raise GateError("Asset extraction report has no final inventory.")
    if int(inventory.get("present_object_bundles", -1)) != 117:
        raise GateError("Extraction report does not contain all 117 object bundles.")
    if int(inventory.get("background_texture_files", 0)) <= 0:
        raise GateError("Extraction report contains no background textures.")
    return {
        "report": str(path),
        "archives": archives,
        "asset_inventory": inventory,
    }


def _inspect_archive_set(
    archive_root: Path,
    receipts: dict[str, Any],
    tasks: Sequence[str],
) -> dict[str, Any]:
    records: dict[str, Any] = {}
    missing: list[str] = []
    invalid: list[str] = []
    for task in tasks:
        path = _resolve_local_archive(
            archive_root, task=task, variant="clean", count=50
        )
        if not path.is_file():
            missing.append(task)
            continue
        try:
            receipt = _require_receipt(
                path, receipts, _archive_relative_path(task, "clean", 50)
            )
            with zipfile.ZipFile(path) as archive:
                episodes = _episode_members(archive)
                if set(episodes) != set(range(50)):
                    raise GateError("does not contain exactly episode0..episode49")
            records[task] = {"path": str(path), "episodes": 50, **receipt}
        except Exception as error:
            invalid.append(f"{task}: {type(error).__name__}: {error}")
    if missing or invalid:
        raise GateError(
            f"Clean archives incomplete: expected={len(tasks)} ready={len(records)} "
            f"missing={missing[:12]} invalid={invalid[:6]}"
        )
    return {
        "expected_tasks": len(tasks),
        "ready_tasks": len(records),
        "tasks": list(tasks),
        "total_bytes": sum(item["bytes"] for item in records.values()),
        "archives": records,
    }


def inspect_vendor_pin(robotwin_root: Path) -> dict[str, Any]:
    path = robotwin_root / "README.vendor.md"
    text = path.read_text(encoding="utf-8")
    match = re.search(r"Upstream commit:\s*`([0-9a-f]{40})`", text)
    if match is None:
        raise GateError(f"Cannot find upstream commit in {path}")
    actual = match.group(1)
    if actual != EXPECTED_VENDOR_COMMIT:
        raise GateError(
            f"Vendor commit changed: {actual}; expected {EXPECTED_VENDOR_COMMIT}."
        )
    required = (
        robotwin_root / "LICENSE",
        robotwin_root / "script" / "eval_policy.py",
        robotwin_root / "envs" / "_base_task.py",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Vendored source incomplete: {missing}")
    return {
        "upstream": "https://github.com/RoboTwin-Platform/RoboTwin",
        "base_commit": actual,
        "local_patches_allowed": True,
    }


def _yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise GateError(f"Expected YAML mapping: {path}")
    return value


def inspect_batch_gas(repo_root: Path) -> dict[str, Any]:
    target = _yaml(
        repo_root / "configs/task/robotwin_flux2_klein_4b_target3d_imagewam.yaml"
    )
    matched = _yaml(
        repo_root / "configs/task/robotwin_flux2_klein_4b_matched_clean_imagewam.yaml"
    )
    expected_batch = 6
    expected_gas = 8
    for label, config in (("target", target), ("matched", matched)):
        batch = int(config.get("batch_size", -1))
        gas = int(config.get("gradient_accumulation_steps", -1))
        if (batch, gas) != (expected_batch, expected_gas):
            raise GateError(
                f"{label} batch/GAS is {(batch, gas)}, expected "
                f"{(expected_batch, expected_gas)}."
            )
    wrapper = (
        repo_root / "scripts/flux2/run_train_flux2_robotwin_8gpu.sh"
    ).read_text(encoding="utf-8")
    required_fragments = (
        'ROBOTWIN_BATCH_SIZE="${ROBOTWIN_BATCH_SIZE:-6}"',
        'ROBOTWIN_GRAD_ACCUM="${ROBOTWIN_GRAD_ACCUM:-8}"',
    )
    missing = [value for value in required_fragments if value not in wrapper]
    if missing:
        raise GateError(f"Training wrapper defaults do not match: {missing}")
    return {
        "num_gpus": 8,
        "micro_batch_per_gpu": expected_batch,
        "gradient_accumulation_steps": expected_gas,
        "global_batch": 8 * expected_batch * expected_gas,
        "target_and_matched_identical": True,
    }


def inspect_eval_episodes(repo_root: Path) -> dict[str, Any]:
    config = _yaml(repo_root / "configs/sim_robotwin.yaml")
    configured = int(config.get("EVALUATION", {}).get("eval_num_episodes", -1))
    if configured != 100:
        raise GateError(f"sim_robotwin eval_num_episodes={configured}, expected 100.")
    wrappers = (
        "scripts/flux2/run_eval_flux2_robotwin.sh",
        "scripts/flux2/run_eval_matched_base_robotwin.sh",
        "scripts/flux2/run_eval_target3d_robotwin.sh",
        "scripts/flux2/run_target3d_j4_retry_eval.sh",
    )
    incorrect: list[str] = []
    for relative in wrappers:
        text = (repo_root / relative).read_text(encoding="utf-8")
        if "EVAL_NUM_EPISODES:-100" not in text:
            incorrect.append(relative)
    if incorrect:
        raise GateError(f"Evaluation wrappers do not default to 100: {incorrect}")
    return {"episodes_per_task_phase": 100, "wrappers": list(wrappers)}


def inspect_renderer_soak(path: Path) -> dict[str, Any]:
    value = _read_json(path)
    if value.get("format") != "robotwin_renderer_soak_v1":
        raise GateError(f"Unsupported renderer-soak report: {path}")
    if value.get("status") != "pass":
        raise GateError(f"Renderer soak did not pass: {value.get('status')!r}")
    rollouts = int(value.get("completed_rollouts", 0))
    hangs = int(value.get("hangs", -1))
    failures = int(value.get("infrastructure_failures", -1))
    if rollouts < 100 or hangs != 0 or failures != 0:
        raise GateError(
            f"Renderer soak requires >=100 rollouts, 0 hangs and 0 infrastructure "
            f"failures; got rollouts={rollouts}, hangs={hangs}, failures={failures}."
        )
    return {
        "report": str(path),
        "completed_rollouts": rollouts,
        "hangs": hangs,
        "infrastructure_failures": failures,
        "gpu_model": value.get("gpu_model"),
    }


def inspect_disk(path: Path, minimum_free_gib: float) -> dict[str, Any]:
    usage = shutil.disk_usage(path)
    required = int(minimum_free_gib * 1024**3)
    if usage.free < required:
        raise GateError(
            f"Only {usage.free / 1024**3:.1f} GiB free; require "
            f"{minimum_free_gib:.1f} GiB."
        )
    return {
        "path": str(path),
        "total_bytes": usage.total,
        "used_bytes": usage.used,
        "free_bytes": usage.free,
        "minimum_free_bytes": required,
    }


def inspect_unified_dataset(root: Path) -> dict[str, Any]:
    info = _read_json(root / "meta" / "info.json")
    if int(info.get("total_frames", -1)) != 6_075_103:
        raise GateError("Unified dataset total_frames differs from the pinned snapshot.")
    if int(info.get("total_episodes", -1)) != 27_500:
        raise GateError("Unified dataset total_episodes differs from the pinned snapshot.")
    files: list[Path] = []
    for path in root.rglob("*"):
        if ".cache" in path.relative_to(root).parts:
            continue
        if path.is_file():
            files.append(path)
    total_bytes = sum(path.stat().st_size for path in files)
    if len(files) != EXPECTED_UNIFIED_FILES or total_bytes != EXPECTED_UNIFIED_BYTES:
        raise GateError(
            f"Pinned unified snapshot expects files={EXPECTED_UNIFIED_FILES}, "
            f"bytes={EXPECTED_UNIFIED_BYTES}; found files={len(files)}, "
            f"bytes={total_bytes}."
        )
    return {
        "root": str(root),
        "revision": "1287871839fae2296bc27b88a5457c3e1eba8e1f",
        "files": len(files),
        "bytes": total_bytes,
        "frames": 6_075_103,
        "episodes": 27_500,
    }


def inspect_download_residuals(paths: Sequence[Path]) -> dict[str, Any]:
    residuals: list[str] = []
    patterns = ("*.part", "*.incomplete", ".*.install-*", ".*.extract-*")
    for root in paths:
        if not root.exists():
            continue
        for pattern in patterns:
            residuals.extend(str(path) for path in root.rglob(pattern) if path.is_file())
    if residuals:
        raise GateError(
            f"Found {len(residuals)} partial download/extraction files: "
            f"{sorted(residuals)[:8]}"
        )
    return {"scanned_roots": [str(path) for path in paths], "residual_files": 0}


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(
            json.dumps(value, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    auditor = Auditor()
    try:
        receipts = _receipts(args.receipt_json)
    except Exception:
        receipts = {}
    auditor.run("objects", lambda: inspect_objects(args.robotwin_root, receipts))
    auditor.run("assets", lambda: inspect_assets(args.robotwin_root, receipts))
    auditor.run(
        "asset_extraction",
        lambda: inspect_asset_extraction(args.asset_extraction_json),
    )
    auditor.run("unified_dataset", lambda: inspect_unified_dataset(args.dataset_root))
    auditor.run(
        "raw_archives.priority",
        lambda: _inspect_archive_set(args.archive_root, receipts, PRIORITY_CLEAN_TASKS),
    )
    auditor.run(
        "raw_archives.full50",
        lambda: _inspect_archive_set(args.archive_root, receipts, OFFICIAL_TASK_NAMES),
    )
    auditor.run("vendor_pin", lambda: inspect_vendor_pin(args.robotwin_root))
    auditor.run("batch_gas", lambda: inspect_batch_gas(args.repo_root))
    auditor.run("eval_episodes", lambda: inspect_eval_episodes(args.repo_root))
    auditor.run("renderer_soak", lambda: inspect_renderer_soak(args.renderer_soak_report))
    auditor.run("disk", lambda: inspect_disk(args.robotwin_root, args.minimum_free_gib))
    auditor.run(
        "download_residuals",
        lambda: inspect_download_residuals(
            (args.robotwin_root / "assets", args.archive_root, args.hf_cache_root)
        ),
    )

    passed = lambda name: auditor.checks[name].status == "pass"
    readiness = {
        "objects": passed("objects"),
        "assets": passed("assets"),
        "asset_extraction": passed("asset_extraction"),
        "unified_dataset": passed("unified_dataset"),
        "priority_raw_archives": passed("raw_archives.priority"),
        "full50_raw_archives": passed("raw_archives.full50"),
        "vendor_pin": passed("vendor_pin"),
        "batch_gas": passed("batch_gas"),
        "eval_episodes": passed("eval_episodes"),
        "renderer_soak": passed("renderer_soak"),
        "disk": passed("disk"),
        "download_residuals": passed("download_residuals"),
    }
    gates = {
        "base": all(
            readiness[key]
            for key in (
                "objects",
                "assets",
                "asset_extraction",
                "unified_dataset",
                "vendor_pin",
                "batch_gas",
                "eval_episodes",
                "disk",
                "download_residuals",
            )
        ),
        "priority": all(
            readiness[key]
            for key in (
                "objects",
                "assets",
                "asset_extraction",
                "unified_dataset",
                "priority_raw_archives",
                "vendor_pin",
                "batch_gas",
                "eval_episodes",
                "disk",
                "download_residuals",
            )
        ),
        "day10": all(readiness.values()),
    }
    failed_requested = [name for name in args.require if not gates[name]]
    try:
        download_state_payload = _read_json(args.download_state_json)
        download_state = {
            key: download_state_payload.get(key)
            for key in (
                "format",
                "status",
                "scope",
                "started_at_utc",
                "updated_at_utc",
                "completed_at_utc",
                "active_remote_path",
                "error",
            )
            if key in download_state_payload
        }
    except Exception as error:
        download_state = {"status": "missing", "error": f"{type(error).__name__}: {error}"}
    return {
        "format": FORMAT_NAME,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),


        "status": "ready" if gates["day10"] else "not_ready",
        "exit_code": 0 if not failed_requested else 2,
        "repo_id": OFFICIAL_HF_REPO_ID,
        "hf_revision": OFFICIAL_HF_REVISION,
        "requested_gates": list(args.require),
        "commands": {
            "minimum_assets": "bash scripts/setup/run_prepare_robotwin2_day10_assets.sh",
            "full50_clean": (
                "ROBOTWIN_DOWNLOAD_SCOPE=all-clean "
                "bash scripts/setup/run_prepare_robotwin2_day10_assets.sh"
            ),
            "base_gate": "bash scripts/setup/run_robotwin2_day10_gate.sh --gate base",
            "priority_gate": "bash scripts/setup/run_robotwin2_day10_gate.sh --gate priority",
            "day10_gate": "bash scripts/setup/run_robotwin2_day10_gate.sh --gate day10",
        },
        "download_state": download_state,
        "gates": gates,
        "readiness": readiness,
        "summary": {
            "checks": len(auditor.checks),
            "passed": sum(check.status == "pass" for check in auditor.checks.values()),
            "failed": sum(check.status == "fail" for check in auditor.checks.values()),
            "failed_requested_gates": failed_requested,
        },
        "checks": [check.as_dict() for check in auditor.checks.values()],
    }


def _parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]
    data_root = Path("/data/user/gae_wam/ImageWAM/data/robotwin2.0")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require",
        "--gate",
        dest="require",
        nargs="+",
        choices=GATE_NAMES,
        default=["base"],
        help=(
            "Gate(s) that determine the process exit code. The default is base; "
            "use --gate day10 for the publication-benchmark decision."
        ),
    )
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument(
        "--robotwin-root", type=Path, default=repo_root / "third_party" / "RoboTwin"
    )
    parser.add_argument(
        "--archive-root",
        type=Path,
        default=data_root / "imagewam_prepared" / "official_raw_clean",
    )
    parser.add_argument(
        "--dataset-root", type=Path, default=data_root / "robotwin_unified"
    )
    parser.add_argument(
        "--hf-cache-root",
        type=Path,
        default=data_root / ".cache" / "huggingface" / "hub",
    )
    parser.add_argument(
        "--receipt-json",
        type=Path,
        default=repo_root / "artifacts" / "downloads" / "robotwin2_day10_receipts.json",
    )
    parser.add_argument(
        "--asset-extraction-json",
        type=Path,
        default=repo_root / "artifacts" / "downloads" / "robotwin2_day10_asset_extraction.json",
    )
    parser.add_argument(
        "--download-state-json",
        type=Path,
        default=repo_root / "artifacts" / "downloads" / "robotwin2_day10_download_state.json",
    )
    parser.add_argument(
        "--renderer-soak-report",
        type=Path,
        default=repo_root / "artifacts" / "readiness" / "robotwin2_renderer_soak.json",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=repo_root / "artifacts" / "readiness" / "robotwin2_day10_gate_latest.json",
    )
    parser.add_argument("--minimum-free-gib", type=float, default=100.0)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    for name in (
        "repo_root",
        "robotwin_root",
        "archive_root",
        "dataset_root",
        "hf_cache_root",
        "receipt_json",
        "asset_extraction_json",
        "download_state_json",
        "renderer_soak_report",
        "output_json",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    report = build_report(args)
    _write_json_atomic(args.output_json, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return int(report["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
