#!/usr/bin/env python3
"""Resumably prepare the RoboTwin assets and clean archives used by Day-10."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
from typing import Any, Iterable, Sequence
import zipfile
import zlib

from scripts.geometry.export_robotwin2_official_raw import (
    OFFICIAL_HF_REPO_ID,
    OFFICIAL_HF_REVISION,
    OFFICIAL_TASK_NAMES,
    _archive_relative_path,
    _episode_members,
    _resolve_local_archive,
)


FORMAT_NAME = "robotwin2_day10_download_state_v1"
ASSET_REMOTE_PATHS = (
    "objects.zip",
    "background_texture.zip",
    "embodiments.zip",
)
INTERVENTION_PILOT_TASKS = (
    "beat_block_hammer",
    "handover_block",
    "put_object_cabinet",
    "place_cans_plasticbox",
)
REPLAY_AUDIT_TASKS = (
    "adjust_bottle",
    "pick_dual_bottles",
    "open_microwave",
    "handover_block",


    "scan_object",
    "stack_blocks_three",
)
PRIORITY_CLEAN_TASKS = tuple(
    dict.fromkeys(INTERVENTION_PILOT_TASKS + REPLAY_AUDIT_TASKS)
)


class PreparationError(RuntimeError):
    """A failure that is safe to retry without cleaning prior outputs."""


@dataclass(frozen=True)
class RemoteSpec:
    path: str
    size: int
    sha256: str


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _lfs_sha(item: object) -> str | None:
    lfs = getattr(item, "lfs", None)
    if isinstance(lfs, dict):
        value = lfs.get("sha256")
    else:
        value = getattr(lfs, "sha256", None)
    return str(value) if value else None


def _remote_specs(paths: Sequence[str]) -> dict[str, RemoteSpec]:
    from huggingface_hub import HfApi

    api = HfApi()
    items = api.get_paths_info(
        repo_id=OFFICIAL_HF_REPO_ID,
        repo_type="dataset",
        revision=OFFICIAL_HF_REVISION,
        paths=list(paths),
    )
    result: dict[str, RemoteSpec] = {}
    for item in items:
        path = str(getattr(item, "path", ""))
        size = getattr(item, "size", None)
        sha256 = _lfs_sha(item)
        if path and isinstance(size, int) and size > 0 and sha256:
            result[path] = RemoteSpec(path=path, size=size, sha256=sha256)
    missing = sorted(set(paths) - set(result))
    if missing:
        raise PreparationError(
            f"Pinned Hugging Face revision is missing metadata for: {missing}"
        )
    return result


def _receipt_matches(
    target: Path,
    spec: RemoteSpec,
    receipt: dict[str, Any] | None,
) -> bool:
    if not target.is_file() or target.stat().st_size != spec.size:
        return False
    if not isinstance(receipt, dict):
        return False
    stat = target.stat()
    return (
        receipt.get("remote_path") == spec.path
        and receipt.get("sha256") == spec.sha256
        and int(receipt.get("size", -1)) == spec.size
        and int(receipt.get("mtime_ns", -1)) == stat.st_mtime_ns
    )


def _verified_local_file(
    target: Path,
    spec: RemoteSpec,
    receipts: dict[str, Any],
) -> bool:
    receipt = receipts.get(str(target.resolve()))
    if _receipt_matches(target, spec, receipt):
        print(f"[skip:verified] {target}", flush=True)
        return True
    if not target.exists():
        return False
    if not target.is_file():
        raise PreparationError(f"Expected a regular file, found: {target}")
    actual_size = target.stat().st_size
    if actual_size != spec.size:
        raise PreparationError(
            f"Existing file has the wrong size and will not be overwritten: "
            f"{target} local={actual_size} expected={spec.size}"
        )
    print(f"[verify:sha256] {target}", flush=True)
    actual_sha = _sha256(target)
    if actual_sha != spec.sha256:
        raise PreparationError(
            f"Existing file has the wrong SHA-256 and will not be overwritten: "
            f"{target} local={actual_sha} expected={spec.sha256}"
        )
    stat = target.stat()
    receipts[str(target.resolve())] = {
        "remote_path": spec.path,
        "size": spec.size,
        "sha256": spec.sha256,
        "mtime_ns": stat.st_mtime_ns,
        "verified_at_utc": _utc_now(),
    }
    print(f"[skip:local-complete] {target}", flush=True)
    return True


def _install_cached_file(cached: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)


    cached_blob = cached.resolve(strict=True)
    temporary = target.with_name(f".{target.name}.install-{os.getpid()}")
    if temporary.exists():
        raise PreparationError(f"Stale install file exists: {temporary}")
    try:
        try:
            os.link(cached_blob, temporary)
        except OSError:
            shutil.copyfile(cached_blob, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _download_one(
    target: Path,
    spec: RemoteSpec,
    *,
    cache_dir: Path,
    receipts: dict[str, Any],
) -> str:
    if _verified_local_file(target, spec, receipts):
        return "reused"
    from huggingface_hub import hf_hub_download

    print(
        f"[download] hf://datasets/{OFFICIAL_HF_REPO_ID}@"
        f"{OFFICIAL_HF_REVISION}/{spec.path} ({spec.size} bytes)",
        flush=True,
    )
    cached = Path(
        hf_hub_download(
            repo_id=OFFICIAL_HF_REPO_ID,
            repo_type="dataset",
            revision=OFFICIAL_HF_REVISION,
            filename=spec.path,
            cache_dir=str(cache_dir),
        )
    )
    if cached.stat().st_size != spec.size:
        raise PreparationError(
            f"Hugging Face cache size mismatch for {spec.path}: "
            f"{cached.stat().st_size} != {spec.size}"
        )
    print(f"[verify:sha256] {cached}", flush=True)
    actual_sha = _sha256(cached)
    if actual_sha != spec.sha256:
        raise PreparationError(
            f"Hugging Face cache SHA mismatch for {spec.path}: "
            f"{actual_sha} != {spec.sha256}"
        )
    _install_cached_file(cached, target)
    stat = target.stat()
    receipts[str(target.resolve())] = {
        "remote_path": spec.path,
        "size": spec.size,
        "sha256": spec.sha256,
        "mtime_ns": stat.st_mtime_ns,
        "verified_at_utc": _utc_now(),
    }
    print(f"[installed] {target}", flush=True)
    return "downloaded"


def _safe_member_path(name: str) -> PurePosixPath | None:
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts:
        raise PreparationError(f"Unsafe ZIP member path: {name!r}")
    if path.parts and path.parts[0] == "__MACOSX":
        return None
    return path


def _crc32(path: Path) -> int:
    checksum = 0
    with path.open("rb") as handle:
        while chunk := handle.read(16 * 1024 * 1024):
            checksum = zlib.crc32(chunk, checksum)
    return checksum & 0xFFFFFFFF


def _extract_missing(zip_path: Path, asset_root: Path) -> dict[str, int]:
    created = 0
    reused = 0
    directories = 0
    conflicts: list[str] = []
    crc_validated = 0
    resolved_root = asset_root.resolve()
    print(f"[extract:missing-only] {zip_path}", flush=True)
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            member = _safe_member_path(info.filename)
            if member is None:
                continue
            destination = (asset_root / Path(*member.parts)).resolve()
            try:
                destination.relative_to(resolved_root)
            except ValueError as error:
                raise PreparationError(
                    f"ZIP member escapes asset root: {info.filename!r}"
                ) from error
            if info.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                directories += 1
                continue
            if destination.exists():
                if (
                    not destination.is_file()
                    or destination.stat().st_size != info.file_size
                    or _crc32(destination) != info.CRC
                ):
                    conflicts.append(str(destination))
                else:
                    reused += 1
                    crc_validated += 1
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(
                f".{destination.name}.extract-{os.getpid()}"
            )
            try:
                with archive.open(info) as source, temporary.open("xb") as output:
                    shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
                if temporary.stat().st_size != info.file_size:
                    raise PreparationError(
                        f"Extracted size mismatch for {info.filename!r}."
                    )
                if _crc32(temporary) != info.CRC:
                    raise PreparationError(
                        f"Extracted CRC32 mismatch for {info.filename!r}."
                    )
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
            created += 1
            crc_validated += 1
    if conflicts:
        raise PreparationError(
            "Refusing to overwrite conflicting existing asset files: "
            + ", ".join(conflicts[:12])
        )
    return {
        "created_files": created,
        "reused_files": reused,
        "crc_validated_files": crc_validated,
        "directories": directories,
    }


def _inspect_clean_archive(path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(path) as archive:
        members = _episode_members(archive)
        expected = set(range(50))
        if set(members) != expected:
            raise PreparationError(
                f"Clean archive episode numbering mismatch for {path}: "
                f"missing={sorted(expected - set(members))[:10]} "
                f"extra={sorted(set(members) - expected)[:10]}"
            )
    return {"episodes": 50, "zip_members": len(members)}


def _asset_inventory(robotwin_root: Path) -> dict[str, Any]:
    assets = robotwin_root / "assets"
    descriptions = robotwin_root / "description" / "objects_description"
    expected = sorted(
        path.name
        for path in descriptions.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    present = [
        name
        for name in expected
        if (assets / "objects" / name).is_dir()
        and any(path.is_file() for path in (assets / "objects" / name).rglob("*"))
    ]
    textures = assets / "background_texture"
    texture_files = sum(1 for path in textures.rglob("*") if path.is_file()) if textures.is_dir() else 0
    aloha = assets / "embodiments" / "aloha-agilex"
    return {
        "expected_object_bundles": len(expected),
        "present_object_bundles": len(present),
        "missing_object_bundles": sorted(set(expected) - set(present)),
        "background_texture_files": texture_files,
        "aloha_config": (aloha / "config.yml").is_file(),
        "aloha_urdf": (aloha / "urdf" / "arx5_description_isaac.urdf").is_file(),
    }


def _parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]
    data_root = Path("/data/user/gae_wam/ImageWAM/data/robotwin2.0")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scope",
        choices=("assets", "priority-clean", "minimum", "all-clean"),
        default="minimum",
    )
    parser.add_argument(
        "--robotwin-root", type=Path, default=repo_root / "third_party" / "RoboTwin"
    )
    parser.add_argument(
        "--archive-root",
        type=Path,
        default=data_root / "imagewam_prepared" / "official_raw_clean",
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=data_root / ".cache" / "huggingface" / "hub"
    )
    parser.add_argument(
        "--state-json",
        type=Path,
        default=repo_root / "artifacts" / "downloads" / "robotwin2_day10_download_state.json",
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
    parser.add_argument("--skip-extraction", action="store_true")
    parser.add_argument("--min-free-gib", type=float, default=40.0)
    return parser.parse_args()


def _load_receipts(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("format") != "robotwin2_file_receipts_v1":
        raise PreparationError(f"Invalid receipt file: {path}")
    receipts = value.get("files")
    if not isinstance(receipts, dict):
        raise PreparationError(f"Invalid receipt mapping: {path}")
    return receipts


def _save_receipts(path: Path, receipts: dict[str, Any]) -> None:
    _write_json_atomic(
        path,
        {
            "format": "robotwin2_file_receipts_v1",
            "repo_id": OFFICIAL_HF_REPO_ID,
            "revision": OFFICIAL_HF_REVISION,
            "updated_at_utc": _utc_now(),
            "files": receipts,
        },
    )


def main() -> int:
    args = _parse_args()
    robotwin_root = args.robotwin_root.expanduser().resolve()
    asset_root = robotwin_root / "assets"
    archive_root = args.archive_root.expanduser().resolve()
    cache_dir = args.cache_dir.expanduser().resolve()
    state_path = args.state_json.expanduser().resolve()
    receipt_path = args.receipt_json.expanduser().resolve()
    asset_extraction_path = args.asset_extraction_json.expanduser().resolve()
    for path in (
        asset_root,
        archive_root,
        cache_dir,
        state_path.parent,
        asset_extraction_path.parent,
    ):
        path.mkdir(parents=True, exist_ok=True)


    os.environ["HF_HOME"] = str(cache_dir.parent)
    os.environ["HF_HUB_CACHE"] = str(cache_dir)
    os.environ["HF_XET_CACHE"] = str(cache_dir.parent / "xet")

    free = shutil.disk_usage(asset_root).free
    required_free = int(args.min_free_gib * 1024**3)
    if free < required_free:
        raise PreparationError(
            f"Need at least {args.min_free_gib:.1f} GiB free; "
            f"only {free / 1024**3:.1f} GiB is available."
        )

    lock_path = state_path.with_suffix(state_path.suffix + ".lock")
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise PreparationError(
                f"Another RoboTwin asset preparation owns {lock_path}."
            ) from error

        receipts = _load_receipts(receipt_path)
        wants_assets = args.scope in ("assets", "minimum", "all-clean")
        if args.scope in ("priority-clean", "minimum"):
            tasks: Sequence[str] = PRIORITY_CLEAN_TASKS
        elif args.scope == "all-clean":
            tasks = OFFICIAL_TASK_NAMES
        else:
            tasks = ()
        remote_paths = list(ASSET_REMOTE_PATHS if wants_assets else ()) + [
            _archive_relative_path(task, "clean", 50) for task in tasks
        ]
        state: dict[str, Any] = {
            "format": FORMAT_NAME,
            "status": "running",
            "started_at_utc": _utc_now(),
            "updated_at_utc": _utc_now(),
            "repo_id": OFFICIAL_HF_REPO_ID,
            "revision": OFFICIAL_HF_REVISION,
            "scope": args.scope,
            "robotwin_root": str(robotwin_root),
            "archive_root": str(archive_root),
            "cache_dir": str(cache_dir),
            "free_bytes_at_start": free,
            "priority_clean_tasks": list(PRIORITY_CLEAN_TASKS),
            "requested_clean_tasks": list(tasks),
            "files": {},
        }
        _write_json_atomic(state_path, state)
        asset_extraction_state: dict[str, Any] | None = None
        try:
            specs = _remote_specs(remote_paths)
            if wants_assets:
                asset_extraction_state = {
                    "format": "robotwin2_asset_extraction_v1",
                    "status": "running",
                    "started_at_utc": _utc_now(),
                    "updated_at_utc": _utc_now(),
                    "repo_id": OFFICIAL_HF_REPO_ID,
                    "revision": OFFICIAL_HF_REVISION,
                    "archives": {},
                }
                _write_json_atomic(asset_extraction_path, asset_extraction_state)
                extraction: dict[str, Any] = {}
                for remote_path in ASSET_REMOTE_PATHS:
                    target = asset_root / remote_path
                    state["files"][remote_path] = {
                        **asdict(specs[remote_path]),
                        "local_path": str(target),
                        "status": "downloading_or_verifying",
                    }
                    state["active_remote_path"] = remote_path
                    state["updated_at_utc"] = _utc_now()
                    _write_json_atomic(state_path, state)
                    result = _download_one(
                        target,
                        specs[remote_path],
                        cache_dir=cache_dir,
                        receipts=receipts,
                    )
                    state["files"][remote_path] = {
                        **asdict(specs[remote_path]),
                        "local_path": str(target),
                        "result": result,
                        "status": "installed_and_verified",
                    }
                    _save_receipts(receipt_path, receipts)
                    state["updated_at_utc"] = _utc_now()
                    _write_json_atomic(state_path, state)
                    if not args.skip_extraction:
                        extraction[remote_path] = _extract_missing(target, asset_root)
                        state["asset_extraction"] = extraction
                        state["asset_inventory"] = _asset_inventory(robotwin_root)
                        asset_extraction_state["archives"] = extraction
                        asset_extraction_state["asset_inventory"] = state[
                            "asset_inventory"
                        ]
                        asset_extraction_state["updated_at_utc"] = _utc_now()
                        _write_json_atomic(
                            asset_extraction_path, asset_extraction_state
                        )
                        state["updated_at_utc"] = _utc_now()
                        _write_json_atomic(state_path, state)

            archives: dict[str, Any] = {}
            for task in tasks:
                remote_path = _archive_relative_path(task, "clean", 50)
                target = _resolve_local_archive(
                    archive_root, task=task, variant="clean", count=50
                )
                state["files"][remote_path] = {
                    **asdict(specs[remote_path]),
                    "local_path": str(target),
                    "status": "downloading_or_verifying",
                }
                state["active_remote_path"] = remote_path
                state["updated_at_utc"] = _utc_now()
                _write_json_atomic(state_path, state)
                result = _download_one(
                    target,
                    specs[remote_path],
                    cache_dir=cache_dir,
                    receipts=receipts,
                )
                archive_details = _inspect_clean_archive(target)
                archives[task] = {
                    **asdict(specs[remote_path]),
                    "local_path": str(target),
                    "result": result,
                    "status": "installed_and_verified",
                    **archive_details,
                }
                state["files"][remote_path] = archives[task]
                state["clean_archives"] = archives
                _save_receipts(receipt_path, receipts)
                state["updated_at_utc"] = _utc_now()
                _write_json_atomic(state_path, state)

            state["asset_inventory"] = _asset_inventory(robotwin_root)
            if asset_extraction_state is not None:
                asset_extraction_state["asset_inventory"] = state["asset_inventory"]
                asset_extraction_state["status"] = (
                    "skipped" if args.skip_extraction else "complete"
                )
                asset_extraction_state["completed_at_utc"] = _utc_now()
                asset_extraction_state["updated_at_utc"] = asset_extraction_state[
                    "completed_at_utc"
                ]
                _write_json_atomic(asset_extraction_path, asset_extraction_state)
            state.pop("active_remote_path", None)
            state["status"] = "complete"
            state["completed_at_utc"] = _utc_now()
            state["updated_at_utc"] = state["completed_at_utc"]
            _write_json_atomic(state_path, state)
            print(json.dumps(state, indent=2, ensure_ascii=False), flush=True)
            return 0
        except Exception as error:
            if asset_extraction_state is not None:
                asset_extraction_state["status"] = "failed"
                asset_extraction_state["updated_at_utc"] = _utc_now()
                asset_extraction_state["error"] = f"{type(error).__name__}: {error}"
                _write_json_atomic(asset_extraction_path, asset_extraction_state)
            state["status"] = "failed"
            state["updated_at_utc"] = _utc_now()
            state["error"] = f"{type(error).__name__}: {error}"
            _write_json_atomic(state_path, state)
            raise


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"[robotwin-day10-assets:error] {type(error).__name__}: {error}", file=sys.stderr)
        raise
