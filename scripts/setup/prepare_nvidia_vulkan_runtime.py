#!/usr/bin/env python3
"""Prepare a version-gated NVIDIA Vulkan userspace runtime on shared storage."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any


FORMAT = "geobind_nvidia_vulkan_userspace_runtime_v1"
DRIVER_LIBRARY_STEMS = (
    "libnvidia-glsi",
    "libnvidia-tls",
    "libnvidia-glcore",
    "libnvidia-gpucomp",
    "libnvidia-eglcore",
    "libnvidia-glvkspirv",
    "libnvidia-rtcore",
)
SONAME_ALIASES = (
    "libGLX_nvidia.so.0",
    "libEGL_nvidia.so.0",
    "libnvidia-egl-gbm.so.1",
    "libEGL.so.1",
    "libGLdispatch.so.0",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _driver_version() -> str:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=driver_version",
            "--format=csv,noheader",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    versions = sorted({line.strip() for line in result.stdout.splitlines() if line.strip()})
    if len(versions) != 1 or re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", versions[0]) is None:
        raise RuntimeError(f"Expected one safe NVIDIA driver version, got {versions}")
    return versions[0]


def _ldconfig_map() -> dict[str, list[Path]]:
    result = subprocess.run(
        ["ldconfig", "-p"],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    libraries: dict[str, list[Path]] = {}
    pattern = re.compile(r"^\s*(\S+)\s+\([^)]*\)\s+=>\s+(\S+)\s*$")
    for line in result.stdout.splitlines():
        match = pattern.match(line)
        if match is None:
            continue
        path = Path(match.group(2))
        if path.is_file():
            libraries.setdefault(match.group(1), []).append(path)
    return libraries


def _resolve_soname(libraries: dict[str, list[Path]], soname: str) -> Path:
    candidates = libraries.get(soname, [])
    if not candidates:
        raise FileNotFoundError(f"ldconfig has no {soname}")
    resolved = candidates[0].resolve(strict=True)
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def _sapien_vulkan_loader() -> Path:
    import sapien

    root = Path(sapien.__file__).resolve().parent / "vulkan_library"
    candidates = sorted(root.glob("libvulkan.so.*"))
    if len(candidates) != 1 or not candidates[0].is_file():
        raise RuntimeError(f"Expected one SAPIEN Vulkan loader under {root}: {candidates}")
    return candidates[0].resolve(strict=True)


def _copy_real_file(source: Path, destination_dir: Path) -> Path:
    target = destination_dir / source.name
    if target.exists():
        if _sha256(target) != _sha256(source):
            raise RuntimeError(f"Conflicting runtime file name: {source} -> {target}")
        return target
    shutil.copy2(source, target)
    return target


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _validate_runtime(runtime: Path, *, expected_version: str) -> dict[str, Any]:
    manifest_path = runtime / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("format") != FORMAT:
        raise ValueError(f"Unexpected runtime format: {payload.get('format')!r}")
    if payload.get("driver_version") != expected_version:
        raise ValueError(
            f"Runtime driver={payload.get('driver_version')!r}, active={expected_version!r}"
        )
    files = payload.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Runtime manifest has no files")
    for relative, metadata in files.items():
        path = runtime / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        if _sha256(path) != metadata.get("sha256"):
            raise ValueError(f"Runtime checksum mismatch: {path}")
    for required in ("nvidia_icd.json", "10_nvidia.json", "lib/libvulkan.so.1"):
        if not (runtime / required).is_file():
            raise FileNotFoundError(runtime / required)
    return payload


def prepare(output_root: Path) -> Path:
    version = _driver_version()
    root = output_root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    final = root / version
    if final.exists():
        _validate_runtime(final, expected_version=version)
        return final

    staging = Path(tempfile.mkdtemp(prefix=f".{version}.staging-", dir=root))
    try:
        library_dir = staging / "lib"
        library_dir.mkdir()
        ldconfig = _ldconfig_map()
        sources: dict[str, Path] = {}
        for stem in DRIVER_LIBRARY_STEMS:
            soname = f"{stem}.so.{version}"
            sources[soname] = _resolve_soname(ldconfig, soname)
        for soname in SONAME_ALIASES:
            sources[soname] = _resolve_soname(ldconfig, soname)
        vulkan_source = _sapien_vulkan_loader()
        sources["libvulkan.so.1"] = vulkan_source

        aliases: dict[str, str] = {}
        copied_sources: dict[str, str] = {}
        for soname, source in sources.items():
            copied = _copy_real_file(source, library_dir)
            copied_sources[copied.name] = str(source)
            alias = library_dir / soname
            if alias.name != copied.name:
                alias.symlink_to(copied.name)
                aliases[alias.name] = copied.name

        final_library_dir = final / "lib"
        _write_json(
            staging / "nvidia_icd.json",
            {
                "file_format_version": "1.0.0",
                "ICD": {
                    "library_path": str(final_library_dir / "libGLX_nvidia.so.0"),
                    "api_version": "1.3.277",
                },
            },
        )
        _write_json(
            staging / "10_nvidia.json",
            {
                "file_format_version": "1.0.0",
                "ICD": {
                    "library_path": str(final_library_dir / "libEGL_nvidia.so.0"),
                },
            },
        )

        files: dict[str, Any] = {}
        for path in sorted(library_dir.iterdir()):
            if path.is_symlink():
                continue
            relative = path.relative_to(staging).as_posix()
            files[relative] = {
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
                "source": copied_sources[path.name],
            }
        manifest = {
            "format": FORMAT,
            "driver_version": version,
            "immutable_after_publish": True,
            "kernel_modules_included": False,
            "libcuda_included": False,
            "aliases": aliases,
            "files": files,
        }
        _write_json(staging / "manifest.json", manifest)
        os.replace(staging, final)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    _validate_runtime(final, expected_version=version)
    return final


def _parser() -> argparse.ArgumentParser:
    repository_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=repository_root / "artifacts" / "runtime" / "nvidia-vulkan",
    )
    parser.add_argument("--verify-only", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    version = _driver_version()
    runtime = args.output_root.expanduser().resolve() / version
    if args.verify_only:
        payload = _validate_runtime(runtime, expected_version=version)
    else:
        runtime = prepare(args.output_root)
        payload = _validate_runtime(runtime, expected_version=version)
    print(
        json.dumps(
            {
                "ready": True,
                "runtime": str(runtime),
                "driver_version": version,
                "files": len(payload["files"]),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
