#!/usr/bin/env python3
"""Atomically package geometry and merged pseudo-depth into a new sidecar."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Mapping
import uuid

import numpy as np


GEOMETRY_FORMAT = "target_geometry_v1"
PSEUDO_FORMAT = "pseudo_depth_weak_prior_v1"
PACKAGE_FORMAT = "target_geometry_pseudo_depth_package_v1"
GEOMETRY_REQUIRED = ("intrinsics", "world_to_camera", "view_valid")
PSEUDO_REQUIRED = ("pseudo_depth", "pseudo_depth_valid")


@dataclass(frozen=True)
class PackagingPlan:
    geometry_root: Path
    pseudo_root: Path
    output_dir: Path
    geometry_manifest: dict[str, Any]
    pseudo_manifest: dict[str, Any]
    source_files: dict[str, Path]
    num_frames: int
    num_cameras: int
    depth_shape: tuple[int, int, int, int]
    valid_frames: int
    valid_coverage: float
    frame_stride: int


def _read_manifest(root: Path, expected_format: str) -> dict[str, Any]:
    path = root / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Manifest does not exist: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON manifest {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Manifest must be a JSON object: {path}")
    if value.get("format") != expected_format:
        raise ValueError(
            f"Expected format {expected_format!r}, got {value.get('format')!r}: {path}"
        )
    if value.get("status", "complete") != "complete":
        raise ValueError(f"Input is not complete: {path}")
    if not isinstance(value.get("files"), dict):
        raise ValueError(f"Manifest is missing a files map: {path}")
    return value


def _manifest_file(root: Path, manifest: Mapping[str, Any], name: str) -> Path:
    relative = manifest["files"].get(name)
    if not isinstance(relative, str) or not relative:
        raise ValueError(f"Manifest is missing files.{name}: {root / 'manifest.json'}")
    candidate = (root / relative).resolve()
    resolved_root = root.resolve()
    if resolved_root != candidate and resolved_root not in candidate.parents:
        raise ValueError(f"files.{name} escapes its sidecar root: {relative!r}")
    if not candidate.is_file():
        raise FileNotFoundError(f"Manifest file does not exist: {candidate}")
    return candidate


def _validate_geometry_arrays(
    root: Path, manifest: dict[str, Any]
) -> tuple[int, int, dict[str, Path]]:
    files = {
        name: _manifest_file(root, manifest, name)
        for name in manifest["files"]
    }
    for name in GEOMETRY_REQUIRED:
        if name not in files:
            raise ValueError(f"Geometry manifest is missing files.{name}")
    if any(name in files for name in PSEUDO_REQUIRED):
        raise ValueError(
            "Input geometry already contains pseudo-depth. Refusing to replace or "
            "repackage depth ambiguously; use a geometry-only source sidecar."
        )
    num_frames = int(manifest.get("num_frames", -1))
    num_cameras = int(manifest.get("num_cameras", -1))
    if num_frames <= 0 or num_cameras <= 0:
        raise ValueError("Geometry num_frames and num_cameras must be positive.")

    intrinsics = np.load(files["intrinsics"], mmap_mode="r", allow_pickle=False)
    extrinsics = np.load(files["world_to_camera"], mmap_mode="r", allow_pickle=False)
    view_valid = np.load(files["view_valid"], mmap_mode="r", allow_pickle=False)
    expected_fc = (num_frames, num_cameras)
    if intrinsics.shape != expected_fc + (3, 3) or intrinsics.dtype != np.float32:
        raise ValueError(
            f"intrinsics must be float32 {expected_fc + (3, 3)}, "
            f"got {intrinsics.dtype} {intrinsics.shape}."
        )
    if extrinsics.shape != expected_fc + (4, 4) or extrinsics.dtype != np.float32:
        raise ValueError(
            f"world_to_camera must be float32 {expected_fc + (4, 4)}, "
            f"got {extrinsics.dtype} {extrinsics.shape}."
        )
    if view_valid.shape != expected_fc or view_valid.dtype != np.bool_:
        raise ValueError(
            f"view_valid must be bool {expected_fc}, "
            f"got {view_valid.dtype} {view_valid.shape}."
        )
    return num_frames, num_cameras, files


def _validate_pseudo_arrays(
    root: Path,
    manifest: dict[str, Any],
    *,
    num_frames: int,
    num_cameras: int,
    minimum_valid_coverage: float,
    expected_frame_stride: int | None,
    depth_sample_frames: int,
) -> tuple[dict[str, Path], tuple[int, int, int, int], int, float, int]:
    if manifest.get("training_only") is not True:
        raise ValueError("Pseudo-depth manifest must set training_only=true.")
    if manifest.get("online_inference_depth") is not False:
        raise ValueError("Pseudo-depth manifest must set online_inference_depth=false.")
    if int(manifest.get("num_frames", -1)) != num_frames:
        raise ValueError(
            "Pseudo-depth num_frames does not match geometry: "
            f"{manifest.get('num_frames')} != {num_frames}."
        )
    if int(manifest.get("num_cameras", -1)) != num_cameras:
        raise ValueError(
            "Pseudo-depth num_cameras does not match geometry: "
            f"{manifest.get('num_cameras')} != {num_cameras}."
        )
    files = {
        name: _manifest_file(root, manifest, name)
        for name in PSEUDO_REQUIRED
    }
    depth = np.load(files["pseudo_depth"], mmap_mode="r", allow_pickle=False)
    valid = np.load(files["pseudo_depth_valid"], mmap_mode="r", allow_pickle=False)
    if depth.ndim != 4 or depth.shape[:2] != (num_frames, num_cameras):
        raise ValueError(
            f"pseudo_depth must be [F,C,H,W] starting with "
            f"{(num_frames, num_cameras)}, got {depth.shape}."
        )
    if depth.dtype != np.float16:
        raise ValueError(f"pseudo_depth must be float16, got {depth.dtype}.")
    if depth.shape[2] <= 0 or depth.shape[3] <= 0:
        raise ValueError(f"pseudo_depth spatial dimensions must be positive: {depth.shape}.")
    if valid.shape != (num_frames, num_cameras) or valid.dtype != np.bool_:
        raise ValueError(
            f"pseudo_depth_valid must be bool {(num_frames, num_cameras)}, "
            f"got {valid.dtype} {valid.shape}."
        )

    valid_array = np.asarray(valid)
    per_frame_all = valid_array.all(axis=1)
    per_frame_any = valid_array.any(axis=1)
    if not np.array_equal(per_frame_all, per_frame_any):
        partial = int(np.count_nonzero(per_frame_all != per_frame_any))
        raise ValueError(
            f"Pseudo-depth has {partial} partially valid frames; all cameras must "
            "share validity for each frame."
        )
    valid_frames = int(np.count_nonzero(per_frame_all))
    coverage = valid_frames / num_frames
    if valid_frames <= 0 or coverage < minimum_valid_coverage:
        raise ValueError(
            f"Pseudo-depth valid coverage {coverage:.6f} ({valid_frames}/{num_frames}) "
            f"is below minimum {minimum_valid_coverage:.6f}."
        )
    manifest_valid = int(manifest.get("num_valid_frames", -1))
    if manifest_valid != valid_frames:
        raise ValueError(
            f"Manifest num_valid_frames={manifest_valid} does not match "
            f"pseudo_depth_valid count {valid_frames}."
        )
    frame_stride = int(manifest.get("frame_stride", -1))
    if frame_stride <= 0:
        raise ValueError(f"Pseudo-depth frame_stride must be positive, got {frame_stride}.")
    if expected_frame_stride is not None and frame_stride != expected_frame_stride:
        raise ValueError(
            f"Pseudo-depth frame_stride={frame_stride}, expected {expected_frame_stride}."
        )
    expected_valid = np.zeros(num_frames, dtype=np.bool_)
    expected_valid[::frame_stride] = True
    if not np.array_equal(per_frame_all, expected_valid):
        mismatch = int(np.count_nonzero(per_frame_all != expected_valid))
        raise ValueError(
            f"pseudo_depth_valid violates exact stride-{frame_stride} coverage at "
            f"{mismatch} frame positions."
        )

    if depth_sample_frames > 0:
        indices = np.flatnonzero(per_frame_all)
        sample_positions = np.linspace(
            0, len(indices) - 1, min(depth_sample_frames, len(indices)), dtype=np.int64
        )
        sample = np.asarray(depth[indices[sample_positions]], dtype=np.float32)
        if not np.isfinite(sample).all():
            raise ValueError("Sampled valid pseudo-depth contains NaN or infinity.")
    return files, tuple(int(value) for value in depth.shape), valid_frames, coverage, frame_stride


def build_plan(
    geometry_root: str | Path,
    pseudo_root: str | Path,
    output_dir: str | Path,
    *,
    minimum_valid_coverage: float = 0.01,
    expected_frame_stride: int | None = None,
    depth_sample_frames: int = 32,
) -> PackagingPlan:
    geometry = Path(geometry_root).resolve()
    pseudo = Path(pseudo_root).resolve()
    output = Path(output_dir).resolve()
    if not 0 <= minimum_valid_coverage <= 1:
        raise ValueError("minimum_valid_coverage must be in [0,1].")
    if depth_sample_frames < 0:
        raise ValueError("depth_sample_frames must be non-negative.")
    if output in (geometry, pseudo):
        raise ValueError("Output directory must differ from both input directories.")
    if geometry in output.parents or pseudo in output.parents:
        raise ValueError("Output directory must not be nested inside an input sidecar.")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")

    geometry_manifest = _read_manifest(geometry, GEOMETRY_FORMAT)
    pseudo_manifest = _read_manifest(pseudo, PSEUDO_FORMAT)
    num_frames, num_cameras, geometry_files = _validate_geometry_arrays(
        geometry, geometry_manifest
    )
    (
        pseudo_files,
        depth_shape,
        valid_frames,
        valid_coverage,
        frame_stride,
    ) = _validate_pseudo_arrays(
        pseudo,
        pseudo_manifest,
        num_frames=num_frames,
        num_cameras=num_cameras,
        minimum_valid_coverage=minimum_valid_coverage,
        expected_frame_stride=expected_frame_stride,
        depth_sample_frames=depth_sample_frames,
    )
    overlap = set(geometry_files).intersection(pseudo_files)
    if overlap:
        raise ValueError(f"Input file keys overlap unexpectedly: {sorted(overlap)}")
    return PackagingPlan(
        geometry_root=geometry,
        pseudo_root=pseudo,
        output_dir=output,
        geometry_manifest=geometry_manifest,
        pseudo_manifest=pseudo_manifest,
        source_files={**geometry_files, **pseudo_files},
        num_frames=num_frames,
        num_cameras=num_cameras,
        depth_shape=depth_shape,
        valid_frames=valid_frames,
        valid_coverage=valid_coverage,
        frame_stride=frame_stride,
    )


def plan_report(plan: PackagingPlan, link_mode: str) -> dict[str, Any]:
    total_bytes = sum(path.stat().st_size for path in plan.source_files.values())
    return {
        "mode": "dry_run",
        "package_format": PACKAGE_FORMAT,
        "geometry_root": str(plan.geometry_root),
        "pseudo_root": str(plan.pseudo_root),
        "output_dir": str(plan.output_dir),
        "link_mode": link_mode,
        "num_frames": plan.num_frames,
        "num_cameras": plan.num_cameras,
        "depth_shape": list(plan.depth_shape),
        "depth_dtype": "float16",
        "valid_frames": plan.valid_frames,
        "valid_coverage": plan.valid_coverage,
        "frame_stride": plan.frame_stride,
        "training_only": True,
        "online_inference_depth": False,
        "source_bytes": total_bytes,
        "files": {name: str(path) for name, path in plan.source_files.items()},
    }


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
    payload = json.dumps(dict(value), indent=2, sort_keys=True) + "\n"
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _destination_names(source_files: Mapping[str, Path]) -> dict[str, str]:
    destinations: dict[str, str] = {}
    used: set[str] = set()
    for name, source in source_files.items():
        candidate = source.name
        if candidate in used:
            candidate = f"{name}{source.suffix}"
        if candidate in used:
            raise ValueError(f"Cannot assign a unique destination filename for {name}.")
        destinations[name] = candidate
        used.add(candidate)
    return destinations


def package_sidecar(plan: PackagingPlan, *, link_mode: str = "hardlink") -> Path:
    if link_mode not in {"hardlink", "copy"}:
        raise ValueError("link_mode must be hardlink or copy.")
    output = plan.output_dir
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    work = output.parent / f".{output.name}.inprogress-{os.getpid()}-{uuid.uuid4().hex}"
    work.mkdir()
    destination_names = _destination_names(plan.source_files)
    try:
        if link_mode == "copy":
            required_bytes = sum(path.stat().st_size for path in plan.source_files.values())
            free_bytes = shutil.disk_usage(output.parent).free
            if free_bytes < required_bytes:
                raise OSError(
                    f"Copy mode needs {required_bytes} bytes but only {free_bytes} are free "
                    f"on {output.parent}."
                )
        for name, source in plan.source_files.items():
            destination = work / destination_names[name]
            if link_mode == "hardlink":
                try:
                    os.link(source, destination, follow_symlinks=False)
                except OSError as exc:
                    raise OSError(
                        f"Hardlink failed for {source} -> {destination}: {exc}. "
                        "Inputs and output must share a filesystem; explicitly use "
                        "--link-mode copy to permit a physical copy."
                    ) from exc
            else:
                shutil.copy2(source, destination, follow_symlinks=False)

        manifest = dict(plan.geometry_manifest)
        manifest["files"] = destination_names
        manifest["status"] = "complete"
        manifest["pseudo_depth_training_only"] = True
        manifest["online_inference_depth"] = False
        manifest["pseudo_depth_source"] = {
            "format": plan.pseudo_manifest["format"],
            "manifest": str(plan.pseudo_root / "manifest.json"),
            "frame_stride": plan.frame_stride,
            "output_size_hw": list(plan.depth_shape[-2:]),
            "num_valid_frames": plan.valid_frames,
            "valid_coverage": plan.valid_coverage,
        }
        manifest["packaging"] = {
            "format": PACKAGE_FORMAT,
            "link_mode": link_mode,
            "geometry_source_manifest": str(plan.geometry_root / "manifest.json"),
            "immutable_source_contract": True,
        }
        _atomic_write_json(work / "manifest.json", manifest)
    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise

    try:
        packaged_manifest = _read_manifest(work, GEOMETRY_FORMAT)
        frames, cameras, _ = _validate_geometry_arrays_allow_depth(
            work, packaged_manifest
        )
        _validate_packaged_depth(work, packaged_manifest, frames, cameras)
        os.replace(work, output)
    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return output


def _validate_geometry_arrays_allow_depth(
    root: Path, manifest: dict[str, Any]
) -> tuple[int, int, dict[str, Path]]:
    stripped = dict(manifest)
    stripped["files"] = {
        key: value
        for key, value in manifest["files"].items()
        if key not in PSEUDO_REQUIRED
    }
    return _validate_geometry_arrays(root, stripped)


def _validate_packaged_depth(
    root: Path, manifest: dict[str, Any], num_frames: int, num_cameras: int
) -> None:
    depth = np.load(
        _manifest_file(root, manifest, "pseudo_depth"),
        mmap_mode="r",
        allow_pickle=False,
    )
    valid = np.load(
        _manifest_file(root, manifest, "pseudo_depth_valid"),
        mmap_mode="r",
        allow_pickle=False,
    )
    if (
        depth.dtype != np.float16
        or depth.ndim != 4
        or depth.shape[:2] != (num_frames, num_cameras)
    ):
        raise ValueError("Packaged pseudo_depth failed final shape/dtype validation.")
    if valid.dtype != np.bool_ or valid.shape != (num_frames, num_cameras):
        raise ValueError("Packaged pseudo_depth_valid failed final shape/dtype validation.")
    if manifest.get("pseudo_depth_training_only") is not True:
        raise ValueError("Packaged manifest lost the training-only depth flag.")
    if manifest.get("online_inference_depth") is not False:
        raise ValueError("Packaged manifest permits online depth unexpectedly.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-dir", type=Path, required=True)
    parser.add_argument("--pseudo-depth-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--link-mode", choices=("hardlink", "copy"), default="hardlink")
    parser.add_argument("--minimum-valid-coverage", type=float, default=0.01)
    parser.add_argument("--expected-frame-stride", type=int)
    parser.add_argument("--depth-sample-frames", type=int, default=32)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan = build_plan(
        args.geometry_dir,
        args.pseudo_depth_dir,
        args.output_dir,
        minimum_valid_coverage=args.minimum_valid_coverage,
        expected_frame_stride=args.expected_frame_stride,
        depth_sample_frames=args.depth_sample_frames,
    )
    if args.dry_run:
        print(json.dumps(plan_report(plan, args.link_mode), indent=2, sort_keys=True))
        return
    output = package_sidecar(plan, link_mode=args.link_mode)
    print(f"Published immutable target_geometry_v1 package: {output}")


if __name__ == "__main__":
    main()
