#!/usr/bin/env python3
"""Read-only readiness audit for Target-Centric 3D ImageWAM jobs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any


REQUIRED_TRAIN_MODULES = (
    "torch",
    "torchvision",
    "accelerate",
    "deepspeed",
    "hydra",
    "omegaconf",
    "safetensors",
    "transformers",
    "yaml",
    "numpy",
)


def read_simple_env(path: Path) -> dict[str, str]:
    """Read assignment-only .env files without executing shell contents."""

    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        value = value.strip().strip("\"'")
        if name and name.replace("_", "").isalnum():
            values[name] = value
    return values


def path_gate(path: Path, kind: str) -> dict[str, Any]:
    exists = path.is_file() if kind == "file" else path.is_dir()
    result: dict[str, Any] = {
        "status": "pass" if exists else "fail",
        "path": str(path),
        "expected_kind": kind,
    }
    if exists and kind == "file":
        result["size_bytes"] = path.stat().st_size
    return result


def manifest_gate(
    root: Path,
    *,
    expected_format: str,
    expected_cameras: int,
    required_files: tuple[str, ...],
) -> dict[str, Any]:
    path = root / "manifest.json"
    result: dict[str, Any] = {
        "status": "fail",
        "root": str(root),
        "manifest": str(path),
        "expected_format": expected_format,
        "expected_cameras": expected_cameras,
    }
    if not path.is_file():
        result["reason"] = "manifest_missing"
        return result
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        result["reason"] = f"manifest_unreadable:{type(exc).__name__}"
        return result
    result.update(
        {
            "format": value.get("format"),
            "sidecar_status": value.get("status", "complete"),
            "num_frames": value.get("num_frames"),
            "num_cameras": value.get("num_cameras"),
            "observation_offsets": value.get("observation_offsets"),
        }
    )
    files = value.get("files") if isinstance(value.get("files"), dict) else {}
    result["available_file_keys"] = sorted(files)
    missing_keys = [name for name in required_files if name not in files]
    missing_paths = [
        str(root / relative)
        for relative in files.values()
        if not (root / relative).is_file()
    ]
    result["missing_file_keys"] = missing_keys
    result["missing_paths"] = missing_paths
    valid = (
        value.get("format") == expected_format
        and value.get("status", "complete") == "complete"
        and int(value.get("num_cameras", -1)) == expected_cameras
        and not missing_keys
        and not missing_paths
    )
    result["status"] = "pass" if valid else "fail"
    if not valid:
        result["reason"] = "manifest_contract_failed"
    return result


def qwen_cache_gate(root: Path, minimum: int) -> dict[str, Any]:
    count = (
        sum(1 for _ in root.glob("*.qwen3_flux2_len512.pt"))
        if root.is_dir()
        else 0
    )
    return {
        "status": "pass" if count >= minimum else "fail",
        "path": str(root),
        "file_pattern": "*.qwen3_flux2_len512.pt",
        "count": count,
        "minimum": minimum,
    }


def gpu_probe() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return {"status": "fail", "visible_count": 0, "reason": "nvidia-smi_missing"}
    completed = subprocess.run(
        [executable, "-L"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    return {
        "status": "pass" if completed.returncode == 0 and lines else "fail",
        "visible_count": len(lines),
        "devices": lines,
    }


def python_probe(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "path": str(path),
        "status": "fail",
        "executable": path.is_file() and os.access(path, os.X_OK),
    }
    if not result["executable"]:
        result["reason"] = "interpreter_missing_or_not_executable"
        return result
    program = (
        "import importlib.util,json,sys;"
        f"mods={REQUIRED_TRAIN_MODULES!r};"
        "missing=[m for m in mods if importlib.util.find_spec(m) is None];"
        "print(json.dumps({'version':sys.version.split()[0],'missing_modules':missing}))"
    )
    completed = subprocess.run(
        [str(path), "-c", program],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if completed.returncode != 0:
        result["reason"] = "interpreter_probe_failed"
        result["stderr"] = completed.stderr.strip()[-500:]
        return result
    payload = json.loads(completed.stdout)
    accelerate_cli = path.parent / "accelerate"
    payload["accelerate_cli"] = str(accelerate_cli)
    payload["accelerate_cli_exists"] = accelerate_cli.is_file()
    result.update(payload)
    result["status"] = (
        "pass"
        if not payload["missing_modules"] and payload["accelerate_cli_exists"]
        else "fail"
    )
    if result["status"] == "fail":
        result["reason"] = "training_dependencies_incomplete"
    return result


def candidate_pythons(configured: str | None) -> list[Path]:
    raw = [
        Path(configured) if configured else None,
        Path(sys.executable),
        Path("/opt/conda/bin/python"),
    ]
    conda_root = Path("/opt/conda/envs")
    if conda_root.is_dir():
        raw.extend(sorted(conda_root.glob("*/bin/python")))
    output: list[Path] = []
    seen: set[str] = set()
    for value in raw:
        if value is None:
            continue
        key = str(value)
        if key not in seen:
            output.append(value)
            seen.add(key)
    return output


def launcher_audit(
    repo_root: Path,
    common_env: dict[str, str],
    robot_env: dict[str, str],
) -> list[dict[str, Any]]:
    launchers = (
        ("smoke", "scripts/flux2/run_target3d_smoke.sh", common_env),
        ("warmup", "scripts/flux2/run_target3d_warmup.sh", common_env),
        ("j1", "scripts/flux2/run_target3d_j1_libero.sh", common_env),
        ("j2", "scripts/flux2/run_target3d_j2_robotwin.sh", robot_env),
        ("j3", "scripts/flux2/run_target3d_j3_ablations.sh", common_env),
        ("j4", "scripts/flux2/run_target3d_j4_retry_eval.sh", common_env),
    )
    output = []
    for name, relative, extra_env in launchers:
        environment = os.environ.copy()
        environment.update(extra_env)
        environment.update(
            {
                "TARGET3D_EXECUTE": "false",
                "J4_ACTION": "eval",
                "SUITE": "libero",
                "CKPT_PATH": "/nonexistent/target3d-readiness-audit.pt",
                "DATASET_STATS_PATH": "/nonexistent/target3d-readiness-stats.json",
            }
        )
        if name == "j2":
            environment["SUITE"] = "robotwin"
        completed = subprocess.run(
            ["bash", relative],
            cwd=repo_root,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        combined = (completed.stdout + completed.stderr).strip().splitlines()
        output.append(
            {
                "id": name,
                "launcher": relative,
                "mode": "plan_only",
                "returncode": completed.returncode,
                "status": "pass" if completed.returncode == 0 else "blocked",
                "tail": combined[-8:],
            }
        )
    return output


def build_report(repo_root: Path, run_launchers: bool = False) -> dict[str, Any]:
    env_file = repo_root / ".env.local"
    settings = read_simple_env(env_file)
    settings.update({key: value for key, value in os.environ.items() if value})

    data_root = Path(
        settings.get(
            "DATA_ROOT",
            "/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2",
        )
    )
    model_root = Path(
        settings.get(
            "MODEL_ROOT",
            "/data/user/gae_wam/ImageWAM/checkpoints",
        )
    )
    data_parent = data_root.parent
    robotwin_root = Path(settings.get("ROBOTWIN_ROOT", data_parent / "robotwin2.0"))
    output_root = Path(
        settings.get(
            "OUTPUT_ROOT",
            "/data/user/gae_wam/ImageWAM/runs",
        )
    )

    paths = {
        "flux2_source": Path(settings.get("FLUX2_SRC", repo_root / "third_party/flux2")),
        "flux2_model": Path(settings.get("FLUX2_MODEL_PATH", model_root / "flux2/model.safetensors")),
        "flux2_ae": Path(settings.get("FLUX2_AE_MODEL_PATH", model_root / "flux2/ae.safetensors")),
        "qwen_model": Path(settings.get("FLUX2_QWEN3_MODEL_SPEC", model_root / "qwen/Qwen3-4B")),
        "libero_action_init": Path(
            settings.get(
                "ACTION_INIT",
                model_root / "action_dit_flux2_4b_libero_init.pt",
            )
        ),
        "robotwin_action_init": Path(
            settings.get(
                "ROBOTWIN_ACTION_INIT",
                model_root / "action_dit_flux2_4b_robotwin_init.pt",
            )
        ),
        "libero_qwen_cache": Path(
            settings.get(
                "QWEN_CACHE_DIR",
                data_root / "flux2_qwen3_cache_4b_len512",
            )
        ),
        "robotwin_qwen_cache": Path(
            settings.get(
                "ROBOTWIN_QWEN_CACHE_DIR",
                robotwin_root / "flux2_qwen3_cache_4b_len512",
            )
        ),
        "libero_masks": Path(
            settings.get(
                "MASK_SIDECAR_DIR",
                data_root / "libero_sam3_masks_v2_2_final_8gpu/merged",
            )
        ),
        "libero_geometry": Path(
            settings.get(
                "GEOMETRY_SIDECAR_DIR",
                data_root / "libero_target_geometry_v1_pseudo",
            )
        ),
        "libero_norm_stats": Path(
            settings.get(
                "PRETRAINED_NORM_STATS",
                output_root
                / "target3d/libero/warmup100-libero-target3d-no-pseudo-20260728/dataset_stats.json",
            )
        ),
        "robotwin_masks": Path(
            settings.get("ROBOTWIN_MASK_SIDECAR_DIR", robotwin_root / "target_masks")
        ),
        "robotwin_geometry": Path(
            settings.get(
                "ROBOTWIN_GEOMETRY_SIDECAR_DIR",
                robotwin_root / "target_geometry_v1",
            )
        ),
        "robotwin_nonidle": Path(
            settings.get("NONIDLE_FILTER_PATH", robotwin_root / "nonidle_ranges.json")
        ),
    }

    shared_assets = {
        "flux2_source": path_gate(paths["flux2_source"], "directory"),
        "flux2_model": path_gate(paths["flux2_model"], "file"),
        "flux2_ae": path_gate(paths["flux2_ae"], "file"),
        "qwen_model": path_gate(paths["qwen_model"], "directory"),
    }
    libero_dirs = {
        name: path_gate(
            Path(settings.get(env_name, data_root / default_name)),
            "directory",
        )
        for name, env_name, default_name in (
            ("spatial", "LIBERO_SPATIAL_DIR", "libero_spatial_no_noops_lerobot"),
            ("object", "LIBERO_OBJECT_DIR", "libero_object_no_noops_lerobot"),
            ("goal", "LIBERO_GOAL_DIR", "libero_goal_no_noops_lerobot"),
            ("libero_10", "LIBERO_10_DIR", "libero_10_no_noops_lerobot"),
        )
    }
    libero_geometry = manifest_gate(
        paths["libero_geometry"],
        expected_format="target_geometry_v1",
        expected_cameras=2,
        required_files=("intrinsics", "world_to_camera", "view_valid"),
    )
    geometry_files = set(libero_geometry.get("available_file_keys", ()))
    pseudo_depth = {
        "status": (
            "pass"
            if libero_geometry["status"] == "pass"
            and {"pseudo_depth", "pseudo_depth_valid"}.issubset(geometry_files)
            else "fail"
        ),
        "required_file_keys": ["pseudo_depth", "pseudo_depth_valid"],
        "available_file_keys": sorted(geometry_files),
    }
    libero = {
        "datasets": libero_dirs,
        "action_init": path_gate(paths["libero_action_init"], "file"),
        "qwen_cache": qwen_cache_gate(paths["libero_qwen_cache"], 40),
        "pretrained_norm_stats": path_gate(paths["libero_norm_stats"], "file"),
        "target_masks": manifest_gate(
            paths["libero_masks"],
            expected_format="packed_frames_v1",
            expected_cameras=2,
            required_files=("masks", "valid", "confidence", "episode_starts", "episode_ends"),
        ),
        "geometry": libero_geometry,
        "pseudo_depth": pseudo_depth,
    }
    robotwin = {
        "dataset_root": path_gate(robotwin_root, "directory"),
        "nonidle_filter": path_gate(paths["robotwin_nonidle"], "file"),
        "action_init": path_gate(paths["robotwin_action_init"], "file"),
        "qwen_cache": qwen_cache_gate(paths["robotwin_qwen_cache"], 1),
        "target_masks": manifest_gate(
            paths["robotwin_masks"],
            expected_format="packed_frames_v1",
            expected_cameras=3,
            required_files=("masks", "valid", "confidence", "episode_starts", "episode_ends"),
        ),
        "geometry": manifest_gate(
            paths["robotwin_geometry"],
            expected_format="target_geometry_v1",
            expected_cameras=3,
            required_files=(
                "intrinsics",
                "world_to_camera",
                "view_valid",
                "pseudo_depth",
                "pseudo_depth_valid",
            ),
        ),
    }

    configured_python = settings.get("PYTHON_BIN")
    python_results = [python_probe(path) for path in candidate_pythons(configured_python)]
    usable_python = next(
        (entry["path"] for entry in python_results if entry["status"] == "pass"),
        None,
    )
    gpu = gpu_probe()

    libero_no_pseudo_assets_ready = (
        all(entry["status"] == "pass" for entry in shared_assets.values())
        and all(entry["status"] == "pass" for entry in libero_dirs.values())
        and all(
            libero[name]["status"] == "pass"
            for name in (
                "action_init",
                "qwen_cache",
                "pretrained_norm_stats",
                "target_masks",
                "geometry",
            )
        )
    )
    libero_assets_ready = (
        libero_no_pseudo_assets_ready and libero["pseudo_depth"]["status"] == "pass"
    )
    robotwin_assets_ready = (
        all(entry["status"] == "pass" for entry in shared_assets.values())
        and all(entry["status"] == "pass" for entry in robotwin.values())
    )

    blockers = []
    if usable_python is None:
        blockers.append(
            {
                "id": "training_environment",
                "scope": "all",
                "action": "Create or restore a Python environment containing Accelerate, DeepSpeed, Hydra, Transformers and project dependencies; update PYTHON_BIN.",
            }
        )
    if libero["geometry"]["status"] != "pass":
        blockers.append(
            {
                "id": "libero_geometry_sidecar",
                "scope": "libero",
                "action": "Export measured/simulator intrinsics and world-to-camera transforms, then build target_geometry_v1 with pseudo-depth weak-prior arrays.",
            }
        )
    elif libero["pseudo_depth"]["status"] != "pass":
        blockers.append(
            {
                "id": "libero_pseudo_depth",
                "scope": "libero_full_target3d",
                "action": "Attach offline pseudo_depth and pseudo_depth_valid arrays before J1/J3 full-3D runs; standalone no-pseudo tasks may set REQUIRE_PSEUDO_DEPTH=false.",
            }
        )
    for name, gate in robotwin.items():
        if gate["status"] != "pass":
            blockers.append(
                {
                    "id": f"robotwin_{name}",
                    "scope": "robotwin",
                    "action": f"Produce or configure the missing RoboTwin {name.replace('_', ' ')} asset.",
                }
            )
    if gpu["visible_count"] < 8:
        blockers.append(
            {
                "id": "eight_gpu_allocation",
                "scope": "j1_j2_j3_j4",
                "action": "Request an 8-GPU allocation after asset gates pass; queue state is external.",
            }
        )

    report: dict[str, Any] = {
        "schema_version": "target3d_readiness_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "repo_root": str(repo_root),
        "safety": {
            "read_only_audit": True,
            "training_started": False,
            "scheduler_submitted": False,
        },
        "environment": {
            "env_file": str(env_file),
            "configured_python": configured_python,
            "python_candidates": python_results,
            "usable_training_python": usable_python,
            "gpu": gpu,
        },
        "shared_assets": shared_assets,
        "libero": libero,
        "robotwin": robotwin,
        "gates": {
            "single_gpu_visible": gpu["visible_count"] >= 1,
            "eight_gpu_allocation_visible": gpu["visible_count"] >= 8,
            "training_environment_ready": usable_python is not None,
            "libero_no_pseudo_assets_ready": libero_no_pseudo_assets_ready,
            "libero_assets_ready": libero_assets_ready,
            "libero_smoke_ready": libero_assets_ready and usable_python is not None and gpu["visible_count"] >= 1,
            "libero_no_pseudo_smoke_ready": (
                libero_no_pseudo_assets_ready
                and usable_python is not None
                and gpu["visible_count"] >= 1
            ),
            "libero_j1_ready_in_current_allocation": (
                libero_assets_ready and usable_python is not None and gpu["visible_count"] >= 8
            ),
            "robotwin_assets_ready": robotwin_assets_ready,
            "robotwin_j2_ready_in_current_allocation": (
                robotwin_assets_ready and usable_python is not None and gpu["visible_count"] >= 8
            ),
        },
        "external_dependencies": {
            "eight_gpu_queue": "external_not_checked",
            "libero_wrist_calibration": "required_for_geometry_sidecar",
            "robotwin_collection_geometry": "required_for_geometry_sidecar",
        },
        "blockers": blockers,
    }
    if run_launchers:
        common_env = {
            "ACTION_INIT": str(paths["libero_action_init"]),
            "QWEN_CACHE_DIR": str(paths["libero_qwen_cache"]),
            "MASK_SIDECAR_DIR": str(paths["libero_masks"]),
            "GEOMETRY_SIDECAR_DIR": str(paths["libero_geometry"]),
            "PRETRAINED_NORM_STATS": str(paths["libero_norm_stats"]),
            "REQUIRE_PSEUDO_DEPTH": "true",
        }
        robot_env = {
            "ROBOTWIN_ROOT": str(robotwin_root),
            "NONIDLE_FILTER_PATH": str(paths["robotwin_nonidle"]),
            "ACTION_INIT": str(paths["robotwin_action_init"]),
            "QWEN_CACHE_DIR": str(paths["robotwin_qwen_cache"]),
            "MASK_SIDECAR_DIR": str(paths["robotwin_masks"]),
            "GEOMETRY_SIDECAR_DIR": str(paths["robotwin_geometry"]),
        }
        report["launcher_plan_audit"] = launcher_audit(
            repo_root,
            common_env,
            robot_env,
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run-launcher-preflight", action="store_true")
    args = parser.parse_args()
    report = build_report(args.repo_root.resolve(), args.run_launcher_preflight)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        sys.stdout.write(payload)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
        print(f"Wrote readiness report to {args.output}")


if __name__ == "__main__":
    main()
