#!/usr/bin/env python3
"""Fail-closed readiness audit for RoboTwin ALOHA/cuRobo planning.

The audit is intentionally separate from trajectory collection.  It verifies
the pinned cuRobo source, the five compiled CUDA extensions, a visible CUDA
device, the exact configs derived from RoboTwin's official templates, their
URDF/collision-sphere/mesh paths, and a real CUDA forward-kinematics call for
both arms.  It never creates a RoboTwin task or invokes ``play_once``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from typing import Any, Callable
import xml.etree.ElementTree as ET

import yaml

from scripts.setup.prepare_robotwin2_planner_configs import (
    PLANNER_SIDES,
    expected_config_text,
)


FORMAT_NAME = "robotwin2_aloha_curobo_planner_readiness_v1"
EXPECTED_CUROBO_TAG = "v0.7.8"
EXPECTED_CUROBO_COMMIT = "d64c4b005459db10c5dd867d8b30a87d5bda9bdb"
CUDA_EXTENSIONS = (
    "curobo.curobolib.lbfgs_step_cu",
    "curobo.curobolib.kinematics_fused_cu",
    "curobo.curobolib.line_search_cu",
    "curobo.curobolib.tensor_step_cu",
    "curobo.curobolib.geom_cu",
)
SIDE_CONTRACT = {
    "left": {
        "base_link": "fl_base_link",
        "ee_link": "fl_link6",
        "joint_prefix": "fl_joint",
        "sphere_file": "collision_aloha_left.yml",
    },
    "right": {
        "base_link": "fr_base_link",
        "ee_link": "fr_link6",
        "joint_prefix": "fr_joint",
        "sphere_file": "collision_aloha_right.yml",
    },
}


class PlannerReadinessError(RuntimeError):
    """A human-actionable planner readiness failure."""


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
        self.checks: list[Check] = []

    def run(self, name: str, function: Callable[[], dict[str, Any]]) -> None:
        try:
            details = function()
        except Exception as error:
            self.checks.append(
                Check(
                    name=name,
                    status="fail",
                    message=f"{type(error).__name__}: {error}",
                    details={},
                )
            )
        else:
            self.checks.append(
                Check(name=name, status="pass", message="ready", details=details)
            )


def _run_checked(command: list[str], *, timeout: int = 30) -> str:
    try:
        result = subprocess.run(
            command,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as error:
        raise PlannerReadinessError(
            f"Command timed out after {timeout}s: {command}"
        ) from error
    if result.returncode != 0:
        raise PlannerReadinessError(
            f"Command failed ({result.returncode}): {command}; "
            f"stderr={result.stderr.strip()[-2000:]}"
        )
    return result.stdout.strip()


def inspect_curobo_source(robotwin_root: Path) -> dict[str, Any]:
    source = robotwin_root.resolve() / "envs" / "curobo"
    if not (source / ".git").exists():
        raise PlannerReadinessError(
            f"Pinned cuRobo source checkout is missing: {source / '.git'}"
        )
    head = _run_checked(["git", "-C", str(source), "rev-parse", "HEAD"])
    if head != EXPECTED_CUROBO_COMMIT:
        raise PlannerReadinessError(
            f"cuRobo HEAD={head}, expected {EXPECTED_CUROBO_COMMIT} "
            f"({EXPECTED_CUROBO_TAG})."
        )
    tag = _run_checked(
        ["git", "-C", str(source), "describe", "--tags", "--exact-match", "HEAD"]
    )
    if tag != EXPECTED_CUROBO_TAG:
        raise PlannerReadinessError(
            f"cuRobo source tag={tag!r}, expected {EXPECTED_CUROBO_TAG!r}."
        )
    remote = _run_checked(
        ["git", "-C", str(source), "remote", "get-url", "origin"]
    )
    normalized = remote.removesuffix(".git").rstrip("/")
    if normalized != "https://github.com/NVlabs/curobo":
        raise PlannerReadinessError(f"Unexpected cuRobo origin: {remote}")
    return {
        "source": str(source),
        "origin": remote,
        "tag": tag,
        "commit": head,
    }


def _require_regular_nonempty(path: Path, label: str) -> None:
    if not path.is_file() or path.stat().st_size <= 0:
        raise PlannerReadinessError(f"Missing or empty {label}: {path}")


def _yaml_mapping(path: Path) -> dict[str, Any]:
    _require_regular_nonempty(path, "YAML file")
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as error:
        raise PlannerReadinessError(f"Invalid YAML {path}: {error}") from error
    if not isinstance(value, dict):
        raise PlannerReadinessError(f"Expected YAML mapping: {path}")
    return value


def _resolve_urdf_mesh(embodiment: Path, filename: str) -> Path:
    value = PurePosixPath(filename)
    if value.is_absolute() or ".." in value.parts:
        raise PlannerReadinessError(f"Unsafe URDF mesh path: {filename!r}")


    expected_prefix = ("aloha_maniskill_sim", "meshes")
    if value.parts[:2] != expected_prefix or len(value.parts) < 3:
        raise PlannerReadinessError(
            f"Unsupported ALOHA URDF mesh path convention: {filename!r}"
        )
    relative = Path(*value.parts[2:])
    resolved = (embodiment / "meshes" / relative).resolve()
    try:
        resolved.relative_to((embodiment / "meshes").resolve())
    except ValueError as error:
        raise PlannerReadinessError(f"URDF mesh escapes embodiment: {filename}") from error
    _require_regular_nonempty(resolved, "URDF collision mesh")
    return resolved


def _inspect_side_config(
    robotwin_root: Path,
    side: str,
    urdf_root: ET.Element | None,
) -> tuple[dict[str, Any], ET.Element]:
    root = robotwin_root.resolve()
    embodiment = root / "assets" / "embodiments" / "aloha-agilex"
    template, target, expected_text = expected_config_text(root, side)
    _require_regular_nonempty(target, f"generated {side} planner config")
    actual_text = target.read_text(encoding="utf-8")
    if actual_text != expected_text:
        raise PlannerReadinessError(
            f"{target} is stale or was not generated from {template} for {root}."
        )
    if "$ASSETS_PATH" in actual_text or "${ASSETS_PATH}" in actual_text:
        raise PlannerReadinessError(f"Unresolved ASSETS_PATH in {target}")
    config = _yaml_mapping(target)
    try:
        kinematics = config["robot_cfg"]["kinematics"]
        planner = config["planner"]
    except Exception as error:
        raise PlannerReadinessError(
            f"Planner config lacks robot_cfg.kinematics/planner: {target}"
        ) from error
    if not isinstance(kinematics, dict) or not isinstance(planner, dict):
        raise PlannerReadinessError(f"Invalid planner config structure: {target}")

    contract = SIDE_CONTRACT[side]
    for key in ("base_link", "ee_link"):
        if kinematics.get(key) != contract[key]:
            raise PlannerReadinessError(
                f"{target}: {key}={kinematics.get(key)!r}, "
                f"expected {contract[key]!r}."
            )
    frame_bias = planner.get("frame_bias")
    if (
        not isinstance(frame_bias, list)
        or len(frame_bias) != 3
        or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in frame_bias)
    ):
        raise PlannerReadinessError(f"Invalid planner.frame_bias in {target}")

    expected_urdf = (
        embodiment / "urdf" / "arx5_description_isaac.urdf"
    ).resolve()
    urdf = Path(str(kinematics.get("urdf_path", ""))).expanduser()
    if not urdf.is_absolute() or urdf.resolve() != expected_urdf:
        raise PlannerReadinessError(
            f"{target}: urdf_path={urdf}, expected {expected_urdf}."
        )
    _require_regular_nonempty(expected_urdf, "ALOHA URDF")
    if urdf_root is None:
        try:
            urdf_root = ET.parse(expected_urdf).getroot()
        except Exception as error:
            raise PlannerReadinessError(
                f"Cannot parse ALOHA URDF {expected_urdf}: {error}"
            ) from error
    urdf_links = {
        str(link.attrib.get("name")): link for link in urdf_root.findall("link")
    }

    expected_spheres = (embodiment / str(contract["sphere_file"])).resolve()
    spheres_path = Path(str(kinematics.get("collision_spheres", ""))).expanduser()
    if not spheres_path.is_absolute() or spheres_path.resolve() != expected_spheres:
        raise PlannerReadinessError(
            f"{target}: collision_spheres={spheres_path}, expected {expected_spheres}."
        )
    sphere_data = _yaml_mapping(expected_spheres)
    sphere_map = sphere_data.get("collision_spheres")
    if not isinstance(sphere_map, dict) or not sphere_map:
        raise PlannerReadinessError(
            f"collision_spheres mapping is empty: {expected_spheres}"
        )

    collision_links = kinematics.get("collision_link_names")
    mesh_links = kinematics.get("mesh_link_names")
    if not isinstance(collision_links, list) or not collision_links:
        raise PlannerReadinessError(f"collision_link_names is empty in {target}")
    if not isinstance(mesh_links, list) or mesh_links != collision_links:
        raise PlannerReadinessError(
            f"mesh_link_names must exactly match collision_link_names in {target}"
        )
    missing_urdf = sorted(set(collision_links) - set(urdf_links))
    missing_spheres = sorted(set(collision_links) - set(sphere_map))
    if missing_urdf or missing_spheres:
        raise PlannerReadinessError(
            f"{target}: missing URDF links={missing_urdf}, "
            f"collision sphere links={missing_spheres}."
        )
    sphere_count = 0
    for link_name in collision_links:
        entries = sphere_map[link_name]
        if not isinstance(entries, list) or not entries:
            raise PlannerReadinessError(
                f"No collision spheres for {link_name} in {expected_spheres}"
            )
        for entry in entries:
            center = entry.get("center") if isinstance(entry, dict) else None
            radius = entry.get("radius") if isinstance(entry, dict) else None
            if (
                not isinstance(center, list)
                or len(center) != 3
                or not all(
                    isinstance(value, (int, float)) and math.isfinite(value)
                    for value in center
                )
                or not isinstance(radius, (int, float))
                or not math.isfinite(radius)
                or radius <= 0
            ):
                raise PlannerReadinessError(
                    f"Invalid collision sphere for {link_name}: {entry!r}"
                )
            sphere_count += 1

    joint_names = kinematics.get("cspace", {}).get("joint_names")
    if (
        not isinstance(joint_names, list)
        or len(joint_names) != 8
        or len(set(joint_names)) != 8
        or not all(str(name).startswith(str(contract["joint_prefix"])) for name in joint_names)
    ):
        raise PlannerReadinessError(f"Unexpected cspace.joint_names in {target}")

    collision_meshes: set[Path] = set()
    for link_name in collision_links:
        for mesh in urdf_links[link_name].findall("./collision//mesh"):
            filename = mesh.attrib.get("filename")
            if not filename:
                raise PlannerReadinessError(
                    f"Collision mesh without filename on URDF link {link_name}"
                )
            collision_meshes.add(_resolve_urdf_mesh(embodiment, filename))

    return (
        {
            "side": side,
            "template": str(template),
            "config": str(target),
            "urdf": str(expected_urdf),
            "base_link": contract["base_link"],
            "ee_link": contract["ee_link"],
            "joint_names": list(joint_names),
            "collision_links": len(collision_links),
            "collision_spheres": sphere_count,
            "collision_meshes": sorted(str(path) for path in collision_meshes),
            "collision_sphere_file": str(expected_spheres),
        },
        urdf_root,
    )


def inspect_planner_configs(robotwin_root: Path) -> dict[str, Any]:
    root = robotwin_root.expanduser().resolve()
    reports: list[dict[str, Any]] = []
    urdf_root: ET.Element | None = None
    for side in PLANNER_SIDES:
        report, urdf_root = _inspect_side_config(root, side, urdf_root)
        reports.append(report)
    return {
        "robotwin_root": str(root),
        "official_template_transform_exact": True,
        "sides": reports,
    }


_RUNTIME_PROBE = r'''
import importlib
import json
from pathlib import Path
import sys

import torch
import curobo

source_root = Path(sys.argv[1]).resolve()
config_paths = [Path(value).resolve() for value in sys.argv[2:]]
package_path = Path(curobo.__file__).resolve()
if source_root not in package_path.parents:
    raise RuntimeError(
        f"Imported curobo from {package_path}, expected source under {source_root}"
    )
if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    raise RuntimeError("torch.cuda has no visible device")

extension_names = [
    "curobo.curobolib.lbfgs_step_cu",
    "curobo.curobolib.kinematics_fused_cu",
    "curobo.curobolib.line_search_cu",
    "curobo.curobolib.tensor_step_cu",
    "curobo.curobolib.geom_cu",
]
extensions = {}
for name in extension_names:
    module = importlib.import_module(name)
    path = Path(module.__file__).resolve()
    if source_root not in path.parents or path.suffix != ".so" or path.stat().st_size <= 0:
        raise RuntimeError(f"Invalid compiled extension {name}: {path}")
    extensions[name] = str(path)

from curobo.cuda_robot_model.cuda_robot_model import (
    CudaRobotModel,
    CudaRobotModelConfig,
)
from curobo.types.base import TensorDeviceType
from curobo.wrap.reacher.motion_gen import (
    MotionGen,
    MotionGenConfig,
    MotionGenPlanConfig,
    PoseCostMetric,
)

device = torch.device("cuda:0")
cuda_value = (torch.arange(1024, device=device, dtype=torch.float32).sin().square().sum())
cuda_value = float(cuda_value.item())
models = []
for path in config_paths:
    config = CudaRobotModelConfig.from_robot_yaml_file(
        str(path), tensor_args=TensorDeviceType(device=device)
    )
    model = CudaRobotModel(config)
    q = torch.zeros((1, model.get_dof()), device=device, dtype=torch.float32)
    state = model.get_state(q)
    torch.cuda.synchronize(device)
    if not torch.isfinite(state.ee_position).all() or not torch.isfinite(state.ee_quaternion).all():
        raise RuntimeError(f"Non-finite CUDA kinematics output for {path}")
    models.append({
        "config": str(path),
        "dof": int(model.get_dof()),
        "ee_position": state.ee_position.detach().cpu().tolist(),
        "ee_quaternion": state.ee_quaternion.detach().cpu().tolist(),
        "collision_spheres": int(state.link_spheres_tensor.shape[-2]),
    })

print(json.dumps({
    "curobo_version_metadata": str(getattr(curobo, "__version__", "unknown")),
    "curobo_package": str(package_path),
    "torch_version": torch.__version__,
    "cuda_runtime": torch.version.cuda,
    "cuda_device_count": torch.cuda.device_count(),
    "cuda_device_name": torch.cuda.get_device_name(0),
    "cuda_tensor_probe": cuda_value,
    "extensions": extensions,
    "motion_gen_import": True,
    "kinematics_models": models,
}))
'''


def inspect_runtime(
    python: Path,
    robotwin_root: Path,
    *,
    timeout: int = 180,
) -> dict[str, Any]:


    python = python.expanduser().absolute()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise PlannerReadinessError(f"Python is not executable: {python}")
    source = robotwin_root.resolve() / "envs" / "curobo"
    embodiment = (
        robotwin_root.resolve() / "assets" / "embodiments" / "aloha-agilex"
    )
    configs = [embodiment / f"curobo_{side}.yml" for side in PLANNER_SIDES]
    output = _run_checked(
        [str(python), "-c", _RUNTIME_PROBE, str(source), *(str(path) for path in configs)],
        timeout=timeout,
    )
    try:
        value = json.loads(output.splitlines()[-1])
    except Exception as error:
        raise PlannerReadinessError(
            f"Runtime probe did not return JSON: {output[-2000:]}"
        ) from error
    if not isinstance(value, dict):
        raise PlannerReadinessError("Runtime probe result is not a JSON mapping.")
    if set(value.get("extensions", {})) != set(CUDA_EXTENSIONS):
        raise PlannerReadinessError("Runtime probe did not load all five CUDA extensions.")
    models = value.get("kinematics_models")
    if not isinstance(models, list) or len(models) != 2:
        raise PlannerReadinessError("Runtime probe did not execute both arm models.")
    value["python"] = str(python)
    value["source_pin_verified_separately"] = True
    return value


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(
            json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    auditor = Auditor()
    auditor.run("curobo_source_pin", lambda: inspect_curobo_source(args.robotwin_root))
    auditor.run("planner_configs", lambda: inspect_planner_configs(args.robotwin_root))
    auditor.run(
        "cuda_runtime",
        lambda: inspect_runtime(
            args.python, args.robotwin_root, timeout=args.runtime_timeout
        ),
    )
    ready = all(check.status == "pass" for check in auditor.checks)
    return {
        "format": FORMAT_NAME,
        "status": "ready" if ready else "not_ready",
        "exit_code": 0 if ready else 2,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "robotwin_root": str(args.robotwin_root),
        "expected_curobo": {
            "tag": EXPECTED_CUROBO_TAG,
            "commit": EXPECTED_CUROBO_COMMIT,
            "cuda_extensions": list(CUDA_EXTENSIONS),
        },
        "collection_started": False,
        "summary": {
            "checks": len(auditor.checks),
            "passed": sum(check.status == "pass" for check in auditor.checks),
            "failed": sum(check.status == "fail" for check in auditor.checks),
        },
        "checks": [check.as_dict() for check in auditor.checks],
    }


def _parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robotwin-root",
        type=Path,
        default=repo_root / "third_party" / "RoboTwin",
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=repo_root.parent / ".target3d_venv" / "bin" / "python",
    )
    parser.add_argument("--runtime-timeout", type=int, default=180)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=(
            repo_root
            / "artifacts"
            / "readiness"
            / "robotwin2_planner_readiness_latest.json"
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.runtime_timeout <= 0:
        raise SystemExit("--runtime-timeout must be positive")
    args.robotwin_root = args.robotwin_root.expanduser().resolve()
    args.output_json = args.output_json.expanduser().resolve()
    args.python = args.python.expanduser().absolute()
    report = build_report(args)
    _write_json_atomic(args.output_json, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return int(report["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
