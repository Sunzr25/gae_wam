#!/usr/bin/env python3
"""Audit the dedicated target3d interpreter without loading a model."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any


def gate(passed: bool, **details: Any) -> dict[str, Any]:
    return {"status": "pass" if passed else "fail", **details}


def import_gate(name: str) -> dict[str, Any]:
    try:
        module = importlib.import_module(name)
    except Exception as exc:
        return gate(
            False,
            module=name,
            error=f"{type(exc).__name__}: {str(exc)[:400]}",
        )
    return gate(
        True,
        module=name,
        version=getattr(module, "__version__", None),
        origin=getattr(module, "__file__", None),
    )


def build_report(repo_root: Path, flux2_src: Path, libero_src: Path) -> dict[str, Any]:
    prefix = Path(sys.prefix).resolve()
    pyvenv = prefix / "pyvenv.cfg"
    pyvenv_text = pyvenv.read_text(encoding="utf-8") if pyvenv.is_file() else ""
    system_site = "include-system-site-packages = true" in pyvenv_text.lower()

    for path in (
        repo_root / "src",
        flux2_src,
        flux2_src / "src",
        libero_src,
    ):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)

    imports = {
        name: import_gate(name)
        for name in (
            "torch",
            "torchvision",
            "accelerate",
            "deepspeed",
            "hydra",
            "omegaconf",
            "safetensors",
            "transformers",
            "numpy",
            "cv2",
            "imagewam",
            "gae_wam.trainer",
            "gae_wam.models.backbones.imagewam",
            "libero",
            "libero.libero",
            "mujoco",
            "robosuite",
            "bddl",
        )
    }
    libero_config = Path(
        os.environ.get("LIBERO_CONFIG_PATH", str(Path.home() / ".libero"))
    ) / "config.yaml"
    libero_config_details: dict[str, Any] = {"path": str(libero_config)}
    libero_config_ok = False
    if libero_config.is_file():
        try:
            import yaml

            value = yaml.safe_load(libero_config.read_text(encoding="utf-8"))
            required = ("benchmark_root", "bddl_files", "init_states", "datasets", "assets")
            missing_keys = [name for name in required if name not in value]
            missing_paths = [
                str(value[name])
                for name in required
                if name in value and not Path(value[name]).exists()
            ]
            libero_config_details.update(
                {"missing_keys": missing_keys, "missing_paths": missing_paths}
            )
            libero_config_ok = not missing_keys and not missing_paths
        except Exception as exc:
            libero_config_details["error"] = f"{type(exc).__name__}: {exc}"

    torch_origin = Path(imports["torch"].get("origin") or "/").resolve()
    torchvision_origin = Path(imports["torchvision"].get("origin") or "/").resolve()
    torch_is_external = (
        imports["torch"]["status"] == "pass"
        and prefix not in torch_origin.parents
        and imports["torchvision"]["status"] == "pass"
        and prefix not in torchvision_origin.parents
    )
    pip_check = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )

    zero_launchers = {}
    for name in ("train_zero1.sh", "train_zero2.sh"):
        path = repo_root / "scripts" / name
        text = path.read_text(encoding="utf-8") if path.is_file() else ""
        zero_launchers[name] = gate(
            '"${PYTHON_BIN}" -m accelerate.commands.launch' in text,
            path=str(path),
            contract="PYTHON_BIN -m accelerate.commands.launch",
        )

    numpy_version = str(imports["numpy"].get("version") or "")
    opencv_version = str(imports["cv2"].get("version") or "")
    gates = {
        "dedicated_venv": gate(
            prefix != Path(sys.base_prefix).resolve(),
            prefix=str(prefix),
            base_prefix=str(Path(sys.base_prefix).resolve()),
        ),
        "system_site_packages": gate(system_site, pyvenv_cfg=str(pyvenv)),
        "system_torch_reused": gate(
            torch_is_external,
            torch_origin=str(torch_origin),
            torchvision_origin=str(torchvision_origin),
        ),
        "numpy_1_26": gate(numpy_version.startswith("1.26."), version=numpy_version),
        "opencv_4_10": gate(opencv_version.startswith("4.10."), version=opencv_version),
        "pip_check": gate(
            pip_check.returncode == 0,
            returncode=pip_check.returncode,
            stdout=pip_check.stdout.strip(),
            stderr=pip_check.stderr.strip(),
        ),
        "all_imports": gate(
            all(value["status"] == "pass" for value in imports.values())
        ),
        "python_bin_launch_contract": gate(
            all(value["status"] == "pass" for value in zero_launchers.values())
        ),
        "libero_noninteractive_config": gate(
            libero_config_ok,
            **libero_config_details,
        ),
    }
    return {
        "schema_version": "target3d_environment_audit_v1",
        "python": {
            "executable": sys.executable,
            "version": sys.version.split()[0],
            "prefix": str(prefix),
            "base_prefix": str(Path(sys.base_prefix).resolve()),
        },
        "paths": {
            "repo_root": str(repo_root),
            "flux2_src": str(flux2_src),
            "libero_src": str(libero_src),
            "libero_config": str(libero_config),
        },
        "gates": gates,
        "imports": imports,
        "zero_launchers": zero_launchers,
        "ready": all(value["status"] == "pass" for value in gates.values()),
        "safety": {
            "model_loaded": False,
            "training_started": False,
            "packages_modified": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--flux2-src", type=Path, required=True)
    parser.add_argument("--libero-src", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = build_report(
        args.repo_root.resolve(),
        args.flux2_src.resolve(),
        args.libero_src.resolve(),
    )
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
        print(f"Wrote target3d environment audit to {args.output}")
    raise SystemExit(0 if report["ready"] else 2)


if __name__ == "__main__":
    main()
