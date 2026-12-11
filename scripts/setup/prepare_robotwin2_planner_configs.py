#!/usr/bin/env python3
"""Materialize RoboTwin's ALOHA cuRobo configs from the official templates."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import yaml


FORMAT_NAME = "robotwin2_aloha_curobo_config_setup_v1"
PLANNER_SIDES = ("left", "right")
PLACEHOLDERS = ("${ASSETS_PATH}", "$ASSETS_PATH")


class PlannerConfigSetupError(RuntimeError):
    """A fail-closed configuration-generation error."""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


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


def expected_config_text(robotwin_root: Path, side: str) -> tuple[Path, Path, str]:
    """Return the exact text produced by RoboTwin's official path updater."""

    if side not in PLANNER_SIDES:
        raise PlannerConfigSetupError(f"Unsupported planner side: {side!r}")
    root = robotwin_root.expanduser().resolve()
    embodiment = root / "assets" / "embodiments" / "aloha-agilex"
    template = embodiment / f"curobo_{side}_tmp.yml"
    target = embodiment / f"curobo_{side}.yml"
    if not template.is_file() or template.stat().st_size <= 0:
        raise PlannerConfigSetupError(
            f"Missing or empty official ALOHA cuRobo template: {template}"
        )
    source = template.read_text(encoding="utf-8")
    if "${ASSETS_PATH}" not in source and "$ASSETS_PATH" not in source:
        raise PlannerConfigSetupError(
            f"Template contains no official ASSETS_PATH placeholder: {template}"
        )


    rendered = source.replace("${ASSETS_PATH}", str(root))
    rendered = rendered.replace("$ASSETS_PATH", str(root))
    if any(token in rendered for token in PLACEHOLDERS):
        raise PlannerConfigSetupError(f"Unresolved placeholder remains in {template}")
    try:
        parsed = yaml.safe_load(rendered)
    except Exception as error:
        raise PlannerConfigSetupError(
            f"Rendered planner config is invalid YAML: {template}: {error}"
        ) from error
    if not isinstance(parsed, dict):
        raise PlannerConfigSetupError(
            f"Rendered planner config is not a YAML mapping: {template}"
        )
    return template, target, rendered


def materialize_one(robotwin_root: Path, side: str) -> dict[str, Any]:
    template, target, rendered = expected_config_text(robotwin_root, side)
    rendered_bytes = rendered.encode("utf-8")
    expected_sha256 = _sha256_bytes(rendered_bytes)
    if target.exists():
        if not target.is_file() or target.stat().st_size <= 0:
            raise PlannerConfigSetupError(
                f"Refusing to replace a non-regular or empty target: {target}"
            )
        actual = target.read_bytes()
        actual_sha256 = _sha256_bytes(actual)
        if actual != rendered_bytes:
            raise PlannerConfigSetupError(
                "Refusing to overwrite a conflicting generated planner config: "
                f"{target}; actual_sha256={actual_sha256}, "
                f"expected_sha256={expected_sha256}. Move it aside explicitly, "
                "then rerun this command."
            )
        result = "reused_exact"
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}")
        if temporary.exists():
            raise PlannerConfigSetupError(f"Stale temporary file exists: {temporary}")
        try:
            with temporary.open("xb") as handle:
                handle.write(rendered_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, template.stat().st_mode & 0o777)
            try:


                os.link(temporary, target)
                result = "created"
            except FileExistsError:
                actual = target.read_bytes() if target.is_file() else b""
                if actual != rendered_bytes:
                    raise PlannerConfigSetupError(
                        "A conflicting planner config appeared concurrently: "
                        f"{target}; refusing to overwrite it."
                    )
                result = "reused_exact_after_race"
        finally:
            temporary.unlink(missing_ok=True)
        if target.read_bytes() != rendered_bytes:
            raise PlannerConfigSetupError(f"Atomic write verification failed: {target}")
    return {
        "side": side,
        "template": str(template),
        "target": str(target),
        "result": result,
        "bytes": len(rendered_bytes),
        "sha256": expected_sha256,
    }


def materialize_configs(robotwin_root: Path) -> dict[str, Any]:
    root = robotwin_root.expanduser().resolve()


    for side in PLANNER_SIDES:
        _, target, rendered = expected_config_text(root, side)
        if target.exists():
            if not target.is_file() or target.read_text(encoding="utf-8") != rendered:
                raise PlannerConfigSetupError(
                    f"Refusing to overwrite a conflicting generated planner config: {target}"
                )
    records = [materialize_one(root, side) for side in PLANNER_SIDES]
    return {
        "format": FORMAT_NAME,
        "status": "ready",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "robotwin_root": str(root),
        "official_transformation": (
            "replace ${ASSETS_PATH} and $ASSETS_PATH with the absolute "
            "RoboTwin repository root"
        ),
        "configs": records,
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
        "--output-json",
        type=Path,
        default=(
            repo_root
            / "artifacts"
            / "readiness"
            / "robotwin2_planner_config_setup.json"
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    output = args.output_json.expanduser().resolve()
    try:
        report = materialize_configs(args.robotwin_root)
        exit_code = 0
    except Exception as error:
        report = {
            "format": FORMAT_NAME,
            "status": "not_ready",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "robotwin_root": str(args.robotwin_root.expanduser().resolve()),
            "error": f"{type(error).__name__}: {error}",
        }
        exit_code = 2
    _write_json_atomic(output, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
