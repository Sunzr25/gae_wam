#!/usr/bin/env python3
"""Audit the protected base and explicit-XYZ component of a V5.5 proof."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from scripts.analysis.audit_target3d_v51_checkpoint import _load, _state_digest


def _finite_state(state: dict[str, torch.Tensor]) -> bool:
    return all(
        not value.is_floating_point()
        or bool(torch.isfinite(value.detach().float()).all())
        for value in state.values()
    )


def audit(base_path: Path, proof_path: Path) -> dict[str, Any]:
    base = _load(base_path)
    proof = _load(proof_path)
    checks: list[dict[str, Any]] = []
    for key in ("mot", "proprio_encoder"):
        base_state = base.get(key)
        proof_state = proof.get(key)
        if base_state is None and proof_state is None:
            checks.append({"name": key, "status": "not_present"})
            continue
        passed = isinstance(base_state, dict) and isinstance(proof_state, dict)
        base_digest = _state_digest(base_state) if passed else None
        proof_digest = _state_digest(proof_state) if passed else None
        passed = passed and base_digest == proof_digest
        checks.append(
            {
                "name": key,
                "status": "pass" if passed else "fail",
                "base_sha256": base_digest,
                "proof_sha256": proof_digest,
            }
        )

    geometry = proof.get("target_geometry_module")
    adapter = proof.get("target_action_xyz_adapter")
    checks.append(
        {
            "name": "target_geometry_module",
            "status": (
                "pass"
                if isinstance(geometry, dict) and bool(geometry)
                else "fail"
            ),
        }
    )
    checks.append(
        {
            "name": "target_action_xyz_adapter",
            "status": (
                "pass"
                if isinstance(adapter, dict)
                and bool(adapter)
                and _finite_state(adapter)
                else "fail"
            ),
        }
    )
    hidden_projection = (
        adapter.get("hidden_projection.weight")
        if isinstance(adapter, dict)
        else None
    )
    adapter_learned = (
        torch.is_tensor(hidden_projection)
        and bool(torch.isfinite(hidden_projection.float()).all())
        and float(hidden_projection.float().abs().max()) > 0.0
    )
    checks.append(
        {
            "name": "xyz_hidden_projection_updated",
            "status": "pass" if adapter_learned else "fail",
            "max_abs": (
                None
                if not torch.is_tensor(hidden_projection)
                else float(hidden_projection.float().abs().max())
            ),
        }
    )
    checks.append(
        {
            "name": "legacy_residual_absent",
            "status": (
                "pass"
                if "target_action_residual_expert" not in proof
                else "fail"
            ),
        }
    )
    config = proof.get("target_module_config")
    config_pass = (
        isinstance(config, dict)
        and config.get("target_action_interface")
        == "explicit_xyz_late_adapter_v1"
        and config.get("target_action_xyz_adapter_enabled") is True
        and config.get("target_action_xyz_use_target_tokens") is False
        and config.get("target_action_residual_enabled") is False
        and config.get("target_kv_enabled") is False
        and config.get("target_film_enabled") is False
    )
    checks.append(
        {
            "name": "embedded_xyz_behavior_contract",
            "status": "pass" if config_pass else "fail",
        }
    )
    failed = [
        item["name"] for item in checks if item["status"] == "fail"
    ]
    return {
        "schema_version": 1,
        "base_checkpoint": str(base_path.resolve()),
        "proof_checkpoint": str(proof_path.resolve()),
        "status": "PASS" if not failed else "FAIL",
        "failed_checks": failed,
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--proof", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit(args.base, args.proof)
    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
