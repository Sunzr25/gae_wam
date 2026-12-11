#!/usr/bin/env python3
"""Verify that a frozen-base V5.1 proof preserved ImageWAM weights exactly."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch


def _load(path: Path) -> dict[str, Any]:
    try:
        value = torch.load(path, map_location="cpu", mmap=True)
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if not isinstance(value, dict):
        raise ValueError(f"Invalid checkpoint payload at {path}: {type(value)}")
    return value


def _state_digest(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def audit(base_path: Path, proof_path: Path) -> dict[str, Any]:
    base = _load(base_path)
    proof = _load(proof_path)
    checks = []
    for key in ("mot", "proprio_encoder"):
        base_state = base.get(key)
        proof_state = proof.get(key)
        if base_state is None and proof_state is None:
            checks.append({"name": key, "status": "not_present"})
            continue
        if not isinstance(base_state, dict) or not isinstance(proof_state, dict):
            checks.append({"name": key, "status": "fail", "reason": "missing state"})
            continue
        base_digest = _state_digest(base_state)
        proof_digest = _state_digest(proof_state)
        checks.append(
            {
                "name": key,
                "status": "pass" if base_digest == proof_digest else "fail",
                "base_sha256": base_digest,
                "proof_sha256": proof_digest,
            }
        )
    for key in (
        "target_geometry_module",
        "joint_target3d_stream",
        "target_action_residual_expert",
    ):
        checks.append(
            {
                "name": key,
                "status": "pass" if isinstance(proof.get(key), dict) else "fail",
                "present": isinstance(proof.get(key), dict),
            }
        )
    failed = [item["name"] for item in checks if item["status"] == "fail"]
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
