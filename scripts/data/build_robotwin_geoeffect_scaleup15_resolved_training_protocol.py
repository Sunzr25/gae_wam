#!/usr/bin/env python3
"""Freeze the resolved 15-task training contract before any policy update."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bound(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def build(args: argparse.Namespace) -> dict[str, Any]:
    template = _load(args.template)
    sidecar_protocol = _load(args.sidecar_protocol)
    sidecar_audit = _load(args.sidecar_audit)
    budget = _load(args.fixed_epoch_budget)
    clean_manifest = _load(args.clean_seed_manifest)
    if template.get("format") != "robotwin_geoeffect_scaleup15_threeway_epoch5_v1":
        raise ValueError("Unexpected original training template")
    if sidecar_protocol.get("format") != "robotwin_geoeffect_scaleup_sidecars_resolved_v2":
        raise ValueError("Resolved sidecar protocol is invalid")
    if sidecar_audit.get("status") != "PASS" or sidecar_audit.get(
        "source_protocol_format"
    ) != sidecar_protocol["format"]:
        raise ValueError("Resolved sidecar audit is not PASS")
    for key in ("task_indices", "task_names"):
        if sidecar_audit.get(key) != sidecar_protocol["dataset"][key]:
            raise ValueError(f"Sidecar audit task mismatch at {key}")
    if budget.get("format") != "robotwin_fixed_epoch_budget_v1" or budget.get(
        "status"
    ) != "PASS":
        raise ValueError("Fixed-epoch budget is not PASS")
    expected_tasks = sidecar_protocol["dataset"]["task_names"]
    if (
        clean_manifest.get("format") != "robotwin_expert_eval_seed_manifest_v1"
        or clean_manifest.get("status") != "frozen"
        or clean_manifest.get("task_config") != "demo_clean"
        or clean_manifest.get("task_order") != expected_tasks
        or clean_manifest.get("selection_reads_policy_outputs") is not False
    ):
        raise ValueError("Resolved clean seed manifest is invalid")

    result = deepcopy(template)
    result["format"] = "robotwin_geoeffect_scaleup15_threeway_epoch5_resolved_v2"
    result["status"] = "preregistered_after_sidecar_and_clean_seed_freeze_before_training"
    result["created_utc"] = datetime.now(timezone.utc).isoformat().replace(
        "+00:00", "Z"
    )
    result["purpose"] = (
        "Run the fixed-five-epoch three-arm comparison on the fallback-resolved "
        "15-task panel, with every sidecar and clean seed frozen before training."
    )
    result["sidecar_protocol"] = str(args.sidecar_protocol.resolve())
    result["sidecar_protocol_sha256"] = _sha256(args.sidecar_protocol)
    result["resolution"] = {
        "policy_metrics_inspected": False,
        "primary_task": {"index": 11, "name": "lift_pot"},
        "fallback_task": {"index": 25, "name": "place_can_basket"},
        "resolved_sidecar_protocol": _bound(args.sidecar_protocol),
        "resolved_sidecar_audit": _bound(args.sidecar_audit),
        "fixed_epoch_budget": _bound(args.fixed_epoch_budget),
        "clean_seed_manifest": _bound(args.clean_seed_manifest),
    }

    source_dataset = sidecar_protocol["dataset"]
    result["dataset"].update(
        {
            "task_stride": source_dataset["task_stride"],
            "episodes_per_task": source_dataset["episodes_per_task"],
            "task_indices": source_dataset["task_indices"],
            "task_names": source_dataset["task_names"],
            "expected_episodes": source_dataset["expected_episodes"],
            "expected_train_windows": budget["budget"]["train_windows"],
        }
    )
    result["sidecars"].update(
        {
            "audit": str(args.sidecar_audit.resolve()),
            "mask_root": str(Path(sidecar_audit["mask_root"]).resolve()),
            "geometry_root": str(Path(sidecar_audit["geometry_root"]).resolve()),
        }
    )
    fixed = budget["budget"]
    result["training"].update(
        {
            "optimizer_steps_per_epoch": fixed["optimizer_steps_per_epoch"],
            "steps": fixed["total_optimizer_steps"],
            "checkpoint_steps": fixed["checkpoint_steps"],
            "primary_checkpoint_step": fixed["total_optimizer_steps"],
            "warmup_steps": fixed["warmup_steps"],
            "save_every": fixed["optimizer_steps_per_epoch"],
        }
    )
    result["evaluation"]["task_names"] = source_dataset["task_names"]
    result["evaluation"]["clean_seed_manifest"] = {
        "path": str(args.clean_seed_manifest.resolve()),
        "sha256": _sha256(args.clean_seed_manifest),
    }
    result["run_layout"].update(
        {
            "output_root": "/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_scaleup15_resolved_v2",
            "run_id": "robotwin-geoeffect-scaleup15-resolved-epoch5-seed42-r1",
            "checkpoint_tag": f"step_{fixed['total_optimizer_steps']:06d}",
        }
    )
    result["guardrails"].update(
        {
            "fallback_resolution_is_policy_independent": True,
            "resolved_sidecar_and_clean_seed_hashes_frozen_before_training": True,
            "old_primary_partial_sidecar_is_never_consumed": True,
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--sidecar-protocol", type=Path, required=True)
    parser.add_argument("--sidecar-audit", type=Path, required=True)
    parser.add_argument("--fixed-epoch-budget", type=Path, required=True)
    parser.add_argument("--clean-seed-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(f"[resolved-training-protocol] {args.output} sha256={_sha256(args.output)}")


if __name__ == "__main__":
    main()
