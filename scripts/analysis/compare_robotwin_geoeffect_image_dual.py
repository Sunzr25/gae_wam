#!/usr/bin/env python3
"""Paired ImageWAM vs GeoEffect checkpoint-gate comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any


ARMS = ("imagewam", "geoeffect_imagewam")


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _endpoint(paths: dict[str, Path]) -> dict[str, Any]:
    reports = {name: _load(path) for name, path in paths.items()}
    reference = reports["imagewam"]
    for name, report in reports.items():
        if report.get("selection_strategy") != "geometry_eligible_mask_visual_hull":
            raise ValueError(f"Unexpected endpoint selection strategy: {paths[name]}")
        if report.get("mask_provider") != "none":
            raise ValueError(f"Primary endpoint must be mask-free: {paths[name]}")
        if int(report.get("num_samples", 0)) < 128:
            raise ValueError(f"Endpoint report has fewer than 128 samples: {paths[name]}")
        for key in (
            "heldout_indices",
            "selection_seed",
            "selection_strategy",
            "num_samples",
            "num_inference_steps",
            "calibrated_geometry",
        ):
            if report.get(key) != reference.get(key):
                raise ValueError(f"Endpoint contract drift for {name}: {key}")
    common = set.intersection(
        *(set(report.get("metrics", {})) for report in reports.values())
    )
    numeric = sorted(
        key
        for key in common
        if all(
            isinstance(reports[name]["metrics"].get(key), (int, float))
            and not isinstance(reports[name]["metrics"].get(key), bool)
            for name in ARMS
        )
    )
    values = {
        name: {key: float(reports[name]["metrics"][key]) for key in numeric}
        for name in ARMS
    }
    return {
        "contract": {
            key: reference[key]
            for key in (
                "num_samples",
                "heldout_indices",
                "selection_seed",
                "selection_strategy",
                "num_inference_steps",
                "calibrated_geometry",
            )
        },
        "metrics": values,
        "geoeffect_minus_imagewam": {
            key: values["geoeffect_imagewam"][key] - values["imagewam"][key]
            for key in numeric
        },
        "reports": {name: str(path.resolve()) for name, path in paths.items()},
    }


def _episode_rows(summary: Path, task: str, expected: int) -> dict[int, bool]:
    path = summary.parent / task / "episode_end_states.jsonl"
    rows: dict[int, bool] = {}
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        row = json.loads(raw)
        seed = int(row["seed"])
        if seed in rows:
            raise ValueError(f"Duplicate seed={seed} in {path}:{line_number}")
        rows[seed] = bool(row["success"])
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} episodes in {path}, found {len(rows)}")
    return rows


def _mcnemar(wins: int, losses: int) -> float:
    count = wins + losses
    if count == 0:
        return 1.0
    tail = sum(math.comb(count, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2.0 * tail / (2**count))


def _bootstrap(differences: dict[str, list[int]], replicates: int = 10000) -> list[float]:
    rng = random.Random(42)
    tasks = list(differences)
    draws: list[float] = []
    for _ in range(replicates):
        sampled_tasks = [tasks[rng.randrange(len(tasks))] for _ in tasks]
        values: list[int] = []
        for task in sampled_tasks:
            rows = differences[task]
            values.extend(rows[rng.randrange(len(rows))] for _ in rows)
        draws.append(sum(values) / len(values))
    draws.sort()
    return [draws[int(0.025 * (replicates - 1))], draws[int(0.975 * (replicates - 1))]]


def _frozen_seed_contract(
    path: Path,
    *,
    tasks: list[str],
    episodes_per_task: int,
) -> tuple[dict[str, list[int]], dict[str, str]]:
    manifest = _load(path)
    if manifest.get("format") != "robotwin_expert_eval_seed_manifest_v1":
        raise ValueError(f"Unexpected frozen seed manifest: {path}")
    if manifest.get("status") != "frozen":
        raise ValueError(f"Seed manifest is not frozen: {path}")
    if manifest.get("task_config") != "demo_clean":
        raise ValueError(f"Seed manifest is not clean-only: {path}")
    if int(manifest.get("episodes_per_task", -1)) != episodes_per_task:
        raise ValueError(f"Seed-manifest episode-count drift: {path}")
    if list(manifest.get("task_order", [])) != tasks:
        raise ValueError(f"Seed-manifest task-order drift: {path}")
    manifest_tasks = manifest.get("tasks")
    if not isinstance(manifest_tasks, dict):
        raise ValueError(f"Seed manifest has no task mapping: {path}")
    expected: dict[str, list[int]] = {}
    for task in tasks:
        entry = manifest_tasks.get(task)
        if not isinstance(entry, dict) or not isinstance(entry.get("accepted"), list):
            raise ValueError(f"Seed manifest lacks accepted records for {task}")
        seeds = [int(record["seed"]) for record in entry["accepted"]]
        if len(seeds) != episodes_per_task or len(set(seeds)) != len(seeds):
            raise ValueError(f"Invalid frozen seeds for {task}: {seeds}")
        expected[task] = seeds
    resolved = path.resolve()
    return expected, {"path": str(resolved), "sha256": _sha256(resolved)}


def _closed_loop(
    paths: dict[str, Path],
    protocol: dict[str, Any],
    seed_manifest_path: Path | None = None,
) -> dict[str, Any]:
    reports = {name: _load(path) for name, path in paths.items()}
    evaluation = protocol["closed_loop_evaluation"]
    episodes_per_task = int(evaluation["episodes_per_task"])
    expected_contract = {
        "seed": int(evaluation["seed"]),
        "eval_num_episodes": episodes_per_task,
        "instruction_type": "unseen",
        "action_horizon": int(evaluation["action_horizon"]),
        "replan_steps": int(evaluation["replan_steps"]),
        "num_inference_steps": int(evaluation["num_inference_steps"]),
        "robotwin_camera_layout": evaluation["camera_layout"],
        "task_configs": {"clean": "demo_clean"},
    }
    task_orders: dict[str, list[str]] = {}
    summary_manifest_contracts: dict[str, tuple[Any, Any]] = {}
    for name, report in reports.items():
        if report.get("phases") != ["clean"]:
            raise ValueError(f"{name} must contain clean phase only")
        contract = dict(report.get("contract", {}))
        contract.pop("checkpoint", None)
        summary_manifest_contracts[name] = (
            contract.pop("eval_seed_manifest", None),
            contract.pop("eval_seed_manifest_sha256", None),
        )
        if contract != expected_contract:
            raise ValueError(f"Closed-loop contract drift for {name}: {contract}")
        task_orders[name] = [str(row["task_name"]) for row in report["per_task"]]
    if task_orders["imagewam"] != task_orders["geoeffect_imagewam"]:
        raise ValueError(f"Task order differs: {task_orders}")
    tasks = task_orders["imagewam"]
    frozen_seeds: dict[str, list[int]] | None = None
    frozen_metadata: dict[str, str] | None = None
    if seed_manifest_path is not None:
        frozen_seeds, frozen_metadata = _frozen_seed_contract(
            seed_manifest_path,
            tasks=tasks,
            episodes_per_task=episodes_per_task,
        )
        for name, (summary_path, summary_sha256) in summary_manifest_contracts.items():
            if summary_path is None or Path(str(summary_path)).resolve() != seed_manifest_path.resolve():
                raise ValueError(f"{name} summary does not bind the frozen seed manifest")
            if summary_sha256 != frozen_metadata["sha256"]:
                raise ValueError(f"{name} summary seed-manifest SHA-256 mismatch")
    elif any(
        path is not None or digest is not None
        for path, digest in summary_manifest_contracts.values()
    ):
        raise ValueError("Summaries bind a seed manifest but comparator received none")
    episodes = {
        name: {
            task: _episode_rows(paths[name], task, episodes_per_task)
            for task in tasks
        }
        for name in ARMS
    }
    minimum = float(evaluation["minimum_matched_fraction_per_task"])
    differences: dict[str, list[int]] = {}
    per_task: dict[str, Any] = {}
    total_wins = total_losses = total_ties = 0
    for task in tasks:
        baseline = episodes["imagewam"][task]
        candidate = episodes["geoeffect_imagewam"][task]
        if frozen_seeds is not None:
            expected_seed_list = frozen_seeds[task]
            expected_seed_set = set(expected_seed_list)
            if set(baseline) != expected_seed_set:
                raise ValueError(f"ImageWAM did not replay exact frozen seeds for {task}")
            if set(candidate) != expected_seed_set:
                raise ValueError(f"GeoEffect did not replay exact frozen seeds for {task}")
            matched = list(expected_seed_list)
        else:
            matched = sorted(set(baseline) & set(candidate))
        denominator = max(len(baseline), len(candidate))
        fraction = len(matched) / denominator
        if fraction < minimum:
            raise ValueError(f"Matched seed fraction too low for {task}: {fraction}")
        delta = [int(candidate[seed]) - int(baseline[seed]) for seed in matched]
        differences[task] = delta
        wins = sum(value > 0 for value in delta)
        losses = sum(value < 0 for value in delta)
        ties = sum(value == 0 for value in delta)
        total_wins += wins
        total_losses += losses
        total_ties += ties
        per_task[task] = {
            "matched_seeds": matched,
            "matched_count": len(matched),
            "matched_fraction": fraction,
            "imagewam_success_rate": sum(baseline[s] for s in matched) / len(matched),
            "geoeffect_success_rate": sum(candidate[s] for s in matched) / len(matched),
            "paired_success_delta": sum(delta) / len(delta),
            "geoeffect_wins": wins,
            "geoeffect_losses": losses,
            "ties": ties,
            "imagewam_only_seeds": sorted(set(baseline) - set(candidate)),
            "geoeffect_only_seeds": sorted(set(candidate) - set(baseline)),
        }
    flattened = [value for rows in differences.values() for value in rows]
    return {
        "contract": expected_contract,
        "frozen_seed_manifest": frozen_metadata,
        "matched_count": len(flattened),
        "paired_success_delta": sum(flattened) / len(flattened),
        "task_stratified_bootstrap_95ci": _bootstrap(differences),
        "geoeffect_wins": total_wins,
        "geoeffect_losses": total_losses,
        "ties": total_ties,
        "exact_mcnemar_p": _mcnemar(total_wins, total_losses),
        "per_task": per_task,
        "summaries": {name: str(path.resolve()) for name, path in paths.items()},
    }


def compare(
    protocol_path: Path,
    endpoint_paths: dict[str, Path],
    summary_paths: dict[str, Path],
    seed_manifest_path: Path | None = None,
    repair_protocol_path: Path | None = None,
) -> dict[str, Any]:
    protocol = _load(protocol_path)
    if protocol.get("format") != "robotwin_geoeffect_threeway_checkpoint_gate_v1":
        raise ValueError(f"Unexpected protocol: {protocol_path}")
    repair_protocol = None
    if repair_protocol_path is not None:
        repair = _load(repair_protocol_path)
        if repair.get("format") != "robotwin_geoeffect_checkpoint2500_paired_seed_repair_v1":
            raise ValueError(f"Unexpected repair protocol: {repair_protocol_path}")
        if repair.get("parent_protocol_sha256") != _sha256(protocol_path):
            raise ValueError("Repair protocol does not bind the parent protocol SHA-256")
        repair_protocol = {
            "path": str(repair_protocol_path.resolve()),
            "sha256": _sha256(repair_protocol_path),
        }
    return {
        "format": "robotwin_geoeffect_image_dual_checkpoint_comparison_v1",
        "status": "COMPLETE",
        "screening_only": True,
        "checkpoint_step": int(protocol["training"]["stop_after_steps"]),
        "scheduler_max_steps": int(protocol["training"]["steps"]),
        "protocol": str(protocol_path.resolve()),
        "protocol_sha256": _sha256(protocol_path),
        "repair_protocol": repair_protocol,
        "primary_comparison": "geoeffect_imagewam_minus_imagewam",
        "endpoint": _endpoint(endpoint_paths),
        "closed_loop": _closed_loop(
            summary_paths, protocol, seed_manifest_path=seed_manifest_path
        ),
        "interpretation_guard": "This is a preregistered step-2500 directional gate, not the final 30000-step result.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--imagewam-endpoint", type=Path, required=True)
    parser.add_argument("--geoeffect-endpoint", type=Path, required=True)
    parser.add_argument("--imagewam-summary", type=Path, required=True)
    parser.add_argument("--geoeffect-summary", type=Path, required=True)
    parser.add_argument("--seed-manifest", type=Path)
    parser.add_argument("--repair-protocol", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(
        args.protocol,
        {"imagewam": args.imagewam_endpoint, "geoeffect_imagewam": args.geoeffect_endpoint},
        {"imagewam": args.imagewam_summary, "geoeffect_imagewam": args.geoeffect_summary},
        seed_manifest_path=args.seed_manifest,
        repair_protocol_path=args.repair_protocol,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
