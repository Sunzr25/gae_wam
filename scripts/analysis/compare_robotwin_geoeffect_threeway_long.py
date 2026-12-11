#!/usr/bin/env python3
"""Compare the preregistered long-run ImageWAM/Mask/GeoEffect arms."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any


ARM_NAMES = ("imagewam", "mask_imagewam", "geoeffect_imagewam")


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_endpoint(path: Path) -> dict[str, Any]:
    report = _load_json(path)
    if report.get("selection_strategy") != "geometry_eligible_mask_visual_hull":
        raise ValueError(f"Unexpected endpoint selection strategy: {path}")
    if report.get("mask_provider") != "none":
        raise ValueError(f"Primary endpoint report must use mask_provider=none: {path}")
    if int(report.get("num_samples", 0)) < 128:
        raise ValueError(f"Long endpoint report contains fewer than 128 samples: {path}")
    indices = report.get("heldout_indices")
    metrics = report.get("metrics")
    if not isinstance(indices, list) or not isinstance(metrics, dict):
        raise ValueError(f"Malformed endpoint report: {path}")
    return report


def _endpoint_comparison(paths: dict[str, Path]) -> dict[str, Any]:
    reports = {name: _load_endpoint(path) for name, path in paths.items()}
    reference = reports["imagewam"]
    for name, report in reports.items():
        for key in (
            "heldout_indices",
            "selection_seed",
            "selection_strategy",
            "num_samples",
            "num_inference_steps",
            "calibrated_geometry",
        ):
            if report.get(key) != reference.get(key):
                raise ValueError(
                    f"Endpoint contract differs for {name} at {key}: "
                    f"{report.get(key)!r} != {reference.get(key)!r}"
                )

    metric_names = sorted(
        set.intersection(
            *(set(report["metrics"].keys()) for report in reports.values())
        )
    )
    numeric_names = [
        key
        for key in metric_names
        if all(
            isinstance(reports[name]["metrics"].get(key), (int, float))
            and not isinstance(reports[name]["metrics"].get(key), bool)
            for name in ARM_NAMES
        )
    ]
    values = {
        name: {key: float(reports[name]["metrics"][key]) for key in numeric_names}
        for name in ARM_NAMES
    }

    def delta(candidate: str, baseline: str) -> dict[str, float]:
        return {
            key: values[candidate][key] - values[baseline][key]
            for key in numeric_names
        }

    return {
        "contract": {
            "num_samples": int(reference["num_samples"]),
            "heldout_indices": [int(value) for value in reference["heldout_indices"]],
            "selection_seed": int(reference["selection_seed"]),
            "selection_strategy": reference["selection_strategy"],
            "num_inference_steps": int(reference["num_inference_steps"]),
            "mask_provider": "none",
        },
        "reports": {name: str(path.resolve()) for name, path in paths.items()},
        "metrics": values,
        "deltas": {
            "mask_minus_imagewam": delta("mask_imagewam", "imagewam"),
            "geoeffect_minus_mask": delta("geoeffect_imagewam", "mask_imagewam"),
        },
    }


def _summary_contract(report: dict[str, Any], *, path: Path) -> dict[str, Any]:
    if report.get("phases") != ["clean"]:
        raise ValueError(f"Long closed-loop report must contain clean only: {path}")
    contract = dict(report.get("contract", {}))
    contract.pop("checkpoint", None)
    expected = {
        "seed": 42,
        "eval_num_episodes": 20,
        "instruction_type": "unseen",
        "action_horizon": 16,
        "replan_steps": 16,
        "num_inference_steps": 10,
        "robotwin_camera_layout": "compact_288x256",
        "task_configs": {"clean": "demo_clean"},
    }
    if contract != expected:
        raise ValueError(
            f"Closed-loop contract differs from preregistration: {path}\n"
            f"expected={expected}\nactual={contract}"
        )
    return contract


def _task_order(report: dict[str, Any], *, path: Path) -> list[str]:
    rows = report.get("per_task")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Closed-loop summary has no task rows: {path}")
    tasks = [str(row.get("task_name", "")) for row in rows]
    if any(not task for task in tasks) or len(set(tasks)) != len(tasks):
        raise ValueError(f"Invalid task rows: {path}")
    return tasks


def _load_episode_rows(summary_path: Path, task: str) -> dict[int, bool]:
    path = summary_path.parent / task / "episode_end_states.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    output: dict[int, bool] = {}
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        row = json.loads(raw)
        seed = int(row["seed"])
        if seed in output:
            raise ValueError(f"Duplicate seed={seed} in {path}:{line_number}")
        output[seed] = bool(row["success"])
    if len(output) != 20:
        raise ValueError(f"Expected 20 scored episodes in {path}, found {len(output)}")
    return output


def _exact_mcnemar_p(wins: int, losses: int) -> float:
    discordant = wins + losses
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(0, min(wins, losses) + 1))
    return min(1.0, 2.0 * tail / (2**discordant))


def _paired_bootstrap_ci(
    task_differences: dict[str, list[int]],
    *,
    seed: int = 42,
    replicates: int = 10000,
) -> list[float]:
    rng = random.Random(seed)
    tasks = list(task_differences)
    draws: list[float] = []
    for _ in range(replicates):
        sampled_tasks = [tasks[rng.randrange(len(tasks))] for _ in tasks]
        values: list[int] = []
        for task in sampled_tasks:
            rows = task_differences[task]
            values.extend(rows[rng.randrange(len(rows))] for _ in rows)
        draws.append(sum(values) / len(values))
    draws.sort()
    lower = draws[int(0.025 * (replicates - 1))]
    upper = draws[int(0.975 * (replicates - 1))]
    return [float(lower), float(upper)]


def _pairwise_rollout(
    *,
    candidate: str,
    baseline: str,
    episodes: dict[str, dict[str, dict[int, bool]]],
    minimum_matched_fraction: float,
) -> dict[str, Any]:
    per_task: dict[str, Any] = {}
    differences: dict[str, list[int]] = {}
    total_wins = total_losses = total_ties = total_matched = 0
    for task in episodes[baseline]:
        baseline_rows = episodes[baseline][task]
        candidate_rows = episodes[candidate][task]
        matched = sorted(set(baseline_rows) & set(candidate_rows))
        denominator = max(len(baseline_rows), len(candidate_rows))
        matched_fraction = len(matched) / denominator
        if matched_fraction < minimum_matched_fraction:
            raise ValueError(
                f"Matched seed fraction is below {minimum_matched_fraction:.2f} "
                f"for {candidate} vs {baseline}, task={task}: "
                f"{len(matched)}/{denominator}"
            )
        task_diffs = [
            int(candidate_rows[seed]) - int(baseline_rows[seed]) for seed in matched
        ]
        differences[task] = task_diffs
        wins = sum(value > 0 for value in task_diffs)
        losses = sum(value < 0 for value in task_diffs)
        ties = sum(value == 0 for value in task_diffs)
        total_wins += wins
        total_losses += losses
        total_ties += ties
        total_matched += len(matched)
        per_task[task] = {
            "matched_seeds": matched,
            "matched_count": len(matched),
            "matched_fraction": matched_fraction,
            "baseline_success_rate": sum(baseline_rows[seed] for seed in matched)
            / len(matched),
            "candidate_success_rate": sum(candidate_rows[seed] for seed in matched)
            / len(matched),
            "paired_success_delta": sum(task_diffs) / len(task_diffs),
            "candidate_wins": wins,
            "candidate_losses": losses,
            "ties": ties,
            "baseline_only_seeds": sorted(set(baseline_rows) - set(candidate_rows)),
            "candidate_only_seeds": sorted(set(candidate_rows) - set(baseline_rows)),
        }
    flattened = [value for rows in differences.values() for value in rows]
    return {
        "candidate": candidate,
        "baseline": baseline,
        "matched_count": total_matched,
        "paired_success_delta": sum(flattened) / len(flattened),
        "task_stratified_bootstrap_95ci": _paired_bootstrap_ci(differences),
        "candidate_wins": total_wins,
        "candidate_losses": total_losses,
        "ties": total_ties,
        "exact_mcnemar_p": _exact_mcnemar_p(total_wins, total_losses),
        "per_task": per_task,
    }


def _closed_loop_comparison(
    paths: dict[str, Path], *, minimum_matched_fraction: float
) -> dict[str, Any]:
    reports = {name: _load_json(path) for name, path in paths.items()}
    contracts = {
        name: _summary_contract(report, path=paths[name])
        for name, report in reports.items()
    }
    reference_contract = contracts["imagewam"]
    if any(contract != reference_contract for contract in contracts.values()):
        raise ValueError("Closed-loop contracts are not identical across arms.")
    task_orders = {
        name: _task_order(report, path=paths[name]) for name, report in reports.items()
    }
    tasks = task_orders["imagewam"]
    if any(order != tasks for order in task_orders.values()):
        raise ValueError(f"Closed-loop task order differs: {task_orders}")

    episodes = {
        name: {task: _load_episode_rows(paths[name], task) for task in tasks}
        for name in ARM_NAMES
    }
    raw_rates = {
        name: {
            task: sum(episodes[name][task].values()) / len(episodes[name][task])
            for task in tasks
        }
        for name in ARM_NAMES
    }
    return {
        "contract": reference_contract,
        "summaries": {name: str(path.resolve()) for name, path in paths.items()},
        "raw_success_rates": raw_rates,
        "primary_geoeffect_minus_mask": _pairwise_rollout(
            candidate="geoeffect_imagewam",
            baseline="mask_imagewam",
            episodes=episodes,
            minimum_matched_fraction=minimum_matched_fraction,
        ),
        "secondary_mask_minus_imagewam": _pairwise_rollout(
            candidate="mask_imagewam",
            baseline="imagewam",
            episodes=episodes,
            minimum_matched_fraction=minimum_matched_fraction,
        ),
    }


def compare(
    *,
    protocol_path: Path,
    endpoint_paths: dict[str, Path],
    summary_paths: dict[str, Path],
) -> dict[str, Any]:
    protocol = _load_json(protocol_path)
    if protocol.get("format") not in {
        "robotwin_geoeffect_threeway_long_v1",
        "robotwin_geoeffect_threeway_checkpoint_gate_v1",
    }:
        raise ValueError(f"Unexpected protocol: {protocol_path}")
    minimum = float(
        protocol["closed_loop_evaluation"]["minimum_matched_fraction_per_task"]
    )
    return {
        "format": "robotwin_geoeffect_threeway_long_comparison_v1",
        "status": "COMPLETE",
        "protocol": str(protocol_path.resolve()),
        "protocol_sha256": _sha256(protocol_path),
        "primary_comparison": "geoeffect_imagewam_minus_mask_imagewam",
        "secondary_comparison": "mask_imagewam_minus_imagewam",
        "endpoint": _endpoint_comparison(endpoint_paths),
        "closed_loop": _closed_loop_comparison(
            summary_paths, minimum_matched_fraction=minimum
        ),
        "interpretation_guard": (
            "Raw rates include every scored episode. Primary statistical deltas use "
            "only exact per-task seed intersections and report unmatched seeds."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--imagewam-endpoint", type=Path, required=True)
    parser.add_argument("--mask-endpoint", type=Path, required=True)
    parser.add_argument("--geoeffect-endpoint", type=Path, required=True)
    parser.add_argument("--imagewam-summary", type=Path, required=True)
    parser.add_argument("--mask-summary", type=Path, required=True)
    parser.add_argument("--geoeffect-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = compare(
        protocol_path=args.protocol,
        endpoint_paths={
            "imagewam": args.imagewam_endpoint,
            "mask_imagewam": args.mask_endpoint,
            "geoeffect_imagewam": args.geoeffect_endpoint,
        },
        summary_paths={
            "imagewam": args.imagewam_summary,
            "mask_imagewam": args.mask_summary,
            "geoeffect_imagewam": args.geoeffect_summary,
        },
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
