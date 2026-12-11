#!/usr/bin/env python3
"""Audit an exact-seed 15-task ImageWAM versus GeoEffect closed-loop run."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARMS = ("imagewam", "geoeffect_imagewam")
PROTOCOL_FORMAT = "robotwin_geoeffect_step2500_scaleup15_closed_loop_v1"


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve_bound_path(raw: str, *, base: Path = PROJECT_ROOT) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _mcnemar_exact(wins: int, losses: int) -> float:
    discordant = wins + losses
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2.0 * tail / (2**discordant))


def _task_cluster_bootstrap(
    differences: dict[str, list[int]], *, replicates: int = 10_000
) -> list[float]:
    tasks = list(differences)
    if not tasks:
        raise ValueError("Cannot bootstrap an empty task set")
    rng = random.Random(42)
    draws: list[float] = []
    for _ in range(replicates):
        sampled = [tasks[rng.randrange(len(tasks))] for _ in tasks]
        values: list[int] = []
        for task in sampled:
            task_values = differences[task]
            values.extend(
                task_values[rng.randrange(len(task_values))]
                for _ in task_values
            )
        draws.append(sum(values) / len(values))
    draws.sort()
    return [
        draws[int(0.025 * (replicates - 1))],
        draws[int(0.975 * (replicates - 1))],
    ]


def _validate_protocol(protocol_path: Path) -> dict[str, Any]:
    protocol = _load(protocol_path)
    if protocol.get("format") != PROTOCOL_FORMAT:
        raise ValueError(f"Unexpected protocol format: {protocol_path}")
    if protocol.get("status") != "preregistered_before_run":
        raise ValueError(f"Protocol was not preregistered: {protocol_path}")

    parent = _resolve_bound_path(protocol["parent_scaleup_protocol"])
    if not parent.is_file():
        raise FileNotFoundError(f"Parent scale-up protocol is missing: {parent}")
    if _sha256(parent) != protocol["parent_scaleup_protocol_sha256"]:
        raise ValueError("Parent scale-up protocol SHA-256 drift")
    parent_value = _load(parent)

    panel = protocol["task_panel"]
    tasks = list(panel["all_15"])
    trained = list(panel["trained_5"])
    zero_shot = list(panel["zero_shot_10"])
    if tasks != list(parent_value["development_15"]["task_names"]):
        raise ValueError("15-task panel differs from the preregistered scale-up panel")
    if len(tasks) != 15 or len(trained) != 5 or len(zero_shot) != 10:
        raise ValueError("Unexpected trained/zero-shot task partition sizes")
    if set(trained) & set(zero_shot) or set(trained) | set(zero_shot) != set(tasks):
        raise ValueError("Task partition is not disjoint and exhaustive")
    if trained != list(protocol["checkpoint_source"]["training_task_names"]):
        raise ValueError("Trained-task partition differs from checkpoint provenance")
    if protocol["seed_selection"].get("reads_policy_outputs") is not False:
        raise ValueError("Seed selection must be policy independent")
    if float(protocol["replay_contract"]["required_exact_seed_fraction"]) != 1.0:
        raise ValueError("This audit requires exact seed equality")
    return protocol


def _frozen_seed_contract(
    manifest_path: Path, *, tasks: list[str], episodes_per_task: int
) -> tuple[dict[str, list[int]], dict[str, str]]:
    manifest = _load(manifest_path)
    if manifest.get("format") != "robotwin_expert_eval_seed_manifest_v1":
        raise ValueError(f"Unexpected seed manifest: {manifest_path}")
    if manifest.get("status") != "frozen":
        raise ValueError(f"Seed manifest is not frozen: {manifest_path}")
    if manifest.get("selection_reads_policy_outputs") is not False:
        raise ValueError("Frozen seeds are not policy independent")
    if manifest.get("task_config") != "demo_clean":
        raise ValueError("Frozen seeds are not clean-task seeds")
    if int(manifest.get("episodes_per_task", -1)) != episodes_per_task:
        raise ValueError("Frozen-seed episode count drift")
    if list(manifest.get("task_order", [])) != tasks:
        raise ValueError("Frozen-seed task order drift")

    expected: dict[str, list[int]] = {}
    for task in tasks:
        entry = manifest.get("tasks", {}).get(task)
        if not isinstance(entry, dict) or not isinstance(entry.get("accepted"), list):
            raise ValueError(f"Seed manifest lacks accepted records for {task}")
        seeds = [int(record["seed"]) for record in entry["accepted"]]
        if len(seeds) != episodes_per_task or len(set(seeds)) != len(seeds):
            raise ValueError(f"Invalid frozen seeds for {task}")
        expected[task] = seeds
    resolved = manifest_path.resolve()
    return expected, {"path": str(resolved), "sha256": _sha256(resolved)}


def _episode_rows(summary_path: Path, task: str, expected: int) -> dict[int, bool]:
    path = summary_path.parent / task / "episode_end_states.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing episode receipt: {path}")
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


def _validate_summary(
    *,
    arm: str,
    summary_path: Path,
    protocol: dict[str, Any],
    tasks: list[str],
    seed_binding: dict[str, str],
) -> tuple[dict[str, Any], dict[str, float]]:
    report = _load(summary_path)
    evaluation = protocol["evaluation_contract"]
    if report.get("phases") != ["clean"]:
        raise ValueError(f"{arm} summary must contain only the clean phase")
    contract = report.get("contract", {})
    checkpoint = protocol["checkpoint_source"]["arms"][arm]
    expected_contract = {
        "checkpoint": str(_resolve_bound_path(checkpoint["path"])),
        "seed": int(evaluation["model_seed"]),
        "eval_num_episodes": int(evaluation["episodes_per_task"]),
        "instruction_type": "unseen",
        "action_horizon": int(evaluation["action_horizon"]),
        "replan_steps": int(evaluation["replan_steps"]),
        "num_inference_steps": int(evaluation["num_inference_steps"]),
        "robotwin_camera_layout": str(evaluation["camera_layout"]),
        "eval_seed_manifest": seed_binding["path"],
        "eval_seed_manifest_sha256": seed_binding["sha256"],
        "task_configs": {"clean": "demo_clean"},
    }
    normalized = dict(contract)
    if "checkpoint" in normalized:
        normalized["checkpoint"] = str(Path(normalized["checkpoint"]).resolve())
    if "eval_seed_manifest" in normalized:
        normalized["eval_seed_manifest"] = str(
            Path(normalized["eval_seed_manifest"]).resolve()
        )
    if normalized != expected_contract:
        raise ValueError(f"Closed-loop contract drift for {arm}: {normalized}")

    per_task_rows = report.get("per_task", [])
    observed_tasks = [str(row["task_name"]) for row in per_task_rows]
    if observed_tasks != tasks:
        raise ValueError(f"Task order drift for {arm}: {observed_tasks}")
    rates = {str(row["task_name"]): float(row["clean_success_rate"]) for row in per_task_rows}
    return report, rates


def _group_summary(
    tasks: list[str],
    per_task: dict[str, dict[str, Any]],
    differences: dict[str, list[int]],
) -> dict[str, Any]:
    image_successes = sum(per_task[task]["imagewam_successes"] for task in tasks)
    geoeffect_successes = sum(
        per_task[task]["geoeffect_successes"] for task in tasks
    )
    episodes = sum(per_task[task]["matched_count"] for task in tasks)
    wins = sum(per_task[task]["geoeffect_wins"] for task in tasks)
    losses = sum(per_task[task]["geoeffect_losses"] for task in tasks)
    ties = sum(per_task[task]["ties"] for task in tasks)
    image_macro = sum(per_task[task]["imagewam_success_rate"] for task in tasks) / len(tasks)
    geoeffect_macro = sum(
        per_task[task]["geoeffect_success_rate"] for task in tasks
    ) / len(tasks)
    return {
        "task_count": len(tasks),
        "episode_count_per_arm": episodes,
        "imagewam_successes": image_successes,
        "geoeffect_successes": geoeffect_successes,
        "imagewam_micro_success_rate": image_successes / episodes,
        "geoeffect_micro_success_rate": geoeffect_successes / episodes,
        "paired_micro_success_delta": (geoeffect_successes - image_successes) / episodes,
        "imagewam_task_macro_success_rate": image_macro,
        "geoeffect_task_macro_success_rate": geoeffect_macro,
        "paired_task_macro_success_delta": geoeffect_macro - image_macro,
        "geoeffect_wins": wins,
        "geoeffect_losses": losses,
        "ties": ties,
        "exact_mcnemar_p": _mcnemar_exact(wins, losses),
        "task_cluster_bootstrap_95ci": _task_cluster_bootstrap(
            {task: differences[task] for task in tasks}
        ),
    }


def compare(
    *,
    protocol_path: Path,
    seed_manifest_path: Path,
    summary_paths: dict[str, Path],
) -> dict[str, Any]:
    protocol = _validate_protocol(protocol_path)
    tasks = list(protocol["task_panel"]["all_15"])
    trained = list(protocol["task_panel"]["trained_5"])
    zero_shot = list(protocol["task_panel"]["zero_shot_10"])
    episodes_per_task = int(protocol["evaluation_contract"]["episodes_per_task"])
    frozen_seeds, seed_binding = _frozen_seed_contract(
        seed_manifest_path, tasks=tasks, episodes_per_task=episodes_per_task
    )

    summaries: dict[str, dict[str, Any]] = {}
    summary_rates: dict[str, dict[str, float]] = {}
    episodes: dict[str, dict[str, dict[int, bool]]] = {}
    for arm in ARMS:
        summaries[arm], summary_rates[arm] = _validate_summary(
            arm=arm,
            summary_path=summary_paths[arm],
            protocol=protocol,
            tasks=tasks,
            seed_binding=seed_binding,
        )
        episodes[arm] = {
            task: _episode_rows(summary_paths[arm], task, episodes_per_task)
            for task in tasks
        }

    per_task: dict[str, dict[str, Any]] = {}
    differences: dict[str, list[int]] = {}
    for task in tasks:
        expected = frozen_seeds[task]
        expected_set = set(expected)
        baseline = episodes["imagewam"][task]
        candidate = episodes["geoeffect_imagewam"][task]
        if set(baseline) != expected_set:
            raise ValueError(f"ImageWAM did not replay exact frozen seeds for {task}")
        if set(candidate) != expected_set:
            raise ValueError(f"GeoEffect did not replay exact frozen seeds for {task}")
        image_successes = sum(int(baseline[seed]) for seed in expected)
        geoeffect_successes = sum(int(candidate[seed]) for seed in expected)
        image_rate = image_successes / episodes_per_task
        geoeffect_rate = geoeffect_successes / episodes_per_task
        if not math.isclose(summary_rates["imagewam"][task], image_rate, abs_tol=1e-12):
            raise ValueError(f"ImageWAM summary/episode disagreement for {task}")
        if not math.isclose(
            summary_rates["geoeffect_imagewam"][task], geoeffect_rate, abs_tol=1e-12
        ):
            raise ValueError(f"GeoEffect summary/episode disagreement for {task}")
        delta = [int(candidate[seed]) - int(baseline[seed]) for seed in expected]
        differences[task] = delta
        per_task[task] = {
            "partition": "trained_5" if task in trained else "zero_shot_10",
            "matched_seeds": expected,
            "matched_count": len(expected),
            "matched_fraction": 1.0,
            "imagewam_successes": image_successes,
            "geoeffect_successes": geoeffect_successes,
            "imagewam_success_rate": image_rate,
            "geoeffect_success_rate": geoeffect_rate,
            "paired_success_delta": geoeffect_rate - image_rate,
            "geoeffect_wins": sum(value > 0 for value in delta),
            "geoeffect_losses": sum(value < 0 for value in delta),
            "ties": sum(value == 0 for value in delta),
        }

    return {
        "format": "robotwin_geoeffect_scaleup15_step2500_closed_loop_comparison_v1",
        "status": "COMPLETE",
        "screening_only": True,
        "checkpoint_step": int(protocol["checkpoint_source"]["optimizer_step"]),
        "protocol": {
            "path": str(protocol_path.resolve()),
            "sha256": _sha256(protocol_path),
        },
        "frozen_seed_manifest": seed_binding,
        "primary_statistic": "paired_task_macro_success_delta",
        "all_15": _group_summary(tasks, per_task, differences),
        "trained_5": _group_summary(trained, per_task, differences),
        "zero_shot_10": _group_summary(zero_shot, per_task, differences),
        "per_task": per_task,
        "summaries": {
            arm: str(summary_paths[arm].resolve()) for arm in ARMS
        },
        "interpretation_guard": (
            "The trained-5 block is an in-distribution replication. The zero-shot-10 "
            "block is a frozen-checkpoint generalization diagnostic, not the final fair "
            "15-task scale-up comparison."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--seed-manifest", type=Path, required=True)
    parser.add_argument("--imagewam-summary", type=Path, required=True)
    parser.add_argument("--geoeffect-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(
        protocol_path=args.protocol.resolve(),
        seed_manifest_path=args.seed_manifest.resolve(),
        summary_paths={
            "imagewam": args.imagewam_summary.resolve(),
            "geoeffect_imagewam": args.geoeffect_summary.resolve(),
        },
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(args.output)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
