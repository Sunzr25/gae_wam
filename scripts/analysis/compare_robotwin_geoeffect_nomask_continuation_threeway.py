#!/usr/bin/env python3
"""Compare exact-seed ImageWAM, legacy GeoEffect, and mask-free GeoEffect."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Any


ARMS = ("imagewam", "geoeffect_legacy", "geoeffect_nomask")
PAIRS = {
    "current_nomask_minus_imagewam": ("geoeffect_nomask", "imagewam"),
    "current_nomask_minus_legacy": ("geoeffect_nomask", "geoeffect_legacy"),
    "legacy_minus_imagewam": ("geoeffect_legacy", "imagewam"),
}


def load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def episode_rows(summary: Path, task: str) -> dict[int, bool]:
    path = summary.parent / task / "episode_end_states.jsonl"
    rows: dict[int, bool] = {}
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        row = json.loads(raw)
        seed = int(row["seed"])
        if seed in rows:
            raise ValueError(f"Duplicate seed={seed}: {path}:{number}")
        rows[seed] = bool(row["success"])
    return rows


def mcnemar(wins: int, losses: int) -> float:
    count = wins + losses
    if count == 0:
        return 1.0
    tail = sum(math.comb(count, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2.0 * tail / (2**count))


def bootstrap(differences: dict[str, list[int]], replicates: int = 10_000) -> list[float]:
    rng = random.Random(42)
    tasks = list(differences)
    draws: list[float] = []
    for _ in range(replicates):
        sampled = [tasks[rng.randrange(len(tasks))] for _ in tasks]
        means = []
        for task in sampled:
            values = differences[task]
            resampled = [values[rng.randrange(len(values))] for _ in values]
            means.append(sum(resampled) / len(resampled))
        draws.append(sum(means) / len(means))
    draws.sort()
    return [draws[249], draws[9749]]


def pairwise(
    candidate: str,
    baseline: str,
    episodes: dict[str, dict[str, dict[int, bool]]],
) -> dict[str, Any]:
    differences: dict[str, list[int]] = {}
    per_task: dict[str, Any] = {}
    for task in episodes[baseline]:
        base = episodes[baseline][task]
        cand = episodes[candidate][task]
        if set(base) != set(cand):
            raise ValueError(f"Seed mismatch: {candidate}/{baseline}/{task}")
        seeds = sorted(base)
        values = [int(cand[seed]) - int(base[seed]) for seed in seeds]
        differences[task] = values
        per_task[task] = {
            "episodes": len(seeds),
            "baseline_success_rate": sum(base.values()) / len(seeds),
            "candidate_success_rate": sum(cand.values()) / len(seeds),
            "paired_delta": sum(values) / len(values),
            "candidate_wins": sum(value > 0 for value in values),
            "candidate_losses": sum(value < 0 for value in values),
            "ties": sum(value == 0 for value in values),
        }
    flat = [value for values in differences.values() for value in values]
    wins = sum(value > 0 for value in flat)
    losses = sum(value < 0 for value in flat)
    task_means = [sum(values) / len(values) for values in differences.values()]
    return {
        "candidate": candidate,
        "baseline": baseline,
        "episodes": len(flat),
        "paired_micro_delta": sum(flat) / len(flat),
        "paired_task_macro_delta": sum(task_means) / len(task_means),
        "task_cluster_bootstrap_95ci": bootstrap(differences),
        "candidate_wins": wins,
        "candidate_losses": losses,
        "ties": sum(value == 0 for value in flat),
        "exact_mcnemar_p": mcnemar(wins, losses),
        "per_task": per_task,
    }


def summarize_phase(paths: dict[str, Path], phase: str) -> dict[str, Any]:
    summaries = {arm: load(path) for arm, path in paths.items()}
    tasks = [str(row["task_name"]) for row in summaries["imagewam"]["per_task"]]
    if len(tasks) != 15 or len(set(tasks)) != 15:
        raise ValueError("Expected 15 unique tasks")
    contract_keys = (
        "eval_seed_manifest_sha256",
        "eval_num_episodes",
        "action_horizon",
        "replan_steps",
        "num_inference_steps",
        "robotwin_camera_layout",
    )
    reference_contract = summaries["imagewam"]["contract"]
    for arm, summary in summaries.items():
        if summary.get("phases") != [phase]:
            raise ValueError(f"Phase drift for {arm}: {summary.get('phases')}")
        if [str(row["task_name"]) for row in summary["per_task"]] != tasks:
            raise ValueError(f"Task order drift for {arm}")
        for key in contract_keys:
            if summary["contract"].get(key) != reference_contract.get(key):
                raise ValueError(f"Evaluation contract drift for {arm}: {key}")

    episodes = {
        arm: {task: episode_rows(paths[arm], task) for task in tasks} for arm in ARMS
    }
    for task in tasks:
        expected_seeds = set(episodes["imagewam"][task])
        if len(expected_seeds) != 20:
            raise ValueError(f"Expected 20 episodes for {task}")
        for arm in ARMS[1:]:
            if set(episodes[arm][task]) != expected_seeds:
                raise ValueError(f"Exact-seed replay drift for {arm}/{task}")

    raw: dict[str, Any] = {}
    for arm in ARMS:
        per_task = {
            task: sum(rows.values()) / len(rows)
            for task, rows in episodes[arm].items()
        }
        successes = sum(sum(rows.values()) for rows in episodes[arm].values())
        count = sum(len(rows) for rows in episodes[arm].values())
        raw[arm] = {
            "successes": successes,
            "episodes": count,
            "micro_success_rate": successes / count,
            "task_macro_success_rate": sum(per_task.values()) / len(per_task),
            "per_task": per_task,
            "checkpoint": summaries[arm]["contract"]["checkpoint"],
        }
    return {
        "raw": raw,
        "pairwise": {
            label: pairwise(candidate, baseline, episodes)
            for label, (candidate, baseline) in PAIRS.items()
        },
        "summaries": {arm: str(path.resolve()) for arm, path in paths.items()},
    }


def render(report: dict[str, Any]) -> str:
    lines = ["# RoboTwin GeoEffect continuation three-way comparison", ""]
    for phase, value in report["phases"].items():
        lines.extend(
            [
                f"## {phase.capitalize()}",
                "",
                "| Arm | Success | Rate |",
                "|---|---:|---:|",
            ]
        )
        for arm in ARMS:
            row = value["raw"][arm]
            lines.append(
                f"| {arm} | {row['successes']}/{row['episodes']} | "
                f"{100 * row['micro_success_rate']:.2f}% |"
            )
        lines.append("")
        for label, row in value["pairwise"].items():
            ci = row["task_cluster_bootstrap_95ci"]
            lines.append(
                f"- `{label}`: {100 * row['paired_micro_delta']:+.2f} pp; "
                f"wins/losses/ties={row['candidate_wins']}/{row['candidate_losses']}/"
                f"{row['ties']}; McNemar p={row['exact_mcnemar_p']:.4g}; "
                f"95% CI=[{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}] pp."
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for phase in ("clean", "random"):
        for arm in ARMS:
            parser.add_argument(f"--{arm.replace('_', '-')}-{phase}", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()

    phases: dict[str, Any] = {}
    for phase in ("clean", "random"):
        paths = {
            arm: getattr(args, f"{arm}_{phase}").resolve() for arm in ARMS
        }
        phases[phase] = summarize_phase(paths, phase)
    report = {
        "format": "robotwin_geoeffect_nomask_continuation_threeway_v1",
        "status": "COMPLETE",
        "arms": list(ARMS),
        "phases": phases,
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    args.output_md.resolve().write_text(render(report), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
