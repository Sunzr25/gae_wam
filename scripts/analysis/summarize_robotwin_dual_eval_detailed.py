#!/usr/bin/env python3
"""Create a detailed paired ImageWAM versus GeoEffect evaluation report."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any


ARMS = ("imagewam", "geoeffect_imagewam")


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def episode_rows(summary_path: Path, task: str) -> dict[int, dict[str, Any]]:
    path = summary_path.parent / task / "episode_end_states.jsonl"
    rows: dict[int, dict[str, Any]] = {}
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        row = json.loads(raw)
        seed = int(row["seed"])
        if seed in rows:
            raise ValueError(f"Duplicate seed={seed} in {path}:{line_number}")
        rows[seed] = row
    return rows


def wilson(successes: int, count: int) -> list[float]:
    if count == 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = successes / count
    denominator = 1.0 + z * z / count
    centre = (p + z * z / (2 * count)) / denominator
    radius = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return [max(0.0, centre - radius), min(1.0, centre + radius)]


def exact_mcnemar(wins: int, losses: int) -> float:
    discordant = wins + losses
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2.0 * tail / (2**discordant))


def percentile(values: list[int], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return float(ordered[index])


def efficiency(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = [int(row["take_action_cnt"]) for row in rows]
    successful = [int(row["take_action_cnt"]) for row in rows if bool(row["success"])]
    failed = [int(row["take_action_cnt"]) for row in rows if not bool(row["success"])]
    timeouts = sum(
        int(row["take_action_cnt"]) >= int(row.get("step_lim", 10**9)) for row in rows
    )
    return {
        "mean_action_steps": statistics.fmean(counts) if counts else None,
        "median_action_steps": statistics.median(counts) if counts else None,
        "p90_action_steps": percentile(counts, 0.9),
        "mean_action_steps_success": statistics.fmean(successful) if successful else None,
        "mean_action_steps_failure": statistics.fmean(failed) if failed else None,
        "timeout_count": timeouts,
        "timeout_fraction": timeouts / len(rows) if rows else None,
    }


def bootstrap_task_stratified(
    differences: dict[str, list[int]], replicates: int = 10_000
) -> list[float]:
    generator = random.Random(42)
    tasks = list(differences)
    draws: list[float] = []
    for _ in range(replicates):
        sampled_tasks = [tasks[generator.randrange(len(tasks))] for _ in tasks]
        values: list[int] = []
        for task in sampled_tasks:
            task_values = differences[task]
            values.extend(
                task_values[generator.randrange(len(task_values))] for _ in task_values
            )
        draws.append(sum(values) / len(values))
    draws.sort()
    return [draws[249], draws[9749]]


def summarize_phase(paths: dict[str, Path], expected_phase: str) -> dict[str, Any]:
    summaries = {arm: load_json(path) for arm, path in paths.items()}
    tasks = [str(row["task_name"]) for row in summaries[ARMS[0]]["per_task"]]
    if not tasks:
        raise ValueError(f"No tasks in {paths[ARMS[0]]}")
    for arm in ARMS:
        summary = summaries[arm]
        if summary.get("phases") != [expected_phase]:
            raise ValueError(f"Unexpected phase for {arm}: {summary.get('phases')}")
        if [str(row["task_name"]) for row in summary["per_task"]] != tasks:
            raise ValueError(f"Task order differs for {arm}")

    episodes = {
        arm: {task: episode_rows(paths[arm], task) for task in tasks} for arm in ARMS
    }
    per_task: dict[str, Any] = {}
    differences: dict[str, list[int]] = {}
    wins = losses = ties = 0
    flattened: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}
    for task in tasks:
        baseline = episodes["imagewam"][task]
        candidate = episodes["geoeffect_imagewam"][task]
        if set(baseline) != set(candidate):
            raise ValueError(f"Seed mismatch for task={task}")
        seeds = sorted(baseline)
        if not seeds:
            raise ValueError(f"No paired episodes for task={task}")
        for arm in ARMS:
            flattened[arm].extend(episodes[arm][task][seed] for seed in seeds)
        delta = [
            int(bool(candidate[seed]["success"]))
            - int(bool(baseline[seed]["success"]))
            for seed in seeds
        ]
        differences[task] = delta
        task_wins = sum(value > 0 for value in delta)
        task_losses = sum(value < 0 for value in delta)
        task_ties = sum(value == 0 for value in delta)
        wins += task_wins
        losses += task_losses
        ties += task_ties
        per_task[task] = {
            "episodes": len(seeds),
            "imagewam_successes": sum(bool(baseline[seed]["success"]) for seed in seeds),
            "geoeffect_successes": sum(bool(candidate[seed]["success"]) for seed in seeds),
            "imagewam_success_rate": sum(bool(baseline[seed]["success"]) for seed in seeds)
            / len(seeds),
            "geoeffect_success_rate": sum(bool(candidate[seed]["success"]) for seed in seeds)
            / len(seeds),
            "paired_delta": sum(delta) / len(delta),
            "geoeffect_wins": task_wins,
            "geoeffect_losses": task_losses,
            "ties": task_ties,
            "imagewam_efficiency": efficiency([baseline[seed] for seed in seeds]),
            "geoeffect_efficiency": efficiency([candidate[seed] for seed in seeds]),
        }

    arm_summary: dict[str, Any] = {}
    for arm in ARMS:
        rows = flattened[arm]
        successes = sum(bool(row["success"]) for row in rows)
        arm_summary[arm] = {
            "episodes": len(rows),
            "successes": successes,
            "success_rate": successes / len(rows),
            "wilson_95ci": wilson(successes, len(rows)),
            "efficiency": efficiency(rows),
            "checkpoint": summaries[arm]["contract"]["checkpoint"],
        }

    return {
        "phase": expected_phase,
        "contract": {
            "tasks": len(tasks),
            "episodes_per_task": len(episodes[ARMS[0]][tasks[0]]),
            "seed_manifest": summaries[ARMS[0]]["contract"].get("eval_seed_manifest"),
            "seed_manifest_sha256": summaries[ARMS[0]]["contract"].get(
                "eval_seed_manifest_sha256"
            ),
            "action_horizon": summaries[ARMS[0]]["contract"]["action_horizon"],
            "replan_steps": summaries[ARMS[0]]["contract"]["replan_steps"],
            "num_inference_steps": summaries[ARMS[0]]["contract"][
                "num_inference_steps"
            ],
        },
        "arms": arm_summary,
        "paired": {
            "success_rate_delta": arm_summary["geoeffect_imagewam"]["success_rate"]
            - arm_summary["imagewam"]["success_rate"],
            "task_stratified_bootstrap_95ci": bootstrap_task_stratified(differences),
            "geoeffect_wins": wins,
            "geoeffect_losses": losses,
            "ties": ties,
            "exact_mcnemar_p": exact_mcnemar(wins, losses),
        },
        "per_task": per_task,
        "summary_files": {arm: str(path.resolve()) for arm, path in paths.items()},
    }


def pct(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.1f}%"


def number(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}"


def render_markdown(report: dict[str, Any]) -> str:
    lines = ["# RoboTwin ImageWAM vs GeoEffect detailed evaluation", ""]
    for phase in ("clean", "random"):
        if phase not in report["phases"]:
            continue
        value = report["phases"][phase]
        image = value["arms"]["imagewam"]
        geo = value["arms"]["geoeffect_imagewam"]
        paired = value["paired"]
        contract = value["contract"]
        lines.extend(
            [
                f"## {phase.capitalize()}",
                "",
                f"Contract: {contract['tasks']} tasks × {contract['episodes_per_task']} paired episodes; "
                f"action horizon/replan = {contract['action_horizon']}/{contract['replan_steps']}; "
                f"inference steps = {contract['num_inference_steps']}.",
                "",
                "| Model | Success | Rate | Wilson 95% CI | Mean successful action steps | Timeout rate |",
                "|---|---:|---:|---:|---:|---:|",
                f"| ImageWAM | {image['successes']}/{image['episodes']} | {pct(image['success_rate'])} | {pct(image['wilson_95ci'][0])}–{pct(image['wilson_95ci'][1])} | {number(image['efficiency']['mean_action_steps_success'])} | {pct(image['efficiency']['timeout_fraction'])} |",
                f"| GeoEffect | {geo['successes']}/{geo['episodes']} | {pct(geo['success_rate'])} | {pct(geo['wilson_95ci'][0])}–{pct(geo['wilson_95ci'][1])} | {number(geo['efficiency']['mean_action_steps_success'])} | {pct(geo['efficiency']['timeout_fraction'])} |",
                "",
                f"Paired delta: **{100 * paired['success_rate_delta']:+.1f} pp**; "
                f"wins/losses/ties = {paired['geoeffect_wins']}/{paired['geoeffect_losses']}/{paired['ties']}; "
                f"exact McNemar p = {paired['exact_mcnemar_p']:.4g}; "
                f"task-stratified bootstrap 95% CI = [{100 * paired['task_stratified_bootstrap_95ci'][0]:+.1f}, {100 * paired['task_stratified_bootstrap_95ci'][1]:+.1f}] pp.",
                "",
                "| Task | ImageWAM | GeoEffect | Delta | Wins | Losses |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for task, row in value["per_task"].items():
            lines.append(
                f"| {task} | {row['imagewam_successes']}/{row['episodes']} "
                f"({pct(row['imagewam_success_rate'])}) | "
                f"{row['geoeffect_successes']}/{row['episodes']} "
                f"({pct(row['geoeffect_success_rate'])}) | {100 * row['paired_delta']:+.1f} pp | "
                f"{row['geoeffect_wins']} | {row['geoeffect_losses']} |"
            )
        lines.extend(
            [
                "",
                "| Task | ImageWAM successful-step mean | GeoEffect successful-step mean | ImageWAM timeouts | GeoEffect timeouts |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for task, row in value["per_task"].items():
            image_efficiency = row["imagewam_efficiency"]
            geo_efficiency = row["geoeffect_efficiency"]
            lines.append(
                f"| {task} | {number(image_efficiency['mean_action_steps_success'])} | "
                f"{number(geo_efficiency['mean_action_steps_success'])} | "
                f"{image_efficiency['timeout_count']} | {geo_efficiency['timeout_count']} |"
            )
        lines.extend(
            [
                "",
                "Overall execution diagnostics:",
                "",
                "| Model | Mean all steps | Median | P90 | Mean success steps | Mean failure steps | Timeouts |",
                "|---|---:|---:|---:|---:|---:|---:|",
                f"| ImageWAM | {number(image['efficiency']['mean_action_steps'])} | "
                f"{number(image['efficiency']['median_action_steps'])} | {number(image['efficiency']['p90_action_steps'])} | "
                f"{number(image['efficiency']['mean_action_steps_success'])} | "
                f"{number(image['efficiency']['mean_action_steps_failure'])} | "
                f"{image['efficiency']['timeout_count']}/{image['episodes']} |",
                f"| GeoEffect | {number(geo['efficiency']['mean_action_steps'])} | "
                f"{number(geo['efficiency']['median_action_steps'])} | {number(geo['efficiency']['p90_action_steps'])} | "
                f"{number(geo['efficiency']['mean_action_steps_success'])} | "
                f"{number(geo['efficiency']['mean_action_steps_failure'])} | "
                f"{geo['efficiency']['timeout_count']}/{geo['episodes']} |",
                "",
            ]
        )

    if "robustness" in report:
        value = report["robustness"]
        lines.extend(
            [
                "## Clean-to-Random robustness",
                "",
                f"- ImageWAM drop: {100 * value['imagewam_clean_minus_random']:+.1f} pp",
                f"- GeoEffect drop: {100 * value['geoeffect_clean_minus_random']:+.1f} pp",
                f"- GeoEffect change in robustness gap: {100 * value['geoeffect_minus_imagewam_random_delta_change']:+.1f} pp",
                "",
            ]
        )
    lines.append(
        "Action-step statistics are execution-efficiency diagnostics, not an independent task-success metric."
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-clean", type=Path, required=True)
    parser.add_argument("--geoeffect-clean", type=Path, required=True)
    parser.add_argument("--image-random", type=Path)
    parser.add_argument("--geoeffect-random", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()
    if (args.image_random is None) != (args.geoeffect_random is None):
        raise ValueError("Both Random summaries must be provided together")

    phases = {
        "clean": summarize_phase(
            {
                "imagewam": args.image_clean,
                "geoeffect_imagewam": args.geoeffect_clean,
            },
            "clean",
        )
    }
    if args.image_random is not None and args.geoeffect_random is not None:
        phases["random"] = summarize_phase(
            {
                "imagewam": args.image_random,
                "geoeffect_imagewam": args.geoeffect_random,
            },
            "random",
        )
    report: dict[str, Any] = {
        "format": "robotwin_imagewam_geoeffect_detailed_eval_v1",
        "status": "COMPLETE" if "random" in phases else "CLEAN_COMPLETE_RANDOM_PENDING",
        "phases": phases,
    }
    if "random" in phases:
        clean = phases["clean"]
        random_phase = phases["random"]
        image_drop = clean["arms"]["imagewam"]["success_rate"] - random_phase[
            "arms"
        ]["imagewam"]["success_rate"]
        geo_drop = clean["arms"]["geoeffect_imagewam"]["success_rate"] - random_phase[
            "arms"
        ]["geoeffect_imagewam"]["success_rate"]
        report["robustness"] = {
            "imagewam_clean_minus_random": image_drop,
            "geoeffect_clean_minus_random": geo_drop,
            "geoeffect_minus_imagewam_random_delta_change": random_phase["paired"][
                "success_rate_delta"
            ]
            - clean["paired"]["success_rate_delta"],
        }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.output_md.write_text(render_markdown(report), encoding="utf-8")
    print(args.output_json)
    print(args.output_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
