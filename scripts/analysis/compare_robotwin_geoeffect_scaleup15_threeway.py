#!/usr/bin/env python3
"""Compare exact-seed clean/random RoboTwin scaleup15 three-arm rollouts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_FORMAT = "robotwin_geoeffect_scaleup15_threeway_epoch5_v1"
RESOLVED_PROTOCOL_FORMAT = "robotwin_geoeffect_scaleup15_threeway_epoch5_resolved_v2"
ARMS = ("imagewam", "mask_imagewam", "geoeffect_imagewam")
PHASES = ("clean", "random")
PAIR_SPECS = {
    "primary_geoeffect_minus_mask": ("geoeffect_imagewam", "mask_imagewam"),
    "secondary_mask_minus_imagewam": ("mask_imagewam", "imagewam"),
    "total_geoeffect_minus_imagewam": ("geoeffect_imagewam", "imagewam"),
}


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve(raw: str | Path) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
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
        sampled_tasks = [tasks[rng.randrange(len(tasks))] for _ in tasks]
        task_means: list[float] = []
        for task in sampled_tasks:
            rows = differences[task]
            episode_draw = [rows[rng.randrange(len(rows))] for _ in rows]
            task_means.append(sum(episode_draw) / len(episode_draw))
        draws.append(sum(task_means) / len(task_means))
    draws.sort()
    return [
        float(draws[int(0.025 * (replicates - 1))]),
        float(draws[int(0.975 * (replicates - 1))]),
    ]


def _validate_protocol(protocol_path: Path) -> dict[str, Any]:
    protocol = _load(protocol_path)
    statuses = {
        PROTOCOL_FORMAT: "preregistered_before_training",
        RESOLVED_PROTOCOL_FORMAT: (
            "preregistered_after_sidecar_and_clean_seed_freeze_before_training"
        ),
    }
    if protocol.get("format") not in statuses:
        raise ValueError(f"Unexpected protocol format: {protocol_path}")
    if protocol.get("status") != statuses[protocol["format"]]:
        raise ValueError("Scaleup15 protocol is not preregistered")
    parent = _resolve(protocol["parent_scaleup_protocol"])
    if _sha256(parent) != protocol["parent_scaleup_protocol_sha256"]:
        raise ValueError("Parent protocol SHA-256 drift")
    tasks = protocol["dataset"]["task_names"]
    if len(tasks) != 15 or len(set(tasks)) != 15:
        raise ValueError("Comparison requires 15 unique tasks")
    if protocol["evaluation"]["task_names"] != tasks:
        raise ValueError("Training/evaluation task order drift")
    if [row["id"] for row in protocol["arms"]] != list(ARMS):
        raise ValueError("Three-arm order drift")
    if float(protocol["evaluation"]["replay_contract"]["required_exact_seed_fraction"]) != 1.0:
        raise ValueError("Comparison requires exact frozen-seed replay")
    return protocol


def _manifest_contract(
    path: Path,
    *,
    phase: str,
    protocol: dict[str, Any],
) -> tuple[dict[str, list[int]], dict[str, str]]:
    value = _load(path)
    evaluation = protocol["evaluation"]
    expected_config = evaluation["phases"][phase]
    expected_tasks = evaluation["task_names"]
    expected_episodes = int(evaluation["episodes_per_task"])
    if value.get("format") != "robotwin_expert_eval_seed_manifest_v1":
        raise ValueError(f"Unexpected frozen-seed format: {path}")
    if value.get("status") != "frozen":
        raise ValueError(f"Seed manifest is not frozen: {path}")
    if value.get("selection_reads_policy_outputs") is not False:
        raise ValueError("Seed selection read policy outputs")
    if value.get("task_config") != expected_config:
        raise ValueError(f"{phase} seed manifest task-config drift")
    if int(value.get("episodes_per_task", -1)) != expected_episodes:
        raise ValueError(f"{phase} seed manifest episode-count drift")
    if value.get("task_order") != expected_tasks:
        raise ValueError(f"{phase} seed manifest task-order drift")
    output: dict[str, list[int]] = {}
    for task in expected_tasks:
        entry = value.get("tasks", {}).get(task)
        if not isinstance(entry, dict):
            raise ValueError(f"Seed manifest lacks {task}")
        rows = entry.get("accepted")
        if not isinstance(rows, list) or len(rows) != expected_episodes:
            raise ValueError(f"Seed manifest has invalid records for {task}")
        seeds = [int(row["seed"]) for row in rows]
        if len(set(seeds)) != expected_episodes:
            raise ValueError(f"Seed manifest repeats a seed for {task}")
        output[task] = seeds
    return output, {"path": str(path.resolve()), "sha256": _sha256(path)}


def _episode_rows(summary_path: Path, task: str, expected: int) -> dict[int, bool]:
    path = summary_path.parent / task / "episode_end_states.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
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
        raise ValueError(f"Expected {expected} rows in {path}, found {len(rows)}")
    return rows


def _expected_checkpoint(protocol: dict[str, Any], arm: str) -> Path:
    layout = protocol["run_layout"]
    return (
        Path(layout["output_root"])
        / layout["run_id"]
        / arm
        / "checkpoints"
        / "weights"
        / f"{layout['checkpoint_tag']}.pt"
    ).resolve()


def _validate_summary(
    *,
    arm: str,
    phase: str,
    path: Path,
    protocol: dict[str, Any],
    seed_binding: dict[str, str],
    frozen_seeds: dict[str, list[int]],
) -> tuple[dict[str, dict[int, bool]], dict[str, float]]:
    report = _load(path)
    evaluation = protocol["evaluation"]
    if report.get("phases") != [phase]:
        raise ValueError(f"{arm}/{phase} summary phase drift")
    expected_contract = {
        "checkpoint": str(_expected_checkpoint(protocol, arm)),
        "seed": int(evaluation["model_seed"]),
        "eval_num_episodes": int(evaluation["episodes_per_task"]),
        "instruction_type": evaluation["instruction_type"],
        "action_horizon": int(evaluation["action_horizon"]),
        "replan_steps": int(evaluation["replan_steps"]),
        "num_inference_steps": int(evaluation["num_inference_steps"]),
        "robotwin_camera_layout": evaluation["camera_layout"],
        "eval_seed_manifest": seed_binding["path"],
        "eval_seed_manifest_sha256": seed_binding["sha256"],
        "task_configs": {phase: evaluation["phases"][phase]},
    }
    actual = dict(report.get("contract", {}))
    for key in ("checkpoint", "eval_seed_manifest"):
        if key in actual and actual[key] is not None:
            actual[key] = str(Path(actual[key]).resolve())
    if actual != expected_contract:
        raise ValueError(
            f"Closed-loop contract drift for {arm}/{phase}:\n"
            f"expected={expected_contract}\nactual={actual}"
        )
    tasks = evaluation["task_names"]
    per_task = report.get("per_task")
    if not isinstance(per_task, list) or [row.get("task_name") for row in per_task] != tasks:
        raise ValueError(f"Task order drift for {arm}/{phase}")
    rate_key = f"{phase}_success_rate"
    summary_rates = {str(row["task_name"]): float(row[rate_key]) for row in per_task}
    episodes: dict[str, dict[int, bool]] = {}
    for task in tasks:
        rows = _episode_rows(path, task, int(evaluation["episodes_per_task"]))
        if set(rows) != set(frozen_seeds[task]):
            raise ValueError(f"{arm}/{phase}/{task} did not replay exact frozen seeds")
        observed_rate = sum(rows.values()) / len(rows)
        if not math.isclose(summary_rates[task], observed_rate, abs_tol=1e-12):
            raise ValueError(f"Summary/episode disagreement for {arm}/{phase}/{task}")
        episodes[task] = rows
    return episodes, summary_rates


def _pairwise(
    *,
    candidate: str,
    baseline: str,
    arm_episodes: dict[str, dict[str, dict[int, bool]]],
    frozen: dict[str, list[int]],
) -> dict[str, Any]:
    differences: dict[str, list[int]] = {}
    per_task: dict[str, Any] = {}
    for task, ordered_seeds in frozen.items():
        base = arm_episodes[baseline][task]
        cand = arm_episodes[candidate][task]
        values = [int(cand[seed]) - int(base[seed]) for seed in ordered_seeds]
        differences[task] = values
        base_success = sum(int(base[seed]) for seed in ordered_seeds)
        cand_success = sum(int(cand[seed]) for seed in ordered_seeds)
        per_task[task] = {
            "matched_count": len(ordered_seeds),
            "matched_fraction": 1.0,
            "baseline_success_rate": base_success / len(ordered_seeds),
            "candidate_success_rate": cand_success / len(ordered_seeds),
            "paired_success_delta": sum(values) / len(values),
            "candidate_wins": sum(value > 0 for value in values),
            "candidate_losses": sum(value < 0 for value in values),
            "ties": sum(value == 0 for value in values),
        }
    flat = [value for rows in differences.values() for value in rows]
    task_deltas = [sum(rows) / len(rows) for rows in differences.values()]
    wins = sum(value > 0 for value in flat)
    losses = sum(value < 0 for value in flat)
    return {
        "candidate": candidate,
        "baseline": baseline,
        "matched_count": len(flat),
        "required_exact_seed_fraction": 1.0,
        "paired_micro_success_delta": sum(flat) / len(flat),
        "paired_task_macro_success_delta": sum(task_deltas) / len(task_deltas),
        "task_cluster_bootstrap_95ci": _task_cluster_bootstrap(differences),
        "candidate_wins": wins,
        "candidate_losses": losses,
        "ties": sum(value == 0 for value in flat),
        "exact_mcnemar_p": _mcnemar_exact(wins, losses),
        "per_task": per_task,
    }


def _raw_summary(
    episodes: dict[str, dict[str, dict[int, bool]]]
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for arm, task_rows in episodes.items():
        per_task = {
            task: sum(rows.values()) / len(rows) for task, rows in task_rows.items()
        }
        total_success = sum(sum(rows.values()) for rows in task_rows.values())
        total = sum(len(rows) for rows in task_rows.values())
        result[arm] = {
            "successes": total_success,
            "episodes": total,
            "micro_success_rate": total_success / total,
            "task_macro_success_rate": sum(per_task.values()) / len(per_task),
            "per_task": per_task,
        }
    return result


def compare(
    *,
    protocol_path: Path,
    training_contract_path: Path,
    manifest_paths: dict[str, Path],
    summary_paths: dict[str, dict[str, Path]],
) -> dict[str, Any]:
    protocol = _validate_protocol(protocol_path)
    training_contract = _load(training_contract_path)
    if training_contract.get("status") != "PASS":
        raise ValueError("Training contract is not PASS")
    completion = training_contract.get("training_completion", {})
    if completion.get("status") != "PASS":
        raise ValueError("Training completion was not audited as PASS")
    if int(completion.get("primary_checkpoint_step", -1)) != int(
        protocol["training"]["primary_checkpoint_step"]
    ):
        raise ValueError("Training completion checkpoint step drift")
    bound_protocol = training_contract.get("protocol", {})
    if bound_protocol.get("path") != str(protocol_path.resolve()) or bound_protocol.get(
        "sha256"
    ) != _sha256(protocol_path):
        raise ValueError("Training contract binds a different protocol")

    frozen: dict[str, dict[str, list[int]]] = {}
    bindings: dict[str, dict[str, str]] = {}
    phase_episodes: dict[str, dict[str, dict[str, dict[int, bool]]]] = {}
    phase_rates: dict[str, dict[str, dict[str, float]]] = {}
    for phase in PHASES:
        frozen[phase], bindings[phase] = _manifest_contract(
            manifest_paths[phase], phase=phase, protocol=protocol
        )
        phase_episodes[phase] = {}
        phase_rates[phase] = {}
        for arm in ARMS:
            phase_episodes[phase][arm], phase_rates[phase][arm] = _validate_summary(
                arm=arm,
                phase=phase,
                path=summary_paths[phase][arm],
                protocol=protocol,
                seed_binding=bindings[phase],
                frozen_seeds=frozen[phase],
            )

    phase_reports: dict[str, Any] = {}
    for phase in PHASES:
        phase_reports[phase] = {
            "raw": _raw_summary(phase_episodes[phase]),
            "pairwise": {
                label: _pairwise(
                    candidate=candidate,
                    baseline=baseline,
                    arm_episodes=phase_episodes[phase],
                    frozen=frozen[phase],
                )
                for label, (candidate, baseline) in PAIR_SPECS.items()
            },
        }

    joint_episodes: dict[str, dict[str, dict[int, bool]]] = {arm: {} for arm in ARMS}
    joint_frozen: dict[str, list[int]] = {}
    for phase_index, phase in enumerate(PHASES):
        for task in protocol["evaluation"]["task_names"]:
            joint_task = f"{phase}:{task}"
            ordered = frozen[phase][task]


            encoded = [(phase_index + 1) * 10_000_000 + seed for seed in ordered]
            joint_frozen[joint_task] = encoded
            for arm in ARMS:
                joint_episodes[arm][joint_task] = {
                    encoded_seed: phase_episodes[phase][arm][task][seed]
                    for encoded_seed, seed in zip(encoded, ordered, strict=True)
                }

    joint = {
        "raw": _raw_summary(joint_episodes),
        "pairwise": {
            label: _pairwise(
                candidate=candidate,
                baseline=baseline,
                arm_episodes=joint_episodes,
                frozen=joint_frozen,
            )
            for label, (candidate, baseline) in PAIR_SPECS.items()
        },
        "interpretation": "Secondary aggregate over clean and randomized phases; phase-specific task-macro results remain primary.",
    }
    return {
        "format": "robotwin_geoeffect_scaleup15_threeway_comparison_v1",
        "status": "COMPLETE",
        "protocol": {"path": str(protocol_path), "sha256": _sha256(protocol_path)},
        "training_contract": {
            "path": str(training_contract_path),
            "sha256": _sha256(training_contract_path),
        },
        "checkpoint_step": int(protocol["training"]["primary_checkpoint_step"]),
        "checkpoint_selection": "fixed_epoch_5_same_step_all_arms",
        "frozen_seed_manifests": bindings,
        "primary_comparison": protocol["comparisons"]["primary"],
        "secondary_comparison": protocol["comparisons"]["secondary"],
        "phases": phase_reports,
        "joint_secondary": joint,
        "summaries": {
            phase: {arm: str(path.resolve()) for arm, path in paths.items()}
            for phase, paths in summary_paths.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--training-contract", type=Path, required=True)
    parser.add_argument("--clean-seed-manifest", type=Path, required=True)
    parser.add_argument("--random-seed-manifest", type=Path, required=True)
    for phase in PHASES:
        for arm in ARMS:
            parser.add_argument(
                f"--{arm.replace('_imagewam', '').replace('_', '-')}-{phase}",
                type=Path,
                required=True,
            )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary_paths = {
        phase: {
            arm: getattr(
                args,
                f"{arm.replace('_imagewam', '').replace('_', '_')}_{phase}",
            ).resolve()
            for arm in ARMS
        }
        for phase in PHASES
    }
    report = compare(
        protocol_path=args.protocol.resolve(),
        training_contract_path=args.training_contract.resolve(),
        manifest_paths={
            "clean": args.clean_seed_manifest.resolve(),
            "random": args.random_seed_manifest.resolve(),
        },
        summary_paths=summary_paths,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
