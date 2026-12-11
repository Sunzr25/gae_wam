#!/usr/bin/env python3
"""Validate and summarize a matched three-arm LIBERO GeoEffect screen."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from .compare_target3d_paired_eval import (
        _cluster_bootstrap_ci,
        _load_expected_tasks,
        _load_json,
        _load_results,
        _load_yaml,
        _paired_metrics,
        _read_success_vector,
        _result_trial_ids,
        _task_label,
    )
except ImportError:
    from compare_target3d_paired_eval import (
        _cluster_bootstrap_ci,
        _load_expected_tasks,
        _load_json,
        _load_results,
        _load_yaml,
        _paired_metrics,
        _read_success_vector,
        _result_trial_ids,
        _task_label,
    )


ARM_ORDER = ("imagewam", "geoeffect_2d", "geoeffect_2d3d")
ARM_LABELS = {
    "imagewam": "ImageWAM",
    "geoeffect_2d": "GeoEffect-2D",
    "geoeffect_2d3d": "GeoEffect-2D+3D",
}


def _summary(root: Path) -> dict[str, Any]:
    return _load_json(root / "summary.json")


def _validate_inference_contract(arm_dirs: Mapping[str, Path]) -> dict[str, Any]:
    models = {
        arm: _load_yaml(root / "model_overrides.yaml")
        for arm, root in arm_dirs.items()
    }
    reference = models[ARM_ORDER[0]]
    for arm in ARM_ORDER[1:]:
        if models[arm] != reference:
            raise ValueError(
                f"Resolved inference model differs between imagewam and {arm}"
            )

    if bool(reference.get("mask_enabled", False)):
        raise ValueError("Evaluation model unexpectedly consumes/predicts masks")
    loss = reference.get("loss", {})
    if isinstance(loss, Mapping) and loss.get("lambda_mask") is not None:
        raise ValueError("Evaluation model unexpectedly contains a mask loss")
    effect = reference.get("geometric_effect", {})
    if isinstance(effect, Mapping) and bool(effect.get("enabled", False)):
        raise ValueError("GeoEffect teacher/head must not run during evaluation")

    summaries = {arm: _summary(root) for arm, root in arm_dirs.items()}
    expected_config = "libero_flux2_klein_4b_base_imagewam"
    for arm, summary in summaries.items():
        if summary.get("config") != expected_config:
            raise ValueError(
                f"{arm} used inference config={summary.get('config')!r}, "
                f"expected {expected_config!r}"
            )
    checkpoints: dict[str, str] = {}
    for arm, summary in summaries.items():
        raw_checkpoint = summary.get("ckpt")
        if raw_checkpoint is None or not str(raw_checkpoint).strip():
            raise ValueError(f"{arm} evaluation summary omits the checkpoint")
        checkpoints[arm] = str(Path(str(raw_checkpoint)).resolve())
    if len(set(checkpoints.values())) != len(checkpoints):
        raise ValueError("The three-arm screen must use three distinct checkpoints")
    return {
        "mask_policy_input": False,
        "mask_prediction": False,
        "geoeffect_teacher_at_inference": False,
        "shared_inference_config": expected_config,
        "resolved_model_configs_identical": True,
        "checkpoints": checkpoints,
    }


def _comparison(
    records: Sequence[Mapping[str, Any]],
    *,
    method: str,
    reference: str,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    paired = [
        {
            **record,
            "on_success": bool(record[method]),
            "off_success": bool(record[reference]),
        }
        for record in records
    ]
    overall = _paired_metrics(paired)
    overall["task_cluster_bootstrap_95ci_delta_pp"] = _cluster_bootstrap_ci(
        paired,
        samples=bootstrap_samples,
        seed=bootstrap_seed,
    )
    suites = sorted({str(record["task_suite"]) for record in records})
    per_suite = {
        suite: _paired_metrics(
            [record for record in paired if record["task_suite"] == suite]
        )
        for suite in suites
    }
    tasks = sorted(
        {(str(record["task_suite"]), int(record["task_id"])) for record in records}
    )
    per_task = {
        _task_label(task): _paired_metrics(
            [
                record
                for record in paired
                if (record["task_suite"], record["task_id"]) == task
            ]
        )
        for task in tasks
    }
    return {
        "method": method,
        "reference": reference,
        "overall": overall,
        "per_suite": per_suite,
        "per_task": per_task,
    }


def compare_screen(
    *,
    arm_dirs: Mapping[str, Path],
    expected_task_file: Path,
    expected_trials: int,
    expected_trial_start: int,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    if set(arm_dirs) != set(ARM_ORDER):
        raise ValueError(f"Expected arms {ARM_ORDER}, got {sorted(arm_dirs)}")
    if expected_trials <= 0 or expected_trial_start < 0:
        raise ValueError("Invalid trial interval")

    expected_tasks = _load_expected_tasks(expected_task_file)
    expected_set = set(expected_tasks)
    arm_results = {arm: _load_results(arm_dirs[arm]) for arm in ARM_ORDER}
    for arm, results in arm_results.items():
        if set(results) != expected_set:
            raise ValueError(
                f"{arm} task mismatch: missing={sorted(expected_set - set(results))}, "
                f"extra={sorted(set(results) - expected_set)}"
            )

    inference = _validate_inference_contract(arm_dirs)
    records: list[dict[str, Any]] = []
    expected_ids = list(
        range(expected_trial_start, expected_trial_start + expected_trials)
    )
    for key in expected_tasks:
        results = {arm: arm_results[arm][key] for arm in ARM_ORDER}
        descriptions = {result.get("task_description") for result in results.values()}
        seeds = {result.get("evaluation_seed") for result in results.values()}
        if len(descriptions) != 1:
            raise ValueError(f"Task descriptions differ for {_task_label(key)}")
        if len(seeds) != 1:
            raise ValueError(f"Evaluation seeds differ for {_task_label(key)}")

        fingerprints: dict[str, list[str]] = {}
        vectors: dict[str, list[bool]] = {}
        for arm, result in results.items():
            if int(result.get("total_episodes", -1)) != expected_trials:
                raise ValueError(
                    f"Wrong trial count for {arm}/{_task_label(key)}: "
                    f"{result.get('total_episodes')}"
                )
            trial_ids = _result_trial_ids(
                result,
                trials=expected_trials,
                trial_start=expected_trial_start,
            )
            if trial_ids != expected_ids:
                raise ValueError(f"Trial ids differ for {arm}/{_task_label(key)}")
            raw_fingerprints = result.get("initial_state_fingerprints")
            if not isinstance(raw_fingerprints, list) or len(raw_fingerprints) != expected_trials:
                raise ValueError(
                    f"Missing initial-state fingerprints for {arm}/{_task_label(key)}"
                )
            fingerprints[arm] = [str(item) for item in raw_fingerprints]
            vectors[arm] = _read_success_vector(result, trial_ids)

        if any(fingerprints[arm] != fingerprints[ARM_ORDER[0]] for arm in ARM_ORDER[1:]):
            raise ValueError(f"Initial states differ for {_task_label(key)}")

        for local_index, trial_id in enumerate(expected_ids):
            records.append(
                {
                    "task_suite": key[0],
                    "task_id": key[1],
                    "trial": trial_id,
                    "initial_state_fingerprint": fingerprints[ARM_ORDER[0]][local_index],
                    **{
                        arm: vectors[arm][local_index]
                        for arm in ARM_ORDER
                    },
                }
            )

    comparisons = {
        "geoeffect_2d_vs_imagewam": _comparison(
            records,
            method="geoeffect_2d",
            reference="imagewam",
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed,
        ),
        "geoeffect_2d3d_vs_imagewam": _comparison(
            records,
            method="geoeffect_2d3d",
            reference="imagewam",
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed + 1,
        ),
        "geoeffect_2d3d_vs_geoeffect_2d": _comparison(
            records,
            method="geoeffect_2d3d",
            reference="geoeffect_2d",
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed + 2,
        ),
    }
    return {
        "format": "libero_geoeffect_three_arm_screen_v1",
        "status": "PASS",
        "protocol": {
            "task_file": str(expected_task_file.resolve()),
            "task_selection": "historical_nonperfect_tasks_with_disjoint_heldout_trials",
            "screen_only_not_final_benchmark": True,
            "tasks": len(expected_tasks),
            "trials_per_task": expected_trials,
            "trial_start": expected_trial_start,
            "trial_ids": expected_ids,
            "paired_episodes_per_arm": len(records),
            "initial_state_fingerprints_match": True,
            "evaluation_seeds_match": True,
            **inference,
        },
        "arm_success": {
            arm: {
                "successes": sum(bool(record[arm]) for record in records),
                "trials": len(records),
                "success_rate": sum(bool(record[arm]) for record in records)
                / len(records),
            }
            for arm in ARM_ORDER
        },
        "comparisons": comparisons,
        "trials": records,
    }


def _percentage(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def render_markdown(report: Mapping[str, Any]) -> str:
    protocol = report["protocol"]
    lines = [
        "# LIBERO mask-free GeoEffect mechanism screen",
        "",
        "Protocol validation: **PASS**. All arms use the same mask-free ImageWAM "
        "inference graph, tasks, absolute trials, evaluation seed, and initial states. "
        "GeoEffect and its mask/geometry teacher are training-only.",
        "",
        f"- Screen: {protocol['tasks']} tasks × {protocol['trials_per_task']} held-out "
        f"trials = {protocol['paired_episodes_per_arm']} episodes per arm",
        f"- Absolute trials: {protocol['trial_ids'][0]}--{protocol['trial_ids'][-1]}",
        "- This enriched hard-task screen is not the final 40-task benchmark.",
        "",
        "## Success",
        "",
        "| Arm | Successes | Rate |",
        "|---|---:|---:|",
    ]
    for arm in ARM_ORDER:
        stats = report["arm_success"][arm]
        lines.append(
            f"| {ARM_LABELS[arm]} | {stats['successes']}/{stats['trials']} | "
            f"{_percentage(stats['success_rate'])} |"
        )
    lines.extend(
        [
            "",
            "## Paired deltas",
            "",
            "| Comparison | Delta | 95% task-bootstrap CI | Method only | Reference only | McNemar p |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for comparison in report["comparisons"].values():
        metrics = comparison["overall"]
        low, high = metrics["task_cluster_bootstrap_95ci_delta_pp"]
        label = (
            f"{ARM_LABELS[comparison['method']]} vs "
            f"{ARM_LABELS[comparison['reference']]}"
        )
        lines.append(
            f"| {label} | {metrics['delta_percentage_points']:+.1f} pp | "
            f"[{low:+.1f}, {high:+.1f}] pp | {metrics['on_only_success']} | "
            f"{metrics['off_only_success']} | {metrics['mcnemar_exact_p']:.4g} |"
        )
    lines.extend(
        [
            "",
            "Interpretation: `GeoEffect-2D vs ImageWAM` isolates the effect-prediction "
            "objective; `2D+3D vs 2D` isolates the incremental contribution of reliable "
            "3D teacher rows. A positive short screen is a go/no-go signal, not a final claim.",
            "",
        ]
    )
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imagewam-dir", type=Path, required=True)
    parser.add_argument("--geoeffect-2d-dir", type=Path, required=True)
    parser.add_argument("--geoeffect-2d3d-dir", type=Path, required=True)
    parser.add_argument("--expected-task-file", type=Path, required=True)
    parser.add_argument("--expected-trials", type=int, required=True)
    parser.add_argument("--expected-trial-start", type=int, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report = compare_screen(
        arm_dirs={
            "imagewam": args.imagewam_dir.resolve(),
            "geoeffect_2d": args.geoeffect_2d_dir.resolve(),
            "geoeffect_2d3d": args.geoeffect_2d3d_dir.resolve(),
        },
        expected_task_file=args.expected_task_file.resolve(),
        expected_trials=args.expected_trials,
        expected_trial_start=args.expected_trial_start,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    args.output_md.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report["arm_success"], indent=2))
    for label, comparison in report["comparisons"].items():
        delta = comparison["overall"]["delta_percentage_points"]
        print(f"[libero-geoeffect-compare] {label}: {delta:+.1f} pp")
    print(f"JSON: {args.output_json.resolve()}")
    print(f"Markdown: {args.output_md.resolve()}")


if __name__ == "__main__":
    main()
