#!/usr/bin/env python3
"""Validate and compare two or more matched LIBERO policy evaluations."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any, Mapping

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


def _parse_labelled_path(values: list[str]) -> dict[str, Path]:
    output: dict[str, Path] = {}
    for raw in values:
        if "=" not in raw:
            raise ValueError(f"Expected LABEL=RESULT_DIR, got {raw!r}")
        label, value = raw.split("=", 1)
        if not label or not value or label in output:
            raise ValueError(f"Invalid or duplicate arm: {raw!r}")
        output[label] = Path(value).expanduser().resolve()
    if len(output) < 2:
        raise ValueError("At least two --arm values are required")
    return output


def _parse_labelled_float(values: list[str]) -> dict[str, float]:
    output: dict[str, float] = {}
    for raw in values:
        if "=" not in raw:
            raise ValueError(f"Expected LABEL=FLOAT, got {raw!r}")
        label, value = raw.split("=", 1)
        if not label or label in output:
            raise ValueError(f"Invalid or duplicate selection weight: {raw!r}")
        output[label] = float(value)
    return output


_PERTURBATION_SUFFIXES = {
    "_object": "object",
    "_swap": "position",
    "_lan": "semantic",
    "_task": "task",
    "_env": "environment",
}


def _suite_groups(suite: str) -> tuple[str, str]:
    for suffix, axis in _PERTURBATION_SUFFIXES.items():
        if suite.endswith(suffix):
            return suite[: -len(suffix)], axis
    return suite, "standard"


def _success_summary(records: list[dict[str, Any]], label: str) -> dict[str, Any]:
    task_keys = sorted({(row["task_suite"], row["task_id"]) for row in records})
    task_rates = []
    for key in task_keys:
        task_rows = [
            row
            for row in records
            if (row["task_suite"], row["task_id"]) == key
        ]
        task_rates.append(sum(bool(row[label]) for row in task_rows) / len(task_rows))
    successes = sum(bool(record[label]) for record in records)
    return {
        "successes": successes,
        "trials": len(records),
        "tasks": len(task_keys),
        "success_rate": successes / len(records),
        "macro_task_success_rate": sum(task_rates) / len(task_rates),
    }


def _validate_inference_contract(arm_dirs: Mapping[str, Path]) -> dict[str, Any]:
    models = {label: _load_yaml(root / "model_overrides.yaml") for label, root in arm_dirs.items()}
    first_label = next(iter(models))
    reference = models[first_label]
    for label, model in models.items():
        if model != reference:
            raise ValueError(
                f"Resolved inference model differs between {first_label} and {label}"
            )
    if bool(reference.get("mask_enabled", False)):
        raise ValueError("Evaluation model unexpectedly consumes or predicts masks")
    loss = reference.get("loss", {})
    if isinstance(loss, Mapping) and loss.get("lambda_mask") is not None:
        raise ValueError("Evaluation model unexpectedly contains a mask loss")
    effect = reference.get("geometric_effect", {})
    if isinstance(effect, Mapping) and bool(effect.get("enabled", False)):
        raise ValueError("GeoEffect teacher/head must be disabled during evaluation")

    summaries = {label: _load_json(root / "summary.json") for label, root in arm_dirs.items()}
    configs = {str(summary.get("config")) for summary in summaries.values()}
    if configs != {"libero_flux2_klein_4b_base_imagewam"}:
        raise ValueError(f"Expected one shared base ImageWAM inference config, got {configs}")
    checkpoints = {
        label: str(Path(str(summary["ckpt"])).expanduser().resolve())
        for label, summary in summaries.items()
    }
    if len(set(checkpoints.values())) != len(checkpoints):
        raise ValueError("Policy arms must use distinct checkpoints")
    return {
        "mask_policy_input": False,
        "mask_prediction": False,
        "geoeffect_teacher_at_inference": False,
        "shared_inference_config": "libero_flux2_klein_4b_base_imagewam",
        "resolved_model_configs_identical": True,
        "checkpoints": checkpoints,
    }


def compare(
    *,
    arm_dirs: Mapping[str, Path],
    expected_task_file: Path,
    expected_trials: int,
    expected_trial_start: int,
    selection_weights: Mapping[str, float],
    protocol_name: str,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    if expected_trials <= 0 or expected_trial_start < 0:
        raise ValueError("Invalid trial interval")
    if selection_weights and set(selection_weights) != set(arm_dirs):
        raise ValueError(
            "--selection-weight labels must exactly match --arm labels: "
            f"arms={sorted(arm_dirs)}, weights={sorted(selection_weights)}"
        )

    expected_tasks = _load_expected_tasks(expected_task_file)
    expected_set = set(expected_tasks)
    arm_results = {label: _load_results(root) for label, root in arm_dirs.items()}
    for label, results in arm_results.items():
        if set(results) != expected_set:
            raise ValueError(
                f"{label} task mismatch: missing={sorted(expected_set - set(results))}, "
                f"extra={sorted(set(results) - expected_set)}"
            )

    inference = _validate_inference_contract(arm_dirs)
    labels = list(arm_dirs)
    expected_ids = list(range(expected_trial_start, expected_trial_start + expected_trials))
    records: list[dict[str, Any]] = []
    for key in expected_tasks:
        results = {label: arm_results[label][key] for label in labels}
        descriptions = {result.get("task_description") for result in results.values()}
        seeds = {result.get("evaluation_seed") for result in results.values()}
        if len(descriptions) != 1 or len(seeds) != 1:
            raise ValueError(f"Task metadata differs across arms for {_task_label(key)}")

        vectors: dict[str, list[bool]] = {}
        fingerprints: dict[str, list[str]] = {}
        for label, result in results.items():
            if int(result.get("total_episodes", -1)) != expected_trials:
                raise ValueError(f"Wrong trial count for {label}/{_task_label(key)}")
            if _result_trial_ids(
                result,
                trials=expected_trials,
                trial_start=expected_trial_start,
            ) != expected_ids:
                raise ValueError(f"Trial ids differ for {label}/{_task_label(key)}")
            raw = result.get("initial_state_fingerprints")
            if not isinstance(raw, list) or len(raw) != expected_trials:
                raise ValueError(
                    f"Initial-state fingerprints are missing for {label}/{_task_label(key)}"
                )
            fingerprints[label] = [str(value) for value in raw]
            vectors[label] = _read_success_vector(result, expected_ids)

        first = labels[0]
        if any(fingerprints[label] != fingerprints[first] for label in labels[1:]):
            raise ValueError(f"Initial states differ for {_task_label(key)}")
        for local_index, trial_id in enumerate(expected_ids):
            records.append(
                {
                    "task_suite": key[0],
                    "task_id": key[1],
                    "base_suite": _suite_groups(key[0])[0],
                    "perturbation": _suite_groups(key[0])[1],
                    "trial": trial_id,
                    "initial_state_fingerprint": fingerprints[first][local_index],
                    **{label: vectors[label][local_index] for label in labels},
                }
            )

    arm_success: dict[str, dict[str, Any]] = {}
    for label in labels:
        arm_success[label] = {
            **_success_summary(records, label),
            "by_perturbation": {
                axis: _success_summary(
                    [row for row in records if row["perturbation"] == axis], label
                )
                for axis in sorted({row["perturbation"] for row in records})
            },
            "by_base_suite": {
                suite: _success_summary(
                    [row for row in records if row["base_suite"] == suite], label
                )
                for suite in sorted({row["base_suite"] for row in records})
            },
        }

    pairwise = {}
    for pair_index, (left, right) in enumerate(itertools.combinations(labels, 2)):
        paired = [
            {**record, "on_success": bool(record[left]), "off_success": bool(record[right])}
            for record in records
        ]
        metrics = _paired_metrics(paired)
        metrics["task_cluster_bootstrap_95ci_delta_pp"] = _cluster_bootstrap_ci(
            paired,
            samples=bootstrap_samples,
            seed=bootstrap_seed + pair_index,
        )
        pairwise[f"{left}_vs_{right}"] = {
            "method": left,
            "reference": right,
            "overall": metrics,
            "by_perturbation": {},
        }
        for axis_index, axis in enumerate(
            sorted({row["perturbation"] for row in paired})
        ):
            axis_rows = [row for row in paired if row["perturbation"] == axis]
            axis_metrics = _paired_metrics(axis_rows)
            axis_metrics["task_cluster_bootstrap_95ci_delta_pp"] = (
                _cluster_bootstrap_ci(
                    axis_rows,
                    samples=bootstrap_samples,
                    seed=bootstrap_seed + 100 + pair_index * 20 + axis_index,
                )
            )
            pairwise[f"{left}_vs_{right}"]["by_perturbation"][axis] = axis_metrics

    selection = None
    if selection_weights:
        ranking = sorted(
            labels,
            key=lambda label: (
                -arm_success[label]["macro_task_success_rate"],
                -arm_success[label]["success_rate"],
                selection_weights[label],
            ),
        )
        selection = {
            "criterion": (
                "highest macro task success; ties use micro success then the smaller "
                "GeoEffect loss weight"
            ),
            "recommended_label": ranking[0],
            "recommended_weight": selection_weights[ranking[0]],
            "ranking": ranking,
            "screen_selection_only": True,
        }

    return {
        "format": "matched_libero_policy_arms_v1",
        "status": "PASS",
        "protocol": {
            "name": protocol_name,
            "task_file": str(expected_task_file.resolve()),
            "tasks": len(expected_tasks),
            "trials_per_task": expected_trials,
            "trial_start": expected_trial_start,
            "paired_episodes_per_arm": len(records),
            "initial_state_fingerprints_match": True,
            "evaluation_seeds_match": True,
            **inference,
        },
        "arm_success": arm_success,
        "pairwise": pairwise,
        "selection": selection,
    }


def _pct(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def render_markdown(report: Mapping[str, Any]) -> str:
    protocol = report["protocol"]
    lines = [
        f"# {protocol['name']}",
        "",
        "Matched protocol validation: **PASS**. All arms use the same plain, mask-free "
        "ImageWAM inference graph and identical task initial states.",
        "",
        f"- Tasks: {protocol['tasks']}",
        f"- Trials/task: {protocol['trials_per_task']} (start={protocol['trial_start']})",
        f"- Episodes/arm: {protocol['paired_episodes_per_arm']}",
        "",
        "| Arm | Success | Micro | Task macro |",
        "|---|---:|---:|---:|",
    ]
    for label, stats in report["arm_success"].items():
        lines.append(
            f"| {label} | {stats['successes']}/{stats['trials']} | "
            f"{_pct(stats['success_rate'])} | {_pct(stats['macro_task_success_rate'])} |"
        )
    axes = sorted(
        {
            axis
            for stats in report["arm_success"].values()
            for axis in stats["by_perturbation"]
        }
    )
    lines.extend(
        [
            "",
            "## Perturbation breakdown",
            "",
            "| Arm | Axis | Tasks | Micro | Task macro |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for label, stats in report["arm_success"].items():
        for axis in axes:
            value = stats["by_perturbation"][axis]
            lines.append(
                f"| {label} | {axis} | {value['tasks']} | "
                f"{_pct(value['success_rate'])} | "
                f"{_pct(value['macro_task_success_rate'])} |"
            )
    lines.extend(["", "## Paired comparisons", "", "| Pair | Delta | 95% task-bootstrap CI |", "|---|---:|---:|"])
    for value in report["pairwise"].values():
        metrics = value["overall"]
        low, high = metrics["task_cluster_bootstrap_95ci_delta_pp"]
        lines.append(
            f"| {value['method']} vs {value['reference']} | "
            f"{metrics['delta_percentage_points']:+.2f} pp | [{low:+.2f}, {high:+.2f}] pp |"
        )
        for axis, axis_metrics in value["by_perturbation"].items():
            axis_low, axis_high = axis_metrics[
                "task_cluster_bootstrap_95ci_delta_pp"
            ]
            lines.append(
                f"| ↳ {axis} | {axis_metrics['delta_percentage_points']:+.2f} pp | "
                f"[{axis_low:+.2f}, {axis_high:+.2f}] pp |"
            )
    if report.get("selection") is not None:
        selection = report["selection"]
        lines.extend(
            [
                "",
                "## Screen selection",
                "",
                f"Recommended preliminary weight: **{selection['recommended_weight']:g}** "
                f"(`{selection['recommended_label']}`).",
                "",
                "This is a validation-screen choice; it must not be selected on LIBERO-Pro test results.",
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", action="append", required=True, help="LABEL=RESULT_DIR")
    parser.add_argument("--selection-weight", action="append", default=[], help="LABEL=FLOAT")
    parser.add_argument("--expected-task-file", type=Path, required=True)
    parser.add_argument("--expected-trials", type=int, required=True)
    parser.add_argument("--expected-trial-start", type=int, default=0)
    parser.add_argument("--protocol-name", default="Matched LIBERO policy comparison")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260823)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()

    report = compare(
        arm_dirs=_parse_labelled_path(args.arm),
        expected_task_file=args.expected_task_file,
        expected_trials=args.expected_trials,
        expected_trial_start=args.expected_trial_start,
        selection_weights=_parse_labelled_float(args.selection_weight),
        protocol_name=args.protocol_name,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.output_md.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({"status": "PASS", "output": str(args.output_json), "selection": report["selection"]}, indent=2))


if __name__ == "__main__":
    main()
