#!/usr/bin/env python3
"""Strict paired ImageWAM versus GeoEffect LIBERO comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

try:
    from .compare_target3d_paired_eval import (
        _aggregate_latency,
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
        _aggregate_latency,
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


def _checkpoint(root: Path) -> str:
    value = _load_json(root / "summary.json").get("ckpt")
    if not value:
        raise ValueError(f"summary.json omits ckpt: {root}")
    return str(Path(str(value)).resolve())


def compare(args: argparse.Namespace) -> dict[str, Any]:
    method_dir = args.method_dir.resolve()
    baseline_dir = args.baseline_dir.resolve()
    expected_tasks = _load_expected_tasks(args.expected_task_file.resolve())
    expected_set = set(expected_tasks)
    results = {
        "method": _load_results(method_dir),
        "baseline": _load_results(baseline_dir),
    }
    for arm, arm_results in results.items():
        if set(arm_results) != expected_set:
            raise ValueError(
                f"{arm} task mismatch: missing={sorted(expected_set - set(arm_results))}, "
                f"extra={sorted(set(arm_results) - expected_set)}"
            )

    model_configs = {
        "method": _load_yaml(method_dir / "model_overrides.yaml"),
        "baseline": _load_yaml(baseline_dir / "model_overrides.yaml"),
    }
    if model_configs["method"] != model_configs["baseline"]:
        raise ValueError("Resolved inference model configs differ between arms")
    model_config = model_configs["method"]
    if bool(model_config.get("mask_enabled", False)):
        raise ValueError("Paired evaluation unexpectedly enables mask policy input")
    effect = model_config.get("geometric_effect", {})
    if isinstance(effect, Mapping) and bool(effect.get("enabled", False)):
        raise ValueError("GeoEffect training heads must be disabled at inference")

    summaries = {
        arm: _load_json(root / "summary.json")
        for arm, root in (("method", method_dir), ("baseline", baseline_dir))
    }
    expected_config = "libero_flux2_klein_4b_base_imagewam"
    for arm, summary in summaries.items():
        if summary.get("config") != expected_config:
            raise ValueError(
                f"{arm} inference config={summary.get('config')!r}, "
                f"expected {expected_config!r}"
            )
    checkpoints = {
        "method": _checkpoint(method_dir),
        "baseline": _checkpoint(baseline_dir),
    }
    if checkpoints["method"] == checkpoints["baseline"]:
        raise ValueError("Method and baseline unexpectedly use the same checkpoint")

    records: list[dict[str, Any]] = []
    expected_trial_ids = list(
        range(args.expected_trial_start, args.expected_trial_start + args.expected_trials)
    )
    for key in expected_tasks:
        method = results["method"][key]
        baseline = results["baseline"][key]
        for arm, result in (("method", method), ("baseline", baseline)):
            if int(result.get("total_episodes", -1)) != args.expected_trials:
                raise ValueError(f"Wrong episode count for {arm}/{_task_label(key)}")
        if method.get("task_description") != baseline.get("task_description"):
            raise ValueError(f"Task descriptions differ for {_task_label(key)}")
        if method.get("evaluation_seed") != baseline.get("evaluation_seed"):
            raise ValueError(f"Evaluation seeds differ for {_task_label(key)}")
        method_ids = _result_trial_ids(
            method,
            trials=args.expected_trials,
            trial_start=args.expected_trial_start,
        )
        baseline_ids = _result_trial_ids(
            baseline,
            trials=args.expected_trials,
            trial_start=args.expected_trial_start,
        )
        if method_ids != expected_trial_ids or baseline_ids != expected_trial_ids:
            raise ValueError(f"Trial ids differ for {_task_label(key)}")
        method_fingerprints = method.get("initial_state_fingerprints")
        baseline_fingerprints = baseline.get("initial_state_fingerprints")
        if (
            not isinstance(method_fingerprints, list)
            or len(method_fingerprints) != args.expected_trials
            or method_fingerprints != baseline_fingerprints
        ):
            raise ValueError(f"Initial states differ for {_task_label(key)}")
        method_vector = _read_success_vector(method, method_ids)
        baseline_vector = _read_success_vector(baseline, baseline_ids)
        for offset, trial_id in enumerate(expected_trial_ids):
            records.append(
                {
                    "task_suite": key[0],
                    "task_id": key[1],
                    "trial": trial_id,
                    "initial_state_fingerprint": method_fingerprints[offset],
                    "on_success": method_vector[offset],
                    "off_success": baseline_vector[offset],
                }
            )

    overall = _paired_metrics(records)
    overall["task_cluster_bootstrap_95ci_delta_pp"] = _cluster_bootstrap_ci(
        records, samples=args.bootstrap_samples, seed=args.bootstrap_seed
    )
    per_suite = {
        suite: _paired_metrics(
            [record for record in records if record["task_suite"] == suite]
        )
        for suite in sorted({key[0] for key in expected_tasks})
    }
    per_task = {
        _task_label(key): _paired_metrics(
            [
                record
                for record in records
                if (record["task_suite"], record["task_id"]) == key
            ]
        )
        for key in expected_tasks
    }
    return {
        "status": "PASS",
        "protocol": {
            "tasks": len(expected_tasks),
            "trials_per_task": args.expected_trials,
            "paired_trials": len(records),
            "trial_start": args.expected_trial_start,
            "initial_state_fingerprints_match": True,
            "evaluation_seeds_match": True,
            "plain_imagewam_inference_both_arms": True,
            "mask_policy_input": False,
            "geoeffect_heads_at_inference": False,
            "checkpoints": checkpoints,
        },
        "overall": overall,
        "per_suite": per_suite,
        "per_task": per_task,
        "runtime": {
            arm: _aggregate_latency(results[arm].values())
            for arm in ("method", "baseline")
        },
        "trials": records,
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    overall = report["overall"]
    ci = overall["task_cluster_bootstrap_95ci_delta_pp"]
    lines = [
        "# Paper-matched GeoEffect vs ImageWAM on LIBERO",
        "",
        "Protocol validation: **PASS**. Both checkpoints were evaluated with the "
        "same plain ImageWAM inference graph and exact paired initial states.",
        "",
        "| Scope | Episodes | GeoEffect | ImageWAM | Delta | GeoEffect only | ImageWAM only |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Overall | {overall['paired_trials']} | {100*overall['on_success_rate']:.2f}% | "
        f"{100*overall['off_success_rate']:.2f}% | {overall['delta_percentage_points']:+.2f} pp | "
        f"{overall['on_only_success']} | {overall['off_only_success']} |",
    ]
    for suite, values in report["per_suite"].items():
        lines.append(
            f"| {suite} | {values['paired_trials']} | {100*values['on_success_rate']:.2f}% | "
            f"{100*values['off_success_rate']:.2f}% | {values['delta_percentage_points']:+.2f} pp | "
            f"{values['on_only_success']} | {values['off_only_success']} |"
        )
    lines.extend(
        [
            "",
            f"Task-bootstrap 95% CI: [{ci[0]:+.2f}, {ci[1]:+.2f}] pp; "
            f"exact paired McNemar p={overall['mcnemar_exact_p']:.4g}.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--expected-task-file", type=Path, required=True)
    parser.add_argument("--expected-trials", type=int, required=True)
    parser.add_argument("--expected-trial-start", type=int, default=0)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    args.output_md.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report["overall"], indent=2))
    print(f"report={args.output_md.resolve()}")


if __name__ == "__main__":
    main()
