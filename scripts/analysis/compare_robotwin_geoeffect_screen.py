#!/usr/bin/env python3
"""Compare one GeoEffect RoboTwin screen with its matched Mask baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _rates(report: dict[str, Any], *, name: str) -> dict[str, float]:
    if report.get("phases") != ["clean"]:
        raise ValueError(f"{name} must contain only the clean phase.")
    rows = report.get("per_task")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{name} has no per_task rows.")
    output: dict[str, float] = {}
    for row in rows:
        task = str(row.get("task_name"))
        value = row.get("clean_success_rate")
        if not task or value is None or not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"{name} contains an invalid task row: {row}")
        output[task] = float(value)
    return output


def compare(baseline_path: Path, candidate_path: Path) -> dict[str, Any]:
    baseline = _load(baseline_path)
    candidate = _load(candidate_path)
    baseline_contract = dict(baseline.get("contract", {}))
    candidate_contract = dict(candidate.get("contract", {}))
    baseline_contract.pop("checkpoint", None)
    candidate_contract.pop("checkpoint", None)
    if baseline_contract != candidate_contract:
        raise ValueError(
            "Baseline/candidate closed-loop contracts differ: "
            f"baseline={baseline_contract}, candidate={candidate_contract}"
        )
    baseline_rates = _rates(baseline, name="baseline")
    candidate_rates = _rates(candidate, name="candidate")
    if list(baseline_rates) != list(candidate_rates):
        raise ValueError("Baseline/candidate task order differs.")
    per_task_delta = {
        task: candidate_rates[task] - baseline_rates[task]
        for task in baseline_rates
    }
    return {
        "format": "robotwin_geoeffect_screen_comparison_v1",
        "status": "COMPLETE",
        "screening_only": True,
        "baseline": str(baseline_path.resolve()),
        "candidate": str(candidate_path.resolve()),
        "contract": baseline_contract,
        "rates": {
            "mask_imagewam": baseline_rates,
            "geoeffect_imagewam": candidate_rates,
        },
        "comparison": {
            "mean_success_baseline": sum(baseline_rates.values())
            / len(baseline_rates),
            "mean_success_candidate": sum(candidate_rates.values())
            / len(candidate_rates),
            "mean_success_delta": sum(per_task_delta.values())
            / len(per_task_delta),
            "per_task_delta": per_task_delta,
            "tasks_improved": sum(v > 0 for v in per_task_delta.values()),
            "tasks_tied": sum(v == 0 for v in per_task_delta.values()),
            "tasks_worse": sum(v < 0 for v in per_task_delta.values()),
        },
        "warning": (
            "Five episodes per task are a mechanism screen, not final benchmark "
            "statistics. Candidate seeds must also be audited for exact pairing."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.baseline, args.candidate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
