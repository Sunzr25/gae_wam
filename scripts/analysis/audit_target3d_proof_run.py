#!/usr/bin/env python3
"""Audit whether a Target3D-Proof run activates its intended causal path."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path


TRAIN_START_RE = re.compile(r"epoch=(\d+)\s+step=(\d+)/(\d+)")
METRIC_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9_./-]*)="
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)


def record_window_steps(record: dict[str, float]) -> int:
    """Return how many optimizer steps a log record actually summarizes."""

    raw = record.get("window_steps", 1.0)
    if not math.isfinite(raw) or raw <= 0 or not float(raw).is_integer():
        raise ValueError(
            f"Invalid window_steps={raw!r} at training step "
            f"{int(record.get('step', -1))}."
        )
    return int(raw)


def parse_log(path: Path) -> list[dict[str, float]]:
    records: list[dict[str, float]] = []
    block: list[str] | None = None
    step = max_steps = 0

    def flush() -> None:
        nonlocal block
        if block is None:
            return
        compact = "".join("".join(block).split())
        record: dict[str, float] = {
            "step": float(step),
            "max_steps": float(max_steps),
        }
        for key, value in METRIC_RE.findall(compact):
            if key not in {"epoch", "step"}:
                record[key] = float(value)
        records.append(record)
        block = None

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = TRAIN_START_RE.search(line)
            if match:
                flush()
                step = int(match.group(2))
                max_steps = int(match.group(3))
                block = [line[line.index("epoch=") :]]
            elif block is not None:
                if "rank-wise" in line:
                    flush()
                else:
                    block.append(line)
    flush()
    steps: dict[int, list[int]] = {}
    for index, record in enumerate(records):
        steps.setdefault(int(record["step"]), []).append(index)


        record_window_steps(record)
    duplicates = {
        step: indices for step, indices in steps.items() if len(indices) > 1
    }
    if duplicates:
        detail = ", ".join(
            f"step {step} ({len(indices)} records)"
            for step, indices in sorted(duplicates.items())
        )
        raise ValueError(
            "Duplicate training steps detected in launcher log; refusing to "
            f"silently overwrite records: {detail}."
        )
    return sorted(records, key=lambda record: int(record["step"]))


def window(
    records: list[dict[str, float]],
    *,
    end_step: int | None = None,
    tail: int = 50,
) -> list[dict[str, float]]:
    selected = records
    if end_step is not None:
        selected = [
            record for record in selected if record["step"] <= end_step
        ]
    return selected[-tail:]


def window_by_optimizer_steps(
    records: list[dict[str, float]],
    *,
    target_steps: int,
    end_step: int | None = None,
) -> list[dict[str, float]]:
    """Select a terminal window using producer-declared step coverage."""

    if target_steps <= 0:
        raise ValueError("target_steps must be positive.")
    selected = records
    if end_step is not None:
        selected = [
            record for record in selected if record["step"] <= end_step
        ]
    result: list[dict[str, float]] = []
    covered_steps = 0
    for record in reversed(selected):
        result.append(record)
        covered_steps += record_window_steps(record)
        if covered_steps >= target_steps:
            break
    result.reverse()
    return result


def mean(records: list[dict[str, float]], key: str) -> float | None:
    values = [
        (record[key], record_window_steps(record))
        for record in records
        if key in record and math.isfinite(record[key])
    ]
    if not values:
        return None
    denominator = sum(weight for _, weight in values)
    return sum(value * weight for value, weight in values) / denominator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--baseline-log", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    records = parse_log(args.log)
    if not records:
        raise SystemExit(f"No training records found: {args.log}")
    first = window(records, end_step=500)
    tail = window(records, tail=100)
    last_step = int(records[-1]["step"])
    checks: list[dict[str, object]] = []

    def check(
        name: str,
        value: float | None,
        predicate,
        expectation: str,
        *,
        required_after: int = 0,
    ) -> None:
        if last_step < required_after:
            status = "pending"
        elif value is None or not math.isfinite(value):
            status = "fail"
        else:
            status = "pass" if predicate(value) else "warn"
        checks.append(
            {
                "name": name,
                "status": status,
                "value": value,
                "expectation": expectation,
            }
        )

    check(
        "initial_gate_active",
        mean(first, "target/gate_abs_mean"),
        lambda value: 0.01 <= value <= 0.10,
        "0.01 <= mean gate <= 0.10",
    )
    check(
        "explicit_geometry_present",
        mean(first, "target/geometry_embedding_norm"),
        lambda value: value > 0,
        "geometry embedding norm > 0",
    )
    check(
        "teacher_forcing_initial",
        mean(first, "target/teacher_forcing_ratio"),
        lambda value: value >= 0.9,
        "teacher forcing >= 0.9 before step 500",
    )
    check(
        "teacher_forcing_released",
        mean(tail, "target/teacher_forcing_ratio"),
        lambda value: value <= 0.1,
        "teacher forcing <= 0.1 after step 5500",
        required_after=5500,
    )
    initial_attention = mean(first, "target/attention_foreground_mass")
    tail_attention = mean(tail, "target/attention_foreground_mass")
    attention_ratio = (
        None
        if initial_attention is None or tail_attention is None
        else tail_attention / max(initial_attention, 1e-6)
    )
    check(
        "attention_learns_foreground",
        attention_ratio,
        lambda value: value >= 1.5,
        "tail/initial foreground mass >= 1.5",
        required_after=2000,
    )
    check(
        "reference_near_mask",
        mean(tail, "target/mask_near_reference_fraction"),
        lambda value: value >= 0.70,
        "mask-near reference fraction >= 0.70",
        required_after=2000,
    )
    check(
        "target_gate_noncollapsed",
        mean(tail, "target/gate_abs_mean"),
        lambda value: 0.005 <= value <= 0.20,
        "0.005 <= tail gate <= 0.20",
        required_after=2000,
    )
    check(
        "trust_region_not_saturated",
        mean(tail, "target/trust_region_saturation_fraction"),
        lambda value: value <= 0.35,
        "trust-region saturation <= 0.35",
        required_after=2000,
    )

    if args.baseline_log is not None:
        baseline = parse_log(args.baseline_log)
        baseline_last_step = int(baseline[-1]["step"]) if baseline else 0
        if baseline_last_step < int(0.9 * last_step):
            checks.append(
                {
                    "name": "action_loss_vs_baseline",
                    "status": "pending",
                    "value": None,
                    "expectation": (
                        "matched baseline must reach a comparable training "
                        f"budget; observed step {baseline_last_step} vs proof "
                        f"step {last_step}"
                    ),
                }
            )
        else:
            baseline_action = mean(window(baseline, tail=100), "loss_action")
            proof_action = mean(tail, "loss_action")
            ratio = (
                None
                if baseline_action is None or proof_action is None
                else proof_action / max(baseline_action, 1e-8)
            )
            check(
                "action_loss_vs_baseline",
                ratio,
                lambda value: value <= 1.15,
                "proof/baseline tail action loss <= 1.15",
                required_after=5000,
            )

    statuses = [entry["status"] for entry in checks]
    summary = {
        "log": str(args.log.resolve()),
        "records": len(records),
        "last_step": last_step,
        "status": (
            "fail"
            if "fail" in statuses
            else "warn"
            if "warn" in statuses
            else "pending"
            if "pending" in statuses
            else "pass"
        ),
        "checks": checks,
    }
    payload = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    if args.strict and summary["status"] in {"fail", "warn"}:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
