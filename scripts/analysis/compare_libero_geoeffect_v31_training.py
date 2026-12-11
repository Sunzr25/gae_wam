#!/usr/bin/env python3
"""Compare effect learning in V1, V3 hard-off, and V3.1 coupling schedules."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any


TRAIN_START_RE = re.compile(r"epoch=(\d+)\s+step=(\d+)/(\d+)")
METRIC_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9_./-]*)="
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)

FINAL_METRICS = {
    "edit_to_teacher": (
        "geometric_effect/geo_edit_to_teacher",
        "geometric_effect/loss/edit_teacher",
    ),
    "action_to_teacher": (
        "geometric_effect/geo_action_to_teacher",
        "geometric_effect/loss/action_teacher",
    ),
    "geo_2d_edit": ("geometric_effect/geo_2d_edit",),
    "geo_2d_action": ("geometric_effect/geo_2d_action",),
    "geo_3d_edit": ("geometric_effect/geo_3d_edit",),
    "geo_3d_action": ("geometric_effect/geo_3d_action",),
    "matched_vs_shuffled_action_gap": (
        "geometric_effect/shuffled_action_error_gap",
    ),
    "edit_action_disagreement": (
        "geometric_effect/edit_action_disagreement_monitor",
        "geometric_effect/edit_action_abs_disagreement",
    ),
    "three_d_valid_ratio": (
        "geometric_effect/3d_valid_ratio",
        "geometric_effect/teacher/three_d_pair_valid_fraction",
    ),
    "three_d_effective_weight": (
        "geometric_effect/effective_3d_anchor_weight",
        "geometric_effect/effective_weight_3d",
        "geometric_effect/three_d_weight_sum",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1-log", type=Path, required=True)
    parser.add_argument("--v3-log", type=Path, required=True)
    parser.add_argument("--v31-log", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--final-window", type=int, default=1000)
    return parser.parse_args()


def parse_training_log(path: Path) -> list[dict[str, float]]:
    records: list[dict[str, float]] = []
    block: list[str] | None = None
    step = max_steps = None

    def flush() -> None:
        nonlocal block, step, max_steps
        if block is None or step is None or max_steps is None:
            block = None
            return
        compact = "".join("".join(block).split())
        record = {"step": float(step), "max_steps": float(max_steps)}
        for key, raw in METRIC_RE.findall(compact):
            if key not in {"epoch", "step"}:
                record[key] = float(raw)
        records.append(record)
        block = None

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = TRAIN_START_RE.search(line)
            if match:
                flush()
                _, raw_step, raw_max = match.groups()
                step, max_steps = int(raw_step), int(raw_max)
                block = [line[line.index("epoch=") :]]
            elif block is not None:
                if "rank-wise" in line:
                    flush()
                else:
                    block.append(line)
    flush()
    if not records:
        raise RuntimeError(f"No training records found in {path}")


    deduplicated = {int(record["step"]): record for record in records}
    return [deduplicated[key] for key in sorted(deduplicated)]


def first_present(record: dict[str, float], names: tuple[str, ...]) -> float | None:
    for name in names:
        value = record.get(name)
        if value is not None and math.isfinite(value):
            return value
    return None


def window_mean(
    records: list[dict[str, float]], names: tuple[str, ...], start: int
) -> float | None:
    values = [
        value
        for record in records
        if int(record["step"]) >= start
        for value in [first_present(record, names)]
        if value is not None
    ]
    return None if not values else sum(values) / len(values)


def offline_exposure(records: list[dict[str, float]]) -> dict[str, float | str]:
    nominal = head = backbone = 0.0
    previous_step = 0
    for record in records:
        step = int(record["step"])
        interval = max(step - previous_step, 0)
        previous_step = step
        weight = record.get(
            "geometric_effect/geo_loss_weight",
            record.get("geometric_effect/loss_weight", 0.0),
        )
        alpha = record.get(
            "geometric_effect/geo_backbone_coupling_alpha", 1.0
        )
        global_lr = record.get(
            "geometric_effect/global_lr", record.get("lr", 0.0)
        )
        effect_lr = record.get(
            "geometric_effect/effect_head_lr", global_lr
        )
        nominal += interval * weight
        head += interval * effect_lr * weight
        backbone += interval * global_lr * weight * alpha


    final = records[-1]
    exact_names = (
        "geometric_effect/geo_nominal_exposure",
        "geometric_effect/geo_lr_weighted_head_exposure",
        "geometric_effect/geo_lr_weighted_backbone_exposure",
    )
    if all(name in final for name in exact_names):
        return {
            "nominal": final[exact_names[0]],
            "lr_weighted_head": final[exact_names[1]],
            "lr_weighted_backbone": final[exact_names[2]],
            "source": "exact_trainer_accumulator",
        }
    return {
        "nominal": nominal,
        "lr_weighted_head": head,
        "lr_weighted_backbone": backbone,
        "source": "offline_logged_step_integral",
    }


def summarize(
    name: str,
    path: Path,
    records: list[dict[str, float]],
    final_window: int,
) -> dict[str, Any]:
    final_step = int(records[-1]["step"])
    start = max(final_step - int(final_window), 0)
    return {
        "name": name,
        "log": str(path),
        "observed_step": final_step,
        "expected_step": int(records[-1]["max_steps"]),
        "final_window_start": start,
        "final_window_metrics": {
            output_name: window_mean(records, candidates, start)
            for output_name, candidates in FINAL_METRICS.items()
        },
        "exposure": offline_exposure(records),
    }


def markdown(summary: dict[str, dict[str, Any]]) -> str:
    columns = list(summary)
    lines = [
        "# GeoEffect V1 / V3 / V3.1 training comparison",
        "",
        "| Metric | " + " | ".join(columns) + " |",
        "|---|" + "---:|" * len(columns),
    ]
    for metric in FINAL_METRICS:
        cells = []
        for name in columns:
            value = summary[name]["final_window_metrics"][metric]
            cells.append("n/a" if value is None else f"{value:.6g}")
        lines.append(f"| {metric} | " + " | ".join(cells) + " |")
    for metric in ("nominal", "lr_weighted_head", "lr_weighted_backbone"):
        cells = [f"{summary[name]['exposure'][metric]:.8g}" for name in columns]
        lines.append(f"| exposure/{metric} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "Exposure source is exact for V3.1 when cumulative trainer metrics "
            "are present; historical V1/V3 values are integrated over logged "
            "optimizer-step intervals.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    paths = {
        "V1 from-start": args.v1_log,
        "V3 hard-off staged": args.v3_log,
        "V3.1 gradient-coupling": args.v31_log,
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing logs: {missing}")
    result = {
        name: summarize(
            name,
            path,
            parse_training_log(path),
            args.final_window,
        )
        for name, path in paths.items()
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "summary.md").write_text(
        markdown(result), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
