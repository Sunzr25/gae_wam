#!/usr/bin/env python3
"""Audit fixed-loss reports and combine them with endpoint constraints."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--loss-root", type=Path, required=True)
    parser.add_argument("--endpoint-summary", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    return parser.parse_args()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def _finite(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Expected numeric {name}, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Non-finite {name}: {result}")
    return result


def main() -> int:
    args = parse_args()
    protocol = _read(args.protocol)
    if protocol.get("format") != "robotwin_geoeffect_checkpoint_loss_gate_v1":
        raise ValueError("Unexpected checkpoint-loss protocol format.")
    if protocol.get("status") != "preregistered_before_first_run":
        raise ValueError("Checkpoint-loss protocol is not preregistered.")
    steps = [int(value) for value in protocol["checkpoints"]]
    loss_contract = protocol["validation_loss"]
    required = [str(value) for value in loss_contract["required_metrics"]]

    endpoint_summary = _read(args.endpoint_summary)
    if endpoint_summary.get("status") != "PASS":
        raise ValueError("Endpoint checkpoint sweep did not pass its audit.")
    if [int(value) for value in endpoint_summary.get("steps", [])] != steps:
        raise ValueError("Endpoint and loss checkpoint grids differ.")
    endpoint_by_step = {
        int(row["step"]): row for row in endpoint_summary.get("rows", [])
    }
    if set(endpoint_by_step) != set(steps):
        raise ValueError("Endpoint summary is missing one or more checkpoints.")

    reference_indices: list[int] | None = None
    reference_config_sha: str | None = None
    rows: list[dict[str, Any]] = []
    for step in steps:
        report_path = args.loss_root / f"step_{step:06d}" / "loss.json"
        report = _read(report_path)
        if report.get("format") != "fixed_heldout_training_loss_v1" or report.get("status") != "PASS":
            raise ValueError(f"Invalid fixed-loss report: {report_path}")
        exact_fields = {
            "checkpoint_step": step,
            "selection_strategy": loss_contract["selection_strategy"],
            "selection_seed": loss_contract["selection_seed"],
            "num_samples": loss_contract["num_samples"],
            "batch_size": loss_contract["batch_size"],
            "noise_repeats": loss_contract["noise_repeats"],
            "model_mode": loss_contract["model_mode"],
        }
        for name, expected in exact_fields.items():
            if report.get(name) != expected:
                raise ValueError(
                    f"Fixed-loss contract mismatch for {name} in {report_path}: "
                    f"{report.get(name)!r} != {expected!r}"
                )
        if any(value is not None for value in report.get("dataset_augmentation", {}).values()):
            raise ValueError(f"Validation augmentation was active in {report_path}")
        checkpoint = Path(str(report.get("checkpoint", "")))
        if checkpoint.name != f"step_{step:06d}.pt" or not checkpoint.is_file():
            raise ValueError(f"Checkpoint provenance mismatch in {report_path}")
        indices = [int(value) for value in report.get("heldout_indices", [])]
        if len(indices) != int(loss_contract["num_samples"]):
            raise ValueError(f"Held-out index count mismatch in {report_path}")
        if reference_indices is None:
            reference_indices = indices
        elif indices != reference_indices:
            raise ValueError(f"Held-out indices differ at step {step}")
        config_sha = str(report.get("config_sha256", ""))
        if reference_config_sha is None:
            reference_config_sha = config_sha
        elif config_sha != reference_config_sha:
            raise ValueError(f"Resolved config differs at step {step}")

        aggregate = report.get("aggregate")
        if not isinstance(aggregate, dict):
            raise TypeError(f"Missing aggregate metrics in {report_path}")
        row: dict[str, Any] = {
            "step": step,
            "report": str(report_path.resolve()),
            "checkpoint": str(checkpoint.resolve()),
        }
        for metric in required:
            row[metric] = _finite(aggregate.get(metric), name=f"{step}/{metric}")
        endpoint = endpoint_by_step[step]
        for metric in (
            "rgb_psnr",
            "target_mask_region_rgb_mae",
            "cross_view_residual_disagreement_l1",
        ):
            row[metric] = _finite(endpoint.get(metric), name=f"{step}/{metric}")
        rows.append(row)

    baseline = rows[0]
    endpoint_gate = protocol["endpoint_constraints_relative_to_step_2500"]
    action_gate = protocol["action_gate_relative_to_step_2500"]
    for row in rows:
        row["action_relative_improvement_vs_2500"] = (
            baseline["loss_action"] - row["loss_action"]
        ) / baseline["loss_action"]
        row["target_mae_ratio_vs_2500"] = (
            row["target_mask_region_rgb_mae"]
            / baseline["target_mask_region_rgb_mae"]
        )
        row["rgb_psnr_drop_vs_2500_db"] = (
            baseline["rgb_psnr"] - row["rgb_psnr"]
        )
        row["cross_view_residual_ratio_vs_2500"] = (
            row["cross_view_residual_disagreement_l1"]
            / baseline["cross_view_residual_disagreement_l1"]
        )
        row["endpoint_gate_pass"] = bool(
            row["target_mae_ratio_vs_2500"]
            <= float(endpoint_gate["target_mask_region_rgb_mae_max_ratio"])
            and row["rgb_psnr_drop_vs_2500_db"]
            <= float(endpoint_gate["rgb_psnr_max_absolute_drop_db"])
            and row["cross_view_residual_ratio_vs_2500"]
            <= float(
                endpoint_gate[
                    "cross_view_residual_disagreement_l1_max_ratio"
                ]
            )
        )
        row["action_gate_pass"] = bool(
            row["action_relative_improvement_vs_2500"]
            >= float(action_gate["minimum_relative_improvement"])
        )
        row["checkpoint_gate_pass"] = bool(
            row["endpoint_gate_pass"] and row["action_gate_pass"]
        )

    eligible = [row for row in rows if row["checkpoint_gate_pass"]]
    selected = min(eligible, key=lambda row: row["loss_action"]) if eligible else rows[0]
    row_by_step = {int(row["step"]): row for row in rows}
    resume_contract = protocol["resume_22500_to_30000_gate"]
    action_improvement_20k_to_22500 = (
        row_by_step[20000]["loss_action"] - row_by_step[22500]["loss_action"]
    ) / row_by_step[20000]["loss_action"]
    resume_go = bool(
        eligible
        and int(selected["step"])
        == int(resume_contract["selected_checkpoint_must_be"])
        and row_by_step[22500]["endpoint_gate_pass"]
        and action_improvement_20k_to_22500
        >= float(
            resume_contract[
                "minimum_step_20000_to_22500_action_improvement"
            ]
        )
    )

    output = {
        "format": "robotwin_geoeffect_checkpoint_gate_summary_v1",
        "status": "PASS",
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
        "endpoint_summary": str(args.endpoint_summary.resolve()),
        "identical_heldout_indices": True,
        "heldout_indices": reference_indices,
        "resolved_config_sha256": reference_config_sha,
        "rows": rows,
        "checkpoint_gate": {
            "decision": "GO" if eligible else "NO_GO",
            "selected_step": int(selected["step"]),
            "reason": (
                "At least one longer checkpoint improves held-out action loss while satisfying all endpoint constraints."
                if eligible
                else "No longer checkpoint met both the preregistered action-improvement and endpoint-preservation constraints."
            ),
        },
        "resume_22500_to_30000": {
            "decision": "GO" if resume_go else "NO_GO",
            "action_improvement_20000_to_22500": action_improvement_20k_to_22500,
            "reason": (
                "Step 22500 is selected and still improves action loss with endpoint constraints satisfied."
                if resume_go
                else "The preregistered terminal-slope and/or endpoint conditions do not authorize another 7500 five-task steps."
            ),
        },
        "scope_guard": protocol["guardrails"],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    fieldnames = list(rows[0])
    with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# RoboTwin GeoEffect checkpoint gate",
        "",
        f"- Checkpoint gate: **{output['checkpoint_gate']['decision']}**",
        f"- Selected diagnostic checkpoint: **step {selected['step']:,}**",
        f"- Resume 22.5k→30k: **{output['resume_22500_to_30000']['decision']}**",
        "- Scope: five-task validation diagnostic only; closed-loop success was not used for selection.",
        "",
        "| Step | Action loss ↓ | Δ action vs 2.5k ↑ | PSNR ↑ | Target MAE ↓ | Endpoint gate | Joint gate |",
        "|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['step']:,} | {row['loss_action']:.7f} | "
            f"{100.0 * row['action_relative_improvement_vs_2500']:+.2f}% | "
            f"{row['rgb_psnr']:.3f} | {row['target_mask_region_rgb_mae']:.5f} | "
            f"{'PASS' if row['endpoint_gate_pass'] else 'FAIL'} | "
            f"{'PASS' if row['checkpoint_gate_pass'] else 'FAIL'} |"
        )
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "PASS",
                "checkpoint_gate": output["checkpoint_gate"],
                "resume_22500_to_30000": output["resume_22500_to_30000"],
                "output": str(args.output_json.resolve()),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
