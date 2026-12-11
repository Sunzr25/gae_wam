import json
import sys
from pathlib import Path

from scripts.analysis.summarize_robotwin_geoeffect_checkpoint_gate import main


STEPS = [2500, 5000, 7500, 10000, 12500, 15000, 17500, 20000, 22500]


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_checkpoint_gate_selects_terminal_improving_checkpoint(tmp_path, monkeypatch):
    protocol = {
        "format": "robotwin_geoeffect_checkpoint_loss_gate_v1",
        "status": "preregistered_before_first_run",
        "checkpoints": STEPS,
        "validation_loss": {
            "selection_strategy": "uniform_without_replacement",
            "num_samples": 2,
            "selection_seed": 42,
            "noise_repeats": 3,
            "batch_size": 4,
            "model_mode": "eval",
            "required_metrics": [
                "loss_total",
                "loss_action",
                "loss_video",
                "loss_mask",
                "loss_geometric_effect",
            ],
        },
        "endpoint_constraints_relative_to_step_2500": {
            "target_mask_region_rgb_mae_max_ratio": 1.05,
            "rgb_psnr_max_absolute_drop_db": 0.5,
            "cross_view_residual_disagreement_l1_max_ratio": 1.05,
        },
        "action_gate_relative_to_step_2500": {
            "minimum_relative_improvement": 0.02,
            "selection_among_endpoint_eligible": "minimum_loss_action",
        },
        "resume_22500_to_30000_gate": {
            "selected_checkpoint_must_be": 22500,
            "minimum_step_20000_to_22500_action_improvement": 0.005,
            "endpoint_constraints_must_pass": True,
        },
        "guardrails": {"closed_loop_success_used_for_selection": False},
    }
    protocol_path = tmp_path / "protocol.json"
    _write(protocol_path, protocol)

    endpoint_rows = []
    loss_root = tmp_path / "loss"
    for step in STEPS:
        endpoint_rows.append(
            {
                "step": step,
                "rgb_psnr": 20.0,
                "target_mask_region_rgb_mae": 0.1,
                "cross_view_residual_disagreement_l1": 0.2,
            }
        )
        checkpoint = tmp_path / "weights" / f"step_{step:06d}.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(b"checkpoint")
        action = 1.0
        if step == 20000:
            action = 0.98
        elif step == 22500:
            action = 0.97
        _write(
            loss_root / f"step_{step:06d}" / "loss.json",
            {
                "format": "fixed_heldout_training_loss_v1",
                "status": "PASS",
                "checkpoint_step": step,
                "selection_strategy": "uniform_without_replacement",
                "selection_seed": 42,
                "num_samples": 2,
                "batch_size": 4,
                "noise_repeats": 3,
                "model_mode": "eval",
                "dataset_augmentation": {
                    "video_augmentation": None,
                    "condition_frame_augmentation": None,
                },
                "checkpoint": str(checkpoint),
                "heldout_indices": [3, 7],
                "config_sha256": "same-config",
                "aggregate": {
                    "loss_total": 2.0,
                    "loss_action": action,
                    "loss_video": 0.5,
                    "loss_mask": 0.4,
                    "loss_geometric_effect": 0.1,
                },
            },
        )
    endpoint_path = tmp_path / "endpoint.json"
    _write(
        endpoint_path,
        {"status": "PASS", "steps": STEPS, "rows": endpoint_rows},
    )

    output_json = tmp_path / "summary.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "summarize",
            "--protocol",
            str(protocol_path),
            "--loss-root",
            str(loss_root),
            "--endpoint-summary",
            str(endpoint_path),
            "--output-json",
            str(output_json),
            "--output-csv",
            str(tmp_path / "summary.csv"),
            "--output-md",
            str(tmp_path / "SUMMARY.md"),
        ],
    )
    assert main() == 0
    result = json.loads(output_json.read_text(encoding="utf-8"))
    assert result["checkpoint_gate"]["decision"] == "GO"
    assert result["checkpoint_gate"]["selected_step"] == 22500
    assert result["resume_22500_to_30000"]["decision"] == "GO"

