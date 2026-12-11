import json

import pytest

from scripts.analysis.compare_robotwin_geoproof_closed_loop import compare


TASKS = [
    "adjust_bottle",
    "beat_block_hammer",
    "handover_block",
    "open_microwave",
    "scan_object",
]


def _summary(path, rates):
    payload = {
        "contract": {
            "checkpoint": f"/fake/{path.stem}.pt",
            "seed": 42,
            "eval_num_episodes": 5,
            "instruction_type": "unseen",
            "action_horizon": 16,
            "replan_steps": 16,
            "num_inference_steps": 10,
            "robotwin_camera_layout": "compact_288x256",
            "task_configs": {"clean": "demo_clean"},
        },
        "phases": ["clean"],
        "per_task": [
            {
                "task_name": task,
                "clean_success_rate": rate,
                "random_success_rate": None,
            }
            for task, rate in zip(TASKS, rates, strict=True)
        ],
        "overall": {
            "clean_mean_success_rate": sum(rates) / len(rates),
            "random_mean_success_rate": None,
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_fourway_closed_loop_comparison_preserves_matched_contract(tmp_path):
    protocol = {
        "dataset": {"task_names": TASKS},
        "closed_loop_screen": {
            "phase": "clean",
            "episodes_per_task": 5,
            "seed": 42,
            "action_horizon": 16,
            "replan_steps": 16,
            "num_inference_steps": 10,
        },
    }
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
    paths = {name: tmp_path / f"{name}.json" for name in (
        "imagewam",
        "mask_imagewam",
        "target3d_v54_imagewam",
        "geoalign_imagewam",
    )}
    _summary(paths["imagewam"], [0.2] * 5)
    _summary(paths["mask_imagewam"], [0.4] * 5)
    _summary(paths["target3d_v54_imagewam"], [0.6] * 5)
    _summary(paths["geoalign_imagewam"], [0.8] * 5)

    report = compare(protocol_path=protocol_path, paths=paths)

    assert report["status"] == "COMPLETE"
    assert report["comparisons"]["mask_vs_imagewam"]["mean_success_delta"] == pytest.approx(0.2)
    assert report["comparisons"]["target3d_v54_vs_mask"]["mean_success_delta"] == pytest.approx(0.2)
    assert report["comparisons"]["geoalign_vs_mask"]["mean_success_delta"] == pytest.approx(0.4)
