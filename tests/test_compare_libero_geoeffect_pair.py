from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from scripts.analysis.compare_libero_geoeffect_pair import compare


def _write_arm(root: Path, checkpoint: Path, successes: list[int]) -> None:
    root.mkdir(parents=True)
    (root / "model_overrides.yaml").write_text(
        yaml.safe_dump({"mask_enabled": False, "backbone": "shared"}),
        encoding="utf-8",
    )
    (root / "summary.json").write_text(
        json.dumps(
            {
                "config": "libero_flux2_klein_4b_base_imagewam",
                "ckpt": str(checkpoint),
            }
        ),
        encoding="utf-8",
    )
    result_dir = root / "libero_10"
    result_dir.mkdir()
    trials = [0, 1]
    result = {
        "task_suite": "libero_10",
        "task_id": 0,
        "task_description": "synthetic task",
        "evaluation_seed": 42,
        "total_episodes": 2,
        "successes": len(successes),
        "success_episodes": successes,
        "failure_episodes": [trial for trial in trials if trial not in successes],
        "trial_ids": trials,
        "initial_state_fingerprints": ["state-0", "state-1"],
        "replan_latency": {"measured": 0, "total_seen": 0},
    }
    (result_dir / "0_results.json").write_text(json.dumps(result), encoding="utf-8")


def test_pair_requires_plain_matched_inference_and_reports_delta(tmp_path: Path) -> None:
    method = tmp_path / "method"
    baseline = tmp_path / "baseline"
    _write_arm(method, tmp_path / "method.pt", [0, 1])
    _write_arm(baseline, tmp_path / "baseline.pt", [0])
    tasks = tmp_path / "tasks.list"
    tasks.write_text("libero_10,0\n", encoding="utf-8")
    report = compare(
        argparse.Namespace(
            method_dir=method,
            baseline_dir=baseline,
            expected_task_file=tasks,
            expected_trials=2,
            expected_trial_start=0,
            bootstrap_samples=100,
            bootstrap_seed=7,
        )
    )
    assert report["status"] == "PASS"
    assert report["protocol"]["plain_imagewam_inference_both_arms"] is True
    assert report["overall"]["delta_percentage_points"] == 50.0
    assert report["overall"]["on_only_success"] == 1
    assert report["overall"]["off_only_success"] == 0
