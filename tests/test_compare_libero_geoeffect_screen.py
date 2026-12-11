from __future__ import annotations

import json
from pathlib import Path

import yaml

from scripts.analysis.compare_libero_geoeffect_screen import compare_screen


def _write_arm(
    root: Path,
    *,
    checkpoint: Path,
    successes: dict[tuple[str, int], list[int]],
) -> None:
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
    for task, task_successes in successes.items():
        suite, task_id = task
        task_dir = root / suite
        task_dir.mkdir(exist_ok=True)
        trials = [25, 26]
        result = {
            "task_suite": suite,
            "task_id": task_id,
            "task_description": f"task-{suite}-{task_id}",
            "evaluation_seed": 42,
            "total_episodes": 2,
            "successes": len(task_successes),
            "success_episodes": task_successes,
            "failure_episodes": [trial for trial in trials if trial not in task_successes],
            "trial_ids": trials,
            "initial_state_fingerprints": [f"{suite}-{task_id}-25", f"{suite}-{task_id}-26"],
        }
        (task_dir / f"{task_id}_results.json").write_text(
            json.dumps(result), encoding="utf-8"
        )


def test_three_arm_screen_is_paired_and_attributes_3d_increment(tmp_path: Path) -> None:
    task_file = tmp_path / "tasks.list"
    task_file.write_text("libero_10,2\nlibero_spatial,0\n", encoding="utf-8")
    task_keys = [("libero_10", 2), ("libero_spatial", 0)]
    arms = {
        "imagewam": tmp_path / "imagewam",
        "geoeffect_2d": tmp_path / "geoeffect_2d",
        "geoeffect_2d3d": tmp_path / "geoeffect_2d3d",
    }
    _write_arm(
        arms["imagewam"],
        checkpoint=tmp_path / "imagewam.pt",
        successes={task_keys[0]: [25], task_keys[1]: [25]},
    )
    _write_arm(
        arms["geoeffect_2d"],
        checkpoint=tmp_path / "geoeffect_2d.pt",
        successes={task_keys[0]: [25, 26], task_keys[1]: [25]},
    )
    _write_arm(
        arms["geoeffect_2d3d"],
        checkpoint=tmp_path / "geoeffect_2d3d.pt",
        successes={task_keys[0]: [25, 26], task_keys[1]: [25, 26]},
    )

    report = compare_screen(
        arm_dirs=arms,
        expected_task_file=task_file,
        expected_trials=2,
        expected_trial_start=25,
        bootstrap_samples=100,
        bootstrap_seed=7,
    )

    assert report["status"] == "PASS"
    assert report["protocol"]["mask_policy_input"] is False
    assert report["protocol"]["geoeffect_teacher_at_inference"] is False
    assert report["arm_success"]["imagewam"]["successes"] == 2
    assert report["arm_success"]["geoeffect_2d"]["successes"] == 3
    assert report["arm_success"]["geoeffect_2d3d"]["successes"] == 4
    incremental = report["comparisons"]["geoeffect_2d3d_vs_geoeffect_2d"]["overall"]
    assert incremental["delta_percentage_points"] == 25.0
    assert incremental["on_only_success"] == 1
    assert incremental["off_only_success"] == 0
