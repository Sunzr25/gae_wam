from __future__ import annotations

import json
from pathlib import Path

import yaml

from scripts.analysis.compare_libero_policy_arms import compare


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
    for (suite, task_id), successful_trials in successes.items():
        task_dir = root / suite
        task_dir.mkdir(exist_ok=True)
        trials = [0, 1]
        result = {
            "task_suite": suite,
            "task_id": task_id,
            "task_description": f"task-{suite}-{task_id}",
            "evaluation_seed": 42,
            "total_episodes": 2,
            "successes": len(successful_trials),
            "success_episodes": successful_trials,
            "failure_episodes": [
                trial for trial in trials if trial not in successful_trials
            ],
            "trial_ids": trials,
            "initial_state_fingerprints": [
                f"{suite}-{task_id}-0",
                f"{suite}-{task_id}-1",
            ],
        }
        (task_dir / f"{task_id}_results.json").write_text(
            json.dumps(result), encoding="utf-8"
        )


def test_libero_pro_report_has_axis_breakdown(tmp_path: Path) -> None:
    tasks = [("libero_goal_object", 0), ("libero_goal_env", 0)]
    task_file = tmp_path / "tasks.list"
    task_file.write_text(
        "libero_goal_object,0\nlibero_goal_env,0\n", encoding="utf-8"
    )
    imagewam = tmp_path / "imagewam"
    geoeffect = tmp_path / "geoeffect"
    _write_arm(
        imagewam,
        checkpoint=tmp_path / "imagewam.pt",
        successes={tasks[0]: [0], tasks[1]: []},
    )
    _write_arm(
        geoeffect,
        checkpoint=tmp_path / "geoeffect.pt",
        successes={tasks[0]: [0], tasks[1]: [0, 1]},
    )

    report = compare(
        arm_dirs={"imagewam": imagewam, "geoeffect": geoeffect},
        expected_task_file=task_file,
        expected_trials=2,
        expected_trial_start=0,
        selection_weights={},
        protocol_name="test",
        bootstrap_samples=50,
        bootstrap_seed=7,
    )

    assert set(report["arm_success"]["geoeffect"]["by_perturbation"]) == {
        "environment",
        "object",
    }
    assert (
        report["arm_success"]["geoeffect"]["by_perturbation"]["environment"][
            "success_rate"
        ]
        == 1.0
    )
    paired = report["pairwise"]["imagewam_vs_geoeffect"]
    assert paired["by_perturbation"]["environment"]["delta_percentage_points"] == -100.0
    assert paired["by_perturbation"]["object"]["delta_percentage_points"] == 0.0
