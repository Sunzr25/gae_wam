from __future__ import annotations

import json

import pytest

from scripts.analysis.aggregate_geobind_oracle_grid import aggregate


TASKS = [
    "beat_block_hammer",
    "handover_block",
    "scan_object",
    "put_object_cabinet",
]
SEEDS = [13, 29, 47]


def _write_grid(root, *, failed: tuple[str, int] | None = None) -> None:
    for task in TASKS:
        for seed in SEEDS:
            passes = failed != (task, seed)
            payload = {
                "contract": {"status": "PASS", "split": {"test_tasks": [task]}},
                "decision": (
                    "GO_ORACLE_SIGNAL_ONE_FOLD"
                    if passes
                    else "NO_GO_ORACLE_SIGNAL"
                ),
                "arms": {
                    "A2_interventional_relation": {
                        "status": "GO" if passes else "NO_GO",
                        "metrics": {
                            "relative_action_error_reduction": 0.1,
                            "response": {"cosine_mean": 0.8},
                        },
                    }
                },
                "comparison": {
                    "representation_go": passes,
                    "interventional_supervision_go": passes,
                },
            }
            (root / f"{task}__optseed{seed}.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )


def test_grid_requires_every_task_and_optimization_seed(tmp_path):
    _write_grid(tmp_path)
    report = aggregate(tmp_path, tasks=TASKS, optimization_seeds=SEEDS)
    assert report["decision"] == "GO_ORACLE_SIGNAL_ALL_FOLDS"
    assert report["completed_fold_count"] == 12
    assert all(
        item["all_optimization_seeds_pass"]
        for item in report["by_task"].values()
    )


def test_grid_reports_no_go_and_missing_fold_fails_closed(tmp_path):
    _write_grid(tmp_path, failed=(TASKS[0], SEEDS[0]))
    report = aggregate(tmp_path, tasks=TASKS, optimization_seeds=SEEDS)
    assert report["decision"] == "NO_GO_ORACLE_SIGNAL_GRID"
    (tmp_path / f"{TASKS[-1]}__optseed{SEEDS[-1]}.json").unlink()
    with pytest.raises(FileNotFoundError, match="missing preregistered fold"):
        aggregate(tmp_path, tasks=TASKS, optimization_seeds=SEEDS)
