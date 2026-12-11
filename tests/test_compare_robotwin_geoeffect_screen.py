import json
from pathlib import Path

import pytest

from scripts.analysis.compare_robotwin_geoeffect_screen import compare


def _summary(path: Path, rates, checkpoint):
    payload = {
        "contract": {
            "checkpoint": checkpoint,
            "seed": 42,
            "eval_num_episodes": 5,
            "action_horizon": 16,
        },
        "phases": ["clean"],
        "per_task": [
            {
                "task_name": task,
                "clean_success_rate": rate,
                "random_success_rate": None,
            }
            for task, rate in rates.items()
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_geoeffect_screen_comparison_is_contract_matched(tmp_path):
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _summary(baseline, {"a": 0.6, "b": 0.8}, "a.pt")
    _summary(candidate, {"a": 0.8, "b": 0.8}, "b.pt")
    report = compare(baseline, candidate)
    assert report["comparison"]["mean_success_delta"] == pytest.approx(0.1)
    assert report["comparison"]["tasks_improved"] == 1
    assert report["comparison"]["tasks_tied"] == 1


def test_geoeffect_screen_rejects_contract_drift(tmp_path):
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _summary(baseline, {"a": 0.6}, "a.pt")
    _summary(candidate, {"a": 0.8}, "b.pt")
    payload = json.loads(candidate.read_text())
    payload["contract"]["seed"] = 7
    candidate.write_text(json.dumps(payload))
    try:
        compare(baseline, candidate)
    except ValueError as error:
        assert "contracts differ" in str(error)
    else:
        raise AssertionError("comparison must reject a mismatched protocol")
