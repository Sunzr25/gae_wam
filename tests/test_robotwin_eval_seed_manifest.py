import importlib.util
import json
from pathlib import Path

import pytest


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "third_party"
    / "RoboTwin"
    / "script"
    / "eval_seed_manifest.py"
)
SPEC = importlib.util.spec_from_file_location("robotwin_eval_seed_manifest", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _manifest(path: Path) -> None:
    payload = {
        "format": MODULE.FORMAT,
        "status": "frozen",
        "task_config": "demo_clean",
        "episodes_per_task": 2,
        "tasks": {
            "open_microwave": {
                "accepted": [
                    {
                        "episode_idx": 0,
                        "seed": 4400000,
                        "instructions": {"unseen": "open the microwave"},
                    },
                    {
                        "episode_idx": 1,
                        "seed": 4400004,
                        "instructions": {"unseen": "pull the microwave door"},
                    },
                ]
            }
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_load_task_records_returns_exact_ordered_seeds(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    _manifest(path)
    records, metadata = MODULE.load_task_records(
        path,
        task_name="open_microwave",
        task_config="demo_clean",
        expected_episodes=2,
        instruction_type="unseen",
    )
    assert [row["seed"] for row in records] == [4400000, 4400004]
    assert [row["episode_idx"] for row in records] == [0, 1]
    assert metadata["sha256"] == MODULE.sha256_file(path)


def test_load_task_records_rejects_duplicate_seed(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    _manifest(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["tasks"]["open_microwave"]["accepted"][1]["seed"] = 4400000
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="repeats seed"):
        MODULE.load_task_records(
            path,
            task_name="open_microwave",
            task_config="demo_clean",
            expected_episodes=2,
            instruction_type="unseen",
        )


def test_load_task_records_rejects_missing_instruction(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    _manifest(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["tasks"]["open_microwave"]["accepted"][0]["instructions"] = {}
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty"):
        MODULE.load_task_records(
            path,
            task_name="open_microwave",
            task_config="demo_clean",
            expected_episodes=2,
            instruction_type="unseen",
        )
