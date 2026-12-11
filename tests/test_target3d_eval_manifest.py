from __future__ import annotations

import json
from pathlib import Path

from scripts.analysis.target3d_eval_manifest import (
    checkpoint_fingerprint,
    inspect_libero_results,
    write_run_status,
)


def _write_task_file(path: Path) -> None:
    path.write_text("suite_a,0\nsuite_b,1\n", encoding="utf-8")


def _write_summary(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(
        json.dumps({"failed_tasks": []}), encoding="utf-8"
    )


def _write_result(
    root: Path,
    *,
    suite: str,
    task_id: int,
    action_mode: str,
    checkpoint_id: str,
    with_diagnostics: bool = True,
) -> None:
    output = root / suite / f"gpu0_task{task_id}_results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    value = {
        "task_suite": suite,
        "task_id": task_id,
        "trial_ids": [3, 4],
        "success_episodes": [3],
        "failure_episodes": [4],
        "initial_state_fingerprints": [f"{suite}-3", f"{suite}-4"],
        "action_mode": action_mode,
        "checkpoint_fingerprint": checkpoint_id,
    }
    if with_diagnostics:
        value["episode_target3d_diagnostics"] = [{}, {}]
    output.write_text(json.dumps(value), encoding="utf-8")


def test_checkpoint_sampled_fingerprint_is_stable_and_content_sensitive(tmp_path: Path):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"a" * (3 * 1024 * 1024))
    first = checkpoint_fingerprint(checkpoint)
    second = checkpoint_fingerprint(checkpoint)
    assert first == second
    assert first["algorithm"] == "sha256-sampled-v1"
    assert first["id"].startswith("sha256-sampled-v1:")

    with checkpoint.open("r+b") as handle:
        handle.seek(checkpoint.stat().st_size // 2)
        handle.write(b"changed")
    changed = checkpoint_fingerprint(checkpoint)
    assert changed["id"] != first["id"]


def test_libero_result_audit_requires_complete_trials_and_provenance(tmp_path: Path):
    task_file = tmp_path / "tasks.list"
    result_dir = tmp_path / "results"
    _write_task_file(task_file)
    _write_summary(result_dir)
    _write_result(
        result_dir,
        suite="suite_a",
        task_id=0,
        action_mode="current",
        checkpoint_id="sampled:abc",
    )

    partial = inspect_libero_results(
        result_dir=result_dir,
        task_file=task_file,
        num_trials=2,
        trial_start=3,
        expected_task_count=2,
        require_target_diagnostics=True,
        expected_action_mode="current",
        expected_checkpoint_fingerprint="sampled:abc",
    )
    assert partial["complete"] is False
    assert partial["completed_episodes"] == 2
    assert partial["expected_episodes"] == 4
    assert any("missing task results" in error for error in partial["errors"])

    _write_result(
        result_dir,
        suite="suite_b",
        task_id=1,
        action_mode="future",
        checkpoint_id="sampled:abc",
    )
    mislabeled = inspect_libero_results(
        result_dir=result_dir,
        task_file=task_file,
        num_trials=2,
        trial_start=3,
        require_target_diagnostics=True,
        expected_action_mode="current",
        expected_checkpoint_fingerprint="sampled:abc",
    )
    assert mislabeled["complete"] is False
    assert any("action_mode='future'" in error for error in mislabeled["errors"])

    _write_result(
        result_dir,
        suite="suite_b",
        task_id=1,
        action_mode="current",
        checkpoint_id="sampled:abc",
    )
    complete = inspect_libero_results(
        result_dir=result_dir,
        task_file=task_file,
        num_trials=2,
        trial_start=3,
        expected_task_count=2,
        require_target_diagnostics=True,
        expected_action_mode="current",
        expected_checkpoint_fingerprint="sampled:abc",
    )
    assert complete["complete"] is True
    assert complete["completed_episodes"] == 4


def test_run_status_preserves_preflight_as_non_completed_state(tmp_path: Path):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    status_file = tmp_path / "run_status.json"
    result_dir = tmp_path / "results"

    preflight = write_run_status(
        status_file=status_file,
        run_id="eval-1",
        run_status="preflight",
        action_mode="current_future",
        expected_episodes=200,
        completed_episodes=0,
        checkpoints={"policy": checkpoint},
        result_dirs={"policy": result_dir},
        metadata={"legacy_future_gate": "geometry_only"},
        message="not executed",
    )
    assert preflight["run_status"] == "preflight"
    assert "finished_at" not in preflight
    assert preflight["metadata"]["legacy_future_gate"] == "geometry_only"
    started_at = preflight["started_at"]

    completed = write_run_status(
        status_file=status_file,
        run_id="eval-1",
        run_status="completed",
        action_mode="current_future",
        expected_episodes=200,
        completed_episodes=200,
        checkpoints={"policy": checkpoint},
        result_dirs={"policy": result_dir},
        exit_code=0,
    )
    assert completed["run_status"] == "completed"
    assert completed["started_at"] == started_at
    assert completed["finished_at"]
    assert completed["checkpoints"]["policy"]["id"].startswith(
        "sha256-sampled-v1:"
    )
