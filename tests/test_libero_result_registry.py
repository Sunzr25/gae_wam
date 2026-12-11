import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.libero.result_registry import (
    TaskIdentity,
    reconcile_results,
    validate_result_file,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REGISTRY = PROJECT_ROOT / "experiments" / "libero" / "result_registry.py"


def _write_tasks(path: Path, *lines: str) -> Path:
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return path


def _write_result(
    output_dir: Path,
    *,
    suite: str,
    task_id: int,
    gpu_id: int,
    successes: int = 1,
    num_trials: int = 2,
    duration: float = 3.5,
) -> Path:
    suite_dir = output_dir / suite
    suite_dir.mkdir(parents=True, exist_ok=True)
    path = suite_dir / f"gpu{gpu_id}_task{task_id}_results.json"
    trial_ids = list(range(num_trials))
    success_ids = trial_ids[:successes]
    payload = {
        "task_suite": suite,
        "task_id": task_id,
        "gpu_id": gpu_id,
        "total_episodes": num_trials,
        "successes": successes,
        "trial_ids": trial_ids,
        "success_episodes": success_ids,
        "failure_episodes": trial_ids[successes:],
        "duration": duration,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_reconcile_counts_canonical_identity_and_archives_duplicate(tmp_path: Path):
    tasks = _write_tasks(tmp_path / "tasks.txt", "libero_spatial,0", "libero_spatial,1")
    first = _write_result(tmp_path, suite="libero_spatial", task_id=0, gpu_id=0)
    second = _write_result(tmp_path, suite="libero_spatial", task_id=0, gpu_id=7)
    os.utime(first, ns=(1_000_000_000, 1_000_000_000))
    os.utime(second, ns=(2_000_000_000, 2_000_000_000))

    report = reconcile_results(
        output_dir=tmp_path,
        task_file=tasks,
        expected_num_trials=2,
        archive_noncanonical=True,
    )

    assert report.completed == (TaskIdentity("libero_spatial", 0),)
    assert report.pending == (TaskIdentity("libero_spatial", 1),)
    assert [item.path for item in report.canonical_results] == [first]
    assert [item.path for item in report.duplicate_results] == [second]
    assert first.exists()
    assert not second.exists()
    archived = tmp_path / ".result_archive" / "duplicates" / "libero_spatial" / second.name
    assert archived.exists()
    assert json.loads(archived.read_text(encoding="utf-8"))["gpu_id"] == 7


def test_invalid_and_unexpected_results_never_count_as_complete(tmp_path: Path):
    tasks = _write_tasks(tmp_path / "tasks.txt", "libero_spatial,0")
    invalid = tmp_path / "libero_spatial" / "gpu0_task0_results.json"
    invalid.parent.mkdir(parents=True)
    invalid.write_text('{"task_suite": "libero_spatial"', encoding="utf-8")
    unexpected = _write_result(tmp_path, suite="libero_object", task_id=5, gpu_id=1)

    report = reconcile_results(
        output_dir=tmp_path,
        task_file=tasks,
        expected_num_trials=2,
        archive_noncanonical=True,
    )

    assert report.completed == ()
    assert report.pending == (TaskIdentity("libero_spatial", 0),)
    assert len(report.invalid_results) == 1
    assert len(report.unexpected_results) == 1
    assert not invalid.exists()
    assert not unexpected.exists()
    assert (
        tmp_path / ".result_archive" / "invalid" / "libero_spatial" / invalid.name
    ).exists()
    assert (
        tmp_path / ".result_archive" / "unexpected" / "libero_object" / unexpected.name
    ).exists()


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda data: data.update(task_suite="libero_object"), "task_suite/path mismatch"),
        (lambda data: data.update(task_id=9), "task_id/filename mismatch"),
        (lambda data: data.update(gpu_id=3), "gpu_id/filename mismatch"),
        (lambda data: data.update(total_episodes=1), "total_episodes does not match"),
        (lambda data: data.update(successes=2), "success_episodes length mismatch"),
        (lambda data: data.update(failure_episodes=[]), "do not exactly partition"),
    ],
)
def test_result_validation_is_fail_closed(tmp_path: Path, mutation, message: str):
    path = _write_result(tmp_path, suite="libero_spatial", task_id=0, gpu_id=0)
    payload = json.loads(path.read_text(encoding="utf-8"))
    mutation(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        validate_result_file(path, expected_num_trials=2)


def test_cli_writes_atomic_resume_indices(tmp_path: Path):
    tasks = _write_tasks(tmp_path / "tasks.txt", "libero_spatial,0", "libero_object,2")
    _write_result(tmp_path, suite="libero_object", task_id=2, gpu_id=4)
    completed = tmp_path / "completed.txt"
    pending = tmp_path / "pending.txt"

    completed_run = subprocess.run(
        [
            sys.executable,
            str(REGISTRY),
            "--output-dir",
            str(tmp_path),
            "--task-file",
            str(tasks),
            "--num-trials",
            "2",
            "--completed-file",
            str(completed),
            "--pending-file",
            str(pending),
            "--archive-noncanonical",
        ],
        check=True,
        text=True,
        capture_output=True,
    )

    assert completed.read_text(encoding="utf-8") == "libero_object,2\n"
    assert pending.read_text(encoding="utf-8") == "libero_spatial,0\n"
    assert "completed=1/2" in completed_run.stdout
    assert not list(tmp_path.glob(".completed.txt.*"))
    assert not list(tmp_path.glob(".pending.txt.*"))


def test_archive_name_collision_preserves_every_duplicate(tmp_path: Path):
    tasks = _write_tasks(tmp_path / "tasks.txt", "libero_spatial,0")
    canonical = _write_result(tmp_path, suite="libero_spatial", task_id=0, gpu_id=0)
    duplicate = _write_result(tmp_path, suite="libero_spatial", task_id=0, gpu_id=1)
    os.utime(canonical, ns=(1_000_000_000, 1_000_000_000))
    os.utime(duplicate, ns=(2_000_000_000, 2_000_000_000))
    existing_archive = (
        tmp_path
        / ".result_archive"
        / "duplicates"
        / "libero_spatial"
        / duplicate.name
    )
    existing_archive.parent.mkdir(parents=True)
    existing_archive.write_text("older archive", encoding="utf-8")

    reconcile_results(
        output_dir=tmp_path,
        task_file=tasks,
        expected_num_trials=2,
        archive_noncanonical=True,
    )

    assert existing_archive.read_text(encoding="utf-8") == "older archive"
    assert existing_archive.with_name(f"{existing_archive.name}.1").exists()


def test_parallel_scheduler_uses_registry_instead_of_result_file_count():
    script = (PROJECT_ROOT / "experiments" / "libero" / "run_libero_parallel_test.sh")
    syntax = subprocess.run(["bash", "-n", str(script)], text=True, capture_output=True)
    assert syntax.returncode == 0, syntax.stderr
    source = script.read_text(encoding="utf-8")
    assert "refresh_completed_task_index" in source
    assert 'grep -Fqx "$suite,$task_id" "$COMPLETED_TASKS_FILE"' in source
    assert 'find "$OUTPUT_DIR" -type f -name "gpu*_task*_results.json"' not in source
