import json
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


SCRIPT = (
    Path(__file__).resolve().parents[1] / "scripts" / "cluster" / "gpu_queue.py"
)


def _run_cli(root: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--queue-root", str(root), *arguments],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _enqueue(root: Path, name: str, command: list[str]) -> str:
    result = _run_cli(root, "enqueue", "--name", name, "--", *command)
    fields = dict(
        line.split("=", 1) for line in result.stdout.splitlines() if "=" in line
    )
    return fields["task_id"]


def test_task_ids_have_subsecond_ordering_key(tmp_path):
    first = _enqueue(tmp_path / "queue", "z-first", ["bash", "-c", "exit 0"])
    second = _enqueue(tmp_path / "queue", "a-second", ["bash", "-c", "exit 0"])
    assert re.fullmatch(r"\d{8}T\d{12}Z__z-first__[0-9a-f]{4}", first)
    assert re.fullmatch(r"\d{8}T\d{12}Z__a-second__[0-9a-f]{4}", second)
    assert first < second


def _wait_for(worker: subprocess.Popen[str], predicate, *, timeout: float = 10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        if worker.poll() is not None:
            raise AssertionError(f"worker exited unexpectedly with {worker.returncode}")
        time.sleep(0.05)
    raise AssertionError("timed out waiting for queue state")


def _worker_state(root: Path) -> dict:
    path = root / "status" / "worker.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def test_worker_retains_allocation_after_success_failure_and_cancel(tmp_path):
    queue_root = tmp_path / "queue"
    worker_output = (tmp_path / "worker-console.log").open("w", encoding="utf-8")
    worker = subprocess.Popen(
        [
            sys.executable,
            str(SCRIPT),
            "--queue-root",
            str(queue_root),
            "worker",
            "--skip-gpu-check",
            "--poll-seconds",
            "0.05",
            "--heartbeat-seconds",
            "0.05",
            "--console-heartbeat-seconds",
            "60",
            "--cancel-grace-seconds",
            "1",
            "--cooldown-seconds",
            "0",
            "--min-free-gib",
            "0",
        ],
        text=True,
        stdout=worker_output,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for(worker, lambda: _worker_state(queue_root).get("state") == "idle")

        success_id = _enqueue(
            queue_root, "success", ["bash", "-c", "printf success"]
        )
        _wait_for(
            worker,
            lambda: (queue_root / "done" / f"{success_id}.json").exists()
            and _worker_state(queue_root).get("state") == "idle",
        )
        assert worker.poll() is None
        state = _worker_state(queue_root)
        assert state["scheduler_allocation"] == "retained"
        assert state["last_task_id"] == success_id
        assert state["last_task_state"] == "done"


        worker.send_signal(signal.SIGHUP)
        time.sleep(0.1)
        assert worker.poll() is None
        assert _worker_state(queue_root)["scheduler_allocation"] == "retained"

        failure_id = _enqueue(queue_root, "failure", ["bash", "-c", "exit 7"])
        _wait_for(
            worker,
            lambda: (queue_root / "failed" / f"{failure_id}.json").exists()
            and _worker_state(queue_root).get("state") == "idle",
        )
        failure = json.loads(
            (queue_root / "failed" / f"{failure_id}.json").read_text(
                encoding="utf-8"
            )
        )
        assert failure["exit_code"] == 7
        assert worker.poll() is None

        cancellable_id = _enqueue(
            queue_root,
            "cancellable",
            [
                "bash",
                "-c",
                'trap "exit 0" TERM INT; while :; do sleep 0.1; done',
            ],
        )
        _wait_for(
            worker,
            lambda: _worker_state(queue_root).get("current_task_id")
            == cancellable_id,
        )
        _run_cli(queue_root, "cancel", "current")
        _wait_for(
            worker,
            lambda: (
                queue_root / "cancelled" / f"{cancellable_id}.json"
            ).exists()
            and _worker_state(queue_root).get("state") == "idle",
        )
        assert worker.poll() is None

        post_cancel_id = _enqueue(
            queue_root, "after-cancel", ["bash", "-c", "printf still-alive"]
        )
        _wait_for(
            worker,
            lambda: (queue_root / "done" / f"{post_cancel_id}.json").exists()
            and _worker_state(queue_root).get("state") == "idle",
        )
        assert worker.poll() is None
        assert _worker_state(queue_root)["scheduler_allocation"] == "retained"

        _run_cli(queue_root, "stop", "--drain")
        worker.wait(timeout=5)
        assert worker.returncode == 0
        stopped = _worker_state(queue_root)
        assert stopped["state"] == "stopped"
        assert stopped["scheduler_allocation"] == "releasing"
    finally:
        if worker.poll() is None:
            _run_cli(queue_root, "stop", "--now")
            try:
                worker.wait(timeout=3)
            except subprocess.TimeoutExpired:
                worker.terminate()
                worker.wait(timeout=3)
        worker_output.close()


def test_pending_cancel_retry_and_singleton_worker_lock(tmp_path):
    queue_root = tmp_path / "queue"
    original_id = _enqueue(queue_root, "pending", ["bash", "-c", "exit 0"])
    _run_cli(queue_root, "cancel", original_id)
    assert (queue_root / "cancelled" / f"{original_id}.json").exists()

    retry = _run_cli(queue_root, "retry", original_id)
    retry_id = dict(
        line.split("=", 1) for line in retry.stdout.splitlines() if "=" in line
    )["task_id"]
    retry_payload = json.loads(
        (queue_root / "pending" / f"{retry_id}.json").read_text(encoding="utf-8")
    )
    assert retry_payload["source_task_id"] == original_id

    worker = subprocess.Popen(
        [
            sys.executable,
            str(SCRIPT),
            "--queue-root",
            str(queue_root),
            "worker",
            "--skip-gpu-check",
            "--poll-seconds",
            "0.05",
            "--heartbeat-seconds",
            "0.05",
            "--console-heartbeat-seconds",
            "60",
            "--cooldown-seconds",
            "0",
            "--min-free-gib",
            "0",
        ],
        text=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for(worker, lambda: _worker_state(queue_root).get("worker_pid") == worker.pid)
        duplicate = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--queue-root",
                str(queue_root),
                "worker",
                "--skip-gpu-check",
            ],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=3,
        )
        assert duplicate.returncode == 2
        assert "another worker already owns" in duplicate.stderr
        assert worker.poll() is None
    finally:
        if worker.poll() is None:
            _run_cli(queue_root, "stop", "--now")
            worker.wait(timeout=3)
