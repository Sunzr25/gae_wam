#!/usr/bin/env python3
"""Write and audit machine-readable Target3D evaluation manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


VALID_RUN_STATUSES = {"preflight", "executing", "completed", "failed"}
VALID_ACTION_MODES = {
    "baseline",
    "off",
    "current",
    "future",
    "current_future",
    "routed",
    "ungated",
    "multiple",
    "compare",
}
_SAMPLE_BYTES = 1024 * 1024


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sampled_sha256(path: Path) -> str:
    """Hash deterministic samples without rereading an 8.5 GiB checkpoint."""

    size = path.stat().st_size
    digest = hashlib.sha256()
    digest.update(b"target3d-checkpoint-sampled-v1\0")
    digest.update(str(size).encode("ascii"))
    with path.open("rb") as handle:
        offsets = (0, max(0, size // 2 - _SAMPLE_BYTES // 2), max(0, size - _SAMPLE_BYTES))
        for offset in offsets:
            handle.seek(offset)
            payload = handle.read(min(_SAMPLE_BYTES, max(0, size - offset)))
            digest.update(str(offset).encode("ascii"))
            digest.update(b"\0")
            digest.update(payload)
    return digest.hexdigest()


def checkpoint_fingerprint(path: Path, mode: str = "sampled") -> dict[str, Any]:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint is not a file: {path}")
    if mode == "sampled":
        algorithm = "sha256-sampled-v1"
        value = _sampled_sha256(path)
    elif mode == "sha256":
        algorithm = "sha256"
        value = _sha256_file(path)
    else:
        raise ValueError(f"Unknown checkpoint fingerprint mode: {mode}")
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "mtime_ns": path.stat().st_mtime_ns,
        "algorithm": algorithm,
        "value": value,
        "id": f"{algorithm}:{value}",
    }


def parse_task_file(path: Path) -> list[tuple[str, int]]:
    tasks: list[tuple[str, int]] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 2 or not fields[0] or not fields[1].isdigit():
            raise ValueError(f"Malformed task line {path}:{line_number}: {raw!r}")
        tasks.append((fields[0], int(fields[1])))
    if not tasks:
        raise ValueError(f"Task file contains no tasks: {path}")
    if len(set(tasks)) != len(tasks):
        raise ValueError(f"Task file contains duplicate tasks: {path}")
    return tasks


def _load_result_files(result_dir: Path) -> tuple[dict[tuple[str, int], dict[str, Any]], list[str]]:
    results: dict[tuple[str, int], dict[str, Any]] = {}
    errors: list[str] = []
    if not result_dir.is_dir():
        return results, [f"result directory does not exist: {result_dir}"]
    for path in sorted(result_dir.glob("*/*_results.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            key = (str(value["task_suite"]), int(value["task_id"]))
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            errors.append(f"invalid result {path}: {exc}")
            continue
        if key in results:
            errors.append(f"duplicate result for {key}: {path}")
            continue
        results[key] = value
    return results, errors


def inspect_libero_results(
    *,
    result_dir: Path,
    task_file: Path,
    num_trials: int,
    trial_start: int,
    expected_task_count: int | None = None,
    require_target_diagnostics: bool = False,
    expected_action_mode: str | None = None,
    expected_checkpoint_fingerprint: str | None = None,
) -> dict[str, Any]:
    if num_trials <= 0:
        raise ValueError("num_trials must be positive")
    if trial_start < 0:
        raise ValueError("trial_start must be non-negative")
    tasks = parse_task_file(task_file)
    errors: list[str] = []
    summary_path = result_dir / "summary.json"
    if not summary_path.is_file():
        errors.append(f"summary.json does not exist: {summary_path}")
    else:
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary.get("failed_tasks"):
                errors.append(f"summary reports failed tasks: {summary['failed_tasks']!r}")
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"invalid summary {summary_path}: {exc}")
    if expected_task_count is not None and len(tasks) != expected_task_count:
        errors.append(
            f"expected {expected_task_count} tasks, task file contains {len(tasks)}"
        )
    results, result_errors = _load_result_files(result_dir)
    errors.extend(result_errors)
    expected_tasks = set(tasks)
    unexpected = sorted(set(results) - expected_tasks)
    missing = sorted(expected_tasks - set(results))
    if unexpected:
        errors.append(f"unexpected task results: {unexpected}")
    if missing:
        errors.append(f"missing task results: {missing}")

    expected_trials = list(range(trial_start, trial_start + num_trials))
    completed_episodes = 0
    valid_tasks = 0
    for key in tasks:
        value = results.get(key)
        if value is None:
            continue
        task_errors: list[str] = []
        if value.get("trial_ids") != expected_trials:
            task_errors.append(
                f"trial_ids={value.get('trial_ids')!r}, expected={expected_trials!r}"
            )
        successes = {int(item) for item in value.get("success_episodes", [])}
        failures = {int(item) for item in value.get("failure_episodes", [])}
        observed = successes | failures
        completed_episodes += len(observed & set(expected_trials))
        if successes & failures:
            task_errors.append("success/failure episode sets overlap")
        if observed != set(expected_trials):
            task_errors.append(
                f"episode partition={sorted(observed)!r}, expected={expected_trials!r}"
            )
        fingerprints = value.get("initial_state_fingerprints")
        if not isinstance(fingerprints, list) or len(fingerprints) != num_trials:
            task_errors.append("initial_state_fingerprints missing or wrong length")
        if require_target_diagnostics:
            diagnostics = value.get("episode_target3d_diagnostics")
            if not isinstance(diagnostics, list) or len(diagnostics) != num_trials:
                task_errors.append("episode_target3d_diagnostics missing or wrong length")
        if expected_action_mode is not None and value.get("action_mode") != expected_action_mode:
            task_errors.append(
                f"action_mode={value.get('action_mode')!r}, expected={expected_action_mode!r}"
            )
        if (
            expected_action_mode == "future"
            and value.get("legacy_future_gate") != "geometry_only"
        ):
            task_errors.append(
                "future-only legacy evaluation must declare "
                "legacy_future_gate='geometry_only'"
            )
        if (
            expected_checkpoint_fingerprint is not None
            and value.get("checkpoint_fingerprint") != expected_checkpoint_fingerprint
        ):
            task_errors.append("checkpoint_fingerprint does not match launcher")
        if task_errors:
            errors.extend(f"{key}: {message}" for message in task_errors)
        else:
            valid_tasks += 1

    expected_episodes = len(tasks) * num_trials
    complete = not errors and valid_tasks == len(tasks)
    return {
        "schema_version": 1,
        "complete": complete,
        "result_dir": str(result_dir.resolve()),
        "task_file": str(task_file.resolve()),
        "expected_tasks": len(tasks),
        "completed_tasks": valid_tasks,
        "expected_episodes": expected_episodes,
        "completed_episodes": completed_episodes,
        "trial_start": trial_start,
        "num_trials": num_trials,
        "action_mode": expected_action_mode,
        "checkpoint_fingerprint": expected_checkpoint_fingerprint,
        "errors": errors,
    }


def _parse_labelled(values: Iterable[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for raw in values:
        if "=" not in raw:
            raise ValueError(f"Expected LABEL=VALUE, got: {raw}")
        label, value = raw.split("=", 1)
        if not label or not value:
            raise ValueError(f"Expected non-empty LABEL=VALUE, got: {raw}")
        if label in parsed:
            raise ValueError(f"Duplicate label: {label}")
        parsed[label] = value
    return parsed


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    )
    temp_path = Path(handle.name)
    try:
        with handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def write_run_status(
    *,
    status_file: Path,
    run_id: str,
    run_status: str,
    action_mode: str,
    expected_episodes: int,
    completed_episodes: int,
    checkpoints: dict[str, Path],
    result_dirs: dict[str, Path],
    metadata: dict[str, str] | None = None,
    fingerprint_mode: str = "sampled",
    exit_code: int | None = None,
    message: str | None = None,
) -> dict[str, Any]:
    if run_status not in VALID_RUN_STATUSES:
        raise ValueError(f"Invalid run_status: {run_status}")
    if action_mode not in VALID_ACTION_MODES:
        raise ValueError(f"Invalid action_mode: {action_mode}")
    if expected_episodes < 0 or completed_episodes < 0:
        raise ValueError("Episode counts must be non-negative")
    if completed_episodes > expected_episodes:
        raise ValueError("completed_episodes cannot exceed expected_episodes")

    old: dict[str, Any] = {}
    if status_file.is_file():
        try:
            old = json.loads(status_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            old = {}
    old_checkpoints = old.get("checkpoints", {}) if isinstance(old, dict) else {}
    checkpoint_values: dict[str, dict[str, Any]] = {}
    for label, path in checkpoints.items():
        resolved = path.expanduser().resolve()
        cached = old_checkpoints.get(label) if isinstance(old_checkpoints, dict) else None
        if (
            isinstance(cached, dict)
            and cached.get("path") == str(resolved)
            and resolved.is_file()
            and cached.get("size_bytes") == resolved.stat().st_size
            and cached.get("mtime_ns") == resolved.stat().st_mtime_ns
            and cached.get("algorithm")
            == ("sha256" if fingerprint_mode == "sha256" else "sha256-sampled-v1")
        ):
            checkpoint_values[label] = cached
        elif resolved.is_file():
            checkpoint_values[label] = checkpoint_fingerprint(resolved, fingerprint_mode)
        else:
            checkpoint_values[label] = {
                "path": str(resolved),
                "error": "checkpoint file does not exist",
            }

    now = _utc_now()
    old_metadata = old.get("metadata", {}) if isinstance(old, dict) else {}
    merged_metadata = dict(old_metadata) if isinstance(old_metadata, dict) else {}
    if metadata:
        merged_metadata.update(metadata)
    value: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "run_status": run_status,
        "action_mode": action_mode,
        "expected_episodes": expected_episodes,
        "completed_episodes": completed_episodes,
        "checkpoints": checkpoint_values,
        "result_dirs": {label: str(path.expanduser().resolve()) for label, path in result_dirs.items()},
        "metadata": merged_metadata,
        "started_at": old.get("started_at", now),
        "updated_at": now,
        "exit_code": exit_code,
    }
    if run_status in {"completed", "failed"}:
        value["finished_at"] = now
    if message:
        value["message"] = message
    _atomic_write_json(status_file, value)
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    fingerprint = subparsers.add_parser("fingerprint")
    fingerprint.add_argument("checkpoint", type=Path)
    fingerprint.add_argument("--mode", choices=("sampled", "sha256"), default="sampled")
    fingerprint.add_argument("--field", choices=("json", "id", "value"), default="json")

    inspect = subparsers.add_parser("inspect")
    inspect.add_argument("--result-dir", type=Path, required=True)
    inspect.add_argument("--task-file", type=Path, required=True)
    inspect.add_argument("--num-trials", type=int, required=True)
    inspect.add_argument("--trial-start", type=int, required=True)
    inspect.add_argument("--expected-task-count", type=int)
    inspect.add_argument("--require-target-diagnostics", action="store_true")
    inspect.add_argument("--expected-action-mode", choices=sorted(VALID_ACTION_MODES))
    inspect.add_argument("--expected-checkpoint-fingerprint")
    inspect.add_argument("--allow-incomplete", action="store_true")
    inspect.add_argument(
        "--field",
        choices=("json", "complete", "completed_episodes", "expected_episodes"),
        default="json",
    )

    write = subparsers.add_parser("write")
    write.add_argument("--status-file", type=Path, required=True)
    write.add_argument("--run-id", required=True)
    write.add_argument("--run-status", choices=sorted(VALID_RUN_STATUSES), required=True)
    write.add_argument("--action-mode", choices=sorted(VALID_ACTION_MODES), required=True)
    write.add_argument("--expected-episodes", type=int, required=True)
    write.add_argument("--completed-episodes", type=int, required=True)
    write.add_argument("--checkpoint", action="append", default=[], metavar="LABEL=PATH")
    write.add_argument("--result-dir", action="append", default=[], metavar="LABEL=PATH")
    write.add_argument("--metadata", action="append", default=[], metavar="KEY=VALUE")
    write.add_argument("--fingerprint-mode", choices=("sampled", "sha256"), default="sampled")
    write.add_argument("--exit-code", type=int)
    write.add_argument("--message")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.command == "fingerprint":
        value = checkpoint_fingerprint(args.checkpoint, args.mode)
        if args.field == "json":
            print(json.dumps(value, sort_keys=True))
        else:
            print(value[args.field])
        return
    if args.command == "inspect":
        value = inspect_libero_results(
            result_dir=args.result_dir,
            task_file=args.task_file,
            num_trials=args.num_trials,
            trial_start=args.trial_start,
            expected_task_count=args.expected_task_count,
            require_target_diagnostics=args.require_target_diagnostics,
            expected_action_mode=args.expected_action_mode,
            expected_checkpoint_fingerprint=args.expected_checkpoint_fingerprint,
        )
        if args.field == "json":
            print(json.dumps(value, indent=2, sort_keys=True))
        elif args.field == "complete":
            print(str(value["complete"]).lower())
        else:
            print(value[args.field])
        if not value["complete"] and not args.allow_incomplete:
            raise SystemExit(1)
        return
    if args.command == "write":
        value = write_run_status(
            status_file=args.status_file,
            run_id=args.run_id,
            run_status=args.run_status,
            action_mode=args.action_mode,
            expected_episodes=args.expected_episodes,
            completed_episodes=args.completed_episodes,
            checkpoints={label: Path(path) for label, path in _parse_labelled(args.checkpoint).items()},
            result_dirs={label: Path(path) for label, path in _parse_labelled(args.result_dir).items()},
            metadata=_parse_labelled(args.metadata),
            fingerprint_mode=args.fingerprint_mode,
            exit_code=args.exit_code,
            message=args.message,
        )
        print(json.dumps(value, sort_keys=True))
        return
    raise AssertionError(args.command)


if __name__ == "__main__":
    main()
