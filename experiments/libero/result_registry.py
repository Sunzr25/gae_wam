"""Validate and reconcile LIBERO task result files."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


_RESULT_NAME_RE = re.compile(r"^gpu(?P<gpu_id>[0-9]+)_task(?P<task_id>[0-9]+)_results\.json$")


@dataclass(frozen=True, order=True)
class TaskIdentity:
    suite: str
    task_id: int

    @property
    def line(self) -> str:
        return f"{self.suite},{self.task_id}"


@dataclass(frozen=True)
class ValidResult:
    identity: TaskIdentity
    path: Path
    payload: dict[str, Any]


@dataclass(frozen=True)
class InvalidResult:
    path: Path
    reason: str


@dataclass(frozen=True)
class ReconcileReport:
    expected: tuple[TaskIdentity, ...]
    completed: tuple[TaskIdentity, ...]
    pending: tuple[TaskIdentity, ...]
    canonical_results: tuple[ValidResult, ...]
    duplicate_results: tuple[ValidResult, ...]
    invalid_results: tuple[InvalidResult, ...]
    unexpected_results: tuple[ValidResult, ...]
    archived: tuple[tuple[Path, Path], ...]


def load_task_identities(task_file: Path) -> tuple[TaskIdentity, ...]:
    """Load a normalized task list and reject malformed or duplicate entries."""

    identities: list[TaskIdentity] = []
    seen: set[TaskIdentity] = set()
    with Path(task_file).open("r", encoding="utf-8") as stream:
        for line_no, raw_line in enumerate(stream, start=1):
            line = raw_line.strip()
            if line == "" or line.startswith("#"):
                continue
            parts = [part.strip() for part in line.split(",")]
            if len(parts) != 2 or parts[0] == "" or not parts[1].isdigit():
                raise ValueError(
                    f"Malformed task identity at {task_file}:{line_no}: {raw_line.rstrip()!r}"
                )
            identity = TaskIdentity(parts[0], int(parts[1]))
            if identity in seen:
                raise ValueError(
                    f"Duplicate task identity at {task_file}:{line_no}: {identity.line}"
                )
            identities.append(identity)
            seen.add(identity)
    if not identities:
        raise ValueError(f"Task list contains no tasks: {task_file}")
    return tuple(identities)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_episode_ids(name: str, value: Any) -> list[int]:
    if not isinstance(value, list) or not all(_is_int(item) and item >= 0 for item in value):
        raise ValueError(f"{name} must be a list of non-negative integers")
    if len(set(value)) != len(value):
        raise ValueError(f"{name} contains duplicate episode ids")
    return value


def validate_result_file(path: Path, *, expected_num_trials: int) -> ValidResult:
    """Validate one result as a complete, self-identifying task result."""

    path = Path(path)
    match = _RESULT_NAME_RE.fullmatch(path.name)
    if match is None:
        raise ValueError("filename does not match gpu<id>_task<id>_results.json")
    if expected_num_trials <= 0:
        raise ValueError(f"expected_num_trials must be positive, got {expected_num_trials}")

    try:
        with path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"unreadable JSON: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("JSON root must be an object")

    suite = payload.get("task_suite")
    task_id = payload.get("task_id")
    gpu_id = payload.get("gpu_id")
    if not isinstance(suite, str) or suite.strip() == "":
        raise ValueError("task_suite must be a non-empty string")
    if suite != path.parent.name:
        raise ValueError(
            f"task_suite/path mismatch: payload={suite!r}, directory={path.parent.name!r}"
        )
    if not _is_int(task_id) or task_id < 0:
        raise ValueError("task_id must be a non-negative integer")
    filename_task_id = int(match.group("task_id"))
    if task_id != filename_task_id:
        raise ValueError(
            f"task_id/filename mismatch: payload={task_id}, filename={filename_task_id}"
        )
    if not _is_int(gpu_id) or gpu_id != int(match.group("gpu_id")):
        raise ValueError(
            f"gpu_id/filename mismatch: payload={gpu_id!r}, filename={match.group('gpu_id')}"
        )

    total_episodes = payload.get("total_episodes")
    successes = payload.get("successes")
    if not _is_int(total_episodes) or total_episodes != expected_num_trials:
        raise ValueError(
            "total_episodes does not match this evaluation: "
            f"payload={total_episodes!r}, expected={expected_num_trials}"
        )
    if not _is_int(successes) or not 0 <= successes <= total_episodes:
        raise ValueError(
            f"successes must be an integer in [0, {total_episodes}], got {successes!r}"
        )

    trial_ids = _validate_episode_ids("trial_ids", payload.get("trial_ids"))
    success_ids = _validate_episode_ids("success_episodes", payload.get("success_episodes"))
    failure_ids = _validate_episode_ids("failure_episodes", payload.get("failure_episodes"))
    if len(trial_ids) != total_episodes:
        raise ValueError(
            f"trial_ids length mismatch: {len(trial_ids)} != total_episodes={total_episodes}"
        )
    if len(success_ids) != successes:
        raise ValueError(
            f"success_episodes length mismatch: {len(success_ids)} != successes={successes}"
        )
    if set(success_ids) & set(failure_ids):
        raise ValueError("success_episodes and failure_episodes overlap")
    if set(success_ids) | set(failure_ids) != set(trial_ids):
        raise ValueError("success/failure episodes do not exactly partition trial_ids")

    duration = payload.get("duration")
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise ValueError("duration must be a finite non-negative number")
    if not math.isfinite(float(duration)) or float(duration) < 0.0:
        raise ValueError("duration must be a finite non-negative number")

    return ValidResult(
        identity=TaskIdentity(suite=suite, task_id=task_id),
        path=path,
        payload=payload,
    )


def discover_result_files(output_dir: Path) -> tuple[Path, ...]:
    """Find active result files, excluding the hidden non-canonical archive."""

    output_dir = Path(output_dir)
    if not output_dir.exists():
        return ()
    paths: list[Path] = []
    for suite_dir in output_dir.iterdir():
        if not suite_dir.is_dir() or suite_dir.name.startswith("."):
            continue
        paths.extend(path for path in suite_dir.glob("gpu*_task*_results.json") if path.is_file())
    return tuple(sorted(paths))


def _result_precedence(result: ValidResult) -> tuple[int, str]:
    """Prefer the first completed result and make equal timestamps deterministic."""

    return (result.path.stat().st_mtime_ns, str(result.path))


def _archive_destination(output_dir: Path, path: Path, category: str) -> Path:
    relative = path.relative_to(output_dir)
    destination = output_dir / ".result_archive" / category / relative
    if not destination.exists():
        return destination
    suffix = 1
    while True:
        candidate = destination.with_name(f"{destination.name}.{suffix}")
        if not candidate.exists():
            return candidate
        suffix += 1


def _archive_file(output_dir: Path, path: Path, category: str) -> Path:
    destination = _archive_destination(output_dir, path, category)
    destination.parent.mkdir(parents=True, exist_ok=True)


    try:
        os.replace(path, destination)
    except OSError:
        shutil.move(str(path), str(destination))
    return destination


def reconcile_results(
    *,
    output_dir: Path,
    task_file: Path,
    expected_num_trials: int,
    archive_noncanonical: bool = False,
) -> ReconcileReport:
    """Build a canonical result index and optionally archive non-canonical files."""

    output_dir = Path(output_dir).resolve()
    expected = load_task_identities(Path(task_file))
    expected_set = set(expected)
    valid_by_identity: dict[TaskIdentity, list[ValidResult]] = {}
    invalid: list[InvalidResult] = []

    for path in discover_result_files(output_dir):
        try:
            result = validate_result_file(path, expected_num_trials=expected_num_trials)
        except ValueError as error:
            invalid.append(InvalidResult(path=path, reason=str(error)))
            continue
        valid_by_identity.setdefault(result.identity, []).append(result)

    canonical: list[ValidResult] = []
    duplicates: list[ValidResult] = []
    unexpected: list[ValidResult] = []
    for identity, results in valid_by_identity.items():
        ordered = sorted(results, key=_result_precedence)
        if identity not in expected_set:
            unexpected.extend(ordered)
            continue
        canonical.append(ordered[0])
        duplicates.extend(ordered[1:])

    archived: list[tuple[Path, Path]] = []
    if archive_noncanonical:
        for record in invalid:
            archived.append(
                (record.path, _archive_file(output_dir, record.path, "invalid"))
            )
        for result in duplicates:
            archived.append(
                (result.path, _archive_file(output_dir, result.path, "duplicates"))
            )
        for result in unexpected:
            archived.append(
                (result.path, _archive_file(output_dir, result.path, "unexpected"))
            )

    canonical.sort(key=lambda result: result.identity)
    completed_set = {result.identity for result in canonical}
    completed = tuple(identity for identity in expected if identity in completed_set)
    pending = tuple(identity for identity in expected if identity not in completed_set)
    return ReconcileReport(
        expected=expected,
        completed=completed,
        pending=pending,
        canonical_results=tuple(canonical),
        duplicate_results=tuple(duplicates),
        invalid_results=tuple(invalid),
        unexpected_results=tuple(unexpected),
        archived=tuple(archived),
    )


def _atomic_write_lines(path: Path, lines: Iterable[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            for line in lines:
                stream.write(f"{line}\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task-file", type=Path, required=True)
    parser.add_argument("--num-trials", type=int, required=True)
    parser.add_argument("--completed-file", type=Path, required=True)
    parser.add_argument("--pending-file", type=Path)
    parser.add_argument("--archive-noncanonical", action="store_true")
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    report = reconcile_results(
        output_dir=args.output_dir,
        task_file=args.task_file,
        expected_num_trials=args.num_trials,
        archive_noncanonical=args.archive_noncanonical,
    )
    _atomic_write_lines(args.completed_file, (identity.line for identity in report.completed))
    if args.pending_file is not None:
        _atomic_write_lines(args.pending_file, (identity.line for identity in report.pending))

    for invalid in report.invalid_results:
        print(f"Invalid result ignored: {invalid.path}: {invalid.reason}")
    for source, destination in report.archived:
        print(f"Archived non-canonical result: {source} -> {destination}")
    print(
        "Result registry: "
        f"completed={len(report.completed)}/{len(report.expected)} "
        f"pending={len(report.pending)} duplicates={len(report.duplicate_results)} "
        f"invalid={len(report.invalid_results)} unexpected={len(report.unexpected_results)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
