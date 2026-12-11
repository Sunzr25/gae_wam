"""SQLite persistence for review batches and immutable mask-version provenance."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sqlite3
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


REVIEW_STATUSES = ("unreviewed", "pass", "fail", "unsure")
ERROR_TYPES = (
    "false_negative",
    "wrong_object",
    "tracking_drift",
    "oversized",
    "fragmented",
    "temporal_flicker",
    "prompt_ambiguity",
    "occlusion_expected",
    "other",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def payload_sha(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


class AuditDatabase:
    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=30000")
        return connection

    def _initialize(self) -> None:
        with self.connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS batches (
                    batch_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    requested_count INTEGER NOT NULL,
                    actual_count INTEGER NOT NULL,
                    filters_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    manifest_sha TEXT NOT NULL,
                    prompt_map_sha TEXT NOT NULL,
                    checkpoint_sha TEXT NOT NULL,
                    mask_version_hash TEXT NOT NULL,
                    sample_manifest_sha TEXT NOT NULL,
                    sample_manifest_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS batch_samples (
                    batch_id TEXT NOT NULL REFERENCES batches(batch_id) ON DELETE CASCADE,
                    sample_order INTEGER NOT NULL,
                    global_frame INTEGER NOT NULL,
                    camera_index INTEGER NOT NULL,
                    sample_json TEXT NOT NULL,
                    PRIMARY KEY (batch_id, sample_order),
                    UNIQUE (batch_id, global_frame, camera_index)
                );
                CREATE INDEX IF NOT EXISTS idx_batch_samples_pair
                    ON batch_samples(global_frame, camera_index);
                CREATE TABLE IF NOT EXISTS reviews (
                    review_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    mask_version_hash TEXT NOT NULL,
                    global_frame INTEGER NOT NULL,
                    camera_index INTEGER NOT NULL,
                    reviewer TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('unreviewed','pass','fail','unsure')),
                    error_types_json TEXT NOT NULL,
                    severity INTEGER NOT NULL CHECK(severity BETWEEN 0 AND 4),
                    notes TEXT NOT NULL,
                    suggested_prompt TEXT NOT NULL,
                    needs_regeneration INTEGER NOT NULL CHECK(needs_regeneration IN (0,1)),
                    batch_id TEXT REFERENCES batches(batch_id) ON DELETE SET NULL,
                    suite TEXT NOT NULL,
                    task TEXT NOT NULL,
                    episode_position INTEGER NOT NULL,
                    episode_index INTEGER NOT NULL,
                    local_frame INTEGER NOT NULL,
                    camera TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    area_ratio REAL NOT NULL,
                    prompt TEXT NOT NULL,
                    manifest_sha TEXT NOT NULL,
                    prompt_map_sha TEXT NOT NULL,
                    checkpoint_sha TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(mask_version_hash, global_frame, camera_index, reviewer)
                );
                CREATE INDEX IF NOT EXISTS idx_reviews_version_status
                    ON reviews(mask_version_hash, status);
                CREATE INDEX IF NOT EXISTS idx_reviews_task ON reviews(task);
                """
            )

    def create_batch(self, name: str, manifest: dict[str, Any]) -> str:
        batch_id = str(uuid.uuid4())
        created_at = utc_now()
        stored = dict(manifest)
        stored["batch_id"] = batch_id
        stored["name"] = name.strip() or f"{manifest['strategy']}-{created_at}"
        stored["created_at"] = created_at
        serialized = canonical_json(stored)
        manifest_sha = payload_sha(stored)
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO batches(
                    batch_id, name, strategy, seed, requested_count, actual_count,
                    filters_json, created_at, manifest_sha, prompt_map_sha,
                    checkpoint_sha, mask_version_hash, sample_manifest_sha,
                    sample_manifest_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    batch_id,
                    stored["name"],
                    stored["strategy"],
                    int(stored["seed"]),
                    int(stored["requested_count"]),
                    int(stored["actual_count"]),
                    canonical_json(stored.get("filters", {})),
                    created_at,
                    stored["manifest_sha"],
                    stored["prompt_map_sha"],
                    stored["checkpoint_sha"],
                    stored["mask_version_hash"],
                    manifest_sha,
                    serialized,
                ),
            )
            connection.executemany(
                """
                INSERT INTO batch_samples(
                    batch_id, sample_order, global_frame, camera_index, sample_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        batch_id,
                        order,
                        int(sample["global_frame"]),
                        int(sample["camera_index"]),
                        canonical_json(sample),
                    )
                    for order, sample in enumerate(stored["samples"])
                ],
            )
        return batch_id

    def save_batch_manifest(self, batch_id: str, directory: str | Path) -> Path:
        batch = self.get_batch(batch_id)
        if batch is None:
            raise KeyError(f"Unknown batch: {batch_id}")
        directory = Path(directory).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"batch_{batch_id}.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(batch["manifest"], ensure_ascii=False, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
        return path

    def list_batches(
        self, mask_version_hash: str | None = None
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM batches"
        args: tuple[Any, ...] = ()
        if mask_version_hash is not None:
            query += " WHERE mask_version_hash=?"
            args = (mask_version_hash,)
        query += " ORDER BY created_at DESC"
        with self.connect() as connection:
            rows = connection.execute(query, args).fetchall()
            result = []
            for row in rows:
                value = dict(row)
                reviewed = connection.execute(
                    """
                    SELECT COUNT(DISTINCT global_frame || ':' || camera_index)
                    FROM reviews WHERE batch_id=? AND status!='unreviewed'
                    """,
                    (row["batch_id"],),
                ).fetchone()[0]
                value["reviewed_count"] = int(reviewed)
                result.append(value)
            return result

    def get_batch(self, batch_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM batches WHERE batch_id=?", (batch_id,)
            ).fetchone()
            if row is None:
                return None
            samples = [
                json.loads(value["sample_json"])
                for value in connection.execute(
                    "SELECT sample_json FROM batch_samples WHERE batch_id=? ORDER BY sample_order",
                    (batch_id,),
                )
            ]
        manifest = json.loads(row["sample_manifest_json"])
        manifest["samples"] = samples
        return {**dict(row), "manifest": manifest, "samples": samples}

    def reviewed_pairs(self, mask_version_hash: str) -> set[tuple[int, int]]:
        with self.connect() as connection:
            return {
                (int(row[0]), int(row[1]))
                for row in connection.execute(
                    """
                    SELECT DISTINCT global_frame, camera_index FROM reviews
                    WHERE mask_version_hash=? AND status!='unreviewed'
                    """,
                    (mask_version_hash,),
                )
            }

    def get_review(
        self,
        mask_version_hash: str,
        global_frame: int,
        camera_index: int,
        reviewer: str,
    ) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM reviews WHERE mask_version_hash=? AND global_frame=?
                AND camera_index=? AND reviewer=?
                """,
                (mask_version_hash, global_frame, camera_index, reviewer),
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["error_types"] = json.loads(result.pop("error_types_json"))
        result["needs_regeneration"] = bool(result["needs_regeneration"])
        return result

    def upsert_review(
        self,
        sample: dict[str, Any],
        reviewer: str,
        status: str,
        error_types: Iterable[str],
        severity: int,
        notes: str,
        suggested_prompt: str,
        needs_regeneration: bool,
        batch_id: str | None,
    ) -> dict[str, Any]:
        reviewer = reviewer.strip()
        if not reviewer:
            raise ValueError("Reviewer cannot be empty.")
        if status not in REVIEW_STATUSES:
            raise ValueError(f"Unknown review status: {status}")
        errors = sorted(set(error_types))
        unknown = set(errors) - set(ERROR_TYPES)
        if unknown:
            raise ValueError(f"Unknown error types: {sorted(unknown)}")
        if not 0 <= int(severity) <= 4:
            raise ValueError("Severity must be between 0 and 4.")
        now = utc_now()
        values = (
            sample["mask_version_hash"],
            int(sample["global_frame"]),
            int(sample["camera_index"]),
            reviewer,
            status,
            canonical_json(errors),
            int(severity),
            notes.strip(),
            suggested_prompt.strip(),
            int(needs_regeneration),
            batch_id,
            sample["suite"],
            sample["task"],
            int(sample["episode_position"]),
            int(sample["episode_index"]),
            int(sample["local_frame"]),
            sample["camera"],
            float(sample["confidence"]),
            float(sample["area_ratio"]),
            sample.get("prompt", ""),
            sample["manifest_sha"],
            sample["prompt_map_sha"],
            sample["checkpoint_sha"],
            now,
            now,
        )
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO reviews(
                    mask_version_hash, global_frame, camera_index, reviewer, status,
                    error_types_json, severity, notes, suggested_prompt,
                    needs_regeneration, batch_id, suite, task, episode_position,
                    episode_index, local_frame, camera, confidence, area_ratio,
                    prompt, manifest_sha, prompt_map_sha, checkpoint_sha,
                    created_at, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(mask_version_hash, global_frame, camera_index, reviewer)
                DO UPDATE SET
                    status=excluded.status,
                    error_types_json=excluded.error_types_json,
                    severity=excluded.severity,
                    notes=excluded.notes,
                    suggested_prompt=excluded.suggested_prompt,
                    needs_regeneration=excluded.needs_regeneration,
                    batch_id=excluded.batch_id,
                    suite=excluded.suite,
                    task=excluded.task,
                    episode_position=excluded.episode_position,
                    episode_index=excluded.episode_index,
                    local_frame=excluded.local_frame,
                    camera=excluded.camera,
                    confidence=excluded.confidence,
                    area_ratio=excluded.area_ratio,
                    prompt=excluded.prompt,
                    manifest_sha=excluded.manifest_sha,
                    prompt_map_sha=excluded.prompt_map_sha,
                    checkpoint_sha=excluded.checkpoint_sha,
                    updated_at=excluded.updated_at
                """,
                values,
            )
        result = self.get_review(
            sample["mask_version_hash"],
            int(sample["global_frame"]),
            int(sample["camera_index"]),
            reviewer,
        )
        assert result is not None
        return result

    def list_reviews(
        self,
        mask_version_hash: str | None = None,
        statuses: Iterable[str] | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        args: list[Any] = []
        if mask_version_hash is not None:
            clauses.append("mask_version_hash=?")
            args.append(mask_version_hash)
        statuses = tuple(statuses or ())
        if statuses:
            clauses.append(f"status IN ({','.join('?' for _ in statuses)})")
            args.extend(statuses)
        query = "SELECT * FROM reviews"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY updated_at DESC, review_id DESC"
        with self.connect() as connection:
            rows = connection.execute(query, args).fetchall()
        result = []
        for row in rows:
            value = dict(row)
            value["error_types"] = json.loads(value.pop("error_types_json"))
            value["needs_regeneration"] = bool(value["needs_regeneration"])
            result.append(value)
        return result


def _report_payload(reviews: list[dict[str, Any]]) -> dict[str, Any]:
    status_counts = Counter(row["status"] for row in reviews)
    error_counts = Counter(error for row in reviews for error in row["error_types"])
    task_failures = Counter(row["task"] for row in reviews if row["status"] == "fail")
    camera_failures = Counter(
        row["camera"] for row in reviews if row["status"] == "fail"
    )
    return {
        "schema_version": 1,
        "exported_at": utc_now(),
        "review_count": len(reviews),
        "status_counts": dict(sorted(status_counts.items())),
        "error_type_counts": dict(sorted(error_counts.items())),
        "task_failure_counts": dict(task_failures.most_common()),
        "camera_failure_counts": dict(camera_failures.most_common()),
        "reviews": reviews,
    }


def export_reviews(
    reviews: list[dict[str, Any]],
    directory: str | Path,
    stem: str = "mask_audit_report",
) -> dict[str, Path]:
    directory = Path(directory).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    payload = _report_payload(reviews)
    paths = {
        "json": directory / f"{stem}.json",
        "csv": directory / f"{stem}.csv",
        "markdown": directory / f"{stem}.md",
    }
    _atomic_text(
        paths["json"], json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    )
    output = io.StringIO()
    fields = [
        "review_id",
        "status",
        "error_types",
        "severity",
        "reviewer",
        "suite",
        "task",
        "episode_index",
        "local_frame",
        "global_frame",
        "camera",
        "confidence",
        "area_ratio",
        "prompt",
        "suggested_prompt",
        "needs_regeneration",
        "notes",
        "batch_id",
        "mask_version_hash",
        "manifest_sha",
        "prompt_map_sha",
        "checkpoint_sha",
        "created_at",
        "updated_at",
    ]
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in reviews:
        value = dict(row)
        value["error_types"] = ";".join(value["error_types"])
        writer.writerow(value)
    _atomic_text(paths["csv"], output.getvalue())
    lines = [
        "# SAM3 Mask Audit Report",
        "",
        f"- Exported: {payload['exported_at']}",
        f"- Reviews: {payload['review_count']}",
        "- Status: "
        + ", ".join(f"{k}={v}" for k, v in payload["status_counts"].items()),
        "",
        "## Failure aggregation",
        "",
        "| Task | Failed samples |",
        "| --- | ---: |",
    ]
    escaped_tasks = {
        task: task.replace("|", "\\|") for task in payload["task_failure_counts"]
    }
    lines.extend(
        f"| {escaped_tasks[task]} | {count} |"
        for task, count in payload["task_failure_counts"].items()
    )
    lines.extend(["", "## Error types", "", "| Error type | Count |", "| --- | ---: |"])
    lines.extend(
        f"| {error} | {count} |"
        for error, count in payload["error_type_counts"].items()
    )
    lines.extend(["", "## Reproducibility", ""])
    versions = sorted({row["mask_version_hash"] for row in reviews})
    lines.append("Mask versions: " + (", ".join(f"`{v}`" for v in versions) or "none"))
    _atomic_text(paths["markdown"], "\n".join(lines) + "\n")
    return paths


def _repair_action(error_types: Iterable[str]) -> list[str]:
    errors = set(error_types)
    actions: list[str] = []
    if errors & {"false_negative", "prompt_ambiguity", "fragmented", "oversized"}:
        actions.append("revise_prompt_and_targeted_regeneration")
    if "wrong_object" in errors:
        actions.append("adjust_instance_selection")
    if errors & {"tracking_drift", "temporal_flicker"}:
        actions.append("adjust_tracking_initialization_and_regenerate")
    if "occlusion_expected" in errors:
        actions.append("verify_occlusion_policy_before_regeneration")
    if not actions:
        actions.append("manual_investigation_then_targeted_regeneration")
    return actions


def build_repair_plan(reviews: list[dict[str, Any]]) -> dict[str, Any]:
    affected = [
        row
        for row in reviews
        if row["status"] == "fail" and (row["needs_regeneration"] or row["error_types"])
    ]
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in affected:
        groups[(row["task"], row["prompt"], row["camera"])].append(row)
    entries = []
    for (task, prompt, camera), rows in sorted(groups.items()):
        error_types = sorted({error for row in rows for error in row["error_types"]})
        episodes = sorted({int(row["episode_index"]) for row in rows})
        evidence = [
            {
                "episode_index": int(row["episode_index"]),
                "local_frame": int(row["local_frame"]),
                "global_frame": int(row["global_frame"]),
                "camera": row["camera"],
                "confidence": row["confidence"],
                "area_ratio": row["area_ratio"],
                "review_id": row["review_id"],
            }
            for row in rows
        ]
        entries.append(
            {
                "task": task,
                "prompt": prompt,
                "camera": camera,
                "affected_episodes": episodes,
                "failure_reasons": error_types,
                "suggested_prompts": sorted(
                    {row["suggested_prompt"] for row in rows if row["suggested_prompt"]}
                ),
                "suggested_actions": _repair_action(error_types),
                "evidence_frames": evidence,
                "mask_version_hashes": sorted(
                    {row["mask_version_hash"] for row in rows}
                ),
            }
        )
    regeneration_tasks = sorted(
        {row["task"] for row in affected if row["needs_regeneration"]}
    )
    return {
        "schema_version": 1,
        "created_at": utc_now(),
        "policy": "planning_only_no_mask_mutation_or_gpu_launch",
        "affected_sample_count": len(affected),
        "suggested_regeneration_tasks": regeneration_tasks,
        "repairs": entries,
    }


def export_repair_plan(reviews: list[dict[str, Any]], path: str | Path) -> Path:
    path = Path(path).expanduser().resolve()
    _atomic_text(
        path,
        json.dumps(build_repair_plan(reviews), ensure_ascii=False, indent=2) + "\n",
    )
    return path


def _atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)
