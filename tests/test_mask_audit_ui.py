from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tools.mask_audit_ui.database import (
    AuditDatabase,
    build_repair_plan,
    export_repair_plan,
    export_reviews,
)
from tools.mask_audit_ui.sampling import SamplingFilters, create_sample_manifest
from tools.mask_audit_ui.store import MaskStore


def make_store(tmp_path: Path) -> MaskStore:
    root = tmp_path / "store"
    data_root = tmp_path / "data"
    root.mkdir()
    data_root.mkdir()
    height, width = 5, 13
    lengths = [9, 10, 11, 12]
    starts = np.asarray([0, 9, 19, 30], dtype=np.int64)
    ends = starts + np.asarray(lengths, dtype=np.int64)
    num_frames = int(ends[-1])
    raw = np.zeros((num_frames, 2, height, width), dtype=np.bool_)
    for frame in range(num_frames):
        raw[frame, 0, frame % height, : (frame % width) + 1] = True
        raw[frame, 1, :, frame % width] = True
    valid = np.ones((num_frames, 2), dtype=np.bool_)
    valid[3, 0] = False
    valid[21, 1] = False
    processed = np.ones_like(valid)
    confidence = np.full((num_frames, 2), 0.9, dtype=np.float16)
    confidence[3, 0] = 0.1
    area = raw.mean(axis=(2, 3)).astype(np.float16)
    files = {
        "masks": "masks.npy",
        "valid": "valid.npy",
        "confidence": "confidence.npy",
        "processed": "processed.npy",
        "area_ratio": "area_ratio.npy",
        "episode_starts": "episode_starts.npy",
        "episode_ends": "episode_ends.npy",
        "episodes": "episodes.jsonl",
        "prompt_stats": "prompt_stats.json",
    }
    np.save(root / files["masks"], np.packbits(raw, axis=-1, bitorder="big"))
    np.save(root / files["valid"], valid)
    np.save(root / files["confidence"], confidence)
    np.save(root / files["processed"], processed)
    np.save(root / files["area_ratio"], area)
    np.save(root / files["episode_starts"], starts)
    np.save(root / files["episode_ends"], ends)
    episodes = []
    suites = ["suite_a", "suite_a", "suite_b", "suite_b"]
    tasks = ["task_a", "task_b", "task_c", "task_d"]
    for position, (start, end, suite, task) in enumerate(
        zip(starts, ends, suites, tasks, strict=True)
    ):
        episodes.append(
            {
                "suite": suite,
                "episode_index": 1000 + position,
                "task": task,
                "length": int(end - start),
                "global_start": int(start),
                "global_end": int(end),
            }
        )
    (root / files["episodes"]).write_text(
        "".join(json.dumps(value) + "\n" for value in episodes), encoding="utf-8"
    )
    prompt_stats = {}
    for position, episode in enumerate(episodes):
        for camera in range(2):
            prompt_stats[f"{episode['suite']}|{episode['episode_index']}|{camera}"] = {
                "suite": episode["suite"],
                "episode_index": episode["episode_index"],
                "task": episode["task"],
                "camera_index": camera,
                "prompts": [
                    {
                        "text": f"object_{position}",
                        "valid_frame_fraction": 0.2
                        if position == 1 and camera == 0
                        else 1.0,
                        "selected_object_count": 1,
                        "min_instances": 1,
                        "min_valid_fraction": None,
                    }
                ],
            }
    (root / files["prompt_stats"]).write_text(
        json.dumps(prompt_stats), encoding="utf-8"
    )
    manifest = {
        "format": "packed_frames_v1",
        "status": "complete",
        "generator": "synthetic",
        "sam_version": "sam3.1",
        "checkpoint_sha256": "checkpoint-fixture",
        "prompt_map_sha256": "prompt-fixture",
        "num_frames": num_frames,
        "num_cameras": 2,
        "height": height,
        "width": width,
        "camera_keys": [
            "observation.images.image",
            "observation.images.wrist_image",
        ],
        "observation_offsets": [0, 2],
        "confidence_threshold": 0.5,
        "min_area_ratio": 0.001,
        "max_area_ratio": 0.5,
        "files": files,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    store = MaskStore(root, data_root)
    store.fixture_raw = raw  # type: ignore[attr-defined]
    return store


def test_packed_mask_decode_uses_width_and_big_bitorder(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    assert store.arrays["masks"].__class__.__name__ == "memmap"
    decoded = store.decode_mask(7, "external")
    np.testing.assert_array_equal(decoded, store.fixture_raw[7, 0])  # type: ignore[attr-defined]
    assert decoded.shape == (5, 13)


def test_episode_frame_location_and_dual_camera_mapping(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    location = store.locate(19)
    assert location.episode.position == 2
    assert location.local_frame == 0
    assert store.global_frame(2, 5) == 24
    assert store.camera_index("external") == 0
    assert store.camera_index("wrist") == 1
    assert store.camera_name(0) == "external"
    assert "observation.images.wrist_image" in str(
        store.video_path(location.episode, 1)
    )
    assert str(store.video_path(location.episode, 1)).endswith("episode_001002.mp4")


def test_sampling_is_reproducible_balanced_and_excludes_reviews(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    filters = SamplingFilters()
    one = create_sample_manifest(store, "task-balanced", 24, 2026, filters)
    two = create_sample_manifest(store, "task-balanced", 24, 2026, filters)
    assert [(row["global_frame"], row["camera_index"]) for row in one["samples"]] == [
        (row["global_frame"], row["camera_index"]) for row in two["samples"]
    ]
    assert {row["task"] for row in one["samples"]} == {
        "task_a",
        "task_b",
        "task_c",
        "task_d",
    }
    assert {row["camera"] for row in one["samples"]} == {"external", "wrist"}
    assert {row["time_segment"] for row in one["samples"]} == {
        "early",
        "middle",
        "late",
    }
    excluded_pair = (
        one["samples"][0]["global_frame"],
        one["samples"][0]["camera_index"],
    )
    excluded = create_sample_manifest(
        store, "random", 60, 2026, filters, {excluded_pair}
    )
    assert excluded_pair not in {
        (row["global_frame"], row["camera_index"]) for row in excluded["samples"]
    }


def test_failure_sampling_prefers_known_failures(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    result = create_sample_manifest(store, "failure-driven", 8, 91, SamplingFilters())
    reasons = {
        reason for row in result["samples"] for reason in row["sampling_reasons"]
    }
    assert "invalid" in reasons
    assert "low_confidence" in reasons
    assert "low_quality_prompt" in reasons


def test_sqlite_wal_upsert_version_key_and_exports(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    db = AuditDatabase(tmp_path / "audit.sqlite3")
    manifest = create_sample_manifest(store, "random", 5, 4, SamplingFilters())
    batch_id = db.create_batch("fixture", manifest)
    batch = db.get_batch(batch_id)
    assert batch is not None
    sample = batch["samples"][0]
    first = db.upsert_review(
        sample,
        "alice",
        "fail",
        ["wrong_object"],
        3,
        "first",
        "red mug",
        True,
        batch_id,
    )
    second = db.upsert_review(
        sample,
        "alice",
        "pass",
        [],
        0,
        "corrected",
        "",
        False,
        batch_id,
    )
    assert first["review_id"] == second["review_id"]
    assert second["status"] == "pass"
    assert len(db.list_reviews(store.mask_version_hash)) == 1
    assert db.reviewed_pairs(store.mask_version_hash) == {
        (sample["global_frame"], sample["camera_index"])
    }
    with db.connect() as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"

    failing = batch["samples"][1]
    db.upsert_review(
        failing,
        "alice",
        "fail",
        ["tracking_drift"],
        4,
        "drifts",
        "object",
        True,
        batch_id,
    )
    reviews = db.list_reviews(store.mask_version_hash)
    paths = export_reviews(reviews, tmp_path / "exports")
    assert set(paths) == {"json", "csv", "markdown"}
    assert all(path.exists() for path in paths.values())
    assert "mask_version_hash" in paths["csv"].read_text(encoding="utf-8")
    repair_path = export_repair_plan(reviews, tmp_path / "exports" / "repair_plan.json")
    plan = json.loads(repair_path.read_text(encoding="utf-8"))
    assert failing["task"] in plan["suggested_regeneration_tasks"]
    assert plan["policy"] == "planning_only_no_mask_mutation_or_gpu_launch"
    assert build_repair_plan(reviews)["repairs"][0]["evidence_frames"]
