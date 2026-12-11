from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.mask.overlay_mask_repair import overlay_stores


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _make_store(root: Path, repair: bool) -> None:
    root.mkdir()
    episodes = [
        {
            "suite": "suite",
            "episode_index": 0,
            "task": "task a",
            "length": 2,
            "global_start": 0,
            "global_end": 2,
        },
        {
            "suite": "suite",
            "episode_index": 1,
            "task": "task b",
            "length": 2,
            "global_start": 2,
            "global_end": 4,
        },
    ]
    (root / "episodes.jsonl").write_text(
        "".join(json.dumps(value, sort_keys=True) + "\n" for value in episodes),
        encoding="utf-8",
    )
    np.save(root / "episode_starts.npy", np.asarray([0, 2], dtype=np.int64))
    np.save(root / "episode_ends.npy", np.asarray([2, 4], dtype=np.int64))
    masks = np.ones((4, 2, 2, 1), dtype=np.uint8)
    valid = np.ones((4, 2), dtype=np.bool_)
    confidence = np.full((4, 2), 0.75, dtype=np.float16)
    processed = np.ones((4, 2), dtype=np.bool_)
    area_ratio = np.full((4, 2), 0.25, dtype=np.float16)
    if repair:
        masks[:] = 0
        masks[2:] = 9
        valid[:] = False
        valid[2:] = True
        confidence[:] = 0
        confidence[2:] = 0.9
        processed[:] = False
        processed[2:] = True
        area_ratio[:] = 0
        area_ratio[2:] = 0.4
    for name, value in {
        "masks": masks,
        "valid": valid,
        "confidence": confidence,
        "processed": processed,
        "area_ratio": area_ratio,
    }.items():
        np.save(root / f"{name}.npy", value)
    stats = {
        f"suite|{episode_index}|{camera_index}": {
            "source": "repair" if repair else "base"
        }
        for episode_index in ((1,) if repair else (0, 1))
        for camera_index in range(2)
    }
    _write_json(root / "prompt_stats.json", stats)
    manifest = {
        "format": "packed_frames_v1",
        "status": "incomplete" if repair else "complete",
        "mask_generation_version": "repair-v3" if repair else "base-v2",
        "prompt_schema_version": "schema",
        "alias_selection_policy": "aliases",
        "seed_selection_policy": "best-seed" if repair else "first-seed",
        "union_policy": "all-targets" if repair else "partial-targets",
        "num_frames": 4,
        "num_cameras": 2,
        "height": 2,
        "width": 8,
        "camera_keys": ["external", "wrist"],
        "observation_offsets": [0, 1],
        "dataset_roots": [],
        "sam_version": "sam3",
        "checkpoint_sha256": "checkpoint",
        "confidence_threshold": 0.5,
        "min_area_ratio": 0.001,
        "max_area_ratio": 0.5,
        "files": {
            "masks": "masks.npy",
            "valid": "valid.npy",
            "confidence": "confidence.npy",
            "processed": "processed.npy",
            "area_ratio": "area_ratio.npy",
            "episode_starts": "episode_starts.npy",
            "episode_ends": "episode_ends.npy",
            "episodes": "episodes.jsonl",
            "prompt_stats": "prompt_stats.json",
        },
    }
    _write_json(root / "manifest.json", manifest)


def test_overlay_replaces_only_complete_repair_tasks(tmp_path: Path) -> None:
    base = tmp_path / "base"
    repair = tmp_path / "repair"
    output = tmp_path / "output"
    _make_store(base, repair=False)
    _make_store(repair, repair=True)
    base_prompts = tmp_path / "base-prompts.json"
    repair_prompts = tmp_path / "repair-prompts.json"
    tasks = tmp_path / "tasks.list"
    _write_json(base_prompts, {"task a": ["a"], "task b": ["b"]})
    _write_json(repair_prompts, {"task a": ["a"], "task b": ["better b"]})
    tasks.write_text("task b\n", encoding="utf-8")

    manifest = overlay_stores(
        base,
        repair,
        base_prompts,
        repair_prompts,
        tasks,
        output,
    )

    masks = np.load(output / "masks.npy")
    np.testing.assert_array_equal(masks[:2], 1)
    np.testing.assert_array_equal(masks[2:], 9)
    assert np.load(output / "processed.npy").all()
    stats = json.loads((output / "prompt_stats.json").read_text())
    assert stats["suite|0|0"]["source"] == "base"
    assert stats["suite|1|0"]["source"] == "repair"
    provenance = json.loads((output / "provenance.json").read_text())
    assert provenance["repair_tasks"] == ["task b"]
    assert provenance["repaired_episode_count"] == 1
    assert manifest["status"] == "complete"
    assert "union_policy" not in manifest
    assert manifest["policy_scope"]["repair_tasks"]["union_policy"] == "all-targets"
