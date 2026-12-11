from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np


FILES = {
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


def _write_shard(root: Path, shard_index: int, process_first_episode: bool) -> None:
    root.mkdir()
    manifest = {
        "format": "packed_frames_v1",
        "status": "incomplete",
        "num_shards": 2,
        "shard_index": shard_index,
        "num_frames": 2,
        "num_cameras": 1,
        "height": 1,
        "width": 1,
        "files": FILES,
        "selected_episode_count": 1 if process_first_episode else 0,
        "selected_episode_camera_count": 1 if process_first_episode else 0,
        "selection_status": "complete",
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    np.save(root / FILES["masks"], np.zeros((2, 1, 1, 1), dtype=np.uint8))
    processed = np.zeros((2, 1), dtype=np.bool_)
    processed[0, 0] = process_first_episode
    np.save(root / FILES["processed"], processed)
    np.save(root / FILES["valid"], processed.copy())
    np.save(root / FILES["confidence"], processed.astype(np.float16))
    np.save(root / FILES["area_ratio"], processed.astype(np.float16))
    np.save(root / FILES["episode_starts"], np.asarray([0, 1], dtype=np.int64))
    np.save(root / FILES["episode_ends"], np.asarray([1, 2], dtype=np.int64))
    episodes = [
        {"suite": "suite", "episode_index": 0, "task": "task 0"},
        {"suite": "suite", "episode_index": 1, "task": "task 1"},
    ]
    (root / FILES["episodes"]).write_text(
        "".join(json.dumps(value, sort_keys=True) + "\n" for value in episodes),
        encoding="utf-8",
    )
    stats = {"suite|0|0": {}} if process_first_episode else {}
    (root / FILES["prompt_stats"]).write_text(json.dumps(stats), encoding="utf-8")


def test_merge_allows_explicitly_incomplete_pilot(tmp_path: Path) -> None:
    shard0 = tmp_path / "shard-0"
    shard1 = tmp_path / "shard-1"
    _write_shard(shard0, 0, True)
    _write_shard(shard1, 1, False)
    script = Path(__file__).parents[1] / "scripts" / "mask" / "merge_mask_shards.py"

    strict = subprocess.run(
        [
            sys.executable,
            str(script),
            "--shard-dir",
            str(shard0),
            "--shard-dir",
            str(shard1),
            "--output-dir",
            str(tmp_path / "strict"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert strict.returncode != 0
    assert "Merged store is incomplete" in strict.stderr

    output = tmp_path / "pilot"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--shard-dir",
            str(shard0),
            "--shard-dir",
            str(shard1),
            "--output-dir",
            str(output),
            "--allow-incomplete",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "incomplete"
    assert manifest["processed_fraction"] == 0.5
    np.testing.assert_array_equal(
        np.load(output / FILES["processed"]),
        np.asarray([[True], [False]]),
    )
