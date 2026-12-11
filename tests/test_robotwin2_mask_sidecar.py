import json
import multiprocessing
import tempfile
from pathlib import Path
import re

import numpy as np

from scripts.geometry.export_robotwin2_official_raw import OFFICIAL_TASK_NAMES
from scripts.mask.generate_robotwin2_sam3_masks import (
    TASK_OBJECT_FALLBACKS,
    _prompt_for_episode,
    _source_frame_mapping,
    _update_store_manifest,
    episode_shard_index,
    selected_clean_episodes,
)
from scripts.mask.generate_robotwin2_sam3_masks_v3_video import (
    selected_official_episodes,
)


def _manifest_update_worker(output_dir: str, worker_index: int) -> None:
    _update_store_manifest(Path(output_dir), {f"worker_{worker_index}": worker_index})


def test_concurrent_manifest_updates_are_serialized(tmp_path):
    output_dir = tmp_path / "packed_store"
    output_dir.mkdir()
    (output_dir / "manifest.json").write_text("{}\n", encoding="utf-8")
    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(
            target=_manifest_update_worker,
            args=(str(output_dir), worker_index),
        )
        for worker_index in range(8)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=30)
        assert process.exitcode == 0
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest == {f"worker_{index}": index for index in range(8)}


def test_all_official_tasks_have_target_only_fallbacks():
    assert set(TASK_OBJECT_FALLBACKS) == set(OFFICIAL_TASK_NAMES)
    forbidden = ("robot", "arm", "gripper", "hand")
    assert not any(
        re.search(rf"\b{re.escape(word)}\b", prompt.lower())
        for prompt in TASK_OBJECT_FALLBACKS.values()
        for word in forbidden
    )


def test_clean_selection_preserves_official_global_episode_indices():
    selected = selected_clean_episodes(
        num_tasks=len(OFFICIAL_TASK_NAMES),
        one_episode_per_task=False,
        task_indices=[0, 2],
    )
    np.testing.assert_array_equal(selected[:50], np.arange(50))
    np.testing.assert_array_equal(selected[50:], np.arange(1100, 1150))


def test_official_video_selection_covers_randomized_and_full_protocols():
    randomized_pilot = selected_official_episodes(
        variant="randomized",
        num_tasks=len(OFFICIAL_TASK_NAMES),
        one_episode_per_task=True,
        task_indices=None,
    )
    np.testing.assert_array_equal(
        randomized_pilot,
        np.arange(len(OFFICIAL_TASK_NAMES), dtype=np.int64) * 550 + 50,
    )
    full = selected_official_episodes(
        variant="full",
        num_tasks=len(OFFICIAL_TASK_NAMES),
        one_episode_per_task=False,
        task_indices=None,
    )
    np.testing.assert_array_equal(full, np.arange(27500, dtype=np.int64))


def test_subset_source_mapping_is_sorted_and_records_stored_starts():
    starts = np.asarray([0, 3, 7, 9], dtype=np.int64)
    ends = np.asarray([3, 7, 9, 12], dtype=np.int64)
    source, stored_starts = _source_frame_mapping(
        starts,
        ends,
        np.asarray([0, 2, 3], dtype=np.int64),
    )
    np.testing.assert_array_equal(source, [0, 1, 2, 7, 8, 9, 10, 11])
    np.testing.assert_array_equal(stored_starts, [0, 3, 5])
    assert bool(np.all(source[1:] > source[:-1]))


def test_episode_instruction_is_primary_and_object_noun_is_fallback():
    instruction = "Lift the narrow red bottle from the table"
    spec = _prompt_for_episode("adjust_bottle", instruction)[0]
    assert spec.candidates[0].text == instruction
    assert spec.candidates[1].text == "bottle"
    assert spec.candidates[0].selection == "max_motion"
    assert spec.min_instances == 1


def test_all_episodes_from_one_task_share_one_shard():
    for task_index in range(len(OFFICIAL_TASK_NAMES)):
        owners = {
            episode_shard_index(task_index * 550 + local_episode, 8)
            for local_episode in range(550)
        }
        assert owners == {task_index % 8}
    _update_store_manifest,
