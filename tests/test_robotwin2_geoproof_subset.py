from __future__ import annotations

import pytest

from gae_wam.datasets.lerobot.base_lerobot_dataset import BaseLerobotDataset
from scripts.flux2.precompute_flux2_qwen3_embeds import _episode_is_selected


GEOPROOF_FILTER = {
    "mode": "periodic_task_prefix",
    "period": 550,
    "keep_first": 50,
    "task_indices": [0, 1, 8, 17, 41],
}


def _filter(indices: list[int], config: dict) -> list[int]:
    dataset = BaseLerobotDataset.__new__(BaseLerobotDataset)
    dataset.episode_index_filter = config
    return dataset._filter_episode_indices(indices, repo_id="fake-robotwin")


def test_periodic_task_prefix_selects_exact_clean_episodes_for_requested_tasks():
    selected = _filter(list(range(50 * 550)), GEOPROOF_FILTER)
    expected = [
        task_index * 550 + local_episode
        for task_index in GEOPROOF_FILTER["task_indices"]
        for local_episode in range(50)
    ]
    assert selected == expected
    assert len(selected) == 250


def test_qwen_prompt_filter_matches_dataset_filter():
    selected = set(_filter(list(range(50 * 550)), GEOPROOF_FILTER))
    for episode in range(50 * 550):
        assert _episode_is_selected(episode, GEOPROOF_FILTER) == (
            episode in selected
        )


@pytest.mark.parametrize(
    "config",
    (
        {**GEOPROOF_FILTER, "period": 0},
        {**GEOPROOF_FILTER, "keep_first": 551},
        {**GEOPROOF_FILTER, "task_indices": []},
        {**GEOPROOF_FILTER, "task_indices": [-1]},
        {**GEOPROOF_FILTER, "task_indices": [50]},
    ),
)
def test_periodic_task_prefix_rejects_invalid_contracts(config: dict):
    with pytest.raises(ValueError):
        _filter(list(range(50 * 550)), config)
