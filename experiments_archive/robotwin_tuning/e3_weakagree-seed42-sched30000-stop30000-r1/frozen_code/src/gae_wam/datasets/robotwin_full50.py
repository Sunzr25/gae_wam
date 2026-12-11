"""Full-50 adapter: avoid materializing a 545k-row HF column per action query."""
from functools import partial

import torch

from gae_wam.datasets.lerobot.robot_video_dataset import RobotVideoDataset


def query_selected_rows(dataset, query_indices):
    result = {}
    for key, absolute in query_indices.items():
        if key in dataset.meta.video_keys:
            continue
        relative = (absolute if dataset._absolute_to_relative_idx is None else
                    [dataset._absolute_to_relative_idx[i] for i in absolute])
        result[key] = torch.stack(dataset.hf_dataset[relative][key])
    return result


class RobotwinFull50Dataset(RobotVideoDataset):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for entry in self.lerobot_dataset.multi_dataset._datasets:
            entry.dataset._query_hf_dataset = partial(query_selected_rows, entry.dataset)
