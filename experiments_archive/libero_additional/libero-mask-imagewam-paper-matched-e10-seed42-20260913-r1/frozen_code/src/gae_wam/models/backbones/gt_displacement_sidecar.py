"""LIBERO GT-displacement labels, read using the actual sampled global index."""
import json
from pathlib import Path

import numpy as np
import torch

from .gt_displacement_targets import replace_with_gt_world_displacement

PARENT_GEOMETRY = Path('/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2/libero_target_geometry_v1_pseudo')


class GTDisplacementSidecar:
    def __init__(self, root, parent_geometry_root=PARENT_GEOMETRY):
        root = Path(root)
        manifest = json.loads((root/'completion.json').read_text())
        if manifest['status'] != 'READY' or manifest['observation_offsets'] != [0,16]:
            raise ValueError('GT extraction is incomplete or uses a different horizon')
        self.positions = np.load(root/'positions_world.npy', mmap_mode='r')
        self.starts = np.load(root/'episode_starts.npy', mmap_mode='r')
        self.ends = np.load(root/'episode_ends.npy', mmap_mode='r')
        if self.positions.shape != (manifest['frames'],3):
            raise ValueError('GT positions do not cover the published frame range')
        for name, value in [('episode_starts', self.starts), ('episode_ends', self.ends)]:
            if not np.array_equal(value, np.load(Path(parent_geometry_root)/f'{name}.npy', mmap_mode='r')):
                raise ValueError(f'GT and parent teacher indexing differ: {name}')

    def endpoints(self, sample_indices):
        indices = torch.as_tensor(sample_indices).detach().cpu().numpy()
        if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
            raise ValueError('Actual sampled GT indices must be an integer [B] tensor')
        if np.any(indices < 0) or np.any(indices >= len(self.positions)):
            raise IndexError('GT sampled index outside the published dataset')
        episode = np.searchsorted(self.ends, indices, side='right')
        endpoint = np.minimum(indices+16, self.ends[episode]-1)
        return (torch.from_numpy(np.asarray(self.positions[indices]).copy()),
                torch.from_numpy(np.asarray(self.positions[endpoint]).copy()))

    def replace(self, targets, sample_indices, xyz_scale):
        current, endpoint = self.endpoints(sample_indices)
        return replace_with_gt_world_displacement(
            targets, current_position_world=current, endpoint_position_world=endpoint,
            gt_pair_valid=torch.ones(len(current), dtype=torch.bool), xyz_scale=xyz_scale,
        )
