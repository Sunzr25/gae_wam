"""FastWAM-only teacher adapter for the non-idle retained-frame timeline."""
from copy import copy
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from gae_wam.datasets.lerobot.processors.imagewam_processor import ImageWAMProcessor
from gae_wam.datasets.lerobot.target_geometry import TargetGeometrySidecar


class RetainedFrameLookup:
    def __init__(self, nonidle_filter_path):
        self.path = nonidle_filter_path
        self._ranges = None

    @lru_cache(maxsize=64)
    def retained(self, episode, start, end):
        if self.path is None:
            return np.arange(start, end, dtype=np.int64)
        if self._ranges is None:
            payload = json.loads(Path(self.path).read_text())
            self._ranges = payload.get('episodes', payload)
        ranges = self._ranges.get(str(episode))
        if ranges is None:
            return np.arange(start, end, dtype=np.int64)
        spans = [np.arange(start + max(0, int(a)), start + min(end-start, int(b)),
                           dtype=np.int64) for a, b in ranges]
        return np.unique(np.concatenate(spans)) if spans else np.empty(0, dtype=np.int64)

    def offsets(self, sample_idx, episode_starts, episode_ends, horizon=16):
        episode = int(np.searchsorted(episode_ends, sample_idx, side='right'))
        if episode >= len(episode_ends) or sample_idx < episode_starts[episode]:
            raise IndexError(f'Original release frame is outside episode bounds: {sample_idx}')
        retained = self.retained(episode, int(episode_starts[episode]), int(episode_ends[episode]))
        rank = int(np.searchsorted(retained, sample_idx))
        if rank >= len(retained) or int(retained[rank]) != sample_idx:
            raise ValueError(f'Teacher requested a removed non-idle frame: {sample_idx}')
        future = int(retained[min(rank + horizon, len(retained)-1)])
        return (0, future - int(sample_idx))


class FastwamGeoEffectProcessor(ImageWAMProcessor):
    def __init__(self, *, teacher_nonidle_filter_path, teacher_dataset_revision, **kwargs):
        super().__init__(**kwargs)
        if self.image_obs_steps != 2 or self.num_obs_steps != 17:
            raise ValueError('This recipe requires two endpoints and a 16-action horizon.')
        if self.mask_temporal_radius != 0:
            raise ValueError('This V1 recipe does not use temporal-neighbor teachers.')
        if self.mask_sidecar_format not in ('packed_frames_v1', 'packed_frames_subset_v1'):
            raise ValueError('FastWAM requires original-frame-indexed packed masks.')
        if self.sidecar_index_key != 'index':
            raise ValueError('Use the original release index, not the filtered row idx.')
        self._retained_lookup = RetainedFrameLookup(teacher_nonidle_filter_path)
        self._teacher_dataset_revision = teacher_dataset_revision

    def _check_source(self, manifest):
        source = manifest.get('source_dataset', {})
        if (source.get('repo_id') != 'yuanty/robotwin2.0-fastwam'
                or source.get('revision') != self._teacher_dataset_revision
                or source.get('index_space') != 'original_release_frame'):
            raise ValueError('Teacher lacks matching FastWAM original-frame provenance; do not reuse unified-v3 sidecars.')

    def _load_packed_mask_sidecar(self, sample_idx, **kwargs):
        store = self._open_packed_mask_store()
        self._check_source(store['manifest'])
        offsets = self._retained_lookup.offsets(sample_idx, store['episode_starts'], store['episode_ends'])


        view = copy(self)
        view._packed_mask_store = dict(store, observation_offsets=offsets)
        return ImageWAMProcessor._load_packed_mask_sidecar(view, sample_idx, **kwargs)

    def _load_target_geometry(self, sample_idx, **kwargs):
        if self._geometry_sidecar is None:
            self._geometry_sidecar = TargetGeometrySidecar(self.geometry_sidecar_dir)
        store = self._geometry_sidecar
        self._check_source(store.manifest)
        offsets = self._retained_lookup.offsets(sample_idx, store.episode_starts, store.episode_ends)
        view = copy(self)
        view._geometry_sidecar = copy(store)
        view._geometry_sidecar.observation_offsets = offsets
        return ImageWAMProcessor._load_target_geometry(view, sample_idx, **kwargs)
