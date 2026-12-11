"""Read-only, dense S1 effect targets; no masks enter the policy."""
import json
from pathlib import Path

import numpy as np
import torch

from gae_wam.datasets.astribot_single_task import AstribotSingleTaskDataset


class AstribotCachedEffectDataset(AstribotSingleTaskDataset):
    def __init__(self, *args, teacher_cache_root, **kwargs):
        super().__init__(*args, **kwargs)
        root = Path(teacher_cache_root)
        manifest = json.loads((root / "manifest.json").read_text())
        if manifest["admission"] != "candidate_fk_uncalibrated_v1" or manifest["profile"] != self.profile:
            raise ValueError("Wrong task or teacher admission policy")
        index = {r["global_episode"]: r for r in manifest["episodes"]}
        self.teacher_offsets = []
        for record in self.records:
            cached = index[record["global_episode"]]
            for key in ("root_index", "episode_index", "frames", "task"):
                if cached[key] != record[key]:
                    raise ValueError(f"Teacher/sample episode mismatch: {key}")
            self.teacher_offsets.append(cached["offset"])
        self.effect_arrays = {k: np.load(root / f"{k}.npy", mmap_mode="r")
                              for k in ("values", "weights", "validity")}

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        ep = int(np.searchsorted(self.ends, index, side="right"))
        t = int(index - (self.ends[ep - 1] if ep else 0))
        offset = self.teacher_offsets[ep] + t
        for key, array in self.effect_arrays.items():
            sample["cached_effect_" + key] = torch.from_numpy(array[offset].copy())
        return sample
