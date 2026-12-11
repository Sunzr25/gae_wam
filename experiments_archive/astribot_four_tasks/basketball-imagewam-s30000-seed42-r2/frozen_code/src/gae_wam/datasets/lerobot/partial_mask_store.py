"""Explicit episode-camera exclusions, never mistaken for accepted native masks."""
import json
from pathlib import Path

import numpy as np


def validate_partial_mask_store(root: Path, manifest: dict, *, check_masks=False):
    if manifest.get("status") != "complete_with_exclusions":
        raise ValueError("Expected complete_with_exclusions mask store")
    if manifest.get("exclusion_policy") != "reject_camera_keep_training_window_v1":
        raise ValueError("Unknown mask exclusion policy")
    arrays = {key: np.load(root / manifest["files"][key], mmap_mode="r", allow_pickle=False)
              for key in ("processed", "excluded", "valid", "confidence", "selected_episode_indices",
                          "selected_stored_starts", "episode_starts", "episode_ends")}
    accepted, excluded = arrays["processed"], arrays["excluded"]
    expected = (len(arrays["selected_episode_indices"]), int(manifest["num_cameras"]))
    if accepted.shape != expected or excluded.shape != expected:
        raise ValueError("Episode-camera accounting shape mismatch")
    if accepted.dtype != np.bool_ or excluded.dtype != np.bool_:
        raise ValueError("Accepted/excluded accounting must be boolean")
    if (accepted & excluded).any() or not (accepted | excluded).all():
        raise ValueError("Accepted/excluded must be disjoint and cover all episode-cameras; pending is not excluded")
    ledger = json.loads((root / manifest["files"]["exclusion_ledger"]).read_text())
    keys = [(int(item["selected_row"]), int(item["camera_index"])) for item in ledger]
    if len(keys) != len(set(keys)) or set(keys) != set(map(tuple, np.argwhere(excluded))):
        raise ValueError("Exclusion ledger must match excluded cameras exactly, without duplicates")
    confidence = arrays["confidence"]
    if not np.isfinite(confidence).all() or (confidence < 0).any() or (confidence > 1).any():
        raise ValueError("Mask confidence must be finite in [0,1]")
    masks = np.load(root / manifest["files"]["masks"], mmap_mode="r") if check_masks else None
    for item in ledger:
        row, camera = int(item["selected_row"]), int(item["camera_index"])
        episode = int(arrays["selected_episode_indices"][row])
        if item["global_episode"] != episode or not item.get("reason") or not item.get("evidence"):
            raise ValueError("Exclusion needs matching episode, reason and replay evidence")
        start = int(arrays["selected_stored_starts"][row])
        stop = start + int(arrays["episode_ends"][episode] - arrays["episode_starts"][episode])
        if arrays["valid"][start:stop, camera].any() or confidence[start:stop, camera].any():
            raise ValueError("Excluded camera still has active supervision")
        if masks is not None and masks[start:stop, camera].any():
            raise ValueError("Excluded camera still contains masks")
    return dict(accepted_episode_cameras=int(accepted.sum()), excluded_episode_cameras=int(excluded.sum()),
                pending_episode_cameras=0, accounted_fraction=1.0, training_episodes_retained=expected[0])
