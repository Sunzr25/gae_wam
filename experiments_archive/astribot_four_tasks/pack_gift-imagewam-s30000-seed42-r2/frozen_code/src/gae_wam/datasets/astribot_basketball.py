"""Basketball pilot: explicit S1 SO(3) action contract, no masks/teacher."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter

from gae_wam.datasets.lerobot.transforms.action_state_merger import ConcatLeftAlign
from gae_wam.datasets.lerobot.utils.normalizer import LinearNormalizer, load_dataset_stats_from_json

TASK = "put the toy basketball in toy basket frame"
PROMPT = "A video recorded from a robot's point of view executing the following instruction: " + TASK
POSE_STARTS = (0, 9, 19)
ACTION_DIM = 34
HORIZON = 16
FPS = 30
VIDEO_SIZE = (288, 320)


def rotation_matrix(x):
    """Orthonormalize a row-major 6D rotation; reject degenerate inputs."""
    x = np.asarray(x, dtype=np.float64)
    a, b = x[..., :3], x[..., 3:]
    na = np.linalg.norm(a, axis=-1, keepdims=True)
    if not np.isfinite(x).all() or np.any(na < 1e-8):
        raise ValueError("Non-finite or degenerate S1 rotation")
    a = a / na
    b = b - (a * b).sum(-1, keepdims=True) * a
    nb = np.linalg.norm(b, axis=-1, keepdims=True)
    if np.any(nb < 1e-8):
        raise ValueError("Collinear S1 rotation rows")
    b = b / nb
    return np.stack((a, b, np.cross(a, b)), axis=-2)


def rotation_6d(r):
    return np.asarray(r)[..., :2, :].reshape(*np.asarray(r).shape[:-2], 6)


def encode_actions(command, base_state):
    """All future targets relative to ONE observed state; grippers/head absolute."""
    command, base_state = np.asarray(command), np.asarray(base_state)
    if command.shape[-1] != 34 or base_state.shape[-1] != 34:
        raise ValueError("Basketball requires the verified 34-D S1 SO3 layout")
    if not np.isfinite(command).all() or not np.isfinite(base_state).all():
        raise ValueError("Non-finite S1 state/command")
    out = command.astype(np.float64, copy=True)
    for s in POSE_STARTS:
        out[..., s:s+3] -= base_state[..., s:s+3]
        r = rotation_matrix(command[..., s+3:s+9])
        r0 = rotation_matrix(base_state[..., s+3:s+9])
        out[..., s+3:s+9] = rotation_6d(r @ np.swapaxes(r0, -1, -2))
    out[..., 31:34] -= base_state[..., 31:34]
    out[..., 33] = np.arctan2(np.sin(out[..., 33]), np.cos(out[..., 33]))
    return out.astype(np.float32)


def decode_actions(delta, base_state):
    """Return absolute SO3 commands for the EXISTING controller, without sending them."""
    delta, base_state = np.asarray(delta), np.asarray(base_state)
    if delta.shape[-1] != 34 or base_state.shape[-1] != 34:
        raise ValueError("Expected 34-D actions/state")
    if not np.isfinite(delta).all() or not np.isfinite(base_state).all():
        raise ValueError("Non-finite predicted command")
    out = delta.astype(np.float64, copy=True)
    for s in POSE_STARTS:
        out[..., s:s+3] += base_state[..., s:s+3]
        out[..., s+3:s+9] = rotation_6d(
            rotation_matrix(delta[..., s+3:s+9]) @ rotation_matrix(base_state[..., s+3:s+9])
        )
    out[..., 31:34] += base_state[..., 31:34]
    return out


def letterbox_rgb(rgb, height, width):
    h, w = rgb.shape[:2]
    scale = min(height / h, width / w)
    rh, rw = round(h * scale), round(w * scale)
    out = np.zeros((height, width, 3), np.uint8)
    top, left = (height-rh)//2, (width-rw)//2
    out[top:top+rh, left:left+rw] = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA)
    return out


def compose_rgb(head, left, right):
    """Same non-cropped, non-flipped RGB layout during preparation and deployment."""
    return np.concatenate((letterbox_rgb(head, 192, 320), np.concatenate(
        (letterbox_rgb(left, 96, 160), letterbox_rgb(right, 96, 160)), axis=1)), axis=0)


class BasketballProcessor:
    def __init__(self, stats_path):
        self.shape_meta = {k: [{"key": "default", "raw_shape": 34, "shape": 34}]
                           for k in ("action", "state")}
        self.normalizer = LinearNormalizer(self.shape_meta, False, "q01/q99", None,
                                           load_dataset_stats_from_json(stats_path))
        self.action_state_merger = ConcatLeftAlign()
        self.action_state_merger.set_shape_meta(self.shape_meta)

    def normalize(self, action, state):
        batch = {"state": {"default": torch.as_tensor(state, dtype=torch.float32)}}
        if action is not None:
            batch["action"] = {"default": torch.as_tensor(action, dtype=torch.float32)}
        return self.action_state_merger.forward(self.normalizer.forward(batch))

    def absolute_commands(self, normalized_actions, observed_state):
        norm = self.normalizer.normalizers["action"]["default"]
        delta = norm.backward(torch.as_tensor(normalized_actions, dtype=torch.float32)).cpu().numpy()
        return decode_actions(delta, observed_state)


class AstribotBasketballDataset(Dataset):
    def __init__(self, prepared_root, split, pretrained_norm_stats,
                 qwen_text_cache_dir, qwen_context_len=512,
                 is_training_set=False, dataset_dirs=None, override_instruction=TASK,
                 augment=True):
        del dataset_dirs
        if qwen_context_len != 512 or override_instruction != TASK:
            raise ValueError("Pilot fixes the task prompt and Qwen512")
        self.root = Path(prepared_root)
        self.records = json.loads((self.root / f"{split}.json").read_text())
        self.ends = np.cumsum([r["frames"] for r in self.records])
        self.processor = BasketballProcessor(pretrained_norm_stats)
        self.arrays = []
        for r in self.records:
            with np.load(self.root / r["state_action_file"]) as z:
                self.arrays.append((z["state"].copy(), z["command"].copy()))
        self.rgb_cache = {}
        self.video_augmentation = ColorJitter(.15, .15, .15, .02) if is_training_set and augment else None
        self.qwen_text_cache_dir = str(qwen_text_cache_dir)
        self.qwen_context_len = 512
        self.qwen_text_cache_format = "qwen3_flux2"
        self._text = None

    def __len__(self):
        return int(self.ends[-1])

    def _prompt_and_text(self, record):
        if self._text is None:
            from gae_wam.datasets.lerobot.robot_video_dataset import RobotVideoDataset
            self._text = RobotVideoDataset._get_cached_qwen_context(self, PROMPT)
        return PROMPT, self._text

    def __getitem__(self, idx):
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        ep = int(np.searchsorted(self.ends, idx, side="right"))
        t = int(idx - (self.ends[ep-1] if ep else 0))
        rec = self.records[ep]
        state, command = self.arrays[ep]
        inds = t + np.arange(HORIZON)
        valid = inds < len(state)
        targets = encode_actions(command[np.minimum(inds, len(state)-1)], state[t])

        batch = self.processor.normalize(targets, state[t:t+1].copy())
        if ep not in self.rgb_cache:
            if len(self.rgb_cache) >= 8:
                self.rgb_cache.pop(next(iter(self.rgb_cache)))
            self.rgb_cache[ep] = np.load(self.root / rec["rgb_file"], mmap_mode="r")
        rgb = self.rgb_cache[ep][[t, min(t+HORIZON, len(state)-1)]].copy()
        clip = torch.from_numpy(rgb).permute(0, 3, 1, 2).float().div_(255)
        if self.video_augmentation is not None and torch.rand(()) < .5:
            clip = self.video_augmentation(clip)
        prompt, text = self._prompt_and_text(rec)
        return {"video": clip.mul(2).sub(1).permute(1, 0, 2, 3),
                "action": batch["action"], "proprio": batch["state"],
                "action_is_pad": torch.from_numpy(~valid),
                "prompt": prompt, "text_hidden_states": text[0],
                "text_attention_mask": text[1],
                "dataset_name": "astribot_basketball"}
