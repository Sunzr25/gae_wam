from abc import ABC, abstractmethod
import json
from pathlib import Path
from typing import Dict, Any, Optional, List, Literal

import torch
import numpy as np
import time
import torchvision.transforms.functional as transforms_F
from copy import deepcopy
from ..utils.normalizer import LinearNormalizer, PerEmbodimentLinearNormalizer, NormMode
from gae_wam.utils.pytorch_utils import dict_apply
from gae_wam.utils.logging_config import get_logger
from .base_processor import BaseProcessor
from ..target_geometry import TargetGeometrySidecar

logger = get_logger(__name__)

class ImageWAMProcessor(BaseProcessor):
    def __init__(
        self,

        shape_meta: Dict[str, Any],
        num_obs_steps: int,
        num_output_cameras: int,
        action_output_dim: int,
        proprio_output_dim: int,

        action_state_transforms: Optional[List[Any]],


        use_stepwise_action_norm: bool,
        norm_default_mode: NormMode,
        norm_exception_mode: Dict[str, Dict[str, NormMode]],

        action_state_merger,


        train_transforms: Dict[str, List[Any]] | None,
        val_transforms: Dict[str, List[Any]] | None,
        train_transforms_by_key: Dict[str, List[Any]] | None = None,
        val_transforms_by_key: Dict[str, List[Any]] | None = None,
        image_obs_steps: Optional[int] = None,


        drop_high_level_prob: float = 1.0,
        use_zh_instruction: bool = False,

        tokenizer: Optional[Any] = None,
        delta_action_dim_mask: Optional[Dict[str, List[bool]]] = None,
        mask_sidecar_dir: Optional[str] = None,
        mask_required: bool = False,
        mask_sidecar_format: str = "auto",
        mask_filename_template: str = "sample_{idx:08d}.npz",
        sidecar_index_key: str = "idx",
        mask_temporal_radius: int = 0,
        geometry_sidecar_dir: Optional[str] = None,
        geometry_required: bool = False,
        agent_position_state_key: Optional[str] = None,
        agent_position_indices: Optional[List[int]] = None,
    ):
        self.shape_meta = shape_meta
        self.num_obs_steps = num_obs_steps
        self.image_obs_steps = int(image_obs_steps) if image_obs_steps is not None else self.num_obs_steps
        self.num_output_cameras = num_output_cameras
        self.action_output_dim = action_output_dim
        self.proprio_output_dim = proprio_output_dim

        self.drop_high_level_prob = drop_high_level_prob
        self.use_zh_instruction = use_zh_instruction


        self.train_transforms = train_transforms
        self.val_transforms = val_transforms
        self.train_transforms_by_key = train_transforms_by_key
        self.val_transforms_by_key = val_transforms_by_key

        self._is_train = None

        self.action_state_transforms = action_state_transforms
        self.action_state_merger = action_state_merger
        self.action_state_merger.set_shape_meta(self.shape_meta)

        self.use_stepwise_action_norm = use_stepwise_action_norm
        self.norm_default_mode = norm_default_mode
        self.norm_exception_mode = norm_exception_mode
        self._normalizer = None

        self.tokenizer = tokenizer
        self.mask_sidecar_dir = None if mask_sidecar_dir in (None, "") else Path(mask_sidecar_dir)
        self.mask_required = bool(mask_required)
        self.mask_sidecar_format = str(mask_sidecar_format).strip().lower()
        if self.mask_sidecar_format not in {
            "auto",
            "sample_npz",
            "packed_frames_v1",
            "packed_frames_subset_v1",
        }:
            raise ValueError(
                "`mask_sidecar_format` must be one of auto, sample_npz, "
                "packed_frames_v1, packed_frames_subset_v1, "
                f"got {mask_sidecar_format!r}."
            )
        self.mask_filename_template = str(mask_filename_template)
        self.sidecar_index_key = str(sidecar_index_key).strip()
        if not self.sidecar_index_key:
            raise ValueError("`sidecar_index_key` must not be empty.")
        self.mask_temporal_radius = int(mask_temporal_radius)
        if self.mask_temporal_radius < 0:
            raise ValueError("mask_temporal_radius must be non-negative.")
        self._packed_mask_store = None
        self.geometry_sidecar_dir = (
            None if geometry_sidecar_dir in (None, "") else Path(geometry_sidecar_dir)
        )
        self.geometry_required = bool(geometry_required)
        self._geometry_sidecar = None
        self.agent_position_state_key = (
            None
            if agent_position_state_key in (None, "")
            else str(agent_position_state_key)
        )
        self.agent_position_indices = tuple(
            int(value)
            for value in (
                [0, 1, 2]
                if agent_position_indices is None
                else agent_position_indices
            )
        )
        if len(self.agent_position_indices) != 3 or any(
            value < 0 for value in self.agent_position_indices
        ):
            raise ValueError(
                "agent_position_indices must contain three non-negative indices."
            )
        if delta_action_dim_mask is None:
            self.delta_action_dim_mask = None
        else:
            action_meta = self.shape_meta["action"]
            expected_keys = [m["key"] for m in action_meta]
            provided_keys = list(delta_action_dim_mask.keys())
            if set(provided_keys) != set(expected_keys):
                raise ValueError(
                    f"`delta_action_dim_mask` keys mismatch. Expected {expected_keys}, got {provided_keys}."
                )

            self.delta_action_dim_mask = {}
            for meta in action_meta:
                key = meta["key"]
                expected_dim = meta["shape"]
                mask = delta_action_dim_mask[key]
                if len(mask) != expected_dim:
                    raise ValueError(
                        f"`delta_action_dim_mask[{key}]` length must be {expected_dim}, got {len(mask)}."
                    )
                self.delta_action_dim_mask[key] = torch.as_tensor(mask, dtype=torch.bool)

    def _load_target_geometry(
        self,
        sample_idx: int,
        *,
        num_cameras: int,
        num_steps: int,
        height: int,
        width: int,
    ):
        """Load per-view geometry without folding it into the RGB mosaic."""

        if getattr(self, "geometry_sidecar_dir", None) is None:
            if getattr(self, "geometry_required", False):
                raise FileNotFoundError(
                    "Target geometry is required but `geometry_sidecar_dir` is not configured."
                )
            return None
        sidecar = getattr(self, "_geometry_sidecar", None)
        if sidecar is None:
            sidecar = TargetGeometrySidecar(self.geometry_sidecar_dir)
            self._geometry_sidecar = sidecar
        return sidecar.load(
            int(sample_idx),
            num_cameras=num_cameras,
            num_steps=num_steps,
            target_sizes_hw=np.broadcast_to(
                np.asarray([height, width], dtype=np.int64),
                (num_cameras, 2),
            ),
        )

    def _load_temporal_target_geometry(
        self,
        sample_idx: int,
        *,
        num_cameras: int,
        num_steps: int,
        height: int,
        width: int,
    ):
        if self.mask_temporal_radius == 0:
            return None
        if self.geometry_sidecar_dir is None:
            if self.geometry_required:
                raise FileNotFoundError(
                    "Temporal target geometry requires geometry_sidecar_dir."
                )
            return None
        sidecar = self._geometry_sidecar
        if sidecar is None:
            sidecar = TargetGeometrySidecar(self.geometry_sidecar_dir)
            self._geometry_sidecar = sidecar
        return sidecar.load_temporal(
            int(sample_idx),
            num_cameras=num_cameras,
            num_steps=num_steps,
            radius=self.mask_temporal_radius,
            target_sizes_hw=np.broadcast_to(
                np.asarray([height, width], dtype=np.int64),
                (num_cameras, 2),
            ),
        )

    def _load_mask_sidecar(
        self,
        sample_idx: int,
        *,
        num_cameras: int,
        num_steps: int,
        height: int,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if self.mask_sidecar_dir is None:
            return None
        sidecar_format = getattr(self, "mask_sidecar_format", "auto")
        manifest_path = self.mask_sidecar_dir / "manifest.json"
        if sidecar_format in {"packed_frames_v1", "packed_frames_subset_v1"} or (
            sidecar_format == "auto" and manifest_path.exists()
        ):
            return self._load_packed_mask_sidecar(
                sample_idx,
                num_cameras=num_cameras,
                num_steps=num_steps,
                height=height,
                width=width,
            )

        path = self.mask_sidecar_dir / self.mask_filename_template.format(idx=int(sample_idx))
        if not path.exists():
            if self.mask_required:
                raise FileNotFoundError(f"Missing required mask sidecar: {path}")
            return None

        with np.load(path, allow_pickle=False) as payload:
            if "masks" not in payload:
                raise ValueError(f"Mask sidecar must contain `masks`: {path}")
            masks = torch.from_numpy(np.asarray(payload["masks"]))
            valid = torch.from_numpy(
                np.asarray(payload["valid"] if "valid" in payload else np.ones(masks.shape[:2], dtype=np.bool_))
            ).to(dtype=torch.bool)
            confidence = torch.from_numpy(
                np.asarray(
                    payload["confidence"]
                    if "confidence" in payload
                    else np.ones(masks.shape[:2], dtype=np.float32)
                )
            ).to(dtype=torch.float32)

        if masks.ndim == 4:
            masks = masks.unsqueeze(2)
        if masks.ndim != 5 or masks.shape[2] != 1:
            raise ValueError(
                f"`masks` must be [camera,time,H,W] or [camera,time,1,H,W], got {tuple(masks.shape)} in {path}"
            )
        if tuple(masks.shape[:2]) != (num_cameras, num_steps):
            raise ValueError(
                f"Mask camera/time shape must be {(num_cameras, num_steps)}, got {tuple(masks.shape[:2])} in {path}"
            )
        if tuple(valid.shape) != (num_cameras, num_steps):
            raise ValueError(f"`valid` must be {(num_cameras, num_steps)}, got {tuple(valid.shape)} in {path}")
        if tuple(confidence.shape) != (num_cameras, num_steps):
            raise ValueError(
                f"`confidence` must be {(num_cameras, num_steps)}, got {tuple(confidence.shape)} in {path}"
            )

        masks = masks.to(dtype=torch.float32)
        if masks.numel() and float(masks.max().item()) > 1.0:
            masks = masks / 255.0
        masks = masks.clamp(0.0, 1.0)
        if tuple(masks.shape[-2:]) != (height, width):
            masks = transforms_F.resize(
                masks.flatten(0, 1),
                size=[height, width],
                interpolation=transforms_F.InterpolationMode.NEAREST,
                antialias=False,
            ).unflatten(0, (num_cameras, num_steps))
        return masks, valid, confidence

    def _open_packed_mask_store(self) -> dict[str, Any]:
        store = getattr(self, "_packed_mask_store", None)
        if store is not None:
            return store
        if self.mask_sidecar_dir is None:
            raise RuntimeError("Packed mask store requested without `mask_sidecar_dir`.")

        manifest_path = self.mask_sidecar_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Packed mask manifest not found: {manifest_path}")
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        format_name = manifest.get("format")
        if format_name not in {"packed_frames_v1", "packed_frames_subset_v1"}:
            raise ValueError(
                f"Unsupported packed mask format {format_name!r} in {manifest_path}."
            )
        if manifest.get("status") == "complete_with_exclusions":
            from ..partial_mask_store import validate_partial_mask_store

            validate_partial_mask_store(self.mask_sidecar_dir, manifest)
        elif manifest.get("status") != "complete":
            raise RuntimeError(
                f"Packed mask store is not complete (status={manifest.get('status')!r}): {manifest_path}"
            )

        files = manifest.get("files", {})

        def _load(name: str):
            relative_path = files.get(name)
            if not relative_path:
                raise ValueError(f"Packed mask manifest is missing files.{name}: {manifest_path}")
            path = self.mask_sidecar_dir / relative_path
            if not path.exists():
                raise FileNotFoundError(f"Packed mask store file not found: {path}")
            return np.load(path, mmap_mode="r", allow_pickle=False)

        masks = _load("masks")
        valid = _load("valid")
        confidence = _load("confidence")
        episode_starts = _load("episode_starts")
        episode_ends = _load("episode_ends")
        logical_num_frames = int(manifest["num_frames"])
        stored_num_frames = (
            int(manifest["num_stored_frames"])
            if format_name == "packed_frames_subset_v1"
            else logical_num_frames
        )
        expected_shape = (
            stored_num_frames,
            int(manifest["num_cameras"]),
            int(manifest["height"]),
            (int(manifest["width"]) + 7) // 8,
        )
        if tuple(masks.shape) != expected_shape or masks.dtype != np.uint8:
            raise ValueError(
                f"Packed masks must be uint8 with shape {expected_shape}, got {masks.dtype} {masks.shape}."
            )
        frame_camera_shape = expected_shape[:2]
        if tuple(valid.shape) != frame_camera_shape or tuple(confidence.shape) != frame_camera_shape:
            raise ValueError(
                "Packed valid/confidence arrays must be [num_frames,num_cameras], got "
                f"{valid.shape} and {confidence.shape}."
            )
        if episode_starts.ndim != 1 or episode_ends.ndim != 1 or episode_starts.shape != episode_ends.shape:
            raise ValueError("Packed episode start/end arrays must be aligned one-dimensional arrays.")
        if (
            len(episode_starts) == 0
            or int(episode_starts[0]) != 0
            or int(episode_ends[-1]) != logical_num_frames
        ):
            raise ValueError("Packed episode bounds do not cover the complete frame range.")

        source_frame_indices = None
        episode_coverage = None
        if format_name == "packed_frames_subset_v1":
            source_frame_indices = _load("source_frame_indices")
            if (
                source_frame_indices.dtype != np.int64
                or source_frame_indices.shape != (stored_num_frames,)
            ):
                raise ValueError(
                    "Subset source_frame_indices must be int64 [num_stored_frames], "
                    f"got {source_frame_indices.dtype} {source_frame_indices.shape}."
                )
            if stored_num_frames == 0:
                raise ValueError("Subset mask store must contain at least one frame.")
            if (
                int(source_frame_indices[0]) < 0
                or int(source_frame_indices[-1]) >= logical_num_frames
                or bool(np.any(source_frame_indices[1:] <= source_frame_indices[:-1]))
            ):
                raise ValueError(
                    "Subset source_frame_indices must be strictly increasing and "
                    "inside the logical frame range."
                )
            relative_coverage = files.get("episode_coverage")
            if relative_coverage:
                episode_coverage = _load("episode_coverage")
                if episode_coverage.shape != episode_starts.shape:
                    raise ValueError(
                        "episode_coverage must align with episode bounds, got "
                        f"{episode_coverage.shape} and {episode_starts.shape}."
                    )

        offsets = tuple(int(value) for value in manifest.get("observation_offsets", [0, 16]))
        store = {
            "manifest": manifest,
            "masks": masks,
            "valid": valid,
            "confidence": confidence,
            "episode_starts": episode_starts,
            "episode_ends": episode_ends,
            "source_frame_indices": source_frame_indices,
            "episode_coverage": episode_coverage,
            "observation_offsets": offsets,
        }
        self._packed_mask_store = store
        return store

    def _load_packed_mask_sidecar(
        self,
        sample_idx: int,
        *,
        num_cameras: int,
        num_steps: int,
        height: int,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        store = self._open_packed_mask_store()
        manifest = store["manifest"]
        num_frames = int(manifest["num_frames"])
        if sample_idx < 0 or sample_idx >= num_frames:
            if self.mask_required:
                raise IndexError(f"Mask sample index {sample_idx} is outside [0, {num_frames}).")
            return None
        if num_cameras != int(manifest["num_cameras"]):
            raise ValueError(
                f"Mask store has {manifest['num_cameras']} cameras, dataset requested {num_cameras}."
            )
        offsets = store["observation_offsets"]
        if len(offsets) != num_steps:
            raise ValueError(
                f"Mask observation offsets {offsets} do not match requested num_steps={num_steps}."
            )

        episode_pos = int(np.searchsorted(store["episode_ends"], sample_idx, side="right"))
        episode_start = int(store["episode_starts"][episode_pos])
        episode_end = int(store["episode_ends"][episode_pos])
        frame_indices = np.asarray(
            [max(episode_start, min(episode_end - 1, sample_idx + offset)) for offset in offsets],
            dtype=np.int64,
        )

        source_frame_indices = store.get("source_frame_indices")
        if source_frame_indices is None:
            stored_indices = frame_indices
        else:
            episode_coverage = store.get("episode_coverage")
            if episode_coverage is not None and not bool(episode_coverage[episode_pos]):
                message = (
                    f"Mask subset does not cover episode {episode_pos} for source "
                    f"frame {sample_idx}."
                )
                if self.mask_required:
                    raise FileNotFoundError(message)
                return None
            stored_indices = np.searchsorted(source_frame_indices, frame_indices)
            within = stored_indices < len(source_frame_indices)
            exact = np.zeros_like(within, dtype=np.bool_)
            exact[within] = (
                source_frame_indices[stored_indices[within]] == frame_indices[within]
            )
            if not bool(exact.all()):
                missing = frame_indices[~exact].tolist()
                message = (
                    "Mask subset is missing requested source frames "
                    f"{missing} (sample={sample_idx}, offsets={offsets})."
                )
                if self.mask_required:
                    raise FileNotFoundError(message)
                return None

        packed = np.asarray(store["masks"][stored_indices])
        unpacked = np.unpackbits(
            packed,
            axis=-1,
            count=int(manifest["width"]),
            bitorder="big",
        )
        masks = torch.from_numpy(unpacked.copy()).permute(1, 0, 2, 3).unsqueeze(2).float()
        valid = torch.from_numpy(np.asarray(store["valid"][stored_indices]).copy()).permute(1, 0).bool()
        confidence = (
            torch.from_numpy(np.asarray(store["confidence"][stored_indices]).copy())
            .permute(1, 0)
            .float()
        )
        if tuple(masks.shape[-2:]) != (height, width):
            masks = transforms_F.resize(
                masks.flatten(0, 1),
                size=[height, width],
                interpolation=transforms_F.InterpolationMode.NEAREST,
                antialias=False,
            ).unflatten(0, (num_cameras, num_steps))
        return masks, valid, confidence

    def _load_packed_temporal_mask_sidecar(
        self,
        sample_idx: int,
        *,
        num_cameras: int,
        num_steps: int,
        height: int,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Load t±radius candidates from the existing full-frame mask store."""

        radius = self.mask_temporal_radius
        if radius == 0:
            return None
        store = self._open_packed_mask_store()
        manifest = store["manifest"]
        num_frames = int(manifest["num_frames"])
        if not 0 <= int(sample_idx) < num_frames:
            raise IndexError(
                f"Mask sample index {sample_idx} is outside [0, {num_frames})."
            )
        if num_cameras != int(manifest["num_cameras"]):
            raise ValueError(
                f"Mask store has {manifest['num_cameras']} cameras, dataset requested {num_cameras}."
            )
        observation_offsets = store["observation_offsets"]
        if len(observation_offsets) != num_steps:
            raise ValueError(
                "Mask observation offsets do not match requested temporal steps."
            )
        episode = int(
            np.searchsorted(store["episode_ends"], sample_idx, side="right")
        )
        episode_start = int(store["episode_starts"][episode])
        episode_end = int(store["episode_ends"][episode])
        centers = np.asarray(
            [
                max(
                    episode_start,
                    min(episode_end - 1, sample_idx + offset),
                )
                for offset in observation_offsets
            ],
            dtype=np.int64,
        )
        requested = np.arange(-radius, radius + 1, dtype=np.int64)
        frame_indices = np.stack(
            [
                np.clip(center + requested, episode_start, episode_end - 1)
                for center in centers
            ],
            axis=0,
        )
        actual_offsets = frame_indices - centers[:, None]
        flattened = frame_indices.reshape(-1)

        source_frame_indices = store.get("source_frame_indices")
        if source_frame_indices is None:
            stored_indices = flattened
        else:
            episode_coverage = store.get("episode_coverage")
            if episode_coverage is not None and not bool(
                episode_coverage[episode]
            ):
                raise FileNotFoundError(
                    f"Mask subset does not cover episode {episode}."
                )
            stored_indices = np.searchsorted(source_frame_indices, flattened)
            within = stored_indices < len(source_frame_indices)
            exact = np.zeros_like(within, dtype=np.bool_)
            exact[within] = (
                source_frame_indices[stored_indices[within]]
                == flattened[within]
            )
            if not bool(exact.all()):
                raise FileNotFoundError(
                    "Temporal fallback requires neighboring frames missing "
                    f"from the packed subset: {flattened[~exact].tolist()}."
                )

        steps, candidates = frame_indices.shape
        packed = np.asarray(store["masks"][stored_indices]).reshape(
            steps,
            candidates,
            num_cameras,
            int(manifest["height"]),
            (int(manifest["width"]) + 7) // 8,
        )
        unpacked = np.unpackbits(
            packed,
            axis=-1,
            count=int(manifest["width"]),
            bitorder="big",
        )
        masks = (
            torch.from_numpy(unpacked.copy())
            .permute(2, 0, 1, 3, 4)
            .unsqueeze(3)
            .float()
        )
        valid = (
            torch.from_numpy(
                np.asarray(store["valid"][stored_indices]).copy()
            )
            .reshape(steps, candidates, num_cameras)
            .permute(2, 0, 1)
            .bool()
        )
        confidence = (
            torch.from_numpy(
                np.asarray(store["confidence"][stored_indices]).copy()
            )
            .reshape(steps, candidates, num_cameras)
            .permute(2, 0, 1)
            .float()
        )
        offsets = (
            torch.from_numpy(actual_offsets.copy())
            .unsqueeze(0)
            .expand(num_cameras, steps, candidates)
            .clone()
            .to(torch.int64)
        )
        if tuple(masks.shape[-2:]) != (height, width):
            masks = transforms_F.resize(
                masks.flatten(0, 2),
                size=[height, width],
                interpolation=transforms_F.InterpolationMode.NEAREST,
                antialias=False,
            ).unflatten(0, (num_cameras, steps, candidates))
        return masks, valid, confidence, offsets

    @property
    def is_train(self):
        if self._is_train is None:
            raise ValueError("is_train has not been set. Please call train() and eval() first.")
        return self._is_train

    @property
    def normalizer(self) -> LinearNormalizer:
        if self._normalizer is None:
            raise ValueError("normalizer has not been set. Please call set_normalizer_from_stats() first.")
        return self._normalizer

    def train(self):
        self._is_train = True
        return self

    def eval(self):
        self._is_train = False
        return self

    def set_normalizer_from_stats(self, dataset_stats: Dict[str, Any] = None):
        normalizer_cls = (
            PerEmbodimentLinearNormalizer
            if isinstance(dataset_stats, dict) and dataset_stats.get("type") == "per_embodiment"
            else LinearNormalizer
        )
        self._normalizer = normalizer_cls(
            use_stepwise_action_norm=self.use_stepwise_action_norm,
            shape_meta=self.shape_meta,
            default_mode=self.norm_default_mode,
            exception_mode=self.norm_exception_mode,
            stats=dataset_stats,
        )

    def augment_instruction(self, data: Dict[str, str] | List[str]) -> List[str]:
        """Args:"""

        if "coarse_task" in data:
            high_level_instruction = data["coarse_task"]
        else:
            high_level_instruction = ""
        if "task" not in data:
            return f"[high] {high_level_instruction}"

        low_level_instruction = data["task"]

        if "@" in low_level_instruction:
            zh, eng = low_level_instruction.split("@")
            low_level_instruction = zh if self.use_zh_instruction else eng

        if np.random.rand() < self.drop_high_level_prob:
            instruction = f"{low_level_instruction}"
        else:
            instruction = f"[High]: {high_level_instruction}, [Low]: {low_level_instruction}"

        return instruction

    def action_state_transform(self, batch):
        if "action" in batch:
            for meta in self.shape_meta["action"]:
                k, meta_shape = meta["key"], meta["raw_shape"]
                actual_shape = batch["action"][k].shape[-1]
                assert actual_shape == meta_shape, \
                    f"Action key {k} actual raw shape {actual_shape} mismatch with meta raw shape {meta_shape}."

        for meta in self.shape_meta["state"]:
            k, meta_shape = meta["key"], meta["raw_shape"]
            actual_shape = batch["state"][k].shape[-1]
            assert actual_shape == meta_shape, \
                f"State key {k} actual raw shape {actual_shape} mismatch with meta raw shape {meta_shape}."

        if self.action_state_transforms is not None:
            for trans in self.action_state_transforms:
                batch = trans.forward(batch)

        if "action" in batch:
            for meta in self.shape_meta["action"]:
                k, meta_shape = meta["key"], meta["shape"]
                actual_shape = batch["action"][k].shape[-1]
                assert actual_shape == meta_shape, \
                    f"Action key {k} actual transformed shape {actual_shape} mismatch with meta shape {meta_shape}."

        for meta in self.shape_meta["state"]:
            k, meta_shape = meta["key"], meta["shape"]
            actual_shape = batch["state"][k].shape[-1]
            assert actual_shape == meta_shape, \
                f"State key {k} actual transformed shape {actual_shape} mismatch with meta raw shape {meta_shape}."

        return batch

    def preprocess(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Preprocess the data for the policy model."""
        sample = {}
        profile = data.get("_profile")
        t0 = time.perf_counter()

        def _mark(name: str):
            nonlocal t0
            if profile is None:
                return
            now = time.perf_counter()
            profile[f"processor.{name}"] = now - t0
            t0 = now


        sample["instruction"] = self.augment_instruction(data)
        sample["image_is_pad"] = data["image_is_pad"]
        _mark("instruction")


        processed_images = []
        for meta in self.shape_meta["images"]:
            key, shape = meta["key"], meta["shape"]
            image = data["images"][key]  
            assert image.ndim == 4, f"Expected 4 dimensions (num_obs_steps, C, H, W), got shape {image.shape}"


            transforms = self.train_transforms if self.is_train else self.val_transforms
            transforms_by_key = self.train_transforms_by_key if self.is_train else self.val_transforms_by_key
            current_transforms = (
                transforms_by_key[key]
                if transforms_by_key is not None and key in transforms_by_key
                else transforms[key] if isinstance(transforms, dict) else transforms
            )
            for trans in current_transforms:
                image = trans(image)

            meta_shape = [self.image_obs_steps] + shape
            assert image.shape == meta_shape, \
                f"Expected shape {meta_shape}, got {image.shape} after transforms for key {key}"

            processed_images.append(image)
        pixel_values = torch.stack(processed_images, dim=0)

        if self.num_output_cameras > pixel_values.shape[0]:
            out = torch.zeros((self.num_output_cameras,) + pixel_values.shape[1:], device=pixel_values.device, dtype=pixel_values.dtype)
            out[0: pixel_values.shape[0]] = pixel_values
            sample["pixel_values"] = out
        elif self.num_output_cameras < pixel_values.shape[0]:
            logger.warning(f"num_output_cameras {self.num_output_cameras} is less than the number of cameras in data {pixel_values.shape[0]}, "
                           f"truncating the input to the first {self.num_output_cameras} cameras.")
            sample["pixel_values"] = pixel_values[:self.num_output_cameras]
        else:
            sample["pixel_values"] = pixel_values

        if self.sidecar_index_key not in data:
            raise KeyError(
                "Configured sidecar index key is missing from the sample: "
                f"{self.sidecar_index_key!r}."
            )
        sidecar_index_value = torch.as_tensor(data[self.sidecar_index_key])
        if sidecar_index_value.numel() != 1:
            raise ValueError(
                "Sidecar index must be scalar, got "
                f"{tuple(sidecar_index_value.shape)} for key "
                f"{self.sidecar_index_key!r}."
            )
        sidecar_index = int(sidecar_index_value.item())

        mask_payload = self._load_mask_sidecar(
            sidecar_index,
            num_cameras=int(sample["pixel_values"].shape[0]),
            num_steps=int(sample["pixel_values"].shape[1]),
            height=int(sample["pixel_values"].shape[-2]),
            width=int(sample["pixel_values"].shape[-1]),
        )
        if mask_payload is not None:
            sample["mask_values"], sample["mask_valid"], sample["mask_confidence"] = mask_payload
        if self.mask_temporal_radius > 0:
            manifest_path = (
                None
                if self.mask_sidecar_dir is None
                else self.mask_sidecar_dir / "manifest.json"
            )
            packed_temporal_available = self.mask_sidecar_format in {
                "packed_frames_v1",
                "packed_frames_subset_v1",
            } or (
                self.mask_sidecar_format == "auto"
                and manifest_path is not None
                and manifest_path.exists()
            )
            if not packed_temporal_available:
                raise ValueError(
                    "mask_temporal_radius>0 requires an existing packed-frame "
                    "mask store; per-sample NPZ files do not contain neighbors."
                )
            temporal_mask_payload = self._load_packed_temporal_mask_sidecar(
                sidecar_index,
                num_cameras=int(sample["pixel_values"].shape[0]),
                num_steps=int(sample["pixel_values"].shape[1]),
                height=int(sample["pixel_values"].shape[-2]),
                width=int(sample["pixel_values"].shape[-1]),
            )
            if temporal_mask_payload is not None:
                (
                    sample["mask_values_temporal"],
                    sample["mask_valid_temporal"],
                    sample["mask_confidence_temporal"],
                    sample["target_frame_offsets_temporal"],
                ) = temporal_mask_payload

        geometry = self._load_target_geometry(
            sidecar_index,
            num_cameras=int(sample["pixel_values"].shape[0]),
            num_steps=int(sample["pixel_values"].shape[1]),
            height=int(sample["pixel_values"].shape[-2]),
            width=int(sample["pixel_values"].shape[-1]),
        )
        if geometry is not None:
            sample["camera_intrinsics_cv"] = geometry.camera_intrinsics_cv
            sample["world_to_camera_cv"] = geometry.world_to_camera_cv
            sample["view_valid"] = geometry.view_valid
            sample["camera_image_size"] = geometry.camera_image_size
            if geometry.pseudo_depth is not None:
                sample["pseudo_depth"] = geometry.pseudo_depth
                sample["pseudo_depth_valid"] = geometry.pseudo_depth_valid
            if geometry.agent_positions_world is not None:
                sample["agent_position_world"] = geometry.agent_positions_world
                sample["agent_position_valid"] = geometry.agent_position_valid
        temporal_geometry = self._load_temporal_target_geometry(
            sidecar_index,
            num_cameras=int(sample["pixel_values"].shape[0]),
            num_steps=int(sample["pixel_values"].shape[1]),
            height=int(sample["pixel_values"].shape[-2]),
            width=int(sample["pixel_values"].shape[-1]),
        )
        if temporal_geometry is not None:
            sample["camera_intrinsics_cv_temporal"] = (
                temporal_geometry.camera_intrinsics_cv
            )
            sample["world_to_camera_cv_temporal"] = (
                temporal_geometry.world_to_camera_cv
            )
            sample["view_valid_temporal"] = temporal_geometry.view_valid
            sample["camera_image_size_temporal"] = (
                temporal_geometry.camera_image_size
            )
            geometry_offsets = temporal_geometry.frame_offsets
            mask_offsets = sample.get("target_frame_offsets_temporal")
            if mask_offsets is None:
                sample["target_frame_offsets_temporal"] = geometry_offsets
            elif not torch.equal(mask_offsets, geometry_offsets):
                raise ValueError(
                    "Temporal mask and geometry candidates are not frame-aligned."
                )
        _mark("image")


        if not self.is_train and "action" in data:
            sample["gt_action"] = deepcopy(data["action"])


        if self.agent_position_state_key is not None:
            raw_state = data.get("state")
            if not isinstance(raw_state, dict):
                raise TypeError(
                    "agent_position_state_key requires data['state'] to be a mapping."
                )
            if self.agent_position_state_key not in raw_state:
                raise KeyError(
                    "Configured agent position state key is missing: "
                    f"{self.agent_position_state_key!r}."
                )
            state_value = torch.as_tensor(
                raw_state[self.agent_position_state_key]
            )
            if state_value.ndim != 2:
                raise ValueError(
                    "Agent position state must be [T,D], got "
                    f"{tuple(state_value.shape)}."
                )
            if max(self.agent_position_indices) >= state_value.shape[-1]:
                raise ValueError(
                    "agent_position_indices exceed state width "
                    f"{state_value.shape[-1]}."
                )
            sample["agent_position_world"] = state_value[
                0, list(self.agent_position_indices)
            ].to(dtype=torch.float32).clone()

        if "action" in data and self.delta_action_dim_mask is not None:
            action_is_pad = torch.as_tensor(data["action_is_pad"], dtype=torch.bool)
            if bool(action_is_pad.any().item()):
                for key, dim_mask in self.delta_action_dim_mask.items():
                    cur_action = data["action"][key]
                    cur_action_is_pad = action_is_pad.to(device=cur_action.device)
                    cur_dim_mask = dim_mask.to(device=cur_action.device)
                    pad_delta_mask = cur_action_is_pad.unsqueeze(1) & cur_dim_mask.unsqueeze(0)
                    cur_action[pad_delta_mask] = 0.0
        data = self.action_state_transform(data)
        data = self.normalizer.forward(data)
        data = self.action_state_merger.forward(data)
        _mark("action_state")

        if "action" in data:
            sample["action"] = data["action"] 
            sample["action_is_pad"] = data["action_is_pad"] 
            sample["action_dim_is_pad"] = data["action_dim_is_pad"] 
            assert sample["action"].shape[-1] == self.action_output_dim


        sample["proprio"] = data["state"] 
        sample["proprio_is_pad"] = data["state_is_pad"] 
        sample["proprio_dim_is_pad"] = data["state_dim_is_pad"] 
        assert sample["proprio"].shape[-1] == self.proprio_output_dim

        sample["idx"] = data["idx"]
        if "embodiment" in data:
            sample["embodiment"] = data["embodiment"]
        if profile is not None:
            sample["_profile"] = profile


        return sample

    def postprocess(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Postprocess the data for the policy model."""
        assert "action" in data, "Action is required in postprocess"
        data["state"] = data.pop("proprio")
        data = self.action_state_merger.backward(data)
        data = self.normalizer.backward(data)
        if self.action_state_transforms is not None:
            for trans in reversed(self.action_state_transforms):
                data = trans.backward(data)

        start_obs_step = self.num_obs_steps - 1
        data["action"] = dict_apply(data["action"], lambda x: x[:, start_obs_step:, :])
        return data
