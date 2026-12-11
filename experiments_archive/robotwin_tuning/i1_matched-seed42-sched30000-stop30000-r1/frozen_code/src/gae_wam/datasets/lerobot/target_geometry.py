"""Target-centric camera geometry sidecars."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torchvision.transforms.functional as transforms_F


FORMAT_NAME = "target_geometry_v1"
_REQUIRED_ARRAYS = ("intrinsics", "world_to_camera", "view_valid")
_OPTIONAL_AGENT_ARRAYS = ("agent_positions_world", "agent_position_valid")


def _as_hw_array(value: Any, num_cameras: int, *, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.int64)
    if array.shape == (2,):
        array = np.broadcast_to(array, (num_cameras, 2)).copy()
    if array.shape != (num_cameras, 2):
        raise ValueError(f"{name} must be [camera,2] in (height,width) order, got {array.shape}.")
    if np.any(array <= 0):
        raise ValueError(f"{name} entries must be positive, got {array.tolist()}.")
    return array


def resize_camera_intrinsics(
    intrinsics: torch.Tensor,
    source_sizes_hw: torch.Tensor | np.ndarray | Sequence[Sequence[int]],
    target_sizes_hw: torch.Tensor | np.ndarray | Sequence[Sequence[int]],
) -> torch.Tensor:
    """Scale per-camera intrinsics for a pure image resize."""

    if intrinsics.ndim not in (3, 4, 5) or intrinsics.shape[-2:] != (3, 3):
        raise ValueError(
            "intrinsics must be [C,3,3], [C,T,3,3], or "
            f"[C,T,K,3,3], got {tuple(intrinsics.shape)}."
        )
    num_cameras = int(intrinsics.shape[0])


    def as_size_tensor(value: torch.Tensor | np.ndarray | Sequence[Sequence[int]]) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.detach().to(dtype=intrinsics.dtype, device=intrinsics.device)
        owned = np.asarray(value).copy()
        return torch.as_tensor(owned, dtype=intrinsics.dtype, device=intrinsics.device)

    source = as_size_tensor(source_sizes_hw)
    target = as_size_tensor(target_sizes_hw)
    if tuple(source.shape) != (num_cameras, 2) or tuple(target.shape) != (num_cameras, 2):
        raise ValueError(
            f"source_sizes_hw and target_sizes_hw must both be {(num_cameras, 2)}, "
            f"got {tuple(source.shape)} and {tuple(target.shape)}."
        )
    if bool((source <= 0).any()) or bool((target <= 0).any()):
        raise ValueError("Image sizes must be positive.")

    scale_y = target[:, 0] / source[:, 0]
    scale_x = target[:, 1] / source[:, 1]
    while scale_x.ndim < intrinsics.ndim - 1:
        scale_x = scale_x.unsqueeze(-1)
        scale_y = scale_y.unsqueeze(-1)

    output = intrinsics.clone()
    output[..., 0, :] *= scale_x
    output[..., 1, :] *= scale_y
    return output


def crop_resize_camera_intrinsics(
    intrinsics: torch.Tensor,
    *,
    crop_top: int,
    crop_left: int,
    crop_height: int,
    crop_width: int,
    output_height: int,
    output_width: int,
) -> torch.Tensor:
    """Update ``K`` for an axis-aligned crop resized to a new image size."""

    if intrinsics.ndim < 2 or intrinsics.shape[-2:] != (3, 3):
        raise ValueError(
            f"intrinsics must end in [3,3], got {tuple(intrinsics.shape)}."
        )
    values = {
        "crop_top": crop_top,
        "crop_left": crop_left,
        "crop_height": crop_height,
        "crop_width": crop_width,
        "output_height": output_height,
        "output_width": output_width,
    }
    if crop_top < 0 or crop_left < 0:
        raise ValueError(
            f"Crop origin must be non-negative, got {(crop_top, crop_left)}."
        )
    if any(int(values[key]) <= 0 for key in values if key not in {"crop_top", "crop_left"}):
        raise ValueError(f"Crop/output sizes must be positive, got {values}.")

    scale_x = float(output_width) / float(crop_width)
    scale_y = float(output_height) / float(crop_height)
    image_transform = torch.tensor(
        [
            [scale_x, 0.0, -scale_x * float(crop_left)],
            [0.0, scale_y, -scale_y * float(crop_top)],
            [0.0, 0.0, 1.0],
        ],
        device=intrinsics.device,
        dtype=intrinsics.dtype,
    )
    return torch.matmul(image_transform, intrinsics)


def rotate_camera_intrinsics(
    intrinsics: torch.Tensor,
    *,
    angle_degrees: float,
    image_height: int,
    image_width: int,
) -> torch.Tensor:
    """Update ``K`` for torchvision's in-plane image rotation."""

    if intrinsics.ndim < 2 or intrinsics.shape[-2:] != (3, 3):
        raise ValueError(
            f"intrinsics must end in [3,3], got {tuple(intrinsics.shape)}."
        )
    if int(image_height) <= 0 or int(image_width) <= 0:
        raise ValueError(
            f"image size must be positive, got {(image_height, image_width)}."
        )

    radians = math.radians(float(angle_degrees))
    cosine = math.cos(radians)
    sine = math.sin(radians)
    center_x = (float(image_width) - 1.0) / 2.0
    center_y = (float(image_height) - 1.0) / 2.0
    image_transform = torch.tensor(
        [
            [
                cosine,
                sine,
                center_x - cosine * center_x - sine * center_y,
            ],
            [
                -sine,
                cosine,
                center_y + sine * center_x - cosine * center_y,
            ],
            [0.0, 0.0, 1.0],
        ],
        device=intrinsics.device,
        dtype=intrinsics.dtype,
    )
    return torch.matmul(image_transform, intrinsics)


def compose_dynamic_world_to_camera(
    world_to_parent: np.ndarray,
    parent_to_camera: np.ndarray,
) -> np.ndarray:
    """Compose dynamic camera extrinsics."""

    world_to_parent = np.asarray(world_to_parent, dtype=np.float32)
    parent_to_camera = np.asarray(parent_to_camera, dtype=np.float32)
    if world_to_parent.ndim != 3 or world_to_parent.shape[-2:] != (4, 4):
        raise ValueError(f"world_to_parent must be [F,4,4], got {world_to_parent.shape}.")
    if parent_to_camera.shape == (4, 4):
        parent_to_camera = np.broadcast_to(parent_to_camera, world_to_parent.shape)
    if parent_to_camera.shape != world_to_parent.shape:
        raise ValueError(
            f"parent_to_camera must be [4,4] or {world_to_parent.shape}, got {parent_to_camera.shape}."
        )
    return np.matmul(parent_to_camera, world_to_parent).astype(np.float32, copy=False)


def filter_target_actor_segmentation(
    actor_segmentation: np.ndarray,
    target_actor_ids: Sequence[int],
    *,
    color_palette: np.ndarray | None = None,
) -> np.ndarray:
    """Return a target-only mask from RoboTwin actor segmentation."""

    segmentation = np.asarray(actor_segmentation)
    target_ids = np.asarray(sorted({int(value) for value in target_actor_ids}), dtype=np.int64)
    if target_ids.size == 0:
        return np.zeros(segmentation.shape[:2], dtype=np.bool_)
    if np.any(target_ids < 0):
        raise ValueError("target_actor_ids must be non-negative.")

    if segmentation.ndim == 2:
        return np.isin(segmentation.astype(np.int64, copy=False), target_ids)
    if segmentation.ndim == 3 and segmentation.shape[-1] == 3:
        if color_palette is None:
            raise ValueError("RGB actor segmentation requires the collection color_palette.")
        palette = np.asarray(color_palette, dtype=np.uint8)
        if palette.ndim != 2 or palette.shape[1] != 3:
            raise ValueError(f"color_palette must be [num_ids,3], got {palette.shape}.")
        if int(target_ids.max()) >= len(palette):
            raise ValueError(
                f"Target actor ID {int(target_ids.max())} is outside palette length {len(palette)}."
            )
        colors = palette[target_ids]
        return np.any(np.all(segmentation[..., None, :] == colors[None, None, :, :], axis=-1), axis=-1)
    raise ValueError(f"actor_segmentation must be [H,W] labels or [H,W,3] RGB, got {segmentation.shape}.")


def compose_robotwin_t_layout(
    views: torch.Tensor,
    sizes_hw: Sequence[Sequence[int]],
    *,
    interpolation: transforms_F.InterpolationMode,
    antialias: bool,
) -> torch.Tensor:
    """Resize and compose ``[head,left,right]`` views in RoboTwin's T layout."""

    if views.ndim != 5 or views.shape[0] != 3:
        raise ValueError(f"RoboTwin views must be [3,T,C,H,W], got {tuple(views.shape)}.")
    sizes = _as_hw_array(sizes_hw, 3, name="sizes_hw").tolist()
    if sizes[1][0] != sizes[2][0] or sizes[0][1] != sizes[1][1] + sizes[2][1]:
        raise ValueError(
            "RoboTwin T-layout sizes require equal wrist heights and "
            "head_width == left_width + right_width."
        )
    resized = [
        transforms_F.resize(
            views[index],
            size=size,
            interpolation=interpolation,
            antialias=antialias,
        )
        for index, size in enumerate(sizes)
    ]
    return torch.cat([resized[0], torch.cat(resized[1:], dim=-1)], dim=-2)


@dataclass(frozen=True)
class TargetGeometrySample:
    camera_intrinsics_cv: torch.Tensor
    world_to_camera_cv: torch.Tensor
    view_valid: torch.Tensor
    camera_image_size: torch.Tensor
    pseudo_depth: torch.Tensor | None = None
    pseudo_depth_valid: torch.Tensor | None = None


    agent_positions_world: torch.Tensor | None = None
    agent_position_valid: torch.Tensor | None = None


@dataclass(frozen=True)
class TargetGeometryTemporalSample:
    """Stored neighboring geometry for endpoint fallback."""

    camera_intrinsics_cv: torch.Tensor
    world_to_camera_cv: torch.Tensor
    view_valid: torch.Tensor
    camera_image_size: torch.Tensor
    frame_offsets: torch.Tensor


class TargetGeometrySidecar:
    """Memory-mapped reader and validator for ``target_geometry_v1``."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        manifest_path = self.root / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Target geometry manifest not found: {manifest_path}")
        with manifest_path.open("r", encoding="utf-8") as handle:
            self.manifest = json.load(handle)
        self._validate_manifest(manifest_path)

        files = self.manifest["files"]
        self.arrays = {
            name: np.load(self.root / relative_path, mmap_mode="r", allow_pickle=False)
            for name, relative_path in files.items()
            if name
            in {
                *_REQUIRED_ARRAYS,
                *_OPTIONAL_AGENT_ARRAYS,
                "pseudo_depth",
                "pseudo_depth_valid",
                "episode_starts",
                "episode_ends",
                "episode_geometry_valid",
            }
        }
        self._validate_arrays()

    def _validate_manifest(self, manifest_path: Path) -> None:
        if self.manifest.get("format") != FORMAT_NAME:
            raise ValueError(
                f"Expected geometry format {FORMAT_NAME!r}, got {self.manifest.get('format')!r} "
                f"in {manifest_path}."
            )
        if self.manifest.get("status", "complete") != "complete":
            raise RuntimeError(
                f"Geometry sidecar is not complete (status={self.manifest.get('status')!r}): "
                f"{manifest_path}"
            )
        for key in ("num_frames", "num_cameras", "files", "observation_offsets", "image_sizes_hw"):
            if key not in self.manifest:
                raise ValueError(f"Geometry manifest is missing {key!r}: {manifest_path}")
        self.num_frames = int(self.manifest["num_frames"])
        self.num_cameras = int(self.manifest["num_cameras"])
        if self.num_frames <= 0 or self.num_cameras <= 0:
            raise ValueError("num_frames and num_cameras must be positive.")
        self.observation_offsets = tuple(int(value) for value in self.manifest["observation_offsets"])
        if not self.observation_offsets:
            raise ValueError("observation_offsets must not be empty.")
        self.image_sizes_hw = _as_hw_array(
            self.manifest["image_sizes_hw"], self.num_cameras, name="image_sizes_hw"
        )
        files = self.manifest["files"]
        for name in _REQUIRED_ARRAYS:
            if name not in files:
                raise ValueError(f"Geometry manifest is missing files.{name}.")
            if not (self.root / files[name]).exists():
                raise FileNotFoundError(f"Geometry array not found: {self.root / files[name]}")

    def _validate_arrays(self) -> None:
        expected_ct = (self.num_frames, self.num_cameras)
        intrinsics = self.arrays["intrinsics"]
        extrinsics = self.arrays["world_to_camera"]
        valid = self.arrays["view_valid"]
        if intrinsics.shape != expected_ct + (3, 3) or intrinsics.dtype != np.float32:
            raise ValueError(
                f"intrinsics must be float32 {expected_ct + (3, 3)}, got {intrinsics.dtype} {intrinsics.shape}."
            )
        if extrinsics.shape != expected_ct + (4, 4) or extrinsics.dtype != np.float32:
            raise ValueError(
                "world_to_camera must be float32 "
                f"{expected_ct + (4, 4)}, got {extrinsics.dtype} {extrinsics.shape}."
            )
        if valid.shape != expected_ct or valid.dtype != np.bool_:
            raise ValueError(f"view_valid must be bool {expected_ct}, got {valid.dtype} {valid.shape}.")
        if not np.isfinite(intrinsics).all() or not np.isfinite(extrinsics).all():
            raise ValueError("Camera matrices contain NaN or infinity.")
        if not np.allclose(extrinsics[..., 3, :], np.asarray([0, 0, 0, 1], dtype=np.float32)):
            raise ValueError("world_to_camera matrices must have homogeneous last row [0,0,0,1].")

        has_depth = "pseudo_depth" in self.arrays
        has_depth_valid = "pseudo_depth_valid" in self.arrays
        if has_depth != has_depth_valid:
            raise ValueError("pseudo_depth and pseudo_depth_valid must either both exist or both be absent.")
        if has_depth:
            depth = self.arrays["pseudo_depth"]
            depth_valid = self.arrays["pseudo_depth_valid"]
            if depth.ndim != 4 or depth.shape[:2] != expected_ct or depth.dtype not in (np.float16, np.float32):
                raise ValueError(
                    "pseudo_depth must be float16/float32 [frame,camera,height,width], "
                    f"got {depth.dtype} {depth.shape}."
                )
            if depth_valid.shape != expected_ct or depth_valid.dtype != np.bool_:
                raise ValueError(
                    f"pseudo_depth_valid must be bool {expected_ct}, got {depth_valid.dtype} {depth_valid.shape}."
                )

        has_agent_positions = "agent_positions_world" in self.arrays
        has_agent_valid = "agent_position_valid" in self.arrays
        if has_agent_positions != has_agent_valid:
            raise ValueError(
                "agent_positions_world and agent_position_valid must either both "
                "exist or both be absent."
            )
        if has_agent_positions:
            positions = self.arrays["agent_positions_world"]
            position_valid = self.arrays["agent_position_valid"]
            if (
                positions.ndim != 3
                or positions.shape[0] != self.num_frames
                or positions.shape[-1] != 3
                or positions.dtype != np.float32
            ):
                raise ValueError(
                    "agent_positions_world must be float32 [frame,anchor,3], "
                    f"got {positions.dtype} {positions.shape}."
                )
            expected_agent_valid = positions.shape[:2]
            if (
                position_valid.shape != expected_agent_valid
                or position_valid.dtype != np.bool_
            ):
                raise ValueError(
                    "agent_position_valid must be bool "
                    f"{expected_agent_valid}, got {position_valid.dtype} "
                    f"{position_valid.shape}."
                )
            if not 1 <= positions.shape[1] <= 4:
                raise ValueError("Geometry sidecars support between one and four action anchors.")
            if not np.isfinite(positions[position_valid]).all():
                raise ValueError("Valid agent positions contain NaN or infinity.")

        starts = self.arrays.get("episode_starts")
        ends = self.arrays.get("episode_ends")
        if (starts is None) != (ends is None):
            raise ValueError("episode_starts and episode_ends must either both exist or both be absent.")
        if starts is None:
            self.episode_starts = np.asarray([0], dtype=np.int64)
            self.episode_ends = np.asarray([self.num_frames], dtype=np.int64)
        else:
            if starts.ndim != 1 or starts.shape != ends.shape or len(starts) == 0:
                raise ValueError("Episode bounds must be aligned, non-empty 1D arrays.")
            self.episode_starts = starts
            self.episode_ends = ends
            if (
                int(starts[0]) != 0
                or int(ends[-1]) != self.num_frames
                or np.any(starts >= ends)
                or np.any(starts[1:] != ends[:-1])
            ):
                raise ValueError("Episode bounds must be contiguous and cover the complete frame range.")
        episode_geometry_valid = self.arrays.get("episode_geometry_valid")
        if episode_geometry_valid is None:
            self.episode_geometry_valid = np.ones(
                len(self.episode_starts), dtype=np.bool_
            )
        else:
            if (
                episode_geometry_valid.shape != self.episode_starts.shape
                or episode_geometry_valid.dtype != np.bool_
            ):
                raise ValueError(
                    "episode_geometry_valid must be bool [num_episodes], got "
                    f"{episode_geometry_valid.dtype} {episode_geometry_valid.shape}."
                )
            self.episode_geometry_valid = episode_geometry_valid

    def _frame_indices(self, sample_idx: int, num_steps: int) -> np.ndarray:
        if not 0 <= int(sample_idx) < self.num_frames:
            raise IndexError(f"Geometry sample index {sample_idx} is outside [0,{self.num_frames}).")
        if num_steps != len(self.observation_offsets):
            raise ValueError(
                f"Geometry observation_offsets {self.observation_offsets} do not match num_steps={num_steps}."
            )
        episode = int(np.searchsorted(self.episode_ends, sample_idx, side="right"))
        if not bool(self.episode_geometry_valid[episode]):
            raise RuntimeError(
                "Geometry was not exported for episode "
                f"{episode} (sample_idx={sample_idx}). Use a matching clean-only "
                "dataset filter or finish the full RoboTwin geometry export."
            )
        start = int(self.episode_starts[episode])
        end = int(self.episode_ends[episode])
        return np.asarray(
            [max(start, min(end - 1, int(sample_idx) + offset)) for offset in self.observation_offsets],
            dtype=np.int64,
        )

    def load(
        self,
        sample_idx: int,
        *,
        num_cameras: int,
        num_steps: int,
        target_sizes_hw: Sequence[Sequence[int]] | np.ndarray | None = None,
    ) -> TargetGeometrySample:
        if num_cameras > self.num_cameras:
            raise ValueError(
                f"Geometry sidecar has {self.num_cameras} cameras, dataset requested {num_cameras}."
            )
        frame_indices = self._frame_indices(sample_idx, num_steps)
        camera_slice = slice(0, num_cameras)
        intrinsics = torch.from_numpy(
            np.asarray(self.arrays["intrinsics"][frame_indices, camera_slice]).copy()
        ).permute(1, 0, 2, 3)
        world_to_camera = torch.from_numpy(
            np.asarray(self.arrays["world_to_camera"][frame_indices, camera_slice]).copy()
        ).permute(1, 0, 2, 3)
        view_valid = torch.from_numpy(
            np.asarray(self.arrays["view_valid"][frame_indices, camera_slice]).copy()
        ).permute(1, 0)

        if target_sizes_hw is not None:
            target_sizes = _as_hw_array(target_sizes_hw, num_cameras, name="target_sizes_hw")
            intrinsics = resize_camera_intrinsics(
                intrinsics,
                self.image_sizes_hw[:num_cameras],
                target_sizes,
            )
        else:
            target_sizes = self.image_sizes_hw[:num_cameras]

        pseudo_depth = None
        pseudo_depth_valid = None
        if "pseudo_depth" in self.arrays:
            pseudo_depth = torch.from_numpy(
                np.asarray(self.arrays["pseudo_depth"][frame_indices, camera_slice]).copy()
            ).permute(1, 0, 2, 3)
            pseudo_depth_valid = torch.from_numpy(
                np.asarray(self.arrays["pseudo_depth_valid"][frame_indices, camera_slice]).copy()
            ).permute(1, 0)

        agent_positions_world = None
        agent_position_valid = None
        if "agent_positions_world" in self.arrays:


            current_frame = int(frame_indices[0])
            agent_positions_world = torch.from_numpy(
                np.asarray(self.arrays["agent_positions_world"][current_frame]).copy()
            ).float()
            agent_position_valid = torch.from_numpy(
                np.asarray(self.arrays["agent_position_valid"][current_frame]).copy()
            ).bool()

        return TargetGeometrySample(
            camera_intrinsics_cv=intrinsics.float(),
            world_to_camera_cv=world_to_camera.float(),
            view_valid=view_valid.bool(),
            camera_image_size=torch.from_numpy(target_sizes.copy())
            .unsqueeze(1)
            .expand(num_cameras, num_steps, 2)
            .clone()
            .to(torch.int64),
            pseudo_depth=None if pseudo_depth is None else pseudo_depth.to(torch.float16),
            pseudo_depth_valid=None if pseudo_depth_valid is None else pseudo_depth_valid.bool(),
            agent_positions_world=agent_positions_world,
            agent_position_valid=agent_position_valid,
        )

    def load_temporal(
        self,
        sample_idx: int,
        *,
        num_cameras: int,
        num_steps: int,
        radius: int,
        target_sizes_hw: Sequence[Sequence[int]] | np.ndarray | None = None,
    ) -> TargetGeometryTemporalSample:
        """Load existing neighboring frames without generating new geometry."""

        if int(radius) < 0:
            raise ValueError("temporal radius must be non-negative.")
        if num_cameras > self.num_cameras:
            raise ValueError(
                f"Geometry sidecar has {self.num_cameras} cameras, dataset requested {num_cameras}."
            )
        centers = self._frame_indices(sample_idx, num_steps)
        episode = int(
            np.searchsorted(self.episode_ends, int(sample_idx), side="right")
        )
        episode_start = int(self.episode_starts[episode])
        episode_end = int(self.episode_ends[episode])
        requested = np.arange(-int(radius), int(radius) + 1, dtype=np.int64)
        frame_indices = np.stack(
            [
                np.clip(center + requested, episode_start, episode_end - 1)
                for center in centers
            ],
            axis=0,
        )
        actual_offsets = frame_indices - centers[:, None]
        camera_slice = slice(0, num_cameras)
        flattened = frame_indices.reshape(-1)
        candidates = int(frame_indices.shape[1])
        intrinsics = torch.from_numpy(
            np.asarray(
                self.arrays["intrinsics"][flattened, camera_slice]
            ).copy()
        ).reshape(num_steps, candidates, num_cameras, 3, 3).permute(
            2, 0, 1, 3, 4
        )
        world_to_camera = torch.from_numpy(
            np.asarray(
                self.arrays["world_to_camera"][flattened, camera_slice]
            ).copy()
        ).reshape(num_steps, candidates, num_cameras, 4, 4).permute(
            2, 0, 1, 3, 4
        )
        view_valid = torch.from_numpy(
            np.asarray(
                self.arrays["view_valid"][flattened, camera_slice]
            ).copy()
        ).reshape(num_steps, candidates, num_cameras).permute(2, 0, 1)

        if target_sizes_hw is not None:
            target_sizes = _as_hw_array(
                target_sizes_hw, num_cameras, name="target_sizes_hw"
            )
            intrinsics = resize_camera_intrinsics(
                intrinsics,
                self.image_sizes_hw[:num_cameras],
                target_sizes,
            )
        else:
            target_sizes = self.image_sizes_hw[:num_cameras]
        sizes = (
            torch.from_numpy(target_sizes.copy())
            .view(num_cameras, 1, 1, 2)
            .expand(num_cameras, num_steps, candidates, 2)
            .clone()
        )
        offsets = (
            torch.from_numpy(actual_offsets.copy())
            .unsqueeze(0)
            .expand(num_cameras, num_steps, candidates)
            .clone()
        )
        return TargetGeometryTemporalSample(
            camera_intrinsics_cv=intrinsics.float(),
            world_to_camera_cv=world_to_camera.float(),
            view_valid=view_valid.bool(),
            camera_image_size=sizes.to(torch.int64),
            frame_offsets=offsets.to(torch.int64),
        )


def write_target_geometry_sidecar(
    root: str | Path,
    *,
    intrinsics: np.ndarray,
    world_to_camera: np.ndarray,
    view_valid: np.ndarray,
    observation_offsets: Sequence[int],
    image_sizes_hw: Sequence[Sequence[int]] | np.ndarray,
    camera_names: Sequence[str] | None = None,
    episode_starts: np.ndarray | None = None,
    episode_ends: np.ndarray | None = None,
    episode_geometry_valid: np.ndarray | None = None,
    pseudo_depth: np.ndarray | None = None,
    pseudo_depth_valid: np.ndarray | None = None,
    agent_positions_world: np.ndarray | None = None,
    agent_position_valid: np.ndarray | None = None,
    extra_manifest: Mapping[str, Any] | None = None,
) -> Path:
    """Write a complete sidecar after validating all inputs."""

    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty geometry sidecar directory: {root}")
    root.mkdir(parents=True, exist_ok=True)

    intrinsics = np.asarray(intrinsics, dtype=np.float32)
    world_to_camera = np.asarray(world_to_camera, dtype=np.float32)
    view_valid = np.asarray(view_valid, dtype=np.bool_)
    if intrinsics.ndim != 4 or intrinsics.shape[-2:] != (3, 3):
        raise ValueError(f"intrinsics must be [F,C,3,3], got {intrinsics.shape}.")
    num_frames, num_cameras = intrinsics.shape[:2]
    if world_to_camera.shape != (num_frames, num_cameras, 4, 4):
        raise ValueError(f"world_to_camera must be {(num_frames, num_cameras, 4, 4)}.")
    if view_valid.shape != (num_frames, num_cameras):
        raise ValueError(f"view_valid must be {(num_frames, num_cameras)}.")
    image_sizes = _as_hw_array(image_sizes_hw, num_cameras, name="image_sizes_hw")
    if camera_names is None:
        camera_names = [f"camera_{index}" for index in range(num_cameras)]
    if len(camera_names) != num_cameras or len(set(camera_names)) != num_cameras:
        raise ValueError("camera_names must contain one unique name per camera.")
    if (pseudo_depth is None) != (pseudo_depth_valid is None):
        raise ValueError("pseudo_depth and pseudo_depth_valid must both be provided.")
    if (agent_positions_world is None) != (agent_position_valid is None):
        raise ValueError(
            "agent_positions_world and agent_position_valid must both be provided."
        )

    files: dict[str, str] = {}

    def save(name: str, value: np.ndarray) -> None:
        filename = f"{name}.npy"
        np.save(root / filename, value)
        files[name] = filename

    save("intrinsics", intrinsics)
    save("world_to_camera", world_to_camera)
    save("view_valid", view_valid)
    if episode_starts is not None or episode_ends is not None:
        if episode_starts is None or episode_ends is None:
            raise ValueError("episode_starts and episode_ends must both be provided.")
        save("episode_starts", np.asarray(episode_starts, dtype=np.int64))
        save("episode_ends", np.asarray(episode_ends, dtype=np.int64))
        if episode_geometry_valid is not None:
            coverage = np.asarray(episode_geometry_valid, dtype=np.bool_)
            if coverage.shape != np.asarray(episode_starts).shape:
                raise ValueError(
                    "episode_geometry_valid must match episode_starts shape."
                )
            save("episode_geometry_valid", coverage)
    elif episode_geometry_valid is not None:
        raise ValueError(
            "episode_geometry_valid requires explicit episode bounds."
        )
    if pseudo_depth is not None:
        pseudo_depth = np.asarray(pseudo_depth)
        if pseudo_depth.ndim != 4 or pseudo_depth.shape[:2] != (num_frames, num_cameras):
            raise ValueError("pseudo_depth must be [F,C,H,W].")
        save("pseudo_depth", pseudo_depth.astype(np.float16))
        save("pseudo_depth_valid", np.asarray(pseudo_depth_valid, dtype=np.bool_))
    if agent_positions_world is not None:
        agent_positions_world = np.asarray(agent_positions_world, dtype=np.float32)
        agent_position_valid = np.asarray(agent_position_valid, dtype=np.bool_)
        if (
            agent_positions_world.ndim != 3
            or agent_positions_world.shape[0] != num_frames
            or agent_positions_world.shape[-1] != 3
        ):
            raise ValueError(
                "agent_positions_world must be [F,A,3], got "
                f"{agent_positions_world.shape}."
            )
        if agent_position_valid.shape != agent_positions_world.shape[:2]:
            raise ValueError(
                "agent_position_valid must match [F,A], got "
                f"{agent_position_valid.shape}."
            )
        if not np.isfinite(agent_positions_world[agent_position_valid]).all():
            raise ValueError("Valid agent positions contain NaN or infinity.")
        save("agent_positions_world", agent_positions_world)
        save("agent_position_valid", agent_position_valid)

    manifest = {
        "format": FORMAT_NAME,
        "status": "complete",
        "coordinate_convention": "opencv_x_right_y_down_z_forward",
        "extrinsic_convention": "world_to_camera",
        "num_frames": num_frames,
        "num_cameras": num_cameras,
        "camera_names": list(camera_names),
        "observation_offsets": [int(value) for value in observation_offsets],
        "image_sizes_hw": image_sizes.tolist(),
        "files": files,
    }
    if extra_manifest:
        reserved = set(manifest)
        overlap = reserved.intersection(extra_manifest)
        if overlap:
            raise ValueError(f"extra_manifest may not override reserved keys: {sorted(overlap)}")
        manifest.update(dict(extra_manifest))
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


    TargetGeometrySidecar(root)
    return root
