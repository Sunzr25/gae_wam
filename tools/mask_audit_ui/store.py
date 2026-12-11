"""Read-only access to ``packed_frames_v1`` stores and LIBERO AV1 videos."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any, Iterator

import numpy as np
from PIL import Image


CAMERA_ALIASES = {
    "observation.images.image": "external",
    "observation.images.wrist_image": "wrist",
}


class StoreError(RuntimeError):
    """A mask store is missing, corrupt, or incompatible."""


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise StoreError(f"Missing required file: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise StoreError(f"Cannot read JSON file {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise StoreError(f"Expected a JSON object in {path}")
    return value


@dataclass(frozen=True)
class Episode:
    position: int
    suite: str
    episode_index: int
    task: str
    length: int
    global_start: int
    global_end: int


@dataclass(frozen=True)
class FrameLocation:
    episode: Episode
    global_frame: int
    local_frame: int


class MaskStore:
    """Validated, mmap-backed reader for one packed mask store."""

    REQUIRED_ARRAYS = (
        "masks",
        "valid",
        "confidence",
        "processed",
        "area_ratio",
        "episode_starts",
        "episode_ends",
    )

    def __init__(self, root: str | Path, data_root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.data_root = Path(data_root).expanduser().resolve()
        manifest_path = self.root / "manifest.json"
        try:
            manifest_bytes = manifest_path.read_bytes()
        except OSError as exc:
            raise StoreError(f"Cannot read manifest {manifest_path}: {exc}") from exc
        try:
            self.manifest = json.loads(manifest_bytes)
        except json.JSONDecodeError as exc:
            raise StoreError(f"Invalid manifest JSON {manifest_path}: {exc}") from exc
        if not isinstance(self.manifest, dict):
            raise StoreError(f"Manifest must be a JSON object: {manifest_path}")
        if self.manifest.get("format") != "packed_frames_v1":
            raise StoreError(
                f"Unsupported mask format {self.manifest.get('format')!r}; "
                "expected 'packed_frames_v1'."
            )
        self.manifest_sha = sha256_bytes(manifest_bytes)
        self.files = self.manifest.get("files")
        if not isinstance(self.files, dict):
            raise StoreError("Manifest has no valid 'files' mapping.")
        self.arrays: dict[str, np.ndarray] = {}
        for name in self.REQUIRED_ARRAYS:
            relative = self.files.get(name)
            if not isinstance(relative, str):
                raise StoreError(f"Manifest is missing files.{name}.")
            path = self.root / relative
            try:
                self.arrays[name] = np.load(path, mmap_mode="r", allow_pickle=False)
            except (OSError, ValueError) as exc:
                raise StoreError(f"Cannot mmap {name} array {path}: {exc}") from exc

        self.camera_keys = tuple(str(v) for v in self.manifest.get("camera_keys", []))
        if len(self.camera_keys) != int(self.manifest.get("num_cameras", -1)):
            raise StoreError("camera_keys and num_cameras disagree.")
        if len(self.camera_keys) != 2:
            raise StoreError(
                f"Expected external and wrist cameras, got {self.camera_keys!r}."
            )
        self.height = int(self.manifest.get("height", 0))
        self.width = int(self.manifest.get("width", 0))
        self.num_frames = int(self.manifest.get("num_frames", 0))
        expected_shapes = {
            "masks": (
                self.num_frames,
                len(self.camera_keys),
                self.height,
                (self.width + 7) // 8,
            ),
            "valid": (self.num_frames, len(self.camera_keys)),
            "confidence": (self.num_frames, len(self.camera_keys)),
            "processed": (self.num_frames, len(self.camera_keys)),
            "area_ratio": (self.num_frames, len(self.camera_keys)),
        }
        for name, expected in expected_shapes.items():
            if self.arrays[name].shape != expected:
                raise StoreError(
                    f"Unexpected {name} shape {self.arrays[name].shape}; expected {expected}."
                )

        episodes_name = self.files.get("episodes")
        if not isinstance(episodes_name, str):
            raise StoreError("Manifest is missing files.episodes.")
        self.episodes = self._read_episodes(self.root / episodes_name)
        self.episode_starts = self.arrays["episode_starts"]
        self.episode_ends = self.arrays["episode_ends"]
        if len(self.episodes) != len(self.episode_starts) or len(self.episodes) != len(
            self.episode_ends
        ):
            raise StoreError(
                "Episode metadata and boundary arrays have different lengths."
            )
        for episode, start, end in zip(
            self.episodes, self.episode_starts, self.episode_ends, strict=True
        ):
            if episode.global_start != int(start) or episode.global_end != int(end):
                raise StoreError(
                    f"Episode boundary mismatch at position {episode.position}."
                )
        if self.episodes and self.episodes[-1].global_end != self.num_frames:
            raise StoreError(
                "Last episode boundary does not match manifest.num_frames."
            )

        prompt_stats_name = self.files.get("prompt_stats", "prompt_stats.json")
        prompt_stats_path = self.root / str(prompt_stats_name)
        self.prompt_stats_error: str | None = None
        if prompt_stats_path.exists():
            try:
                self.prompt_stats = _load_json(prompt_stats_path)
            except StoreError as exc:
                self.prompt_stats = {}
                self.prompt_stats_error = str(exc)
        else:
            self.prompt_stats = {}
            self.prompt_stats_error = (
                f"Missing optional prompt stats: {prompt_stats_path}"
            )

        self.prompt_map_sha = str(self.manifest.get("prompt_map_sha256") or "unknown")
        self.checkpoint_sha = str(self.manifest.get("checkpoint_sha256") or "unknown")
        masks_stat = (self.root / self.files["masks"]).stat()
        version_payload = {
            "manifest_sha256": self.manifest_sha,
            "format": self.manifest.get("format"),
            "generator": self.manifest.get("generator"),
            "sam_version": self.manifest.get("sam_version"),
            "checkpoint_sha256": self.manifest.get("checkpoint_sha256"),
            "prompt_map_sha256": self.manifest.get("prompt_map_sha256"),
            "height": self.height,
            "width": self.width,
            "camera_keys": self.camera_keys,


            "masks_file": {
                "size": masks_stat.st_size,
                "mtime_ns": masks_stat.st_mtime_ns,
            },
            "quality": {
                "confidence_threshold": self.manifest.get("confidence_threshold"),
                "min_area_ratio": self.manifest.get("min_area_ratio"),
                "max_area_ratio": self.manifest.get("max_area_ratio"),
            },
        }
        self.mask_version_hash = sha256_bytes(
            json.dumps(version_payload, sort_keys=True).encode("utf-8")
        )

    def _read_episodes(self, path: Path) -> list[Episode]:
        episodes: list[Episode] = []
        try:
            with path.open("r", encoding="utf-8") as handle:
                for position, line in enumerate(handle):
                    if not line.strip():
                        continue
                    value = json.loads(line)
                    episodes.append(
                        Episode(
                            position=len(episodes),
                            suite=str(value["suite"]),
                            episode_index=int(value["episode_index"]),
                            task=str(value["task"]),
                            length=int(value["length"]),
                            global_start=int(value["global_start"]),
                            global_end=int(value["global_end"]),
                        )
                    )
        except FileNotFoundError as exc:
            raise StoreError(f"Missing required file: {path}") from exc
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise StoreError(f"Invalid episodes JSONL {path}: {exc}") from exc
        return episodes

    @property
    def complete(self) -> bool:
        return self.manifest.get("status") == "complete"

    @property
    def status(self) -> str:
        return str(self.manifest.get("status", "unknown"))

    def camera_name(self, camera_index: int) -> str:
        try:
            key = self.camera_keys[camera_index]
        except IndexError as exc:
            raise StoreError(f"Camera index out of range: {camera_index}") from exc
        return CAMERA_ALIASES.get(key, key)

    def camera_index(self, camera: str | int) -> int:
        if isinstance(camera, int):
            if 0 <= camera < len(self.camera_keys):
                return camera
            raise StoreError(f"Camera index out of range: {camera}")
        for index, key in enumerate(self.camera_keys):
            if camera in {key, CAMERA_ALIASES.get(key)}:
                return index
        raise StoreError(f"Unknown camera {camera!r}; expected external or wrist.")

    def locate(self, global_frame: int) -> FrameLocation:
        if not 0 <= global_frame < self.num_frames:
            raise StoreError(
                f"Global frame {global_frame} is outside 0..{self.num_frames - 1}."
            )
        position = int(np.searchsorted(self.episode_ends, global_frame, side="right"))
        if position >= len(self.episodes):
            raise StoreError(
                f"Cannot locate global frame {global_frame} in an episode."
            )
        episode = self.episodes[position]
        if global_frame < episode.global_start:
            raise StoreError(
                f"Global frame {global_frame} falls in an episode-index gap."
            )
        return FrameLocation(episode, global_frame, global_frame - episode.global_start)

    def global_frame(self, episode_position: int, local_frame: int) -> int:
        try:
            episode = self.episodes[episode_position]
        except IndexError as exc:
            raise StoreError(
                f"Episode position out of range: {episode_position}"
            ) from exc
        if not 0 <= local_frame < episode.length:
            raise StoreError(
                f"Local frame {local_frame} outside episode length {episode.length}."
            )
        return episode.global_start + local_frame

    def decode_mask(self, global_frame: int, camera: str | int) -> np.ndarray:
        camera_index = self.camera_index(camera)
        packed = self.arrays["masks"][global_frame, camera_index]
        return np.unpackbits(
            packed,
            axis=-1,
            count=self.width,
            bitorder="big",
        ).astype(np.bool_, copy=False)

    def video_path(self, episode: Episode, camera: str | int) -> Path:
        camera_index = self.camera_index(camera)
        chunk = episode.episode_index // 1000
        return (
            self.data_root
            / episode.suite
            / "videos"
            / f"chunk-{chunk:03d}"
            / self.camera_keys[camera_index]
            / f"episode_{episode.episode_index:06d}.mp4"
        )

    def prompts(self, episode: Episode, camera: str | int) -> list[dict[str, Any]]:
        camera_index = self.camera_index(camera)
        key = f"{episode.suite}|{episode.episode_index}|{camera_index}"
        value = self.prompt_stats.get(key, {})
        prompts = value.get("prompts", []) if isinstance(value, dict) else []
        return prompts if isinstance(prompts, list) else []

    def iter_chunks(self, chunk_size: int = 32768) -> Iterator[tuple[int, int]]:
        for start in range(0, self.num_frames, chunk_size):
            yield start, min(start + chunk_size, self.num_frames)

    def sample_metadata(self, global_frame: int, camera: str | int) -> dict[str, Any]:
        camera_index = self.camera_index(camera)
        location = self.locate(global_frame)
        prompts = self.prompts(location.episode, camera_index)
        return {
            "suite": location.episode.suite,
            "task": location.episode.task,
            "episode_position": location.episode.position,
            "episode_index": location.episode.episode_index,
            "local_frame": location.local_frame,
            "global_frame": global_frame,
            "camera_index": camera_index,
            "camera": self.camera_name(camera_index),
            "camera_key": self.camera_keys[camera_index],
            "processed": bool(self.arrays["processed"][global_frame, camera_index]),
            "valid": bool(self.arrays["valid"][global_frame, camera_index]),
            "confidence": float(self.arrays["confidence"][global_frame, camera_index]),
            "area_ratio": float(self.arrays["area_ratio"][global_frame, camera_index]),
            "prompts": prompts,
            "prompt": "; ".join(str(item.get("text", "")) for item in prompts),
            "manifest_sha": self.manifest_sha,
            "prompt_map_sha": self.prompt_map_sha,
            "checkpoint_sha": self.checkpoint_sha,
            "mask_version_hash": self.mask_version_hash,
        }


class VideoFrameCache:
    """Thread-safe, size-bounded LRU cache for demand-decoded video frames."""

    def __init__(self, max_frames: int = 96):
        if max_frames < 1:
            raise ValueError("max_frames must be positive")
        self.max_frames = max_frames
        self._frames: OrderedDict[tuple[str, int], np.ndarray] = OrderedDict()
        self._lock = RLock()

    def read(self, path: str | Path, frame_index: int) -> np.ndarray:
        return self.read_many(path, [frame_index])[frame_index]

    def read_many(
        self, path: str | Path, frame_indices: list[int]
    ) -> dict[int, np.ndarray]:
        """Decode nearby requested frames with one AV1 pass and cache them."""

        path = Path(path).resolve()
        requested = sorted(set(int(value) for value in frame_indices))
        if not requested:
            return {}
        if requested[0] < 0:
            raise IndexError(f"Negative frame index: {requested[0]}")
        results: dict[int, np.ndarray] = {}
        with self._lock:
            for frame_index in requested:
                key = (str(path), frame_index)
                cached = self._frames.get(key)
                if cached is not None:
                    self._frames.move_to_end(key)
                    results[frame_index] = cached.copy()
        missing = set(requested) - set(results)
        if not missing:
            return results
        if not path.exists():
            raise FileNotFoundError(f"Video is missing: {path}")
        try:
            import av
        except ImportError as exc:
            raise RuntimeError(
                "PyAV is required to decode LIBERO AV1 video. Install tools/mask_audit_ui/requirements.txt."
            ) from exc
        try:
            with av.open(str(path)) as container:
                for index, frame in enumerate(container.decode(video=0)):
                    if index in missing:
                        decoded = frame.to_rgb().to_ndarray()
                        decoded.setflags(write=False)
                        results[index] = decoded.copy()
                        with self._lock:
                            key = (str(path), index)
                            self._frames[key] = decoded
                            self._frames.move_to_end(key)
                            while len(self._frames) > self.max_frames:
                                self._frames.popitem(last=False)
                        missing.remove(index)
                    if not missing:
                        break
        except Exception as exc:
            raise RuntimeError(
                f"Failed to decode {path} frames {requested}: {exc}"
            ) from exc
        if missing:
            raise IndexError(
                f"Frames {sorted(missing)} are not present in video {path}"
            )
        return {index: results[index] for index in requested}

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()


def render_views(
    rgb: np.ndarray,
    mask: np.ndarray,
    *,
    alpha: float = 0.38,
    color: tuple[int, int, int] = (255, 48, 96),
) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Return resized RGB, detail-preserving overlay, and mask-only images."""

    rgb_image = (
        Image.fromarray(rgb)
        .convert("RGB")
        .resize((mask.shape[1], mask.shape[0]), Image.Resampling.BILINEAR)
    )
    rgb_array = np.asarray(rgb_image).copy()
    overlay = rgb_array.copy()
    if mask.any():
        tint = np.empty_like(overlay)
        tint[...] = color
        overlay[mask] = np.clip(
            (1.0 - alpha) * overlay[mask].astype(np.float32)
            + alpha * tint[mask].astype(np.float32),
            0,
            255,
        ).astype(np.uint8)
    mask_only = np.zeros_like(rgb_array)
    mask_only[mask] = color
    return rgb_image, Image.fromarray(overlay), Image.fromarray(mask_only)
