#!/usr/bin/env python3
"""Render aligned V1/V2 overlays for processed episode-camera pairs."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import av
import numpy as np
from PIL import Image, ImageDraw


def load_store(root: Path) -> dict[str, Any]:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    with (root / files["episodes"]).open("r", encoding="utf-8") as f:
        episodes = [json.loads(line) for line in f if line.strip()]
    return {
        "root": root,
        "manifest": manifest,
        "episodes": episodes,
        "masks": np.load(root / files["masks"], mmap_mode="r", allow_pickle=False),
        "valid": np.load(root / files["valid"], mmap_mode="r", allow_pickle=False),
        "confidence": np.load(
            root / files["confidence"], mmap_mode="r", allow_pickle=False
        ),
        "processed": np.load(
            root / files["processed"], mmap_mode="r", allow_pickle=False
        ),
        "episode_starts": np.load(
            root / files["episode_starts"], allow_pickle=False
        ),
        "episode_ends": np.load(root / files["episode_ends"], allow_pickle=False),
    }


def validate_alignment(v1: dict[str, Any], v2: dict[str, Any]) -> None:
    keys = ("num_frames", "num_cameras", "height", "width", "camera_keys")
    mismatches = [
        key
        for key in keys
        if v1["manifest"].get(key) != v2["manifest"].get(key)
    ]
    if mismatches or v1["episodes"] != v2["episodes"]:
        raise ValueError(f"V1/V2 stores are not frame aligned: {mismatches}")


def read_frames(path: Path, indices: list[int]) -> dict[int, np.ndarray]:
    requested = set(indices)
    frames: dict[int, np.ndarray] = {}
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index in requested:
                frames[index] = frame.to_rgb().to_ndarray()
            if len(frames) == len(requested):
                break
    missing = sorted(requested - set(frames))
    if missing:
        raise IndexError(f"Frames not found in {path}: {missing}")
    return frames


def unpack_mask(store: dict[str, Any], frame: int, camera: int) -> np.ndarray:
    width = int(store["manifest"]["width"])
    return np.unpackbits(
        np.asarray(store["masks"][frame, camera]),
        axis=-1,
        count=width,
        bitorder="big",
    ).astype(bool)


def overlay(
    rgb: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    title: str,
    valid: bool,
) -> Image.Image:
    height, width = mask.shape
    image = Image.fromarray(rgb).resize((width, height), Image.Resampling.BILINEAR)
    array = np.asarray(image).copy()
    tint = np.zeros_like(array)
    tint[:] = color
    array[mask] = (
        0.5 * array[mask].astype(np.float32)
        + 0.5 * tint[mask].astype(np.float32)
    ).astype(np.uint8)
    panel = Image.fromarray(array)
    draw = ImageDraw.Draw(panel)
    draw.rectangle((0, 0, width, 18), fill=(0, 0, 0))
    draw.text((4, 3), title, fill=(255, 255, 255) if valid else (255, 96, 96))
    return panel


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")[:80]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--v1-store", type=Path, required=True)
    parser.add_argument("--v2-store", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples-per-camera", type=int, default=6)
    parser.add_argument("--columns", type=int, default=2)
    parser.add_argument(
        "--episode-position",
        type=int,
        action="append",
        help="Render only this global episode position; repeat to select multiple episodes.",
    )
    args = parser.parse_args()

    v1 = load_store(args.v1_store.resolve())
    v2 = load_store(args.v2_store.resolve())
    validate_alignment(v1, v2)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    width = int(v2["manifest"]["width"])
    height = int(v2["manifest"]["height"])
    records: list[dict[str, Any]] = []
    selected_positions = (
        set(args.episode_position) if args.episode_position is not None else None
    )

    for position, episode in enumerate(v2["episodes"]):
        if selected_positions is not None and position not in selected_positions:
            continue
        start = int(v2["episode_starts"][position])
        end = int(v2["episode_ends"][position])
        for camera_index, camera_key in enumerate(v2["manifest"]["camera_keys"]):
            processed = np.asarray(v2["processed"][start:end, camera_index], dtype=bool)
            if not processed.all():
                continue
            sample_count = min(max(args.samples_per_camera, 1), end - start)
            local_indices = [
                int(value)
                for value in sorted(
                    set(np.linspace(0, end - start - 1, sample_count).round().astype(int))
                )
            ]
            chunk = int(episode["episode_index"]) // 1000
            video = (
                args.data_root.resolve()
                / episode["suite"]
                / "videos"
                / f"chunk-{chunk:03d}"
                / camera_key
                / f"episode_{int(episode['episode_index']):06d}.mp4"
            )
            rgb_frames = read_frames(video, local_indices)
            tiles: list[Image.Image] = []
            frame_records: list[dict[str, Any]] = []
            for local_frame in local_indices:
                global_frame = start + local_frame
                v1_valid = bool(v1["valid"][global_frame, camera_index])
                v2_valid = bool(v2["valid"][global_frame, camera_index])
                left = overlay(
                    rgb_frames[local_frame],
                    unpack_mask(v1, global_frame, camera_index),
                    (255, 32, 32),
                    f"V1 f{local_frame} p={float(v1['confidence'][global_frame, camera_index]):.2f}",
                    v1_valid,
                )
                right = overlay(
                    rgb_frames[local_frame],
                    unpack_mask(v2, global_frame, camera_index),
                    (32, 220, 80),
                    f"V2 f{local_frame} p={float(v2['confidence'][global_frame, camera_index]):.2f}",
                    v2_valid,
                )
                pair = Image.new("RGB", (2 * width, height), color=(20, 20, 20))
                pair.paste(left, (0, 0))
                pair.paste(right, (width, 0))
                tiles.append(pair)
                frame_records.append(
                    {
                        "local_frame": local_frame,
                        "global_frame": global_frame,
                        "v1_valid": v1_valid,
                        "v2_valid": v2_valid,
                    }
                )
            columns = max(args.columns, 1)
            rows = math.ceil(len(tiles) / columns)
            grid = Image.new(
                "RGB", (columns * 2 * width, rows * height), color=(20, 20, 20)
            )
            for index, tile in enumerate(tiles):
                grid.paste(
                    tile,
                    ((index % columns) * 2 * width, (index // columns) * height),
                )
            name = (
                f"{position:04d}_ep{int(episode['episode_index']):06d}_"
                f"cam{camera_index}_{slug(str(episode['task']))}.png"
            )
            grid.save(output_dir / name)
            records.append(
                {
                    "image": name,
                    "suite": episode["suite"],
                    "episode_index": int(episode["episode_index"]),
                    "task": episode["task"],
                    "camera_index": camera_index,
                    "camera_key": camera_key,
                    "frames": frame_records,
                }
            )

    index_path = output_dir / "index.json"
    index_path.write_text(
        json.dumps({"comparisons": records}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"images": len(records), "index": str(index_path)}, indent=2))


if __name__ == "__main__":
    main()
