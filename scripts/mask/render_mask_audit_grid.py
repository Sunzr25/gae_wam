#!/usr/bin/env python3
"""Render random RGB/mask overlays from a packed LIBERO mask store."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw


def read_frame(path: Path, frame_index: int) -> np.ndarray:
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index == frame_index:
                return frame.to_rgb().to_ndarray()
    raise IndexError(f"Frame {frame_index} not found in {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument(
        "--sampling",
        choices=("random", "episode"),
        default="random",
        help="Random frame-camera pairs or one representative per processed episode-camera.",
    )
    parser.add_argument(
        "--camera",
        choices=("both", "external", "wrist"),
        default="both",
    )
    parser.add_argument(
        "--include-invalid",
        action="store_true",
        help="Sample processed frames even when no valid mask exists, for failure review.",
    )
    args = parser.parse_args()

    store = args.store.resolve()
    with (store / "manifest.json").open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    files = manifest["files"]
    masks = np.load(store / files["masks"], mmap_mode="r", allow_pickle=False)
    valid = np.load(store / files["valid"], mmap_mode="r", allow_pickle=False)
    confidence = np.load(store / files["confidence"], mmap_mode="r", allow_pickle=False)
    processed = np.load(store / files["processed"], mmap_mode="r", allow_pickle=False)
    episode_starts = np.load(store / files["episode_starts"], allow_pickle=False)
    episode_ends = np.load(store / files["episode_ends"], allow_pickle=False)
    with (store / files["episodes"]).open("r", encoding="utf-8") as f:
        episodes = [json.loads(line) for line in f if line.strip()]

    valid_array = np.asarray(valid, dtype=np.bool_).copy()
    candidate_array = (
        np.asarray(processed, dtype=np.bool_).copy() if args.include_invalid else valid_array.copy()
    )
    if args.camera != "both":
        camera_index = 0 if args.camera == "external" else 1
        camera_filter = np.zeros_like(candidate_array)
        camera_filter[:, camera_index] = True
        candidate_array &= camera_filter
    candidates = np.argwhere(candidate_array)
    if len(candidates) == 0:
        raise RuntimeError("Mask store has no valid frame-camera pairs.")
    if args.sampling == "random":
        rng = np.random.default_rng(args.seed)
        count = min(args.num_samples, len(candidates))
        selected = candidates[rng.choice(len(candidates), size=count, replace=False)]
    else:
        selected_values: list[tuple[int, int]] = []
        camera_indices = range(valid_array.shape[1])
        if args.camera != "both":
            camera_indices = (0,) if args.camera == "external" else (1,)
        for start, end in zip(episode_starts, episode_ends):
            start, end = int(start), int(end)
            if not np.asarray(processed[start:end]).any():
                continue
            midpoint = (start + end - 1) / 2
            for camera_index in camera_indices:
                episode_candidates = np.flatnonzero(candidate_array[start:end, camera_index]) + start
                if episode_candidates.size:
                    frame_index = int(
                        episode_candidates[np.argmin(np.abs(episode_candidates - midpoint))]
                    )
                    selected_values.append((frame_index, camera_index))
        selected = np.asarray(selected_values[: args.num_samples], dtype=np.int64)
        if selected.size == 0:
            raise RuntimeError("No valid representative found for a processed episode.")

    width, height = int(manifest["width"]), int(manifest["height"])
    tiles: list[Image.Image] = []
    for global_index, camera_index in selected:
        global_index, camera_index = int(global_index), int(camera_index)
        episode_position = int(np.searchsorted(episode_ends, global_index, side="right"))
        episode = episodes[episode_position]
        local_frame = global_index - int(episode["global_start"])
        camera_key = manifest["camera_keys"][camera_index]
        chunk = int(episode["episode_index"]) // 1000
        path = (
            args.data_root.resolve()
            / episode["suite"]
            / "videos"
            / f"chunk-{chunk:03d}"
            / camera_key
            / f"episode_{int(episode['episode_index']):06d}.mp4"
        )
        rgb = Image.fromarray(read_frame(path, local_frame)).resize(
            (width, height),
            Image.Resampling.BILINEAR,
        )
        binary = np.unpackbits(
            np.asarray(masks[global_index, camera_index]),
            axis=-1,
            count=width,
            bitorder="big",
        ).astype(bool)
        rgb_array = np.asarray(rgb).copy()
        color = np.zeros_like(rgb_array)
        color[..., 0] = 255
        rgb_array[binary] = (
            0.55 * rgb_array[binary].astype(np.float32)
            + 0.45 * color[binary].astype(np.float32)
        ).astype(np.uint8)
        tile = Image.fromarray(rgb_array)
        draw = ImageDraw.Draw(tile)
        label = (
            f"{episode['suite'].replace('_no_noops_lerobot', '')} "
            f"ep{episode['episode_index']} f{local_frame} "
            f"cam{camera_index} p={float(confidence[global_index, camera_index]):.2f}"
        )
        draw.rectangle((0, 0, width, 18), fill=(0, 0, 0))
        label_color = (255, 255, 255) if bool(valid[global_index, camera_index]) else (255, 96, 96)
        draw.text((4, 3), label, fill=label_color)
        task_label = str(episode["task"])
        draw.rectangle((0, height - 18, width, height), fill=(0, 0, 0))
        draw.text((4, height - 15), task_label[:60], fill=(255, 255, 255))
        tiles.append(tile)

    columns = max(1, args.columns)
    rows = math.ceil(len(tiles) / columns)
    grid = Image.new("RGB", (columns * width, rows * height), color=(20, 20, 20))
    for index, tile in enumerate(tiles):
        grid.paste(tile, ((index % columns) * width, (index // columns) * height))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    grid.save(args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
