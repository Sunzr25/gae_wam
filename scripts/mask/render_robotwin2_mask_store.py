#!/usr/bin/env python3
"""Render original/overlay grids from a RoboTwin packed mask sidecar."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from scripts.geometry.export_robotwin2_official_raw import (
    RAW_CAMERA_NAMES,
    _episode_members,
)


DISPLAY_CAMERA_NAMES = ("head", "left wrist", "right wrist")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mask-store", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--global-episode", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-frames", type=int, default=5)
    return parser


def _load_masks(
    root: Path,
    global_episode: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["format"] != "packed_frames_subset_v1":
        raise ValueError("This renderer currently expects packed_frames_subset_v1.")
    selected = np.load(root / manifest["files"]["selected_episode_indices"])
    positions = np.flatnonzero(selected == global_episode)
    if len(positions) != 1:
        raise KeyError(f"Episode {global_episode} is not uniquely covered by {root}.")
    position = int(positions[0])
    starts = np.load(root / manifest["files"]["episode_starts"])
    ends = np.load(root / manifest["files"]["episode_ends"])
    stored_starts = np.load(root / manifest["files"]["selected_stored_starts"])
    stored_start = int(stored_starts[position])
    length = int(ends[global_episode] - starts[global_episode])
    packed = np.load(root / manifest["files"]["masks"], mmap_mode="r")
    masks = np.unpackbits(
        np.asarray(packed[stored_start : stored_start + length]),
        axis=-1,
        count=int(manifest["width"]),
        bitorder="big",
    ).astype(np.bool_)
    valid = np.asarray(
        np.load(root / manifest["files"]["valid"], mmap_mode="r")[
            stored_start : stored_start + length
        ]
    )
    confidence = np.asarray(
        np.load(root / manifest["files"]["confidence"], mmap_mode="r")[
            stored_start : stored_start + length
        ]
    )
    return masks, valid, confidence


def _decode_rgb(episode: object, camera: str, frame_index: int) -> Image.Image:
    encoded = bytes(episode[f"observation/{camera}/rgb"][frame_index])
    return Image.open(io.BytesIO(encoded)).convert("RGB")


def _overlay(rgb: Image.Image, mask: np.ndarray) -> Image.Image:
    resized = Image.fromarray(mask.astype(np.uint8) * 255).resize(
        rgb.size,
        resample=Image.Resampling.NEAREST,
    )
    tint = Image.new("RGB", rgb.size, (30, 235, 120))
    alpha = resized.point(lambda value: 118 if value else 0)
    return Image.composite(tint, rgb, alpha)


def render(args: argparse.Namespace) -> None:
    masks, valid, confidence = _load_masks(args.mask_store, args.global_episode)
    length = len(masks)
    frame_indices = np.unique(
        np.rint(np.linspace(0, length - 1, args.num_frames)).astype(np.int64)
    )
    local_episode = args.global_episode % 550
    with zipfile.ZipFile(args.archive) as archive:
        members = _episode_members(archive)
        member = members[local_episode]
        import h5py

        with archive.open(member) as handle:
            payload = io.BytesIO(handle.read())
        with h5py.File(payload, "r") as episode:
            sample = _decode_rgb(episode, RAW_CAMERA_NAMES[0], int(frame_indices[0]))
            cell_w, image_h = sample.size
            label_h = 30
            cell_h = image_h + label_h
            canvas = Image.new(
                "RGB",
                (cell_w * len(frame_indices), cell_h * len(RAW_CAMERA_NAMES) * 2),
                (20, 24, 30),
            )
            draw = ImageDraw.Draw(canvas)
            for camera_index, (raw_name, display_name) in enumerate(
                zip(RAW_CAMERA_NAMES, DISPLAY_CAMERA_NAMES, strict=True)
            ):
                for column, frame_index in enumerate(frame_indices):
                    rgb = _decode_rgb(episode, raw_name, int(frame_index))
                    mask = masks[int(frame_index), camera_index]
                    area = float(mask.mean())
                    is_valid = bool(valid[int(frame_index), camera_index])
                    score = float(confidence[int(frame_index), camera_index])
                    for variant, image in enumerate((rgb, _overlay(rgb, mask))):
                        row = camera_index * 2 + variant
                        x = column * cell_w
                        y = row * cell_h
                        canvas.paste(image, (x, y + label_h))
                        status = "valid" if is_valid else "invalid"
                        label = (
                            f"{display_name} | {'RGB' if variant == 0 else 'overlay'} "
                            f"| t={int(frame_index)} | {status} "
                            f"c={score:.2f} a={area:.3f}"
                        )
                        draw.text(
                            (x + 5, y + 8),
                            label,
                            fill=(205, 255, 220) if is_valid else (255, 170, 170),
                        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)
    print(args.output)


def main() -> int:
    args = _parser().parse_args()
    render(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
