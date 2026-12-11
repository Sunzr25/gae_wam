#!/usr/bin/env python3
"""Render an RGB/mask contact sheet for one selected Astribot episode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scripts.mask.generate_astribot_sam3_masks import CAMERA_KEYS, CAMERA_NAMES


def _decode_selected(video: Path, selected: set[int]) -> dict[int, Image.Image]:
    try:
        import av
    except ImportError as error:
        raise RuntimeError("PyAV is required to render Astribot previews.") from error
    outputs: dict[int, Image.Image] = {}
    with av.open(str(video)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index in selected:
                outputs[index] = Image.fromarray(frame.to_ndarray(format="rgb24"), mode="RGB")
            if len(outputs) == len(selected):
                break
    missing = selected.difference(outputs)
    if missing:
        raise ValueError(f"Frames {sorted(missing)} are missing from {video}.")
    return outputs


def _overlay(image: Image.Image, mask: np.ndarray, *, valid: bool) -> Image.Image:
    image = image.convert("RGB")
    mask_image = Image.fromarray(mask.astype(np.uint8) * 255, mode="L").resize(
        image.size, Image.Resampling.NEAREST
    )

    tint = Image.new("RGB", image.size, (0, 235, 255))
    alpha = mask_image.point(lambda value: 155 if value else 0)
    output = Image.composite(tint, image, alpha)
    if not valid:
        draw = ImageDraw.Draw(output)
        draw.rectangle((0, 0, output.width - 1, output.height - 1), outline=(255, 210, 0), width=8)
    return output


def render(
    mask_store: Path,
    output: Path,
    *,
    selected_position: int,
    fractions: list[float],
    cell_width: int,
) -> Path:
    root = mask_store.resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    selected = np.load(root / files["selected_episode_indices"], allow_pickle=False)
    stored_starts = np.load(root / files["selected_stored_starts"], allow_pickle=False)
    if not 0 <= selected_position < len(selected):
        raise IndexError(f"selected-position {selected_position} outside [0,{len(selected)}).")
    episodes = [json.loads(line) for line in (root / files["episodes"]).read_text().splitlines() if line]
    episode = episodes[int(selected[selected_position])]
    frame_count = int(episode["length"])
    frame_indices = sorted(
        {int(round(value * max(frame_count - 1, 0))) for value in fractions}
    )
    stored_start = int(stored_starts[selected_position])
    packed = np.load(root / files["masks"], mmap_mode="r", allow_pickle=False)
    valid = np.load(root / files["valid"], mmap_mode="r", allow_pickle=False)
    confidence = np.load(root / files["confidence"], mmap_mode="r", allow_pickle=False)
    masks = np.unpackbits(
        np.asarray(packed[stored_start : stored_start + frame_count]),
        axis=-1,
        count=int(manifest["width"]),
        bitorder="big",
    ).astype(bool)
    root_info = manifest["roots"][int(episode["root_index"])]
    dataset_root = Path(root_info["path"])
    template = str(root_info["video_path"])
    cell_height = round(cell_width * 9 / 16)
    label_height = 30
    canvas = Image.new(
        "RGB",
        (cell_width * len(frame_indices), (cell_height + label_height) * len(CAMERA_NAMES)),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    for camera_index, (camera_name, video_key) in enumerate(zip(CAMERA_NAMES, CAMERA_KEYS, strict=True)):
        video = dataset_root / template.format(
            episode_chunk=int(episode["episode_chunk"]),
            episode_index=int(episode["local_episode"]),
            video_key=video_key,
        )
        frames = _decode_selected(video, set(frame_indices))
        y = camera_index * (cell_height + label_height)
        for column, frame_index in enumerate(frame_indices):
            image = _overlay(
                frames[frame_index],
                masks[frame_index, camera_index],
                valid=bool(valid[stored_start + frame_index, camera_index]),
            ).resize((cell_width, cell_height), Image.Resampling.LANCZOS)
            x = column * cell_width
            canvas.paste(image, (x, y + label_height))
            draw.text(
                (x + 5, y + 7),
                f"{camera_name} f={frame_index} valid={int(valid[stored_start + frame_index, camera_index])} "
                f"conf={float(confidence[stored_start + frame_index, camera_index]):.2f}",
                fill="black",
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=95)
    return output


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mask-store", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selected-position", type=int, default=0)
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    parser.add_argument("--cell-width", type=int, default=384)
    return parser


def main() -> int:
    args = _parser().parse_args()
    for value in args.fractions:
        if not 0.0 <= value <= 1.0:
            raise ValueError("--fractions values must be inside [0,1].")
    print(render(args.mask_store, args.output, selected_position=args.selected_position, fractions=args.fractions, cell_width=args.cell_width))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
