#!/usr/bin/env python3
"""Segment current/predicted endpoint pairs for the authorized replay smoke."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.mask.generate_libero_sam3_masks import (  # noqa: E402
    _normalize_prompt_specs,
    annotate_video,
    build_predictor,
)


def _iou(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=bool)
    right = np.asarray(right, dtype=bool)
    union = np.logical_or(left, right).sum()
    return float(np.logical_and(left, right).sum() / union) if union else 1.0


def _camera_specs(
    prompt_map: dict,
    target_map: dict[str, list[str]],
    task: str,
    target_instance: str,
    camera_index: int,
):
    values = prompt_map[task]
    if isinstance(values, dict):
        key = "external" if camera_index == 0 else "wrist"
        raw = values.get(key, values.get("default"))
    else:
        raw = values
    specs = _normalize_prompt_specs(task, raw)
    targets = list(target_map[task])
    if target_instance not in targets:
        raise ValueError(f"Unknown target {target_instance!r} for {task!r}: {targets}.")
    target_index = targets.index(target_instance)
    if len(specs) == len(targets):
        spec = specs[target_index]
    elif len(specs) == 1:


        spec = specs[0]
    else:
        raise ValueError(
            f"Cannot map {len(specs)} SAM targets to {len(targets)} simulator "
            f"targets for {task!r}."
        )
    return [
        replace(
            spec,
            target=f"{spec.target}:{target_instance}",
            min_instances=1,
            candidates=tuple(
                replace(candidate, selection="max_reference_overlap")
                for candidate in spec.candidates
            ),
        )
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay-root",
        type=Path,
        default=ROOT
        / "artifacts/future_action_targeted_replay/v2_phase_balanced/smoke",
    )
    parser.add_argument(
        "--prompt-map",
        type=Path,
        default=ROOT / "configs/mask/libero_sam3_prompts_v2_3_3.json",
    )
    parser.add_argument(
        "--target-map",
        type=Path,
        default=ROOT / "configs/mask/libero_oracle_target_instances.json",
    )
    parser.add_argument(
        "--sam3-repo",
        type=Path,
        default=Path("/data/user/mask3dimagewam/third_party/sam3"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/data/user/mask3dimagewam/checkpoints/sam3_modelscope/sam3.pt"),
    )
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument(
        "--allow-full-primary",
        action="store_true",
        help="Authorize exactly 640 arm-runs (320 identities x two paired models).",
    )
    args = parser.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError(
            f"Invalid shard {args.shard_index}/{args.num_shards}; expected 0 <= index < count."
        )
    prompt_map = json.loads(args.prompt_map.read_text(encoding="utf-8"))
    target_map = json.loads(args.target_map.read_text(encoding="utf-8"))
    build_args = Namespace(
        sam3_repo=args.sam3_repo,
        sam_version="sam3",
        checkpoint=args.checkpoint,
        compile=False,
        use_fa3=False,
    )
    predictor = build_predictor(build_args)
    annotate_args = Namespace(
        height=224,
        width=224,
        confidence_threshold=float(args.confidence_threshold),
        min_area_ratio=0.0002,
        max_area_ratio=0.5,
        video_input_mode="direct",
    )

    all_records = sorted((args.replay_root / "runs").glob("*/*/record.json"))
    valid_count = len(all_records) == 640 if args.allow_full_primary else 1 <= len(all_records) <= 64
    if not valid_count:
        expected = "exactly 640 authorized full-primary arm-runs" if args.allow_full_primary else "an authorized smoke (1--64 arm-runs)"
        raise RuntimeError(
            f"Expected {expected}, got {len(all_records)}."
        )
    records = all_records[args.shard_index :: args.num_shards]
    if not records:
        raise RuntimeError(
            f"SAM shard {args.shard_index}/{args.num_shards} has no records."
        )
    for position, record_path in enumerate(records, start=1):
        run_dir = record_path.parent
        if (run_dir / "sam3_masks.npz").is_file():
            print(
                f"[future-action-sam3] {position}/{len(records)} resume-existing {run_dir}",
                flush=True,
            )
            continue
        print(f"[future-action-sam3] {position}/{len(records)} {run_dir}", flush=True)
        record = json.loads(record_path.read_text(encoding="utf-8"))
        current = np.asarray(Image.open(run_dir / "current.png").convert("RGB"))
        predicted = np.asarray(Image.open(run_dir / "predicted_future.png").convert("RGB"))
        oracle = np.load(run_dir / "oracle_masks.npz")
        oracle_current = np.asarray(oracle["current"], dtype=bool)
        views, height, width = oracle_current.shape
        if current.shape != (height, views * width, 3) or predicted.shape != current.shape:
            raise ValueError(
                f"Unexpected stitched image shape {current.shape} for masks {oracle_current.shape}."
            )

        masks = np.zeros((2, views, height, width), dtype=bool)
        validity = np.zeros((2, views), dtype=bool)
        confidence = np.zeros((2, views), dtype=np.float32)
        prompt_stats = []
        for view in range(views):
            left, right = view * width, (view + 1) * width
            annotate_args.reference_mask = oracle_current[view]
            with tempfile.TemporaryDirectory(prefix="future_action_sam3_") as temp:
                frame_dir = Path(temp)
                Image.fromarray(current[:, left:right]).save(frame_dir / "000000.png")
                Image.fromarray(predicted[:, left:right]).save(frame_dir / "000001.png")
                output_masks, output_valid, output_conf, stats = annotate_video(
                    predictor,
                    frame_dir,
                    _camera_specs(
                        prompt_map,
                        target_map,
                        record["base_language"],
                        record["target_instance"],
                        view,
                    ),
                    2,
                    annotate_args,
                )
            masks[:, view] = output_masks
            validity[:, view] = output_valid
            confidence[:, view] = output_conf
            prompt_stats.append(stats)

        current_iou = [
            _iou(masks[0, view], oracle_current[view]) for view in range(views)
        ]
        np.savez_compressed(
            run_dir / "sam3_masks.npz",
            current=masks[0].astype(np.uint8),
            predicted=masks[1].astype(np.uint8),
            current_valid=validity[0],
            predicted_valid=validity[1],
            current_confidence=confidence[0],
            predicted_confidence=confidence[1],
        )
        (run_dir / "mask_diagnostics.json").write_text(
            json.dumps(
                {
                    "sam_version": "sam3",
                    "prompt_schema": "libero_sam3_prompts_v2_3_3_oracle_current_instance",
                    "current_oracle_iou_by_view": current_iou,
                    "current_valid": validity[0].tolist(),
                    "predicted_valid": validity[1].tolist(),
                    "current_confidence": confidence[0].tolist(),
                    "predicted_confidence": confidence[1].tolist(),
                    "prompt_stats": prompt_stats,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
