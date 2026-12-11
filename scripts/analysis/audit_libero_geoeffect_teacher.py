#!/usr/bin/env python3
"""Audit the exact mask-free LIBERO GeoEffect teacher on sidecar-only pairs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gae_wam.datasets.lerobot.target_geometry import TargetGeometrySidecar
from gae_wam.models.backbones.geometric_effect_alignment import (
    TargetGeometryEffectTeacher,
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--mask-sidecar-dir", type=Path, required=True)
    result.add_argument("--geometry-sidecar-dir", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--sample-count", type=int, default=4096)
    result.add_argument("--sample-seed", type=int, default=20260822)
    result.add_argument("--batch-size", type=int, default=64)
    result.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    result.add_argument("--cycle-scale", type=float, default=0.20)
    result.add_argument("--cycle-min-confidence", type=float, default=0.10)
    result.add_argument("--cycle-min-views", type=int, default=2)
    result.add_argument("--min-2d-pair-valid", type=float, default=0.50)
    result.add_argument("--min-3d-pair-valid", type=float, default=0.20)
    result.add_argument("--min-3d-mean-confidence", type=float, default=0.05)
    result.add_argument("--min-2d-nontrivial", type=float, default=0.20)
    result.add_argument("--min-3d-nontrivial", type=float, default=0.10)
    result.add_argument("--max-3d-p99-m", type=float, default=0.75)
    return result


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON mapping: {path}")
    return value


def task_balanced_indices(
    episode_file: Path,
    *,
    sample_count: int,
    seed: int,
) -> tuple[np.ndarray, list[str], int]:
    episodes = [
        json.loads(line)
        for line in episode_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for episode in episodes:
        key = f"{episode['suite']}::{episode['task']}"
        grouped[key].append(episode)
    if not grouped:
        raise ValueError(f"No episode records found in {episode_file}")
    if sample_count < len(grouped):
        raise ValueError(
            f"sample-count={sample_count} must cover all {len(grouped)} tasks"
        )

    rng = np.random.default_rng(seed)
    keys = sorted(grouped)
    base, remainder = divmod(sample_count, len(keys))
    selected: list[int] = []
    labels: list[str] = []
    for ordinal, key in enumerate(keys):
        quota = base + int(ordinal < remainder)
        candidates = np.concatenate(
            [
                np.arange(
                    int(episode["global_start"]),
                    int(episode["global_end"]),
                    dtype=np.int64,
                )
                for episode in grouped[key]
            ]
        )
        if quota > len(candidates):
            raise ValueError(
                f"Task {key!r} has {len(candidates)} frames, below quota {quota}"
            )
        choice = rng.choice(candidates, size=quota, replace=False)
        selected.extend(int(value) for value in choice)
        labels.extend([key] * quota)

    order = np.argsort(np.asarray(selected), kind="stable")
    return (
        np.asarray(selected, dtype=np.int64)[order],
        [labels[int(index)] for index in order],
        len(keys),
    )


def endpoint_indices(
    starts: np.ndarray,
    ends: np.ndarray,
    current: np.ndarray,
    offset: int,
) -> np.ndarray:
    episode = np.searchsorted(ends, current, side="right")
    return np.minimum(current + int(offset), ends[episode] - 1).astype(
        np.int64, copy=False
    )


def finite_quantiles(values: list[float]) -> dict[str, float | None]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if not array.size:
        return {"mean": None, "p50": None, "p90": None, "p99": None}
    return {
        "mean": float(array.mean()),
        "p50": float(np.quantile(array, 0.50)),
        "p90": float(np.quantile(array, 0.90)),
        "p99": float(np.quantile(array, 0.99)),
    }


def main() -> int:
    args = parser().parse_args()
    if args.sample_count <= 0 or args.batch_size <= 0:
        raise ValueError("sample-count and batch-size must be positive")
    for name in (
        "min_2d_pair_valid",
        "min_3d_pair_valid",
        "min_3d_mean_confidence",
        "min_2d_nontrivial",
        "min_3d_nontrivial",
    ):
        value = float(getattr(args, name))
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must lie in [0,1]")
    if args.max_3d_p99_m <= 0.0:
        raise ValueError("max-3d-p99-m must be positive")

    mask_root = args.mask_sidecar_dir.resolve()
    geometry_root = args.geometry_sidecar_dir.resolve()
    mask_manifest = load_json(mask_root / "manifest.json")
    geometry = TargetGeometrySidecar(geometry_root)
    if mask_manifest.get("format") != "packed_frames_v1":
        raise ValueError("LIBERO GeoEffect requires packed_frames_v1 masks")
    if mask_manifest.get("status") != "complete":
        raise ValueError("LIBERO mask sidecar is not complete")
    if int(mask_manifest["num_frames"]) != geometry.num_frames:
        raise ValueError("Mask and geometry frame counts differ")
    if int(mask_manifest["num_cameras"]) != 2 or geometry.num_cameras != 2:
        raise ValueError("LIBERO GeoEffect audit requires exactly two cameras")
    mask_offsets = tuple(
        int(value) for value in mask_manifest.get("observation_offsets", [])
    )
    if mask_offsets != geometry.observation_offsets or len(mask_offsets) != 2:
        raise ValueError(
            "Mask and geometry sidecars must share two endpoint offsets"
        )

    files = mask_manifest["files"]
    masks = np.load(mask_root / files["masks"], mmap_mode="r")
    valid = np.load(mask_root / files["valid"], mmap_mode="r")
    confidence = np.load(mask_root / files["confidence"], mmap_mode="r")
    starts = np.load(mask_root / files["episode_starts"], mmap_mode="r")
    ends = np.load(mask_root / files["episode_ends"], mmap_mode="r")
    episode_file = mask_root / files["episodes"]

    sample_indices, task_labels, task_count = task_balanced_indices(
        episode_file,
        sample_count=args.sample_count,
        seed=args.sample_seed,
    )
    endpoints = endpoint_indices(starts, ends, sample_indices, mask_offsets[-1])

    device = torch.device(args.device)
    teacher = TargetGeometryEffectTeacher(
        max_views=3,
        enable_3d=True,
        xyz_scale=(0.20, 0.20, 0.20),
        visual_hull_num_points=8,
        visual_hull_ray_seeds=16,
        visual_hull_depth_candidates=64,
        visual_hull_depth_min=0.10,
        visual_hull_depth_max=2.00,
        visual_hull_mask_support_threshold=0.10,
        visual_hull_foreground_threshold=0.01,
        visual_hull_min_points_per_row=2,
        visual_hull_parallax_sine_scale=0.10,
        visual_hull_fallback_world_center=(0.0, 0.0, 0.5),
        three_d_cycle_consistency_scale=args.cycle_scale,
        three_d_cycle_min_confidence=args.cycle_min_confidence,
        three_d_cycle_min_views=args.cycle_min_views,
    ).to(device)

    total_rows = 0
    two_d_valid = 0
    two_d_slots = 0
    three_d_valid = 0
    three_d_confidence_sum = 0.0
    two_d_nontrivial = 0
    three_d_nontrivial = 0
    xyz_norms_m: list[float] = []
    valid_3d_examples: list[dict[str, Any]] = []
    teacher_metric_sums: dict[str, float] = defaultdict(float)
    per_task: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            "rows": 0.0,
            "two_d_valid": 0.0,
            "two_d_slots": 0.0,
            "three_d_valid": 0.0,
            "three_d_confidence": 0.0,
            "two_d_nontrivial": 0.0,
            "three_d_nontrivial": 0.0,
        }
    )

    source_sizes = np.asarray(geometry.image_sizes_hw, dtype=np.float32)
    target_sizes = np.broadcast_to(
        np.asarray([mask_manifest["height"], mask_manifest["width"]]),
        (2, 2),
    ).astype(np.float32, copy=True)
    frame_height = int(mask_manifest["height"])
    frame_width = int(mask_manifest["width"])

    with torch.no_grad():
        for first in range(0, len(sample_indices), args.batch_size):
            last = min(first + args.batch_size, len(sample_indices))
            current = sample_indices[first:last]
            endpoint = endpoints[first:last]
            frame_pair = np.stack((current, endpoint), axis=1)

            packed = np.asarray(masks[frame_pair])
            unpacked = np.unpackbits(
                packed,
                axis=-1,
                count=frame_width,
                bitorder="big",
            )
            mask_tensor = torch.from_numpy(unpacked.copy()).to(
                device=device, dtype=torch.float32
            )
            mask_tensor = mask_tensor.unsqueeze(3)
            valid_tensor = torch.from_numpy(
                np.asarray(valid[frame_pair]).copy()
            ).to(device=device, dtype=torch.bool)
            confidence_tensor = torch.from_numpy(
                np.asarray(confidence[frame_pair]).copy()
            ).to(device=device, dtype=torch.float32)

            intrinsics_np = np.asarray(
                geometry.arrays["intrinsics"][frame_pair]
            ).copy()
            intrinsics_np[..., 0, :] *= (
                target_sizes[:, 1] / source_sizes[:, 1]
            )[None, None, :, None]
            intrinsics_np[..., 1, :] *= (
                target_sizes[:, 0] / source_sizes[:, 0]
            )[None, None, :, None]
            intrinsics = torch.from_numpy(intrinsics_np).to(
                device=device, dtype=torch.float32
            )
            extrinsics = torch.from_numpy(
                np.asarray(geometry.arrays["world_to_camera"][frame_pair]).copy()
            ).to(device=device, dtype=torch.float32)
            view_valid = torch.from_numpy(
                np.asarray(geometry.arrays["view_valid"][frame_pair]).copy()
            ).to(device=device, dtype=torch.bool)
            image_sizes = torch.from_numpy(target_sizes.astype(np.int64)).to(
                device=device
            )[None].expand(last - first, -1, -1)

            targets = teacher(
                current_masks=mask_tensor[:, 0],
                endpoint_masks=mask_tensor[:, 1],
                current_mask_validity=valid_tensor[:, 0],
                endpoint_mask_validity=valid_tensor[:, 1],
                current_mask_confidence=confidence_tensor[:, 0],
                endpoint_mask_confidence=confidence_tensor[:, 1],
                current_intrinsics=intrinsics[:, 0],
                endpoint_intrinsics=intrinsics[:, 1],
                current_world_to_camera=extrinsics[:, 0],
                endpoint_world_to_camera=extrinsics[:, 1],
                current_image_sizes=image_sizes,
                endpoint_image_sizes=image_sizes,
                current_view_validity=view_valid[:, 0],
                endpoint_view_validity=view_valid[:, 1],
            )

            batch = last - first
            values_2d = targets.values[:, : targets.two_d_dim].reshape(
                batch, 3, 3
            )[:, :2]
            valid_2d = targets.validity[:, : targets.two_d_dim].reshape(
                batch, 3, 3
            )[:, :2, 0]
            valid_3d = targets.validity[:, targets.two_d_dim :].any(dim=1)
            confidence_3d = targets.weights[
                :, targets.two_d_dim :
            ].mean(dim=1)
            uv_norm = values_2d[..., :2].norm(dim=-1)
            nontrivial_2d = (
                (uv_norm >= 0.02) & valid_2d
            ).any(dim=1)
            xyz_m = targets.values[:, targets.two_d_dim :] * 0.20
            xyz_norm = xyz_m.norm(dim=-1)
            nontrivial_3d = valid_3d & (xyz_norm >= 0.01)

            total_rows += batch
            two_d_valid += int(valid_2d.sum().item())
            two_d_slots += int(valid_2d.numel())
            three_d_valid += int(valid_3d.sum().item())
            three_d_confidence_sum += float(
                confidence_3d[valid_3d].sum().item()
            )
            two_d_nontrivial += int(nontrivial_2d.sum().item())
            three_d_nontrivial += int(nontrivial_3d.sum().item())
            xyz_norms_m.extend(
                float(value)
                for value in xyz_norm[valid_3d].detach().cpu().tolist()
            )
            for name, value in targets.metrics.items():
                teacher_metric_sums[name] += float(value.item()) * batch

            for local, task in enumerate(task_labels[first:last]):
                stats = per_task[task]
                stats["rows"] += 1.0
                stats["two_d_valid"] += float(valid_2d[local].sum().item())
                stats["two_d_slots"] += 2.0
                stats["three_d_valid"] += float(valid_3d[local].item())
                stats["three_d_confidence"] += float(
                    confidence_3d[local].item()
                )
                stats["two_d_nontrivial"] += float(
                    nontrivial_2d[local].item()
                )
                stats["three_d_nontrivial"] += float(
                    nontrivial_3d[local].item()
                )
                if bool(valid_3d[local].item()) and len(valid_3d_examples) < 32:
                    valid_3d_examples.append(
                        {
                            "sample_index": int(current[local]),
                            "endpoint_index": int(endpoint[local]),
                            "task": task,
                            "confidence": float(confidence_3d[local].item()),
                            "displacement_norm_m": float(xyz_norm[local].item()),
                        }
                    )

            print(
                f"[libero-geoeffect-teacher] {last}/{len(sample_indices)}",
                flush=True,
            )

    two_d_pair_valid = two_d_valid / max(two_d_slots, 1)
    three_d_pair_valid = three_d_valid / max(total_rows, 1)
    three_d_mean_confidence = three_d_confidence_sum / max(three_d_valid, 1)
    two_d_nontrivial_fraction = two_d_nontrivial / max(total_rows, 1)
    three_d_nontrivial_fraction = three_d_nontrivial / max(three_d_valid, 1)
    xyz_summary = finite_quantiles(xyz_norms_m)

    failures: list[str] = []
    checks = (
        (
            two_d_pair_valid >= args.min_2d_pair_valid,
            f"2D pair validity {two_d_pair_valid:.4f} < {args.min_2d_pair_valid:.4f}",
        ),
        (
            three_d_pair_valid >= args.min_3d_pair_valid,
            f"3D pair validity {three_d_pair_valid:.4f} < {args.min_3d_pair_valid:.4f}",
        ),
        (
            three_d_mean_confidence >= args.min_3d_mean_confidence,
            "3D mean confidence "
            f"{three_d_mean_confidence:.4f} < {args.min_3d_mean_confidence:.4f}",
        ),
        (
            two_d_nontrivial_fraction >= args.min_2d_nontrivial,
            "2D nontrivial fraction "
            f"{two_d_nontrivial_fraction:.4f} < {args.min_2d_nontrivial:.4f}",
        ),
        (
            three_d_nontrivial_fraction >= args.min_3d_nontrivial,
            "3D nontrivial fraction "
            f"{three_d_nontrivial_fraction:.4f} < {args.min_3d_nontrivial:.4f}",
        ),
        (
            xyz_summary["p99"] is not None
            and float(xyz_summary["p99"]) <= args.max_3d_p99_m,
            f"3D displacement p99 {xyz_summary['p99']} > {args.max_3d_p99_m:.4f} m",
        ),
    )
    failures.extend(message for passed, message in checks if not passed)

    task_reports: dict[str, dict[str, float]] = {}
    for task, stats in sorted(per_task.items()):
        rows = stats["rows"]
        valid_3d_rows = stats["three_d_valid"]
        task_reports[task] = {
            "samples": int(rows),
            "two_d_pair_valid_fraction": stats["two_d_valid"]
            / max(stats["two_d_slots"], 1.0),
            "three_d_pair_valid_fraction": valid_3d_rows / max(rows, 1.0),
            "three_d_mean_confidence": stats["three_d_confidence"]
            / max(valid_3d_rows, 1.0),
            "two_d_nontrivial_row_fraction": stats["two_d_nontrivial"]
            / max(rows, 1.0),
            "three_d_nontrivial_valid_fraction": stats["three_d_nontrivial"]
            / max(valid_3d_rows, 1.0),
        }

    report = {
        "format": "libero_geoeffect_teacher_audit_v1",
        "status": "PASS" if not failures else "FAIL",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "mask_sidecar_dir": str(mask_root),
            "geometry_sidecar_dir": str(geometry_root),
            "sampling": "task_balanced_without_replacement",
            "sample_count": int(total_rows),
            "sample_seed": int(args.sample_seed),
            "task_count": int(task_count),
            "observation_offsets": list(mask_offsets),
            "num_views": 2,
            "mask_prediction": False,
            "mask_policy_input": False,
            "sensor_depth_used": False,
            "pseudo_depth_used": False,
            "cycle_consistency": {
                "scale_normalized": float(args.cycle_scale),
                "minimum_confidence": float(args.cycle_min_confidence),
                "minimum_views": int(args.cycle_min_views),
            },
        },
        "thresholds": {
            "minimum_2d_pair_valid_fraction": args.min_2d_pair_valid,
            "minimum_3d_pair_valid_fraction": args.min_3d_pair_valid,
            "minimum_3d_mean_confidence": args.min_3d_mean_confidence,
            "minimum_2d_nontrivial_row_fraction": args.min_2d_nontrivial,
            "minimum_3d_nontrivial_valid_fraction": args.min_3d_nontrivial,
            "maximum_3d_displacement_p99_m": args.max_3d_p99_m,
        },
        "summary": {
            "two_d_pair_valid_fraction": two_d_pair_valid,
            "three_d_pair_valid_fraction": three_d_pair_valid,
            "three_d_mean_confidence": three_d_mean_confidence,
            "two_d_nontrivial_row_fraction": two_d_nontrivial_fraction,
            "three_d_nontrivial_valid_fraction": three_d_nontrivial_fraction,
            "three_d_displacement_norm_m": xyz_summary,


            "teacher_batch_metric_means": {
                name: total / max(total_rows, 1)
                for name, total in sorted(teacher_metric_sums.items())
            },
        },
        "failures": failures,
        "examples": {"valid_3d": valid_3d_examples},
        "per_task": task_reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], indent=2), flush=True)
    print(
        f"[libero-geoeffect-teacher] status={report['status']} "
        f"report={args.output.resolve()}",
        flush=True,
    )
    if failures:
        for failure in failures:
            print(f"[libero-geoeffect-teacher:error] {failure}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
