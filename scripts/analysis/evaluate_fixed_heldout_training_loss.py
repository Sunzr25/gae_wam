#!/usr/bin/env python3
"""Evaluate one ImageWAM checkpoint on fixed held-out samples and noise draws."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import default_collate

from scripts.analysis.evaluate_mask_imagewam_endpoint import (
    _attach_evaluation_sidecars,
    _build_heldout_dataset,
    _load_resolved_config,
    _select_indices,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-step", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--mask-sidecar-dir", type=Path, required=True)
    parser.add_argument("--geometry-sidecar-dir", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--noise-repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--indices", help="Optional comma-separated held-out indices.")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _finite_number(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Metric {name!r} is not numeric: {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Metric {name!r} is non-finite: {result}")
    return result


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    from hydra.utils import instantiate
    from gae_wam.runtime import _mixed_precision_to_model_dtype
    from gae_wam.utils.config_resolvers import register_default_resolvers

    if args.checkpoint_step <= 0:
        raise ValueError("--checkpoint-step must be positive.")
    if args.num_samples <= 0 or args.batch_size <= 0 or args.noise_repeats <= 0:
        raise ValueError("Sample, batch, and noise-repeat counts must be positive.")
    config_path = args.config.resolve()
    checkpoint_path = args.checkpoint.resolve()
    for path in (
        config_path,
        checkpoint_path,
        args.dataset_stats.resolve(),
        args.mask_sidecar_dir.resolve() / "manifest.json",
        args.geometry_sidecar_dir.resolve() / "manifest.json",
    ):
        if not path.is_file() or path.stat().st_size <= 0:
            raise FileNotFoundError(f"Missing fixed-loss input: {path}")
    expected_name = f"step_{args.checkpoint_step:06d}.pt"
    if checkpoint_path.name != expected_name:
        raise ValueError(
            f"Checkpoint filename/step mismatch: {checkpoint_path.name} != {expected_name}"
        )

    register_default_resolvers()
    cfg = _load_resolved_config(config_path)
    cfg = _attach_evaluation_sidecars(
        cfg,
        mask_sidecar_dir=args.mask_sidecar_dir,
        geometry_sidecar_dir=args.geometry_sidecar_dir,
    )
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    dtype = _mixed_precision_to_model_dtype(str(cfg.get("mixed_precision", "bf16")))

    dataset = _build_heldout_dataset(
        cfg,
        config_path=config_path,
        dataset_stats=args.dataset_stats.resolve(),
    )
    augmentation_fields = {
        name: getattr(dataset, name, None)
        for name in ("video_augmentation", "condition_frame_augmentation")
    }
    active_augmentations = [
        name for name, value in augmentation_fields.items() if value is not None
    ]
    if active_augmentations:
        raise ValueError(
            "Fixed held-out loss requires augmentation-free validation data; "
            f"active={active_augmentations}."
        )
    indices = _select_indices(
        len(dataset),
        indices=args.indices,
        count=args.num_samples,
        seed=args.seed,
    )

    _seed_all(args.seed)
    model = instantiate(cfg.model, model_dtype=dtype, device=device)
    if str(getattr(model, "stack", "")) != "flux2":
        raise ValueError(f"Expected FLUX.2 ImageWAM, got stack={model.stack!r}.")
    model.load_checkpoint(str(checkpoint_path))
    model.eval()
    set_training_step = getattr(model, "set_training_step", None)
    if not callable(set_training_step):
        raise AttributeError("Model does not expose set_training_step().")

    metric_sums: dict[str, float] = defaultdict(float)
    metric_weights: dict[str, int] = defaultdict(int)
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    autocast_context = (
        lambda: torch.autocast(
            device_type="cuda",
            dtype=dtype,
            enabled=dtype in (torch.float16, torch.bfloat16),
        )
        if str(device).startswith("cuda")
        else nullcontext()
    )

    with torch.no_grad():
        for batch_slot, offset in enumerate(range(0, len(indices), args.batch_size)):
            batch_indices = indices[offset : offset + args.batch_size]
            raw_samples = []
            for dataset_index in batch_indices:
                _seed_all(args.seed * 1_000_003 + dataset_index)
                raw_samples.append(dataset[dataset_index])
            sample = default_collate(raw_samples)
            batch_count = len(batch_indices)
            for repeat in range(args.noise_repeats):
                noise_seed = (
                    args.seed * 10_000_019 + batch_slot * 1_009 + repeat
                )
                _seed_all(noise_seed)
                set_training_step(
                    args.checkpoint_step - 1,
                    microstep_override=repeat,
                )
                with autocast_context():
                    loss, metrics = model.training_loss(sample)
                row_metrics = {
                    str(name): _finite_number(value, name=str(name))
                    for name, value in metrics.items()
                }
                row_metrics["loss_total"] = _finite_number(
                    loss.detach().float().item(), name="loss_total"
                )
                for name, value in row_metrics.items():
                    metric_sums[name] += value * batch_count
                    metric_weights[name] += batch_count
                rows.append(
                    {
                        "batch_slot": batch_slot,
                        "noise_repeat": repeat,
                        "noise_seed": noise_seed,
                        "dataset_indices": batch_indices,
                        "sample_count": batch_count,
                        "metrics": row_metrics,
                    }
                )

    aggregate = {
        name: metric_sums[name] / metric_weights[name]
        for name in sorted(metric_sums)
    }
    required = {
        "loss_total",
        "loss_action",
        "loss_video",
        "loss_mask",
        "loss_geometric_effect",
    }
    missing = sorted(required - set(aggregate))
    if missing:
        raise ValueError(f"Checkpoint loss report is missing required metrics: {missing}")
    elapsed = time.perf_counter() - started
    return {
        "format": "fixed_heldout_training_loss_v1",
        "status": "PASS",
        "config": str(config_path),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "checkpoint": str(checkpoint_path),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "checkpoint_step": args.checkpoint_step,
        "device": str(device),
        "model_mode": "eval",
        "dataset_augmentation": {name: None for name in augmentation_fields},
        "heldout_dataset_size": len(dataset),
        "selection_strategy": (
            "explicit_indices" if args.indices else "uniform_without_replacement"
        ),
        "selection_seed": args.seed,
        "heldout_indices": indices,
        "num_samples": len(indices),
        "batch_size": args.batch_size,
        "noise_repeats": args.noise_repeats,
        "effective_sample_draws": len(indices) * args.noise_repeats,
        "checkpoint_training_step_restored": args.checkpoint_step - 1,
        "aggregate": aggregate,
        "rows": rows,
        "elapsed_seconds": elapsed,
    }


def main() -> int:
    args = parse_args()
    report = evaluate(args)
    _atomic_write_json(args.output.resolve(), report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "checkpoint_step": report["checkpoint_step"],
                "num_samples": report["num_samples"],
                "noise_repeats": report["noise_repeats"],
                "aggregate": {
                    key: report["aggregate"][key]
                    for key in (
                        "loss_total",
                        "loss_action",
                        "loss_video",
                        "loss_mask",
                        "loss_geometric_effect",
                    )
                },
                "output": str(args.output.resolve()),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
