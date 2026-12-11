#!/usr/bin/env python3
"""Audit v3 semantic-teacher label balance on real LIBERO samples."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data._utils.collate import default_collate


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_SAMPLE_COUNT = 256
DEFAULT_SAMPLE_SEED = 20_260_803


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--v3-model-config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    sample_group = parser.add_mutually_exclusive_group()
    sample_group.add_argument(
        "--sample-indices",
        type=int,
        nargs="+",
        default=None,
        help="Explicit dataset rows. Overrides deterministic random sampling.",
    )
    sample_group.add_argument(
        "--sample-count",
        type=int,
        default=DEFAULT_SAMPLE_COUNT,
        help="Number of deterministic random dataset rows to audit.",
    )
    parser.add_argument("--sample-seed", type=int, default=DEFAULT_SAMPLE_SEED)
    parser.add_argument(
        "--sigmas-m",
        type=float,
        nargs="+",
        default=[0.025, 0.04, 0.05, 0.06, 0.075, 0.10],
    )
    parser.add_argument("--high-threshold", type=float, default=0.60)
    parser.add_argument("--low-threshold", type=float, default=0.25)
    parser.add_argument("--device", default="cuda")
    return parser


def _load_config(base_path: Path, v3_path: Path) -> Any:
    cfg = OmegaConf.load(base_path)
    v3 = OmegaConf.load(v3_path)
    cfg.model.target_module = OmegaConf.merge(
        cfg.model.target_module,
        v3.target_module,
    )
    cfg.model.load_text_encoder = False


    cfg.model.target_module.teacher_forcing_start_ratio = 0.0
    cfg.model.target_module.teacher_forcing_end_ratio = 0.0
    cfg.model.target_module.temporal_state_augmentation_prob = 0.0
    cfg.data.train.video_augmentation = None
    if "condition_frame_augmentation" in cfg.data.train:
        cfg.data.train.condition_frame_augmentation = None
    return cfg


def _semantic_components(
    output: Any,
    batch: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    auxiliary = output.auxiliary


    predicted = output.current_reference.detach().float()
    teacher = auxiliary["teacher_reference"].detach().float()
    teacher_valid = auxiliary["teacher_reference_valid"].detach().bool()
    predicted_grid = auxiliary["projected_grid"].detach().float()
    predicted_visible = auxiliary["projected_visible"].detach().bool()
    view_valid = auxiliary["view_valid"].detach().bool()

    masks = batch["target_masks"][:, :, 0].to(
        device=predicted.device, dtype=torch.float32
    )
    mask_valid = batch["target_mask_valid"][:, :, 0].to(
        device=predicted.device, dtype=torch.bool
    )
    confidence = batch["target_mask_confidence"][:, :, 0].to(
        device=predicted.device, dtype=torch.float32
    )
    batch_size, views, _, height, width = masks.shape
    token_count = predicted_grid.shape[2]
    grid = predicted_grid.reshape(
        batch_size * views, token_count, 1, 2
    )
    mask_support = F.grid_sample(
        masks.reshape(batch_size * views, 1, height, width),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).reshape(batch_size, views, token_count)
    mask_support = mask_support * predicted_visible.float()
    eligible = view_valid & mask_valid
    view_weight = eligible.float() * torch.nan_to_num(
        confidence, nan=0.0, posinf=0.0, neginf=0.0
    ).clamp(0.0, 1.0)
    support = (mask_support * view_weight[..., None]).sum(dim=1) / view_weight.sum(
        dim=1, keepdim=True
    ).clamp_min(1.0)
    reference_error = (predicted - teacher).norm(dim=-1)
    sample_valid = teacher_valid.any(dim=1) & (view_weight.sum(dim=1) > 0)
    return reference_error, support.clamp(0.0, 1.0), teacher_valid & sample_valid[:, None]


def _target_for_sigma(
    reference_error: torch.Tensor,
    support: torch.Tensor,
    teacher_valid: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    correctness = torch.exp(-reference_error.square() / float(sigma) ** 2)
    weights = teacher_valid.float()
    return ((correctness * support) * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def _prediction_summary(
    targets: np.ndarray,
    scores: np.ndarray,
    *,
    low_threshold: float,
    high_threshold: float,
) -> dict[str, float | None]:
    if not targets.size or targets.shape != scores.shape:
        return {
            "mae": None,
            "pearson": None,
            "spearman": None,
            "low_score_mean": None,
            "high_score_mean": None,
            "high_minus_low_score": None,
            "high_quality_auc": None,
        }

    def _correlation(left: np.ndarray, right: np.ndarray) -> float | None:
        if left.size < 2 or left.std() <= 1e-12 or right.std() <= 1e-12:
            return None
        return float(np.corrcoef(left, right)[0, 1])

    low = targets <= low_threshold
    high = targets >= high_threshold
    low_mean = float(scores[low].mean()) if low.any() else None
    high_mean = float(scores[high].mean()) if high.any() else None
    binary_high = high
    negative = ~binary_high
    auc = None
    if binary_high.any() and negative.any():
        score_ranks = _average_ranks(scores)
        positives = int(binary_high.sum())
        negatives = int(negative.sum())
        auc = float(
            (
                score_ranks[binary_high].sum()
                - positives * (positives + 1) / 2.0
            )
            / (positives * negatives)
        )
    return {
        "mae": float(np.abs(scores - targets).mean()),
        "pearson": _correlation(scores, targets),
        "spearman": _correlation(
            _average_ranks(scores), _average_ranks(targets)
        ),
        "low_score_mean": low_mean,
        "high_score_mean": high_mean,
        "high_minus_low_score": (
            None if low_mean is None or high_mean is None else high_mean - low_mean
        ),
        "high_quality_auc": auc,
    }


def main() -> int:
    args = _parser().parse_args()
    if not torch.cuda.is_available() and str(args.device).startswith("cuda"):
        raise RuntimeError("CUDA is required for the 4B checkpoint audit.")
    if not 0.0 <= args.low_threshold < args.high_threshold <= 1.0:
        raise ValueError("Require 0 <= low_threshold < high_threshold <= 1.")
    if any(value <= 0 for value in args.sigmas_m):
        raise ValueError("All sigma values must be positive.")

    cfg = _load_config(args.base_config, args.v3_model_config)
    dataset = instantiate(cfg.data.train)
    if args.sample_indices is None:
        if args.sample_count <= 0:
            raise ValueError("sample-count must be positive.")
        if args.sample_count > len(dataset):
            raise ValueError(
                f"sample-count cannot exceed dataset size {len(dataset)}."
            )
        sample_indices = sorted(
            np.random.default_rng(args.sample_seed)
            .choice(len(dataset), size=args.sample_count, replace=False)
            .tolist()
        )
        sample_selection = {
            "method": "deterministic_uniform_without_replacement",
            "count": int(args.sample_count),
            "seed": int(args.sample_seed),
        }
    else:
        sample_indices = list(args.sample_indices)
        sample_selection = {
            "method": "explicit_indices",
            "count": len(sample_indices),
            "seed": None,
        }
    if any(index < 0 or index >= len(dataset) for index in sample_indices):
        raise IndexError(
            f"Sample indices must lie in [0,{len(dataset)}), got {sample_indices}."
        )
    model = instantiate(
        cfg.model,
        model_dtype=torch.bfloat16,
        device=str(args.device),
    )
    model.load_checkpoint(str(args.checkpoint.resolve()))
    model = model.to(str(args.device)).eval()
    model._training_step = 8_000

    records: list[dict[str, Any]] = []
    all_targets = {float(sigma): [] for sigma in args.sigmas_m}
    all_scores: list[float] = []
    with torch.no_grad():
        for ordinal, sample_index in enumerate(sample_indices, 1):
            print(
                f"[v3-label-audit] sample={ordinal}/{len(sample_indices)} "
                f"index={sample_index}",
                flush=True,
            )
            sample = dataset[int(sample_index)]
            batch = default_collate([sample])
            inputs = model.build_inputs_flux2(batch)
            output, _ = model._forward_flux2_target_prefix(
                inputs=inputs,
                source_image=batch["video"][:, :, 0],
                sample=batch,
            )
            reference_error, support, teacher_valid = _semantic_components(
                output, batch
            )
            valid_sample = bool(teacher_valid.any().item())
            predicted_score_tensor = output.auxiliary.get(
                "semantic_reliability_score"
            )
            predicted_score = (
                None
                if predicted_score_tensor is None
                else float(predicted_score_tensor[0].detach().float().item())
            )
            sigma_targets: dict[str, float | None] = {}
            if valid_sample:
                if predicted_score is not None:
                    all_scores.append(predicted_score)
                for sigma in args.sigmas_m:
                    target = _target_for_sigma(
                        reference_error, support, teacher_valid, float(sigma)
                    )[0]
                    value = float(target.item())
                    sigma_targets[f"{float(sigma):.6f}"] = value
                    all_targets[float(sigma)].append(value)
            else:
                for sigma in args.sigmas_m:
                    sigma_targets[f"{float(sigma):.6f}"] = None
            valid_weights = teacher_valid.float()
            records.append(
                {
                    "sample_index": int(sample_index),
                    "instruction": str(sample.get("instruction", sample.get("prompt", ""))),
                    "teacher_valid": valid_sample,
                    "predicted_semantic_reliability": predicted_score,
                    "teacher_reference_error_m": (
                        float(
                            (reference_error * valid_weights).sum().item()
                            / valid_weights.sum().clamp_min(1.0).item()
                        )
                        if valid_sample
                        else None
                    ),
                    "predicted_mask_support": (
                        float(
                            (support * valid_weights).sum().item()
                            / valid_weights.sum().clamp_min(1.0).item()
                        )
                        if valid_sample
                        else None
                    ),
                    "targets_by_sigma_m": sigma_targets,
                }
            )
            del inputs, output, batch
            torch.cuda.empty_cache()

    summaries = {}
    for sigma, values in all_targets.items():
        array = np.asarray(values, dtype=np.float64)
        score_array = np.asarray(all_scores, dtype=np.float64)
        summaries[f"{sigma:.6f}"] = {
            "valid_samples": int(array.size),
            "mean": float(array.mean()) if array.size else None,
            "median": float(np.median(array)) if array.size else None,
            "low_fraction": float((array <= args.low_threshold).mean()) if array.size else None,
            "middle_fraction": (
                float(((array > args.low_threshold) & (array < args.high_threshold)).mean())
                if array.size
                else None
            ),
            "high_fraction": float((array >= args.high_threshold).mean()) if array.size else None,
            "range": [float(array.min()), float(array.max())] if array.size else None,
            "quantiles": (
                {
                    name: float(np.quantile(array, quantile))
                    for name, quantile in (
                        ("p10", 0.10),
                        ("p25", 0.25),
                        ("p50", 0.50),
                        ("p75", 0.75),
                        ("p90", 0.90),
                    )
                }
                if array.size
                else None
            ),
            "prediction": _prediction_summary(
                array,
                score_array,
                low_threshold=args.low_threshold,
                high_threshold=args.high_threshold,
            ),
        }
    valid_records = [record for record in records if record["teacher_valid"]]

    def _numeric_summary(key: str) -> dict[str, float | None]:
        values = np.asarray(
            [float(record[key]) for record in valid_records], dtype=np.float64
        )
        if not values.size:
            return {"mean": None, "median": None, "p90": None}
        return {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "p90": float(np.quantile(values, 0.90)),
        }

    report = {
        "schema_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "base_config": str(args.base_config.resolve()),
            "v3_model_config": str(args.v3_model_config.resolve()),
            "checkpoint": str(args.checkpoint.resolve()),
            "sample_selection": sample_selection,
            "sample_indices": sample_indices,
            "routed_state": "post_refinement_post_history_current_reference",
            "projection_state": "final_projected_grid_with_visibility",
            "rollout_success_labels_used": False,
            "online_mask_or_depth_used": False,
            "teacher_forcing_ratio": 0.0,
            "low_threshold": args.low_threshold,
            "high_threshold": args.high_threshold,
        },
        "valid_sample_fraction": float(
            np.mean([record["teacher_valid"] for record in records])
        ),
        "valid_samples": len(valid_records),
        "reference_error_m": _numeric_summary("teacher_reference_error_m"),
        "predicted_mask_support": _numeric_summary("predicted_mask_support"),
        "sigma_summaries": summaries,
        "samples": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summaries, indent=2), flush=True)
    print(f"Wrote {args.output.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
