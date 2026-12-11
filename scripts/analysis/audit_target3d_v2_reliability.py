#!/usr/bin/env python3
"""Audit v2/off/reliability-gated actions on real processed LIBERO samples."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
for import_root in (SRC_ROOT, PROJECT_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from experiments.target3d_runtime import summarize_target_state


DEFAULT_SAMPLE_INDICES = (0, 40_000, 80_000, 120_000, 160_000, 200_000, 240_000, 277_000)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--sample-indices",
        type=int,
        nargs="+",
        default=list(DEFAULT_SAMPLE_INDICES),
    )
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reliability-low", type=float, default=0.20)
    parser.add_argument("--reliability-high", type=float, default=0.55)
    parser.add_argument("--reliability-floor", type=float, default=0.0)
    return parser.parse_args()


def _dataset_config(cfg: Any) -> Any:
    data_cfg = OmegaConf.create(OmegaConf.to_container(cfg.data.train, resolve=True))
    data_cfg.video_augmentation = None
    data_cfg.condition_frame_augmentation = None
    return data_cfg


def _sample_inputs(sample: dict[str, Any]) -> tuple[dict[str, torch.Tensor], int]:
    required = (
        "video",
        "action",
        "proprio",
        "text_hidden_states",
        "text_attention_mask",
        "camera_intrinsics_cv",
        "world_to_camera_cv",
        "view_valid",
        "camera_image_size",
        "agent_position_world",
    )
    missing = [key for key in required if key not in sample]
    if missing:
        raise KeyError(f"Processed sample is missing required keys: {missing}")
    inputs = {
        "input_image": sample["video"][:, 0].unsqueeze(0).contiguous(),
        "proprio": sample["proprio"][0].contiguous(),
        "context": sample["text_hidden_states"].contiguous(),
        "context_mask": sample["text_attention_mask"].contiguous(),
        "camera_intrinsics_cv": sample["camera_intrinsics_cv"][:, 0].contiguous(),
        "world_to_camera_cv": sample["world_to_camera_cv"][:, 0].contiguous(),
        "view_valid": sample["view_valid"][:, 0].contiguous(),
        "camera_image_size": sample["camera_image_size"].contiguous(),
        "agent_position_world": sample["agent_position_world"].contiguous(),
    }
    return inputs, int(sample["action"].shape[0])


def _configure_mode(model: torch.nn.Module, mode: str) -> None:
    if mode not in {"off", "v2", "rg"}:
        raise ValueError(f"Unsupported mode: {mode}")
    model.target_module_enabled = mode != "off"
    if model.target_kv_adapter is not None:
        model.target_kv_adapter.reliability_gate_enabled = mode == "rg"


def _infer_mode(
    model: torch.nn.Module,
    inputs: dict[str, torch.Tensor],
    *,
    mode: str,
    action_horizon: int,
    num_inference_steps: int,
    seed: int,
) -> dict[str, Any]:
    _configure_mode(model, mode)
    torch.cuda.synchronize()
    started_ns = time.perf_counter_ns()
    output = model.infer_action_flux2(
        prompt=None,
        input_image=inputs["input_image"],
        action_horizon=action_horizon,
        proprio=inputs["proprio"],
        context=inputs["context"],
        context_mask=inputs["context_mask"],
        num_inference_steps=num_inference_steps,
        seed=seed,
        rand_device="cpu",
        camera_intrinsics_cv=inputs["camera_intrinsics_cv"],
        world_to_camera_cv=inputs["world_to_camera_cv"],
        view_valid=inputs["view_valid"],
        camera_image_size=inputs["camera_image_size"],
        agent_position_world=inputs["agent_position_world"],
        previous_target_state=None,
        return_target_state=True,
    )
    torch.cuda.synchronize()
    action = output["action"].detach().float().cpu()
    return {
        "action": action,
        "latency_ms": (time.perf_counter_ns() - started_ns) / 1_000_000.0,
        "diagnostics": summarize_target_state(output.get("target_state")),
    }


def action_delta(left: torch.Tensor, right: torch.Tensor) -> dict[str, float]:
    if left.shape != right.shape:
        raise ValueError(f"Action shapes differ: {tuple(left.shape)} != {tuple(right.shape)}")
    delta = (left.float() - right.float()).numpy().astype(np.float64)
    right_array = right.float().numpy().astype(np.float64)
    absolute_l2 = float(np.linalg.norm(delta))
    return {
        "absolute_l2": absolute_l2,
        "relative_l2": float(
            absolute_l2 / max(float(np.linalg.norm(right_array)), 1e-12)
        ),
        "max_abs": float(np.max(np.abs(delta))),
    }


def main() -> int:
    args = _parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This audit requires CUDA.")
    if args.num_inference_steps <= 0:
        raise ValueError("--num-inference-steps must be positive")
    if len(set(args.sample_indices)) != len(args.sample_indices):
        raise ValueError("--sample-indices contains duplicates")

    cfg = OmegaConf.load(args.config.expanduser().resolve())
    cfg.model.load_text_encoder = False
    dataset = instantiate(_dataset_config(cfg))
    if any(index < 0 or index >= len(dataset) for index in args.sample_indices):
        raise IndexError(
            f"Sample indices must lie in [0,{len(dataset)}), got {args.sample_indices}"
        )

    model = instantiate(
        cfg.model,
        model_dtype=torch.bfloat16,
        device=str(args.device),
    )
    model.load_checkpoint(str(args.checkpoint.expanduser().resolve()))
    model = model.to(str(args.device)).eval()
    adapter = model.target_kv_adapter
    if adapter is None:
        raise RuntimeError("The supplied config did not construct Target3D.")
    if not 0.0 <= args.reliability_low < args.reliability_high <= 1.0:
        raise ValueError("Reliability thresholds must satisfy 0 <= low < high <= 1")
    if not 0.0 <= args.reliability_floor <= 1.0:
        raise ValueError("--reliability-floor must be in [0,1]")
    adapter.reliability_low = float(args.reliability_low)
    adapter.reliability_high = float(args.reliability_high)
    adapter.reliability_floor = float(args.reliability_floor)

    report: dict[str, Any] = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "checkpoint": str(args.checkpoint.expanduser().resolve()),
            "config": str(args.config.expanduser().resolve()),
            "sample_indices": list(args.sample_indices),
            "num_inference_steps": int(args.num_inference_steps),
            "seed": int(args.seed),
            "same_model_checkpoint_observation_and_noise": True,
            "online_mask": False,
            "online_depth": False,
            "reliability_low": float(args.reliability_low),
            "reliability_high": float(args.reliability_high),
            "reliability_floor": float(args.reliability_floor),
        },
        "samples": [],
    }

    for ordinal, sample_index in enumerate(args.sample_indices, start=1):
        print(f"[reliability-audit] sample {ordinal}/{len(args.sample_indices)} index={sample_index}", flush=True)
        sample = dataset[int(sample_index)]
        inputs, action_horizon = _sample_inputs(sample)
        modes = {
            mode: _infer_mode(
                model,
                inputs,
                mode=mode,
                action_horizon=action_horizon,
                num_inference_steps=args.num_inference_steps,
                seed=args.seed,
            )
            for mode in ("off", "v2", "rg")
        }
        v2_off = action_delta(modes["v2"]["action"], modes["off"]["action"])
        rg_off = action_delta(modes["rg"]["action"], modes["off"]["action"])
        rg_v2 = action_delta(modes["rg"]["action"], modes["v2"]["action"])
        retention = rg_off["absolute_l2"] / max(v2_off["absolute_l2"], 1e-12)
        report["samples"].append(
            {
                "sample_index": int(sample_index),
                "instruction": str(sample.get("instruction", sample.get("prompt", ""))),
                "action_horizon": action_horizon,
                "latency_ms": {
                    mode: float(value["latency_ms"]) for mode, value in modes.items()
                },
                "v2_diagnostics": modes["v2"]["diagnostics"],
                "rg_diagnostics": modes["rg"]["diagnostics"],
                "action_delta": {
                    "v2_vs_off": v2_off,
                    "rg_vs_off": rg_off,
                    "rg_vs_v2": rg_v2,
                    "rg_injection_retention": float(retention),
                    "rg_injection_reduction": float(1.0 - retention),
                },
            }
        )

    scores = np.asarray(
        [
            sample["rg_diagnostics"].get("target_reliability_score_mean", np.nan)
            for sample in report["samples"]
        ],
        dtype=np.float64,
    )
    gains = np.asarray(
        [
            sample["rg_diagnostics"].get("target_reliability_gain_mean", np.nan)
            for sample in report["samples"]
        ],
        dtype=np.float64,
    )
    retentions = np.asarray(
        [sample["action_delta"]["rg_injection_retention"] for sample in report["samples"]],
        dtype=np.float64,
    )
    fallback = np.asarray(
        [
            sample["rg_diagnostics"].get("triangulation_fallback_fraction", np.nan)
            for sample in report["samples"]
        ],
        dtype=np.float64,
    )
    report["summary"] = {
        "samples": len(report["samples"]),
        "reliability_score_mean": float(np.nanmean(scores)),
        "reliability_score_range": [float(np.nanmin(scores)), float(np.nanmax(scores))],
        "reliability_gain_mean": float(np.nanmean(gains)),
        "reliability_gain_range": [float(np.nanmin(gains)), float(np.nanmax(gains))],
        "injection_retention_mean": float(np.nanmean(retentions)),
        "injection_retention_range": [
            float(np.nanmin(retentions)),
            float(np.nanmax(retentions)),
        ],
        "fallback_samples": int(np.nansum(fallback >= 0.5)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], indent=2), flush=True)
    print(f"Wrote {args.output.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
