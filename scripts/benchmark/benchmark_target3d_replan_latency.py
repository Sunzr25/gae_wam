#!/usr/bin/env python3
"""Benchmark ImageWAM action-replan latency on one real processed sample."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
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
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.target3d_runtime import summarize_target_state


MODES = ("baseline", "target_2d", "target_3d", "target_3d_rg")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--action-horizon", type=int, default=None)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--measure", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rand-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--target-layer-stride",
        type=int,
        default=None,
        help="Optional target-only global layer stride; baseline is unaffected.",
    )
    parser.add_argument(
        "--target-view-feature-size",
        nargs=2,
        type=int,
        metavar=("HEIGHT", "WIDTH"),
        default=None,
        help="Optional target-only view feature grid used when constructing the model.",
    )
    parser.add_argument(
        "--share-target-visual-projection",
        action="store_true",
        help="Share the target attention and token-sampling input projection.",
    )
    parser.add_argument(
        "--target-refine-layers",
        type=int,
        default=None,
        help="Optional target-only deformable refinement layer count.",
    )
    parser.add_argument(
        "--disable-future-target-tokens",
        action="store_true",
        help="Disable the future-token predictor for the latency ablation.",
    )
    parser.add_argument(
        "--disable-pad-missing-future",
        action="store_true",
        help="Do not pad disabled future target tokens into the KV cache.",
    )
    parser.add_argument(
        "--disable-target-kv",
        action="store_true",
        help="Profiling only: build 3D tokens but skip all target-KV injection.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=MODES,
        default=list(MODES),
        help="Subset/order to run. Default: baseline target_2d target_3d.",
    )
    return parser.parse_args()


def _percentile(values_ms: list[float], percentile: float) -> float:
    if not values_ms:
        raise ValueError("Cannot summarize an empty latency list.")
    return float(np.percentile(np.asarray(values_ms, dtype=np.float64), percentile))


def summarize_latencies(values_ms: list[float]) -> dict[str, float]:
    if not values_ms:
        raise ValueError("Cannot summarize an empty latency list.")
    return {
        "count": len(values_ms),
        "mean_ms": float(np.mean(values_ms)),
        "min_ms": float(np.min(values_ms)),
        "p50_ms": _percentile(values_ms, 50.0),
        "p95_ms": _percentile(values_ms, 95.0),
        "max_ms": float(np.max(values_ms)),
    }


def _command_output(command: list[str]) -> str | None:
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def _git_metadata(repo_root: Path) -> dict[str, Any]:
    commit = _command_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"])
    dirty = _command_output(["git", "-C", str(repo_root), "status", "--porcelain"])
    return {"commit": commit, "dirty": bool(dirty) if dirty is not None else None}


def _load_real_sample(cfg: Any, sample_index: int) -> tuple[Any, dict[str, Any]]:
    data_cfg = OmegaConf.create(OmegaConf.to_container(cfg.data.train, resolve=True))


    data_cfg.video_augmentation = None
    data_cfg.condition_frame_augmentation = None
    dataset = instantiate(data_cfg)
    sample = dataset[int(sample_index)]

    required = (
        "video",
        "proprio",
        "text_hidden_states",
        "text_attention_mask",
        "camera_intrinsics_cv",
        "world_to_camera_cv",
        "view_valid",
        "camera_image_size",
    )
    missing = [key for key in required if key not in sample]
    if missing:
        raise KeyError(f"Processed sample is missing required keys: {missing}")

    input_image = sample["video"][:, 0].unsqueeze(0).contiguous()
    if input_image.ndim != 4:
        raise ValueError(f"Expected input image [B,C,H,W], got {tuple(input_image.shape)}")
    payload = {
        "input_image": input_image,
        "proprio": sample["proprio"][0].contiguous(),
        "context": sample["text_hidden_states"].contiguous(),
        "context_mask": sample["text_attention_mask"].contiguous(),
        "camera_intrinsics_cv": sample["camera_intrinsics_cv"][:, 0].contiguous(),
        "world_to_camera_cv": sample["world_to_camera_cv"][:, 0].contiguous(),
        "view_valid": sample["view_valid"][:, 0].contiguous(),
        "camera_image_size": sample["camera_image_size"].contiguous(),
    }
    if "agent_position_world" in sample:
        payload["agent_position_world"] = sample[
            "agent_position_world"
        ].contiguous()
    metadata = {
        "sample_index": int(sample_index),
        "dataset_dirs": [str(value) for value in data_cfg.dataset_dirs],
        "instruction": str(sample.get("instruction", sample.get("prompt", ""))),
        "input_image_shape": list(input_image.shape),
        "proprio_shape": list(payload["proprio"].shape),
        "agent_position_world_shape": (
            None
            if "agent_position_world" not in payload
            else list(payload["agent_position_world"].shape)
        ),
        "context_shape": list(payload["context"].shape),
        "num_views": int(payload["camera_intrinsics_cv"].shape[0]),
        "geometry_shapes": {
            key: list(payload[key].shape)
            for key in (
                "camera_intrinsics_cv",
                "world_to_camera_cv",
                "view_valid",
                "camera_image_size",
            )
        },
    }
    return dataset, {"inputs": payload, "metadata": metadata, "sample": sample}


def _configure_mode(
    model: torch.nn.Module,
    mode: str,
    target_layer_stride: int | None = None,
) -> None:
    if mode == "baseline":
        model.target_module_enabled = False
        if getattr(model, "target_kv_adapter", None) is not None:
            model.target_kv_adapter.reliability_gate_enabled = False
        return
    if model.target_geometry_module is None or model.target_kv_adapter is None:
        raise RuntimeError("Target module was not constructed by the supplied model config.")
    model.target_module_enabled = True
    geometry_mode = "target_3d" if mode == "target_3d_rg" else mode
    reliability_enabled = mode == "target_3d_rg"
    model.target_geometry_module.mode = geometry_mode
    model.target_kv_adapter.reliability_gate_enabled = reliability_enabled
    if isinstance(model.target_module_config, dict):
        model.target_module_config["mode"] = geometry_mode
        model.target_module_config[
            "target_reliability_gate_enabled"
        ] = reliability_enabled
    else:
        model.target_module_config.mode = geometry_mode
        model.target_module_config.target_reliability_gate_enabled = (
            reliability_enabled
        )
    if target_layer_stride is not None:
        model.target_kv_adapter.layer_stride = int(target_layer_stride)


def _run_one(
    model: torch.nn.Module,
    inputs: dict[str, torch.Tensor],
    *,
    mode: str,
    action_horizon: int,
    num_inference_steps: int,
    seed: int,
    rand_device: str,
    previous_target_state: Any,
) -> tuple[float, Any, torch.Tensor]:
    kwargs: dict[str, Any] = {
        "prompt": None,
        "input_image": inputs["input_image"],
        "action_horizon": int(action_horizon),
        "proprio": inputs["proprio"],
        "context": inputs["context"],
        "context_mask": inputs["context_mask"],
        "num_inference_steps": int(num_inference_steps),
        "seed": int(seed),
        "rand_device": str(rand_device),
    }
    if mode != "baseline":
        kwargs.update(
            camera_intrinsics_cv=inputs["camera_intrinsics_cv"],
            world_to_camera_cv=inputs["world_to_camera_cv"],
            view_valid=inputs["view_valid"],
            camera_image_size=inputs["camera_image_size"],
            previous_target_state=previous_target_state,
            return_target_state=True,
        )
        if "agent_position_world" in inputs:
            kwargs["agent_position_world"] = inputs["agent_position_world"]

    torch.cuda.synchronize()
    started_ns = time.perf_counter_ns()
    output = model.infer_action_flux2(**kwargs)
    torch.cuda.synchronize()
    latency_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0
    action = output["action"]
    if tuple(action.shape) != (int(action_horizon), int(model.action_expert.action_dim)):
        raise ValueError(f"Unexpected action shape: {tuple(action.shape)}")
    if not bool(torch.isfinite(action).all().item()):
        raise FloatingPointError(f"Non-finite action produced in mode={mode}")
    return latency_ms, output.get("target_state"), action


def _benchmark_mode(
    model: torch.nn.Module,
    inputs: dict[str, torch.Tensor],
    *,
    mode: str,
    action_horizon: int,
    num_inference_steps: int,
    warmup: int,
    measure: int,
    seed: int,
    rand_device: str,
    target_layer_stride: int | None,
) -> dict[str, Any]:
    _configure_mode(model, mode, target_layer_stride=target_layer_stride)
    previous_target_state = None
    last_action = None
    for index in range(int(warmup)):
        _, previous_target_state, last_action = _run_one(
            model,
            inputs,
            mode=mode,
            action_horizon=action_horizon,
            num_inference_steps=num_inference_steps,
            seed=seed,
            rand_device=rand_device,
            previous_target_state=previous_target_state,
        )
        print(f"[{mode}] warmup {index + 1}/{warmup}", flush=True)

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base_allocated = int(torch.cuda.memory_allocated())
    base_reserved = int(torch.cuda.memory_reserved())
    torch.cuda.reset_peak_memory_stats()
    latencies_ms: list[float] = []
    for index in range(int(measure)):
        latency_ms, previous_target_state, last_action = _run_one(
            model,
            inputs,
            mode=mode,
            action_horizon=action_horizon,
            num_inference_steps=num_inference_steps,
            seed=seed,
            rand_device=rand_device,
            previous_target_state=previous_target_state,
        )
        latencies_ms.append(latency_ms)
        print(
            f"[{mode}] measure {index + 1}/{measure}: {latency_ms:.3f} ms",
            flush=True,
        )

    peak_allocated = int(torch.cuda.max_memory_allocated())
    peak_reserved = int(torch.cuda.max_memory_reserved())
    result = summarize_latencies(latencies_ms)
    result.update(
        {
            "latencies_ms": latencies_ms,
            "base_allocated_bytes": base_allocated,
            "base_reserved_bytes": base_reserved,
            "peak_allocated_bytes": peak_allocated,
            "peak_reserved_bytes": peak_reserved,
            "peak_incremental_allocated_bytes": max(0, peak_allocated - base_allocated),
            "peak_incremental_reserved_bytes": max(0, peak_reserved - base_reserved),
            "last_action_shape": list(last_action.shape) if last_action is not None else None,
            "last_action_finite": (
                bool(torch.isfinite(last_action).all().item()) if last_action is not None else None
            ),
            "last_action": (
                last_action.detach().float().cpu().tolist()
                if last_action is not None
                else None
            ),
            "last_target_diagnostics": summarize_target_state(
                previous_target_state
            ),
        }
    )
    return result


def main() -> int:
    args = _parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA.")
    if args.warmup < 0 or args.measure <= 0:
        raise ValueError("--warmup must be >= 0 and --measure must be > 0.")
    if args.num_inference_steps <= 0:
        raise ValueError("--num-inference-steps must be > 0.")
    if args.target_layer_stride is not None and args.target_layer_stride <= 0:
        raise ValueError("--target-layer-stride must be a positive integer.")
    if args.target_view_feature_size is not None and any(
        value <= 0 for value in args.target_view_feature_size
    ):
        raise ValueError("--target-view-feature-size values must be positive.")
    if args.target_refine_layers is not None and args.target_refine_layers < 0:
        raise ValueError("--target-refine-layers must be non-negative.")

    config_path = args.config.expanduser().resolve()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    cfg = OmegaConf.load(config_path)
    if args.target_view_feature_size is not None:
        cfg.model.target_module.view_feature_size = list(
            args.target_view_feature_size
        )
    if args.share_target_visual_projection:
        cfg.model.target_module.share_visual_projection = True
    if args.target_refine_layers is not None:
        cfg.model.target_module.runtime_refine_layers = int(
            args.target_refine_layers
        )
    if args.disable_future_target_tokens:
        cfg.model.target_module.runtime_predict_future_tokens = False
    if args.disable_pad_missing_future:
        cfg.model.target_module.target_kv_pad_missing_future = False
    if args.disable_target_kv:
        cfg.model.target_module.target_kv_enabled = False


    cfg.model.load_text_encoder = False
    print(f"Loading real processed sample index {args.sample_index}...", flush=True)
    dataset, sample_payload = _load_real_sample(cfg, args.sample_index)
    inputs = sample_payload["inputs"]
    sample = sample_payload["sample"]
    action_horizon = (
        int(args.action_horizon)
        if args.action_horizon is not None
        else int(sample["action"].shape[0])
    )

    print("Instantiating shared FLUX.2/ImageWAM model...", flush=True)
    model = instantiate(
        cfg.model,
        model_dtype=torch.bfloat16,
        device=str(args.device),
    )
    print(f"Loading checkpoint: {checkpoint_path}", flush=True)
    model.load_checkpoint(str(checkpoint_path))
    model = model.to(str(args.device)).eval()


    del dataset
    report: dict[str, Any] = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "modes": list(args.modes),
            "warmup_replans": int(args.warmup),
            "measure_replans": int(args.measure),
            "num_inference_steps": int(args.num_inference_steps),
            "action_horizon": int(action_horizon),
            "seed": int(args.seed),
            "rand_device": str(args.rand_device),
            "same_model_instance": True,
            "same_checkpoint": True,
            "same_real_sample": True,
            "standard_inference_no_mask": True,
            "standard_inference_no_depth": True,
            "target_layer_stride": (
                int(args.target_layer_stride)
                if args.target_layer_stride is not None
                else int(cfg.model.target_module.get("target_kv_layer_stride", 1))
            ),
            "target_layer_stride_applies_to_baseline": False,
            "target_view_feature_size": list(
                cfg.model.target_module.get("view_feature_size", (14, 14))
            ),
            "share_target_visual_projection": bool(
                cfg.model.target_module.get("share_visual_projection", False)
            ),
            "target_refine_layers": int(
                cfg.model.target_module.get(
                    "runtime_refine_layers",
                    cfg.model.target_module.get("num_refine_layers", 2),
                )
            ),
            "predict_future_target_tokens": bool(
                cfg.model.target_module.get(
                    "runtime_predict_future_tokens",
                    cfg.model.target_module.get("predict_future_tokens", True),
                )
            ),
            "target_kv_pad_missing_future": bool(
                cfg.model.target_module.get("target_kv_pad_missing_future", True)
            ),
            "target_kv_enabled": bool(
                cfg.model.target_module.get("target_kv_enabled", True)
            ),
            "latency_scope": "complete infer_action_flux2 call with CUDA synchronization",
        },
        "paths": {
            "config": str(config_path),
            "checkpoint": str(checkpoint_path),
            "output": str(output_path),
        },
        "sample": sample_payload["metadata"],
        "hardware": {
            "cuda_device_name": torch.cuda.get_device_name(),
            "cuda_device_count": torch.cuda.device_count(),
            "cuda_capability": list(torch.cuda.get_device_capability()),
            "nvidia_smi": _command_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total",
                    "--format=csv,noheader",
                ]
            ),
        },
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "git": _git_metadata(Path(__file__).resolve().parents[2]),
        },
        "results": {},
    }

    for mode in args.modes:
        print(f"Benchmarking {mode}...", flush=True)
        report["results"][mode] = _benchmark_mode(
            model,
            inputs,
            mode=mode,
            action_horizon=action_horizon,
            num_inference_steps=args.num_inference_steps,
            warmup=args.warmup,
            measure=args.measure,
            seed=args.seed,
            rand_device=args.rand_device,
            target_layer_stride=args.target_layer_stride,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    baseline_p50 = report["results"].get("baseline", {}).get("p50_ms")
    baseline_p95 = report["results"].get("baseline", {}).get("p95_ms")
    if baseline_p50 is not None and baseline_p50 > 0:
        for mode, result in report["results"].items():
            result["p50_over_baseline"] = float(result["p50_ms"] / baseline_p50)
            result["p50_delta_ms_vs_baseline"] = float(result["p50_ms"] - baseline_p50)
            if baseline_p95 is not None and baseline_p95 > 0:
                result["p95_over_baseline"] = float(result["p95_ms"] / baseline_p95)
                result["p95_delta_ms_vs_baseline"] = float(result["p95_ms"] - baseline_p95)
    action_comparisons = {}
    for left, right in (
        ("target_3d", "baseline"),
        ("target_3d_rg", "baseline"),
        ("target_3d_rg", "target_3d"),
    ):
        left_action = report["results"].get(left, {}).get("last_action")
        right_action = report["results"].get(right, {}).get("last_action")
        if left_action is None or right_action is None:
            continue
        left_array = np.asarray(left_action, dtype=np.float64)
        right_array = np.asarray(right_action, dtype=np.float64)
        delta = left_array - right_array
        action_comparisons[f"{left}_vs_{right}"] = {
            "absolute_l2": float(np.linalg.norm(delta)),
            "relative_l2": float(
                np.linalg.norm(delta) / max(np.linalg.norm(right_array), 1e-12)
            ),
            "max_abs": float(np.max(np.abs(delta))),
        }
    report["action_comparisons"] = action_comparisons
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["results"], indent=2), flush=True)
    print(f"Wrote benchmark report to {output_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
