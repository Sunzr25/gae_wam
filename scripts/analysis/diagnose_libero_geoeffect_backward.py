#!/usr/bin/env python3
"""Run one real LIBERO mask-free GeoEffect forward/backward without saving."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch.utils.data._utils.collate import default_collate


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


_SINGLE_PROCESS_DISTRIBUTED_ENV_KEYS = (
    "RANK",
    "WORLD_SIZE",
    "LOCAL_RANK",
    "LOCAL_WORLD_SIZE",
    "GROUP_RANK",
    "ROLE_RANK",
    "ROLE_WORLD_SIZE",
    "MASTER_ADDR",
    "MASTER_PORT",
    "TORCHELASTIC_RUN_ID",
    "TORCHELASTIC_RESTART_COUNT",
    "TORCHELASTIC_MAX_RESTARTS",
    "TORCHELASTIC_ERROR_FILE",
    "PMI_RANK",
    "PMI_SIZE",
    "PMI_LOCAL_RANK",
    "OMPI_COMM_WORLD_RANK",
    "OMPI_COMM_WORLD_SIZE",
    "OMPI_COMM_WORLD_LOCAL_RANK",
    "OMPI_COMM_WORLD_LOCAL_SIZE",
    "MV2_COMM_WORLD_RANK",
    "MV2_COMM_WORLD_SIZE",
    "MV2_COMM_WORLD_LOCAL_RANK",
    "MV2_COMM_WORLD_LOCAL_SIZE",
)


def _sanitize_single_process_environment() -> dict[str, str]:
    """Remove inherited scheduler rendezvous state for this one-process smoke."""

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        raise RuntimeError(
            "The LIBERO backward diagnostic is single-process, but a "
            "torch.distributed process group is already initialized."
        )
    removed: dict[str, str] = {}
    for name in _SINGLE_PROCESS_DISTRIBUTED_ENV_KEYS:
        value = os.environ.pop(name, None)
        if value is not None:
            removed[name] = value
    return removed


def grad_stats(module: torch.nn.Module) -> dict[str, float | int]:
    trainable = [value for value in module.parameters() if value.requires_grad]
    with_grad = [value for value in trainable if value.grad is not None]
    finite = [
        value
        for value in with_grad
        if bool(torch.isfinite(value.grad).all().item())
    ]
    return {
        "trainable_tensors": len(trainable),
        "tensors_with_grad": len(with_grad),
        "finite_grad_tensors": len(finite),
        "grad_abs_sum": sum(
            float(value.grad.detach().float().abs().sum().item())
            for value in finite
        ),
    }


def main() -> int:
    cleared_distributed_environment = _sanitize_single_process_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="libero_flux2_klein_4b_geoeffect_screen_imagewam")
    parser.add_argument("--dataset-root", type=Path, action="append", required=True)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--geometry-root", type=Path, required=True)
    parser.add_argument("--qwen-cache", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--flux2-src", type=Path, required=True)
    parser.add_argument("--flux2-model", type=Path, required=True)
    parser.add_argument("--ae-model", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--action-init", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--sample-index", type=int, required=True)
    parser.add_argument("--fixed-sigma", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("The real-batch backward diagnostic requires CUDA")
    if not 0.0 < args.fixed_sigma < 1.0:
        raise ValueError("fixed-sigma must lie strictly between zero and one")

    required_files = [
        args.mask_root / "manifest.json",
        args.geometry_root / "manifest.json",
        args.dataset_stats,
        args.flux2_model,
        args.ae_model,
        args.qwen_model / "config.json",
        args.action_init,
        args.base_checkpoint,
    ]
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing diagnostic inputs: {missing}")

    dataset_dirs = ",".join(str(path.resolve()) for path in args.dataset_root)
    overrides = [
        f"task={args.task}",
        f"model.flux2_src_path={args.flux2_src.resolve()}",
        f"model.flux2_model_path={args.flux2_model.resolve()}",
        f"model.ae_model_path={args.ae_model.resolve()}",
        f"model.qwen3_model_spec={args.qwen_model.resolve()}",
        f"model.action_dit_pretrained_path={args.action_init.resolve()}",
        f"data.train.dataset_dirs=[{dataset_dirs}]",
        f"data.train.qwen_text_cache_dir={args.qwen_cache.resolve()}",
        f"data.train.pretrained_norm_stats={args.dataset_stats.resolve()}",
        f"data.train.processor.mask_sidecar_dir={args.mask_root.resolve()}",
        f"data.train.processor.geometry_sidecar_dir={args.geometry_root.resolve()}",
        "wandb.enabled=false",
        "tensorboard.enabled=false",
    ]
    config_dir = PROJECT_ROOT / "configs"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name="train", overrides=overrides)
    if cfg.model.get("mask_enabled", False):
        raise RuntimeError("LIBERO GeoEffect diagnostic resolved mask prediction")

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda:0")
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device=str(device))
    model.load_checkpoint(str(args.base_checkpoint.resolve()), optimizer=None)
    model.eval()
    model.requires_grad_(False)
    model.dit.train()
    model.dit.requires_grad_(True)
    model.apply_trainable_policy()
    if model.proprio_encoder is not None:
        model.proprio_encoder.train()
        model.proprio_encoder.requires_grad_(True)
    model.set_training_step(100)

    video_timestep = args.fixed_sigma * model.train_video_scheduler.num_train_timesteps
    action_timestep = args.fixed_sigma * model.train_action_scheduler.num_train_timesteps

    def fixed_video_t(*, batch_size, device, dtype):
        return torch.full((batch_size,), video_timestep, device=device, dtype=dtype)

    def fixed_action_t(*, batch_size, device, dtype):
        return torch.full((batch_size,), action_timestep, device=device, dtype=dtype)

    model.train_video_scheduler.sample_training_t = fixed_video_t
    model.train_action_scheduler.sample_training_t = fixed_action_t

    dataset = instantiate(cfg.data.train)
    if not 0 <= args.sample_index < len(dataset):
        raise IndexError(
            f"sample-index={args.sample_index} outside dataset length={len(dataset)}"
        )
    batch = default_collate([dataset[args.sample_index]])
    torch.cuda.reset_peak_memory_stats(device)
    loss, metrics = model.training_loss(batch)
    selected_metrics = {
        name: float(value)
        for name, value in metrics.items()
        if name.startswith("loss_") or name.startswith("geometric_effect/")
    }
    if "loss_mask" in selected_metrics:
        raise RuntimeError("Mask-free GeoEffect unexpectedly emitted loss_mask")
    if selected_metrics.get("geometric_effect/two_d_weight_sum", 0.0) <= 0.0:
        raise RuntimeError("Selected real sample has no valid 2D effect teacher")
    if selected_metrics.get("geometric_effect/three_d_weight_sum", 0.0) <= 0.0:
        raise RuntimeError("Selected real sample has no cycle-consistent 3D teacher")
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite total loss: {loss}")
    loss.backward()

    gradients = {
        "geometric_effect": grad_stats(model.geometric_effect_module),
        "video": grad_stats(model.video_expert),
        "action": grad_stats(model.action_expert),
    }
    for name, stats in gradients.items():
        if stats["tensors_with_grad"] < 1:
            raise RuntimeError(f"{name} received no gradient: {stats}")
        if stats["finite_grad_tensors"] != stats["tensors_with_grad"]:
            raise RuntimeError(f"{name} has non-finite gradients: {stats}")
        if stats["grad_abs_sum"] <= 0.0:
            raise RuntimeError(f"{name} gradient is zero: {stats}")

    report = {
        "format": "libero_geoeffect_real_batch_backward_v1",
        "status": "PASS",
        "task": args.task,
        "sample_index": args.sample_index,
        "loss": float(loss.detach().float().item()),
        "metrics": selected_metrics,
        "gradients": gradients,
        "peak_cuda_gib": torch.cuda.max_memory_allocated(device) / float(1024**3),
        "optimizer_step": False,
        "checkpoint_written": False,
        "mask_policy_input": False,
        "mask_prediction": False,
        "teacher_training_only": True,
        "cleared_distributed_environment_keys": sorted(
            cleared_distributed_environment
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)

    del batch, dataset, loss, model
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
