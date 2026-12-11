#!/usr/bin/env python3
"""One real-batch GeoEffect forward/backward without optimizer or checkpoint."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch.utils.data._utils.collate import default_collate


def _grad_stats(module: torch.nn.Module) -> dict[str, float | int]:
    trainable = [parameter for parameter in module.parameters() if parameter.requires_grad]
    with_grad = [parameter for parameter in trainable if parameter.grad is not None]
    finite = [
        parameter
        for parameter in with_grad
        if bool(torch.isfinite(parameter.grad).all().item())
    ]
    absolute_sum = sum(
        float(parameter.grad.detach().float().abs().sum().item())
        for parameter in finite
    )
    squared_sum = sum(
        float(parameter.grad.detach().float().square().sum().item())
        for parameter in finite
    )
    return {
        "trainable_tensors": len(trainable),
        "tensors_with_grad": len(with_grad),
        "finite_grad_tensors": len(finite),
        "grad_abs_sum": absolute_sum,
        "grad_l2": squared_sum**0.5,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--geometry-root", type=Path, required=True)
    parser.add_argument("--qwen-cache", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--flux2-src", type=Path, required=True)
    parser.add_argument("--flux2-model", type=Path, required=True)
    parser.add_argument("--ae-model", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--action-init", type=Path, required=True)
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        default=None,
        help=(
            "Optional policy checkpoint. Omit it to exercise the task's "
            "from-init contract (FLUX.2 base plus Action-DiT init only)."
        ),
    )
    parser.add_argument(
        "--task-indices",
        default="0,1,8,17,41",
        help="Comma-separated RoboTwin task indices retained by the diagnostic.",
    )
    parser.add_argument("--val-proportion", type=float, default=0.1)
    parser.add_argument("--sample-index", type=int, default=1000)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Number of consecutive real dataset rows used by the diagnostic.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fixed-sigma", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("GeoEffect backward diagnostic requires one CUDA GPU.")
    required = (
        args.dataset_root / "meta" / "info.json",
        args.mask_root / "manifest.json",
        args.geometry_root / "manifest.json",
        args.dataset_stats,
        args.flux2_model,
        args.ae_model,
        args.action_init,
    )
    if args.base_checkpoint is not None:
        required = (*required, args.base_checkpoint)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing diagnostic inputs: {missing}")

    overrides = [
        f"task={args.task}",
        f"model.flux2_src_path={args.flux2_src}",
        f"model.flux2_model_path={args.flux2_model}",
        f"model.ae_model_path={args.ae_model}",
        f"model.qwen3_model_spec={args.qwen_model}",
        f"model.action_dit_pretrained_path={args.action_init}",
        f"data.train.dataset_dirs=[{args.dataset_root}]",
        f"data.train.qwen_text_cache_dir={args.qwen_cache}",
        f"data.train.pretrained_norm_stats={args.dataset_stats}",
        "data.train.lerobot_v3_index_cache=null",
        f"data.train.processor.mask_sidecar_dir={args.mask_root}",
        f"data.train.processor.geometry_sidecar_dir={args.geometry_root}",
        "++data.train.episode_index_filter="
        "{mode:periodic_task_prefix,period:550,keep_first:50,"
        f"task_indices:[{args.task_indices}]}}",
        f"data.train.val_set_proportion={args.val_proportion}",
        "++data.train.val_split_level=episode",
        "wandb.enabled=false",
        "tensorboard.enabled=false",
    ]
    config_dir = Path(__file__).resolve().parents[2] / "configs"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name="train", overrides=overrides)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0")
    model = instantiate(
        cfg.model,
        model_dtype=torch.bfloat16,
        device=str(device),
    )
    if args.base_checkpoint is not None:
        model.load_checkpoint(args.base_checkpoint, optimizer=None)
    if bool(model.mask_enabled):
        raise RuntimeError(
            "This diagnostic is for mask-free GeoEffect; model.mask_enabled is true."
        )
    model.eval()
    model.requires_grad_(False)
    model.dit.train()
    model.dit.requires_grad_(True)
    model.apply_trainable_policy()
    if model.proprio_encoder is not None:
        model.proprio_encoder.train()
        model.proprio_encoder.requires_grad_(True)
    model.set_training_step(20)
    if not 0.0 < args.fixed_sigma < 1.0:
        raise ValueError("--fixed-sigma must lie strictly between zero and one.")


    fixed_video_timestep = (
        args.fixed_sigma * model.train_video_scheduler.num_train_timesteps
    )
    fixed_action_timestep = (
        args.fixed_sigma * model.train_action_scheduler.num_train_timesteps
    )

    def _fixed_video_t(*, batch_size, device, dtype):
        return torch.full(
            (batch_size,), fixed_video_timestep, device=device, dtype=dtype
        )

    def _fixed_action_t(*, batch_size, device, dtype):
        return torch.full(
            (batch_size,), fixed_action_timestep, device=device, dtype=dtype
        )

    model.train_video_scheduler.sample_training_t = _fixed_video_t
    model.train_action_scheduler.sample_training_t = _fixed_action_t

    dataset = instantiate(cfg.data.train)
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")
    if not 0 <= args.sample_index < len(dataset):
        raise IndexError(
            f"sample-index {args.sample_index} outside dataset length {len(dataset)}"
        )
    sample_stop = args.sample_index + args.batch_size
    if sample_stop > len(dataset):
        raise IndexError(
            f"batch [{args.sample_index}, {sample_stop}) exceeds dataset length "
            f"{len(dataset)}"
        )
    batch = default_collate(
        [dataset[index] for index in range(args.sample_index, sample_stop)]
    )
    torch.cuda.reset_peak_memory_stats(device)
    loss, metrics = model.training_loss(batch)
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite total loss: {loss}")
    diagnostic_metrics = {
        name: float(value)
        for name, value in metrics.items()
        if name.startswith("loss_") or name.startswith("geometric_effect/")
    }
    if "loss_mask" in diagnostic_metrics:
        raise RuntimeError(
            "Mask-free GeoEffect unexpectedly emitted loss_mask."
        )
    for name in (
        "geometric_effect/two_d_weight_sum",
        "geometric_effect/three_d_weight_sum",
    ):
        if diagnostic_metrics.get(name, 0.0) <= 0.0:
            raise RuntimeError(
                f"Expected active 2D+3D GeoEffect supervision, got {name}="
                f"{diagnostic_metrics.get(name)}"
            )
    print(
        json.dumps(
            {
                "phase": "pre_backward",
                "fixed_sigma": args.fixed_sigma,
                "metrics": diagnostic_metrics,
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    loss.backward()

    effect_stats = _grad_stats(model.geometric_effect_module)
    video_stats = _grad_stats(model.video_expert)
    action_stats = _grad_stats(model.action_expert)
    for name, stats in (
        ("geometric_effect", effect_stats),
        ("video", video_stats),
        ("action", action_stats),
    ):
        if stats["tensors_with_grad"] < 1:
            raise RuntimeError(f"{name} received no gradient: {stats}")
        if stats["finite_grad_tensors"] != stats["tensors_with_grad"]:
            raise RuntimeError(f"{name} contains non-finite gradients: {stats}")
        if stats["grad_abs_sum"] <= 0.0:
            raise RuntimeError(f"{name} gradient is identically zero: {stats}")

    report = {
        "format": "geoeffect_real_batch_backward_v1",
        "status": "PASS",
        "task": args.task,
        "sample_index": args.sample_index,
        "batch_size": args.batch_size,
        "loss": float(loss.detach().float().item()),
        "metrics": diagnostic_metrics,
        "gradients": {
            "geometric_effect": effect_stats,
            "video": video_stats,
            "action": action_stats,
        },
        "peak_cuda_gib": torch.cuda.max_memory_allocated(device)
        / float(1024**3),
        "optimizer_step": False,
        "checkpoint_written": False,
        "diagnostic_fixed_sigma": args.fixed_sigma,
        "initialization": (
            "from_init" if args.base_checkpoint is None else "policy_checkpoint"
        ),
        "base_checkpoint": (
            None
            if args.base_checkpoint is None
            else str(args.base_checkpoint.resolve())
        ),
        "mask_prediction": False,
        "effect_components": [
            "per_view_du_dv_dlog_area",
            "world_frame_dx_dy_dz",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))

    del batch, dataset, loss, model
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
