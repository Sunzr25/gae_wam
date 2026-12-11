import logging
import hashlib
import json
import inspect
import os
import re
import shutil
from contextlib import nullcontext
from math import ceil
from pathlib import Path
import time

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import send_to_device
from omegaconf import DictConfig
from PIL import Image
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from .utils.fs import ensure_dir
from .utils.logging_config import get_logger, setup_logging
from .utils.pytorch_utils import set_global_seed
from .utils.samplers import ResumableEpochSampler
from .utils.video_io import save_mp4
from .utils.video_metrics import pil_frames_to_video_tensor, video_psnr, video_ssim

logger = get_logger(__name__)


class _TrainingLogWindow:
    """Accumulate optimizer-step metrics for one emitted training record."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.steps = 0
        self.loss_sum = 0.0
        self.metric_sums: dict[str, float] = {}
        self.metric_keys: tuple[str, ...] | None = None
        self.clip_active_sum = 0.0

    def update(
        self,
        *,
        loss: float,
        metrics: dict[str, float],
        grad_clip_active: bool,
    ) -> None:
        keys = tuple(sorted(metrics))
        if self.metric_keys is None:
            self.metric_keys = keys
        elif keys != self.metric_keys:
            missing = sorted(set(self.metric_keys) - set(keys))
            added = sorted(set(keys) - set(self.metric_keys))
            raise RuntimeError(
                "Training log metric schema changed inside one aggregation "
                f"window (missing={missing}, added={added})."
            )
        self.steps += 1
        self.loss_sum += float(loss)
        self.clip_active_sum += float(bool(grad_clip_active))
        for key, value in metrics.items():
            self.metric_sums[key] = self.metric_sums.get(key, 0.0) + float(value)

    def pop(self) -> tuple[float, dict[str, float], int, float]:
        if self.steps <= 0:
            raise RuntimeError("Cannot emit an empty training log window.")
        steps = self.steps
        loss = self.loss_sum / steps
        metrics = {
            key: value / steps for key, value in self.metric_sums.items()
        }
        clip_fraction = self.clip_active_sum / steps
        self.reset()
        return loss, metrics, steps, clip_fraction


class Wan22Trainer:
    def __init__(self, model, train_dataset, val_dataset=None, *, cfg: DictConfig):
        self.wall_budget_started_at = time.monotonic()
        wall_limit = getattr(cfg, "max_wall_time_seconds", None)
        self.max_wall_time_seconds = float(wall_limit) if wall_limit is not None else None
        if self.max_wall_time_seconds is not None and self.max_wall_time_seconds <= 0:
            raise ValueError("max_wall_time_seconds must be positive when set.")
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.cfg = cfg
        self.output_dir = str(cfg.output_dir)
        self.learning_rate = float(cfg.learning_rate)
        self.weight_decay = float(cfg.weight_decay)
        self.batch_size = int(cfg.batch_size)
        self.num_workers = int(cfg.num_workers)

        self.prefetch_factor = (
            int(cfg.prefetch_factor) if getattr(cfg, "prefetch_factor", None) is not None else None
        )
        self.persistent_workers = bool(getattr(cfg, "persistent_workers", False))
        self.num_epochs = int(cfg.num_epochs)
        max_steps = cfg.max_steps
        self.max_steps = int(max_steps) if max_steps is not None else None
        stop_after_steps = getattr(cfg, "stop_after_steps", None)
        self.stop_after_steps = (
            int(stop_after_steps) if stop_after_steps is not None else None
        )
        self.stop_after_shared_prefix = bool(
            getattr(cfg, "stop_after_shared_prefix", False)
        )
        if self.stop_after_steps is not None and self.stop_after_steps <= 0:
            raise ValueError("`stop_after_steps` must be positive when set.")
        if self.stop_after_steps is not None and self.stop_after_shared_prefix:
            raise ValueError(
                "Set only one of stop_after_steps and stop_after_shared_prefix."
            )
        self.log_every = int(cfg.log_every)


        self.log_window_aggregation_enabled = bool(
            getattr(cfg, "log_window_aggregation_enabled", False)
        )
        self._training_log_window = _TrainingLogWindow()
        self.save_every = int(cfg.save_every)
        self.keep_latest_state_only = bool(getattr(cfg, "keep_latest_state_only", False))
        self.save_training_state = bool(getattr(cfg, "save_training_state", True))
        self.eval_every = int(cfg.eval_every)
        self.eval_num_inference_steps = int(cfg.eval_num_inference_steps)
        self.eval_num_samples = max(int(getattr(cfg, "eval_num_samples", 1)), 1)
        self.rank_timer_every = int(getattr(cfg, "rank_timer_every", 0) or 0)
        self.rank_timer_sync_cuda = bool(getattr(cfg, "rank_timer_sync_cuda", True))
        self.gradient_accumulation_steps = int(cfg.gradient_accumulation_steps)
        self.max_grad_norm = float(cfg.max_grad_norm)
        self.seed = int(cfg.seed)

        self.resume = cfg.resume
        self._weights_resume_loaded_before_prepare = False
        self.target_component_resume = getattr(
            cfg, "target_component_resume", None
        )
        self._target_components_loaded_before_prepare = False
        self.mixed_precision = str(cfg.mixed_precision).strip().lower()
        if self.mixed_precision not in {"no", "fp16", "bf16"}:
            raise ValueError(
                f"Unsupported mixed_precision: {cfg.mixed_precision}. "
                "Expected one of: ['no', 'fp16', 'bf16']."
            )
        self.wandb_enabled = bool(cfg.wandb.enabled)
        tensorboard_cfg = getattr(cfg, "tensorboard", None)
        self.tensorboard_enabled = bool(
            tensorboard_cfg is not None and tensorboard_cfg.get("enabled", False)
        )

        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=self.mixed_precision,
            step_scheduler_with_optimizer=False,
        )
        deepspeed_plugin = getattr(
            self.accelerator.state, "deepspeed_plugin", None
        )
        deepspeed_config = (
            getattr(deepspeed_plugin, "deepspeed_config", {})
            if deepspeed_plugin is not None
            else {}
        )
        zero_stage = (
            deepspeed_config.get("zero_optimization", {}).get("stage", "disabled")
            if isinstance(deepspeed_config, dict)
            else "unknown"
        )
        logger.info(
            "Accelerate training: distributed_type=%s zero_stage=%s world_size=%d process_index=%d cfg_mixed_precision=%s accelerator_mixed_precision=%s grad_accum=%d grad_clip=%.4f",
            self.accelerator.distributed_type,
            zero_stage,
            self.accelerator.num_processes,
            self.accelerator.process_index,
            self.mixed_precision,
            self.accelerator.mixed_precision,
            self.gradient_accumulation_steps,
            self.max_grad_norm,
        )
        logger.info("using accelerator.device=%s", self.accelerator.device)
        if self.accelerator.is_main_process:
            logger.info(
                "[mem-init] main pid=%d IMAGEWAM_MEM_TRIM_EVERY=%s "
                "IMAGEWAM_M_TRIM_THRESHOLD=%s IMAGEWAM_M_MMAP_THRESHOLD=%s "
                "IMAGEWAM_M_TOP_PAD=%s MALLOC_ARENA_MAX=%s",
                os.getpid(),
                os.environ.get("IMAGEWAM_MEM_TRIM_EVERY", "<unset>"),
                os.environ.get("IMAGEWAM_M_TRIM_THRESHOLD", "<unset>"),
                os.environ.get("IMAGEWAM_M_MMAP_THRESHOLD", "<unset>"),
                os.environ.get("IMAGEWAM_M_TOP_PAD", "<unset>"),
                os.environ.get("MALLOC_ARENA_MAX", "<unset>"),
            )
        worker_init_fn = set_global_seed(self.seed, get_worker_init_fn=True)
        self._assert_dataset_length_consistent(self.train_dataset, "train_dataset")
        if self.val_dataset is not None:
            self._assert_dataset_length_consistent(self.val_dataset, "val_dataset")


        self._apply_dit_only_train_mode(self.model)
        self._load_weights_checkpoint_before_prepare()
        self._load_target_components_before_prepare()
        parameter_groups = self._build_optimizer_parameter_groups(
            self.model,
            cfg,
            base_learning_rate=self.learning_rate,
        )
        if not parameter_groups:
            raise ValueError("No trainable parameters found after applying trainable policy.")
        self.optimizer = torch.optim.AdamW(
            parameter_groups,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.95),
        )
        logger.info(
            "Optimizer groups: %s",
            ", ".join(
                f"{group['name']}={len(group['params'])} tensors@{group['lr']:.2e}"
                for group in parameter_groups
            ),
        )

        self.train_loader = self._build_loader(self.train_dataset, worker_init_fn=worker_init_fn)
        total_train_steps = self._estimate_total_train_steps()
        self.max_steps = total_train_steps
        if (
            self.stop_after_steps is not None
            and self.stop_after_steps > total_train_steps
        ):
            raise ValueError(
                "`stop_after_steps` cannot exceed the scheduler's "
                f"max_steps ({self.stop_after_steps} > {total_train_steps})."
            )
        shared_prefix_spec_fn = getattr(
            self.model, "shared_prefix_checkpoint_spec", None
        )
        self.shared_prefix_checkpoint_spec = (
            shared_prefix_spec_fn(total_train_steps)
            if callable(shared_prefix_spec_fn)
            else None
        )
        if self.stop_after_shared_prefix:
            if self.shared_prefix_checkpoint_spec is None:
                raise ValueError(
                    "stop_after_shared_prefix requires an enabled V3 "
                    "shared-prefix checkpoint specification."
                )
            self.run_stop_step = int(self.shared_prefix_checkpoint_spec.step)
        else:
            self.run_stop_step = (
                total_train_steps
                if self.stop_after_steps is None
                else self.stop_after_steps
            )
        warmup_steps_cfg = getattr(cfg, "warmup_steps", None)
        warmup_steps = int(total_train_steps * 0.05) if warmup_steps_cfg is None else int(warmup_steps_cfg)
        logger.info(
            "Scheduler setup: type=%s total_train_steps=%d warmup_steps=%d",
            cfg.lr_scheduler_type,
            total_train_steps,
            warmup_steps,
        )
        self.scheduler = self._build_scheduler(
            scheduler_type=cfg.lr_scheduler_type,
            total_train_steps=total_train_steps,
            warmup_steps=warmup_steps,
        )
        self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0
        self.geoeffect_nominal_exposure = 0.0
        self.geoeffect_lr_weighted_head_exposure = 0.0
        self.geoeffect_lr_weighted_backbone_exposure = 0.0

        self.checkpoint_root = os.path.join(self.output_dir, "checkpoints")
        self.weights_dir = os.path.join(self.checkpoint_root, "weights")
        self.state_dir = os.path.join(self.checkpoint_root, "state")
        self.eval_dir = os.path.join(self.output_dir, "eval")

        ensure_dir(self.output_dir)
        ensure_dir(self.checkpoint_root)
        ensure_dir(self.weights_dir)
        ensure_dir(self.state_dir)
        ensure_dir(self.eval_dir)

        self.model, self.optimizer, self.train_loader, self.scheduler = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.scheduler
        )
        self._validate_deepspeed_numerics_contract()
        self.optimizer.zero_grad(set_to_none=True)
        self.wandb_run = None
        self.tensorboard_writer = None
        self._init_wandb()
        self._resume_or_load_checkpoint()
        self._init_tensorboard()

        val_size = len(self.val_dataset) if self.val_dataset is not None else len(self.train_dataset)
        logger.info("Train/val dataset size: %d/%d", len(self.train_dataset), val_size)

    def _validate_deepspeed_numerics_contract(self) -> None:
        """Verify that DeepSpeed, rather than only Trainer, owns the guards."""

        plugin = getattr(self.accelerator.state, "deepspeed_plugin", None)
        if plugin is None:
            return
        gradient_clipping = getattr(self.model, "gradient_clipping", None)
        if not callable(gradient_clipping):
            raise RuntimeError(
                "DeepSpeed is active but the prepared model exposes no "
                "gradient_clipping() contract."
            )
        resolved_clip = float(gradient_clipping())
        if not np.isfinite(resolved_clip) or not np.isclose(
            resolved_clip, self.max_grad_norm, rtol=0.0, atol=1e-8
        ):
            raise RuntimeError(
                "Resolved DeepSpeed gradient clipping does not match Trainer: "
                f"engine={resolved_clip}, trainer={self.max_grad_norm}."
            )

        overflow_check = None
        engine_config = getattr(self.model, "_config", None)
        bf16_config = getattr(engine_config, "bfloat16_config", None)
        if bf16_config is not None:
            overflow_check = bool(
                getattr(bf16_config, "check_grad_overflow", False)
            )
        if self.mixed_precision == "bf16" and overflow_check is not True:
            raise RuntimeError(
                "DeepSpeed bf16 gradient-overflow checking must be enabled "
                "before optimizer.step."
            )
        logger.info(
            "DeepSpeed numerical guards: gradient_clipping=%.4f "
            "bf16_check_grad_overflow=%s",
            resolved_clip,
            overflow_check,
        )

    def _current_training_learning_rates(self) -> tuple[float, float]:
        """Return shared-backbone and GeoEffect-head LRs for diagnostics."""

        groups = list(self.optimizer.param_groups)
        if not groups:
            raise RuntimeError("Optimizer has no parameter groups.")
        named = {str(group.get("name", "")): group for group in groups}
        shared_group = named.get("other") or named.get("video")
        if shared_group is None:
            shared_group = next(
                (
                    group
                    for group in groups
                    if str(group.get("name", "")) != "geometric_effect"
                ),
                groups[0],
            )
        global_lr = float(shared_group["lr"])
        effect_lr = float(
            named.get("geometric_effect", shared_group)["lr"]
        )
        if (
            not np.isfinite(global_lr)
            or global_lr < 0.0
            or not np.isfinite(effect_lr)
            or effect_lr < 0.0
        ):
            raise FloatingPointError(
                "Optimizer learning rates must be finite and non-negative."
            )
        return global_lr, effect_lr

    def _update_geoeffect_exposure(
        self, loss_dict: dict[str, float]
    ) -> None:
        """Accumulate distinct head-learning and backbone-grounding budgets."""

        weight_key = (
            "geometric_effect/geo_loss_weight"
            if "geometric_effect/geo_loss_weight" in loss_dict
            else "geometric_effect/loss_weight"
        )
        if weight_key not in loss_dict:
            return
        weight = float(loss_dict[weight_key])
        alpha = float(
            loss_dict.get(
                "geometric_effect/geo_backbone_coupling_alpha", 1.0
            )
        )
        global_lr = float(loss_dict.get("geometric_effect/global_lr", 0.0))
        effect_lr = float(
            loss_dict.get("geometric_effect/effect_head_lr", global_lr)
        )
        values = (weight, alpha, global_lr, effect_lr)
        if not all(np.isfinite(value) for value in values):
            raise FloatingPointError(
                "GeoEffect exposure inputs must all be finite."
            )
        if weight < 0.0 or not 0.0 <= alpha <= 1.0:
            raise ValueError(
                "GeoEffect exposure requires weight>=0 and alpha in [0,1]."
            )
        self.geoeffect_nominal_exposure += weight
        self.geoeffect_lr_weighted_head_exposure += effect_lr * weight
        self.geoeffect_lr_weighted_backbone_exposure += (
            global_lr * weight * alpha
        )
        loss_dict.update(
            {
                "geometric_effect/geo_nominal_exposure": float(
                    self.geoeffect_nominal_exposure
                ),
                "geometric_effect/geo_lr_weighted_head_exposure": float(
                    self.geoeffect_lr_weighted_head_exposure
                ),
                "geometric_effect/geo_lr_weighted_backbone_exposure": float(
                    self.geoeffect_lr_weighted_backbone_exposure
                ),
            }
        )

    @staticmethod
    def _build_optimizer_parameter_groups(
        model,
        cfg: DictConfig,
        *,
        base_learning_rate: float,
    ) -> list[dict]:
        """Build disjoint expert/module groups with optional LR overrides."""

        def module_parameter_ids(module) -> set[int]:
            if module is None:
                return set()
            return {id(param) for param in module.parameters()}

        action_ids = module_parameter_ids(getattr(model, "action_expert", None))
        video_ids = module_parameter_ids(getattr(model, "video_expert", None))
        target_ids = (
            module_parameter_ids(getattr(model, "target_geometry_module", None))
            | module_parameter_ids(getattr(model, "target_kv_adapter", None))
            | module_parameter_ids(getattr(model, "joint_target3d_stream", None))
        )
        target_action_ids = (
            module_parameter_ids(
                getattr(model, "target_action_residual_expert", None)
            )
            | module_parameter_ids(
                getattr(model, "target_action_xyz_adapter", None)
            )
        )
        geometry_alignment_ids = module_parameter_ids(
            getattr(model, "geometry_alignment_module", None)
        )
        cross_view_fusion_ids = module_parameter_ids(
            getattr(model, "cross_view_fusion_module", None)
        )
        geometric_effect_ids = module_parameter_ids(
            getattr(model, "geometric_effect_module", None)
        )
        full_state_alignment_ids = module_parameter_ids(
            getattr(model, "full_state_alignment_module", None)
        )
        proprio_ids = module_parameter_ids(getattr(model, "proprio_encoder", None))
        categories = (
            ("action", action_ids, "action_learning_rate"),
            (
                "target_action",
                target_action_ids,
                "target_action_learning_rate",
            ),
            ("target", target_ids, "target_learning_rate"),
            (
                "geometry_alignment",
                geometry_alignment_ids,
                "geometry_alignment_learning_rate",
            ),
            (
                "cross_view_fusion",
                cross_view_fusion_ids,
                "cross_view_fusion_learning_rate",
            ),
            (
                "geometric_effect",
                geometric_effect_ids,
                "geometric_effect_learning_rate",
            ),
            (
                "full_state_alignment",
                full_state_alignment_ids,
                "full_state_alignment_learning_rate",
            ),
            ("video", video_ids, "video_learning_rate"),
            ("proprio", proprio_ids, "proprio_learning_rate"),
        )
        trainable = [param for param in model.parameters() if param.requires_grad]
        assigned: set[int] = set()
        groups: list[dict] = []
        for name, parameter_ids, config_key in categories:
            params = [
                param
                for param in trainable
                if id(param) in parameter_ids and id(param) not in assigned
            ]
            if not params:
                continue
            configured_lr = getattr(cfg, config_key, None)
            learning_rate = (
                float(base_learning_rate)
                if configured_lr is None
                else float(configured_lr)
            )
            groups.append({"name": name, "params": params, "lr": learning_rate})
            assigned.update(id(param) for param in params)
        remaining = [param for param in trainable if id(param) not in assigned]
        if remaining:
            groups.append(
                {
                    "name": "other",
                    "params": remaining,
                    "lr": float(base_learning_rate),
                }
            )
            assigned.update(id(param) for param in remaining)
        if len(assigned) != len({id(param) for param in trainable}):
            raise RuntimeError(
                "Optimizer parameter grouping did not cover every trainable parameter."
            )
        return groups

    def _init_wandb(self):
        if not self.wandb_enabled or not self.accelerator.is_main_process:
            return
        try:
            import wandb
        except ImportError as e:
            raise ImportError(
                "wandb logging is enabled in config (`wandb.enabled=true`) but wandb is not installed."
            ) from e

        self.wandb_run = wandb.init(
            entity=self.cfg.wandb.workspace,
            project=self.cfg.wandb.project,
            name=self.cfg.wandb.name,
            group=None if self.cfg.wandb.group in (None, "null", "") else str(self.cfg.wandb.group),
            mode=self.cfg.wandb.mode,
            dir=self.output_dir,
        )
        logger.info(
            "Initialized wandb run: workspace=%s project=%s name=%s",
            self.cfg.wandb.workspace,
            self.cfg.wandb.project,
            self.cfg.wandb.name,
        )

    def _wandb_log(self, payload: dict):
        if self.wandb_run is None:
            return
        self.wandb_run.log(payload, step=self.global_step)

    def _finish_wandb(self):
        if self.wandb_run is None:
            return
        wandb_run = self.wandb_run
        self.wandb_run = None
        wandb_run.finish()

    def _init_tensorboard(self):
        if not self.tensorboard_enabled or not self.accelerator.is_main_process:
            return
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as e:
            raise ImportError(
                "TensorBoard logging is enabled in config "
                "(`tensorboard.enabled=true`) but tensorboard is not installed."
            ) from e

        tensorboard_cfg = self.cfg.tensorboard
        configured_log_dir = tensorboard_cfg.get("log_dir")
        if configured_log_dir in (None, "", "null"):
            log_dir = os.path.join(self.output_dir, "tensorboard")
        else:
            log_dir = os.path.expanduser(str(configured_log_dir))
            if not os.path.isabs(log_dir):
                log_dir = os.path.join(self.output_dir, log_dir)

        self.tensorboard_writer = SummaryWriter(
            log_dir=log_dir,
            purge_step=self.global_step if self.global_step > 0 else None,
            flush_secs=int(tensorboard_cfg.get("flush_secs", 30)),
        )
        logger.info("Initialized TensorBoard writer: log_dir=%s", log_dir)

    def _tensorboard_log(self, payload: dict):
        if self.tensorboard_writer is None:
            return
        for key, value in payload.items():
            if isinstance(value, (int, float, np.integer, np.floating)):
                self.tensorboard_writer.add_scalar(key, value, self.global_step)
        self.tensorboard_writer.flush()

    def _finish_tensorboard(self):
        if self.tensorboard_writer is None:
            return
        # Detach the writer first so a failed flush/close cannot be retried by


        writer = self.tensorboard_writer
        self.tensorboard_writer = None
        errors = []
        try:
            writer.flush()
        except BaseException as error:
            errors.append(error)
        try:
            writer.close()
        except BaseException as error:
            errors.append(error)
        if errors:
            raise errors[0]

    def close(self):


        errors = []
        for name, cleanup in (
            ("TensorBoard", self._finish_tensorboard),
            ("W&B", self._finish_wandb),
            ("Accelerate", self.accelerator.end_training),
        ):
            try:
                cleanup()
            except BaseException as error:
                logger.exception("%s cleanup failed.", name)
                errors.append(error)
        if errors:
            raise errors[0]

    def _can_capture_optimizer_group_grad_norms(self) -> bool:
        """Whether parameter ``.grad`` still exists at Trainer log time."""

        return (
            getattr(self.accelerator.state, "deepspeed_plugin", None) is None
        )

    def _build_loader(self, dataset, worker_init_fn=None):
        self.train_sampler = ResumableEpochSampler(
            dataset=dataset,
            seed=self.seed,
            batch_size=self.batch_size,
            num_processes=self.accelerator.num_processes,
        )
        loader_kwargs = dict(
            dataset=dataset,
            batch_size=self.batch_size,
            shuffle=False,
            sampler=self.train_sampler,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=worker_init_fn,
        )
        if self.num_workers > 0:
            if self.prefetch_factor is not None:
                loader_kwargs["prefetch_factor"] = self.prefetch_factor


            loader_kwargs["persistent_workers"] = self.persistent_workers
        if self.accelerator.is_main_process:
            logger.info(
                "[loader] num_workers=%d batch_size=%d pin_memory=%s "
                "prefetch_factor=%s persistent_workers=%s",
                self.num_workers,
                self.batch_size,
                loader_kwargs["pin_memory"],
                loader_kwargs.get("prefetch_factor", "<default=2>"),
                loader_kwargs.get("persistent_workers", False),
            )
        return DataLoader(**loader_kwargs)

    def _assert_dataset_length_consistent(self, dataset, dataset_name: str):
        if not hasattr(dataset, "__len__"):
            raise TypeError(f"`{dataset_name}` must implement __len__ for rank consistency checks.")

        local_length = len(dataset)
        gathered_lengths = self.accelerator.gather(
            torch.tensor([local_length], device=self.accelerator.device, dtype=torch.int64)
        ).reshape(-1)
        if torch.all(gathered_lengths == gathered_lengths[0]):
            return

        if self.accelerator.is_main_process:
            print(f"[dataset-check] {dataset_name} length mismatch across ranks after initialization:")
            for rank, rank_length in enumerate(gathered_lengths.cpu().tolist()):
                print(f"rank {rank}: {rank_length}")
        self.accelerator.wait_for_everyone()
        raise RuntimeError(
            f"{dataset_name} length mismatch across ranks: {gathered_lengths.cpu().tolist()}"
        )

    def _wall_time_budget_expired(self) -> bool:
        if self.max_wall_time_seconds is None:
            return False
        elapsed = torch.tensor(
            [time.monotonic() - self.wall_budget_started_at],
            dtype=torch.float32,
            device=self.accelerator.device,
        )


        return bool(self.accelerator.gather(elapsed).max().item() >= self.max_wall_time_seconds)

    def _estimate_total_train_steps(self) -> int:
        if self.max_steps is not None:
            return max(int(self.max_steps), 1)

        if not hasattr(self.train_dataset, "__len__"):
            raise TypeError("`train_dataset` must implement __len__ when `max_steps` is None.")

        num_processes = max(int(self.accelerator.num_processes), 1)
        global_batch_size = max(self.batch_size * num_processes, 1)
        micro_steps_per_epoch = max(ceil(len(self.train_dataset) / global_batch_size), 1)
        opt_steps_per_epoch = max(
            ceil(micro_steps_per_epoch / self.gradient_accumulation_steps),
            1,
        )
        return max(opt_steps_per_epoch * self.num_epochs, 1)

    def _build_scheduler(self, scheduler_type, total_train_steps: int, warmup_steps: int = 0):
        scheduler_type = str(scheduler_type).strip().lower()
        total_train_steps = max(int(total_train_steps), 1)
        warmup_steps = min(max(int(warmup_steps), 0), total_train_steps - 1)

        remaining_steps = max(total_train_steps - warmup_steps, 1)
        if scheduler_type == "cosine":
            main_scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=remaining_steps,
                eta_min=self.learning_rate * 0.01,
            )
        elif scheduler_type == "constant":
            main_scheduler = ConstantLR(self.optimizer, factor=1.0, total_iters=remaining_steps)
        else:
            raise ValueError(
                f"Unsupported lr_scheduler_type: {scheduler_type}. "
                "Expected one of: ['cosine', 'constant']."
            )

        if warmup_steps <= 0:
            return main_scheduler

        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=1.0 / warmup_steps,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        return SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_steps],
        )

    def _estimate_eta(self):
        elapsed = max(time.perf_counter() - self.run_start_time, 1e-6)
        done_steps = max(self.global_step - self.run_start_step, 1)
        steps_per_sec = done_steps / elapsed
        remaining_steps = max(self.run_stop_step - self.global_step, 0)
        eta_seconds = int(remaining_steps / max(steps_per_sec, 1e-9))
        eta_h, eta_rem = divmod(eta_seconds, 3600)
        eta_m, eta_s = divmod(eta_rem, 60)
        return f"{eta_h:02d}:{eta_m:02d}:{eta_s:02d}", steps_per_sec

    def _rank_timer_sync(self, enabled: bool):
        if not enabled or not self.rank_timer_sync_cuda:
            return
        if self.accelerator.device.type == "cuda":
            torch.cuda.synchronize(self.accelerator.device)

    def _gather_rank_timer_stats(self, timings: dict[str, float], device: torch.device):
        names = ("data", "forward", "backward", "optimizer", "metrics", "total")
        local = torch.tensor(
            [float(timings.get(name, 0.0)) for name in names],
            device=device,
            dtype=torch.float32,
        )
        gathered = self.accelerator.gather(local).reshape(self.accelerator.num_processes, len(names))
        return names, gathered.detach().cpu()

    def _validate_loss_metric_schema(
        self, loss_dict: dict[str, float], device: torch.device
    ) -> tuple[str, ...]:
        """Fail fast if data-dependent metric keys differ across ranks."""

        keys = tuple(sorted(str(key) for key in loss_dict))
        payload = "\0".join(keys).encode("utf-8")
        digest = int.from_bytes(
            hashlib.sha256(payload).digest()[:8], "little"
        ) % (2**63 - 1)
        local = torch.tensor(
            [len(keys), digest], device=device, dtype=torch.int64
        )
        gathered = self.accelerator.gather(local).reshape(
            self.accelerator.num_processes, 2
        )
        if not bool((gathered == gathered[0]).all().item()):
            signatures = [
                {"rank": rank, "count": int(row[0]), "digest": int(row[1])}
                for rank, row in enumerate(gathered.detach().cpu().tolist())
            ]
            raise RuntimeError(
                "Distributed loss metric schema differs across ranks; "
                f"local_keys={keys}, rank_signatures={signatures}. "
                "Data-dependent branches must emit fixed metric keys."
            )
        return keys

    @staticmethod
    def _format_rank_timer_stats(names, stats: torch.Tensor) -> str:
        parts = []
        for idx, name in enumerate(names):
            values = stats[:, idx]
            max_rank = int(torch.argmax(values).item())
            parts.append(
                f"{name}=mean:{values.mean().item():.3f}s "
                f"min:{values.min().item():.3f}s "
                f"max:r{max_rank}:{values[max_rank].item():.3f}s"
            )
        return " | ".join(parts)

    def _maybe_log_omnigen2_forward_profile(self, device: torch.device):
        model = self.accelerator.unwrap_model(self.model)
        profile_tensor = getattr(model, "_last_omnigen2_forward_profile_tensor", None)
        if profile_tensor is None:
            return

        profile_tensor = profile_tensor.detach().to(device=device, dtype=torch.float32)
        gathered = self.accelerator.gather(profile_tensor)
        num_ranks = max(int(self.accelerator.num_processes), 1)
        if gathered.numel() % num_ranks != 0:
            if self.accelerator.is_main_process:
                logger.warning(
                    "Cannot format OmniGen2 forward profile: gathered shape=%s num_ranks=%d",
                    tuple(gathered.shape),
                    num_ranks,
                )
            return
        gathered = gathered.reshape(num_ranks, -1).detach().cpu()
        if not self.accelerator.is_main_process:
            return

        phase_names = list(getattr(model, "_last_omnigen2_forward_profile", {}).get("phase_names", []))
        if not phase_names:
            phase_names = ["build_inputs", "noise_sched", "video_pre", "action_pre", "mask", "mot", "post_loss"]
        num_phases = len(phase_names)
        expected = 2 * num_phases + 10
        if gathered.shape[1] < expected:
            logger.warning("OmniGen2 forward profile is too short: shape=%s expected>=%d", tuple(gathered.shape), expected)
            return

        meta = gathered[:, 2 * num_phases :]
        should_log = bool(torch.any(meta[:, 1] > 0.5).item())
        if not should_log:
            return

        durations = gathered[:, :num_phases]
        arrivals = gathered[:, num_phases : 2 * num_phases]
        parts = []
        for idx, name in enumerate(phase_names):
            values = durations[:, idx]
            arrival_values = arrivals[:, idx]
            max_rank = int(torch.argmax(values).item())
            arrival_skew = float((arrival_values.max() - arrival_values.min()).item())
            parts.append(
                f"{name}=mean:{values.mean().item():.3f}s "
                f"min:{values.min().item():.3f}s max:r{max_rank}:{values[max_rank].item():.3f}s "
                f"arr_skew:{arrival_skew:.3f}s"
            )

        total = durations.sum(dim=1)
        total_max_rank = int(torch.argmax(total).item())
        peak = meta[:, 9]
        peak_rank = int(torch.argmax(peak).item())
        logger.info(
            "[omnigen2-forward-profile] step=%d total=mean:%.3fs min:%.3fs max:r%d:%.3fs "
            "video_seq=%.0f-%.0f action_seq=%.0f-%.0f cap=%.0f-%.0f seq=%.0f-%.0f "
            "peak=max:r%d:%.2fGiB | %s",
            self.global_step,
            total.mean().item(),
            total.min().item(),
            total_max_rank,
            total[total_max_rank].item(),
            meta[:, 3].min().item(),
            meta[:, 3].max().item(),
            meta[:, 4].min().item(),
            meta[:, 4].max().item(),
            meta[:, 5].min().item(),
            meta[:, 6].max().item(),
            meta[:, 7].min().item(),
            meta[:, 8].max().item(),
            peak_rank,
            peak[peak_rank].item(),
            " | ".join(parts),
        )

    @staticmethod
    def _looks_like_weights_checkpoint(path: Path) -> bool:
        return path.suffix.lower() in {".pt", ".pth", ".bin"} or path.is_file()

    def _load_weights_checkpoint_before_prepare(self):
        resume = self.resume
        if not resume:
            return

        resume_path = Path(str(resume))
        if resume_path.is_dir():
            return
        if not resume_path.exists():
            if self._looks_like_weights_checkpoint(resume_path):
                raise FileNotFoundError(f"Resume checkpoint not found: {resume}")
            return
        if not self._looks_like_weights_checkpoint(resume_path):
            return

        logger.info(
            "Loading weights checkpoint before accelerator.prepare so optimizer/master weights start from checkpoint: %s",
            resume,
        )
        self.model.load_checkpoint(str(resume_path), optimizer=None)
        self._weights_resume_loaded_before_prepare = True
        logger.warning("Loaded weights only; optimizer/scheduler/global step will start fresh.")

    def _load_target_components_before_prepare(self):
        source = self.target_component_resume
        if source in (None, "", "null"):
            return
        source_path = Path(str(source))
        if not source_path.is_file():
            raise FileNotFoundError(
                f"Target component checkpoint not found: {source_path}"
            )
        loader = getattr(self.model, "load_target_components", None)
        if not callable(loader):
            raise RuntimeError(
                "target_component_resume requires model.load_target_components()."
            )
        provenance = loader(str(source_path))
        self._target_components_loaded_before_prepare = True
        logger.warning(
            "Loaded Target3D components only; residual expert, optimizer, "
            "scheduler, and global step start fresh. provenance=%s",
            provenance,
        )

    def _resume_or_load_checkpoint(self):
        resume = self.resume
        if not resume:
            return
        resume_path = Path(str(resume))
        if self._weights_resume_loaded_before_prepare:
            logger.info("Weights checkpoint was loaded before accelerator.prepare; skipping post-prepare weights load.")
            return
        if resume_path.is_dir():
            logger.info("Resuming full training state from directory: %s", resume)
            self.load_training_state(str(resume_path))
            return
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume}")
        logger.info("Loading weight checkpoint only: %s", resume)
        self.accelerator.unwrap_model(self.model).load_checkpoint(str(resume_path), optimizer=None)
        logger.warning(
            "Loaded weights after accelerator.prepare; optimizer/master weights may not be synchronized. "
            "Prefer loading weights-only checkpoints before prepare."
        )

    def _set_dit_only_train_mode(self):

        logger.info("Setting DiT to train mode and freezing other model components.")
        model = self.accelerator.unwrap_model(self.model)
        self._apply_dit_only_train_mode(model)

    @staticmethod
    def _apply_dit_only_train_mode(model):
        model.eval()
        model.requires_grad_(False)
        model.dit.train()
        model.dit.requires_grad_(True)
        apply_policy = getattr(model, "apply_trainable_policy", None)
        if callable(apply_policy):
            apply_policy()
        proprio_encoder = getattr(model, "proprio_encoder", None)
        if proprio_encoder is not None:
            target_config = getattr(model, "target_module_config", {})
            freeze_base = bool(
                target_config.get("target_action_freeze_base", False)
            )
            if freeze_base:
                proprio_encoder.eval()
                proprio_encoder.requires_grad_(False)
            else:
                proprio_encoder.train()
                proprio_encoder.requires_grad_(True)

    @staticmethod
    def _to_batched_eval_sample(sample):
        video = sample["video"]
        prompt = sample["prompt"]
        action = sample.get("action", None)
        proprio = sample.get("proprio", None)
        context = sample.get("context", None)
        context_mask = sample.get("context_mask", None)
        text_hidden_states = sample.get("text_hidden_states", None)
        text_attention_mask = sample.get("text_attention_mask", None)
        dataset_name = sample.get("dataset_name", None)
        embodiment = sample.get("embodiment", None)
        action_is_pad = sample.get("action_is_pad", None)
        action_dim_is_pad = sample.get("action_dim_is_pad", None)
        image_is_pad = sample.get("image_is_pad", None)
        proprio_is_pad = sample.get("proprio_is_pad", None)
        proprio_dim_is_pad = sample.get("proprio_dim_is_pad", None)

        if not isinstance(video, torch.Tensor):
            raise TypeError(
                f"Expected tensor video for evaluation, got {type(video)}. "
                "Evaluation now expects `video` with shape [3,T,H,W] or [B,3,T,H,W]."
            )
        if video.ndim == 4:
            video = video.unsqueeze(0)
        if video.ndim != 5:
            raise ValueError(f"Expected video shape [3,T,H,W] or [B,3,T,H,W], got {tuple(video.shape)}")
        num_video_frames = video.shape[2]
        if num_video_frames <= 1:
            raise ValueError(f"`sample['video']` must have at least 2 frames for action evaluation, got {num_video_frames}")

        if isinstance(prompt, str):
            prompt = [prompt]
        elif isinstance(prompt, tuple):
            prompt = list(prompt)
        elif not isinstance(prompt, list):
            raise TypeError(f"Expected prompt type str/list[str], got {type(prompt)}")
        if len(prompt) != video.shape[0]:
            raise ValueError(f"Prompt batch mismatch: len(prompt)={len(prompt)} vs video batch={video.shape[0]}")

        action_horizon = None
        action = None
        if "action" in sample:
            action = sample["action"]
            if not isinstance(action, torch.Tensor):
                raise TypeError(
                    f"`sample['action']` must be a torch.Tensor, got {type(action)}"
                )
            if action.ndim == 2:
                action = action.unsqueeze(0)
            if action.ndim != 3:
                raise ValueError(f"`sample['action']` must be 3D [B, T, a_dim], got shape {tuple(action.shape)}")
            if action.shape[1] % (num_video_frames - 1) != 0:
                raise ValueError(f"`sample['action']` temporal dimension must be divisible by video frames-1={num_video_frames - 1}, got {action.shape[1]}")
            action_horizon = int(action.shape[1])

        proprio = None
        if "proprio" in sample:
            proprio = sample["proprio"]
            if not isinstance(proprio, torch.Tensor):
                raise TypeError(f"`sample['proprio']` must be a torch.Tensor, got {type(proprio)}")
            if proprio.ndim == 2:
                proprio = proprio.unsqueeze(0)
            if proprio.ndim != 3:
                raise ValueError(f"`sample['proprio']` must be 3D [B, T, d], got shape {tuple(proprio.shape)}")

        def _batch_mask(name: str, value, expected_ndim: int):
            if value is None:
                return None
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"`sample['{name}']` must be a torch.Tensor, got {type(value)}")
            if value.ndim == expected_ndim - 1:
                value = value.unsqueeze(0)
            if value.ndim != expected_ndim:
                raise ValueError(
                    f"`sample['{name}']` must have {expected_ndim} dims after batching, got {tuple(value.shape)}"
                )
            return value

        action_is_pad = _batch_mask("action_is_pad", action_is_pad, 2)
        action_dim_is_pad = _batch_mask("action_dim_is_pad", action_dim_is_pad, 2)
        image_is_pad = _batch_mask("image_is_pad", image_is_pad, 2)
        proprio_is_pad = _batch_mask("proprio_is_pad", proprio_is_pad, 2)
        proprio_dim_is_pad = _batch_mask("proprio_dim_is_pad", proprio_dim_is_pad, 2)

        if context is not None or context_mask is not None:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must both exist in eval sample.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
        if text_hidden_states is not None or text_attention_mask is not None:
            if text_hidden_states is None or text_attention_mask is None:
                raise ValueError("`text_hidden_states` and `text_attention_mask` must both exist in eval sample.")
            if text_hidden_states.ndim == 2:
                text_hidden_states = text_hidden_states.unsqueeze(0)
            if text_attention_mask.ndim == 1:
                text_attention_mask = text_attention_mask.unsqueeze(0)
            if text_hidden_states.ndim != 3 or text_attention_mask.ndim != 2:
                raise ValueError(
                    "`text_hidden_states/text_attention_mask` must be [B,L,D]/[B,L], "
                    f"got {tuple(text_hidden_states.shape)} and {tuple(text_attention_mask.shape)}"
                )

        batched_sample = {
            "video": video,
            "prompt": prompt,
            "instruction": prompt,
            "action": action,
            "proprio": proprio,
            "action_is_pad": action_is_pad,
            "action_dim_is_pad": action_dim_is_pad,
            "image_is_pad": image_is_pad,
            "proprio_is_pad": proprio_is_pad,
            "proprio_dim_is_pad": proprio_dim_is_pad,
            "context": context,
            "context_mask": context_mask,
            "text_hidden_states": text_hidden_states,
            "text_attention_mask": text_attention_mask,
            "action_horizon": action_horizon,
            "dataset_name": dataset_name,
            "embodiment": [embodiment] if isinstance(embodiment, str) else embodiment,
        }


        if "gt_displacement_sample_index" in sample:
            gt_index = torch.as_tensor(sample["gt_displacement_sample_index"])
            if gt_index.ndim == 0:
                gt_index = gt_index.unsqueeze(0)
            if gt_index.ndim != 1 or gt_index.shape[0] != video.shape[0]:
                raise ValueError("GT sample indices must match the evaluation batch [B]")
            batched_sample["gt_displacement_sample_index"] = gt_index


        target_field_ndims = {
            "mask_video": 4,
            "mask_valid": 1,
            "mask_confidence": 1,
            "target_masks": 5,
            "target_mask_valid": 2,
            "target_mask_confidence": 2,
            "camera_intrinsics_cv": 4,
            "world_to_camera_cv": 4,
            "view_valid": 2,
            "camera_image_size": 3,
            "pseudo_depth": 4,
            "pseudo_depth_valid": 2,
        }
        for name, unbatched_ndim in target_field_ndims.items():
            value = sample.get(name)
            if value is None:
                continue
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"`sample['{name}']` must be a torch.Tensor, got {type(value)}"
                )
            if value.ndim == unbatched_ndim:
                value = value.unsqueeze(0)
            elif value.ndim != unbatched_ndim + 1:
                raise ValueError(
                    f"`sample['{name}']` must have {unbatched_ndim} unbatched or "
                    f"{unbatched_ndim + 1} batched dims, got {tuple(value.shape)}"
                )
            batched_sample[name] = value


        agent_position_world = sample.get("agent_position_world")
        if agent_position_world is not None:
            if not isinstance(agent_position_world, torch.Tensor):
                raise TypeError(
                    "`sample['agent_position_world']` must be a torch.Tensor, "
                    f"got {type(agent_position_world)}"
                )
            if (
                agent_position_world.ndim == 1
                and agent_position_world.shape[0] == 3
            ) or (
                agent_position_world.ndim == 2
                and agent_position_world.shape[-1] == 3
            ):
                agent_position_world = agent_position_world.unsqueeze(0)
            elif not (
                agent_position_world.ndim == 3
                and agent_position_world.shape[0] == 1
                and agent_position_world.shape[-1] == 3
            ):
                raise ValueError(
                    "`sample['agent_position_world']` must be unbatched [3] "
                    "or [A,3] (or already batched [1,A,3]), got "
                    f"{tuple(agent_position_world.shape)}"
                )
            batched_sample["agent_position_world"] = agent_position_world

        agent_position_valid = sample.get("agent_position_valid")
        if agent_position_valid is not None:
            if not isinstance(agent_position_valid, torch.Tensor):
                raise TypeError(
                    "`sample['agent_position_valid']` must be a torch.Tensor, "
                    f"got {type(agent_position_valid)}"
                )
            if agent_position_valid.ndim in (0, 1):
                agent_position_valid = agent_position_valid.reshape(1, -1)
            elif not (
                agent_position_valid.ndim == 2
                and agent_position_valid.shape[0] == 1
            ):
                raise ValueError(
                    "`sample['agent_position_valid']` must be unbatched scalar "
                    "or [A] (or already batched [1,A]), got "
                    f"{tuple(agent_position_valid.shape)}"
                )
            batched_sample["agent_position_valid"] = agent_position_valid
        return batched_sample

    @staticmethod
    def _single_eval_dataset_name(sample):
        dataset_name = sample.get("dataset_name", None)
        if dataset_name is None:
            return None
        if isinstance(dataset_name, str):
            return dataset_name
        if isinstance(dataset_name, (list, tuple)):
            if len(dataset_name) == 0:
                return None
            return str(dataset_name[0])
        return str(dataset_name)

    def _get_eval_processor(self, sample):
        if hasattr(self.val_dataset, "lerobot_dataset"):
            return self.val_dataset.lerobot_dataset.processor
        processor_by_dataset = getattr(self.val_dataset, "processor_by_dataset", None)
        if processor_by_dataset:
            dataset_name = self._single_eval_dataset_name(sample)
            if dataset_name in processor_by_dataset:
                return processor_by_dataset[dataset_name]
        processor = getattr(self.val_dataset, "processor", None)
        if processor is not None:
            return processor
        raise AttributeError(
            "Could not find a processor on val_dataset. Expected either "
            "`val_dataset.lerobot_dataset.processor` or `val_dataset.processor`."
        )

    @torch.no_grad()
    def evaluate(self):
        if self.val_dataset is None:
            return None

        model = self.accelerator.unwrap_model(self.model)
        was_dit_training = model.dit.training
        model.eval()

        model_stack = str(getattr(model, "stack", ""))
        is_omnigen2_stack = model_stack == "omnigen2"
        is_ovis_u1_stack = model_stack == "ovis_u1"
        is_flux2_stack = model_stack == "flux2"
        is_dim_stack = model_stack == "dim"
        is_image_prediction_stack = is_omnigen2_stack or is_ovis_u1_stack or is_flux2_stack or is_dim_stack
        rng = torch.Generator(device="cpu").manual_seed(self.global_step + self.accelerator.process_index)
        eval_indices = torch.randint(
            0,
            len(self.val_dataset),
            (self.eval_num_samples,),
            generator=rng,
        ).tolist()

        local_metric_rows = []
        video_path = None
        val_video_augmentation = getattr(self.val_dataset, "video_augmentation", None)
        val_has_video_augmentation = hasattr(self.val_dataset, "video_augmentation")
        if val_has_video_augmentation:
            self.val_dataset.video_augmentation = None
        try:
            for sample_slot, eval_index in enumerate(eval_indices):
                sample = self._to_batched_eval_sample(self.val_dataset[eval_index])


                with self.accelerator.autocast():
                    val_loss, _ = model.training_loss(sample)
                    val_loss = val_loss.float().item()

                prompt = sample["prompt"][0]
                video0 = sample["video"][0] 
                action = sample["action"][0] if "action" in sample and sample["action"] is not None else None
                proprio = sample["proprio"][0, 0] if "proprio" in sample and sample["proprio"] is not None else None # from [1, T, d] to [d]
                input_image = video0[:, 0].unsqueeze(0)
                input_mask = None
                if sample.get("mask_video") is not None:
                    input_mask = sample["mask_video"][0, :, 0].unsqueeze(0)
                _, num_frames, _, _ = video0.shape


                infer_kwargs = {
                    "input_image": input_image,
                    "input_mask": input_mask,
                    "num_frames": num_frames,
                    "action": action,
                    "action_horizon": sample["action_horizon"],
                    "proprio": proprio,
                    "text_cfg_scale": 1.0,
                    "action_cfg_scale": 1.0,
                    "num_inference_steps": self.eval_num_inference_steps,
                    "seed": 42,
                    "tiled": False,
                }
                for geometry_name in (
                    "camera_intrinsics_cv",
                    "world_to_camera_cv",
                    "view_valid",
                    "camera_image_size",
                    "agent_position_world",
                    "agent_position_valid",
                ):
                    if sample.get(geometry_name) is not None:
                        infer_kwargs[geometry_name] = sample[geometry_name]
                initial_target_mask = sample.get("target_masks")
                if initial_target_mask is not None:
                    initial_target_mask = initial_target_mask[:, :, 0]
                    initial_target_valid = sample.get("target_mask_valid")
                    if initial_target_valid is not None:
                        valid = initial_target_valid[:, :, 0].to(
                            device=initial_target_mask.device,
                            dtype=initial_target_mask.dtype,
                        )
                        initial_target_mask = (
                            initial_target_mask * valid[:, :, None, None, None]
                        )
                    infer_kwargs["initial_target_mask"] = initial_target_mask
                if (is_omnigen2_stack or is_flux2_stack) and sample.get("text_hidden_states") is not None:
                    infer_kwargs["prompt"] = None
                    infer_kwargs["context"] = sample["text_hidden_states"][0]
                    infer_kwargs["context_mask"] = sample["text_attention_mask"][0]
                elif sample["context"] is not None:
                    infer_kwargs["prompt"] = None
                    infer_kwargs["context"] = sample["context"][0]
                    infer_kwargs["context_mask"] = sample["context_mask"][0]
                else:
                    infer_kwargs["prompt"] = prompt

                pred = model.infer(
                    **infer_kwargs,
                )

                pred_video = pred["video"]
                pred_action = pred.get("action", None)


                pred_video_tensor = pil_frames_to_video_tensor(pred_video)
                gt_video_tensor = ((video0.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5).contiguous()
                if is_image_prediction_stack:
                    gt_video_tensor = gt_video_tensor[:, -1:, :, :]

                assert pred_video_tensor.shape == gt_video_tensor.shape, (
                    "Eval infer prediction/GT shape mismatch: "
                    f"pred={tuple(pred_video_tensor.shape)} vs gt={tuple(gt_video_tensor.shape)}"
                )

                psnr_rollout_vs_gt = video_psnr(pred=pred_video_tensor, target=gt_video_tensor)
                ssim_rollout_vs_gt = video_ssim(pred=pred_video_tensor, target=gt_video_tensor)

                action_l1 = None
                action_l2 = None
                if action is not None and pred_action is not None:
                    if sample["proprio"] is None:
                        raise ValueError("Eval sample must contain `proprio` for action denormalization.")
                    proprio = sample["proprio"].detach().to(device="cpu", dtype=torch.float32)

                    processor = self._get_eval_processor(sample)

                    denorm_actions = {}
                    action_meta = processor.shape_meta["action"]
                    state_meta = processor.shape_meta["state"]
                    for action_name, raw_action in (("pred", pred_action), ("gt", action)):
                        if not isinstance(raw_action, torch.Tensor):
                            raise TypeError(f"{action_name} action must be a torch.Tensor, got {type(raw_action)}")
                        if raw_action.ndim == 2:
                            action_btd = raw_action.unsqueeze(0)
                        elif raw_action.ndim == 3 and raw_action.shape[0] == 1:
                            action_btd = raw_action
                        else:
                            raise ValueError(
                                f"{action_name} action must have shape [T, D] or [1, T, D], got {tuple(raw_action.shape)}"
                            )
                        action_btd = action_btd.detach().to(device="cpu", dtype=torch.float32)

                        batch = {
                            "action": action_btd,
                            "state": proprio,
                            "embodiment": sample.get("embodiment"),
                        }
                        batch = processor.action_state_merger.backward(batch)
                        batch = processor.normalizer.backward(batch)
                        merged_batch = {
                            "action": {meta["key"]: batch["action"][meta["key"]].squeeze(0) for meta in action_meta},
                            "state": {meta["key"]: batch["state"][meta["key"]].squeeze(0) for meta in state_meta},
                        }
                        merged_batch = processor.action_state_merger.forward(merged_batch)
                        denorm_action = merged_batch["action"].unsqueeze(0)
                        if denorm_action.ndim != 3 or denorm_action.shape[0] != 1:
                            raise ValueError(
                                f"Denormalized {action_name} action must have shape [1, T, D], got {tuple(denorm_action.shape)}"
                            )
                        denorm_actions[action_name] = denorm_action

                    pred_action_denorm = denorm_actions["pred"]
                    gt_action_denorm = denorm_actions["gt"]

                    if pred_action_denorm.shape != gt_action_denorm.shape:
                        raise ValueError(
                            "Predicted action/GT action shape mismatch after denormalization: "
                            f"pred={tuple(pred_action_denorm.shape)} vs gt={tuple(gt_action_denorm.shape)}"
                        )
                    action_diff = pred_action_denorm - gt_action_denorm
                    action_valid = torch.ones_like(action_diff, dtype=torch.bool)
                    action_is_pad = sample.get("action_is_pad")
                    if isinstance(action_is_pad, torch.Tensor):
                        if action_is_pad.ndim != 2 or action_is_pad.shape != action_diff.shape[:2]:
                            raise ValueError(
                                "`action_is_pad` shape mismatch for eval action metrics: "
                                f"got {tuple(action_is_pad.shape)} vs expected {tuple(action_diff.shape[:2])}"
                            )
                        action_valid &= ~action_is_pad.to(device=action_valid.device, dtype=torch.bool).unsqueeze(-1)
                    action_dim_is_pad = sample.get("action_dim_is_pad")
                    if isinstance(action_dim_is_pad, torch.Tensor):
                        if action_dim_is_pad.ndim != 2 or action_dim_is_pad.shape[0] != action_diff.shape[0] or action_dim_is_pad.shape[1] != action_diff.shape[2]:
                            raise ValueError(
                                "`action_dim_is_pad` shape mismatch for eval action metrics: "
                                f"got {tuple(action_dim_is_pad.shape)} vs expected ({action_diff.shape[0]}, {action_diff.shape[2]})"
                            )
                        action_valid &= ~action_dim_is_pad.to(device=action_valid.device, dtype=torch.bool).unsqueeze(1)
                    valid_count = action_valid.sum().clamp(min=1)
                    action_l1 = action_diff.abs().masked_select(action_valid).sum().div(valid_count).item()
                    action_l2 = action_diff.pow(2).masked_select(action_valid).sum().div(valid_count).item()


                if is_omnigen2_stack:
                    gt_final = video0[:, -1].unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
                    vae_latents = model._encode_omnigen2_image_latents(gt_final)
                    vae_image = model._decode_omnigen2_image_latents(vae_latents)[0]
                    vae_np = ((vae_image.detach().float().cpu().clamp(-1, 1) + 1.0) * 127.5).to(torch.uint8).permute(1, 2, 0).numpy()
                    vae_video_tensor = pil_frames_to_video_tensor([Image.fromarray(vae_np)])
                elif is_ovis_u1_stack:
                    gt_final = video0[:, -1].unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
                    vae_tokens, _ = model._encode_ovis_u1_image_tokens(gt_final, time_value=0.0)
                    vae_image = model._decode_ovis_u1_image_tokens(
                        vae_tokens,
                        height=int(gt_final.shape[-2]),
                        width=int(gt_final.shape[-1]),
                    )[0]
                    vae_np = ((vae_image.detach().float().cpu().clamp(-1, 1) + 1.0) * 127.5).to(torch.uint8).permute(1, 2, 0).numpy()
                    vae_video_tensor = pil_frames_to_video_tensor([Image.fromarray(vae_np)])
                elif is_flux2_stack:
                    gt_final = video0[:, -1].unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
                    vae_tokens, _ = model._encode_flux2_image_tokens(gt_final, time_value=0.0)
                    vae_image = model._decode_flux2_image_tokens(
                        vae_tokens,
                        height=int(gt_final.shape[-2]),
                        width=int(gt_final.shape[-1]),
                    )[0]
                    vae_np = ((vae_image.detach().float().cpu().clamp(-1, 1) + 1.0) * 127.5).to(torch.uint8).permute(1, 2, 0).numpy()
                    vae_video_tensor = pil_frames_to_video_tensor([Image.fromarray(vae_np)])
                elif is_dim_stack:
                    gt_final = video0[:, -1].unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
                    vae_latents = model._encode_dim_image_latents(gt_final)
                    vae_image = model._decode_dim_image_latents(vae_latents)[0]
                    vae_np = ((vae_image.detach().float().cpu().clamp(-1, 1) + 1.0) * 127.5).to(torch.uint8).permute(1, 2, 0).numpy()
                    vae_video_tensor = pil_frames_to_video_tensor([Image.fromarray(vae_np)])
                else:
                    gt_video_batch = video0.unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
                    vae_latents = model._encode_video_latents(gt_video_batch, tiled=False)
                    vae_recon_video = model._decode_latents(vae_latents, tiled=False)
                    vae_video_tensor = pil_frames_to_video_tensor(vae_recon_video)

                assert vae_video_tensor.shape == gt_video_tensor.shape, (
                    "Eval VAE reconstruction/GT shape mismatch: "
                    f"vae={tuple(vae_video_tensor.shape)} vs gt={tuple(gt_video_tensor.shape)}"
                )

                psnr_decode_vs_gt = video_psnr(pred=vae_video_tensor, target=gt_video_tensor)
                ssim_decode_vs_gt = video_ssim(pred=vae_video_tensor, target=gt_video_tensor)

                psnr_rollout_vs_decode = video_psnr(pred=pred_video_tensor, target=vae_video_tensor)
                ssim_rollout_vs_decode = video_ssim(pred=pred_video_tensor, target=vae_video_tensor)

                stitched_video_tensor = torch.cat(
                    [pred_video_tensor, vae_video_tensor, gt_video_tensor],
                    dim=2,
                ).contiguous()
                stitched_frames = []
                for t in range(stitched_video_tensor.shape[1]):
                    frame = (stitched_video_tensor[:, t].permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)
                    stitched_frames.append(Image.fromarray(frame))

                video_name = f"step_{self.global_step:06d}_rank_{self.accelerator.process_index:03d}"
                if self.eval_num_samples > 1:
                    video_name += f"_sample_{sample_slot:03d}"
                current_video_path = os.path.join(self.eval_dir, f"{video_name}.mp4")
                save_mp4(stitched_frames, current_video_path, fps=8)
                if video_path is None:
                    video_path = current_video_path

                action_valid = action_l2 is not None and action_l1 is not None
                local_metric_rows.append(
                    [
                        float(val_loss),
                        float(psnr_rollout_vs_gt),
                        float(ssim_rollout_vs_gt),
                        float(psnr_rollout_vs_decode),
                        float(ssim_rollout_vs_decode),
                        float(psnr_decode_vs_gt),
                        float(ssim_decode_vs_gt),
                        float(action_l2) if action_valid else 0.0,
                        float(action_l1) if action_valid else 0.0,
                        1.0 if action_valid else 0.0,
                    ]
                )
        finally:
            if val_has_video_augmentation:
                self.val_dataset.video_augmentation = val_video_augmentation
            if was_dit_training:
                self._set_dit_only_train_mode()

        local_metrics = torch.tensor(
            local_metric_rows,
            device=self.accelerator.device,
            dtype=torch.float32,
        )
        gathered_metrics = self.accelerator.gather_for_metrics(local_metrics)
        mean_metrics = gathered_metrics[:, :7].mean(dim=0)
        action_valid_count = gathered_metrics[:, 9].sum()
        action_l2_mean = None
        action_l1_mean = None
        if action_valid_count.item() > 0:
            action_l2_mean = (gathered_metrics[:, 7].sum() / action_valid_count).item()
            action_l1_mean = (gathered_metrics[:, 8].sum() / action_valid_count).item()

        result = {
            "val_loss": float(mean_metrics[0].item()),
            "psnr_rg": float(mean_metrics[1].item()),
            "ssim_rg": float(mean_metrics[2].item()),
            "psnr_rd": float(mean_metrics[3].item()),
            "ssim_rd": float(mean_metrics[4].item()),
            "psnr_dg": float(mean_metrics[5].item()),
            "ssim_dg": float(mean_metrics[6].item()),
            "video_path": video_path,
            "num_samples": int(gathered_metrics.shape[0]),
        }
        if action_l2_mean is not None:
            result["action_l2"] = float(action_l2_mean)
        if action_l1_mean is not None:
            result["action_l1"] = float(action_l1_mean)
        return result

    def _save_weights_checkpoint(self, step_tag: str):
        model = self.accelerator.unwrap_model(self.model)
        ckpt_path = os.path.join(self.weights_dir, f"{step_tag}.pt")
        model.save_checkpoint(ckpt_path, optimizer=None, step=self.global_step)
        return ckpt_path

    def _scheduler_last_epoch(self) -> int:
        """Read the underlying scheduler step through Accelerate's wrapper."""

        scheduler = getattr(self.scheduler, "scheduler", self.scheduler)
        return int(getattr(scheduler, "last_epoch", -1))

    def _save_trainer_state(
        self,
        state_path: str,
        *,
        step_tag: str,
        checkpoint_kind: str,
    ):
        state_file = os.path.join(state_path, "trainer_state.json")
        payload = {
            "global_step": int(self.global_step),
            "epoch": int(self.epoch),
            "batch_in_epoch": int(self.batch_in_epoch),
            "step_tag": str(step_tag),
            "checkpoint_kind": str(checkpoint_kind),
            "scheduler_horizon": int(self.max_steps),
            "scheduler_last_epoch": self._scheduler_last_epoch(),
            "optimizer_group_lrs": [
                float(group["lr"]) for group in self.optimizer.param_groups
            ],
            "world_size": int(self.accelerator.num_processes),
            "batch_size_per_rank": int(self.batch_size),
            "gradient_accumulation_steps": int(
                self.gradient_accumulation_steps
            ),
            "seed": int(self.seed),
            "train_dataset_size": int(len(self.train_dataset)),
            "geoeffect_exposure": {
                "nominal": float(
                    getattr(self, "geoeffect_nominal_exposure", 0.0)
                ),
                "lr_weighted_head": float(
                    getattr(
                        self,
                        "geoeffect_lr_weighted_head_exposure",
                        0.0,
                    )
                ),
                "lr_weighted_backbone": float(
                    getattr(
                        self,
                        "geoeffect_lr_weighted_backbone_exposure",
                        0.0,
                    )
                ),
            },
        }
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=True, indent=2)

    def _prune_old_state_checkpoints(self, keep_step_tag: str):
        if not self.keep_latest_state_only:
            return
        state_root = Path(self.state_dir)
        if not state_root.exists():
            return
        for path in state_root.iterdir():
            if not path.is_dir() or path.name == keep_step_tag:
                continue
            if not re.match(r"step[_-]\d+$", path.name):
                continue
            shutil.rmtree(path)
            logger.info("Removed old training state checkpoint: %s", path)

    def save_checkpoint(
        self,
        *,
        step_tag: str | None = None,
        checkpoint_kind: str = "standard",
    ):
        if step_tag is None:
            step_tag = f"step_{self.global_step:06d}"
        if not re.fullmatch(r"[A-Za-z0-9_-]+", str(step_tag)):
            raise ValueError(
                "Checkpoint step_tag may contain only letters, digits, '_' and '-'."
            )
        if str(checkpoint_kind) not in {
            "standard",
            "geoeffect_v3_shared_prefix",
            "geoeffect_v3_1_heads_prefix",
        }:
            raise ValueError(f"Unsupported checkpoint_kind={checkpoint_kind!r}.")

        self.accelerator.wait_for_everyone()
        ckpt_path = None
        if self.accelerator.is_main_process:
            ckpt_path = self._save_weights_checkpoint(step_tag=step_tag)
        self.accelerator.wait_for_everyone()

        state_path = None
        if self.save_training_state:
            state_path = os.path.join(self.state_dir, step_tag)
            ensure_dir(state_path)
            self.accelerator.save_state(output_dir=state_path)
            if self.accelerator.is_main_process:
                self._save_trainer_state(
                    state_path,
                    step_tag=step_tag,
                    checkpoint_kind=checkpoint_kind,
                )
                self._prune_old_state_checkpoints(keep_step_tag=step_tag)


                for path in Path(self.weights_dir).iterdir():
                    match = re.fullmatch(r"step_(\d{6})\.pt", path.name)
                    if (match and path.stem != step_tag
                            and int(match.group(1)) % 5000 != 0):
                        path.unlink()
                        logger.info("Pruned this GT run's intermediate weights: %s", path)
            self.accelerator.wait_for_everyone()
        elif self.accelerator.is_main_process:
            logger.info(
                "Skipped resumable optimizer/scheduler state for %s "
                "(save_training_state=false).",
                step_tag,
            )

        return {"weights_path": ckpt_path, "state_path": state_path}

    def load_training_state(self, state_dir: str):
        self.accelerator.load_state(input_dir=state_dir)
        state_file = Path(state_dir) / "trainer_state.json"
        if state_file.exists():
            with open(state_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
            if payload.get("checkpoint_kind") in {
                "geoeffect_v3_shared_prefix",
                "geoeffect_v3_1_heads_prefix",
            }:
                saved_horizon = int(payload["scheduler_horizon"])
                if saved_horizon != int(self.max_steps):
                    raise ValueError(
                        "A GeoEffect V3/V3.1 shared-prefix branch must preserve the "
                        "original scheduler horizon: "
                        f"saved={saved_horizon}, current={self.max_steps}."
                    )
                branch_contract = {
                    "world_size": int(self.accelerator.num_processes),
                    "batch_size_per_rank": int(self.batch_size),
                    "gradient_accumulation_steps": int(
                        self.gradient_accumulation_steps
                    ),
                    "seed": int(self.seed),
                    "train_dataset_size": int(len(self.train_dataset)),
                }
                mismatched = {
                    name: (payload.get(name), current)
                    for name, current in branch_contract.items()
                    if int(payload.get(name, current)) != current
                }
                if mismatched:
                    raise ValueError(
                        "A GeoEffect V3/V3.1 shared-prefix branch must preserve "
                        "world size, batch/sampling protocol, seed, and "
                        f"dataset: mismatched={mismatched}."
                    )
                saved_scheduler_epoch = int(payload["scheduler_last_epoch"])
                current_scheduler_epoch = self._scheduler_last_epoch()
                if current_scheduler_epoch != saved_scheduler_epoch:
                    raise RuntimeError(
                        "Scheduler state did not resume at the shared-prefix "
                        f"boundary: saved={saved_scheduler_epoch}, "
                        f"loaded={current_scheduler_epoch}."
                    )
                saved_lrs = [
                    float(value)
                    for value in payload.get("optimizer_group_lrs", [])
                ]
                loaded_lrs = [
                    float(group["lr"])
                    for group in self.optimizer.param_groups
                ]
                if len(saved_lrs) != len(loaded_lrs) or any(
                    not np.isclose(saved, loaded, rtol=0.0, atol=1.0e-12)
                    for saved, loaded in zip(saved_lrs, loaded_lrs)
                ):
                    raise RuntimeError(
                        "Optimizer learning-rate state did not resume exactly "
                        "from the GeoEffect V3/V3.1 shared prefix."
                    )
            self.global_step = int(payload["global_step"])
            exposure = payload.get("geoeffect_exposure", {})
            if not isinstance(exposure, dict):
                raise ValueError("geoeffect_exposure must be a mapping.")
            self.geoeffect_nominal_exposure = float(
                exposure.get("nominal", 0.0)
            )
            self.geoeffect_lr_weighted_head_exposure = float(
                exposure.get("lr_weighted_head", 0.0)
            )
            self.geoeffect_lr_weighted_backbone_exposure = float(
                exposure.get("lr_weighted_backbone", 0.0)
            )

            if "epoch" in payload and "batch_in_epoch" in payload:
                self.epoch = int(payload["epoch"])
                self.batch_in_epoch = int(payload["batch_in_epoch"])
                self.train_sampler.set_epoch_offset(self.epoch)
                self.train_sampler.set_resume_batch_offset(self.batch_in_epoch)
                logger.info(
                    "Restored dataloader progress: epoch=%d batch_in_epoch=%d sample_offset=%d",
                    self.epoch,
                    self.batch_in_epoch,
                    self.batch_in_epoch * self.batch_size * self.accelerator.num_processes,
                )
            else:
                self.epoch = 0
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                logger.warning(
                    "State file does not contain `epoch`/`batch_in_epoch`; "
                    "optimizer/scheduler were restored, but dataloader progress resume is skipped."
                )
            self.accelerator.wait_for_everyone()
            return

        match = re.search(r"step[_-](\d+)$", str(state_dir).rstrip("/"))
        if match:
            self.global_step = int(match.group(1))
        else:
            self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0
        self.train_sampler.clear_resume_batch_offset()
        self.accelerator.wait_for_everyone()
        logger.info("Loaded accelerate training state from %s at step=%d", state_dir, self.global_step)
        logger.warning(
            "State file `%s` is missing; dataloader progress resume is skipped.",
            state_file,
        )

    def train(self):
        self._set_dit_only_train_mode()

        unwrapped_model = self.accelerator.unwrap_model(self.model)
        debug_forward_only = os.environ.get(
            "IMAGEWAM_DEBUG_FORWARD_ONLY", ""
        ).strip().lower() in {"1", "true", "yes", "on"}
        debug_forward_steps = max(
            int(os.environ.get("IMAGEWAM_DEBUG_FORWARD_STEPS", "1")), 1
        )
        debug_forward_completed = 0
        debug_backward_only = os.environ.get(
            "IMAGEWAM_DEBUG_BACKWARD_ONLY", ""
        ).strip().lower() in {"1", "true", "yes", "on"}
        debug_repeat_first_batch = os.environ.get(
            "IMAGEWAM_DEBUG_REPEAT_FIRST_BATCH", ""
        ).strip().lower() in {"1", "true", "yes", "on"}
        debug_fixed_dataset_index_raw = os.environ.get(
            "IMAGEWAM_DEBUG_FIXED_DATASET_INDEX", ""
        ).strip()
        debug_fixed_dataset_index = (
            None
            if not debug_fixed_dataset_index_raw
            else int(debug_fixed_dataset_index_raw)
        )
        if debug_fixed_dataset_index is not None:
            if not debug_repeat_first_batch:
                raise ValueError(
                    "IMAGEWAM_DEBUG_FIXED_DATASET_INDEX requires "
                    "IMAGEWAM_DEBUG_REPEAT_FIRST_BATCH."
                )
            if self.accelerator.num_processes != 1:
                raise ValueError(
                    "IMAGEWAM_DEBUG_FIXED_DATASET_INDEX is a single-process "
                    "diagnostic only."
                )
            if not 0 <= debug_fixed_dataset_index < len(self.train_dataset):
                raise IndexError(
                    "IMAGEWAM_DEBUG_FIXED_DATASET_INDEX is outside the training "
                    f"dataset: {debug_fixed_dataset_index} vs {len(self.train_dataset)}."
                )
        debug_fixed_rng_seed_raw = os.environ.get(
            "IMAGEWAM_DEBUG_FIXED_RNG_SEED", ""
        ).strip()
        debug_fixed_rng_seed = (
            None
            if not debug_fixed_rng_seed_raw
            else int(debug_fixed_rng_seed_raw)
        )
        debug_fixed_rng_keep_target_step = os.environ.get(
            "IMAGEWAM_DEBUG_FIXED_RNG_KEEP_TARGET_STEP", ""
        ).strip().lower() in {"1", "true", "yes", "on"}
        if debug_fixed_rng_keep_target_step and debug_fixed_rng_seed is None:
            raise ValueError(
                "IMAGEWAM_DEBUG_FIXED_RNG_KEEP_TARGET_STEP requires "
                "IMAGEWAM_DEBUG_FIXED_RNG_SEED."
            )
        debug_skip_final_checkpoint = os.environ.get(
            "IMAGEWAM_DEBUG_SKIP_FINAL_CHECKPOINT", ""
        ).strip().lower() in {"1", "true", "yes", "on"}
        if (
            debug_repeat_first_batch
            or debug_fixed_rng_seed is not None
            or debug_fixed_dataset_index is not None
        ):
            logger.warning(
                "Diagnostic overfit mode: repeat_first_batch=%s "
                "fixed_dataset_index=%s fixed_rng_seed=%s keep_target_step=%s "
                "skip_final_checkpoint=%s. This mode must "
                "not be used for a formal training run.",
                debug_repeat_first_batch,
                debug_fixed_dataset_index,
                debug_fixed_rng_seed,
                debug_fixed_rng_keep_target_step,
                debug_skip_final_checkpoint,
            )
        debug_autograd_anomaly = os.environ.get(
            "IMAGEWAM_DEBUG_AUTOGRAD_ANOMALY", ""
        ).strip().lower() in {"1", "true", "yes", "on"}
        if debug_autograd_anomaly:


            torch.autograd.set_detect_anomaly(True)
            logger.warning(
                "Autograd anomaly detection is enabled for this diagnostic run."
            )
        debug_direct_deepspeed_backward = (
            debug_backward_only
            and hasattr(self.model, "set_gradient_accumulation_boundary")
            and hasattr(self.model, "backward")
        )

        def _backward(value):
            if debug_direct_deepspeed_backward:


                self.model.set_gradient_accumulation_boundary(False)
                self.model.backward(value)
            else:
                self.accelerator.backward(value)

        def _audit_backward_only(value):
            nonfinite_gradients = []
            grad_tensor_count = 0
            grad_element_count = 0
            grad_norm_sq = torch.zeros(
                (), device=value.device, dtype=torch.float32
            )
            optimizer_parameter_groups = {
                id(parameter): str(group.get("name", f"group_{group_index}"))
                for group_index, group in enumerate(self.optimizer.param_groups)
                for parameter in group["params"]
            }

            def _parameter_group_name(parameter_name, parameter):


                direct = optimizer_parameter_groups.get(id(parameter))
                if direct is not None:
                    return direct
                if parameter_name.startswith(
                    (
                        "target_action_residual_expert.",
                        "target_action_xyz_adapter.",
                    )
                ):
                    return "target_action"
                if parameter_name.startswith(
                    (
                        "target_geometry_module.",
                        "target_kv_adapter.",
                        "joint_target3d_stream.",
                    )
                ):
                    return "target"
                if parameter_name.startswith(("action_expert.", "mot.mixtures.action.")):
                    return "action"
                if parameter_name.startswith(("video_expert.", "mot.mixtures.video.")):
                    return "video"
                if parameter_name.startswith("proprio_encoder."):
                    return "proprio"
                if parameter_name.startswith("cross_view_fusion_module."):
                    return "cross_view_fusion"
                return "other"
            group_norm_sq: dict[str, torch.Tensor] = {}
            group_grad_tensor_count: dict[str, int] = {}
            group_missing_grad_count: dict[str, int] = {}
            group_zero_grad_count: dict[str, int] = {}
            missing_gradient_names: list[str] = []
            zero_gradient_names: list[str] = []
            parameter_grad_norms: list[tuple[float, str]] = []
            refinement_norm_sq = torch.zeros(
                (), device=value.device, dtype=torch.float32
            )
            refinement_grad_tensor_count = 0
            refinement_missing_grad_count = 0
            refinement_zero_grad_count = 0
            for name, parameter in unwrapped_model.named_parameters():
                if not parameter.requires_grad:
                    continue
                is_refinement_parameter = name.startswith(
                    "target_geometry_module.layers."
                )
                group_name = _parameter_group_name(name, parameter)
                gradient = parameter.grad
                if gradient is None:
                    group_missing_grad_count[group_name] = (
                        group_missing_grad_count.get(group_name, 0) + 1
                    )
                    if is_refinement_parameter:
                        refinement_missing_grad_count += 1
                    missing_gradient_names.append(name)
                    continue
                if not gradient.is_floating_point():
                    continue
                grad_tensor_count += 1
                grad_element_count += gradient.numel()
                gradient_float = gradient.detach().float()
                finite = torch.isfinite(gradient_float)
                if not bool(finite.all().item()):
                    nonfinite_gradients.append(
                        f"{name}:nonfinite="
                        f"{int((~finite).sum().item())}/{gradient.numel()}"
                    )
                    if len(nonfinite_gradients) >= 32:
                        break
                else:
                    parameter_norm_sq = gradient_float.square().sum()
                    grad_norm_sq = grad_norm_sq + parameter_norm_sq
                    group_norm_sq[group_name] = (
                        group_norm_sq.get(
                            group_name,
                            torch.zeros(
                                (), device=value.device, dtype=torch.float32
                            ),
                        )
                        + parameter_norm_sq
                    )
                    group_grad_tensor_count[group_name] = (
                        group_grad_tensor_count.get(group_name, 0) + 1
                    )
                    parameter_grad_norms.append(
                        (float(parameter_norm_sq.sqrt().item()), name)
                    )
                    if is_refinement_parameter:
                        refinement_norm_sq = (
                            refinement_norm_sq + parameter_norm_sq
                        )
                        refinement_grad_tensor_count += 1
                    if float(parameter_norm_sq.item()) == 0.0:
                        group_zero_grad_count[group_name] = (
                            group_zero_grad_count.get(group_name, 0) + 1
                        )
                        if is_refinement_parameter:
                            refinement_zero_grad_count += 1
                        zero_gradient_names.append(name)
            if nonfinite_gradients:
                raise FloatingPointError(
                    "Backward-only diagnostic found non-finite gradients "
                    f"(step={self.global_step}, rank="
                    f"{self.accelerator.process_index}, parameters="
                    f"{nonfinite_gradients})."
                )
            grad_norm = grad_norm_sq.sqrt()
            if not bool(torch.isfinite(grad_norm).all().item()):
                raise FloatingPointError(
                    "Backward-only diagnostic produced a non-finite aggregate "
                    f"gradient norm at step={self.global_step}, rank="
                    f"{self.accelerator.process_index}."
                )
            logger.info(
                "Backward-only diagnostic passed: step=%d rank=%d loss=%.6f "
                "grad_norm=%.6f grad_tensors=%d grad_elements=%d; "
                "group_grad_norms=%s group_grad_tensors=%s "
                "group_missing_grads=%s group_zero_grads=%s "
                "refinement_grad_norm=%.6f refinement_grad_tensors=%d "
                "refinement_missing_grads=%d refinement_zero_grads=%d "
                "missing_gradient_names=%s zero_gradient_names=%s "
                "largest_parameter_grad_norms=%s; DeepSpeed optimizer.step "
                "skipped.",
                self.global_step,
                self.accelerator.process_index,
                float(value.detach().float().item()),
                float(grad_norm.item()),
                grad_tensor_count,
                grad_element_count,
                json.dumps(
                    {
                        name: float(squared_norm.sqrt().item())
                        for name, squared_norm in sorted(group_norm_sq.items())
                    },
                    sort_keys=True,
                ),
                json.dumps(group_grad_tensor_count, sort_keys=True),
                json.dumps(group_missing_grad_count, sort_keys=True),
                json.dumps(group_zero_grad_count, sort_keys=True),
                float(refinement_norm_sq.sqrt().item()),
                refinement_grad_tensor_count,
                refinement_missing_grad_count,
                refinement_zero_grad_count,
                json.dumps(missing_gradient_names[:64], sort_keys=True),
                json.dumps(zero_gradient_names[:64], sort_keys=True),
                json.dumps(
                    [
                        {"name": name, "norm": norm}
                        for norm, name in sorted(
                            parameter_grad_norms, reverse=True
                        )[:12]
                    ],
                    sort_keys=True,
                ),
            )
            self.model.zero_grad()
            self.accelerator.wait_for_everyone()

        if self.max_steps is None:
            raise ValueError("`max_steps` must be set before entering the while-step training loop.")

        logger.info(
            "Starting training with max_steps=%d stop_after_steps=%s.",
            self.max_steps,
            self.stop_after_steps,
        )
        data_iter = iter(self.train_loader)
        debug_cached_sample = None
        self.run_start_step = self.global_step
        self.run_start_time = time.perf_counter()

        while self.global_step < self.run_stop_step:
            timer_active = (
                self.rank_timer_every > 0
                and (self.global_step + 1) % self.rank_timer_every == 0
            )
            step_timings = {}
            self._rank_timer_sync(timer_active)
            step_start = time.perf_counter()
            data_start = step_start
            if debug_repeat_first_batch and debug_cached_sample is not None:
                sample = debug_cached_sample
            elif debug_fixed_dataset_index is not None:
                collate_fn = self.train_loader.collate_fn
                if collate_fn is None:
                    raise RuntimeError(
                        "Fixed-index diagnostic requires a DataLoader collate_fn."
                    )
                sample = collate_fn(
                    [self.train_dataset[debug_fixed_dataset_index]]
                )
                sample = send_to_device(sample, self.accelerator.device)
                debug_cached_sample = sample
            else:
                try:
                    sample = next(data_iter)
                    self.batch_in_epoch += 1
                except StopIteration:
                    self.epoch += 1
                    self.batch_in_epoch = 0
                    self.train_sampler.clear_resume_batch_offset()
                    data_iter = iter(self.train_loader)
                    continue
                if debug_repeat_first_batch:
                    debug_cached_sample = sample
            step_timings["data"] = time.perf_counter() - data_start

            set_training_step = getattr(
                unwrapped_model, "set_training_step", None
            )
            set_training_total_steps = getattr(
                unwrapped_model, "set_training_total_steps", None
            )
            if callable(set_training_total_steps):
                set_training_total_steps(self.max_steps)
            if callable(set_training_step):
                if (
                    debug_fixed_rng_seed is None
                    or debug_fixed_rng_keep_target_step
                ):
                    set_training_step(self.global_step)
                else:
                    set_training_step(0, microstep_override=0)
            set_training_learning_rates = getattr(
                unwrapped_model, "set_training_learning_rates", None
            )
            if callable(set_training_learning_rates):
                global_lr, effect_lr = (
                    self._current_training_learning_rates()
                )
                set_training_learning_rates(
                    global_lr,
                    geometric_effect_lr=effect_lr,
                )
            if debug_fixed_rng_seed is not None:
                torch.manual_seed(debug_fixed_rng_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(debug_fixed_rng_seed)


            if debug_forward_only:
                train_model = (
                    self.model
                    if hasattr(self.model, "training_loss")
                    else self.accelerator.unwrap_model(self.model)
                )
                keep_debug_graph = os.environ.get(
                    "IMAGEWAM_DEBUG_FORWARD_WITH_GRAD", ""
                ).strip().lower() in {"1", "true", "yes", "on"}
                grad_context = nullcontext() if keep_debug_graph else torch.no_grad()
                with grad_context, self.accelerator.autocast():
                    debug_loss, debug_metrics = train_model.training_loss(sample)
                if not bool(torch.isfinite(debug_loss.detach()).all().item()):
                    raise FloatingPointError(
                        "IMAGEWAM_DEBUG_FORWARD_ONLY produced a non-finite loss."
                    )
                logger.info(
                    "Forward-only diagnostic %d/%d passed: loss=%.6f metrics=%s",
                    debug_forward_completed + 1,
                    debug_forward_steps,
                    float(debug_loss.detach().float().item()),
                    json.dumps(
                        {
                            key: float(debug_metrics[key])
                            for key in (
                                "loss_video",
                                "loss_action",
                                "loss_target/joint_flow",
                                "loss_target/joint_causal_state",
                                "loss_target/joint_future_mask_projection",
                                "loss_target/semantic_reliability_calibration",
                                "target/joint_future_mask_distance",
                                "target/joint_future_mask_support",
                                "target/joint_future_frustum_fraction",
                                "target/joint_future_reference_error_m",
                                "target/semantic_reliability_score_mean",
                            )
                            if key in debug_metrics
                        },
                        sort_keys=True,
                    ),
                )
                debug_forward_completed += 1
                if debug_forward_completed >= debug_forward_steps:
                    return


                del debug_loss, debug_metrics, sample
                continue

            with self.accelerator.accumulate(self.model):
                train_model = self.model if hasattr(self.model, "training_loss") else self.accelerator.unwrap_model(self.model)

                iter_training_losses = getattr(train_model, "iter_training_losses", None)
                loss = None
                loss_dict = {}
                forward_elapsed = 0.0
                backward_elapsed = 0.0

                if callable(iter_training_losses):
                    objective_iter = iter(iter_training_losses(sample))
                    objective_count = 0
                    while True:
                        objective_forward_start = time.perf_counter()
                        try:
                            with self.accelerator.autocast():
                                objective_loss, objective_loss_dict = next(objective_iter)
                        except StopIteration:
                            break
                        forward_elapsed += time.perf_counter() - objective_forward_start
                        objective_count += 1
                        if not bool(
                            torch.isfinite(objective_loss.detach()).all().item()
                        ):
                            raise FloatingPointError(
                                "Training objective produced a non-finite loss "
                                f"before backward (objective={objective_count}, "
                                f"step={self.global_step}, rank="
                                f"{self.accelerator.process_index})."
                            )
                        loss = (
                            objective_loss.detach().float()
                            if loss is None
                            else loss + objective_loss.detach().float()
                        )
                        for key, value in objective_loss_dict.items():
                            loss_dict[key] = float(value)

                        objective_backward_start = time.perf_counter()
                        _backward(objective_loss)
                        backward_elapsed += time.perf_counter() - objective_backward_start

                    if objective_count <= 0:
                        raise RuntimeError("`iter_training_losses` yielded no training losses.")
                else:
                    forward_start = time.perf_counter()
                    with self.accelerator.autocast():
                        loss, loss_dict = train_model.training_loss(sample)
                    forward_elapsed = time.perf_counter() - forward_start

                    if not bool(torch.isfinite(loss.detach()).all().item()):
                        nonfinite_metrics = sorted(
                            key
                            for key, value in loss_dict.items()
                            if not np.isfinite(float(value))
                        )
                        raise FloatingPointError(
                            "Training forward produced a non-finite loss before "
                            f"backward (step={self.global_step}, rank="
                            f"{self.accelerator.process_index}, nonfinite_metrics="
                            f"{nonfinite_metrics})."
                        )

                    backward_start = time.perf_counter()
                    _backward(loss)
                    backward_elapsed = time.perf_counter() - backward_start

                if debug_backward_only:
                    _audit_backward_only(loss)
                    return

                if self.accelerator.optimizer_step_was_skipped:
                    raise FloatingPointError(
                        "DeepSpeed detected non-finite bf16 gradients and "
                        "skipped optimizer.step before parameters were updated "
                        f"(step={self.global_step}, rank="
                        f"{self.accelerator.process_index})."
                    )

                self._rank_timer_sync(timer_active)
                step_timings["forward"] = forward_elapsed
                self._maybe_log_omnigen2_forward_profile(loss.device)
                step_timings["backward"] = backward_elapsed

                if self.accelerator.sync_gradients:
                    optimizer_start = time.perf_counter()


                    capture_group_grad_norms = (
                        self.log_every > 0
                        and (self.global_step + 1) % self.log_every == 0
                        and self._can_capture_optimizer_group_grad_norms()
                        and (
                            getattr(
                                unwrapped_model,
                                "target_action_residual_expert",
                                None,
                            )
                            is not None
                            or getattr(
                                unwrapped_model,
                                "target_action_xyz_adapter",
                                None,
                            )
                            is not None
                        )
                    )
                    local_group_grad_norms: dict[str, torch.Tensor] = {}
                    if capture_group_grad_norms:
                        for group_index, group in enumerate(
                            self.optimizer.param_groups
                        ):
                            group_name = str(
                                group.get("name", f"group_{group_index}")
                            )
                            squared_norm = torch.zeros(
                                (), device=loss.device, dtype=torch.float32
                            )
                            for parameter in group["params"]:
                                gradient = parameter.grad
                                if gradient is None:
                                    continue
                                squared_norm = squared_norm + (
                                    gradient.detach().float().square().sum()
                                )
                            local_group_grad_norms[group_name] = squared_norm.sqrt()
                    grad_norm = self.accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    grad_norm_tensor = (
                        grad_norm.detach().float()
                        if torch.is_tensor(grad_norm)
                        else torch.tensor(
                            float(grad_norm),
                            device=loss.device,
                            dtype=torch.float32,
                        )
                    )
                    if not bool(torch.isfinite(grad_norm_tensor).all().item()):
                        nonfinite_gradients = []
                        for name, parameter in unwrapped_model.named_parameters():
                            gradient = parameter.grad
                            if gradient is None or not gradient.is_floating_point():
                                continue
                            finite = torch.isfinite(gradient.detach().float())
                            if bool(finite.all().item()):
                                continue
                            nonfinite_gradients.append(
                                f"{name}:nonfinite="
                                f"{int((~finite).sum().item())}/{gradient.numel()}"
                            )
                            if len(nonfinite_gradients) >= 32:
                                break
                        raise FloatingPointError(
                            "Gradient norm became non-finite before optimizer.step "
                            f"(step={self.global_step}, rank="
                            f"{self.accelerator.process_index}, grad_norm="
                            f"{float(grad_norm_tensor.item())}, parameters="
                            f"{nonfinite_gradients})."
                        )
                    self.optimizer.step()
                    if not self.accelerator.optimizer_step_was_skipped:
                        self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self._rank_timer_sync(timer_active)
                    step_timings["optimizer"] = time.perf_counter() - optimizer_start

                    self._update_geoeffect_exposure(loss_dict)
                    self.global_step += 1
                    ckpt_info = None
                    if (
                        self.shared_prefix_checkpoint_spec is not None
                        and self.global_step
                        == int(self.shared_prefix_checkpoint_spec.step)
                    ):
                        ckpt_info = self.save_checkpoint(
                            step_tag=str(
                                self.shared_prefix_checkpoint_spec.tag
                            ),
                            checkpoint_kind=str(
                                self.shared_prefix_checkpoint_spec.kind
                            ),
                        )
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[shared-prefix] step=%d tag=%s weights=%s "
                                "state=%s scheduler_horizon=%d",
                                self.global_step,
                                self.shared_prefix_checkpoint_spec.tag,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                                self.max_steps,
                            )
                    metrics_start = time.perf_counter()
                    global_loss = float(
                        self.accelerator.gather(loss.detach().float().reshape(1)).mean().item()
                    )
                    global_loss_metrics = {}
                    metric_keys = self._validate_loss_metric_schema(
                        loss_dict, loss.device
                    )
                    for key in metric_keys:
                        value = loss_dict[key]
                        metric_tensor = torch.tensor(float(value), device=loss.device, dtype=torch.float32).reshape(1)
                        global_loss_metrics[key] = float(
                            self.accelerator.gather(metric_tensor).mean().item()
                        )
                    global_grad_norm = float(self.accelerator.gather(grad_norm_tensor).mean().item())
                    global_group_grad_norms = {
                        name: float(
                            self.accelerator.gather(value.reshape(1)).mean().item()
                        )
                        for name, value in local_group_grad_norms.items()
                    }
                    grad_clip_active = bool(
                        self.max_grad_norm > 0.0
                        and global_grad_norm > self.max_grad_norm
                    )
                    grad_clip_scale = (
                        min(
                            1.0,
                            self.max_grad_norm / max(global_grad_norm, 1e-12),
                        )
                        if self.max_grad_norm > 0.0
                        else 1.0
                    )
                    if (
                        self.log_window_aggregation_enabled
                        and self.log_every > 0
                    ):
                        self._training_log_window.update(
                            loss=global_loss,
                            metrics=global_loss_metrics,
                            grad_clip_active=grad_clip_active,
                        )
                    self._rank_timer_sync(timer_active)
                    step_timings["metrics"] = time.perf_counter() - metrics_start
                    step_timings["total"] = time.perf_counter() - step_start

                    current_lr = float(self.optimizer.param_groups[0]["lr"])
                    group_learning_rates = {
                        str(group.get("name", f"group_{index}")): float(group["lr"])
                        for index, group in enumerate(self.optimizer.param_groups)
                    }

                    should_log = self.log_every > 0 and (
                        self.global_step % self.log_every == 0
                        or self.global_step >= self.run_stop_step
                    )
                    should_log_timer = self.rank_timer_every > 0 and self.global_step % self.rank_timer_every == 0
                    timer_names = None
                    timer_stats = None
                    if should_log_timer:
                        timer_names, timer_stats = self._gather_rank_timer_stats(step_timings, loss.device)

                    log_loss = global_loss
                    log_loss_metrics = global_loss_metrics
                    log_window_steps = 1
                    log_grad_clip_fraction = float(grad_clip_active)
                    if should_log and self.log_window_aggregation_enabled:
                        (
                            log_loss,
                            log_loss_metrics,
                            log_window_steps,
                            log_grad_clip_fraction,
                        ) = self._training_log_window.pop()

                    if should_log and self.accelerator.is_main_process:
                        eta_str, steps_per_sec = self._estimate_eta()
                        description = "[train] epoch=%d step=%d/%d loss=%.4f " % (
                            self.epoch,
                            self.global_step,
                            self.max_steps,
                            log_loss,
                        )
                        if self.log_window_aggregation_enabled:
                            description += f"window_steps={log_window_steps} "
                        if log_loss_metrics:
                            detail_str = " ".join(
                                f"{key}={value:.7g}"
                                if key.startswith("target/action_")
                                or key.startswith("loss_target/action_")
                                else f"{key}={value:.4f}"
                                for key, value in sorted(log_loss_metrics.items())
                            )
                            description += detail_str + " "
                        description += (
                            f"grad_norm={global_grad_norm:.4f} "
                            f"grad_clip={int(grad_clip_active)} "
                        )
                        if self.log_window_aggregation_enabled:
                            description += (
                                "grad_clip_window_fraction="
                                f"{log_grad_clip_fraction:.4f} "
                            )
                        if global_group_grad_norms:
                            description += " ".join(
                                f"grad_{name}={value:.4f}"
                                for name, value in sorted(
                                    global_group_grad_norms.items()
                                )
                            ) + " "
                        description += "lr=%.2e speed=%.2f step/s, %.2f samples/s eta=%s" % (
                            current_lr,
                            steps_per_sec,
                            steps_per_sec * self.batch_size * self.accelerator.num_processes,
                            eta_str,
                        )
                        logger.info(description)

                        wandb_payload = {
                            "train/loss": log_loss,
                            "train/grad_norm": global_grad_norm,
                            "train/grad_clip_active": float(grad_clip_active),
                            "train/grad_clip_scale": float(grad_clip_scale),
                            "train/lr": current_lr,
                            "performance/steps_per_sec": steps_per_sec,
                            "performance/samples_per_sec": steps_per_sec * self.batch_size * self.accelerator.num_processes,
                        }
                        if self.log_window_aggregation_enabled:
                            wandb_payload.update(
                                {
                                    "train/window_steps": log_window_steps,
                                    "train/grad_clip_window_fraction": (
                                        log_grad_clip_fraction
                                    ),
                                }
                            )
                        for group_name, group_lr in group_learning_rates.items():
                            wandb_payload[f"train/lr_{group_name}"] = group_lr
                        for group_name, group_norm in global_group_grad_norms.items():
                            wandb_payload[f"train/grad_norm_{group_name}"] = group_norm
                        for key, value in log_loss_metrics.items():
                            wandb_payload[f"train/{key}"] = value
                        self._wandb_log(wandb_payload)
                        self._tensorboard_log(wandb_payload)

                    if should_log_timer and self.accelerator.is_main_process:
                        logger.info(
                            "[timer] step=%d rank-wise %s",
                            self.global_step,
                            self._format_rank_timer_stats(timer_names, timer_stats),
                        )

                    if self._wall_time_budget_expired():
                        ckpt_info = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[done] wall_time_budget reached step=%d max_steps=%d "
                                "weights=%s state=%s; full step budget may be incomplete",
                                self.global_step, self.max_steps,
                                ckpt_info["weights_path"], ckpt_info["state_path"],
                            )
                        return

                    if (
                        self.eval_every > 0
                        and self.val_dataset is not None
                        and self.global_step % self.eval_every == 0
                    ):
                        metrics = self.evaluate()
                        self.accelerator.wait_for_everyone()
                        if metrics is not None and self.accelerator.is_main_process:
                            description = "[eval] step=%d samples=%d val_loss=%.4f infer_psnr=%.4f infer_ssim=%.4f" % (
                                self.global_step,
                                metrics["num_samples"],
                                metrics["val_loss"],
                                metrics["psnr_rd"],
                                metrics["ssim_rd"],
                            )
                            if "action_l2" in metrics:
                                description += " action_l2=%.4f" % metrics["action_l2"]
                            if "action_l1" in metrics:
                                description += " action_l1=%.4f" % metrics["action_l1"]
                            logger.info(description)
                            eval_payload = {
                                "eval/num_samples": int(metrics["num_samples"]),
                                "eval/val_loss": float(metrics["val_loss"]),
                                "eval/psnr_rg": float(metrics["psnr_rg"]),
                                "eval/ssim_rg": float(metrics["ssim_rg"]),
                                "eval/psnr_rd": float(metrics["psnr_rd"]),
                                "eval/ssim_rd": float(metrics["ssim_rd"]),
                                "eval/psnr_dg": float(metrics["psnr_dg"]),
                                "eval/ssim_dg": float(metrics["ssim_dg"]),
                            }
                            if "action_l2" in metrics:
                                eval_payload["eval/action_l2"] = float(metrics["action_l2"])
                            if "action_l1" in metrics:
                                eval_payload["eval/action_l1"] = float(metrics["action_l1"])
                            self._wandb_log(eval_payload)
                            self._tensorboard_log(eval_payload)

                    if (
                        ckpt_info is None
                        and self.save_every > 0
                        and self.global_step % self.save_every == 0
                    ):
                        ckpt_info = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[ckpt] step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )

                    if self.global_step >= self.max_steps:


                        if debug_skip_final_checkpoint:
                            ckpt_info = {
                                "weights_path": "<diagnostic-skip>",
                                "state_path": "<diagnostic-skip>",
                            }
                            logger.warning(
                                "Skipping final checkpoint because "
                                "IMAGEWAM_DEBUG_SKIP_FINAL_CHECKPOINT is set."
                            )
                        elif ckpt_info is None:
                            ckpt_info = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[done] max_steps reached step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )
                        return

                    if self.global_step >= self.run_stop_step:


                        if ckpt_info is None:
                            ckpt_info = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[done] stop_after_steps reached step=%d "
                                "scheduler_max_steps=%d weights=%s state=%s",
                                self.global_step,
                                self.max_steps,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )
                        return

        ckpt_info = self.save_checkpoint()
        if self.accelerator.is_main_process:
            logger.info(
                "[done] training finished step=%d weights=%s state=%s",
                self.global_step,
                ckpt_info["weights_path"],
                ckpt_info["state_path"],
            )

