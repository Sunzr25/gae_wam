import math
import os
import time
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import replace
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from PIL import Image

from gae_wam.utils.logging_config import get_logger

from .action_dit import ActionDiT
from .distributed_reduction import (
    ddp_global_masked_mean,
    ddp_global_weighted_mean,
)
from .helpers.loader import load_wan22_ti2v_5b_components
from .mot import MoT
from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from .target_view_layout import split_flux2_mosaic_features
from .target_rng import derive_target_seed, isolated_target_rng

logger = get_logger(__name__)


class ImageWAM(torch.nn.Module):
    """MoT world model with video/action experts."""

    def __init__(
        self,
        video_expert,
        action_expert: ActionDiT,
        mot: MoT,
        vae,
        text_encoder=None,
        tokenizer=None,
        text_dim: Optional[int] = None,
        proprio_dim: Optional[int] = None,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        stack: str = "wan22",
        omnigen2_online_text_cache_compatible: bool = False,
        qwen_context_len: int = 128,
        pack_proprio_after_text: bool = False,
        mask_enabled: bool = False,
        mask_dropout_prob: float = 0.0,
        loss_lambda_mask: float = 0.0,
        target_module_config: Optional[dict[str, Any]] = None,
        geometry_alignment_config: Optional[dict[str, Any]] = None,
        cross_view_fusion_config: Optional[dict[str, Any]] = None,
        geometric_effect_config: Optional[dict[str, Any]] = None,
        full_state_alignment_config: Optional[dict[str, Any]] = None,
        action_conditioned_edit_config: Optional[dict[str, Any]] = None,
    ):
        super().__init__()
        self.video_expert = video_expert
        self.action_expert = action_expert
        self.mot = mot

        self.dit = self.mot

        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        if text_dim is None:
            if self.text_encoder is None:
                raise ValueError("`text_dim` is required when `text_encoder` is not loaded.")
            text_dim = int(self.text_encoder.dim)
        self.text_dim = int(text_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        if self.proprio_dim is not None:
            self.proprio_encoder = nn.Linear(self.proprio_dim, self.text_dim).to(torch_dtype)
        else:
            self.proprio_encoder = None

        self.train_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_train_shift,
        )
        self.infer_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_infer_shift,
        )
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_train_shift,
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_infer_shift,
        )

        self.train_scheduler = self.train_video_scheduler
        self.infer_scheduler = self.infer_video_scheduler

        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.loss_lambda_video = float(loss_lambda_video)
        self.loss_lambda_action = float(loss_lambda_action)
        self.stack = str(stack)
        self.omnigen2_online_text_cache_compatible = bool(omnigen2_online_text_cache_compatible)
        self.qwen_context_len = int(qwen_context_len)
        self.pack_proprio_after_text = bool(pack_proprio_after_text)
        self.mask_enabled = bool(mask_enabled)
        self.mask_dropout_prob = float(mask_dropout_prob)
        self.loss_lambda_mask = float(loss_lambda_mask)
        self.target_module_config = dict(target_module_config or {})
        self.geometry_alignment_config = dict(geometry_alignment_config or {})
        self.cross_view_fusion_config = dict(cross_view_fusion_config or {})
        self.geometric_effect_config = dict(geometric_effect_config or {})
        self.full_state_alignment_config = dict(
            full_state_alignment_config or {}
        )
        self.action_conditioned_edit_config = dict(
            action_conditioned_edit_config or {}
        )
        self.geometry_alignment_enabled = bool(
            self.geometry_alignment_config.get("enabled", False)
        )
        self.cross_view_fusion_enabled = bool(
            self.cross_view_fusion_config.get("enabled", False)
        )
        self.geometric_effect_enabled = bool(
            self.geometric_effect_config.get("enabled", False)
        )
        self.full_state_alignment_enabled = bool(
            self.full_state_alignment_config.get("enabled", False)
        )
        self.geometric_effect_supervision_mode = str(
            self.geometric_effect_config.get(
                "supervision_mode", "geometry_teacher"
            )
        ).strip().lower()
        geo_loss_config = self.geometric_effect_config.get("geo_loss", {})
        teacher_3d_config = self.geometric_effect_config.get("teacher_3d", {})
        coupling_config = self.geometric_effect_config.get("training", {})
        gradient_routing_config = self.geometric_effect_config.get(
            "gradient_routing", {}
        )
        view_effect_config = self.geometric_effect_config.get("view_effect", {})
        image_loss_config = self.geometric_effect_config.get("image_loss", {})
        for name, value in (
            ("geo_loss", geo_loss_config),
            ("teacher_3d", teacher_3d_config),
            ("training", coupling_config),
            ("gradient_routing", gradient_routing_config),
            ("view_effect", view_effect_config),
            ("image_loss", image_loss_config),
        ):
            if not isinstance(value, dict):
                raise ValueError(f"geometric_effect.{name} must be a mapping.")
        self.geometric_effect_geo_loss_mode = str(
            geo_loss_config.get("mode", "current")
        ).strip().lower()
        self.geometric_effect_teacher_3d_version = str(
            teacher_3d_config.get("version", "v1")
        ).strip().lower()
        self.geometric_effect_coupling_schedule = str(
            coupling_config.get("coupling_schedule", "joint")
        ).strip().lower()
        self.geometric_effect_stage_ratios = (
            float(coupling_config.get("stage1_ratio", 0.2)),
            float(coupling_config.get("stage2_ratio", 0.3)),
            float(coupling_config.get("stage3_ratio", 0.5)),
        )
        self.geometric_effect_geo_schedule = str(
            coupling_config.get("geo_schedule", "from_start")
        ).strip().lower()
        self.geometric_effect_geo_stage1_ratio = float(
            coupling_config.get("stage1_ratio", 0.20)
        )
        self.geometric_effect_geo_ramp_ratio = float(
            coupling_config.get("geo_ramp_ratio", 0.20)
        )
        self.geometric_effect_geo_coupling_ramp_ratio = float(
            coupling_config.get("coupling_ramp_ratio", 0.10)
        )
        self.geometric_effect_control_after_shared_prefix = bool(
            coupling_config.get("control_after_shared_prefix", False)
        )
        self.geometric_effect_save_shared_prefix_checkpoint = bool(
            coupling_config.get("save_shared_prefix_checkpoint", False)
        )
        self.geometric_effect_gradient_routing_mode = str(
            gradient_routing_config.get("mode", "full")
        ).strip().lower()
        self.geometric_effect_view_orientation = bool(
            view_effect_config.get("orientation", False)
        )
        self.geometric_effect_image_loss_handoff = bool(
            image_loss_config.get("handoff", False)
        )
        self.action_conditioned_edit_enabled = bool(
            self.action_conditioned_edit_config.get("enabled", False)
        )
        self._training_step = 0
        self._training_total_steps: Optional[int] = None
        self._training_global_lr = 0.0
        self._training_geometric_effect_lr = 0.0
        self._target_rng_last_step: Optional[int] = None
        self._target_rng_microstep = 0
        self.target_module_enabled = bool(self.target_module_config.get("enabled", False))
        self.target_geometry_module = None
        self.target_kv_adapter = None
        self.target_geometry_loss = None
        self.joint_target3d_stream = None
        self.target_action_residual_expert = None
        self.target_action_xyz_adapter = None
        self.geometry_alignment_module = None
        self.geometry_teacher_builder = None
        self.cross_view_fusion_module = None
        self.cross_view_teacher_builder = None
        self.geometric_effect_module = None
        self.geometric_effect_teacher = None
        self.full_state_alignment_module = None
        self._full_state_spatial_shape_cache: Optional[tuple[int, int]] = None
        if not 0.0 <= self.mask_dropout_prob <= 1.0:
            raise ValueError(f"`mask_dropout_prob` must be in [0,1], got {self.mask_dropout_prob}.")
        if self.loss_lambda_mask < 0.0:
            raise ValueError(f"`loss_lambda_mask` must be non-negative, got {self.loss_lambda_mask}.")
        if self.mask_enabled and self.stack != "flux2":
            raise ValueError("Mask joint latents are currently supported only by the FLUX.2 stack.")
        if self.action_conditioned_edit_enabled:
            if self.stack != "flux2":
                raise ValueError(
                    "Clean-action-conditioned editing is supported only by "
                    "the FLUX.2 stack."
                )
            architecture_version = str(
                self.action_conditioned_edit_config.get(
                    "architecture_version", "clean_action_kv_v1"
                )
            ).strip().lower()
            if architecture_version != "clean_action_kv_v1":
                raise ValueError(
                    "Unsupported action-conditioned edit architecture_version "
                    f"{architecture_version!r}."
                )
            clean_timestep = float(
                self.action_conditioned_edit_config.get(
                    "clean_action_timestep", 0.0
                )
            )
            if clean_timestep != 0.0:
                raise ValueError(
                    "action_conditioned_edit.clean_action_timestep must be 0.0 "
                    "so the condition is the clean flow endpoint."
                )
        if self.full_state_alignment_enabled:
            if self.stack != "flux2":
                raise ValueError(
                    "Training-only full-state alignment is supported only by "
                    "the FLUX.2 stack."
                )
            if self.mask_enabled:
                raise ValueError(
                    "The FullStateAlign control must remain mask-free so its "
                    "only changed variable is the auxiliary target space."
                )
            if self.geometric_effect_enabled:
                raise ValueError(
                    "FullStateAlign and GeoEffect are mutually exclusive "
                    "experimental arms."
                )
            architecture_version = str(
                self.full_state_alignment_config.get(
                    "architecture_version", "full_vae_latent_transition_v1"
                )
            ).strip().lower()
            if architecture_version != "full_vae_latent_transition_v1":
                raise ValueError(
                    "Unsupported full-state alignment architecture_version "
                    f"{architecture_version!r}."
                )
            target_space = str(
                self.full_state_alignment_config.get(
                    "target_space", "flux2_vae_latent"
                )
            ).strip().lower()
            if target_space != "flux2_vae_latent":
                raise ValueError(
                    "FullStateAlign currently requires the fixed, complete "
                    "FLUX VAE endpoint latent target."
                )
            from .full_state_alignment import FullStateAlignment

            image_latent_dim = int(
                self.video_expert.transformer.img_in.in_features
            )
            state_grid = self.full_state_alignment_config.get(
                "state_grid", (8, 16)
            )
            if not isinstance(state_grid, (list, tuple)) or len(state_grid) != 2:
                raise ValueError(
                    "full_state_alignment.state_grid must be [height, width]."
                )
            self.full_state_alignment_module = FullStateAlignment(
                latent_dim=image_latent_dim,
                action_dim=int(self.action_expert.action_dim),
                state_grid=tuple(int(value) for value in state_grid),
                hidden_dim=int(
                    self.full_state_alignment_config.get("hidden_dim", 256)
                ),
                num_heads=int(
                    self.full_state_alignment_config.get("num_heads", 4)
                ),
                num_layers=int(
                    self.full_state_alignment_config.get("num_layers", 2)
                ),
                edit_weight=float(
                    self.full_state_alignment_config.get("edit_weight", 1.0)
                ),
                action_weight=float(
                    self.full_state_alignment_config.get("action_weight", 1.0)
                ),
                agreement_weight=float(
                    self.full_state_alignment_config.get(
                        "agreement_weight", 0.5
                    )
                ),
                huber_beta=float(
                    self.full_state_alignment_config.get("huber_beta", 0.10)
                ),
                global_reduction_enabled=bool(
                    self.full_state_alignment_config.get(
                        "global_weighted_mean_enabled", True
                    )
                ),
            ).to(device=self.device, dtype=self.torch_dtype)
        if self.geometric_effect_enabled:
            if self.stack != "flux2":
                raise ValueError(
                    "Training-only geometric effect binding is supported only "
                    "by the FLUX.2 stack."
                )
            teacher_config = self.geometric_effect_config.get("teacher", {})
            alignment_config = self.geometric_effect_config.get(
                "alignment", {}
            )
            if not isinstance(teacher_config, dict):
                raise ValueError("geometric_effect.teacher must be a mapping.")
            if not isinstance(alignment_config, dict):
                raise ValueError(
                    "geometric_effect.alignment must be a mapping."
                )
            if self.geometric_effect_geo_loss_mode not in {
                "current",
                "full_grounded_alignment",
                "shared_anchor",
            }:
                raise ValueError(
                    "geometric_effect.geo_loss.mode must be 'current', "
                    "'full_grounded_alignment', or 'shared_anchor'."
                )
            if self.geometric_effect_teacher_3d_version not in {
                "v1",
                "fast_v2",
                "fast_v3",
            }:
                raise ValueError(
                    "geometric_effect.teacher_3d.version must be 'v1', "
                    "'fast_v2', or 'fast_v3'."
                )
            alignment_mode = str(
                alignment_config.get("mode", "current_symmetric")
            ).strip().lower()
            if alignment_mode not in {
                "current_symmetric",
                "none",
                "symmetric",
                "edit_to_action",
                "reliability_gated",
            }:
                raise ValueError(
                    "Unsupported geometric_effect.alignment.mode "
                    f"{alignment_mode!r}."
                )
            self.geometric_effect_alignment_mode = alignment_mode
            if self.geometric_effect_coupling_schedule not in {
                "joint",
                "staged",
            }:
                raise ValueError(
                    "geometric_effect.training.coupling_schedule must be "
                    "'joint' or 'staged'."
                )
            if self.geometric_effect_geo_schedule not in {
                "from_start",
                "shared_prefix_staged",
                "gradient_coupling_staged",
            }:
                raise ValueError(
                    "geometric_effect.training.geo_schedule must be "
                    "'from_start', 'shared_prefix_staged', or "
                    "'gradient_coupling_staged'."
                )
            if not 0.0 <= self.geometric_effect_geo_stage1_ratio <= 1.0:
                raise ValueError(
                    "geometric_effect.training.stage1_ratio must lie in [0,1]."
                )
            if not 0.0 <= self.geometric_effect_geo_ramp_ratio <= 1.0:
                raise ValueError(
                    "geometric_effect.training.geo_ramp_ratio must lie in [0,1]."
                )
            if not 0.0 <= self.geometric_effect_geo_coupling_ramp_ratio <= 1.0:
                raise ValueError(
                    "geometric_effect.training.coupling_ramp_ratio must lie "
                    "in [0,1]."
                )
            if (
                self.geometric_effect_geo_schedule == "shared_prefix_staged"
                and
                self.geometric_effect_geo_stage1_ratio
                + self.geometric_effect_geo_ramp_ratio
                > 1.0 + 1.0e-9
            ):
                raise ValueError(
                    "GeoEffect stage1_ratio + geo_ramp_ratio must not exceed 1.0."
                )
            if (
                self.geometric_effect_geo_schedule
                == "gradient_coupling_staged"
                and self.geometric_effect_geo_stage1_ratio
                + self.geometric_effect_geo_coupling_ramp_ratio
                > 1.0 + 1.0e-9
            ):
                raise ValueError(
                    "GeoEffect stage1_ratio + coupling_ramp_ratio must not "
                    "exceed 1.0."
                )
            if (
                self.geometric_effect_control_after_shared_prefix
                and self.geometric_effect_geo_schedule
                != "gradient_coupling_staged"
            ):
                raise ValueError(
                    "training.control_after_shared_prefix is defined only "
                    "for geo_schedule=gradient_coupling_staged."
                )
            if self.geometric_effect_gradient_routing_mode not in {
                "full",
                "effect_heads_only",
                "late_blocks",
            }:
                raise ValueError(
                    "geometric_effect.gradient_routing.mode must be 'full', "
                    "'effect_heads_only', or 'late_blocks'."
                )
            if self.geometric_effect_gradient_routing_mode == "late_blocks":
                raise NotImplementedError(
                    "gradient_routing.mode=late_blocks remains an optional "
                    "reserved V3 interface. The current FLUX.2 MoT has no "
                    "safe explicit late-output boundary, and V3 does not use "
                    "parameter-name matching to approximate one."
                )
            if self.geometric_effect_coupling_schedule == "staged" and (
                any(
                    value < 0.0
                    for value in self.geometric_effect_stage_ratios
                )
                or abs(sum(self.geometric_effect_stage_ratios) - 1.0)
                > 1.0e-6
            ):
                raise ValueError(
                    "GeoEffect staged coupling ratios must be non-negative "
                    "and sum to 1.0."
                )
            if self.geometric_effect_view_orientation:
                raise NotImplementedError(
                    "view_effect.orientation is reserved for a later audit; "
                    "V2 keeps the V1 effect width unchanged."
                )
            if self.geometric_effect_image_loss_handoff:
                raise NotImplementedError(
                    "image_loss.handoff is an interface reservation only in "
                    "this preimplementation."
                )
            if self.geometric_effect_supervision_mode not in {
                "geometry_teacher",
                "direct_alignment",
            }:
                raise ValueError(
                    "geometric_effect.supervision_mode must be "
                    "'geometry_teacher' or 'direct_alignment'."
                )
            architecture_version = str(
                alignment_config.get(
                    "architecture_version", "conditional_difference_rms_v1"
                )
            ).strip().lower()
            if architecture_version != "conditional_difference_rms_v1":
                raise ValueError(
                    "Unsupported geometric effect architecture_version "
                    f"{architecture_version!r}."
                )
            from .geometric_effect_alignment import (
                GeometricEffectAlignment,
                TargetGeometryEffectTeacher,
            )

            if self.geometric_effect_supervision_mode == "geometry_teacher":
                common_teacher_kwargs = dict(
                    max_views=int(teacher_config.get("max_views", 3)),
                    enable_3d=bool(teacher_config.get("enable_3d", True)),
                    xyz_scale=teacher_config.get(
                        "xyz_scale", (0.20, 0.20, 0.20)
                    ),
                    min_mask_fraction=float(
                        teacher_config.get("min_mask_fraction", 1.0e-4)
                    ),
                    log_area_clip=float(
                        teacher_config.get("log_area_clip", 2.0)
                    ),
                )
                if self.geometric_effect_teacher_3d_version == "v1":
                    self.geometric_effect_teacher = TargetGeometryEffectTeacher(
                        **common_teacher_kwargs,
                    visual_hull_num_points=int(
                        teacher_config.get("num_points", 8)
                    ),
                    visual_hull_ray_seeds=int(
                        teacher_config.get("ray_seeds", 16)
                    ),
                    visual_hull_depth_candidates=int(
                        teacher_config.get("depth_candidates", 64)
                    ),
                    visual_hull_depth_min=float(
                        teacher_config.get("depth_min", 0.10)
                    ),
                    visual_hull_depth_max=float(
                        teacher_config.get("depth_max", 2.00)
                    ),
                    visual_hull_mask_support_threshold=float(
                        teacher_config.get("mask_support_threshold", 0.10)
                    ),
                    visual_hull_foreground_threshold=float(
                        teacher_config.get("foreground_threshold", 0.01)
                    ),
                    visual_hull_min_points_per_row=int(
                        teacher_config.get("min_points_per_row", 2)
                    ),
                    visual_hull_parallax_sine_scale=float(
                        teacher_config.get("parallax_sine_scale", 0.10)
                    ),
                    visual_hull_fallback_world_center=teacher_config.get(
                        "fallback_world_center", (0.0, 0.0, 0.5)
                    ),
                    three_d_cycle_consistency_scale=float(
                        teacher_config.get(
                            "three_d_cycle_consistency_scale", 0.0
                        )
                    ),
                    three_d_cycle_min_confidence=float(
                        teacher_config.get(
                            "three_d_cycle_min_confidence", 0.0
                        )
                    ),
                    three_d_cycle_min_views=int(
                        teacher_config.get("three_d_cycle_min_views", 2)
                    ),
                    ).to(device=self.device)
                else:
                    anchor_mode = str(
                        teacher_3d_config.get(
                            "anchor_mode", "quality_geometry"
                        )
                    ).strip().lower()
                    if anchor_mode != "quality_geometry":
                        raise ValueError(
                            "Fast V2/V3 currently supports only "
                            "teacher_3d.anchor_mode=quality_geometry."
                        )
                    if self.geometric_effect_teacher_3d_version == "fast_v2":
                        from .geometric_effect_v2 import (
                            FastTargetGeometryEffectTeacherV2 as FastEffectTeacher,
                        )
                    else:
                        from .geometric_effect_v3 import (
                            FastTargetGeometryEffectTeacherV3 as FastEffectTeacher,
                        )

                    informativeness_config = teacher_3d_config.get(
                        "informativeness", {}
                    )
                    if not isinstance(informativeness_config, dict):
                        raise ValueError(
                            "geometric_effect.teacher_3d.informativeness must "
                            "be a mapping."
                        )
                    fast_v3_kwargs = {}
                    if self.geometric_effect_teacher_3d_version == "fast_v3":
                        if not bool(
                            informativeness_config.get("enabled", True)
                        ):
                            raise ValueError(
                                "Fast V3 requires its parameter-free 3D "
                                "informativeness weighting to be enabled."
                            )
                        motion_scale = informativeness_config.get(
                            "motion_scale", None
                        )
                        fast_v3_kwargs["informativeness_motion_scale"] = (
                            None
                            if motion_scale in (None, "", "null")
                            else float(motion_scale)
                        )

                    self.geometric_effect_teacher = (
                        FastEffectTeacher(
                            **common_teacher_kwargs,
                            **fast_v3_kwargs,
                            num_points=int(
                                teacher_3d_config.get("num_points", 12)
                            ),
                            interior_rays=int(
                                teacher_3d_config.get("interior_rays", 24)
                            ),
                            boundary_rays=int(
                                teacher_3d_config.get("boundary_rays", 8)
                            ),
                            coarse_bins=int(
                                teacher_3d_config.get("coarse_bins", 64)
                            ),
                            fine_bins=int(
                                teacher_3d_config.get("fine_bins", 48)
                            ),
                            depth_min=float(
                                teacher_3d_config.get("depth_min", 0.10)
                            ),
                            depth_max=float(
                                teacher_3d_config.get("depth_max", 2.00)
                            ),
                            mask_support_threshold=float(
                                teacher_3d_config.get(
                                    "mask_support_threshold", 0.10
                                )
                            ),
                            foreground_threshold=float(
                                teacher_3d_config.get(
                                    "foreground_threshold", 0.01
                                )
                            ),
                            min_points_per_row=int(
                                teacher_3d_config.get(
                                    "min_points_per_row", 2
                                )
                            ),
                            parallax_sine_scale=float(
                                teacher_3d_config.get(
                                    "parallax_sine_scale", 0.10
                                )
                            ),
                            fallback_world_center=teacher_3d_config.get(
                                "fallback_world_center", (0.0, 0.0, 0.5)
                            ),
                            temporal_fallback=bool(
                                teacher_3d_config.get(
                                    "temporal_fallback", True
                                )
                            ),
                            temporal_radius=int(
                                teacher_3d_config.get("temporal_radius", 2)
                            ),
                            temporal_min_confidence=float(
                                teacher_3d_config.get(
                                    "temporal_min_confidence", 0.10
                                )
                            ),
                            temporal_offset_decay=float(
                                teacher_3d_config.get(
                                    "temporal_offset_decay", 0.90
                                )
                            ),
                            translation_statistics_path=teacher_3d_config.get(
                                "translation_statistics_path"
                            ),
                            translation_range_m=teacher_3d_config.get(
                                "translation_range_m", (0.08, 0.08, 0.08)
                            ),
                            translation_range_scale=float(
                                teacher_3d_config.get(
                                    "translation_range_scale", 1.25
                                )
                            ),
                            translation_coarse_steps=int(
                                teacher_3d_config.get(
                                    "translation_coarse_steps", 7
                                )
                            ),
                            translation_fine_steps=int(
                                teacher_3d_config.get(
                                    "translation_fine_steps", 5
                                )
                            ),
                            translation_center_weight=float(
                                teacher_3d_config.get(
                                    "translation_center_weight", 0.2
                                )
                            ),
                            translation_max_mask_distance=float(
                                teacher_3d_config.get(
                                    "translation_max_mask_distance", 0.35
                                )
                            ),
                            translation_distance_map_size=int(
                                teacher_3d_config.get(
                                    "translation_distance_map_size", 48
                                )
                            ),
                            translation_boundary_samples=int(
                                teacher_3d_config.get(
                                    "translation_boundary_samples", 256
                                )
                            ),
                            translation_max_reprojection_error=float(
                                teacher_3d_config.get(
                                    "translation_max_reprojection_error",
                                    0.30,
                                )
                            ),
                        ).to(device=self.device)
                    )
                effect_dim = int(self.geometric_effect_teacher.effect_dim)
            else:
                if teacher_config:
                    raise ValueError(
                        "Teacher-free direct alignment must not define a "
                        "geometric_effect.teacher block."
                    )
                effect_dim = int(
                    self.geometric_effect_config.get("effect_dim", 0)
                )
                if effect_dim <= 0:
                    raise ValueError(
                        "Teacher-free direct alignment requires a positive "
                        "geometric_effect.effect_dim."
                    )
            image_latent_dim = int(
                self.video_expert.transformer.img_in.in_features
            )
            self.geometric_effect_module = GeometricEffectAlignment(
                context_dim=image_latent_dim,
                edit_dim=image_latent_dim,
                action_dim=int(self.action_expert.action_dim),
                effect_dim=effect_dim,
                hidden_dim=int(alignment_config.get("hidden_dim", 256)),
                edit_weight=float(alignment_config.get("edit_weight", 1.0)),
                action_weight=float(
                    alignment_config.get("action_weight", 1.0)
                ),
                agreement_weight=float(
                    alignment_config.get("agreement_weight", 0.5)
                ),
                shuffled_action_weight=float(
                    alignment_config.get("shuffled_action_weight", 0.0)
                ),
                shuffled_action_margin=float(
                    alignment_config.get("shuffled_action_margin", 0.05)
                ),
                shuffled_target_min_distance=float(
                    alignment_config.get(
                        "shuffled_target_min_distance", 0.05
                    )
                ),
                huber_beta=float(
                    alignment_config.get("huber_beta", 0.10)
                ),
                detach_context=bool(
                    alignment_config.get("detach_context", True)
                ),
                global_reduction_enabled=bool(
                    alignment_config.get(
                        "global_weighted_mean_enabled", True
                    )
                ),
                reliability_ema_decay=float(
                    alignment_config.get("reliability_ema_decay", 0.95)
                ),
            ).to(device=self.device, dtype=self.torch_dtype)
        if self.cross_view_fusion_enabled:
            if self.stack != "flux2":
                raise ValueError(
                    "Target-centric cross-view fusion is supported only by the FLUX.2 stack."
                )
            if not self.mask_enabled:
                raise ValueError(
                    "Target-centric cross-view fusion requires Mask-ImageWAM so the "
                    "same causal first-frame target prompt is available in training "
                    "and inference."
                )
            fusion_type = str(
                self.cross_view_fusion_config.get(
                    "fusion_type", "target_epipolar_attention_v1"
                )
            ).strip().lower()
            if fusion_type not in {
                "target_epipolar_attention_v1",
                "target_epipolar_attention_v2",
            }:
                raise ValueError(
                    f"Unsupported cross_view_fusion.fusion_type={fusion_type!r}."
                )
            correspondence_config = self.cross_view_fusion_config.get(
                "correspondence_supervision", {}
            )
            if not isinstance(correspondence_config, dict):
                raise ValueError(
                    "cross_view_fusion.correspondence_supervision must be a mapping."
                )
            correspondence_enabled = bool(
                correspondence_config.get("enabled", False)
            )
            if fusion_type == "target_epipolar_attention_v2" and not correspondence_enabled:
                raise ValueError(
                    "target_epipolar_attention_v2 requires explicit correspondence supervision."
                )
            if correspondence_enabled and fusion_type != "target_epipolar_attention_v2":
                raise ValueError(
                    "Correspondence supervision is reserved for target_epipolar_attention_v2."
                )
            if correspondence_enabled:
                teacher_type = str(
                    correspondence_config.get(
                        "teacher_type", "mask_visual_hull_projection_v1"
                    )
                ).strip().lower()
                if teacher_type != "mask_visual_hull_projection_v1":
                    raise ValueError(
                        "Unsupported cross-view correspondence teacher_type "
                        f"{teacher_type!r}."
                    )
                if not bool(
                    correspondence_config.get(
                        "supervision_ignores_mask_prompt_dropout", True
                    )
                ):
                    raise ValueError(
                        "V2 correspondence labels must remain available when the "
                        "runtime mask prompt is dropped; the residual itself remains gated."
                    )
            from .cross_view_fusion import TargetCentricEpipolarFusion

            self.cross_view_fusion_module = TargetCentricEpipolarFusion(
                hidden_dim=int(self.video_expert.hidden_dim),
                attention_dim=int(
                    self.cross_view_fusion_config.get("attention_dim", 256)
                ),
                num_heads=int(
                    self.cross_view_fusion_config.get("num_heads", 4)
                ),
                epipolar_threshold_px=float(
                    self.cross_view_fusion_config.get(
                        "epipolar_threshold_px", 24.0
                    )
                ),
                geometry_temperature_px=float(
                    self.cross_view_fusion_config.get(
                        "geometry_temperature_px", 8.0
                    )
                ),
                mask_threshold=float(
                    self.cross_view_fusion_config.get("mask_threshold", 0.05)
                ),
                mask_pooling_mode=str(
                    self.cross_view_fusion_config.get(
                        "mask_pooling_mode", "bilinear"
                    )
                ),
                max_candidates=int(
                    self.cross_view_fusion_config.get("max_candidates", 32)
                ),
                min_camera_baseline=float(
                    self.cross_view_fusion_config.get(
                        "min_camera_baseline", 1.0e-4
                    )
                ),
                residual_strength=float(
                    self.cross_view_fusion_config.get("residual_strength", 1.0)
                ),
                max_relative_residual=self.cross_view_fusion_config.get(
                    "max_relative_residual"
                ),
                use_ray_encoding=bool(
                    self.cross_view_fusion_config.get("use_ray_encoding", True)
                ),
                correspondence_hard_negative_margin=float(
                    correspondence_config.get("hard_negative_margin", 0.20)
                ),
                correspondence_hard_negative_weight=float(
                    correspondence_config.get("hard_negative_weight", 0.25)
                ),
                correspondence_global_reduction_enabled=bool(
                    correspondence_config.get(
                        "global_weighted_mean_enabled", True
                    )
                ),
            ).to(device=self.device, dtype=self.torch_dtype)
            if correspondence_enabled:
                from .visual_hull_alignment import MaskVisualHullTeacher

                self.cross_view_teacher_builder = MaskVisualHullTeacher(
                    num_points=int(correspondence_config.get("num_points", 8)),
                    ray_seeds=int(correspondence_config.get("ray_seeds", 16)),
                    depth_candidates=int(
                        correspondence_config.get("depth_candidates", 64)
                    ),
                    depth_min=float(correspondence_config.get("depth_min", 0.10)),
                    depth_max=float(correspondence_config.get("depth_max", 2.00)),
                    mask_support_threshold=float(
                        correspondence_config.get("mask_support_threshold", 0.10)
                    ),
                    foreground_threshold=float(
                        correspondence_config.get("foreground_threshold", 0.01)
                    ),
                    min_points_per_row=int(
                        correspondence_config.get("min_points_per_row", 2)
                    ),
                    parallax_sine_scale=float(
                        correspondence_config.get("parallax_sine_scale", 0.10)
                    ),
                    fallback_world_center=correspondence_config.get(
                        "fallback_world_center", (0.0, 0.0, 0.5)
                    ),
                ).to(device=self.device)
        if self.geometry_alignment_enabled:
            if self.stack != "flux2":
                raise ValueError(
                    "Training-only geometry alignment is currently supported only "
                    "by the FLUX.2 stack."
                )
            teacher_type = str(
                self.geometry_alignment_config.get(
                    "teacher_type", "mask_visual_hull_fourier_v1"
                )
            ).strip().lower()
            if teacher_type != "mask_visual_hull_fourier_v1":
                raise ValueError(
                    "Unsupported geometry alignment teacher_type "
                    f"{teacher_type!r}; expected "
                    "'mask_visual_hull_fourier_v1'."
                )
            from .geometry_alignment import TargetCentricGeometryAlignment
            from .visual_hull_alignment import MaskVisualHullTeacher

            fourier_frequencies = int(
                self.geometry_alignment_config.get("fourier_frequencies", 4)
            )
            fourier_include_input = bool(
                self.geometry_alignment_config.get(
                    "fourier_include_input", True
                )
            )
            teacher_dim = 3 * (
                2 * fourier_frequencies + int(fourier_include_input)
            )

            self.geometry_alignment_module = TargetCentricGeometryAlignment(
                student_dim=int(self.video_expert.hidden_dim),
                teacher_dim=teacher_dim,
                projector_hidden_dim=self.geometry_alignment_config.get(
                    "projector_hidden_dim", 256
                ),
                angular_weight=float(
                    self.geometry_alignment_config.get("angular_weight", 1.0)
                ),
                scale_weight=float(
                    self.geometry_alignment_config.get("scale_weight", 0.05)
                ),
                correspondence_weight=float(
                    self.geometry_alignment_config.get(
                        "correspondence_weight", 0.5
                    )
                ),
                scale_huber_beta=float(
                    self.geometry_alignment_config.get(
                        "scale_huber_beta", 0.25
                    )
                ),
                global_reduction_enabled=bool(
                    self.geometry_alignment_config.get(
                        "global_weighted_mean_enabled", True
                    )
                ),
            ).to(device=self.device, dtype=self.torch_dtype)
            self.geometry_teacher_builder = MaskVisualHullTeacher(
                num_points=int(
                    self.geometry_alignment_config.get("num_points", 8)
                ),
                ray_seeds=int(
                    self.geometry_alignment_config.get("ray_seeds", 16)
                ),
                depth_candidates=int(
                    self.geometry_alignment_config.get(
                        "depth_candidates", 64
                    )
                ),
                depth_min=float(
                    self.geometry_alignment_config.get("depth_min", 0.10)
                ),
                depth_max=float(
                    self.geometry_alignment_config.get("depth_max", 2.00)
                ),
                mask_support_threshold=float(
                    self.geometry_alignment_config.get(
                        "mask_support_threshold", 0.10
                    )
                ),
                foreground_threshold=float(
                    self.geometry_alignment_config.get(
                        "foreground_threshold", 0.01
                    )
                ),
                min_points_per_row=int(
                    self.geometry_alignment_config.get(
                        "min_points_per_row", 2
                    )
                ),
                parallax_sine_scale=float(
                    self.geometry_alignment_config.get(
                        "parallax_sine_scale", 0.10
                    )
                ),
                fallback_world_center=self.geometry_alignment_config.get(
                    "fallback_world_center", (0.0, 0.0, 0.5)
                ),
            ).to(device=self.device)
        if self.target_module_enabled:
            if self.stack != "flux2":
                raise ValueError("Target-centric tokens are currently supported only by the FLUX.2 stack.")
            if self.mask_enabled:
                raise ValueError(
                    "The target-centric 3D model must keep legacy mask joint latents disabled; "
                    "target-only masks are auxiliary supervision."
                )
            from .target_geometry import TargetGeometryLoss, TargetGeometryModule
            from .joint_target3d_stream import JointTarget3DStream
            from .target_kv_adapter import GatedTargetKVAdapter

            self.target_geometry_module = TargetGeometryModule(
                input_dim=int(self.video_expert.hidden_dim),
                text_dim=self.text_dim,
                config=self.target_module_config,
            ).to(device=self.device, dtype=self.torch_dtype)
            self.target_kv_adapter = GatedTargetKVAdapter.from_mot(
                self.mot,
                token_dim=int(self.target_module_config.get("token_dim", 256)),
                uncertainty_temperature=float(
                    self.target_module_config.get("uncertainty_temperature", 1.0)
                ),
                pad_missing_future=bool(
                    self.target_module_config.get(
                        "target_kv_pad_missing_future", True
                    )
                ),
                enabled=bool(
                    self.target_module_config.get("target_kv_enabled", True)
                ),
                layer_stride=self.target_module_config.get(
                    "target_kv_layer_stride", 1
                ),
                active_layer_indices=(
                    None
                    if self.target_module_config.get(
                        "target_kv_active_layers"
                    )
                    is None
                    else list(
                        self.target_module_config.get(
                            "target_kv_active_layers"
                        )
                    )
                ),
                initial_gate=float(
                    self.target_module_config.get(
                        "target_kv_initial_gate", 0.0
                    )
                ),
                bounded_gate_min=self.target_module_config.get(
                    "target_kv_gate_min"
                ),
                bounded_gate_max=self.target_module_config.get(
                    "target_kv_gate_max"
                ),
                normalize_residual=bool(
                    self.target_module_config.get(
                        "target_kv_normalize_residual", False
                    )
                ),
                film_enabled=bool(
                    self.target_module_config.get(
                        "target_film_enabled", False
                    )
                ),
                film_strength=float(
                    self.target_module_config.get(
                        "target_film_strength", 0.05
                    )
                ),
                reliability_gate_enabled=bool(
                    self.target_module_config.get(
                        "target_reliability_gate_enabled", False
                    )
                ),
                reliability_low=float(
                    self.target_module_config.get("target_reliability_low", 0.20)
                ),
                reliability_high=float(
                    self.target_module_config.get("target_reliability_high", 0.55)
                ),
                reliability_floor=float(
                    self.target_module_config.get("target_reliability_floor", 0.0)
                ),
                reliability_apply_to_kv=bool(
                    self.target_module_config.get(
                        "target_reliability_apply_to_kv", True
                    )
                ),
                reliability_apply_to_film=bool(
                    self.target_module_config.get(
                        "target_reliability_apply_to_film", True
                    )
                ),
                semantic_reliability_enabled=bool(
                    self.target_module_config.get(
                        "semantic_reliability_enabled", False
                    )
                ),
                reliability_score_mode=str(
                    self.target_module_config.get(
                        "target_reliability_score_mode", "product"
                    )
                ),
                utilization_decoder_enabled=bool(
                    self.target_module_config.get(
                        "utilization_decoder_enabled", False
                    )
                ),
            ).to(device=self.device, dtype=self.torch_dtype)
            self.target_geometry_loss = TargetGeometryLoss(
                repulsion_distance=float(
                    self.target_module_config.get("repulsion_distance", 0.1)
                ),
                mask_distance_size=self.target_module_config.get(
                    "mask_distance_size", (32, 32)
                ),
                mask_foreground_threshold=float(
                    self.target_module_config.get(
                        "mask_foreground_threshold", 0.01
                    )
                ),
                cross_view_mask_radius=float(
                    self.target_module_config.get(
                        "cross_view_mask_radius", 0.20
                    )
                ),
                teacher_reference_scale=float(
                    self.target_module_config.get(
                        "teacher_reference_scale", 0.05
                    )
                ),
                teacher_projection_scale=float(
                    self.target_module_config.get(
                        "teacher_projection_scale", 0.05
                    )
                ),
                teacher_projection_sigma=float(
                    self.target_module_config.get(
                        "teacher_projection_sigma", 0.06
                    )
                ),
                semantic_reliability_low_threshold=float(
                    self.target_module_config.get(
                        "semantic_reliability_low_threshold", 0.25
                    )
                ),
                semantic_reliability_high_threshold=float(
                    self.target_module_config.get(
                        "semantic_reliability_high_threshold", 0.60
                    )
                ),
                semantic_reliability_low_weight=float(
                    self.target_module_config.get(
                        "semantic_reliability_low_weight", 1.0
                    )
                ),
                semantic_reliability_middle_weight=float(
                    self.target_module_config.get(
                        "semantic_reliability_middle_weight", 1.0
                    )
                ),
                semantic_reliability_high_weight=float(
                    self.target_module_config.get(
                        "semantic_reliability_high_weight", 1.0
                    )
                ),
                semantic_reliability_ranking_margin=float(
                    self.target_module_config.get(
                        "semantic_reliability_ranking_margin", 0.15
                    )
                ),
                semantic_reliability_ranking_min_delta=float(
                    self.target_module_config.get(
                        "semantic_reliability_ranking_min_delta", 0.25
                    )
                ),
                global_masked_mean_enabled=bool(
                    self.target_module_config.get(
                        "target_geometry_global_masked_mean_enabled", False
                    )
                ),
            )
            if bool(
                self.target_module_config.get("joint_target3d_stream_enabled", False)
            ):
                if str(self.target_module_config.get("mode", "target_3d")) != "target_3d":
                    raise ValueError(
                        "The joint future Target3D stream requires mode=target_3d."
                    )
                if bool(self.target_module_config.get("predict_future_tokens", False)):
                    raise ValueError(
                        "Disable the legacy Future3DTokenPredictor when the native "
                        "joint Target3D stream is enabled."
                    )
                self.joint_target3d_stream = JointTarget3DStream(
                    token_dim=int(self.target_module_config.get("token_dim", 256)),
                    text_dim=self.text_dim,
                    num_tokens=int(self.target_module_config.get("num_tokens", 8)),
                    max_views=int(self.target_module_config.get("max_views", 3)),
                    num_layers=int(
                        self.target_module_config.get("joint_stream_num_layers", 2)
                    ),
                    num_heads=int(
                        self.target_module_config.get("joint_stream_num_heads", 4)
                    ),
                    workspace_center=self.target_module_config.get(
                        "workspace_center", (0.0, 0.0, 0.5)
                    ),
                    workspace_scale=self.target_module_config.get(
                        "joint_stream_workspace_scale",
                        self.target_module_config.get(
                            "geometry_position_scale", (0.5, 0.5, 0.5)
                        ),
                    ),
                    preserve_current_offset_max=float(
                        self.target_module_config.get(
                            "joint_stream_preserve_current_offset_max", 0.0
                        )
                    ),
                    detach_current_condition=bool(
                        self.target_module_config.get(
                            "joint_stream_detach_current_condition", False
                        )
                    ),
                    projection_distance_size=int(
                        self.target_module_config.get(
                            "joint_stream_projection_distance_size", 32
                        )
                    ),
                    projection_distance_scale=float(
                        self.target_module_config.get(
                            "joint_stream_projection_distance_scale", 0.20
                        )
                    ),
                    global_masked_mean_enabled=bool(
                        self.target_module_config.get(
                            "joint_stream_global_masked_mean_enabled", False
                        )
                    ),
                ).to(device=self.device, dtype=self.torch_dtype)
            if bool(
                self.target_module_config.get(
                    "target_action_residual_enabled", False
                )
            ):
                if bool(
                    self.target_module_config.get("target_kv_enabled", True)
                ) or bool(
                    self.target_module_config.get("target_film_enabled", False)
                ):
                    raise ValueError(
                        "The protected TargetActionResidualExpert requires both "
                        "target_kv_enabled=false and target_film_enabled=false."
                    )
                action_mode = str(
                    self.target_module_config.get("target_action_mode", "current")
                ).strip().lower()
                supported_modes = {"off", "current", "routed", "ungated"}
                if action_mode not in supported_modes:
                    raise ValueError(
                        "V5.1 TargetActionResidualExpert supports target_action_mode "
                        f"in {sorted(supported_modes)}; got {action_mode!r}. Future3D "
                        "remains auxiliary-only until its quality gates pass."
                    )
                utility_enabled = bool(
                    self.target_module_config.get(
                        "target_action_utility_enabled", True
                    )
                )
                utility_runtime_enabled = bool(
                    self.target_module_config.get(
                        "target_action_utility_runtime_gate_enabled", False
                    )
                )
                utility_min_auc = float(
                    self.target_module_config.get(
                        "target_action_utility_min_auc", 0.70
                    )
                )
                if not 0.0 <= utility_min_auc <= 1.0:
                    raise ValueError(
                        "target_action_utility_min_auc must be in [0,1]."
                    )
                if utility_runtime_enabled and not utility_enabled:
                    raise ValueError(
                        "The utility runtime gate cannot be enabled while "
                        "target_action_utility_enabled=false."
                    )
                if action_mode == "routed" and not utility_runtime_enabled:
                    raise ValueError(
                        "target_action_mode='routed' requires an explicit "
                        "target_action_utility_runtime_gate_enabled=true override. "
                        "Only enable it after the held-out utility AUC gate passes."
                    )
                from .target_action_residual import TargetActionResidualExpert

                self.target_action_residual_expert = (
                    TargetActionResidualExpert.from_config(
                        self.target_module_config,
                        base_hidden_dim=int(self.action_expert.hidden_dim),
                        target_token_dim=int(
                            self.target_module_config.get("token_dim", 256)
                        ),
                        action_dim=int(self.action_expert.action_dim),
                    ).to(device=self.device, dtype=self.torch_dtype)
                )
            if bool(
                self.target_module_config.get(
                    "target_action_xyz_adapter_enabled", False
                )
            ):
                if self.target_action_residual_expert is not None:
                    raise ValueError(
                        "The V5.5 explicit-XYZ adapter and the legacy target "
                        "action residual expert are mutually exclusive."
                    )
                interface = str(
                    self.target_module_config.get("target_action_interface", "")
                ).strip().lower()
                if interface != "explicit_xyz_late_adapter_v1":
                    raise ValueError(
                        "target_action_xyz_adapter_enabled=true requires "
                        "target_action_interface=explicit_xyz_late_adapter_v1."
                    )
                if bool(
                    self.target_module_config.get(
                        "target_action_xyz_use_target_tokens", False
                    )
                ):
                    raise ValueError(
                        "The V5.5 action interface is explicit XYZ only; learned "
                        "Target3D tokens must not enter the late adapter."
                    )
                reference_frame = str(
                    self.target_module_config.get(
                        "target_action_xyz_reference_frame", ""
                    )
                ).strip().lower()
                if reference_frame != "agent_relative_world_xyz":
                    raise ValueError(
                        "The V5.5 action interface requires metric world XYZ "
                        "references expressed relative to the corresponding "
                        "agent anchor: target_action_xyz_reference_frame="
                        "agent_relative_world_xyz."
                    )
                if bool(
                    self.target_module_config.get("target_kv_enabled", True)
                ) or bool(
                    self.target_module_config.get("target_film_enabled", False)
                ):
                    raise ValueError(
                        "The protected explicit-XYZ proof requires both "
                        "target_kv_enabled=false and target_film_enabled=false."
                    )
                if any(
                    bool(self.target_module_config.get(name, False))
                    for name in (
                        "predict_future_tokens",
                        "runtime_predict_future_tokens",
                        "joint_target3d_stream_enabled",
                        "joint_stream_runtime_enabled",
                    )
                ):
                    raise ValueError(
                        "Future3D and the joint learned-token stream must be "
                        "disabled for the V5.5 Current3D mechanism proof."
                    )
                action_mode = str(
                    self.target_module_config.get("target_action_mode", "current")
                ).strip().lower()
                if action_mode not in {"off", "current", "ungated"}:
                    raise ValueError(
                        "The V5.5 XYZ adapter supports target_action_mode in "
                        "{'off','current','ungated'}; utility routing and "
                        "Future3D are not part of this proof."
                    )
                if bool(
                    self.target_module_config.get(
                        "target_action_utility_enabled", False
                    )
                ):
                    raise ValueError(
                        "Disable the legacy utility head for the V5.5 explicit-XYZ "
                        "adapter."
                    )
                from .target_action_xyz_adapter import TargetActionXYZAdapter

                self.target_action_xyz_adapter = TargetActionXYZAdapter(
                    base_hidden_dim=int(self.action_expert.hidden_dim),
                    action_dim=int(self.action_expert.action_dim),
                    adapter_dim=int(
                        self.target_module_config.get(
                            "target_action_xyz_adapter_dim", 128
                        )
                    ),
                    num_heads=int(
                        self.target_module_config.get(
                            "target_action_xyz_num_heads", 4
                        )
                    ),
                    workspace_scale=self.target_module_config.get(
                        "target_action_xyz_workspace_scale", (0.5, 0.5, 0.5)
                    ),
                    coordinate_clip=float(
                        self.target_module_config.get(
                            "target_action_xyz_coordinate_clip", 4.0
                        )
                    ),
                    residual_cap_fraction=float(
                        self.target_module_config.get(
                            "target_action_residual_cap_fraction", 0.05
                        )
                    ),
                    base_rms_floor=float(
                        self.target_module_config.get(
                            "target_action_residual_base_rms_floor", 1e-3
                        )
                    ),
                    zero_init_output=bool(
                        self.target_module_config.get(
                            "target_action_xyz_zero_init_output", True
                        )
                    ),
                ).to(device=self.device, dtype=self.torch_dtype)

        self.to(self.device)

    def _target_rng_context(self, *, stream: int):
        """Return an isolated deterministic RNG context for Target3D work."""

        if not bool(
            self.target_module_config.get("target_rng_isolation_enabled", False)
        ):
            return nullcontext()
        rank = (
            int(torch.distributed.get_rank())
            if torch.distributed.is_available()
            and torch.distributed.is_initialized()
            else 0
        )
        seed = derive_target_seed(
            int(self.target_module_config.get("target_rng_seed", 0)),
            rank=rank,
            global_step=int(self._training_step),
            microstep=int(self._target_rng_microstep),
            stream=int(stream),
        )
        return isolated_target_rng(seed, device=self.device)

    def _mask_rng_context(self, *, stream: int):
        """Independent deterministic mask RNG that never advances base RNG."""

        rank = (
            int(torch.distributed.get_rank())
            if torch.distributed.is_available()
            and torch.distributed.is_initialized()
            else 0
        )
        seed = derive_target_seed(
            0x4D41534B,
            rank=rank,
            global_step=int(getattr(self, "_training_step", 0)),
            microstep=int(getattr(self, "_target_rng_microstep", 0)),
            stream=int(stream),
        )
        return isolated_target_rng(seed, device=self.device)

    @classmethod
    def from_wan22_pretrained(
        cls,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        model_id: str = "Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        tokenizer_max_len: int = 512,
        load_text_encoder: bool = True,
        proprio_dim: Optional[int] = None,
        redirect_common_files: bool = True,
        video_dit_config: dict[str, Any] | None = None,
        action_dit_config: dict[str, Any] | None = None,
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        mot_checkpoint_mixed_attn: bool = True,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        mot_gqa_implementation: str = "repeat",
        mot_force_flash_attention: bool = False,
        omnigen2_online_text_cache_compatible: bool = False,
        qwen_context_len: int = 128,
        pack_proprio_after_text: bool = False,
    ):
        if video_dit_config is None:
            raise ValueError("`video_dit_config` is required for ImageWAM.from_wan22_pretrained().")
        if "text_dim" not in video_dit_config:
            raise ValueError("`video_dit_config['text_dim']` is required for ImageWAM.")

        components = load_wan22_ti2v_5b_components(
            device=device,
            torch_dtype=torch_dtype,
            model_id=model_id,
            tokenizer_model_id=tokenizer_model_id,
            tokenizer_max_len=tokenizer_max_len,
            redirect_common_files=redirect_common_files,
            dit_config=video_dit_config,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            load_text_encoder=load_text_encoder,
        )

        video_expert = components.dit
        action_expert = ActionDiT.from_pretrained(
            action_dit_config=action_dit_config,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
        )
        if int(action_expert.num_heads) != int(video_expert.num_heads):
            raise ValueError("ActionDiT `num_heads` must match video expert for MoT mixed attention.")
        if int(action_expert.attn_head_dim) != int(video_expert.attn_head_dim):
            raise ValueError("ActionDiT `attn_head_dim` must match video expert for MoT mixed attention.")
        if int(len(action_expert.blocks)) != int(len(video_expert.blocks)):
            raise ValueError("ActionDiT `num_layers` must match video expert.")

        mot = MoT(
            mixtures={"video": video_expert, "action": action_expert},
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
            gqa_implementation=mot_gqa_implementation,
            force_flash_attention=mot_force_flash_attention,
        )

        model = cls(
            video_expert=video_expert,
            action_expert=action_expert,
            mot=mot,
            vae=components.vae,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            text_dim=int(video_dit_config["text_dim"]),
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_train_shift=video_train_shift,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_video=loss_lambda_video,
            loss_lambda_action=loss_lambda_action,
            stack="wan22",
            pack_proprio_after_text=bool(pack_proprio_after_text),
        )
        model.model_paths = {
            "video_dit": components.dit_path,
            "vae": components.vae_path,
            "text_encoder": components.text_encoder_path,
            "tokenizer": components.tokenizer_path,
            "action_dit_backbone": (
                "SKIPPED_PRETRAIN" if skip_dit_load_from_pretrain else action_dit_pretrained_path
            ),
        }
        return model

    @classmethod
    def from_omnigen2_pretrained(
        cls,
        omnigen2_model_path: str,
        omnigen2_vae_path: str,
        qwen_path: str | None,
        action_dit_config: dict[str, Any],
        action_dit_pretrained_path: str | None = None,
        proprio_dim: Optional[int] = None,
        transformer_subfolder: str | None = "transformer",
        vae_subfolder: str | None = "vae",
        load_text_encoder: bool = True,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        mot_checkpoint_mixed_attn: bool = True,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        mot_gqa_implementation: str = "repeat",
        mot_force_flash_attention: bool = False,
        omnigen2_online_text_cache_compatible: bool = False,
        qwen_context_len: int = 128,
        pack_proprio_after_text: bool = False,
    ):
        from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
        from transformers import AutoTokenizer, Qwen2_5_VLModel

        from .action_dit_omnigen2 import ActionDiTOmnigen2
        from .omnigen2_video_expert import OmniGen2VideoExpert

        video_expert = OmniGen2VideoExpert.from_pretrained(
            omnigen2_model_path,
            subfolder=transformer_subfolder,
            torch_dtype=torch_dtype,
        )
        action_cfg = dict(action_dit_config)
        expected_action_shape = {
            "num_layers": len(video_expert.blocks),
            "num_heads": int(video_expert.num_heads),
            "num_kv_heads": int(video_expert.num_kv_heads),
            "attn_head_dim": int(video_expert.attn_head_dim),
        }
        for key, expected_value in expected_action_shape.items():
            if key in action_cfg and int(action_cfg[key]) != int(expected_value):
                logger.warning(
                    "Overriding action_dit_config.%s=%s to match OmniGen2 video expert value %s.",
                    key,
                    action_cfg[key],
                    expected_value,
                )
            action_cfg[key] = expected_value
        action_expert = ActionDiTOmnigen2.from_pretrained(
            action_dit_config=action_cfg,
            action_dit_pretrained_path=action_dit_pretrained_path,
            device=device,
            torch_dtype=torch_dtype,
        )
        mot = MoT(
            mixtures={"video": video_expert, "action": action_expert},
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
            gqa_implementation=mot_gqa_implementation,
            force_flash_attention=mot_force_flash_attention,
        )
        vae = AutoencoderKL.from_pretrained(
            omnigen2_vae_path,
            subfolder=vae_subfolder,
            torch_dtype=torch_dtype,
        )
        tokenizer = None
        text_encoder = None
        if load_text_encoder:
            logger.warning(
                "ImageWAM-OmniGen2 is loading Qwen from `%s`. This follows OmniGen2 official training configs "
                "using upstream Qwen2.5-VL-3B-Instruct. It is not yet confirmed whether the official "
                "inference `mllm/` subfolder should be used instead for this ImageWAM path.",
                qwen_path,
            )
            if qwen_path is None:
                raise ValueError("`qwen_path` is required when `load_text_encoder=True`.")
            tokenizer = AutoTokenizer.from_pretrained(qwen_path)
            tokenizer.padding_side = "right"
            text_encoder = Qwen2_5_VLModel.from_pretrained(qwen_path, torch_dtype=torch_dtype)

        model = cls(
            video_expert=video_expert,
            action_expert=action_expert,
            mot=mot,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            text_dim=2048,
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_train_shift=video_train_shift,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_video=loss_lambda_video,
            loss_lambda_action=loss_lambda_action,
            stack="omnigen2",
            omnigen2_online_text_cache_compatible=bool(omnigen2_online_text_cache_compatible),
            qwen_context_len=int(qwen_context_len),
            pack_proprio_after_text=bool(pack_proprio_after_text),
        )
        model.model_paths = {
            "omnigen2_transformer": omnigen2_model_path,
            "omnigen2_vae": omnigen2_vae_path,
            "qwen": qwen_path,
            "action_dit": action_dit_pretrained_path,
        }
        return model

    @classmethod
    def from_ovis_u1_pretrained(
        cls,
        ovis_u1_model_path: str,
        action_dit_config: dict[str, Any],
        action_dit_pretrained_path: str | None = None,
        proprio_dim: Optional[int] = None,
        load_condition_encoder: bool = False,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        mot_checkpoint_mixed_attn: bool = True,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        mot_gqa_implementation: str = "repeat",
        mot_force_flash_attention: bool = False,
    ):
        from transformers import AutoModelForCausalLM

        from .action_dit_yak import ActionDiTYak
        from .mot import MoT
        from .ovis_u1_video_expert import OvisU1VideoExpert

        ovis_model = AutoModelForCausalLM.from_pretrained(
            ovis_u1_model_path,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
        ).eval()
        if load_condition_encoder:
            ovis_model = ovis_model.to(device=device, dtype=torch_dtype)
        visual_generator = ovis_model.get_visual_generator()
        video_expert = OvisU1VideoExpert.from_visual_generator(visual_generator)

        action_cfg = dict(action_dit_config)
        expected_action_shape = {
            "residual_dim": int(video_expert.hidden_dim),
            "num_heads": int(video_expert.num_heads),
            "num_layers_double": int(video_expert.double_layers),
            "num_layers_single": int(video_expert.single_layers),
        }
        for key, expected_value in expected_action_shape.items():
            if key in action_cfg and int(action_cfg[key]) != int(expected_value):
                logger.warning(
                    "Overriding action_dit_config.%s=%s to match Ovis-U1 Yak value %s.",
                    key,
                    action_cfg[key],
                    expected_value,
                )
            action_cfg[key] = expected_value
        action_expert = ActionDiTYak.from_pretrained(
            action_dit_config=action_cfg,
            action_dit_pretrained_path=action_dit_pretrained_path,
            device=device,
            torch_dtype=torch_dtype,
        )
        mot = MoT(
            mixtures={"video": video_expert, "action": action_expert},
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
            gqa_implementation=mot_gqa_implementation,
            force_flash_attention=mot_force_flash_attention,
        )
        model = cls(
            video_expert=video_expert,
            action_expert=action_expert,
            mot=mot,
            vae=visual_generator.get_vae(),
            text_encoder=None,
            tokenizer=None,
            text_dim=4096,
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_train_shift=video_train_shift,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_video=loss_lambda_video,
            loss_lambda_action=loss_lambda_action,
            stack="ovis_u1",
        )
        object.__setattr__(model, "ovis_condition_encoder", ovis_model if load_condition_encoder else None)
        model.model_paths = {
            "ovis_u1": ovis_u1_model_path,
            "action_dit": action_dit_pretrained_path,
        }
        return model

    @classmethod
    def from_flux2_klein_pretrained(
        cls,
        flux2_model_path: str,
        ae_model_path: str,
        action_dit_config: dict[str, Any],
        action_dit_pretrained_path: str | None = None,
        flux2_src_path: str | None = None,
        variant: str = "klein-base-4b",
        proprio_dim: Optional[int] = None,
        load_text_encoder: bool = False,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        mot_checkpoint_mixed_attn: bool = True,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        mot_gqa_implementation: str = "repeat",
        mot_force_flash_attention: bool = False,
        pack_proprio_after_text: bool = True,
        flux2_lora_config: Optional[dict[str, Any]] = None,
        qwen3_model_spec: str | None = None,
        qwen_context_len: int = 512,
        mask_enabled: bool = False,
        mask_dropout_prob: float = 0.0,
        loss_lambda_mask: float = 0.0,
        target_module_config: Optional[dict[str, Any]] = None,
        geometry_alignment_config: Optional[dict[str, Any]] = None,
        cross_view_fusion_config: Optional[dict[str, Any]] = None,
        geometric_effect_config: Optional[dict[str, Any]] = None,
        full_state_alignment_config: Optional[dict[str, Any]] = None,
        action_conditioned_edit_config: Optional[dict[str, Any]] = None,
    ):
        from safetensors.torch import load_file as load_sft

        from .action_dit_flux2 import ActionDiTFlux2
        from .flux2_imports import ensure_flux2_importable
        from .flux2_video_expert import Flux2VideoExpert
        from .mot import MoT

        ensure_flux2_importable(flux2_src_path)
        from flux2.autoencoder import AutoEncoder, AutoEncoderParams

        key = str(variant).lower().replace("_", "-")
        if key in {"klein-base-4b", "flux.2-klein-base-4b", "4b", "base-4b"}:
            text_dim = 7680
            default_qwen3_model_spec = "Qwen/Qwen3-4B"
        elif key in {"klein-base-9b", "flux.2-klein-base-9b", "9b", "base-9b"}:
            text_dim = 12288
            default_qwen3_model_spec = "Qwen/Qwen3-8B"
        else:
            raise ValueError(f"Unsupported FLUX.2 Klein variant: {variant!r}")

        video_expert = Flux2VideoExpert.from_pretrained(
            flux2_model_path=flux2_model_path,
            variant=key,
            flux2_src_path=flux2_src_path,
            device=device,
            torch_dtype=torch_dtype,
        )
        if mask_enabled:
            video_expert.enable_mask_joint_latents()
        flux2_lora_config = dict(flux2_lora_config or {})
        if bool(flux2_lora_config.get("enabled", False)):
            from .lora import apply_lora_to_linear_suffixes

            target_suffixes = flux2_lora_config.get(
                "target_suffixes",
                [
                    "qkv",
                    "proj",
                    "linear1",
                    "linear2",
                    "img_mlp.0",
                    "img_mlp.2",
                    "txt_mlp.0",
                    "txt_mlp.2",
                ],
            )
            apply_lora_to_linear_suffixes(
                video_expert.transformer,
                target_suffixes=target_suffixes,
                rank=int(flux2_lora_config.get("rank", 16)),
                alpha=float(flux2_lora_config.get("alpha", 16.0)),
                dropout=float(flux2_lora_config.get("dropout", 0.0)),
            )
            video_expert.flux2_lora_enabled = True
            video_expert.flux2_lora_target_suffixes = tuple(str(item) for item in target_suffixes)
        else:
            video_expert.flux2_lora_enabled = False
        action_cfg = dict(action_dit_config)
        expected_action_shape = {
            "num_heads": int(video_expert.num_heads),
            "attn_head_dim": int(video_expert.attn_head_dim),
            "num_layers_double": int(video_expert.double_layers),
            "num_layers_single": int(video_expert.single_layers),
        }
        action_cfg.setdefault("hidden_dim", 1024)
        for key_name, expected_value in expected_action_shape.items():
            if key_name in action_cfg and int(action_cfg[key_name]) != int(expected_value):
                logger.warning(
                    "Overriding action_dit_config.%s=%s to match FLUX.2 value %s.",
                    key_name,
                    action_cfg[key_name],
                    expected_value,
                )
            action_cfg[key_name] = expected_value
        action_expert = ActionDiTFlux2.from_pretrained(
            action_dit_config=action_cfg,
            action_dit_pretrained_path=action_dit_pretrained_path,
            device=device,
            torch_dtype=torch_dtype,
        )
        mot = MoT(
            mixtures={"video": video_expert, "action": action_expert},
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
            gqa_implementation=mot_gqa_implementation,
            force_flash_attention=mot_force_flash_attention,
        )
        with torch.device("meta"):
            ae = AutoEncoder(AutoEncoderParams())
        ae_state = load_sft(str(ae_model_path), device=str(device))
        ae.load_state_dict(ae_state, strict=True, assign=True)
        ae = ae.to(device=device, dtype=torch_dtype).eval()
        if load_text_encoder:
            from types import SimpleNamespace
            from transformers import AutoModelForCausalLM, AutoTokenizer

            model_spec = qwen3_model_spec or default_qwen3_model_spec
            qwen3_model = AutoModelForCausalLM.from_pretrained(
                model_spec,
                torch_dtype=torch_dtype,
            ).to(device).eval()
            text_encoder = SimpleNamespace(
                model=qwen3_model,
                tokenizer=AutoTokenizer.from_pretrained(model_spec),
                max_length=int(qwen_context_len),
            )
        else:
            text_encoder = None

        model = cls(
            video_expert=video_expert,
            action_expert=action_expert,
            mot=mot,
            vae=ae,
            text_encoder=text_encoder,
            tokenizer=None,
            text_dim=text_dim,
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_train_shift=video_train_shift,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_video=loss_lambda_video,
            loss_lambda_action=loss_lambda_action,
            stack="flux2",
            qwen_context_len=int(qwen_context_len),
            pack_proprio_after_text=bool(pack_proprio_after_text),
            mask_enabled=bool(mask_enabled),
            mask_dropout_prob=float(mask_dropout_prob),
            loss_lambda_mask=float(loss_lambda_mask),
            target_module_config=target_module_config,
            geometry_alignment_config=geometry_alignment_config,
            cross_view_fusion_config=cross_view_fusion_config,
            geometric_effect_config=geometric_effect_config,
            full_state_alignment_config=full_state_alignment_config,
            action_conditioned_edit_config=action_conditioned_edit_config,
        )
        model.model_paths = {
            "flux2": flux2_model_path,
            "flux2_src": flux2_src_path,
            "ae": ae_model_path,
            "action_dit": action_dit_pretrained_path,
            "qwen3": qwen3_model_spec or default_qwen3_model_spec,
        }
        model.flux2_qwen3_model_spec = qwen3_model_spec or default_qwen3_model_spec
        model.save_lora_merged = bool(flux2_lora_config.get("save_lora_merged", bool(flux2_lora_config.get("enabled", False))))
        model.save_trainable_only = bool(flux2_lora_config.get("save_trainable_only", False))
        return model

    @classmethod
    def from_dim_pretrained(
        cls,
        dim_model_path: str,
        sana_config_path: str,
        qwen_path: str,
        action_dit_config: dict[str, Any],
        action_dit_pretrained_path: str | None = None,
        proprio_dim: Optional[int] = None,
        max_condition_length: int = 8192,
        with_latents_condition: bool = True,
        load_mllm: bool = True,
        qwen_attn_implementation: str = "flash_attention_2",
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        mot_checkpoint_mixed_attn: bool = True,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        mot_gqa_implementation: str = "repeat",
        mot_force_flash_attention: bool = False,
        pack_proprio_after_text: bool = True,
    ):
        from safetensors.torch import load_file
        from transformers import AutoProcessor

        from .action_dit_sana import ActionDiTSana
        from .dim_video_expert import DimVideoExpert
        from .mot import MoT

        from models.modeling_dim import Qwen2_5_VLForConditionalGeneration
        from models.multimodal.multimodal_projector.builder import build_projector

        video_expert = DimVideoExpert.from_pretrained(
            dim_model_path=dim_model_path,
            sana_config_path=sana_config_path,
            max_condition_length=int(max_condition_length),
            with_latents_condition=bool(with_latents_condition),
            device=device,
            torch_dtype=torch_dtype,
        )
        action_cfg = dict(action_dit_config)
        expected_action_shape = {
            "attn_dim": int(video_expert.hidden_dim),
            "context_dim": int(video_expert.hidden_dim),
            "num_heads": int(video_expert.num_heads),
            "num_layers": len(video_expert.blocks),
        }
        for key, expected_value in expected_action_shape.items():
            if key in action_cfg and int(action_cfg[key]) != int(expected_value):
                logger.warning(
                    "Overriding action_dit_config.%s=%s to match DIM/SANA value %s.",
                    key,
                    action_cfg[key],
                    expected_value,
                )
            action_cfg[key] = expected_value
        action_expert = ActionDiTSana.from_pretrained(
            action_dit_config=action_cfg,
            action_dit_pretrained_path=action_dit_pretrained_path,
            device=device,
            torch_dtype=torch_dtype,
        )
        mot = MoT(
            mixtures={"video": video_expert, "action": action_expert},
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
            gqa_implementation=mot_gqa_implementation,
            force_flash_attention=mot_force_flash_attention,
        )
        processor = AutoProcessor.from_pretrained(qwen_path, padding_side="left")
        processor.tokenizer.padding_side = "left"
        mllm = None
        if load_mllm:
            mllm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                qwen_path,
                torch_dtype=torch_dtype,
                attn_implementation=qwen_attn_implementation,
            ).eval()
            for param in mllm.parameters():
                param.requires_grad = False
        projector = build_projector(proj_in=2048, proj_out=int(video_expert.caption_dim), projector_type="mlp2x_gelu")
        ckpt = os.path.join(dim_model_path, "model.safetensors") if os.path.isdir(dim_model_path) else dim_model_path
        state = load_file(ckpt)
        projector_state = {k[len("projector.") :]: v for k, v in state.items() if k.startswith("projector.")}
        missing, unexpected = projector.load_state_dict(projector_state, strict=False)
        if missing:
            logger.warning("DIM projector missing keys: %s", missing[:20])
        if unexpected:
            logger.warning("DIM projector unexpected keys: %s", unexpected[:20])
        projector = projector.to(device=device, dtype=torch_dtype)

        model = cls(
            video_expert=video_expert,
            action_expert=action_expert,
            mot=mot,
            vae=video_expert.vae,
            text_encoder=mllm,
            tokenizer=processor.tokenizer,
            text_dim=int(video_expert.caption_dim),
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_train_shift=video_train_shift,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_video=loss_lambda_video,
            loss_lambda_action=loss_lambda_action,
            stack="dim",
            pack_proprio_after_text=bool(pack_proprio_after_text),
        )
        model.dim_processor = processor
        model.dim_projector = projector
        model.dim_max_condition_length = int(max_condition_length)
        model.dim_with_latents_condition = bool(with_latents_condition)
        model.model_paths = {
            "dim": dim_model_path,
            "sana_config": sana_config_path,
            "qwen": qwen_path,
            "action_dit": action_dit_pretrained_path,
        }
        return model

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self.mot.to(*args, **kwargs)
        if self.text_encoder is not None:
            if hasattr(self.text_encoder, "to"):
                self.text_encoder.to(*args, **kwargs)
            elif hasattr(self.text_encoder, "model") and hasattr(self.text_encoder.model, "to"):
                self.text_encoder.model.to(*args, **kwargs)
        if hasattr(self, "dim_projector"):
            self.dim_projector.to(*args, **kwargs)
        self.vae.to(*args, **kwargs)
        return self

    @staticmethod
    def _check_resize_height_width(height, width, num_frames):
        if height % 16 != 0:
            height = (height + 15) // 16 * 16
        if width % 16 != 0:
            width = (width + 15) // 16 * 16
        if num_frames % 4 != 1:
            num_frames = (num_frames + 3) // 4 * 4 + 1
        return height, width, num_frames

    @torch.no_grad()
    def encode_prompt(self, prompt: Union[str, Sequence[str]]):
        if self.text_encoder is None or self.tokenizer is None:
            raise ValueError(
                "Prompt encoding requires loaded text encoder/tokenizer. "
                "Set `load_text_encoder=true` or provide precomputed `context/context_mask`."
            )
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device, dtype=torch.bool)
        prompt_emb = self.text_encoder(ids, mask)

        seq_lens = mask.gt(0).sum(dim=1).long()
        for i, v in enumerate(seq_lens):
            prompt_emb[i, v:] = 0
        mask = torch.ones_like(mask)
        return prompt_emb.to(device=self.device), mask

    @staticmethod
    def _scheduler_timestep_to_unit(timestep: torch.Tensor, scheduler) -> torch.Tensor:
        """Convert ImageWAM scheduler timesteps back to Yak's [0, 1] time domain."""
        num_train_timesteps = float(getattr(scheduler, "num_train_timesteps", 1000))
        if num_train_timesteps <= 0:
            raise ValueError(f"`num_train_timesteps` must be positive, got {num_train_timesteps}.")
        return timestep / num_train_timesteps

    def _append_proprio_to_context(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.proprio_encoder is None or proprio is None:
            return context, context_mask
        if proprio.ndim != 2:
            raise ValueError(f"`proprio` must be 2D [B, D], got shape {tuple(proprio.shape)}")
        if self.proprio_dim is None or proprio.shape[1] != self.proprio_dim:
            raise ValueError(
                f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}"
            )
        proprio_token = self.proprio_encoder(
            proprio.to(device=self.device, dtype=context.dtype).unsqueeze(1)
        ).to(dtype=context.dtype)
        if not getattr(self, "pack_proprio_after_text", False):
            proprio_mask = torch.ones((context_mask.shape[0], 1), dtype=torch.bool, device=context_mask.device)
            return (
                torch.cat([context, proprio_token], dim=1),
                torch.cat([context_mask, proprio_mask], dim=1),
            )
        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        if context.shape[:2] != context_mask.shape:
            raise ValueError(
                f"`context/context_mask` leading dims must match, got {tuple(context.shape[:2])} and {tuple(context_mask.shape)}"
            )
        if context.shape[0] != proprio_token.shape[0]:
            raise ValueError(
                f"`proprio` batch size must match context batch size ({context.shape[0]}), got {proprio_token.shape[0]}"
            )

        context_mask = context_mask.to(device=context.device, dtype=torch.bool)
        new_context = context.new_zeros(context.shape[0], context.shape[1] + 1, context.shape[2])


        valid_counts = context_mask.sum(dim=1)
        valid_rank = context_mask.cumsum(dim=1) - 1
        invalid_mask = ~context_mask
        invalid_rank = invalid_mask.cumsum(dim=1) - 1
        target_indices = torch.where(
            context_mask,
            valid_rank,
            valid_counts[:, None] + 1 + invalid_rank,
        )
        new_context.scatter_(
            dim=1,
            index=target_indices[:, :, None].expand(-1, -1, context.shape[2]),
            src=context,
        )
        batch_indices = torch.arange(context.shape[0], device=context.device)
        new_context[batch_indices, valid_counts] = proprio_token[:, 0]
        positions = torch.arange(context.shape[1] + 1, device=context.device)
        new_context_mask = positions[None, :] <= valid_counts[:, None]

        return new_context, new_context_mask

    def _append_proprio_to_context_if_enabled(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor],
        source: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.proprio_encoder is None:
            return context, context_mask
        if proprio is None:
            raise ValueError(f"`{source}` requires `proprio` when `proprio_dim` is enabled.")

        if proprio.ndim == 3:
            proprio = proprio[:, 0, :]
        elif proprio.ndim == 2:
            pass
        elif proprio.ndim == 1:
            proprio = proprio.unsqueeze(0)
        else:
            raise ValueError(
                f"`{source}` `proprio` must be [B,T,D], [B,D], or [D], got shape {tuple(proprio.shape)}"
            )
        if proprio.shape[0] != context.shape[0]:
            raise ValueError(
                f"`{source}` `proprio` batch size must match context batch size "
                f"({context.shape[0]}), got {proprio.shape[0]}"
            )
        if self.proprio_dim is None or proprio.shape[1] != self.proprio_dim:
            raise ValueError(
                f"`{source}` `proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}"
            )
        return self._append_proprio_to_context(
            context=context,
            context_mask=context_mask,
            proprio=proprio.to(device=self.device, dtype=self.torch_dtype),
        )

    def _configure_action_attention_capture(
        self,
        *,
        condition_slice: slice | tuple[int, int] | list[int],
        condition_grid: tuple[int, int],
        prefix_len: int,
        action_len: int,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        capture = getattr(self.mot, "action_attention_capture", None)
        if capture is None or not hasattr(capture, "configure"):
            return
        capture.configure(
            condition_slice=condition_slice,
            condition_grid=condition_grid,
            prefix_len=prefix_len,
            action_len=action_len,
            metadata=metadata or {},
        )

    def _start_action_attention_capture_step(self, step_idx: int) -> None:
        for capture_name in (
            "action_attention_capture",
            "target_attention_capture",
        ):
            capture = getattr(self.mot, capture_name, None)
            if capture is not None and hasattr(capture, "start_step"):
                capture.start_step(int(step_idx))

    @staticmethod
    def _image_tensor_to_pil_list(image: torch.Tensor) -> list[Image.Image]:
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError(f"`image` must be [B,3,H,W], got {tuple(image.shape)}")
        image = image.detach().float().cpu()
        if image.min() < 0:
            image = (image + 1.0) * 0.5
        image = image.clamp(0, 1)
        arr = (image.permute(0, 2, 3, 1).numpy() * 255.0).round().astype("uint8")
        return [Image.fromarray(item) for item in arr]

    def _build_dim_user_labels(self, input_ids: torch.Tensor) -> torch.Tensor:
        tokenizer = self.dim_processor.tokenizer
        im_start_id = tokenizer("<|im_start|>").input_ids[0]
        im_end_id = tokenizer("<|im_end|>").input_ids[0]
        user_id = tokenizer("user").input_ids[0]
        newline_id = tokenizer("\n").input_ids[0]
        labels = torch.full_like(input_ids, -100, dtype=torch.long)
        for b in range(input_ids.shape[0]):
            user_begin, user_end = [], []
            for idx in range(3, input_ids.shape[1]):
                if (
                    input_ids[b, idx - 3] == im_start_id
                    and input_ids[b, idx - 2] == user_id
                    and input_ids[b, idx - 1] == newline_id
                ):
                    user_begin.append(idx)
                if input_ids[b, idx] == im_end_id and len(user_begin) == len(user_end) + 1:
                    user_end.append(idx)
            if len(user_begin) != len(user_end):
                raise ValueError("DIM Qwen user span parse failed: begin/end counts mismatch.")
            for start, end in zip(user_begin, user_end):
                labels[b, start:end] = input_ids[b, start:end]
        return labels

    def _build_dim_messages(self, instruction: str | Sequence[str], image: torch.Tensor):
        pil_images = self._image_tensor_to_pil_list(image)
        if isinstance(instruction, str):
            instructions = [instruction] * len(pil_images)
        else:
            instructions = list(instruction)
        if len(instructions) != len(pil_images):
            raise ValueError(f"Expected {len(pil_images)} DIM instructions, got {len(instructions)}.")
        messages = []
        for img, prompt in zip(pil_images, instructions):
            messages.append(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img},
                            {"type": "text", "text": str(prompt)},
                        ],
                    }
                ]
            )
        return messages

    def _prepare_dim_condition_from_batch(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        if self.text_encoder is None or not hasattr(self, "dim_projector"):
            raise ValueError("DIM online conditioning requires loaded Qwen MLLM and projector.")
        batch = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        with torch.no_grad():
            outputs = self.text_encoder(
                **batch,
                output_hidden_states=True,
                return_dict=True,
            )
            hidden = outputs.hidden_states[-1]
        projected = self.dim_projector(hidden.to(dtype=self.torch_dtype))
        user_labels = self._build_dim_user_labels(batch["input_ids"]).to(projected.device)
        valid = (user_labels != -100) & batch["attention_mask"].to(device=projected.device, dtype=torch.bool)
        max_len = int(getattr(self, "dim_max_condition_length", projected.shape[1]))
        out = projected.new_zeros(projected.shape[0], max_len, projected.shape[-1])
        mask = torch.zeros(projected.shape[0], max_len, device=projected.device, dtype=torch.bool)
        for b in range(projected.shape[0]):
            item = projected[b, valid[b]]
            if item.shape[0] > max_len:
                item = item[-max_len:]
            out[b, : item.shape[0]] = item
            mask[b, : item.shape[0]] = True
        return out, mask

    def _encode_dim_condition_online(
        self,
        instruction: str | Sequence[str],
        image: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        messages = self._build_dim_messages(instruction, image)
        texts = [
            self.dim_processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=False)
            for msg in messages
        ]
        pil_images = [msg[0]["content"][0]["image"] for msg in messages]
        batch = self.dim_processor(
            text=texts,
            images=pil_images,
            padding=True,
            return_tensors="pt",
        )
        return self._prepare_dim_condition_from_batch(batch)

    @torch.no_grad()
    def _encode_dim_image_latents(self, image: torch.Tensor) -> torch.Tensor:
        return self.video_expert.encode_image_latents(image.to(device=self.device, dtype=self.torch_dtype))

    @torch.no_grad()
    def _decode_dim_image_latents(self, latents: torch.Tensor) -> torch.Tensor:
        return self.video_expert.decode_image_latents(latents)

    @torch.no_grad()
    def _encode_video_latents(self, video_tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        z = self.vae.encode(
            video_tensor,
            device=self.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )
        return z

    @torch.no_grad()
    def _encode_input_image_latents_tensor(self, input_image: torch.Tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        image = input_image.to(device=self.device)[0].unsqueeze(1)
        z = self.vae.encode([image], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        if isinstance(z, list):
            z = z[0].unsqueeze(0)
        return z

    def _decode_latents(self, latents, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        video_tensor = self.vae.decode(latents, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        video_tensor = video_tensor.squeeze(0).detach().float().clamp(-1, 1)
        video_tensor = ((video_tensor + 1.0) * 127.5).to(torch.uint8).cpu()
        frames = []
        for t in range(video_tensor.shape[1]):
            frame = video_tensor[:, t].permute(1, 2, 0).numpy()
            frames.append(Image.fromarray(frame))
        return frames

    def build_inputs(self, sample, tiled: bool = False):
        video = sample["video"]
        if "context" not in sample or "context_mask" not in sample:
            raise ValueError(
                "ImageWAM training requires `sample['context']` and `sample['context_mask']`."
            )
        context = sample["context"]
        context_mask = sample["context_mask"]
        proprio = sample.get("proprio", None)
        if video.ndim != 5:
            raise ValueError(f"`sample['video']` must be 5D [B, 3, T, H, W], got shape {tuple(video.shape)}")
        if video.shape[1] != 3:
            raise ValueError(f"`sample['video']` channel dimension must be 3, got shape {tuple(video.shape)}")

        batch_size, _, num_frames, height, width = video.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"Video spatial dims must be multiples of 16, got H={height}, W={width}"
            )
        if num_frames % 4 != 1:
            raise ValueError(f"Video T must satisfy T % 4 == 1, got T={num_frames}")
        if num_frames <= 1:
            raise ValueError(f"Video T must be > 1 for action-conditioned training, got T={num_frames}")

        if "action" not in sample:
            raise ValueError("`sample['action']` is required for ImageWAM training.")

        action = sample["action"]
        if action.ndim != 3:
            raise ValueError(f"`sample['action']` must be 3D [B, T, a_dim], got shape {tuple(action.shape)}")
        action_horizon = int(action.shape[1])
        if action_horizon % (num_frames - 1) != 0:
            raise ValueError(
                f"`sample['action']` temporal dimension must be divisible by video transitions ({num_frames - 1}), got {action_horizon}"
            )

        action_is_pad = sample.get("action_is_pad", None)
        if action_is_pad is not None:
            if action_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['action_is_pad']` must be 2D [B, T], got shape {tuple(action_is_pad.shape)}"
                )
            if action_is_pad.shape[0] != batch_size or action_is_pad.shape[1] != action_horizon:
                raise ValueError(
                    "`sample['action_is_pad']` shape mismatch: "
                    f"got {tuple(action_is_pad.shape)} vs expected ({batch_size}, {action_horizon})"
                )

        action_dim_is_pad = sample.get("action_dim_is_pad", None)
        if action_dim_is_pad is not None:
            if action_dim_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['action_dim_is_pad']` must be 2D [B, D], got shape {tuple(action_dim_is_pad.shape)}"
                )
            if action_dim_is_pad.shape[0] != batch_size or action_dim_is_pad.shape[1] != action.shape[2]:
                raise ValueError(
                    "`sample['action_dim_is_pad']` shape mismatch: "
                    f"got {tuple(action_dim_is_pad.shape)} vs expected ({batch_size}, {action.shape[2]})"
                )

        image_is_pad = sample.get("image_is_pad", None)
        if image_is_pad is not None:
            if image_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['image_is_pad']` must be 2D [B, T], got shape {tuple(image_is_pad.shape)}"
                )
            if image_is_pad.shape[0] != batch_size or image_is_pad.shape[1] != num_frames:
                raise ValueError(
                    "`sample['image_is_pad']` shape mismatch: "
                    f"got {tuple(image_is_pad.shape)} vs expected ({batch_size}, {num_frames})"
                )

        input_video = video.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        input_latents = self._encode_video_latents(input_video, tiled=tiled)

        first_frame_latents = None
        fuse_flag = False
        if getattr(self.video_expert, "fuse_vae_embedding_in_latents", False):
            first_frame_latents = input_latents[:, :, 0:1]
            fuse_flag = True

        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if self.proprio_encoder is not None:
            if proprio is None:
                raise ValueError("`sample['proprio']` is required when `proprio_dim` is enabled.")
            if proprio.ndim != 3:
                raise ValueError(f"`sample['proprio']` must be 3D [B, T, d], got shape {tuple(proprio.shape)}")
            if proprio.shape[2] != self.proprio_dim:
                raise ValueError(
                    f"`sample['proprio']` last dim must be {self.proprio_dim}, got {proprio.shape[2]}"
                )
            proprio = proprio[:, 0, :] # [B, D]
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio.to(device=self.device, dtype=self.torch_dtype),
            )
        action = action.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)

        if action_is_pad is not None:
            action_is_pad = action_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if action_dim_is_pad is not None:
            action_dim_is_pad = action_dim_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if image_is_pad is not None:
            image_is_pad = image_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)

        return {
            "context": context,
            "context_mask": context_mask,
            "input_latents": input_latents,
            "first_frame_latents": first_frame_latents,
            "fuse_vae_embedding_in_latents": fuse_flag,
            "action": action,
            "action_is_pad": action_is_pad,
            "action_dim_is_pad": action_dim_is_pad,
            "image_is_pad": image_is_pad,
        }

    @torch.no_grad()
    def _encode_omnigen2_image_latents(self, image: torch.Tensor) -> torch.Tensor:
        image = image.to(device=self.device, dtype=getattr(self.vae, "dtype", self.torch_dtype), non_blocking=True)
        latent = self.vae.encode(image).latent_dist.sample()
        if getattr(self.vae.config, "shift_factor", None) is not None:
            latent = latent - self.vae.config.shift_factor
        if getattr(self.vae.config, "scaling_factor", None) is not None:
            latent = latent * self.vae.config.scaling_factor
        return latent.to(dtype=self.torch_dtype)

    @torch.no_grad()
    def _decode_omnigen2_image_latents(self, latents: torch.Tensor) -> torch.Tensor:
        z = latents.to(device=self.device, dtype=getattr(self.vae, "dtype", self.torch_dtype))
        if getattr(self.vae.config, "scaling_factor", None) is not None:
            z = z / self.vae.config.scaling_factor
        if getattr(self.vae.config, "shift_factor", None) is not None:
            z = z + self.vae.config.shift_factor
        decoded = self.vae.decode(z)
        image = decoded.sample if hasattr(decoded, "sample") else decoded[0]
        return image.detach().float().clamp(-1, 1)

    @torch.no_grad()
    def _encode_omnigen2_text(self, sample) -> tuple[torch.Tensor, torch.Tensor]:
        if "text_hidden_states" in sample and "text_attention_mask" in sample:
            return (
                sample["text_hidden_states"].to(device=self.device, dtype=self.torch_dtype, non_blocking=True),
                sample["text_attention_mask"].to(device=self.device, dtype=torch.bool, non_blocking=True),
            )
        if "text_ids" in sample and "text_mask" in sample:
            text_ids = sample["text_ids"].to(device=self.device, non_blocking=True)
            text_mask = sample["text_mask"].to(device=self.device, dtype=torch.bool, non_blocking=True)
        else:
            if self.text_encoder is None or self.tokenizer is None:
                raise ValueError(
                    "OmniGen2 stack needs precomputed text_hidden_states/text_attention_mask "
                    "or a loaded Qwen tokenizer/text_encoder."
                )
            instruction = sample.get("instruction")
            if instruction is None:
                raise ValueError("OmniGen2 stack sample must include `instruction` when text is not precomputed.")
            if self.omnigen2_online_text_cache_compatible:
                encoded = self.tokenizer(
                    instruction,
                    padding="max_length",
                    truncation=True,
                    max_length=self.qwen_context_len,
                    return_tensors="pt",
                )
            else:
                encoded = self.tokenizer(
                    instruction,
                    padding=True,
                    return_tensors="pt",
                )
            text_ids = encoded.input_ids.to(self.device)
            text_mask = encoded.attention_mask.to(self.device, dtype=torch.bool)
        text_hidden_states = self.text_encoder(
            input_ids=text_ids,
            attention_mask=text_mask,
            output_hidden_states=False,
        ).last_hidden_state
        return text_hidden_states.to(dtype=self.torch_dtype), text_mask

    @torch.no_grad()
    def _prepare_omnigen2_infer_text(
        self,
        prompt: Optional[str],
        context: Optional[torch.Tensor],
        context_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")
        if use_prompt:
            return self._encode_omnigen2_text({"instruction": [prompt]})
        if context is None or context_mask is None:
            raise ValueError("`context` and `context_mask` must be both provided together.")
        if context.ndim == 2:
            context = context.unsqueeze(0)
        if context_mask.ndim == 1:
            context_mask = context_mask.unsqueeze(0)
        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        return (
            context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True),
            context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True),
        )

    def build_inputs_omnigen2(self, sample, tiled: bool = False):
        debug_forward = (
            int(os.environ.get("IMAGEWAM_DEBUG_OMNIGEN2_FORWARD_EVERY", "0") or "0") > 0
            or float(os.environ.get("IMAGEWAM_DEBUG_OMNIGEN2_FORWARD_THRESHOLD", "0") or "0") > 0
        )
        build_profile: list[tuple[str, float]] = []

        def _sync_and_mark(name: str, start_time: float) -> float:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            now = time.perf_counter()
            build_profile.append((name, now - start_time))
            return now

        t0 = time.perf_counter()
        video = sample.get("video")
        if "target_latent" in sample:
            target_latent = sample["target_latent"].to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        else:
            next_frame = sample.get("next_frame", sample.get("target_image"))
            if next_frame is None and video is not None:
                if video.ndim != 5:
                    raise ValueError(f"`sample['video']` must be [B,C,T,H,W], got {tuple(video.shape)}")
                next_frame = video[:, :, -1]
            if next_frame is None:
                raise ValueError("OmniGen2 stack sample requires `next_frame`, `target_image`, `video`, or `target_latent`.")
            target_latent = self._encode_omnigen2_image_latents(next_frame)
        if debug_forward:
            t0 = _sync_and_mark("build.target_latent", t0)

        if "ref_image_latents" in sample:
            ref_image_latents = sample["ref_image_latents"]
            if isinstance(ref_image_latents, torch.Tensor):
                ref_image_latents = ref_image_latents.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        else:
            current_frame = sample.get("current_frame", sample.get("input_image"))
            if current_frame is None and video is not None:
                if video.ndim != 5:
                    raise ValueError(f"`sample['video']` must be [B,C,T,H,W], got {tuple(video.shape)}")
                current_frame = video[:, :, 0]
            if current_frame is None:
                raise ValueError("OmniGen2 stack sample requires `current_frame`, `input_image`, `video`, or `ref_image_latents`.")
            ref_image_latents = self._encode_omnigen2_image_latents(current_frame)
        if debug_forward:
            t0 = _sync_and_mark("build.ref_latent", t0)

        text_hidden_states, text_attention_mask = self._encode_omnigen2_text(sample)
        if self.proprio_encoder is not None:
            text_hidden_states, text_attention_mask = self._append_proprio_to_context_if_enabled(
                context=text_hidden_states,
                context_mask=text_attention_mask,
                proprio=sample.get("proprio"),
                source="OmniGen2 training sample",
            )
        if debug_forward:
            t0 = _sync_and_mark("build.text_to_device", t0)
        action = sample["action"].to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        action_is_pad = sample.get("action_is_pad")
        if action_is_pad is not None:
            action_is_pad = action_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        action_dim_is_pad = sample.get("action_dim_is_pad")
        if action_dim_is_pad is not None:
            action_dim_is_pad = action_dim_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if debug_forward:
            _sync_and_mark("build.action_to_device", t0)
            self._last_omnigen2_build_profile = build_profile
        return {
            "target_latent": target_latent,
            "ref_image_latents": ref_image_latents,
            "text_hidden_states": text_hidden_states,
            "text_attention_mask": text_attention_mask,
            "action": action,
            "action_is_pad": action_is_pad,
            "action_dim_is_pad": action_dim_is_pad,
        }

    @torch.no_grad()
    def _encode_ovis_u1_image_tokens(
        self,
        image: torch.Tensor,
        *,
        time_value: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from .ovis_u1_video_expert import OvisU1VideoExpert

        image = image.to(device=self.device, dtype=getattr(self.vae, "dtype", self.torch_dtype), non_blocking=True)
        latent = self.vae.encode(image).latent_dist.sample()
        if getattr(self.vae.config, "shift_factor", None) is not None:
            latent = latent - self.vae.config.shift_factor
        if getattr(self.vae.config, "scaling_factor", None) is not None:
            latent = latent * self.vae.config.scaling_factor
        latent = latent.to(dtype=self.torch_dtype)
        tokens = OvisU1VideoExpert.pack_latents(latent)
        _, _, latent_h, latent_w = latent.shape
        ids = OvisU1VideoExpert.build_img_ids(
            batch_size=int(latent.shape[0]),
            token_height=latent_h // 2,
            token_width=latent_w // 2,
            time_value=float(time_value),
            device=latent.device,
            dtype=latent.dtype,
        )
        return tokens, ids

    @torch.no_grad()
    def _decode_ovis_u1_image_tokens(self, tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
        latent_h = 2 * ((int(height) + 15) // 16)
        latent_w = 2 * ((int(width) + 15) // 16)
        latents = rearrange(
            tokens,
            "b (h w) (c ph pw) -> b c (h ph) (w pw)",
            h=latent_h // 2,
            w=latent_w // 2,
            ph=2,
            pw=2,
        )
        z = latents.to(device=self.device, dtype=getattr(self.vae, "dtype", self.torch_dtype))
        if getattr(self.vae.config, "scaling_factor", None) is not None:
            z = z / self.vae.config.scaling_factor
        if getattr(self.vae.config, "shift_factor", None) is not None:
            z = z + self.vae.config.shift_factor
        image = self.vae.decode(z, return_dict=False)[0]
        return image.detach().float().clamp(-1, 1)

    @torch.no_grad()
    def _prepare_ovis_u1_vlm_image_tensors(
        self,
        image: torch.Tensor,
        visual_tokenizer,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        if image.ndim == 3:
            image = image.unsqueeze(0)
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError(f"`image` must be [B,3,H,W] or [3,H,W], got {tuple(image.shape)}")
        image = image.to(device=visual_tokenizer.device, dtype=torch.float32, non_blocking=True)
        if image.min() < 0:
            image = (image + 1.0) * 0.5
        image = image.clamp(0, 1)

        patch_size = int(visual_tokenizer.image_processor.patch_size)
        temporal_patch_size = int(visual_tokenizer.image_processor.temporal_patch_size)
        if temporal_patch_size != 1:
            raise ValueError("Ovis-U1 tensor online condition path currently expects temporal_patch_size=1.")
        hidden_stride = int(visual_tokenizer.image_processor.hidden_stride)
        min_pixels = int(visual_tokenizer.image_processor.min_pixels)
        max_pixels = int(visual_tokenizer.image_processor.max_pixels)
        _, _, height, width = image.shape
        resized_height, resized_width = visual_tokenizer.smart_resize(
            int(height),
            int(width),
            factor=patch_size * hidden_stride,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        image = F.interpolate(
            image,
            size=(int(resized_height), int(resized_width)),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).clamp(0, 1)

        mean = torch.tensor(
            visual_tokenizer.image_processor.image_mean,
            device=image.device,
            dtype=image.dtype,
        ).view(1, 3, 1, 1)
        std = torch.tensor(
            visual_tokenizer.image_processor.image_std,
            device=image.device,
            dtype=image.dtype,
        ).view(1, 3, 1, 1)
        image = (image - mean) / std

        batch_size, channel, resized_height, resized_width = image.shape
        grid_h = resized_height // patch_size
        grid_w = resized_width // patch_size
        if grid_h % hidden_stride != 0 or grid_w % hidden_stride != 0:
            raise ValueError(
                "Ovis-U1 VLM resized grid must be divisible by hidden_stride, "
                f"got grid=({grid_h},{grid_w}) hidden_stride={hidden_stride}."
            )
        patches = image.reshape(
            batch_size,
            channel,
            grid_h // hidden_stride,
            hidden_stride,
            patch_size,
            grid_w // hidden_stride,
            hidden_stride,
            patch_size,
        )
        patches = patches.permute(0, 2, 5, 3, 6, 1, 4, 7).contiguous()
        flatten_patches = patches.reshape(batch_size * grid_h * grid_w, channel * patch_size * patch_size)
        grid_thws = torch.tensor(
            [[1, grid_h, grid_w]],
            device=image.device,
            dtype=torch.long,
        ).repeat(batch_size, 1)
        return flatten_patches, grid_thws, int(resized_height), int(resized_width)

    @torch.no_grad()
    def _encode_ovis_u1_condition_online(
        self,
        prompt: str | Sequence[str],
        image: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        condition_encoder = getattr(self, "ovis_condition_encoder", None)
        if condition_encoder is None:
            raise ValueError(
                "Ovis-U1 online condition encoding requires `load_condition_encoder=true`. "
                "Otherwise provide precomputed `text_hidden_states`/`text_attention_mask`."
            )
        if image.ndim == 3:
            batch_size = 1
        elif image.ndim == 4:
            batch_size = int(image.shape[0])
        else:
            raise ValueError(f"`image` must be [B,3,H,W] or [3,H,W], got {tuple(image.shape)}")
        if isinstance(prompt, str):
            prompts = [prompt] * batch_size
        elif isinstance(prompt, Sequence):
            prompts = list(prompt)
            if len(prompts) != batch_size:
                raise ValueError(f"Expected {batch_size} prompts, got {len(prompts)}.")
        else:
            raise ValueError(f"`prompt` must be str or sequence of str, got {type(prompt)}")
        text_tokenizer = condition_encoder.get_text_tokenizer()
        visual_tokenizer = condition_encoder.get_visual_tokenizer()
        pixel_values, grid_thws, _, _ = self._prepare_ovis_u1_vlm_image_tensors(
            image,
            visual_tokenizer,
        )
        prefix_ids = text_tokenizer(
            "<|im_start|>user\n",
            add_special_tokens=False,
            return_tensors="pt",
        ).input_ids.to(device=self.device)
        suffix_texts = ["\n" + str(item).strip() + "<|im_end|>\n" for item in prompts]
        suffix = text_tokenizer(
            suffix_texts,
            add_special_tokens=False,
            padding=True,
            return_tensors="pt",
        )
        model_device = getattr(condition_encoder, "device", next(condition_encoder.parameters()).device)
        prefix_ids = prefix_ids.to(device=model_device).expand(batch_size, -1)
        image_placeholders = torch.tensor(
            visual_tokenizer.construct_image_placeholders((1, 1)),
            device=model_device,
            dtype=torch.long,
        ).unsqueeze(0).expand(batch_size, -1)
        suffix_ids = suffix.input_ids.to(device=model_device)
        suffix_mask = suffix.attention_mask.to(device=model_device, dtype=torch.bool)
        input_ids = torch.cat([prefix_ids, image_placeholders, suffix_ids], dim=1)
        attention_mask = torch.cat(
            [
                torch.ones_like(prefix_ids, dtype=torch.bool),
                torch.ones_like(image_placeholders, dtype=torch.bool),
                suffix_mask,
            ],
            dim=1,
        )
        pixel_values = pixel_values.to(
            device=visual_tokenizer.device,
            dtype=getattr(visual_tokenizer, "dtype", self.torch_dtype),
        )
        grid_thws = grid_thws.to(device=visual_tokenizer.device)
        _, inputs_embeds, labels, merged_attention_mask, _ = condition_encoder.merge_multimodal(
            text_input_ids=input_ids,
            text_attention_masks=attention_mask,
            text_labels=None,
            pixel_values=pixel_values,
            grid_thws=grid_thws,
            left_padding=True,
        )
        inputs_embeds = inputs_embeds.detach()
        torch.cuda.empty_cache()
        llm = condition_encoder.get_llm()
        llm_device = llm.device
        outputs = llm(
            inputs_embeds=inputs_embeds.to(llm_device),
            labels=labels.to(llm_device),
            attention_mask=merged_attention_mask.to(llm_device),
            output_hidden_states=True,
        )
        text_hidden_states = torch.cat([outputs.hidden_states[-1], outputs.hidden_states[-2]], dim=-1).to(
            device=self.device,
            dtype=self.torch_dtype,
        )
        text_attention_mask = merged_attention_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        return text_hidden_states, text_attention_mask

    @torch.no_grad()
    def _encode_ovis_u1_text(self, sample, condition_image: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        cached_text_hidden_states = sample.get("text_hidden_states")
        if cached_text_hidden_states is not None:
            text_hidden_states = cached_text_hidden_states.to(
                device=self.device,
                dtype=self.torch_dtype,
                non_blocking=True,
            )
            text_attention_mask = sample.get("text_attention_mask")
            if text_attention_mask is None:
                text_attention_mask = torch.ones(
                    text_hidden_states.shape[:2],
                    device=self.device,
                    dtype=torch.bool,
                )
            else:
                text_attention_mask = text_attention_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
            return text_hidden_states, text_attention_mask
        instruction = sample.get("instruction")
        if instruction is None:
            instruction = sample.get("prompt")
        if instruction is None:
            instruction = sample.get("task")
        if instruction is not None:
            if condition_image is None:
                raise ValueError("Ovis-U1 online condition encoding requires the condition/input image.")
            return self._encode_ovis_u1_condition_online(instruction, condition_image)
        raise ValueError(
            "Ovis-U1 training currently requires precomputed `text_hidden_states` "
            "from OvisU1.generate_condition(), or `instruction`/`prompt` with `load_condition_encoder=true`. "
            f"Available sample keys: {sorted(sample.keys())}"
        )

    @torch.no_grad()
    def _prepare_ovis_u1_infer_text(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        context: Optional[torch.Tensor],
        context_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")
        if use_prompt:
            return self._encode_ovis_u1_condition_online(prompt, input_image)
        if context is None or context_mask is None:
            raise ValueError("`context` and `context_mask` must be both provided together.")
        if context.ndim == 2:
            context = context.unsqueeze(0)
        if context_mask.ndim == 1:
            context_mask = context_mask.unsqueeze(0)
        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        return (
            context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True),
            context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True),
        )

    def build_inputs_ovis_u1(self, sample, tiled: bool = False):
        video = sample.get("video")
        condition_image = None
        if "target_latent" in sample and "target_img_ids" in sample:
            target_tokens = sample["target_latent"].to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            target_img_ids = sample["target_img_ids"].to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        else:
            next_frame = sample.get("next_frame", sample.get("target_image"))
            if next_frame is None and video is not None:
                if video.ndim != 5:
                    raise ValueError(f"`sample['video']` must be [B,C,T,H,W], got {tuple(video.shape)}")
                next_frame = video[:, :, -1]
            if next_frame is None:
                raise ValueError("Ovis-U1 stack sample requires `next_frame`, `target_image`, or target token fields.")
            target_tokens, target_img_ids = self._encode_ovis_u1_image_tokens(next_frame, time_value=0.0)

        if "ref_image_latents" in sample and "ref_img_ids" in sample:
            ref_tokens = sample["ref_image_latents"].to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            ref_img_ids = sample["ref_img_ids"].to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        else:
            current_frame = sample.get("current_frame", sample.get("input_image"))
            if current_frame is None and video is not None:
                if video.ndim != 5:
                    raise ValueError(f"`sample['video']` must be [B,C,T,H,W], got {tuple(video.shape)}")
                current_frame = video[:, :, 0]
            if current_frame is None:
                raise ValueError("Ovis-U1 stack sample requires `current_frame`, `input_image`, or ref token fields.")
            condition_image = current_frame
            ref_tokens, ref_img_ids = self._encode_ovis_u1_image_tokens(current_frame, time_value=1.0)

        if condition_image is None:
            condition_image = sample.get("current_frame", sample.get("input_image"))
            if condition_image is None and video is not None:
                condition_image = video[:, :, 0]
        text_hidden_states, text_attention_mask = self._encode_ovis_u1_text(sample, condition_image=condition_image)
        if self.proprio_encoder is not None:
            text_hidden_states, text_attention_mask = self._append_proprio_to_context_if_enabled(
                context=text_hidden_states,
                context_mask=text_attention_mask,
                proprio=sample.get("proprio"),
                source="Ovis-U1 training sample",
            )
        action = sample["action"].to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        action_is_pad = sample.get("action_is_pad")
        if action_is_pad is not None:
            action_is_pad = action_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        action_dim_is_pad = sample.get("action_dim_is_pad")
        if action_dim_is_pad is not None:
            action_dim_is_pad = action_dim_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        return {
            "target_latent": target_tokens,
            "target_img_ids": target_img_ids,
            "ref_image_latents": ref_tokens,
            "ref_img_ids": ref_img_ids,
            "text_hidden_states": text_hidden_states,
            "text_attention_mask": text_attention_mask,
            "action": action,
            "action_is_pad": action_is_pad,
            "action_dim_is_pad": action_dim_is_pad,
        }

    @torch.no_grad()
    def _encode_flux2_image_tokens(
        self,
        image: torch.Tensor,
        *,
        time_value: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from .flux2_video_expert import Flux2VideoExpert

        if image.ndim == 3:
            image = image.unsqueeze(0)
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError(f"`image` must be [B,3,H,W] or [3,H,W], got {tuple(image.shape)}")
        if image.shape[-2] % 16 != 0 or image.shape[-1] % 16 != 0:
            raise ValueError(f"FLUX.2 image spatial dims must be multiples of 16, got {tuple(image.shape[-2:])}")
        image = image.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        latents = self.vae.encode(image).to(dtype=self.torch_dtype)
        tokens = Flux2VideoExpert.pack_latents(latents)
        _, _, latent_h, latent_w = latents.shape
        ids = Flux2VideoExpert.build_img_ids(
            batch_size=int(latents.shape[0]),
            token_height=int(latent_h),
            token_width=int(latent_w),
            time_value=float(time_value),
            device=tokens.device,
            dtype=tokens.dtype,
        )
        return tokens, ids

    @torch.no_grad()
    def _decode_flux2_image_tokens(self, tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
        from .flux2_video_expert import Flux2VideoExpert

        latent_h = int(height) // 16
        latent_w = int(width) // 16
        latents = Flux2VideoExpert.unpack_latents(tokens, latent_h, latent_w)
        image = self.vae.decode(latents.to(device=self.device, dtype=self.torch_dtype))
        return image.detach().float().clamp(-1, 1)

    def _prepare_flux2_mask_image(
        self,
        mask: Optional[torch.Tensor],
        reference_image: torch.Tensor,
    ) -> torch.Tensor:
        if reference_image.ndim == 3:
            reference_image = reference_image.unsqueeze(0)
        if mask is None:
            return reference_image.new_full(reference_image.shape, -1.0)
        if mask.ndim == 3:
            mask = mask.unsqueeze(0)
        if mask.ndim != 4 or mask.shape[0] != reference_image.shape[0]:
            raise ValueError(
                f"Mask must be [B,1|3,H,W] and align with image {tuple(reference_image.shape)}, got {tuple(mask.shape)}"
            )
        if mask.shape[1] == 1:
            mask = mask.expand(-1, 3, -1, -1)
        elif mask.shape[1] != 3:
            raise ValueError(f"Mask channel count must be 1 or 3, got {mask.shape[1]}.")
        if tuple(mask.shape[-2:]) != tuple(reference_image.shape[-2:]):
            mask = F.interpolate(mask.float(), size=reference_image.shape[-2:], mode="nearest")
        mask = mask.to(device=reference_image.device, dtype=reference_image.dtype)
        if mask.numel() and float(mask.min().item()) >= 0.0:
            mask = mask.mul(2.0).sub(1.0)
        return mask.clamp(-1.0, 1.0)

    def _encode_flux2_joint_tokens(
        self,
        image: torch.Tensor,
        mask: Optional[torch.Tensor],
        *,
        time_value: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rgb_tokens, image_ids = self._encode_flux2_image_tokens(image, time_value=time_value)
        if not self.mask_enabled:
            return rgb_tokens, image_ids
        mask_image = self._prepare_flux2_mask_image(mask, image)
        mask_tokens, mask_ids = self._encode_flux2_image_tokens(mask_image, time_value=time_value)
        if tuple(mask_tokens.shape[:2]) != tuple(rgb_tokens.shape[:2]) or not torch.equal(mask_ids, image_ids):
            raise ValueError("RGB and mask FLUX.2 tokens are not spatially aligned.")
        return torch.cat([rgb_tokens, mask_tokens], dim=-1), image_ids

    def _get_flux2_training_masks(
        self,
        sample: dict[str, Any],
        current_frame: torch.Tensor,
        target_frame: torch.Tensor,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not self.mask_enabled:
            return None, None, None
        current_mask = sample.get("current_mask")
        target_mask = sample.get("target_mask")
        mask_video = sample.get("mask_video")
        if mask_video is not None:
            if mask_video.ndim != 5 or mask_video.shape[2] < 2:
                raise ValueError(f"`mask_video` must be [B,3,T,H,W] with T>=2, got {tuple(mask_video.shape)}")
            current_mask = mask_video[:, :, 0]
            target_mask = mask_video[:, :, -1]
        if target_mask is None:
            raise ValueError("Mask-enabled FLUX.2 training requires `target_mask` or `mask_video`.")
        current_mask = self._prepare_flux2_mask_image(current_mask, current_frame)
        target_mask = self._prepare_flux2_mask_image(target_mask, target_frame)

        if self.training and self.mask_dropout_prob > 0.0:


            if self.mask_dropout_prob >= 1.0:
                drop = torch.ones(
                    current_mask.shape[0],
                    device=current_mask.device,
                    dtype=torch.bool,
                )
            else:


                with self._mask_rng_context(stream=0):
                    drop = torch.rand(
                        current_mask.shape[0],
                        device=current_mask.device,
                    ) < self.mask_dropout_prob
            current_mask = torch.where(
                drop[:, None, None, None],
                torch.full_like(current_mask, -1.0),
                current_mask,
            )


        target_valid = self._flux2_mask_view_validity_map(
            sample,
            reference_image=target_frame,
            time_index=-1,
        )
        if target_valid is None:
            target_valid = sample.get("target_mask_valid")
        if target_valid is None and sample.get("mask_valid") is not None:
            target_valid = sample["mask_valid"]
            if target_valid.ndim >= 2:
                target_valid = target_valid[..., -1]
        if target_valid is None:
            target_valid = torch.ones(target_mask.shape[0], dtype=torch.bool, device=target_mask.device)
        else:
            target_valid = target_valid.to(device=target_mask.device, dtype=torch.bool)
            if target_valid.ndim == 1:
                target_valid = target_valid.reshape(target_mask.shape[0])
            elif target_valid.ndim != 4 or tuple(target_valid.shape[:2]) != (
                target_mask.shape[0],
                1,
            ):
                raise ValueError(
                    "Mask loss validity must be [B] or a spatial [B,1,H,W] map; "
                    f"got {tuple(target_valid.shape)}."
                )
        return current_mask, target_mask, target_valid

    @staticmethod
    def _flux2_mask_view_validity_map(
        sample: dict[str, Any],
        *,
        reference_image: torch.Tensor,
        time_index: int,
    ) -> Optional[torch.Tensor]:
        """Compose per-camera annotation validity into the RGB mosaic layout."""

        per_view_masks = sample.get("target_masks")
        per_view_valid = sample.get("target_mask_valid")
        if per_view_masks is None or per_view_valid is None:
            return None
        if reference_image.ndim != 4:
            raise ValueError(
                "Mask validity composition requires reference_image [B,C,H,W], "
                f"got {tuple(reference_image.shape)}."
            )
        if per_view_masks.ndim == 6:
            per_view_masks = per_view_masks[:, :, time_index]
        if per_view_valid.ndim == 3:
            per_view_valid = per_view_valid[:, :, time_index]
        if per_view_masks.ndim != 5 or per_view_masks.shape[2] != 1:
            raise ValueError(
                "target_masks must be [B,V,T,1,H,W] or [B,V,1,H,W] for "
                f"mask validity composition, got {tuple(per_view_masks.shape)}."
            )
        if per_view_valid.ndim != 2 or tuple(per_view_valid.shape) != tuple(
            per_view_masks.shape[:2]
        ):
            raise ValueError(
                "target_mask_valid must align with target_masks as [B,V,T] or "
                f"[B,V], got {tuple(per_view_valid.shape)} and "
                f"{tuple(per_view_masks.shape)}."
            )
        batch, views, _, view_height, view_width = per_view_masks.shape
        if batch != reference_image.shape[0]:
            raise ValueError(
                "target_masks batch does not match the RGB mosaic: "
                f"{batch} != {reference_image.shape[0]}."
            )
        tiles = per_view_valid.to(dtype=torch.bool)[..., None, None, None].expand(
            batch,
            views,
            1,
            view_height,
            view_width,
        )
        image_height, image_width = reference_image.shape[-2:]
        if views == 1:
            validity = tiles[:, 0]
        elif image_height == view_height and image_width == views * view_width:
            validity = torch.cat([tiles[:, index] for index in range(views)], dim=-1)
        elif image_height == views * view_height and image_width == view_width:
            validity = torch.cat([tiles[:, index] for index in range(views)], dim=-2)
        elif views == 3 and (image_height, image_width) in {
            (288, 256),
            (384, 320),
        }:


            if image_height % 3 or image_width % 2:
                raise ValueError(
                    "RoboTwin mask validity requires a canvas divisible into "
                    f"a 3x2 T-layout, got {image_height}x{image_width}."
                )
            top_height = 2 * image_height // 3
            half_width = image_width // 2
            validity = torch.empty(
                (batch, 1, image_height, image_width),
                device=tiles.device,
                dtype=torch.bool,
            )
            validity[:, :, :top_height, :] = per_view_valid[:, 0, None, None, None]
            validity[:, :, top_height:, :half_width] = per_view_valid[
                :, 1, None, None, None
            ]
            validity[:, :, top_height:, half_width:] = per_view_valid[
                :, 2, None, None, None
            ]
        else:
            raise ValueError(
                "Cannot infer the camera mosaic used by Mask-ImageWAM from "
                f"reference={image_height}x{image_width}, views={views}, "
                f"per_view={view_height}x{view_width}. Provide an explicit "
                "aligned mask-loss validity map before enabling this layout."
            )
        return validity.to(device=reference_image.device, dtype=torch.bool)

    @staticmethod
    def _flux2_mask_flow_loss(
        pred_mask: torch.Tensor,
        target_mask: torch.Tensor,
        target_valid: torch.Tensor,
        video_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Flow-matching mask loss with sample- or spatial-valid supervision."""

        if pred_mask.shape != target_mask.shape or pred_mask.ndim != 3:
            raise ValueError(
                "Mask flow tensors must align as [B,N,D], got "
                f"{tuple(pred_mask.shape)} and {tuple(target_mask.shape)}."
            )
        batch, tokens, _ = pred_mask.shape
        per_token = F.mse_loss(
            pred_mask.float(), target_mask.float(), reduction="none"
        ).mean(dim=-1)
        target_valid = target_valid.to(device=pred_mask.device, dtype=torch.bool)
        if target_valid.ndim == 1:
            if target_valid.shape[0] != batch:
                raise ValueError(
                    f"Sample mask validity must be [B], got {tuple(target_valid.shape)}."
                )
            per_sample = per_token.mean(dim=1)
            sample_valid = target_valid
        elif target_valid.ndim == 4:
            if tuple(target_valid.shape[:2]) != (batch, 1):
                raise ValueError(
                    "Spatial mask validity must be [B,1,H,W], got "
                    f"{tuple(target_valid.shape)}."
                )
            height, width = target_valid.shape[-2:]
            if height % 16 != 0 or width % 16 != 0:
                raise ValueError(
                    "FLUX.2 spatial mask validity dimensions must be multiples "
                    f"of 16, got {height}x{width}."
                )
            token_height, token_width = height // 16, width // 16
            if token_height * token_width != tokens:
                raise ValueError(
                    "Spatial mask validity does not align with FLUX.2 tokens: "
                    f"{token_height}*{token_width} != {tokens}."
                )
            token_valid = F.interpolate(
                target_valid.float(),
                size=(token_height, token_width),
                mode="nearest",
            ).flatten(1).to(dtype=torch.bool)
            valid_count = token_valid.sum(dim=1)
            per_sample = (
                per_token * token_valid.to(dtype=per_token.dtype)
            ).sum(dim=1) / valid_count.clamp_min(1).to(dtype=per_token.dtype)
            sample_valid = valid_count > 0
        else:
            raise ValueError(
                "Mask loss validity must be [B] or [B,1,H,W], got "
                f"{tuple(target_valid.shape)}."
            )
        if not bool(sample_valid.any().item()):
            return pred_mask.float().sum() * 0.0
        selected = per_sample[sample_valid]
        if video_weight.ndim == 0:
            return selected.mean() * video_weight
        weights = video_weight.to(device=selected.device, dtype=selected.dtype)
        if weights.numel() != batch:
            raise ValueError(
                f"video_weight must be scalar or [B], got {tuple(video_weight.shape)}."
            )
        return (selected * weights.reshape(batch)[sample_valid]).mean()

    def _sample_flux2_training_noise(self, target_latent: torch.Tensor) -> torch.Tensor:
        """Sample joint RGB-mask noise without perturbing the RGB control RNG."""

        if not self.mask_enabled:
            return torch.randn_like(target_latent)
        rgb_channels = int(self.video_expert.rgb_latent_channels)
        if target_latent.ndim != 3 or target_latent.shape[-1] != 2 * rgb_channels:
            raise ValueError(
                "Mask joint latent must be [B,N,2*rgb_channels] before noise "
                f"sampling, got {tuple(target_latent.shape)} and "
                f"rgb_channels={rgb_channels}."
            )
        rgb_noise = torch.randn_like(target_latent[..., :rgb_channels])
        with self._mask_rng_context(stream=1):
            mask_noise = torch.randn_like(target_latent[..., rgb_channels:])
        return torch.cat([rgb_noise, mask_noise], dim=-1)

    def _sample_flux2_inference_noise(
        self,
        reference_tokens: torch.Tensor,
        *,
        seed: Optional[int],
        rand_device: str,
    ) -> torch.Tensor:
        """Sample matched RGB inference noise and an independent mask stream."""

        rgb_channels = int(self.video_expert.rgb_latent_channels)
        expected_channels = rgb_channels * (2 if self.mask_enabled else 1)
        if reference_tokens.ndim != 3 or reference_tokens.shape[-1] != expected_channels:
            raise ValueError(
                "FLUX.2 reference tokens do not match the configured RGB/mask "
                f"channels: got {tuple(reference_tokens.shape)}, expected last "
                f"dimension {expected_channels}."
            )
        rgb_shape = (*reference_tokens.shape[:-1], rgb_channels)
        rgb_generator = (
            None
            if seed is None
            else torch.Generator(device=rand_device).manual_seed(int(seed))
        )
        rgb_noise = torch.randn(
            rgb_shape,
            generator=rgb_generator,
            device=rand_device,
            dtype=torch.float32,
        )
        if not self.mask_enabled:
            return rgb_noise.to(device=self.device, dtype=self.torch_dtype)
        mask_generator = None
        if seed is not None:


            mask_seed = (int(seed) ^ 0x5DEECE66D) % (2**63 - 1)
            mask_generator = torch.Generator(device=rand_device).manual_seed(mask_seed)
        mask_noise = torch.randn(
            rgb_shape,
            generator=mask_generator,
            device=rand_device,
            dtype=torch.float32,
        )
        return torch.cat([rgb_noise, mask_noise], dim=-1).to(
            device=self.device,
            dtype=self.torch_dtype,
        )

    @torch.no_grad()
    def _encode_flux2_text(self, sample) -> tuple[torch.Tensor, torch.Tensor]:
        cached_text_hidden_states = sample.get("text_hidden_states")
        if cached_text_hidden_states is not None:
            text_hidden_states = cached_text_hidden_states.to(
                device=self.device,
                dtype=self.torch_dtype,
                non_blocking=True,
            )
            text_attention_mask = sample.get("text_attention_mask")
            if text_attention_mask is None:
                raise ValueError("FLUX.2 cached `text_hidden_states` must be paired with `text_attention_mask`.")
            else:
                text_attention_mask = text_attention_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
            return text_hidden_states, text_attention_mask

        prompt = sample.get("instruction", sample.get("prompt", sample.get("task")))
        if prompt is None:
            raise ValueError(
                "FLUX.2 stack requires precomputed `text_hidden_states` or an `instruction`/`prompt`/`task`."
            )
        if self.text_encoder is None:
            raise ValueError("FLUX.2 online text encoding requires `load_text_encoder=true`.")
        video = sample.get("video")
        batch_size = int(video.shape[0]) if isinstance(video, torch.Tensor) and video.ndim == 5 else 1
        prompts = [prompt] * batch_size if isinstance(prompt, str) else list(prompt)
        return self._encode_flux2_prompts(prompts)

    @torch.no_grad()
    def _encode_flux2_prompts(self, prompts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        if self.text_encoder is None:
            self._load_flux2_text_encoder_for_inference()
        if not hasattr(self.text_encoder, "tokenizer") or not hasattr(self.text_encoder, "model"):
            text_hidden = self.text_encoder(list(prompts)).to(device=self.device, dtype=self.torch_dtype)
            text_mask = torch.ones(text_hidden.shape[:2], device=self.device, dtype=torch.bool)
            return text_hidden, text_mask

        ensure_flux2_importable_path = getattr(self, "model_paths", {}).get("flux2_src")
        from .flux2_imports import ensure_flux2_importable

        ensure_flux2_importable(ensure_flux2_importable_path)
        from flux2.text_encoder import OUTPUT_LAYERS_QWEN3

        tokenizer = self.text_encoder.tokenizer
        model = self.text_encoder.model
        max_length = int(getattr(self.text_encoder, "max_length", 512))
        all_input_ids = []
        all_attention_masks = []
        for prompt in prompts:
            messages = [{"role": "user", "content": str(prompt)}]
            try:
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            model_inputs = tokenizer(
                text,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=max_length,
            )
            all_input_ids.append(model_inputs["input_ids"])
            all_attention_masks.append(model_inputs["attention_mask"])

        input_ids = torch.cat(all_input_ids, dim=0).to(model.device)
        attention_mask = torch.cat(all_attention_masks, dim=0).to(model.device)
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        hidden = torch.stack([outputs.hidden_states[k] for k in OUTPUT_LAYERS_QWEN3], dim=1)
        hidden = rearrange(hidden, "b c l d -> b l (c d)")
        return (
            hidden.to(device=self.device, dtype=self.torch_dtype),
            attention_mask.to(device=self.device, dtype=torch.bool),
        )

    def _load_flux2_text_encoder_for_inference(self) -> None:
        from types import SimpleNamespace
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_spec = getattr(self, "flux2_qwen3_model_spec", None)
        if model_spec is None:
            model_spec = getattr(self, "model_paths", {}).get("qwen3")
        if model_spec is None:
            if int(self.text_dim) == 7680:
                model_spec = "Qwen/Qwen3-4B"
            elif int(self.text_dim) == 12288:
                model_spec = "Qwen/Qwen3-8B"
            else:
                raise ValueError(f"Cannot infer FLUX.2 Qwen3 model spec from text_dim={self.text_dim}")
        logger.info("Lazy-loading FLUX.2 Qwen3 text encoder for prompt inference: %s", model_spec)
        qwen3_model = AutoModelForCausalLM.from_pretrained(
            model_spec,
            torch_dtype=self.torch_dtype,
        ).to(self.device).eval()
        self.text_encoder = SimpleNamespace(
            model=qwen3_model,
            tokenizer=AutoTokenizer.from_pretrained(model_spec),
            max_length=int(getattr(self, "qwen_context_len", 512)),
        )

    @torch.no_grad()
    def _prepare_flux2_infer_text(
        self,
        prompt: Optional[str],
        context: Optional[torch.Tensor],
        context_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")
        if use_prompt:
            return self._encode_flux2_prompts([prompt])
        if context is None or context_mask is None:
            raise ValueError("`context` and `context_mask` must be both provided together.")
        if context.ndim == 2:
            context = context.unsqueeze(0)
        if context_mask.ndim == 1:
            context_mask = context_mask.unsqueeze(0)
        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        return (
            context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True),
            context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True),
        )

    @staticmethod
    def _split_flux2_mosaic_features(
        image_features: torch.Tensor,
        *,
        image_height: int,
        image_width: int,
        num_views: int,
        view_layout: str,
        output_size: tuple[int, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return split_flux2_mosaic_features(
            image_features,
            image_height=image_height,
            image_width=image_width,
            num_views=num_views,
            view_layout=view_layout,
            output_size=output_size,
        )

    @staticmethod
    def _pool_target_text_context(
        text_hidden_states: torch.Tensor,
        text_attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if text_hidden_states.ndim != 3:
            raise ValueError(
                "`text_hidden_states` must be [B,L,D] for target pooling, "
                f"got {tuple(text_hidden_states.shape)}"
            )
        if text_attention_mask is None:
            return text_hidden_states.mean(dim=1)
        mask = text_attention_mask.to(
            device=text_hidden_states.device,
            dtype=text_hidden_states.dtype,
        )
        if tuple(mask.shape) != tuple(text_hidden_states.shape[:2]):
            raise ValueError(
                "`text_attention_mask` must match text sequence dimensions, "
                f"got {tuple(mask.shape)} and {tuple(text_hidden_states.shape[:2])}"
            )
        return (text_hidden_states * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(
            dim=1, keepdim=True
        ).clamp_min(1.0)

    @staticmethod
    def _camera_value_at(
        value: Optional[torch.Tensor],
        *,
        time_index: int,
        trailing_dims: int,
    ) -> Optional[torch.Tensor]:
        if value is None:
            return None


        if value.ndim == 2 + 1 + trailing_dims:
            value = value[:, :, time_index]
        return value

    @staticmethod
    def _current_camera_value(
        value: Optional[torch.Tensor],
        *,
        trailing_dims: int,
    ) -> Optional[torch.Tensor]:
        return ImageWAM._camera_value_at(
            value, time_index=0, trailing_dims=trailing_dims
        )

    def _target_view_layout_name(
        self,
        *,
        num_views: int,
        image_height: int,
        image_width: int,
    ) -> str:
        layout = str(self.target_module_config.get("view_layout", "auto")).lower()
        if layout != "auto":
            return layout
        if num_views == 3 and image_height > image_width:
            return str(self.target_module_config.get("robotwin_layout", "robotwin"))
        return "horizontal" if num_views > 1 else "single"

    def _build_target_output(
        self,
        *,
        image_features: torch.Tensor,
        source_image: torch.Tensor,
        text_hidden_states: torch.Tensor,
        text_attention_mask: Optional[torch.Tensor],
        camera_intrinsics_cv: Optional[torch.Tensor],
        world_to_camera_cv: Optional[torch.Tensor],
        view_valid: Optional[torch.Tensor],
        camera_image_size: Optional[torch.Tensor],
        initial_target_mask: Optional[torch.Tensor],
        target_masks: Optional[torch.Tensor] = None,
        target_mask_valid: Optional[torch.Tensor] = None,
        target_mask_confidence: Optional[torch.Tensor] = None,
        agent_position_world: Optional[torch.Tensor] = None,
        agent_position_valid: Optional[torch.Tensor] = None,
        previous_target_state: Any = None,
        apply_training_dropout: bool = False,
    ):
        if not self.target_module_enabled:
            return None
        mode = str(self.target_module_config.get("mode", "target_3d"))
        if mode == "target_3d" and (
            camera_intrinsics_cv is None or world_to_camera_cv is None
        ):
            raise ValueError(
                "target_3d requires calibrated `camera_intrinsics_cv` and "
                "`world_to_camera_cv`; sensor depth is not required."
            )

        if camera_intrinsics_cv is not None:
            num_views = int(
                camera_intrinsics_cv.shape[1]
                if camera_intrinsics_cv.ndim >= 4
                else camera_intrinsics_cv.shape[0]
            )
        elif camera_image_size is not None:
            num_views = int(
                camera_image_size.shape[1]
                if camera_image_size.ndim >= 3
                else camera_image_size.shape[0]
            )
        else:
            num_views = int(self.target_module_config.get("max_views", 1))
        image_height, image_width = map(int, source_image.shape[-2:])
        layout = self._target_view_layout_name(
            num_views=num_views,
            image_height=image_height,
            image_width=image_width,
        )
        view_features, _ = self._split_flux2_mosaic_features(
            image_features,
            image_height=image_height,
            image_width=image_width,
            num_views=num_views,
            view_layout=layout,
            output_size=tuple(self.target_module_config.get("view_feature_size", (14, 14))),
        )

        camera_intrinsics_cv = self._current_camera_value(
            camera_intrinsics_cv, trailing_dims=2
        )
        world_to_camera_cv = self._current_camera_value(
            world_to_camera_cv, trailing_dims=2
        )
        view_valid = self._current_camera_value(view_valid, trailing_dims=0)
        camera_image_size = self._current_camera_value(
            camera_image_size, trailing_dims=1
        )
        source_batch = int(source_image.shape[0])

        def _ensure_batch(value: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if value is None:
                return None
            if value.shape[0] != source_batch and source_batch == 1:
                value = value.unsqueeze(0)
            return value

        camera_intrinsics_cv = _ensure_batch(camera_intrinsics_cv)
        world_to_camera_cv = _ensure_batch(world_to_camera_cv)
        view_valid = _ensure_batch(view_valid)
        camera_image_size = _ensure_batch(camera_image_size)
        initial_target_mask = _ensure_batch(initial_target_mask)
        target_masks = _ensure_batch(target_masks)
        target_mask_valid = _ensure_batch(target_mask_valid)
        target_mask_confidence = _ensure_batch(target_mask_confidence)
        agent_position_world = _ensure_batch(agent_position_world)
        agent_position_valid = _ensure_batch(agent_position_valid)
        if view_valid is None:
            view_valid = torch.ones(
                source_image.shape[0],
                num_views,
                device=source_image.device,
                dtype=torch.bool,
            )
        else:
            view_valid = view_valid.to(device=source_image.device, dtype=torch.bool)

        if apply_training_dropout:
            camera_dropout = float(self.target_module_config.get("camera_dropout", 0.0))
            if camera_dropout > 0 and num_views > 1:
                keep = torch.rand(
                    view_valid.shape,
                    device=view_valid.device,
                ) >= camera_dropout
                retained = view_valid & keep
                needs_fallback = view_valid.any(dim=1) & ~retained.any(dim=1)
                fallback_view = view_valid.float().argmax(dim=1)
                keep[
                    torch.arange(keep.shape[0], device=keep.device),
                    fallback_view,
                ] |= needs_fallback
                view_valid = view_valid & keep
            mask_dropout = float(
                self.target_module_config.get("initial_mask_dropout", 0.0)
            )
            if initial_target_mask is not None and mask_dropout > 0:
                keep_mask = (
                    torch.rand(
                        initial_target_mask.shape[0],
                        device=initial_target_mask.device,
                    )
                    >= mask_dropout
                )
                initial_target_mask = initial_target_mask * keep_mask.view(
                    -1, 1, 1, 1, 1
                ).to(initial_target_mask.dtype)

        text_context = self._pool_target_text_context(
            text_hidden_states,
            text_attention_mask,
        )
        return self.target_geometry_module(
            view_features=view_features,
            text_context=text_context,
            camera_intrinsics_cv=(
                None
                if camera_intrinsics_cv is None
                else camera_intrinsics_cv.to(
                    device=self.device, dtype=torch.float32, non_blocking=True
                )
            ),
            world_to_camera_cv=(
                None
                if world_to_camera_cv is None
                else world_to_camera_cv.to(
                    device=self.device, dtype=torch.float32, non_blocking=True
                )
            ),
            view_valid=view_valid,
            camera_image_size=(
                None
                if camera_image_size is None
                else camera_image_size.to(
                    device=self.device, dtype=torch.float32, non_blocking=True
                )
            ),
            initial_target_mask=(
                None
                if initial_target_mask is None
                else initial_target_mask.to(
                    device=self.device, dtype=torch.float32, non_blocking=True
                )
            ),
            target_masks=(
                None
                if target_masks is None
                else target_masks.to(
                    device=self.device, dtype=torch.float32, non_blocking=True
                )
            ),
            target_mask_valid=(
                None
                if target_mask_valid is None
                else target_mask_valid.to(
                    device=self.device, dtype=torch.bool, non_blocking=True
                )
            ),
            target_mask_confidence=(
                None
                if target_mask_confidence is None
                else target_mask_confidence.to(
                    device=self.device, dtype=torch.float32, non_blocking=True
                )
            ),
            agent_position_world=(
                None
                if agent_position_world is None
                else agent_position_world.to(
                    device=self.device, dtype=torch.float32, non_blocking=True
                )
            ),
            agent_position_valid=(
                None
                if agent_position_valid is None
                else agent_position_valid.to(
                    device=self.device, dtype=torch.bool, non_blocking=True
                )
            ),
            previous_target_state=previous_target_state,
            simulate_previous_state=apply_training_dropout,
            training_step=(
                self._training_step if apply_training_dropout else None
            ),


            project_masks=apply_training_dropout,
        )

    def _apply_joint_target3d_training(
        self,
        *,
        target_output,
        sample: dict[str, Any],
        text_hidden_states: torch.Tensor,
        text_attention_mask: Optional[torch.Tensor],
        flow_timestep: Optional[torch.Tensor] = None,
    ):
        """Attach a causal future Target3D prediction and its train losses."""

        if self.joint_target3d_stream is None:
            return target_output
        future_masks = self._camera_value_at(
            sample.get("target_masks"), time_index=-1, trailing_dims=3
        )
        if future_masks is None:
            raise ValueError(
                "The joint Target3D stream requires future endpoint target_masks "
                "during training."
            )
        future_mask_valid = self._camera_value_at(
            sample.get("target_mask_valid"), time_index=-1, trailing_dims=0
        )
        future_mask_confidence = self._camera_value_at(
            sample.get("target_mask_confidence"), time_index=-1, trailing_dims=0
        )
        future_intrinsics = self._camera_value_at(
            sample.get("camera_intrinsics_cv"), time_index=-1, trailing_dims=2
        )
        future_extrinsics = self._camera_value_at(
            sample.get("world_to_camera_cv"), time_index=-1, trailing_dims=2
        )
        future_view_valid = self._camera_value_at(
            sample.get("view_valid"), time_index=-1, trailing_dims=0
        )
        future_image_size = self._camera_value_at(
            sample.get("camera_image_size"), time_index=-1, trailing_dims=1
        )
        if future_intrinsics is None or future_extrinsics is None:
            raise ValueError(
                "The joint Target3D stream requires future endpoint camera K/T."
            )

        def _to(value, dtype):
            if value is None:
                return None
            return value.to(
                device=self.device, dtype=dtype, non_blocking=True
            )

        future_masks = _to(future_masks, torch.float32)
        future_mask_valid = _to(future_mask_valid, torch.bool)
        future_mask_confidence = _to(future_mask_confidence, torch.float32)
        future_intrinsics = _to(future_intrinsics, torch.float32)
        future_extrinsics = _to(future_extrinsics, torch.float32)
        future_view_valid = _to(future_view_valid, torch.bool)
        future_image_size = _to(future_image_size, torch.float32)
        teacher_reference, teacher_valid, _ = (
            self.target_geometry_module.build_mask_teacher_reference(
                target_masks=future_masks,
                target_mask_valid=future_mask_valid,
                target_mask_confidence=future_mask_confidence,
                camera_intrinsics_cv=future_intrinsics,
                world_to_camera_cv=future_extrinsics,
                camera_image_size=future_image_size,
                view_valid=future_view_valid,
                method=self.target_module_config.get(
                    "joint_stream_teacher_method",
                    self.target_module_config.get(
                        "teacher_reference_method", "visual_hull"
                    ),
                ),
            )
        )
        targets = self.joint_target3d_stream.build_targets(
            future_masks=future_masks,
            future_mask_valid=future_mask_valid,
            future_mask_confidence=future_mask_confidence,
            future_view_valid=future_view_valid,
            teacher_reference=teacher_reference,
            teacher_reference_valid=teacher_valid,
            current_reference=target_output.current_reference,
        )
        text_context = self._pool_target_text_context(
            text_hidden_states, text_attention_mask
        )
        stream_output = self.joint_target3d_stream.forward_train(
            current_tokens=target_output.current_tokens,
            current_reference=target_output.current_reference,
            current_visibility=target_output.current_visibility,
            text_context=text_context,
            targets=targets,
            future_masks=future_masks,
            future_mask_valid=future_mask_valid,
            future_mask_confidence=future_mask_confidence,
            camera_intrinsics_cv=future_intrinsics,
            world_to_camera_cv=future_extrinsics,
            camera_image_size=future_image_size,
            future_view_valid=future_view_valid,
            flow_timestep=flow_timestep,
        )
        target_output.future_tokens = stream_output.future_tokens
        target_output.future_reference = stream_output.future_reference
        target_output.future_visibility = stream_output.future_visibility
        target_output.future_uncertainty = stream_output.future_uncertainty
        target_output.future_geometry_confidence = (
            stream_output.future_geometry_confidence
        )
        target_output.auxiliary["joint_future_predicted_state"] = (
            stream_output.predicted_state
        )
        target_output.auxiliary["joint_future_teacher_reference"] = (
            targets.reference
        )
        target_output.auxiliary["joint_future_teacher_valid"] = (
            targets.reference_valid
        )
        for name, value in stream_output.losses.items():
            target_output.auxiliary[f"joint_stream_loss/{name}"] = value
        for name, value in stream_output.diagnostics.items():
            target_output.auxiliary[f"joint_stream_diag/{name}"] = value
        return target_output

    def _apply_joint_target3d_inference(
        self,
        *,
        target_output,
        text_hidden_states: torch.Tensor,
        text_attention_mask: Optional[torch.Tensor],
    ):
        if self.joint_target3d_stream is None or not bool(
            self.target_module_config.get("joint_stream_runtime_enabled", True)
        ):
            return target_output
        text_context = self._pool_target_text_context(
            text_hidden_states, text_attention_mask
        )
        stream_output = self.joint_target3d_stream.infer(
            current_tokens=target_output.current_tokens,
            current_reference=target_output.current_reference,
            current_visibility=target_output.current_visibility,
            text_context=text_context,
        )
        target_output.future_tokens = stream_output.future_tokens
        target_output.future_reference = stream_output.future_reference
        target_output.future_visibility = stream_output.future_visibility
        target_output.future_uncertainty = stream_output.future_uncertainty
        target_output.future_geometry_confidence = (
            stream_output.future_geometry_confidence
        )
        target_output.auxiliary["joint_future_predicted_state"] = (
            stream_output.predicted_state
        )
        return target_output

    def _build_target_kv_cache(self, target_output):
        if (
            target_output is None
            or self.target_kv_adapter is None
            or not bool(self.target_module_config.get("target_kv_enabled", True))
        ):
            return None
        action_mode = str(
            self.target_module_config.get("target_action_mode", "current_future")
        ).strip().lower()
        if action_mode not in {"off", "current", "future", "current_future"}:
            raise ValueError(
                "The legacy Target3D K/V route supports target_action_mode in "
                "['off', 'current', 'future', 'current_future']; got "
                f"{action_mode!r}."
            )
        if action_mode == "off":
            return None

        geometry_confidence = target_output.auxiliary.get(
            "target_kv_confidence"
        )
        semantic_reliability = target_output.auxiliary.get(
            "semantic_reliability_routed_score"
        )
        current_visibility = target_output.current_visibility
        current_uncertainty = target_output.current_uncertainty
        future_tokens = target_output.future_tokens
        future_visibility = target_output.future_visibility
        future_uncertainty = target_output.future_uncertainty
        future_geometry_confidence = target_output.future_geometry_confidence
        if action_mode in {"future", "current_future"}:
            missing_future_fields = [
                name
                for name, value in (
                    ("future_tokens", future_tokens),
                    ("future_visibility", future_visibility),
                    ("future_uncertainty", future_uncertainty),
                    ("future_geometry_confidence", future_geometry_confidence),
                )
                if value is None
            ]
            if missing_future_fields:
                raise RuntimeError(
                    f"target_action_mode={action_mode!r} requires Future3D's "
                    "own runtime metadata; missing "
                    + ", ".join(missing_future_fields)
                )
        if bool(
            self.target_module_config.get("detach_action_geometry", False)
        ):
            current_visibility = current_visibility.detach()
            current_uncertainty = current_uncertainty.detach()
            if future_visibility is not None:
                future_visibility = future_visibility.detach()
            if future_uncertainty is not None:
                future_uncertainty = future_uncertainty.detach()
            if future_geometry_confidence is not None:
                future_geometry_confidence = future_geometry_confidence.detach()
            if geometry_confidence is not None:
                geometry_confidence = geometry_confidence.detach()
            if semantic_reliability is not None:
                semantic_reliability = semantic_reliability.detach()
        if action_mode == "future":


            cache = self.target_kv_adapter(
                future_tokens,
                current_visibility=future_visibility,
                current_uncertainty=future_uncertainty,
                current_geometry_confidence=future_geometry_confidence,
                current_semantic_reliability=None,
                current_token_type="future",
                semantic_reliability_enabled_override=False,
            )
            target_output.auxiliary["legacy_future_gate_geometry_only"] = (
                torch.ones(
                    future_tokens.shape[0],
                    device=future_tokens.device,
                    dtype=future_tokens.dtype,
                )
            )
        else:
            cache = self.target_kv_adapter(
                target_output.current_tokens,
                future_tokens=(
                    future_tokens if action_mode == "current_future" else None
                ),
                current_visibility=current_visibility,
                future_visibility=(
                    future_visibility if action_mode == "current_future" else None
                ),
                current_uncertainty=current_uncertainty,
                future_uncertainty=(
                    future_uncertainty if action_mode == "current_future" else None
                ),
                current_geometry_confidence=geometry_confidence,
                future_geometry_confidence=(
                    future_geometry_confidence
                    if action_mode == "current_future"
                    else None
                ),
                current_semantic_reliability=semantic_reliability,
            )
        target_output.auxiliary["target_action_mode_current"] = torch.full(
            (target_output.current_tokens.shape[0],),
            float(action_mode in {"current", "current_future"}),
            device=target_output.current_tokens.device,
            dtype=target_output.current_tokens.dtype,
        )
        target_output.auxiliary["target_action_mode_future"] = torch.full(
            (target_output.current_tokens.shape[0],),
            float(action_mode in {"future", "current_future"}),
            device=target_output.current_tokens.device,
            dtype=target_output.current_tokens.dtype,
        )
        for cache_key, auxiliary_key in (
            ("geometry_reliability_score", "target_geometry_reliability_score"),
            ("semantic_reliability_score", "target_semantic_reliability_score"),
            ("reliability_score", "target_reliability_score"),
            ("reliability_gain", "target_reliability_gain"),
            ("reliability_suppressed", "target_reliability_suppressed"),
        ):
            value = cache.get(cache_key)
            if torch.is_tensor(value):
                target_output.auxiliary[auxiliary_key] = value.detach()
        return cache

    def _target_action_reliability(
        self,
        target_output,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Compute the Current3D gate without constructing per-layer K/V."""

        visibility = torch.nan_to_num(
            target_output.current_visibility.float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        valid = visibility > 0


        token_finite = torch.isfinite(
            target_output.current_tokens.detach()
        ).all(dim=-1)
        reference_finite = torch.isfinite(
            target_output.current_reference.detach()
        ).all(dim=-1)
        if token_finite.shape != valid.shape or reference_finite.shape != valid.shape:
            raise ValueError(
                "Current Target3D token/reference validity must align with "
                f"visibility {tuple(valid.shape)}, got tokens "
                f"{tuple(token_finite.shape)} and references "
                f"{tuple(reference_finite.shape)}."
            )
        valid = valid & token_finite.to(valid.device) & reference_finite.to(
            valid.device
        )
        require_triangulated_reference = bool(
            self.target_module_config.get(
                "target_action_require_triangulated_reference", False
            )
        )
        reference_geometry_valid = target_output.auxiliary.get(
            "current_reference_geometry_valid"
        )
        if require_triangulated_reference:
            if reference_geometry_valid is None:
                raise RuntimeError(
                    "target_action_require_triangulated_reference=true requires "
                    "Target3D auxiliary current_reference_geometry_valid."
                )
            if reference_geometry_valid.shape != valid.shape:
                raise ValueError(
                    "current_reference_geometry_valid must align with "
                    f"visibility {tuple(valid.shape)}, got "
                    f"{tuple(reference_geometry_valid.shape)}."
                )
            reference_geometry_valid = reference_geometry_valid.detach().to(
                device=valid.device, dtype=torch.bool
            )
            valid = valid & reference_geometry_valid
        elif reference_geometry_valid is None:
            reference_geometry_valid = torch.ones_like(valid)
        else:
            if reference_geometry_valid.shape != valid.shape:
                raise ValueError(
                    "current_reference_geometry_valid must align with "
                    f"visibility {tuple(valid.shape)}, got "
                    f"{tuple(reference_geometry_valid.shape)}."
                )
            reference_geometry_valid = reference_geometry_valid.detach().to(
                device=valid.device, dtype=torch.bool
            )
        confidence = target_output.auxiliary.get("target_kv_confidence")
        if confidence is None:
            confidence = torch.exp(
                -torch.nan_to_num(
                    target_output.current_uncertainty.float(),
                    nan=10.0,
                    posinf=10.0,
                    neginf=10.0,
                ).mean(dim=-1)
            )
        confidence = torch.nan_to_num(
            confidence.float(), nan=0.0, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)
        semantic = target_output.auxiliary.get(
            "semantic_reliability_routed_score"
        )
        if self.target_kv_adapter is None:
            has_valid = valid.any(dim=1, keepdim=True)
            geometry_score = (
                confidence * valid.float()
            ).sum(dim=1, keepdim=True) / valid.float().sum(
                dim=1, keepdim=True
            ).clamp_min(1.0)
            semantic_score = (
                torch.ones_like(geometry_score)
                if semantic is None
                else semantic.float().reshape_as(geometry_score)
            )
            reliability_score = geometry_score * semantic_score
            reliability_gain = reliability_score * has_valid.float()
        else:
            (
                geometry_score,
                semantic_score,
                reliability_score,
                reliability_gain,
            ) = self.target_kv_adapter._current_reliability(
                valid,
                confidence,
                current_len=int(target_output.current_tokens.shape[1]),
                semantic_reliability=semantic,
            )
        diagnostics = {
            "target_action_geometry_score": geometry_score.detach(),
            "target_action_semantic_score": semantic_score.detach(),
            "target_action_reliability_score": reliability_score.detach(),
            "target_action_base_gate": reliability_gain.detach(),
            "target_action_reference_geometry_valid_fraction": (
                reference_geometry_valid.float().mean(dim=1).detach()
            ),
            "target_action_require_triangulated_reference": (
                reliability_gain.new_full(
                    reliability_gain.shape,
                    float(require_triangulated_reference),
                ).detach()
            ),
        }
        return valid, reliability_gain, diagnostics

    def _target_action_conditioner_enabled(self) -> bool:
        return (
            self.target_action_residual_expert is not None
            or self.target_action_xyz_adapter is not None
        )

    def _apply_target_action_xyz_adapter(
        self,
        *,
        base_action_hidden: torch.Tensor,
        base_action: torch.Tensor,
        target_output,
        action_pre_state: dict[str, Any],
        mode: Optional[str] = None,
        gate_override: Optional[torch.Tensor] = None,
        action_valid_mask: Optional[torch.Tensor] = None,
    ):
        """Apply V5.5's explicit-XYZ delta through the original action head."""

        adapter = self.target_action_xyz_adapter
        if adapter is None:
            return None
        if target_output is None:
            raise RuntimeError(
                "TargetActionXYZAdapter requires a Current Target3D output."
            )
        if not isinstance(action_pre_state, Mapping):
            raise ValueError(
                "The explicit-XYZ late adapter requires the original action "
                "pre-state so it can reuse the frozen ActionDiT head."
            )
        t_mod = action_pre_state.get("t_mod")
        vec = t_mod.get("vec") if isinstance(t_mod, Mapping) else None
        if not torch.is_tensor(vec):
            raise ValueError(
                "The action pre-state is missing t_mod.vec for the frozen head."
            )
        action_head = getattr(self.action_expert, "head", None)
        if action_head is None or not hasattr(action_head, "frozen_hidden_delta"):
            raise RuntimeError(
                "V5.5 requires Flux2ActionHead.frozen_hidden_delta()."
            )

        selected_mode = str(
            self.target_module_config.get("target_action_mode", "current")
            if mode is None
            else mode
        ).strip().lower()
        if selected_mode not in {"off", "current", "ungated"}:
            raise ValueError(
                "The explicit-XYZ adapter supports action mode off, current, "
                "or ungated."
            )
        valid, reliability_gain, diagnostics = self._target_action_reliability(
            target_output
        )
        if gate_override is not None:
            gate = gate_override.to(
                device=base_action.device, dtype=base_action.dtype
            )
        elif selected_mode == "off":
            gate = torch.zeros_like(reliability_gain)
        elif selected_mode == "ungated":
            gate = valid.any(dim=1, keepdim=True).to(
                device=base_action.device, dtype=base_action.dtype
            )
        else:
            gate = reliability_gain.to(
                device=base_action.device, dtype=base_action.dtype
            )

        reference = target_output.current_reference
        confidence = target_output.auxiliary.get("target_kv_confidence")
        if confidence is None:
            confidence = torch.exp(
                -target_output.current_uncertainty.detach().float().mean(dim=-1)
            )
        confidence = torch.nan_to_num(
            confidence.float(), nan=0.0, posinf=0.0, neginf=0.0
        ).clamp(0.0, 1.0)
        agent_position = target_output.auxiliary.get("agent_position_world")
        agent_valid = target_output.auxiliary.get("agent_position_valid")
        if not torch.is_tensor(agent_position):
            raise RuntimeError(
                "The explicit-XYZ action adapter requires agent_position_world."
            )
        detach_condition = bool(
            self.target_module_config.get(
                "target_action_detach_target_condition", True
            )
        )
        if detach_condition:
            reference = reference.detach()
            confidence = confidence.detach()
            valid = valid.detach()
            gate = gate.detach()
            agent_position = agent_position.detach()
            if torch.is_tensor(agent_valid):
                agent_valid = agent_valid.detach()

        route_config = self.target_module_config.get(
            "target_action_xyz_action_anchor_index"
        )
        action_anchor_index = (
            None
            if route_config is None
            else torch.as_tensor(
                route_config,
                device=base_action.device,
                dtype=torch.long,
            )
        )
        hidden_output = adapter(
            base_action_hidden=base_action_hidden,
            current_reference=reference,
            current_reference_valid=valid,
            current_reference_confidence=confidence,
            agent_position_world=agent_position,
            agent_position_valid=agent_valid,
            action_anchor_index=action_anchor_index,
        )
        batch_size, num_anchors, horizon, hidden_dim = (
            hidden_output.hidden_delta.shape
        )
        expanded_base_hidden = (
            base_action_hidden.detach()
            .unsqueeze(1)
            .expand(-1, num_anchors, -1, -1)
            .reshape(batch_size * num_anchors, horizon, hidden_dim)
        )
        expanded_vec = (
            vec.detach()
            .unsqueeze(1)
            .expand(-1, num_anchors, -1)
            .reshape(batch_size * num_anchors, hidden_dim)
        )
        action_delta_per_anchor = action_head.frozen_hidden_delta(
            expanded_base_hidden,
            hidden_output.hidden_delta.reshape(
                batch_size * num_anchors, horizon, hidden_dim
            ),
            expanded_vec,
        ).reshape(
            batch_size,
            num_anchors,
            horizon,
            int(base_action.shape[-1]),
        )
        base_action_float = base_action.detach().float()
        candidate_action_per_anchor = (
            base_action_float[:, None] + action_delta_per_anchor.float()
        )
        output = adapter.compose_candidate_actions(
            base_action=base_action_float,
            candidate_action_per_anchor=candidate_action_per_anchor,
            action_anchor_index=hidden_output.action_anchor_index,
            action_route_valid=hidden_output.action_route_valid,
            gate=gate.float(),
            action_valid_mask=action_valid_mask,
            diagnostics=hidden_output.diagnostics,
        )


        if selected_mode == "off":
            output.action = base_action
            output.residual_gated = torch.zeros_like(base_action)

        target_output.auxiliary.update(diagnostics)
        target_output.auxiliary["target_action_final_gate"] = gate.detach()
        target_output.auxiliary["target_action_utility"] = (
            output.cap_scale.new_zeros(output.cap_scale.shape)
        )
        target_output.auxiliary["target_action_utility_gate"] = (
            output.cap_scale.new_ones(output.cap_scale.shape)
        )
        target_output.auxiliary["target_action_cap_scale"] = (
            output.cap_scale.detach()
        )
        target_output.auxiliary["target_action_cap_saturated"] = (
            output.cap_saturated.detach().float()
        )
        target_output.auxiliary["target_action_condition_detached"] = (
            output.cap_scale.new_full(
                output.cap_scale.shape, float(detach_condition)
            )
        )
        target_output.auxiliary["target_action_xyz_interface_active"] = (
            output.cap_scale.new_ones(output.cap_scale.shape)
        )
        target_output.auxiliary["target_action_xyz_uses_target_tokens"] = (
            output.cap_scale.new_zeros(output.cap_scale.shape)
        )
        for name, value in hidden_output.diagnostics.items():
            target_output.auxiliary[f"target_action_xyz_{name}"] = value
        for name, value in output.diagnostics.items():
            target_output.auxiliary[f"target_action_xyz_{name}"] = value


        common_diagnostic_names = {
            "base_rms": "target_action_base_rms",
            "residual_raw_rms": "target_action_residual_raw_rms",
            "residual_capped_rms": "target_action_residual_capped_rms",
            "residual_gated_rms": "target_action_residual_gated_rms",
        }
        for source_name, target_name in common_diagnostic_names.items():
            value = output.diagnostics.get(source_name)
            if torch.is_tensor(value):
                target_output.auxiliary[target_name] = value.detach()
        return output

    def _apply_target_action_residual(
        self,
        *,
        base_action_hidden: torch.Tensor,
        base_action: torch.Tensor,
        target_output,
        timestep: torch.Tensor,
        action_pre_state: Optional[dict[str, Any]] = None,
        mode: Optional[str] = None,
        gate_override: Optional[torch.Tensor] = None,
        action_valid_mask: Optional[torch.Tensor] = None,
    ):
        """Apply the protected Current3D residual and attach diagnostics."""

        if self.target_action_xyz_adapter is not None:
            return self._apply_target_action_xyz_adapter(
                base_action_hidden=base_action_hidden,
                base_action=base_action,
                target_output=target_output,
                action_pre_state=action_pre_state,
                mode=mode,
                gate_override=gate_override,
                action_valid_mask=action_valid_mask,
            )
        if self.target_action_residual_expert is None:
            return None
        if target_output is None:
            raise RuntimeError(
                "TargetActionResidualExpert requires a Current Target3D output."
            )
        selected_mode = str(
            self.target_module_config.get("target_action_mode", "current")
            if mode is None
            else mode
        ).strip().lower()
        supported_modes = {"off", "current", "routed", "ungated"}
        if selected_mode not in supported_modes:
            raise ValueError(
                f"Unsupported target_action_mode={selected_mode!r}; expected "
                f"one of {sorted(supported_modes)}."
            )
        if selected_mode == "routed":
            if not bool(
                self.target_module_config.get(
                    "target_action_utility_enabled", True
                )
            ):
                raise RuntimeError(
                    "Routed Target3D action inference requires the utility head."
                )
            if not bool(
                self.target_module_config.get(
                    "target_action_utility_runtime_gate_enabled", False
                )
            ):
                raise RuntimeError(
                    "Routed Target3D action inference is locked. Set "
                    "target_action_utility_runtime_gate_enabled=true only after "
                    "the held-out utility AUC audit passes."
                )
        valid, reliability_gain, diagnostics = self._target_action_reliability(
            target_output
        )
        if gate_override is not None:
            gate = gate_override.to(
                device=base_action.device, dtype=base_action.dtype
            )
        elif selected_mode == "off":
            gate = torch.zeros_like(reliability_gain)
        elif selected_mode == "ungated":
            gate = valid.any(dim=1, keepdim=True).to(
                device=base_action.device, dtype=base_action.dtype
            )
        else:
            gate = reliability_gain.to(
                device=base_action.device, dtype=base_action.dtype
            )

        detach_target_condition = bool(
            self.target_module_config.get(
                "target_action_detach_target_condition", False
            )
        )
        current_target_tokens = target_output.current_tokens
        current_reference = target_output.current_reference
        agent_position = target_output.auxiliary.get("agent_position_world")
        agent_valid = target_output.auxiliary.get("agent_position_valid")
        if detach_target_condition:
            gate = gate.detach()
            current_target_tokens = current_target_tokens.detach()
            current_reference = current_reference.detach()
            if torch.is_tensor(agent_position):
                agent_position = agent_position.detach()
            if torch.is_tensor(agent_valid):
                agent_valid = agent_valid.detach()
        output = self.target_action_residual_expert(
            base_action_hidden=base_action_hidden,
            current_target_tokens=current_target_tokens,
            base_action=base_action,
            gate=gate,
            current_target_valid=valid,
            current_reference=current_reference,
            agent_position_world=agent_position,
            agent_position_valid=agent_valid,
            timestep=timestep,
            action_valid_mask=action_valid_mask,
        )
        if selected_mode == "routed":
            utility_gate = (2.0 * output.utility_prob - 1.0).clamp(0.0, 1.0)
            final_gate = gate * utility_gate[:, None].to(dtype=gate.dtype)
            output.action, output.residual_gated = (
                self.target_action_residual_expert.compose_action(
                    base_action, output.residual_capped, final_gate
                )
            )
        else:
            utility_gate = torch.ones_like(output.utility_prob)
            final_gate = gate
        target_output.auxiliary.update(diagnostics)
        target_output.auxiliary["target_action_utility"] = (
            output.utility_prob.detach()
        )
        target_output.auxiliary["target_action_utility_gate"] = (
            utility_gate.detach()
        )
        target_output.auxiliary["target_action_final_gate"] = final_gate.detach()
        target_output.auxiliary["target_action_cap_scale"] = (
            output.cap_scale.detach()
        )
        target_output.auxiliary["target_action_cap_saturated"] = (
            output.cap_saturated.detach().float()
        )
        target_output.auxiliary["target_action_conditional_minus_null"] = (
            output.cap_scale.new_full(
                output.cap_scale.shape,
                float(
                    self.target_action_residual_expert
                    .conditional_minus_null_enabled
                ),
            )
        )
        target_output.auxiliary["target_action_condition_detached"] = (
            output.cap_scale.new_full(
                output.cap_scale.shape,
                float(detach_target_condition),
            )
        )
        for name, value in (
            ("target_action_base_rms", base_action),
            (
                "target_action_conditioned_residual_raw_rms",
                output.conditioned_residual_raw,
            ),
            (
                "target_action_null_residual_raw_rms",
                output.null_residual_raw,
            ),
            ("target_action_residual_raw_rms", output.residual_raw),
            ("target_action_residual_capped_rms", output.residual_capped),
            ("target_action_residual_gated_rms", output.residual_gated),
        ):
            squared = value.detach().float().square()
            if action_valid_mask is None:
                target_output.auxiliary[name] = squared.flatten(1).mean(
                    dim=1
                ).sqrt()
            else:
                valid_float = action_valid_mask.to(
                    device=squared.device, dtype=squared.dtype
                )
                target_output.auxiliary[name] = (
                    (squared * valid_float).flatten(1).sum(dim=1)
                    / valid_float.flatten(1).sum(dim=1).clamp_min(1.0)
                ).sqrt()
        return output

    def _target_action_masked_mean(
        self, values: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        return ddp_global_masked_mean(
            values,
            mask,
            enabled=bool(
                self.target_module_config.get(
                    "target_action_global_masked_mean_enabled", False
                )
            ),
        )

    @staticmethod
    def _target_action_index_optional(
        value: Optional[torch.Tensor], indices: torch.Tensor
    ) -> Optional[torch.Tensor]:
        if value is None:
            return None
        return value.index_select(0, indices.to(value.device))

    @staticmethod
    def _target_action_valid_mask(
        action: torch.Tensor,
        action_is_pad: torch.Tensor,
        action_dim_is_pad: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Return the exact [B,T,A] validity used by action MSE/capping."""

        if action.ndim != 3:
            raise ValueError("action must be [B,T,A].")
        if action_is_pad.shape != action.shape[:2]:
            raise ValueError("action_is_pad must align with action [B,T].")
        valid = (~action_is_pad.bool()).to(action.device)[..., None]
        valid = valid.expand_as(action)
        if action_dim_is_pad is not None:
            if action_dim_is_pad.shape != (action.shape[0], action.shape[2]):
                raise ValueError(
                    "action_dim_is_pad must align with action [B,A]."
                )
            valid = valid & (~action_dim_is_pad.bool()).to(action.device)[:, None, :]
        return valid

    def _target_action_xyz_training_loss(
        self,
        *,
        base_action_hidden: torch.Tensor,
        base_action: torch.Tensor,
        base_action_loss_per_sample: torch.Tensor,
        target_action: torch.Tensor,
        target_output,
        action_pre_state: dict[str, Any],
        action_weight: torch.Tensor,
        action_is_pad: torch.Tensor,
        action_dim_is_pad: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Train V5.5 from explicit XYZ with continuous geometry quality."""

        adapter = self.target_action_xyz_adapter
        if adapter is None:
            zero = base_action.sum() * 0.0
            return zero, {}
        if not bool(
            self.target_module_config.get(
                "target_action_xyz_continuous_quality_enabled", False
            )
        ):
            raise RuntimeError(
                "V5.5 requires target_action_xyz_continuous_quality_enabled=true."
            )
        if str(
            self.target_module_config.get(
                "target_action_supervision_scope", ""
            )
        ).strip().lower() != "geometry_valid":
            raise RuntimeError(
                "V5.5 action supervision must use the geometry_valid hard mask."
            )

        detached_base_action = base_action.detach()
        detached_base_hidden = base_action_hidden.detach()
        action_valid_mask = self._target_action_valid_mask(
            detached_base_action, action_is_pad, action_dim_is_pad
        )
        batch_size = int(detached_base_action.shape[0])
        unit_gate = detached_base_action.new_ones(batch_size)
        correct_output = self._apply_target_action_residual(
            base_action_hidden=detached_base_hidden,
            base_action=detached_base_action,
            target_output=target_output,
            timestep=detached_base_action.new_zeros(batch_size),
            action_pre_state=action_pre_state,
            mode="current",
            gate_override=unit_gate,
            action_valid_mask=action_valid_mask,
        )
        correct_loss_per_sample = self._compute_action_loss_per_sample(
            pred_action=correct_output.action,
            target_action=target_action,
            action_is_pad=action_is_pad,
            action_dim_is_pad=action_dim_is_pad,
        )
        scheduler_weight = action_weight.to(
            device=correct_loss_per_sample.device,
            dtype=correct_loss_per_sample.dtype,
        )
        if scheduler_weight.ndim == 0:
            scheduler_weight = scheduler_weight.expand_as(
                correct_loss_per_sample
            )
        elif scheduler_weight.shape != correct_loss_per_sample.shape:
            raise ValueError(
                "action scheduler weight must be scalar or align with batch."
            )
        weighted_off = base_action_loss_per_sample.detach() * scheduler_weight
        weighted_correct = correct_loss_per_sample * scheduler_weight

        teacher = target_output.auxiliary.get("semantic_reliability_target")
        teacher_valid = target_output.auxiliary.get(
            "semantic_reliability_target_valid"
        )
        if teacher is None or teacher_valid is None:
            teacher = weighted_correct.new_zeros(batch_size)
            teacher_valid = torch.zeros(
                batch_size,
                device=weighted_correct.device,
                dtype=torch.bool,
            )
        else:
            teacher = torch.nan_to_num(
                teacher.detach().float().reshape(-1),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ).clamp(0.0, 1.0)
            teacher_valid = teacher_valid.detach().bool().reshape(-1)
        if teacher.shape != weighted_correct.shape or teacher_valid.shape != weighted_correct.shape:
            raise ValueError(
                "semantic reliability teacher must align with action batch."
            )
        current_valid, _, _ = self._target_action_reliability(target_output)
        geometry_valid = current_valid.any(dim=1)
        quality_floor = float(
            self.target_module_config.get(
                "target_action_xyz_quality_floor", 0.25
            )
        )
        if not 0.0 < quality_floor <= 1.0:
            raise ValueError("target_action_xyz_quality_floor must be in (0,1].")
        quality = torch.where(
            teacher_valid,
            quality_floor + (1.0 - quality_floor) * teacher,
            torch.full_like(teacher, quality_floor),
        )
        quality = quality * geometry_valid.float()
        global_weighted = bool(
            self.target_module_config.get(
                "target_action_xyz_global_weighted_mean_enabled", False
            )
        )

        def weighted_mean(
            values: torch.Tensor,
            weights: torch.Tensor,
            *,
            return_stats: bool = False,
        ):
            return ddp_global_weighted_mean(
                values,
                weights,
                enabled=global_weighted,
                return_stats=return_stats,
            )

        on_loss, quality_stats = weighted_mean(
            weighted_correct, quality, return_stats=True
        )
        off_loss = weighted_mean(weighted_off, quality)


        desired_raw = target_action.detach().float() - detached_base_action.float()
        desired_capped, _, _, _, _ = adapter.cap_residual(
            desired_raw,
            detached_base_action,
            action_valid_mask=action_valid_mask,
        )
        valid_float = action_valid_mask.float()
        valid_count = valid_float.flatten(1).sum(dim=1).clamp_min(1.0)
        fit_per_sample = (
            (
                (correct_output.residual_capped.float() - desired_capped)
                .square()
                * valid_float
            )
            .flatten(1)
            .sum(dim=1)
            / valid_count
        ) * scheduler_weight
        fit_loss = weighted_mean(fit_per_sample, quality)

        advantage_delta = weighted_off - weighted_correct.detach()
        advantage = weighted_mean(advantage_delta, quality)
        advantage_margin = float(
            self.target_module_config.get(
                "target_action_advantage_margin", 0.001
            )
        )
        advantage_ranking = weighted_mean(
            F.relu(
                advantage_margin + weighted_correct - weighted_off
            ),
            quality,
        )

        shuffled_fallback = fit_loss * 0.0
        pair_ranking = fit_loss * 0.0
        shuffled_gap = fit_loss.detach() * 0.0
        shuffled_positive_fraction = fit_loss.detach() * 0.0
        shuffled_active_fraction = fit_loss.detach() * 0.0
        shuffled_gap_sum = fit_loss.detach() * 0.0
        shuffled_positive_count = fit_loss.detach() * 0.0
        shuffled_active_count = fit_loss.detach() * 0.0
        local_loss = fit_loss * 0.0
        local_metrics: dict[int, dict[str, torch.Tensor]] = {
            distance_cm: {
                "gap": fit_loss.detach() * 0.0,
                "gap_sum": fit_loss.detach() * 0.0,
                "positive_fraction": fit_loss.detach() * 0.0,
                "positive_count": fit_loss.detach() * 0.0,
                "active_count": fit_loss.detach() * 0.0,
            }
            for distance_cm in (1, 2, 5)
        }

        shuffled_every = int(
            self.target_module_config.get("target_action_shuffled_every", 1)
        )
        scheduled_step = self._training_step + 1
        run_counterfactual = (
            shuffled_every > 0
            and batch_size > 1
            and scheduled_step % shuffled_every == 0
        )

        def indexed_optional(value, indices):
            if value is None or not torch.is_tensor(value):
                return value
            if value.ndim > 0 and value.shape[0] == batch_size:
                return value.index_select(0, indices.to(value.device))
            return value

        def permuted_output(indices: torch.Tensor):
            permuted_auxiliary = self._select_batch_tree(
                dict(target_output.auxiliary),
                indices,
                source_batch_size=batch_size,
            )


            for agent_key in (
                "agent_position_world",
                "agent_position_valid",
            ):
                if agent_key in target_output.auxiliary:
                    permuted_auxiliary[agent_key] = (
                        target_output.auxiliary[agent_key]
                    )
            return replace(
                target_output,
                current_tokens=indexed_optional(
                    target_output.current_tokens, indices
                ),
                current_reference=indexed_optional(
                    target_output.current_reference, indices
                ),
                current_uncertainty=indexed_optional(
                    target_output.current_uncertainty, indices
                ),
                current_visibility=indexed_optional(
                    target_output.current_visibility, indices
                ),
                auxiliary=permuted_auxiliary,
            )

        if run_counterfactual:
            all_rows = torch.arange(batch_size, device=base_action.device)
            wrong_indices, _, pair_active = self._farthest_reference_indices(
                target_output.current_reference,
                all_rows,
                geometry_valid,
            )
            wrong_target_output = permuted_output(wrong_indices)
            wrong_output = self._apply_target_action_residual(
                base_action_hidden=detached_base_hidden,
                base_action=detached_base_action,
                target_output=wrong_target_output,
                timestep=detached_base_action.new_zeros(batch_size),
                action_pre_state=action_pre_state,
                mode="current",
                gate_override=unit_gate,
                action_valid_mask=action_valid_mask,
            )
            wrong_loss_per_sample = self._compute_action_loss_per_sample(
                pred_action=wrong_output.action,
                target_action=target_action,
                action_is_pad=action_is_pad,
                action_dim_is_pad=action_dim_is_pad,
            ) * scheduler_weight
            wrong_energy = (
                wrong_output.residual_raw.float().square()
                .mul(valid_float)
                .flatten(1)
                .sum(dim=1)
                / valid_count
            )
            pair_quality = quality * pair_active.float()
            shuffled_fallback = weighted_mean(wrong_energy, pair_quality)
            pair_margin = float(
                self.target_module_config.get(
                    "target_action_shuffled_margin", 0.001
                )
            )
            wrong_comparator = (
                wrong_loss_per_sample.detach()
                if bool(
                    self.target_module_config.get(
                        "target_action_xyz_pair_ranking_wrong_stop_gradient",
                        True,
                    )
                )
                else wrong_loss_per_sample
            )
            pair_ranking = weighted_mean(
                F.relu(
                    pair_margin + weighted_correct - wrong_comparator
                ),
                pair_quality,
            )
            gap_per_sample = wrong_loss_per_sample.detach() - weighted_correct.detach()
            shuffled_gap = weighted_mean(gap_per_sample, pair_quality)
            shuffled_positive_fraction = weighted_mean(
                (gap_per_sample > 0).float(), pair_quality
            )
            shuffled_active_fraction = pair_active.float().mean()
            shuffled_gap_sum = (
                gap_per_sample * pair_active.float()
            ).sum()
            shuffled_positive_count = (
                (gap_per_sample > 0).float() * pair_active.float()
            ).sum()
            shuffled_active_count = pair_active.float().sum()

            if bool(
                self.target_module_config.get(
                    "target_action_xyz_local_reference_training_enabled", False
                )
            ):
                offsets = tuple(
                    float(value)
                    for value in self.target_module_config.get(
                        "target_action_xyz_local_reference_offsets_m",
                        (0.01, 0.02, 0.05),
                    )
                )
                if offsets != (0.01, 0.02, 0.05):
                    raise ValueError(
                        "The audited V5.5 local offsets must be 1/2/5 cm."
                    )
                perturbed, local_row_active = self._local_reference_perturbations(
                    references=target_output.current_reference,
                    target_valid=current_valid,
                    agent_position_world=target_output.auxiliary.get(
                        "agent_position_world"
                    ),
                    agent_position_valid=target_output.auxiliary.get(
                        "agent_position_valid"
                    ),
                    distances_m=offsets,
                )
                high_threshold = float(
                    self.target_module_config.get(
                        "target_action_high_teacher_min", 0.60
                    )
                )
                reliable = (
                    geometry_valid
                    & teacher_valid
                    & (teacher >= high_threshold)
                    & local_row_active
                )
                local_quality = quality * reliable.float()
                local_terms = []
                for variant_index in range(int(perturbed.shape[0])):
                    local_target_output = replace(
                        target_output,
                        current_reference=perturbed[variant_index],
                        auxiliary=dict(target_output.auxiliary),
                    )
                    local_output = self._apply_target_action_residual(
                        base_action_hidden=detached_base_hidden,
                        base_action=detached_base_action,
                        target_output=local_target_output,
                        timestep=detached_base_action.new_zeros(batch_size),
                        action_pre_state=action_pre_state,
                        mode="current",
                        gate_override=unit_gate,
                        action_valid_mask=action_valid_mask,
                    )
                    local_action_loss = self._compute_action_loss_per_sample(
                        pred_action=local_output.action,
                        target_action=target_action,
                        action_is_pad=action_is_pad,
                        action_dim_is_pad=action_dim_is_pad,
                    ) * scheduler_weight
                    local_gap = (
                        local_action_loss.detach()
                        - weighted_correct.detach()
                    )
                    local_terms.append(
                        weighted_mean(
                            F.relu(
                                pair_margin
                                + weighted_correct
                                - local_action_loss.detach()
                            ),
                            local_quality,
                        )
                    )
                    distance_cm = (1, 1, 2, 2, 5, 5)[variant_index]
                    previous = local_metrics[distance_cm]
                    active_count = reliable.float().sum()
                    gap_value = weighted_mean(local_gap, local_quality)
                    positive_value = weighted_mean(
                        (local_gap > 0).float(), local_quality
                    )

                    if variant_index % 2 == 0:
                        local_metrics[distance_cm] = {
                            "gap": gap_value,
                            "gap_sum": gap_value * active_count,
                            "positive_fraction": positive_value,
                            "positive_count": positive_value * active_count,
                            "active_count": active_count,
                        }
                    else:
                        local_metrics[distance_cm] = {
                            "gap": 0.5 * (previous["gap"] + gap_value),
                            "gap_sum": 0.5
                            * (previous["gap"] + gap_value)
                            * active_count,
                            "positive_fraction": 0.5
                            * (previous["positive_fraction"] + positive_value),
                            "positive_count": 0.5
                            * (previous["positive_fraction"] + positive_value)
                            * active_count,
                            "active_count": active_count,
                        }
                if local_terms:
                    local_loss = torch.stack(local_terms).mean()

        weights = {
            "fit": float(
                self.target_module_config.get(
                    "target_action_xyz_fit_weight", 1.0
                )
            ),
            "on": float(
                self.target_module_config.get(
                    "target_action_xyz_on_weight", 0.25
                )
            ),
            "advantage": float(
                self.target_module_config.get(
                    "target_action_advantage_weight", 0.20
                )
            ),
            "fallback": float(
                self.target_module_config.get(
                    "target_action_shuffled_weight", 0.10
                )
            ),
            "pair": float(
                self.target_module_config.get(
                    "target_action_xyz_pair_ranking_weight", 0.25
                )
            ),
            "local": float(
                self.target_module_config.get(
                    "target_action_xyz_local_reference_weight", 0.10
                )
            ),
        }
        if any(value < 0 for value in weights.values()):
            raise ValueError("V5.5 XYZ loss weights must be non-negative.")
        total = (
            weights["fit"] * fit_loss
            + weights["on"] * on_loss
            + weights["advantage"] * advantage_ranking
            + weights["fallback"] * shuffled_fallback
            + weights["pair"] * pair_ranking
            + weights["local"] * local_loss
        )

        advantage_positive = (
            (advantage_delta > 0) & geometry_valid
        ).float()
        geometry_count = geometry_valid.float().sum().clamp_min(1.0)
        metrics = {
            "loss_target/action_xyz_fit": weights["fit"]
            * float(fit_loss.detach().item()),
            "loss_target/action_on": weights["on"]
            * float(on_loss.detach().item()),
            "loss_target/action_advantage_ranking": weights["advantage"]
            * float(advantage_ranking.detach().item()),
            "loss_target/action_shuffled_fallback": weights["fallback"]
            * float(shuffled_fallback.detach().item()),
            "loss_target/action_xyz_pair_ranking": weights["pair"]
            * float(pair_ranking.detach().item()),
            "loss_target/action_xyz_local_reference": weights["local"]
            * float(local_loss.detach().item()),
            "target/action_off_loss_supervised": float(off_loss.detach().item()),
            "target/action_on_loss_supervised": float(on_loss.detach().item()),
            "target/action_advantage_mean": float(advantage.detach().item()),
            "target/action_advantage_sum": float(
                (advantage_delta * geometry_valid.float()).sum().detach().item()
            ),
            "target/action_supervised_count": float(
                geometry_valid.float().sum().detach().item()
            ),
            "target/action_advantage_positive_count": float(
                advantage_positive.sum().detach().item()
            ),
            "target/action_advantage_positive_fraction": float(
                (advantage_positive.sum() / geometry_count).detach().item()
            ),
            "target/action_supervised_fraction": float(
                geometry_valid.float().mean().item()
            ),
            "target/action_geometry_valid_fraction": float(
                geometry_valid.float().mean().item()
            ),
            "target/action_teacher_valid_fraction": float(
                teacher_valid.float().mean().item()
            ),
            "target/action_high_teacher_fraction": float(
                (teacher_valid & (teacher >= 0.60)).float().mean().item()
            ),
            "target/action_quality_mean": float(
                quality.sum().detach().item()
                / geometry_valid.float().sum().clamp_min(1.0).item()
            ),
            "target/action_quality_global_weight": float(
                quality_stats.global_weight.detach().item()
            ),
            "target/action_xyz_interface_active": 1.0,
            "target/action_xyz_uses_target_tokens": 0.0,
            "target/action_xyz_global_weighted_mean_enabled": float(
                global_weighted
            ),
            "target/action_supervision_scope_is_geometry_valid": 1.0,
            "target/action_require_triangulated_reference": float(
                bool(
                    self.target_module_config.get(
                        "target_action_require_triangulated_reference", False
                    )
                )
            ),
            "target/action_target_condition_detached": float(
                bool(
                    self.target_module_config.get(
                        "target_action_detach_target_condition", True
                    )
                )
            ),
            "target/action_xyz_pair_wrong_stop_gradient": float(
                self.target_module_config.get(
                    "target_action_xyz_pair_ranking_wrong_stop_gradient", True
                )
            ),
            "target/action_xyz_local_reference_training_enabled": float(
                bool(
                    self.target_module_config.get(
                        "target_action_xyz_local_reference_training_enabled",
                        False,
                    )
                )
            ),
            "target/action_shuffled_gap": float(shuffled_gap.detach().item()),
            "target/action_shuffled_reference_only_gap": float(
                shuffled_gap.detach().item()
            ),
            "target/action_shuffled_positive_fraction": float(
                shuffled_positive_fraction.detach().item()
            ),
            "target/action_shuffled_reference_only_positive_fraction": float(
                shuffled_positive_fraction.detach().item()
            ),
            "target/action_shuffled_valid_fraction": float(
                shuffled_active_fraction.detach().item()
            ),
            "target/action_shuffled_gap_sum": float(
                shuffled_gap_sum.detach().item()
            ),
            "target/action_shuffled_positive_count": float(
                shuffled_positive_count.detach().item()
            ),
            "target/action_shuffled_active_count": float(
                shuffled_active_count.detach().item()
            ),
            "target/action_gate_mean": float(
                target_output.auxiliary["target_action_final_gate"]
                .float()
                .mean()
                .item()
            ),
            "target/action_cap_saturation_fraction": float(
                correct_output.cap_saturated.detach().float().mean().item()
            ),
            "target/action_residual_rms": float(
                correct_output.residual_capped.detach()
                .float()
                .square()
                .mean()
                .sqrt()
                .item()
            ),
            "target/action_residual_raw_rms": float(
                correct_output.residual_raw.detach()
                .float()
                .square()
                .mean()
                .sqrt()
                .item()
            ),
            **{
                f"target/action_local_reference_{distance_cm}cm_{name}": float(
                    value.detach().item()
                )
                for distance_cm, values in local_metrics.items()
                for name, value in values.items()
            },
        }
        return total, metrics

    def _target_action_residual_training_loss(
        self,
        *,
        base_action_hidden: torch.Tensor,
        base_action: torch.Tensor,
        base_action_loss_per_sample: torch.Tensor,
        target_action: torch.Tensor,
        target_output,
        timestep_action: torch.Tensor,
        action_pre_state: Optional[dict[str, Any]] = None,
        action_weight: torch.Tensor,
        action_is_pad: torch.Tensor,
        action_dim_is_pad: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Build V5.1 same-noise residual, ranking, and utility objectives."""

        if self.target_action_xyz_adapter is not None:
            if action_pre_state is None:
                raise ValueError(
                    "V5.5 XYZ action training requires action_pre_state."
                )
            return self._target_action_xyz_training_loss(
                base_action_hidden=base_action_hidden,
                base_action=base_action,
                base_action_loss_per_sample=base_action_loss_per_sample,
                target_action=target_action,
                target_output=target_output,
                action_pre_state=action_pre_state,
                action_weight=action_weight,
                action_is_pad=action_is_pad,
                action_dim_is_pad=action_dim_is_pad,
            )
        if self.target_action_residual_expert is None:
            zero = base_action.sum() * 0.0
            return zero, {}
        detached_base_action = base_action.detach()
        detached_base_hidden = base_action_hidden.detach()
        action_valid_mask = self._target_action_valid_mask(
            detached_base_action, action_is_pad, action_dim_is_pad
        )
        residual_output = self._apply_target_action_residual(
            base_action_hidden=detached_base_hidden,
            base_action=detached_base_action,
            target_output=target_output,
            timestep=self._scheduler_timestep_to_unit(
                timestep_action, self.train_action_scheduler
            ),
            mode="current",


            gate_override=torch.ones(
                detached_base_action.shape[0],
                device=detached_base_action.device,
                dtype=detached_base_action.dtype,
            ),
            action_valid_mask=action_valid_mask,
        )
        on_loss_per_sample = self._compute_action_loss_per_sample(
            pred_action=residual_output.action,
            target_action=target_action,
            action_is_pad=action_is_pad,
            action_dim_is_pad=action_dim_is_pad,
        )
        per_sample_weight = action_weight.to(
            device=on_loss_per_sample.device,
            dtype=on_loss_per_sample.dtype,
        )
        weighted_off = base_action_loss_per_sample.detach() * per_sample_weight
        weighted_on = on_loss_per_sample * per_sample_weight

        teacher = target_output.auxiliary.get("semantic_reliability_target")
        teacher_valid = target_output.auxiliary.get(
            "semantic_reliability_target_valid"
        )
        if teacher is None or teacher_valid is None:
            teacher = weighted_on.new_zeros(weighted_on.shape)
            teacher_valid = torch.zeros_like(weighted_on, dtype=torch.bool)
        else:
            teacher = torch.nan_to_num(
                teacher.detach().float().reshape(-1),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ).clamp(0.0, 1.0)
            teacher_valid = teacher_valid.detach().bool().reshape(-1)
            if teacher.shape != weighted_on.shape or teacher_valid.shape != weighted_on.shape:
                raise ValueError(
                    "semantic reliability teacher must align with the action batch."
                )
        high_threshold = float(
            self.target_module_config.get("target_action_high_teacher_min", 0.60)
        )
        low_threshold = float(
            self.target_module_config.get("target_action_low_teacher_max", 0.25)
        )
        if not 0.0 <= low_threshold < high_threshold <= 1.0:
            raise ValueError(
                "Target action teacher thresholds must satisfy "
                "0 <= low < high <= 1."
            )
        high = teacher_valid & (teacher >= high_threshold)
        low = teacher_valid & (teacher <= low_threshold)

        current_target_valid, _, _ = self._target_action_reliability(
            target_output
        )
        geometry_valid = current_target_valid.any(dim=1)
        supervision_scope = str(
            self.target_module_config.get(
                "target_action_supervision_scope", "high_teacher"
            )
        ).strip().lower()
        if supervision_scope == "high_teacher":
            supervised = high
        elif supervision_scope == "teacher_valid":
            supervised = teacher_valid & geometry_valid
        elif supervision_scope == "geometry_valid":
            supervised = geometry_valid
        else:
            raise ValueError(
                "target_action_supervision_scope must be high_teacher, "
                "teacher_valid, or geometry_valid."
            )

        off_loss = self._target_action_masked_mean(weighted_off, supervised)
        on_loss = self._target_action_masked_mean(weighted_on, supervised)
        advantage_margin = float(
            self.target_module_config.get("target_action_advantage_margin", 0.001)
        )
        if advantage_margin < 0:
            raise ValueError("target_action_advantage_margin must be non-negative.")
        advantage_ranking = self._target_action_masked_mean(
            F.relu(advantage_margin + weighted_on - weighted_off), supervised
        )
        advantage = self._target_action_masked_mean(
            weighted_off - weighted_on.detach(), supervised
        )
        advantage_delta = weighted_off - weighted_on.detach()
        advantage_sum = (
            advantage_delta * supervised.to(dtype=advantage_delta.dtype)
        ).sum()
        supervised_count = supervised.float().sum()
        advantage_positive_count = (
            (advantage_delta > 0) & supervised
        ).float().sum()
        advantage_positive_fraction = self._target_action_masked_mean(
            (weighted_off > weighted_on.detach()).float(), supervised
        )


        off_loss_high = self._target_action_masked_mean(weighted_off, high)
        on_loss_high = self._target_action_masked_mean(weighted_on, high)
        advantage_high = self._target_action_masked_mean(
            weighted_off - weighted_on.detach(), high
        )
        advantage_positive_fraction_high = self._target_action_masked_mean(
            (weighted_off > weighted_on.detach()).float(), high
        )
        high_teacher_count = high.float().sum()

        valid_float = action_valid_mask.to(
            dtype=residual_output.residual_capped.dtype
        )
        valid_count = valid_float.flatten(1).sum(dim=1).clamp_min(1.0)
        raw_residual_square = residual_output.residual_raw.float().square()
        capped_residual_square = residual_output.residual_capped.float().square()
        raw_residual_energy = (
            (raw_residual_square * valid_float.float()).flatten(1).sum(dim=1)
            / valid_count.float()
        )
        capped_residual_energy = (
            (capped_residual_square * valid_float.float()).flatten(1).sum(dim=1)
            / valid_count.float()
        )


        low_bypass = self._target_action_masked_mean(raw_residual_energy, low)
        invalid_teacher = geometry_valid & ~teacher_valid
        invalid_bypass = self._target_action_masked_mean(
            raw_residual_energy, invalid_teacher
        )
        residual_l2 = raw_residual_energy.mean()

        utility_enabled = bool(
            self.target_module_config.get("target_action_utility_enabled", True)
        )
        utility_temperature = float(
            self.target_module_config.get("target_action_utility_temperature", 0.002)
        )
        if utility_temperature <= 0:
            raise ValueError("target_action_utility_temperature must be positive.")
        utility_target = torch.sigmoid(
            (weighted_off - weighted_on.detach()) / utility_temperature
        )
        utility_per_sample = F.binary_cross_entropy_with_logits(
            residual_output.utility_logit.float(),
            utility_target.detach().float(),
            reduction="none",
        )
        utility_loss = (
            self._target_action_masked_mean(utility_per_sample, teacher_valid)
            if utility_enabled
            else residual_output.utility_logit.sum() * 0.0
        )
        utility_positive = teacher_valid & (weighted_off > weighted_on.detach())
        utility_negative = teacher_valid & ~utility_positive
        utility_auc_valid = utility_positive.any() & utility_negative.any()
        if bool(utility_auc_valid.item()):
            positive_scores = residual_output.utility_prob[utility_positive]
            negative_scores = residual_output.utility_prob[utility_negative]
            comparisons = positive_scores[:, None] - negative_scores[None, :]
            utility_pair_scores = (
                (comparisons > 0).float() + 0.5 * (comparisons == 0).float()
            )
            utility_auc_score_sum = utility_pair_scores.sum()
            utility_auc_pair_count = utility_pair_scores.new_tensor(
                float(utility_pair_scores.numel())
            )
            utility_auc = utility_auc_score_sum / utility_auc_pair_count
        else:
            utility_auc = residual_output.utility_prob.sum() * 0.0
            utility_auc_score_sum = utility_auc.detach() * 0.0
            utility_auc_pair_count = utility_auc.detach() * 0.0

        shuffled_ranking = residual_l2 * 0.0
        shuffled_fallback = residual_l2 * 0.0
        shuffled_gap = residual_l2.detach() * 0.0
        shuffled_correct_minus_off = residual_l2.detach() * 0.0
        shuffled_wrong_minus_off = residual_l2.detach() * 0.0
        shuffled_reference_only_gap = residual_l2.detach() * 0.0
        shuffled_reference_only_positive_fraction = residual_l2.detach() * 0.0
        shuffled_token_only_gap = residual_l2.detach() * 0.0
        shuffled_token_only_positive_fraction = residual_l2.detach() * 0.0
        local_reference_probe_metrics = {
            distance_cm: {
                "gap": residual_l2.detach() * 0.0,
                "gap_sum": residual_l2.detach() * 0.0,
                "positive_fraction": residual_l2.detach() * 0.0,
                "positive_count": residual_l2.detach() * 0.0,
                "active_count": residual_l2.detach() * 0.0,
            }
            for distance_cm in (1, 2, 5)
        }
        shuffled_positive_fraction = residual_l2.detach() * 0.0
        shuffled_valid_fraction = residual_l2.detach() * 0.0
        shuffled_reference_distance = residual_l2.detach() * 0.0
        shuffled_gap_sum = residual_l2.detach() * 0.0
        shuffled_positive_count = residual_l2.detach() * 0.0
        shuffled_active_count = residual_l2.detach() * 0.0
        shuffled_every = int(
            self.target_module_config.get("target_action_shuffled_every", 0)
        )
        decompose_counterfactual = bool(
            self.target_module_config.get(
                "target_action_counterfactual_decomposition_enabled",
                False,
            )
        )
        local_reference_probe_enabled = bool(
            self.target_module_config.get(
                "target_action_local_reference_probe_enabled", False
            )
        )
        if local_reference_probe_enabled and not decompose_counterfactual:
            raise ValueError(
                "target_action_local_reference_probe_enabled requires "
                "target_action_counterfactual_decomposition_enabled."
            )
        if shuffled_every < 0:
            raise ValueError("target_action_shuffled_every must be non-negative.")
        scheduled_step = self._training_step + 1
        if (
            shuffled_every > 0
            and base_action.shape[0] > 1
            and scheduled_step % shuffled_every == 0
        ):
            branch_size = int(
                self.target_module_config.get(
                    "target_action_shuffled_batch_size", 1
                )
            )
            if branch_size <= 0:
                raise ValueError(
                    "target_action_shuffled_batch_size must be positive."
                )
            branch_size = min(branch_size, int(base_action.shape[0]) - 1)
            candidates = torch.arange(
                base_action.shape[0], device=base_action.device
            )[supervised]
            selected, active = self._fixed_counterfactual_indices(
                candidates,
                branch_size=branch_size,
                source_batch_size=int(base_action.shape[0]),
                offset=(scheduled_step // shuffled_every) * branch_size,
            )


            local_reference_selected_active = active.clone()
            _, full_gate, _ = self._target_action_reliability(target_output)
            target_sample_valid = full_gate.reshape(-1) > 0
            wrong, separation, pair_active = self._farthest_reference_indices(
                target_output.current_reference,
                selected,
                target_sample_valid,
            )
            active = active * pair_active.to(
                device=active.device, dtype=active.dtype
            )
            shuffled_reference_distance = self._target_action_masked_mean(
                separation, active
            )
            current_valid, _, _ = self._target_action_reliability(target_output)
            agent_position = target_output.auxiliary.get("agent_position_world")
            agent_valid = target_output.auxiliary.get("agent_position_valid")
            current_target_tokens = target_output.current_tokens
            current_reference = target_output.current_reference
            if bool(
                self.target_module_config.get(
                    "target_action_detach_target_condition", False
                )
            ):
                current_target_tokens = current_target_tokens.detach()
                current_reference = current_reference.detach()
                if torch.is_tensor(agent_position):
                    agent_position = agent_position.detach()
                if torch.is_tensor(agent_valid):
                    agent_valid = agent_valid.detach()
            unit_gate = detached_base_action.new_ones(branch_size)
            selected_timestep = self._scheduler_timestep_to_unit(
                timestep_action.index_select(0, selected),
                self.train_action_scheduler,
            )
            common = {
                "base_action_hidden": detached_base_hidden.index_select(0, selected),
                "base_action": detached_base_action.index_select(0, selected),
                "gate": unit_gate,
                "agent_position_world": self._target_action_index_optional(
                    agent_position, selected
                ),
                "agent_position_valid": self._target_action_index_optional(
                    agent_valid, selected
                ),
                "timestep": selected_timestep,
                "action_valid_mask": action_valid_mask.index_select(
                    0, selected
                ),
            }
            correct_output = self.target_action_residual_expert(
                current_target_tokens=current_target_tokens.index_select(
                    0, selected
                ),
                current_target_valid=current_valid.index_select(0, selected),
                current_reference=current_reference.index_select(
                    0, selected
                ),
                **common,
            )
            wrong_output = self.target_action_residual_expert(
                current_target_tokens=current_target_tokens.index_select(
                    0, wrong
                ),
                current_target_valid=current_valid.index_select(0, wrong),
                current_reference=current_reference.index_select(
                    0, wrong
                ),
                **common,
            )
            if decompose_counterfactual:


                wrong_reference_output = self.target_action_residual_expert(
                    current_target_tokens=current_target_tokens.index_select(
                        0, selected
                    ),
                    current_target_valid=current_valid.index_select(
                        0, selected
                    ),
                    current_reference=current_reference.index_select(0, wrong),
                    **common,
                )
                wrong_token_output = self.target_action_residual_expert(
                    current_target_tokens=current_target_tokens.index_select(
                        0, wrong
                    ),
                    current_target_valid=current_valid.index_select(0, wrong),
                    current_reference=current_reference.index_select(
                        0, selected
                    ),
                    **common,
                )
                if local_reference_probe_enabled:
                    selected_reference = current_reference.index_select(
                        0, selected
                    )
                    selected_valid = current_valid.index_select(0, selected)
                    selected_agent_position = self._target_action_index_optional(
                        agent_position, selected
                    )
                    selected_agent_valid = self._target_action_index_optional(
                        agent_valid, selected
                    )
                    (
                        perturbed_reference,
                        local_reference_row_active,
                    ) = self._local_reference_perturbations(
                        references=selected_reference,
                        target_valid=selected_valid,
                        agent_position_world=selected_agent_position,
                        agent_position_valid=selected_agent_valid,
                        distances_m=(0.01, 0.02, 0.05),
                    )
                    local_reference_batch = torch.cat(
                        (
                            selected_reference.detach().float().unsqueeze(0),
                            perturbed_reference,
                        ),
                        dim=0,
                    )
                    num_local_variants = int(local_reference_batch.shape[0])

                    def _repeat_local_probe(value):
                        if value is None:
                            return None
                        return (
                            value.detach()
                            .unsqueeze(0)
                            .expand(num_local_variants, *value.shape)
                            .reshape(
                                num_local_variants * value.shape[0],
                                *value.shape[1:],
                            )
                        )


                    with torch.no_grad():
                        local_reference_output = self.target_action_residual_expert(
                            current_target_tokens=_repeat_local_probe(
                                current_target_tokens.index_select(0, selected)
                            ),
                            current_target_valid=_repeat_local_probe(
                                selected_valid
                            ),
                            current_reference=local_reference_batch.reshape(
                                num_local_variants * branch_size,
                                *local_reference_batch.shape[2:],
                            ),
                            base_action_hidden=_repeat_local_probe(
                                common["base_action_hidden"]
                            ),
                            base_action=_repeat_local_probe(common["base_action"]),
                            gate=_repeat_local_probe(common["gate"]),
                            agent_position_world=_repeat_local_probe(
                                common["agent_position_world"]
                            ),
                            agent_position_valid=_repeat_local_probe(
                                common["agent_position_valid"]
                            ),
                            timestep=_repeat_local_probe(common["timestep"]),
                            action_valid_mask=_repeat_local_probe(
                                common["action_valid_mask"]
                            ),
                        )
            selected_target = target_action.index_select(0, selected)
            selected_pad = action_is_pad.index_select(0, selected)
            selected_dim_pad = self._target_action_index_optional(
                action_dim_is_pad, selected
            )
            correct_per_sample = self._compute_action_loss_per_sample(
                pred_action=correct_output.action,
                target_action=selected_target,
                action_is_pad=selected_pad,
                action_dim_is_pad=selected_dim_pad,
            )
            wrong_per_sample = self._compute_action_loss_per_sample(
                pred_action=wrong_output.action,
                target_action=selected_target,
                action_is_pad=selected_pad,
                action_dim_is_pad=selected_dim_pad,
            )
            if decompose_counterfactual:
                wrong_reference_per_sample = (
                    self._compute_action_loss_per_sample(
                        pred_action=wrong_reference_output.action,
                        target_action=selected_target,
                        action_is_pad=selected_pad,
                        action_dim_is_pad=selected_dim_pad,
                    )
                )
                wrong_token_per_sample = self._compute_action_loss_per_sample(
                    pred_action=wrong_token_output.action,
                    target_action=selected_target,
                    action_is_pad=selected_pad,
                    action_dim_is_pad=selected_dim_pad,
                )
                if local_reference_probe_enabled:
                    with torch.no_grad():
                        local_reference_per_sample = (
                            self._compute_action_loss_per_sample(
                                pred_action=local_reference_output.action,
                                target_action=_repeat_local_probe(selected_target),
                                action_is_pad=_repeat_local_probe(selected_pad),
                                action_dim_is_pad=_repeat_local_probe(
                                    selected_dim_pad
                                ),
                            ).reshape(num_local_variants, branch_size)
                        )
            selected_weight = (
                per_sample_weight
                if per_sample_weight.ndim == 0
                else per_sample_weight.index_select(0, selected)
            )
            correct_weighted = correct_per_sample * selected_weight
            wrong_weighted = wrong_per_sample * selected_weight
            if decompose_counterfactual:
                wrong_reference_weighted = (
                    wrong_reference_per_sample * selected_weight
                )
                wrong_token_weighted = wrong_token_per_sample * selected_weight
                if local_reference_probe_enabled:
                    local_control_weighted = local_reference_per_sample[0] * (
                        selected_weight.detach()
                        if selected_weight.ndim == 0
                        else selected_weight.detach()
                    )
                    local_reference_weighted = local_reference_per_sample[1:] * (
                        selected_weight.detach()
                        if selected_weight.ndim == 0
                        else selected_weight.detach()[None, :]
                    )
            selected_off_weighted = weighted_off.index_select(0, selected)
            shuffled_gap = self._target_action_masked_mean(
                wrong_weighted - correct_weighted, active
            )
            shuffled_correct_minus_off = self._target_action_masked_mean(
                correct_weighted - selected_off_weighted, active
            )
            shuffled_wrong_minus_off = self._target_action_masked_mean(
                wrong_weighted - selected_off_weighted, active
            )
            if decompose_counterfactual:
                shuffled_reference_only_gap = (
                    self._target_action_masked_mean(
                        wrong_reference_weighted - correct_weighted, active
                    )
                )
                shuffled_reference_only_positive_fraction = (
                    self._target_action_masked_mean(
                        (
                            wrong_reference_weighted > correct_weighted
                        ).float(),
                        active,
                    )
                )
                shuffled_token_only_gap = self._target_action_masked_mean(
                    wrong_token_weighted - correct_weighted, active
                )
                shuffled_token_only_positive_fraction = (
                    self._target_action_masked_mean(
                        (wrong_token_weighted > correct_weighted).float(),
                        active,
                    )
                )
                if local_reference_probe_enabled:
                    local_active = (
                        local_reference_selected_active.bool()
                        & local_reference_row_active
                    ).to(dtype=local_reference_weighted.dtype)
                    local_gap = (
                        local_reference_weighted
                        - local_control_weighted.detach()[None, :]
                    )


                    for distance_index, distance_cm in enumerate((1, 2, 5)):
                        distance_slice = slice(
                            2 * distance_index, 2 * distance_index + 2
                        )
                        distance_gap = local_gap[distance_slice]
                        distance_active = local_active[None, :].expand_as(
                            distance_gap
                        )
                        gap_sum = (distance_gap * distance_active).sum()
                        positive_count = (
                            (distance_gap > 0).to(distance_gap.dtype)
                            * distance_active
                        ).sum()
                        active_count = distance_active.sum()
                        local_reference_probe_metrics[distance_cm] = {
                            "gap": gap_sum / active_count.clamp_min(1.0),
                            "gap_sum": gap_sum,
                            "positive_fraction": positive_count
                            / active_count.clamp_min(1.0),
                            "positive_count": positive_count,
                            "active_count": active_count,
                        }
            shuffled_gap_sum = (
                (wrong_weighted - correct_weighted)
                * active.to(dtype=wrong_weighted.dtype)
            ).sum()
            shuffled_positive_count = (
                (wrong_weighted > correct_weighted).float() * active
            ).sum()
            shuffled_active_count = active.sum()
            shuffled_positive_fraction = self._target_action_masked_mean(
                (wrong_weighted > correct_weighted).float(), active
            )
            shuffled_margin = float(
                self.target_module_config.get(
                    "target_action_shuffled_margin", 0.001
                )
            )
            if shuffled_margin < 0:
                raise ValueError(
                    "target_action_shuffled_margin must be non-negative."
                )
            shuffled_ranking = self._target_action_masked_mean(
                F.relu(shuffled_margin + correct_weighted - wrong_weighted),
                active,
            )
            wrong_valid = action_valid_mask.index_select(0, selected).float()
            wrong_residual_square = wrong_output.residual_raw.float().square()
            wrong_residual_l2 = (
                (wrong_residual_square * wrong_valid).flatten(1).sum(dim=1)
                / wrong_valid.flatten(1).sum(dim=1).clamp_min(1.0)
            )
            shuffled_fallback = self._target_action_masked_mean(
                wrong_residual_l2, active
            )
            shuffled_valid_fraction = active.mean()

        shuffled_objective = str(
            self.target_module_config.get(
                "target_action_shuffled_objective", "legacy_ranking"
            )
        ).strip().lower()
        if shuffled_objective not in {"legacy_ranking", "fallback"}:
            raise ValueError(
                "target_action_shuffled_objective must be legacy_ranking or "
                f"fallback, got {shuffled_objective!r}."
            )
        shuffled_loss = (
            shuffled_ranking
            if shuffled_objective == "legacy_ranking"
            else shuffled_fallback
        )

        weights = {
            "on": float(
                self.target_module_config.get("target_action_on_weight", 1.0)
            ),
            "advantage": float(
                self.target_module_config.get(
                    "target_action_advantage_weight", 0.20
                )
            ),
            "shuffled": float(
                self.target_module_config.get(
                    "target_action_shuffled_weight", 0.10
                )
            ),
            "low_bypass": float(
                self.target_module_config.get(
                    "target_action_low_bypass_weight", 0.10
                )
            ),
            "invalid_bypass": float(
                self.target_module_config.get(
                    "target_action_invalid_bypass_weight", 0.0
                )
            ),
            "utility": float(
                self.target_module_config.get("target_action_utility_weight", 0.05)
            ),
            "residual_l2": float(
                self.target_module_config.get(
                    "target_action_residual_l2_weight", 0.001
                )
            ),
        }
        if any(value < 0 for value in weights.values()):
            raise ValueError("Target action residual loss weights must be non-negative.")
        total = (
            weights["on"] * on_loss
            + weights["advantage"] * advantage_ranking
            + weights["shuffled"] * shuffled_loss
            + weights["low_bypass"] * low_bypass
            + weights["invalid_bypass"] * invalid_bypass
            + weights["utility"] * utility_loss
            + weights["residual_l2"] * residual_l2
        )
        metrics = {
            "loss_target/action_on": weights["on"] * float(on_loss.detach().item()),
            "target/action_off_loss_high": float(
                off_loss_high.detach().item()
            ),
            "target/action_on_loss_high": float(on_loss_high.detach().item()),
            "target/action_off_loss_supervised": float(off_loss.detach().item()),
            "target/action_on_loss_supervised": float(on_loss.detach().item()),
            "loss_target/action_advantage_ranking": weights["advantage"]
            * float(advantage_ranking.detach().item()),
            "loss_target/action_shuffled_ranking": (
                weights["shuffled"] * float(shuffled_ranking.detach().item())
                if shuffled_objective == "legacy_ranking"
                else 0.0
            ),
            "loss_target/action_shuffled_fallback": (
                weights["shuffled"] * float(shuffled_fallback.detach().item())
                if shuffled_objective == "fallback"
                else 0.0
            ),
            "loss_target/action_low_bypass": weights["low_bypass"]
            * float(low_bypass.detach().item()),
            "loss_target/action_invalid_bypass": weights["invalid_bypass"]
            * float(invalid_bypass.detach().item()),
            "loss_target/action_utility": weights["utility"]
            * float(utility_loss.detach().item()),
            "loss_target/action_residual_l2": weights["residual_l2"]
            * float(residual_l2.detach().item()),
            "target/action_advantage_mean": float(advantage.detach().item()),
            "target/action_advantage_mean_high": float(
                advantage_high.detach().item()
            ),
            "target/action_advantage_sum": float(
                advantage_sum.detach().item()
            ),
            "target/action_high_teacher_count": float(
                high_teacher_count.detach().item()
            ),
            "target/action_supervised_count": float(
                supervised_count.detach().item()
            ),
            "target/action_advantage_positive_count": float(
                advantage_positive_count.detach().item()
            ),
            "target/action_advantage_positive_fraction": float(
                advantage_positive_fraction.detach().item()
            ),
            "target/action_advantage_positive_fraction_high": float(
                advantage_positive_fraction_high.detach().item()
            ),
            "target/action_supervised_fraction": float(
                supervised.float().mean().item()
            ),
            "target/action_geometry_valid_fraction": float(
                geometry_valid.float().mean().item()
            ),
            "target/action_reference_geometry_valid_fraction": float(
                target_output.auxiliary[
                    "target_action_reference_geometry_valid_fraction"
                ]
                .float()
                .mean()
                .item()
            ),
            "target/action_require_triangulated_reference": float(
                bool(
                    self.target_module_config.get(
                        "target_action_require_triangulated_reference", False
                    )
                )
            ),
            "target/action_invalid_teacher_fraction": float(
                invalid_teacher.float().mean().item()
            ),
            "target/action_supervision_scope_is_high": float(
                supervision_scope == "high_teacher"
            ),
            "target/action_supervision_scope_is_teacher_valid": float(
                supervision_scope == "teacher_valid"
            ),
            "target/action_supervision_scope_is_geometry_valid": float(
                supervision_scope == "geometry_valid"
            ),
            "target/action_high_teacher_fraction": float(high.float().mean().item()),
            "target/action_low_teacher_fraction": float(low.float().mean().item()),
            "target/action_teacher_valid_fraction": float(
                teacher_valid.float().mean().item()
            ),
            "target/action_shuffled_gap": float(shuffled_gap.detach().item()),
            "target/action_shuffled_correct_minus_off": float(
                shuffled_correct_minus_off.detach().item()
            ),
            "target/action_shuffled_wrong_minus_off": float(
                shuffled_wrong_minus_off.detach().item()
            ),
            "target/action_shuffled_reference_only_gap": float(
                shuffled_reference_only_gap.detach().item()
            ),
            "target/action_shuffled_reference_only_positive_fraction": float(
                shuffled_reference_only_positive_fraction.detach().item()
            ),
            "target/action_shuffled_token_only_gap": float(
                shuffled_token_only_gap.detach().item()
            ),
            "target/action_shuffled_token_only_positive_fraction": float(
                shuffled_token_only_positive_fraction.detach().item()
            ),
            "target/action_counterfactual_decomposition_enabled": float(
                self.target_module_config.get(
                    "target_action_counterfactual_decomposition_enabled",
                    False,
                )
            ),
            "target/action_local_reference_probe_enabled": float(
                local_reference_probe_enabled
            ),
            **{
                f"target/action_local_reference_{distance_cm}cm_{metric_name}": float(
                    value.detach().item()
                )
                for distance_cm, distance_metrics in local_reference_probe_metrics.items()
                for metric_name, value in distance_metrics.items()
            },
            "target/action_shuffled_fallback_rms": float(
                shuffled_fallback.detach().clamp_min(0.0).sqrt().item()
            ),
            "target/action_shuffled_objective_is_fallback": float(
                shuffled_objective == "fallback"
            ),
            "target/action_shuffled_gap_sum": float(
                shuffled_gap_sum.detach().item()
            ),
            "target/action_shuffled_positive_count": float(
                shuffled_positive_count.detach().item()
            ),
            "target/action_shuffled_active_count": float(
                shuffled_active_count.detach().item()
            ),
            "target/action_shuffled_positive_fraction": float(
                shuffled_positive_fraction.detach().item()
            ),
            "target/action_shuffled_valid_fraction": float(
                shuffled_valid_fraction.detach().item()
            ),
            "target/action_shuffled_reference_distance_m": float(
                shuffled_reference_distance.detach().item()
            ),
            "target/action_utility_mean": float(
                residual_output.utility_prob.detach().float().mean().item()
            ),
            "target/action_utility_auc_batch": float(
                utility_auc.detach().item()
            ),
            "target/action_utility_auc_score_sum": float(
                utility_auc_score_sum.detach().item()
            ),
            "target/action_utility_auc_pair_count": float(
                utility_auc_pair_count.detach().item()
            ),
            "target/action_utility_auc_valid": float(
                utility_auc_valid.detach().float().item()
            ),
            "target/action_utility_enabled": float(utility_enabled),
            "target/action_utility_target_mean": float(
                self._target_action_masked_mean(
                    utility_target.detach(), teacher_valid
                ).item()
            ),
            "target/action_gate_mean": float(
                target_output.auxiliary["target_action_final_gate"]
                .float()
                .mean()
                .item()
            ),
            "target/action_cap_saturation_fraction": float(
                residual_output.cap_saturated.detach().float().mean().item()
            ),
            "target/action_conditioned_residual_raw_rms": float(
                residual_output.conditioned_residual_raw.detach()
                .float()
                .square()
                .mean()
                .sqrt()
                .item()
            ),
            "target/action_null_residual_raw_rms": float(
                residual_output.null_residual_raw.detach()
                .float()
                .square()
                .mean()
                .sqrt()
                .item()
            ),
            "target/action_conditional_minus_null_enabled": float(
                self.target_action_residual_expert
                .conditional_minus_null_enabled
            ),
            "target/action_geometry_contrast_enabled": float(
                self.target_action_residual_expert.geometry_contrast_enabled
            ),
            "target/action_target_condition_detached": float(
                bool(
                    self.target_module_config.get(
                        "target_action_detach_target_condition", False
                    )
                )
            ),
            "target/action_global_masked_mean_enabled": float(
                bool(
                    self.target_module_config.get(
                        "target_action_global_masked_mean_enabled", False
                    )
                )
            ),
            "target/action_residual_rms": float(
                capped_residual_energy.detach().mean().sqrt().item()
            ),
            "target/action_residual_raw_rms": float(
                raw_residual_energy.detach().mean().sqrt().item()
            ),
        }
        return total, metrics

    @staticmethod
    def _attach_target_injection_diagnostics(target_output, target_kv_cache) -> None:
        """Attach per-replan KV/FiLM pre/post reliability RMS summaries."""

        if target_output is None or target_kv_cache is None:
            return
        layers = list(target_kv_cache.get("double", ())) + list(
            target_kv_cache.get("single", ())
        )
        for prefix in ("kv", "film"):
            before_sum = None
            after_sum = None
            total_calls = 0
            for layer in layers:
                if layer is None:
                    continue
                layer_before = layer.get(f"_diag_{prefix}_rms_before_sum")
                layer_after = layer.get(f"_diag_{prefix}_rms_after_sum")
                calls = int(layer.get(f"_diag_{prefix}_calls", 0))
                if (
                    calls <= 0
                    or not torch.is_tensor(layer_before)
                    or not torch.is_tensor(layer_after)
                ):
                    continue
                before_sum = (
                    layer_before if before_sum is None else before_sum + layer_before
                )
                after_sum = layer_after if after_sum is None else after_sum + layer_after
                total_calls += calls
            if before_sum is None or after_sum is None or total_calls <= 0:
                continue
            target_output.auxiliary[
                f"target_{prefix}_rms_before_reliability"
            ] = (before_sum / total_calls).detach()
            target_output.auxiliary[
                f"target_{prefix}_rms_after_reliability"
            ] = (after_sum / total_calls).detach()

    @staticmethod
    def _permute_target_kv_cache(
        target_kv_cache: Optional[dict[str, Any]],
        permutation: torch.Tensor,
        *,
        source_batch_size: Optional[int] = None,
    ) -> Optional[dict[str, Any]]:
        """Create a batch-shuffled counterfactual cache without mutation."""

        if target_kv_cache is None:
            return None
        batch = int(
            permutation.numel()
            if source_batch_size is None
            else source_batch_size
        )
        shuffled = {
            key: value
            for key, value in target_kv_cache.items()
            if key not in {"double", "single"}
        }
        for block_name in ("double", "single"):
            shuffled_layers = []
            for layer in target_kv_cache.get(block_name, ()):
                if layer is None:
                    shuffled_layers.append(None)
                    continue
                shuffled_layer = {}
                for key, value in layer.items():
                    if (
                        torch.is_tensor(value)
                        and value.ndim > 0
                        and value.shape[0] == batch
                    ):
                        shuffled_layer[key] = value.index_select(
                            0, permutation.to(value.device)
                        )
                    else:
                        shuffled_layer[key] = value
                shuffled_layers.append(shuffled_layer)
            shuffled[block_name] = shuffled_layers
        return shuffled

    @staticmethod
    def _without_target_reliability_gain(
        target_kv_cache: Optional[dict[str, Any]],
    ) -> Optional[dict[str, Any]]:
        """Copy a Target3D cache while removing only runtime gate amplitudes."""

        if target_kv_cache is None:
            return None
        copied = {
            key: value
            for key, value in target_kv_cache.items()
            if key not in {"double", "single"}
        }
        for block_name in ("double", "single"):
            copied_layers = []
            for layer in target_kv_cache.get(block_name, ()):
                if layer is None:
                    copied_layers.append(None)
                    continue
                copied_layers.append(
                    {
                        key: value
                        for key, value in layer.items()
                        if key
                        not in {
                            "kv_reliability_gain",
                            "film_reliability_gain",
                        }
                        and not key.startswith("_diag_")
                    }
                )
            copied[block_name] = copied_layers
        return copied

    @staticmethod
    def _farthest_reference_indices(
        references: torch.Tensor,
        correct_indices: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Choose a geometrically distinct valid in-batch negative target."""

        if references.ndim != 3 or references.shape[-1] != 3:
            raise ValueError("references must be [B,N,3].")
        if correct_indices.ndim != 1:
            raise ValueError("correct_indices must be one-dimensional.")
        if valid.ndim != 1 or valid.shape[0] != references.shape[0]:
            raise ValueError("valid must be [B] and align with references.")
        batch_size = int(references.shape[0])
        if batch_size <= 1:
            raise ValueError("farthest-reference negatives require batch size > 1.")
        centers = references.detach().float().mean(dim=1)
        finite = torch.isfinite(centers).all(dim=-1)
        candidate_valid = valid.detach().bool() & finite
        selected_centers = centers.index_select(0, correct_indices)
        distances = torch.cdist(selected_centers, centers)
        rows = torch.arange(correct_indices.numel(), device=references.device)
        allowed = candidate_valid[None].expand_as(distances).clone()
        allowed[rows, correct_indices] = False
        masked_distances = distances.masked_fill(~allowed, float("-inf"))
        farthest = masked_distances.argmax(dim=1)
        pair_active = (
            candidate_valid.index_select(0, correct_indices)
            & allowed.any(dim=1)
        )
        farthest = torch.where(pair_active, farthest, correct_indices)
        separation = distances[rows, farthest]
        separation = torch.where(
            pair_active, separation, torch.zeros_like(separation)
        )
        return farthest.long(), separation, pair_active

    @staticmethod
    def _local_reference_perturbations(
        *,
        references: torch.Tensor,
        target_valid: torch.Tensor,
        agent_position_world: Optional[torch.Tensor],
        agent_position_valid: Optional[torch.Tensor],
        distances_m: tuple[float, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build symmetric centimetre-scale world-reference perturbations."""

        if references.ndim != 3 or references.shape[-1] != 3:
            raise ValueError("references must have shape [B,N,3].")
        batch_size, num_tokens, _ = references.shape
        if target_valid.shape != (batch_size, num_tokens):
            raise ValueError("target_valid must have shape [B,N].")
        if not distances_m or any(
            not math.isfinite(float(distance)) or float(distance) <= 0.0
            for distance in distances_m
        ):
            raise ValueError("distances_m must contain finite positive values.")

        reference = references.detach().float()
        finite_reference = torch.isfinite(reference).all(dim=-1)
        valid = target_valid.detach().to(
            device=reference.device, dtype=torch.bool
        ) & finite_reference
        safe_reference = torch.nan_to_num(
            reference, nan=0.0, posinf=0.0, neginf=0.0
        )
        weights = valid.to(dtype=safe_reference.dtype)
        valid_count = weights.sum(dim=1)
        centroid = (safe_reference * weights[..., None]).sum(dim=1)
        centroid = centroid / valid_count.clamp_min(1.0)[:, None]

        if agent_position_world is None:
            repeated = reference.unsqueeze(0).expand(
                2 * len(distances_m), -1, -1, -1
            ).clone()
            return repeated, torch.zeros(
                batch_size, device=reference.device, dtype=torch.bool
            )
        positions = agent_position_world.detach().float().to(reference.device)
        if positions.shape == (batch_size, 3):
            positions = positions[:, None, :]
        elif (
            positions.ndim != 3
            or positions.shape[0] != batch_size
            or positions.shape[2] != 3
        ):
            raise ValueError(
                "agent_position_world must have shape [B,3] or [B,A,3]."
            )
        num_anchors = int(positions.shape[1])
        if agent_position_valid is None:
            anchor_valid = torch.ones(
                batch_size,
                num_anchors,
                device=reference.device,
                dtype=torch.bool,
            )
        else:
            anchor_valid = agent_position_valid.detach().to(
                device=reference.device, dtype=torch.bool
            )
            if anchor_valid.shape == (batch_size,) and num_anchors == 1:
                anchor_valid = anchor_valid[:, None]
            if anchor_valid.shape != (batch_size, num_anchors):
                raise ValueError(
                    "agent_position_valid must have shape [B,A] (or [B] "
                    "for one anchor)."
                )
        finite_anchor = torch.isfinite(positions).all(dim=-1)
        anchor_valid = anchor_valid & finite_anchor
        safe_positions = torch.nan_to_num(
            positions, nan=0.0, posinf=0.0, neginf=0.0
        )
        anchor_distance = (
            safe_positions - centroid[:, None, :]
        ).square().sum(dim=-1)
        anchor_distance = anchor_distance.masked_fill(~anchor_valid, torch.inf)
        selected_anchor_index = anchor_distance.argmin(dim=1)
        selected_anchor = safe_positions.gather(
            1, selected_anchor_index[:, None, None].expand(-1, 1, 3)
        ).squeeze(1)
        direction = centroid - selected_anchor
        direction_norm = direction.norm(dim=-1)
        row_active = (
            (valid_count > 0)
            & anchor_valid.any(dim=1)
            & torch.isfinite(direction).all(dim=-1)
            & (direction_norm > 1e-8)
        )
        unit_direction = direction / direction_norm.clamp_min(1e-8)[:, None]
        unit_direction = torch.where(
            row_active[:, None], unit_direction, torch.zeros_like(unit_direction)
        )

        perturbations = []
        for distance in distances_m:
            for sign in (1.0, -1.0):
                displacement = (
                    unit_direction[:, None, :]
                    * (sign * float(distance))
                )
                perturbed = torch.where(
                    valid[..., None],
                    reference + displacement,
                    reference,
                )
                perturbations.append(perturbed)
        return torch.stack(perturbations, dim=0).detach(), row_active.detach()

    @staticmethod
    def _select_batch_tree(
        value: Any,
        indices: torch.Tensor,
        *,
        source_batch_size: int,
    ) -> Any:
        """Select batch rows from nested FLUX.2 pre-state structures."""

        if torch.is_tensor(value):
            if value.ndim > 0 and value.shape[0] == source_batch_size:
                return value.index_select(0, indices.to(value.device))
            return value
        if isinstance(value, dict):
            return {
                key: ImageWAM._select_batch_tree(
                    item,
                    indices,
                    source_batch_size=source_batch_size,
                )
                for key, item in value.items()
            }
        if isinstance(value, tuple):
            return tuple(
                ImageWAM._select_batch_tree(
                    item,
                    indices,
                    source_batch_size=source_batch_size,
                )
                for item in value
            )
        if isinstance(value, list):
            return [
                ImageWAM._select_batch_tree(
                    item,
                    indices,
                    source_batch_size=source_batch_size,
                )
                for item in value
            ]
        return value

    @staticmethod
    def _fixed_counterfactual_indices(
        candidates: torch.Tensor,
        *,
        branch_size: int,
        source_batch_size: int,
        offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a fixed-size rank-synchronous counterfactual selection."""

        if candidates.ndim != 1:
            raise ValueError("counterfactual candidates must be a 1D tensor.")
        if branch_size <= 0:
            raise ValueError("counterfactual branch_size must be positive.")
        if source_batch_size <= 0:
            raise ValueError("source_batch_size must be positive.")
        branch_size = min(int(branch_size), int(source_batch_size))
        positions = torch.arange(branch_size, device=candidates.device)
        if candidates.numel() > 0:
            candidate_positions = (positions + int(offset)) % int(
                candidates.numel()
            )
            indices = candidates.index_select(0, candidate_positions)
            active = torch.ones(
                branch_size, device=candidates.device, dtype=torch.float32
            )
        else:
            indices = (positions + int(offset)) % int(source_batch_size)
            active = torch.zeros(
                branch_size, device=candidates.device, dtype=torch.float32
            )
        return indices.long(), active

    @staticmethod
    def _masked_counterfactual_mean(
        values: torch.Tensor, active: torch.Tensor
    ) -> torch.Tensor:
        """Average per-row branch values while keeping dummy graphs alive."""

        if values.ndim != 1 or active.ndim != 1 or values.shape != active.shape:
            raise ValueError(
                "counterfactual values and active mask must be aligned 1D tensors."
            )
        weights = active.to(device=values.device, dtype=values.dtype)
        return (values * weights).sum() / weights.sum().clamp_min(1.0)

    def _counterfactual_action_prediction_flux2(
        self,
        *,
        indices: torch.Tensor,
        target_kv_cache: Optional[dict[str, Any]],
        video_pre: dict[str, Any],
        action_pre: dict[str, Any],
        attention_mask: Any,
        source_batch_size: int,
    ) -> torch.Tensor:
        """Rerun selected rows with a shuffled or absent Target3D cache."""

        counter_video_tokens = self._select_batch_tree(
            video_pre["tokens"], indices, source_batch_size=source_batch_size
        )
        counter_action_tokens = action_pre["tokens"].index_select(0, indices)
        counter_video_freqs = self._select_batch_tree(
            video_pre["freqs"], indices, source_batch_size=source_batch_size
        )
        counter_video_mod = self._select_batch_tree(
            video_pre["t_mod"], indices, source_batch_size=source_batch_size
        )
        counter_action_mod = self._select_batch_tree(
            action_pre["t_mod"], indices, source_batch_size=source_batch_size
        )
        counter_attention_mask = self._select_batch_tree(
            attention_mask, indices, source_batch_size=source_batch_size
        )
        counterfactual_tokens = self.mot(
            embeds_all={
                "video": counter_video_tokens,
                "action": counter_action_tokens,
            },
            attention_mask=counter_attention_mask,
            freqs_all={"video": counter_video_freqs},
            context_all={
                "video": None,
                "action": {
                    "ids": action_pre["ids"].index_select(0, indices),
                    "target_kv_cache": target_kv_cache,
                },
            },
            t_mod_all={
                "video": counter_video_mod,
                "action": counter_action_mod,
            },
        )
        counter_action_pre = {**action_pre, "t_mod": counter_action_mod}
        return self.action_expert.post_dit(
            counterfactual_tokens["action"], counter_action_pre
        )

    def _forward_flux2_target_prefix(
        self,
        *,
        inputs: dict[str, Any],
        source_image: torch.Tensor,
        sample: dict[str, Any],
        joint_flow_timestep: Optional[torch.Tensor] = None,
    ):
        batch_size = int(inputs["ref_image_latents"].shape[0])
        ref_tokens = inputs["ref_image_latents"]
        ref_img_ids = inputs["ref_img_ids"]
        empty_target = ref_tokens.new_zeros(batch_size, 0, ref_tokens.shape[-1])
        empty_target_ids = ref_img_ids.new_zeros(batch_size, 0, ref_img_ids.shape[-1])
        target_text_hidden = inputs["text_hidden_states"]
        target_text_mask = inputs["text_attention_mask"]
        if bool(
            self.target_module_config.get("detach_target_text_features", False)
        ):
            target_text_hidden = target_text_hidden.detach()
            if target_text_mask is not None:
                target_text_mask = target_text_mask.detach()

        def _source_only_features():
            self._debug_flux2_prefix_finite(
                "source_inputs",
                {
                    "ref_tokens": ref_tokens,
                    "ref_img_ids": ref_img_ids,
                    "text_hidden_states": target_text_hidden,
                },
            )
            video_pre = self.video_expert.pre_dit(
                x=empty_target,
                timestep=torch.zeros(
                    batch_size,
                    device=ref_tokens.device,
                    dtype=ref_tokens.dtype,
                ),
                context=target_text_hidden,
                context_mask=target_text_mask,
                ref_image_hidden_states=ref_tokens,
                target_img_ids=empty_target_ids,
                ref_img_ids=ref_img_ids,
            )
            self._debug_flux2_prefix_finite(
                "source_pre_dit",
                {
                    "txt": video_pre["tokens"]["txt"],
                    "img": video_pre["tokens"]["img"],
                    "txt_pe": video_pre["freqs"]["txt"],
                    "img_pe": video_pre["freqs"]["img"],
                    "double_img_mod": video_pre["t_mod"]["double_img"],
                    "double_txt_mod": video_pre["t_mod"]["double_txt"],
                    "single_mod": video_pre["t_mod"]["single"],
                },
            )
            prefix_mask = self._build_mot_attention_mask_flux2(
                batch_size=batch_size,
                txt_len=int(video_pre["txt_len"]),
                target_len=0,
                cond_len=int(video_pre["cond_len"]),
                action_len=0,
                device=ref_tokens.device,
                text_attention_mask=video_pre["text_mask"],
            )
            return self._forward_flux2_video_only(video_pre, prefix_mask)["img"]

        if bool(
            self.target_module_config.get(
                "detach_target_backbone_features", False
            )
        ):
            with torch.no_grad():
                source_features = _source_only_features()
            source_features = source_features.detach()
        else:
            source_features = _source_only_features()

        initial_mask = sample.get("target_masks")
        if initial_mask is not None:
            initial_mask = initial_mask[:, :, 0]
            initial_valid = sample.get("target_mask_valid")
            if initial_valid is not None:
                valid = initial_valid[:, :, 0].to(
                    device=initial_mask.device,
                    dtype=initial_mask.dtype,
                )
                initial_mask = initial_mask * valid[:, :, None, None, None]
        if not bool(
            self.target_module_config.get("use_initial_mask_prompt", True)
        ):
            initial_mask = None
        target_masks = sample.get("target_masks")
        target_mask_valid = sample.get("target_mask_valid")
        target_mask_confidence = sample.get("target_mask_confidence")
        if target_masks is not None:
            target_masks = target_masks[:, :, 0]
        if target_mask_valid is not None:
            target_mask_valid = target_mask_valid[:, :, 0]
        if target_mask_confidence is not None:
            target_mask_confidence = target_mask_confidence[:, :, 0]
        target_output = self._build_target_output(
            image_features=source_features,
            source_image=source_image,
            text_hidden_states=target_text_hidden,
            text_attention_mask=target_text_mask,
            camera_intrinsics_cv=sample.get("camera_intrinsics_cv"),
            world_to_camera_cv=sample.get("world_to_camera_cv"),
            view_valid=sample.get("view_valid"),
            camera_image_size=sample.get("camera_image_size"),
            initial_target_mask=initial_mask,
            target_masks=target_masks,
            target_mask_valid=target_mask_valid,
            target_mask_confidence=target_mask_confidence,
            agent_position_world=sample.get("agent_position_world"),
            agent_position_valid=sample.get("agent_position_valid"),
            apply_training_dropout=True,
        )
        target_output = self._apply_joint_target3d_training(
            target_output=target_output,
            sample=sample,
            text_hidden_states=target_text_hidden,
            text_attention_mask=target_text_mask,
            flow_timestep=joint_flow_timestep,
        )
        if self._target_action_conditioner_enabled():


            return target_output, None
        return target_output, self._build_target_kv_cache(target_output)

    def build_inputs_flux2(self, sample, tiled: bool = False):
        del tiled
        video = sample.get("video")
        next_frame = sample.get("next_frame", sample.get("target_image"))
        current_frame = sample.get("current_frame", sample.get("input_image"))
        if video is not None:
            if video.ndim != 5:
                raise ValueError(f"`sample['video']` must be [B,C,T,H,W], got {tuple(video.shape)}")
            if current_frame is None:
                current_frame = video[:, :, 0]
            if next_frame is None:
                next_frame = video[:, :, -1]
        if current_frame is None or next_frame is None:
            raise ValueError("FLUX.2 stack requires current and target frames, directly or through `video`.")
        current_mask, target_mask, target_mask_valid = self._get_flux2_training_masks(
            sample,
            current_frame=current_frame,
            target_frame=next_frame,
        )
        current_mask_prompt_present = None
        if current_mask is not None:
            current_mask_prompt_present = current_mask.detach().amax(
                dim=(1, 2, 3)
            ) > -0.999

        if "target_latent" in sample and "target_img_ids" in sample:
            target_tokens = sample["target_latent"].to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            target_img_ids = sample["target_img_ids"].to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            if self.mask_enabled and target_tokens.shape[-1] != 2 * int(self.video_expert.rgb_latent_channels):
                raise ValueError("Mask-enabled precomputed `target_latent` must contain concatenated RGB-mask channels.")
        else:
            target_tokens, target_img_ids = self._encode_flux2_joint_tokens(
                next_frame,
                target_mask,
                time_value=0.0,
            )

        if "ref_image_latents" in sample and "ref_img_ids" in sample:
            ref_tokens = sample["ref_image_latents"].to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            ref_img_ids = sample["ref_img_ids"].to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            if self.mask_enabled and ref_tokens.shape[-1] != 2 * int(self.video_expert.rgb_latent_channels):
                raise ValueError("Mask-enabled precomputed `ref_image_latents` must contain concatenated RGB-mask channels.")
        else:
            ref_tokens, ref_img_ids = self._encode_flux2_joint_tokens(
                current_frame,
                current_mask,
                time_value=10.0,
            )

        text_hidden_states, text_attention_mask = self._encode_flux2_text(sample)
        if self.proprio_encoder is not None:
            text_hidden_states, text_attention_mask = self._append_proprio_to_context_if_enabled(
                context=text_hidden_states,
                context_mask=text_attention_mask,
                proprio=sample.get("proprio"),
                source="FLUX.2 training sample",
            )
        action = sample["action"].to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        action_is_pad = sample.get("action_is_pad")
        if action_is_pad is not None:
            action_is_pad = action_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        action_dim_is_pad = sample.get("action_dim_is_pad")
        if action_dim_is_pad is not None:
            action_dim_is_pad = action_dim_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        return {
            "target_latent": target_tokens,
            "target_img_ids": target_img_ids,
            "ref_image_latents": ref_tokens,
            "ref_img_ids": ref_img_ids,
            "text_hidden_states": text_hidden_states,
            "text_attention_mask": text_attention_mask,
            "action": action,
            "action_is_pad": action_is_pad,
            "action_dim_is_pad": action_dim_is_pad,
            "target_mask_valid": target_mask_valid,
            "current_mask_prompt_present": current_mask_prompt_present,
        }

    def build_inputs_dim(self, sample, tiled: bool = False):
        del tiled
        video = sample.get("video")
        if video is None or video.ndim != 5:
            raise ValueError(f"DIM stack sample requires `video` [B,3,T,H,W], got {None if video is None else tuple(video.shape)}")
        if video.shape[1] != 3:
            raise ValueError(f"DIM stack expects RGB video, got {tuple(video.shape)}")
        source_image = sample.get("current_frame", sample.get("input_image"))
        target_image = sample.get("next_frame", sample.get("target_image"))
        if source_image is None:
            source_image = video[:, :, 0]
        if target_image is None:
            target_image = video[:, :, -1]
        if source_image.shape[-2] % int(self.video_expert.vae_downsample_rate) != 0 or source_image.shape[-1] % int(self.video_expert.vae_downsample_rate) != 0:
            raise ValueError(
                "DIM image spatial dims must be multiples of "
                f"{self.video_expert.vae_downsample_rate}, got {tuple(source_image.shape[-2:])}."
            )
        source_image = source_image.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        target_image = target_image.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        source_latent = self._encode_dim_image_latents(source_image)
        target_latent = self._encode_dim_image_latents(target_image)

        cached_dim_condition = sample.get("dim_condition_hidden_states")
        cached_dim_mask = sample.get("dim_condition_attention_mask")
        cached_text = sample.get("text_hidden_states")
        cached_text_mask = sample.get("text_attention_mask")
        if cached_dim_condition is not None and cached_dim_mask is not None:
            condition, condition_mask = (
                cached_dim_condition.to(device=self.device, dtype=self.torch_dtype, non_blocking=True),
                cached_dim_mask.to(device=self.device, dtype=torch.bool, non_blocking=True),
            )
        elif cached_text is not None and cached_text_mask is not None:
            condition, condition_mask = (
                cached_text.to(device=self.device, dtype=self.torch_dtype, non_blocking=True),
                cached_text_mask.to(device=self.device, dtype=torch.bool, non_blocking=True),
            )
        else:
            instruction = sample.get("instruction", sample.get("prompt"))
            if instruction is None:
                raise ValueError("DIM stack requires `instruction`/`prompt` for online Qwen image+text conditioning.")
            condition, condition_mask = self._encode_dim_condition_online(instruction, source_image)
        if self.proprio_encoder is not None:
            condition, condition_mask = self._append_proprio_to_context_if_enabled(
                context=condition,
                context_mask=condition_mask,
                proprio=sample.get("proprio"),
                source="DIM training sample",
            )

        action = sample["action"].to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        action_is_pad = sample.get("action_is_pad")
        if action_is_pad is not None:
            action_is_pad = action_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        action_dim_is_pad = sample.get("action_dim_is_pad")
        if action_dim_is_pad is not None:
            action_dim_is_pad = action_dim_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        return {
            "target_latent": target_latent,
            "source_latent": source_latent,
            "condition": condition,
            "condition_mask": condition_mask,
            "action": action,
            "action_is_pad": action_is_pad,
            "action_dim_is_pad": action_dim_is_pad,
        }

    @torch.no_grad()
    def _build_mot_attention_mask(
        self,
        video_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> torch.Tensor:
        total_seq_len = video_seq_len + action_seq_len
        mask = torch.zeros((total_seq_len, total_seq_len), dtype=torch.bool, device=device)


        mask[:video_seq_len, :video_seq_len] = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )

        mask[video_seq_len:, video_seq_len:] = True

        first_frame_tokens = min(video_tokens_per_frame, video_seq_len)
        mask[video_seq_len:, :first_frame_tokens] = True
        return mask

    @torch.no_grad()
    def _build_mot_attention_mask_omnigen2(
        self,
        encoder_seq_lengths: list[int],
        seq_lengths: list[int],
        max_video_seq_len: int,
        action_seq_len: int,
        device: torch.device,
        l_effective_ref_img_len: list[list[int]],
    ) -> torch.Tensor:
        batch_size = len(seq_lengths)
        total_seq_len = int(max_video_seq_len) + int(action_seq_len)
        action_start = int(max_video_seq_len)
        mask = torch.zeros(batch_size, total_seq_len, total_seq_len, dtype=torch.bool, device=device)
        for i, (cap_len, video_len) in enumerate(zip(encoder_seq_lengths, seq_lengths)):
            prefix_len = cap_len + sum(l_effective_ref_img_len[i])


            mask[i, :prefix_len, :prefix_len] = True
            mask[i, prefix_len:video_len, :video_len] = True

            mask[i, action_start:, action_start:] = True


            mask[i, action_start:, :prefix_len] = True
        return mask

    @torch.no_grad()
    def _build_mot_attention_mask_ovis_u1(
        self,
        batch_size: int,
        txt_len: int,
        target_len: int,
        cond_len: int,
        action_len: int,
        device: torch.device,
        text_attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        t0 = 0
        x0 = txt_len
        c0 = txt_len + target_len
        a0 = txt_len + target_len + cond_len
        total = a0 + action_len
        joint = torch.zeros(batch_size, total, total, dtype=torch.bool, device=device)

        joint[:, t0:x0, t0:x0] = True
        joint[:, t0:x0, c0:a0] = True
        joint[:, c0:a0, t0:x0] = True
        joint[:, c0:a0, c0:a0] = True

        joint[:, x0:c0, t0:a0] = True

        joint[:, a0:total, t0:x0] = True
        joint[:, a0:total, c0:total] = True
        if text_attention_mask is not None:
            if text_attention_mask.ndim != 2 or tuple(text_attention_mask.shape) != (batch_size, txt_len):
                raise ValueError(
                    "`text_attention_mask` must be [B,txt_len], "
                    f"got {tuple(text_attention_mask.shape)} for B={batch_size}, txt_len={txt_len}"
                )
            text_valid = text_attention_mask.to(device=device, dtype=torch.bool)
            joint[:, :, t0:x0] &= text_valid[:, None, :]

        image_total = target_len + cond_len + action_len
        image_action_start = target_len + cond_len
        image = torch.zeros(batch_size, image_total, image_total, dtype=torch.bool, device=device)
        image[:, :target_len, : target_len + cond_len] = True
        image[:, target_len:image_action_start, target_len:image_action_start] = True
        image[:, image_action_start:, target_len:image_total] = True
        return {"joint_double": joint, "image_double": image, "single": joint.clone()}

    @torch.no_grad()
    def _build_mot_attention_mask_flux2(
        self,
        batch_size: int,
        txt_len: int,
        target_len: int,
        cond_len: int,
        action_len: int,
        device: torch.device,
        clean_action_len: int = 0,
        text_attention_mask: torch.Tensor | None = None,
        clean_action_validity: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if min(
            batch_size,
            txt_len,
            target_len,
            cond_len,
            action_len,
            clean_action_len,
        ) < 0:
            raise ValueError("FLUX.2 attention lengths must be non-negative.")
        t0 = 0
        r0 = txt_len
        x0 = txt_len + cond_len
        a0 = txt_len + cond_len + target_len
        c0 = a0 + action_len
        total = c0 + clean_action_len
        mask = torch.zeros(batch_size, total, total, dtype=torch.bool, device=device)

        mask[:, t0:r0, t0:x0] = True
        mask[:, r0:x0, t0:x0] = True

        mask[:, x0:a0, t0:a0] = True


        mask[:, a0:c0, t0:x0] = True
        mask[:, a0:c0, a0:c0] = True
        if clean_action_len:
            if clean_action_validity is None:
                clean_valid = torch.ones(
                    batch_size,
                    clean_action_len,
                    dtype=torch.bool,
                    device=device,
                )
            else:
                if clean_action_validity.ndim != 2 or tuple(
                    clean_action_validity.shape
                ) != (batch_size, clean_action_len):
                    raise ValueError(
                        "`clean_action_validity` must be [B,clean_action_len], "
                        f"got {tuple(clean_action_validity.shape)} for "
                        f"B={batch_size}, clean_action_len={clean_action_len}."
                    )
                clean_valid = clean_action_validity.to(
                    device=device, dtype=torch.bool
                )


            mask[:, x0:a0, c0:total] = clean_valid[:, None, :]
            mask[:, c0:total, t0:x0] = True
            mask[:, c0:total, c0:total] = clean_valid[:, None, :]
        if text_attention_mask is not None:
            if text_attention_mask.ndim != 2 or tuple(text_attention_mask.shape) != (batch_size, txt_len):
                raise ValueError(
                    "`text_attention_mask` must be [B,txt_len], "
                    f"got {tuple(text_attention_mask.shape)} for B={batch_size}, txt_len={txt_len}"
                )
            text_valid = text_attention_mask.to(device=device, dtype=torch.bool)
            mask[:, :, t0:r0] &= text_valid[:, None, :]
        return {"double_joint": mask, "single": mask.clone()}

    def _compute_video_loss_per_sample(
        self,
        pred_video: torch.Tensor,
        target_video: torch.Tensor,
        image_is_pad: Optional[torch.Tensor],
        include_initial_video_step: bool,
    ) -> torch.Tensor:
        video_loss_token = F.mse_loss(pred_video.float(), target_video.float(), reduction="none").mean(dim=(1, 3, 4))
        if image_is_pad is None:
            return video_loss_token.mean(dim=1)

        temporal_factor = int(self.vae.temporal_downsample_factor)
        if temporal_factor <= 0:
            raise ValueError(f"`vae.temporal_downsample_factor` must be positive, got {temporal_factor}.")
        if image_is_pad.shape[1] < 1:
            raise ValueError("`image_is_pad` must contain at least one frame.")
        if (image_is_pad.shape[1] - 1) % temporal_factor != 0:
            raise ValueError(
                "Cannot align `image_is_pad` with video latent steps: "
                f"num_frames={image_is_pad.shape[1]}, temporal_downsample_factor={temporal_factor}."
            )

        tail_is_pad = image_is_pad[:, 1:]
        latent_tail_is_pad = tail_is_pad.view(image_is_pad.shape[0], -1, temporal_factor).all(dim=2)
        if include_initial_video_step:
            video_is_pad = torch.cat([image_is_pad[:, :1], latent_tail_is_pad], dim=1)
        else:
            video_is_pad = latent_tail_is_pad

        if video_is_pad.shape[1] != video_loss_token.shape[1]:
            raise ValueError(
                "Video-loss mask shape mismatch: "
                f"mask steps={video_is_pad.shape[1]}, loss steps={video_loss_token.shape[1]}."
            )

        valid = (~video_is_pad).to(device=video_loss_token.device, dtype=video_loss_token.dtype)
        valid_sum = valid.sum(dim=1).clamp(min=1.0)
        return (video_loss_token * valid).sum(dim=1) / valid_sum

    def _compute_action_loss_per_sample(
        self,
        pred_action: torch.Tensor,
        target_action: torch.Tensor,
        action_is_pad: Optional[torch.Tensor],
        action_dim_is_pad: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        action_loss_dim = F.mse_loss(pred_action.float(), target_action.float(), reduction="none")
        if action_dim_is_pad is not None:
            dim_valid = (~action_dim_is_pad).to(device=action_loss_dim.device, dtype=action_loss_dim.dtype)
            dim_valid_sum = dim_valid.sum(dim=1).clamp(min=1.0).unsqueeze(1)
            action_loss_token = (action_loss_dim * dim_valid.unsqueeze(1)).sum(dim=2) / dim_valid_sum
        else:
            action_loss_token = action_loss_dim.mean(dim=2)

        if action_is_pad is not None:
            valid = (~action_is_pad).to(device=action_loss_token.device, dtype=action_loss_token.dtype)
            valid_sum = valid.sum(dim=1).clamp(min=1.0)
            return (action_loss_token * valid).sum(dim=1) / valid_sum
        return action_loss_token.mean(dim=1)

    def _training_loss_omnigen2(self, sample, tiled: bool = False):
        debug_every = int(os.environ.get("IMAGEWAM_DEBUG_OMNIGEN2_FORWARD_EVERY", "0") or "0")
        debug_threshold = float(os.environ.get("IMAGEWAM_DEBUG_OMNIGEN2_FORWARD_THRESHOLD", "0") or "0")
        debug_forward = debug_every > 0 or debug_threshold > 0
        debug_step = int(getattr(self, "_omnigen2_forward_debug_step", 0)) + 1
        self._omnigen2_forward_debug_step = debug_step
        debug_segments: list[tuple[str, float]] = []
        debug_meta: dict[str, Any] = {}

        def _sync_and_mark(name: str, start_time: float) -> float:
            if debug_forward and self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            now = time.perf_counter()
            if debug_forward:
                debug_segments.append((name, now - start_time))
            return now

        if debug_forward and self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        inputs = self.build_inputs_omnigen2(sample, tiled=tiled)
        t0 = _sync_and_mark("build_inputs", t0)
        target_latent = inputs["target_latent"]
        action = inputs["action"]
        batch_size = target_latent.shape[0]

        noise_video = torch.randn_like(target_latent)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=target_latent.dtype,
        )
        noisy_latent = self.train_video_scheduler.add_noise(target_latent, noise_video, timestep_video)
        target_video = self.train_video_scheduler.training_target(target_latent, noise_video, timestep_video)

        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.train_action_scheduler.training_target(action, noise_action, timestep_action)
        t0 = _sync_and_mark("noise_sched", t0)

        video_pre = self.video_expert.pre_dit(
            x=noisy_latent,
            timestep=timestep_video,
            context=inputs["text_hidden_states"],
            context_mask=inputs["text_attention_mask"],
            ref_image_hidden_states=inputs["ref_image_latents"],
        )
        t0 = _sync_and_mark("video_pre", t0)
        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
        )
        t0 = _sync_and_mark("action_pre", t0)

        video_tokens = video_pre["tokens"]
        action_tokens = action_pre["tokens"]
        attention_mask = self._build_mot_attention_mask_omnigen2(
            encoder_seq_lengths=video_pre["encoder_seq_lengths"],
            seq_lengths=video_pre["seq_lengths"],
            max_video_seq_len=video_tokens.shape[1],
            action_seq_len=action_tokens.shape[1],
            l_effective_ref_img_len=video_pre.get("l_effective_ref_img_len"),
            device=video_tokens.device,
        )
        if debug_forward:
            debug_meta = {
                "B": int(batch_size),
                "video_seq": int(video_tokens.shape[1]),
                "action_seq": int(action_tokens.shape[1]),
                "cap_min": int(min(video_pre["encoder_seq_lengths"])),
                "cap_max": int(max(video_pre["encoder_seq_lengths"])),
                "seq_min": int(min(video_pre["seq_lengths"])),
                "seq_max": int(max(video_pre["seq_lengths"])),
                "target_shape": tuple(target_latent.shape),
                "action_shape": tuple(action.shape),
            }
        t0 = _sync_and_mark("mask", t0)
        tokens_out = self.mot(
            embeds_all={"video": video_tokens, "action": action_tokens},
            attention_mask=attention_mask,
            freqs_all={"video": video_pre["freqs"], "action": action_pre["freqs"]},
            context_all={"video": None, "action": None},
            t_mod_all={"video": video_pre["t_mod"], "action": action_pre["t_mod"]},
        )
        t0 = _sync_and_mark("mot", t0)

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)

        video_loss_per_sample = F.mse_loss(pred_video.float(), target_video.float(), reduction="none").mean(dim=(1, 2, 3))
        video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
            video_loss_per_sample.device, dtype=video_loss_per_sample.dtype
        )
        loss_video = (video_loss_per_sample * video_weight).mean()

        action_loss_per_sample = self._compute_action_loss_per_sample(
            pred_action=pred_action,
            target_action=target_action,
            action_is_pad=inputs["action_is_pad"],
            action_dim_is_pad=inputs.get("action_dim_is_pad"),
        )
        action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
            action_loss_per_sample.device, dtype=action_loss_per_sample.dtype
        )
        loss_action = (action_loss_per_sample * action_weight).mean()

        loss_total = self.loss_lambda_video * loss_video + self.loss_lambda_action * loss_action
        t0 = _sync_and_mark("post_loss", t0)
        if debug_forward:
            total_debug = sum(value for _, value in debug_segments)
            should_log = (debug_every > 0 and debug_step % debug_every == 0) or (
                debug_threshold > 0 and total_debug >= debug_threshold
            )
            phase_names = ["build_inputs", "noise_sched", "video_pre", "action_pre", "mask", "mot", "post_loss"]
            segment_dict = dict(debug_segments)
            durations = [float(segment_dict.get(name, 0.0)) for name in phase_names]
            arrivals = []
            cumulative = 0.0
            for value in durations:
                cumulative += value
                arrivals.append(cumulative)
            peak_gib = (
                torch.cuda.max_memory_allocated(self.device) / (1024**3)
                if self.device.type == "cuda"
                else 0.0
            )
            meta_values = [
                float(debug_step),
                1.0 if should_log else 0.0,
                float(debug_meta.get("B", 0)),
                float(debug_meta.get("video_seq", 0)),
                float(debug_meta.get("action_seq", 0)),
                float(debug_meta.get("cap_min", 0)),
                float(debug_meta.get("cap_max", 0)),
                float(debug_meta.get("seq_min", 0)),
                float(debug_meta.get("seq_max", 0)),
                float(peak_gib),
            ]
            profile_values = durations + arrivals + meta_values
            self._last_omnigen2_forward_profile = {
                "phase_names": phase_names,
                "num_phases": len(phase_names),
            }
            self._last_omnigen2_forward_profile_tensor = torch.tensor(
                profile_values,
                device=loss_total.device,
                dtype=torch.float32,
            )
        return loss_total, {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
        }

    def _training_loss_ovis_u1(self, sample, tiled: bool = False):
        inputs = self.build_inputs_ovis_u1(sample, tiled=tiled)
        target_latent = inputs["target_latent"]
        action = inputs["action"]
        batch_size = int(target_latent.shape[0])

        noise_video = torch.randn_like(target_latent)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=target_latent.dtype,
        )
        noisy_latent = self.train_video_scheduler.add_noise(target_latent, noise_video, timestep_video)
        target_video = self.train_video_scheduler.training_target(target_latent, noise_video, timestep_video)

        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.train_action_scheduler.training_target(action, noise_action, timestep_action)

        video_pre = self.video_expert.pre_dit(
            x=noisy_latent,
            timestep=self._scheduler_timestep_to_unit(timestep_video, self.train_video_scheduler),
            context=inputs["text_hidden_states"],
            context_mask=inputs["text_attention_mask"],
            ref_image_hidden_states=inputs["ref_image_latents"],
            target_img_ids=inputs["target_img_ids"],
            ref_img_ids=inputs["ref_img_ids"],
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=self._scheduler_timestep_to_unit(timestep_action, self.train_action_scheduler),
        )
        attention_mask = self._build_mot_attention_mask_ovis_u1(
            batch_size=batch_size,
            txt_len=int(video_pre["txt_len"]),
            target_len=int(video_pre["target_len"]),
            cond_len=int(video_pre["cond_len"]),
            action_len=int(action_pre["tokens"].shape[1]),
            device=noisy_latent.device,
            text_attention_mask=video_pre["text_mask"],
        )
        tokens_out = self.mot(
            embeds_all={"video": video_pre["tokens"], "action": action_pre["tokens"]},
            attention_mask=attention_mask,
            freqs_all={"video": video_pre["freqs"]},
            context_all={"video": None, "action": {"ids": action_pre["ids"]}},
            t_mod_all={"video": video_pre["t_mod"], "action": action_pre["t_mod"]},
        )
        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)

        video_loss_per_sample = F.mse_loss(
            pred_video.float(), target_video.float(), reduction="none"
        ).flatten(1).mean(dim=1)
        video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
            video_loss_per_sample.device,
            dtype=video_loss_per_sample.dtype,
        )
        loss_video = (video_loss_per_sample * video_weight).mean()
        action_loss_per_sample = self._compute_action_loss_per_sample(
            pred_action=pred_action,
            target_action=target_action,
            action_is_pad=inputs["action_is_pad"],
            action_dim_is_pad=inputs.get("action_dim_is_pad"),
        )
        action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
            action_loss_per_sample.device,
            dtype=action_loss_per_sample.dtype,
        )
        loss_action = (action_loss_per_sample * action_weight).mean()
        loss_total = self.loss_lambda_video * loss_video + self.loss_lambda_action * loss_action
        return loss_total, {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
        }

    def _geometry_alignment_capture_request(self) -> Optional[dict[str, Any]]:
        if not self.geometry_alignment_enabled:
            return None
        return {
            "block_type": str(
                self.geometry_alignment_config.get(
                    "capture_block_type", "single"
                )
            ),
            "layer": int(
                self.geometry_alignment_config.get("capture_layer", 9)
            ),
        }

    def _cross_view_fusion_view_layout_name(
        self,
        *,
        num_views: int,
        image_height: int,
        image_width: int,
    ) -> str:
        layout = str(
            self.cross_view_fusion_config.get("view_layout", "auto")
        ).strip().lower()
        if layout != "auto":
            return layout
        if num_views == 3 and image_height > image_width:
            return str(
                self.cross_view_fusion_config.get(
                    "robotwin_layout", "robotwin"
                )
            )
        return "horizontal" if num_views > 1 else "single"

    def _cross_view_correspondence_ramp(self) -> float:
        config = self.cross_view_fusion_config.get(
            "correspondence_supervision", {}
        )
        start = int(config.get("loss_start_step", 0))
        ramp_steps = int(config.get("loss_ramp_steps", 25))
        if start < 0 or ramp_steps < 0:
            raise ValueError(
                "Cross-view correspondence loss start/ramp steps must be non-negative."
            )
        if self._training_step < start:
            return 0.0
        if ramp_steps == 0:
            return 1.0
        return min(
            max((self._training_step - start + 1) / float(ramp_steps), 0.0),
            1.0,
        )

    def _build_cross_view_fusion_context(
        self,
        *,
        source_image: torch.Tensor,
        target_masks: Optional[torch.Tensor],
        target_mask_valid: Optional[torch.Tensor],
        target_mask_confidence: Optional[torch.Tensor],
        camera_intrinsics_cv: Optional[torch.Tensor],
        world_to_camera_cv: Optional[torch.Tensor],
        view_valid: Optional[torch.Tensor],
        camera_image_size: Optional[torch.Tensor],
        mask_prompt_present: Optional[torch.Tensor] = None,
        correspondence_supervision: bool = False,
        strict: bool,
    ) -> Optional[dict[str, Any]]:
        """Build a causal current-frame fusion payload."""

        if not self.cross_view_fusion_enabled:
            return None
        if self.cross_view_fusion_module is None:
            raise RuntimeError(
                "cross_view_fusion is enabled but its module is unavailable."
            )
        if source_image.ndim == 3:
            source_image = source_image.unsqueeze(0)
        if source_image.ndim != 4:
            raise ValueError(
                "Cross-view fusion source_image must be [B,C,H,W], got "
                f"{tuple(source_image.shape)}."
            )
        batch_size = int(source_image.shape[0])
        target_masks = self._camera_value_at(
            target_masks, time_index=0, trailing_dims=3
        )
        target_mask_valid = self._camera_value_at(
            target_mask_valid, time_index=0, trailing_dims=0
        )
        target_mask_confidence = self._camera_value_at(
            target_mask_confidence, time_index=0, trailing_dims=0
        )
        camera_intrinsics_cv = self._camera_value_at(
            camera_intrinsics_cv, time_index=0, trailing_dims=2
        )
        world_to_camera_cv = self._camera_value_at(
            world_to_camera_cv, time_index=0, trailing_dims=2
        )
        view_valid = self._camera_value_at(
            view_valid, time_index=0, trailing_dims=0
        )
        camera_image_size = self._camera_value_at(
            camera_image_size, time_index=0, trailing_dims=1
        )
        required = {
            "target_masks": target_masks,
            "camera_intrinsics_cv": camera_intrinsics_cv,
            "world_to_camera_cv": world_to_camera_cv,
            "camera_image_size": camera_image_size,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            if strict:
                raise ValueError(
                    "Causal cross-view fusion requires current target masks and "
                    f"calibration; missing={missing}."
                )
            return None

        def _ensure_batch(value: torch.Tensor) -> torch.Tensor:
            if value.shape[0] != batch_size:
                if batch_size != 1:
                    raise ValueError(
                        "Unbatched cross-view input is supported only for B=1."
                    )
                value = value.unsqueeze(0)
            return value

        target_masks = _ensure_batch(target_masks)
        camera_intrinsics_cv = _ensure_batch(camera_intrinsics_cv)
        world_to_camera_cv = _ensure_batch(world_to_camera_cv)
        camera_image_size = _ensure_batch(camera_image_size)
        if target_masks.ndim != 5 or int(target_masks.shape[2]) != 1:
            raise ValueError(
                "Current target masks must be [B,V,1,H,W], got "
                f"{tuple(target_masks.shape)}."
            )
        num_views = int(target_masks.shape[1])
        if num_views < 2:
            if strict:
                raise ValueError("Cross-view fusion requires at least two views.")
            return None
        expected = {
            "camera_intrinsics_cv": (batch_size, num_views, 3, 3),
            "world_to_camera_cv": (batch_size, num_views, 4, 4),
            "camera_image_size": (batch_size, num_views, 2),
        }
        for name, value in (
            ("camera_intrinsics_cv", camera_intrinsics_cv),
            ("world_to_camera_cv", world_to_camera_cv),
            ("camera_image_size", camera_image_size),
        ):
            if tuple(value.shape) != expected[name]:
                raise ValueError(
                    f"{name} must be {expected[name]}, got {tuple(value.shape)}."
                )

        if target_mask_valid is None:
            target_mask_valid = torch.ones(
                batch_size, num_views, dtype=torch.bool
            )
        else:
            target_mask_valid = _ensure_batch(target_mask_valid)
        if target_mask_confidence is None:
            target_mask_confidence = torch.ones(
                batch_size, num_views, dtype=torch.float32
            )
        else:
            target_mask_confidence = _ensure_batch(target_mask_confidence)
        if view_valid is None:
            view_valid = torch.ones(
                batch_size, num_views, dtype=torch.bool
            )
        else:
            view_valid = _ensure_batch(view_valid)
        for name, value in (
            ("target_mask_valid", target_mask_valid),
            ("target_mask_confidence", target_mask_confidence),
            ("view_valid", view_valid),
        ):
            if tuple(value.shape) != (batch_size, num_views):
                raise ValueError(
                    f"{name} must be [B,V], got {tuple(value.shape)}."
                )
        supervision_mask_validity = target_mask_valid.bool()
        if mask_prompt_present is not None:
            if tuple(mask_prompt_present.shape) != (batch_size,):
                raise ValueError(
                    "mask_prompt_present must be [B], got "
                    f"{tuple(mask_prompt_present.shape)}."
                )
            target_mask_valid = target_mask_valid.bool() & mask_prompt_present[
                :, None
            ].bool().to(target_mask_valid.device)

        image_height, image_width = map(int, source_image.shape[-2:])
        layout = self._cross_view_fusion_view_layout_name(
            num_views=num_views,
            image_height=image_height,
            image_width=image_width,
        )
        view_feature_size = tuple(
            int(value)
            for value in self.cross_view_fusion_config.get(
                "view_feature_size", (14, 14)
            )
        )
        if len(view_feature_size) != 2 or min(view_feature_size) <= 0:
            raise ValueError(
                "cross_view_fusion.view_feature_size must be [height,width]."
            )
        payload = {
            "module": self.cross_view_fusion_module,
            "block_type": str(
                self.cross_view_fusion_config.get("block_type", "single")
            ).strip().lower(),
            "layer": int(self.cross_view_fusion_config.get("layer", 9)),
            "image_height": image_height,
            "image_width": image_width,
            "num_views": num_views,
            "view_layout": layout,
            "view_feature_size": view_feature_size,
            "target_masks": target_masks.to(
                self.device, dtype=torch.float32, non_blocking=True
            ),
            "mask_validity": target_mask_valid.to(
                self.device, dtype=torch.bool, non_blocking=True
            ),
            "mask_confidence": target_mask_confidence.to(
                self.device, dtype=torch.float32, non_blocking=True
            ),
            "intrinsics": camera_intrinsics_cv.to(
                self.device, dtype=torch.float32, non_blocking=True
            ),
            "world_to_camera": world_to_camera_cv.to(
                self.device, dtype=torch.float32, non_blocking=True
            ),
            "image_sizes": camera_image_size.to(
                self.device, dtype=torch.float32, non_blocking=True
            ),
            "view_validity": view_valid.to(
                self.device, dtype=torch.bool, non_blocking=True
            ),
        }
        if correspondence_supervision:
            correspondence_config = self.cross_view_fusion_config.get(
                "correspondence_supervision", {}
            )
            if not bool(correspondence_config.get("enabled", False)):
                raise RuntimeError(
                    "Correspondence supervision was requested but is disabled."
                )
            if self.cross_view_teacher_builder is None:
                raise RuntimeError(
                    "Correspondence supervision has no analytic teacher builder."
                )
            teacher_masks = payload["target_masks"]
            teacher_mask_validity = supervision_mask_validity.to(
                self.device, dtype=torch.bool, non_blocking=True
            )
            teacher_mask_confidence = payload["mask_confidence"]
            teacher_intrinsics = payload["intrinsics"]
            teacher_world_to_camera = payload["world_to_camera"]
            teacher_image_sizes = payload["image_sizes"]
            teacher_view_validity = payload["view_validity"]
            with torch.no_grad(), torch.autocast(
                device_type=self.device.type, enabled=False
            ):
                teacher = self.cross_view_teacher_builder(
                    target_masks=teacher_masks.float(),
                    mask_validity=teacher_mask_validity,
                    mask_confidence=teacher_mask_confidence.float(),
                    intrinsics=teacher_intrinsics.float(),
                    world_to_camera=teacher_world_to_camera.float(),
                    image_sizes=teacher_image_sizes.float(),
                    view_validity=teacher_view_validity,
                )
            payload.update(
                supervision_mask_validity=teacher_mask_validity,
                correspondence_projection_grid=teacher.projection_grid,
                correspondence_view_validity=teacher.view_validity,
                correspondence_point_validity=teacher.point_validity,
                correspondence_point_confidence=teacher.point_confidence,
                correspondence_view_support=teacher.view_support,
                correspondence_teacher_metrics={
                    name: value.detach()
                    for name, value in teacher.metrics.items()
                },
            )
        return payload

    def _geometry_alignment_view_layout_name(
        self,
        *,
        num_views: int,
        image_height: int,
        image_width: int,
    ) -> str:
        layout = str(
            self.geometry_alignment_config.get("view_layout", "auto")
        ).strip().lower()
        if layout != "auto":
            return layout
        if num_views == 3 and image_height > image_width:
            return str(
                self.geometry_alignment_config.get(
                    "robotwin_layout", "robotwin"
                )
            )
        return "horizontal" if num_views > 1 else "single"

    def _geometry_alignment_ramp(self) -> float:
        start = int(
            self.geometry_alignment_config.get("loss_start_step", 0)
        )
        ramp_steps = int(
            self.geometry_alignment_config.get("loss_ramp_steps", 100)
        )
        if start < 0 or ramp_steps < 0:
            raise ValueError(
                "geometry alignment loss_start_step/loss_ramp_steps must be "
                "non-negative."
            )
        if self._training_step < start:
            return 0.0
        if ramp_steps == 0:
            return 1.0
        return min(
            max((self._training_step - start + 1) / float(ramp_steps), 0.0),
            1.0,
        )

    def _geometry_alignment_training_loss(
        self,
        *,
        geometry_hidden: torch.Tensor,
        video_pre: dict[str, Any],
        sample: dict[str, Any],
        timestep_video: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Align one FLUX.2 middle state to a weak analytic 3D teacher."""

        if (
            not self.geometry_alignment_enabled
            or self.geometry_alignment_module is None
            or self.geometry_teacher_builder is None
        ):
            zero = geometry_hidden.sum() * 0.0
            return zero, {}
        required = (
            "target_masks",
            "target_mask_valid",
            "target_mask_confidence",
            "camera_intrinsics_cv",
            "world_to_camera_cv",
            "view_valid",
            "camera_image_size",
        )
        missing = [name for name in required if sample.get(name) is None]
        if missing:
            raise ValueError(
                "Geometry alignment requires complete mask/calibration fields; "
                f"missing={missing}."
            )
        cond_len = int(video_pre["cond_len"])
        target_len = int(video_pre["target_len"])
        target_hidden = geometry_hidden[
            :, cond_len : cond_len + target_len
        ]
        if int(target_hidden.shape[1]) != target_len:
            raise RuntimeError(
                "Captured FLUX.2 geometry hidden state does not contain the "
                "complete target-token interval."
            )

        target_masks = self._camera_value_at(
            sample["target_masks"], time_index=-1, trailing_dims=3
        ).to(self.device, dtype=torch.float32, non_blocking=True)
        mask_validity = self._camera_value_at(
            sample["target_mask_valid"], time_index=-1, trailing_dims=0
        ).to(self.device, dtype=torch.bool, non_blocking=True)
        mask_confidence = self._camera_value_at(
            sample["target_mask_confidence"], time_index=-1, trailing_dims=0
        ).to(self.device, dtype=torch.float32, non_blocking=True)
        intrinsics = self._camera_value_at(
            sample["camera_intrinsics_cv"], time_index=-1, trailing_dims=2
        ).to(self.device, dtype=torch.float32, non_blocking=True)
        world_to_camera = self._camera_value_at(
            sample["world_to_camera_cv"], time_index=-1, trailing_dims=2
        ).to(self.device, dtype=torch.float32, non_blocking=True)
        view_validity = self._camera_value_at(
            sample["view_valid"], time_index=-1, trailing_dims=0
        ).to(self.device, dtype=torch.bool, non_blocking=True)
        image_sizes = self._camera_value_at(
            sample["camera_image_size"], time_index=-1, trailing_dims=1
        ).to(self.device, dtype=torch.int64, non_blocking=True)
        image_is_pad = sample.get("image_is_pad")
        if image_is_pad is not None:
            image_is_pad = image_is_pad.to(
                self.device, dtype=torch.bool, non_blocking=True
            )
            if image_is_pad.ndim != 2:
                raise ValueError("image_is_pad must be [B,T].")
            endpoint_validity = ~image_is_pad[:, -1]
            mask_validity = mask_validity & endpoint_validity[:, None]
            view_validity = view_validity & endpoint_validity[:, None]

        if intrinsics.ndim != 4 or int(intrinsics.shape[1]) < 2:
            raise ValueError(
                "Geometry alignment requires at least two calibrated views."
            )
        num_views = int(intrinsics.shape[1])
        source_video = sample.get("video")
        if source_video is None or source_video.ndim != 5:
            raise ValueError(
                "Geometry alignment requires sample['video'] [B,C,T,H,W]."
            )
        image_height, image_width = map(int, source_video.shape[-2:])
        layout = self._geometry_alignment_view_layout_name(
            num_views=num_views,
            image_height=image_height,
            image_width=image_width,
        )
        view_size = tuple(
            int(value)
            for value in self.geometry_alignment_config.get(
                "view_feature_size", (14, 14)
            )
        )
        if len(view_size) != 2 or min(view_size) <= 0:
            raise ValueError(
                "geometry_alignment.view_feature_size must be [height,width]."
            )
        view_features, _ = split_flux2_mosaic_features(
            target_hidden,
            image_height=image_height,
            image_width=image_width,
            num_views=num_views,
            view_layout=layout,
            output_size=view_size,
        )


        with torch.autocast(device_type=self.device.type, enabled=False):
            teacher = self.geometry_teacher_builder(
                target_masks=target_masks.float(),
                mask_validity=mask_validity,
                mask_confidence=mask_confidence.float(),
                intrinsics=intrinsics.float(),
                world_to_camera=world_to_camera.float(),
                image_sizes=image_sizes,
                view_validity=view_validity,
            )
        from .visual_hull_alignment import (
            fixed_fourier_position_code,
            sample_view_features_at_grid,
        )

        sampled_student = sample_view_features_at_grid(
            view_features, teacher.projection_grid
        )
        with torch.autocast(device_type=self.device.type, enabled=False):
            ones = torch.ones_like(
                teacher.xyz_world[..., :1], dtype=torch.float32
            )
            canonical_camera_points = torch.einsum(
                "bij,bnj->bni",
                world_to_camera[:, 0].float(),
                torch.cat((teacher.xyz_world.float(), ones), dim=-1),
            )[..., :3]
            fixed_code = fixed_fourier_position_code(
                canonical_camera_points,
                center=self.geometry_alignment_config.get(
                    "fourier_center_camera0", (0.0, 0.0, 1.0)
                ),
                scale=self.geometry_alignment_config.get(
                    "fourier_scale_camera0", (1.0, 1.0, 1.0)
                ),
                num_frequencies=int(
                    self.geometry_alignment_config.get(
                        "fourier_frequencies", 4
                    )
                ),
                include_input=bool(
                    self.geometry_alignment_config.get(
                        "fourier_include_input", True
                    )
                ),
            )
        teacher_features = fixed_code[:, None].expand(
            -1, num_views, -1, -1
        )

        sigma = (
            timestep_video.detach().float()
            / float(self.train_video_scheduler.num_train_timesteps)
        ).clamp(0.0, 1.0)
        noise_power = float(
            self.geometry_alignment_config.get("clean_weight_power", 1.0)
        )
        if noise_power < 0.0:
            raise ValueError("clean_weight_power must be non-negative.")
        clean_weight = (1.0 - sigma).pow(noise_power)
        max_sigma = float(
            self.geometry_alignment_config.get("max_training_sigma", 0.95)
        )
        if not 0.0 < max_sigma <= 1.0:
            raise ValueError("max_training_sigma must lie in (0,1].")
        noise_validity = sigma <= max_sigma
        point_confidence = (
            teacher.point_confidence[:, None, :]
            * clean_weight[:, None, None]
        ).expand(-1, num_views, -1)
        alignment_validity = (
            teacher.view_validity
            & noise_validity[:, None, None]
        )
        target_weight = teacher.view_support.clamp(0.0, 1.0)

        corresponding_student = sampled_student.roll(shifts=-1, dims=1)
        corresponding_mask = target_weight.roll(shifts=-1, dims=1)
        corresponding_confidence = point_confidence.roll(
            shifts=-1, dims=1
        )
        corresponding_validity = alignment_validity.roll(
            shifts=-1, dims=1
        )
        pair_validity = alignment_validity & corresponding_validity
        result = self.geometry_alignment_module(
            student_features=sampled_student,
            teacher_features=teacher_features,
            target_mask=target_weight,
            confidence=point_confidence,
            validity=alignment_validity,
            corresponding_student_features=corresponding_student,
            corresponding_target_mask=corresponding_mask,
            corresponding_confidence=corresponding_confidence,
            corresponding_validity=corresponding_validity,
            correspondence_validity=pair_validity,
        )
        configured_weight = float(
            self.geometry_alignment_config.get("loss_weight", 0.05)
        )
        if configured_weight < 0.0:
            raise ValueError("geometry alignment loss_weight must be non-negative.")
        ramp = self._geometry_alignment_ramp()
        weighted_loss = configured_weight * ramp * result.total_loss
        metrics = {
            "loss_geometry_alignment": float(weighted_loss.detach().item()),
            "geometry_alignment/raw_total": float(
                result.total_loss.detach().item()
            ),
            "geometry_alignment/loss_weight": configured_weight * ramp,
            "geometry_alignment/mean_clean_weight": float(
                clean_weight.mean().item()
            ),
        }
        for name, value in teacher.metrics.items():
            metrics[f"geometry_teacher/{name}"] = float(
                value.detach().float().item()
            )
        for name, value in result.metrics.items():
            metrics[f"geometry_alignment/{name}"] = float(
                value.detach().float().item()
            )
        return weighted_loss, metrics

    def _legacy_geometric_effect_ramp(self) -> float:
        """Preserve the exact V1/V2 step-based warm-up."""

        start = int(self.geometric_effect_config.get("loss_start_step", 0))
        ramp_steps = int(
            self.geometric_effect_config.get("loss_ramp_steps", 100)
        )
        if start < 0 or ramp_steps < 0:
            raise ValueError(
                "Geometric-effect loss start/ramp steps must be non-negative."
            )
        if self._training_step < start:
            return 0.0
        if ramp_steps == 0:
            return 1.0
        return min(
            max(
                (self._training_step - start + 1) / float(ramp_steps),
                0.0,
            ),
            1.0,
        )

    def _geometric_effect_schedule_decision(self):
        """Resolve legacy, V3 hard-off, or V3.1 coupling schedules."""

        from .geometric_effect_v3 import (
            GeoScheduleDecision,
            resolve_geo_schedule,
        )

        schedule = getattr(
            self, "geometric_effect_geo_schedule", "from_start"
        )
        if schedule == "from_start":
            return GeoScheduleDecision(
                multiplier=self._legacy_geometric_effect_ramp(),
                stage=0,
                progress=0.0,
                stage1_steps=0,
                ramp_steps=0,
            )
        return resolve_geo_schedule(
            mode=schedule,
            step=self._training_step,
            total_steps=getattr(self, "_training_total_steps", None),
            stage1_ratio=getattr(
                self, "geometric_effect_geo_stage1_ratio", 0.20
            ),
            geo_ramp_ratio=getattr(
                self, "geometric_effect_geo_ramp_ratio", 0.20
            ),
            coupling_ramp_ratio=getattr(
                self, "geometric_effect_geo_coupling_ramp_ratio", 0.10
            ),
            control_after_shared_prefix=getattr(
                self,
                "geometric_effect_control_after_shared_prefix",
                False,
            ),
        )

    def _geometric_effect_ramp(self) -> float:
        """Compatibility accessor used by existing tests and diagnostics."""

        return float(self._geometric_effect_schedule_decision().multiplier)

    def shared_prefix_checkpoint_spec(self, total_steps: int):
        """Expose an opt-in, full-state V3 branch checkpoint to Trainer."""

        from .geometric_effect_v3 import (
            resolve_shared_prefix_checkpoint_spec,
        )

        if not self.geometric_effect_enabled:
            return None
        return resolve_shared_prefix_checkpoint_spec(
            mode=getattr(
                self, "geometric_effect_geo_schedule", "from_start"
            ),
            total_steps=int(total_steps),
            stage1_ratio=getattr(
                self, "geometric_effect_geo_stage1_ratio", 0.20
            ),
            enabled=getattr(
                self,
                "geometric_effect_save_shared_prefix_checkpoint",
                False,
            ),
        )

    def _geometric_effect_training_loss(
        self,
        *,
        pred_video: torch.Tensor,
        pred_action: torch.Tensor,
        noisy_latent: torch.Tensor,
        noisy_action: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_action: torch.Tensor,
        inputs: dict[str, Any],
        sample: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Bind the predicted endpoint edit and action to one physical effect."""

        if (
            not self.geometric_effect_enabled
            or self.geometric_effect_module is None
        ):
            zero = pred_video.sum() * 0.0
            return zero, {}
        configured_weight = float(
            self.geometric_effect_config.get("loss_weight", 0.02)
        )
        if configured_weight < 0.0:
            raise ValueError(
                "geometric_effect.loss_weight must be non-negative."
            )
        geo_schedule = self._geometric_effect_schedule_decision()
        effective_backbone_coupling_alpha = float(
            geo_schedule.backbone_coupling_alpha
        )
        if (
            getattr(
                self, "geometric_effect_gradient_routing_mode", "full"
            )
            == "effect_heads_only"
        ):
            effective_backbone_coupling_alpha = 0.0
        effective_loss_weight = configured_weight * float(
            geo_schedule.multiplier
        )


        if effective_loss_weight == 0.0 and (
            getattr(self, "geometric_effect_geo_schedule", "from_start")
            in {"shared_prefix_staged", "gradient_coupling_staged"}
            or configured_weight == 0.0
        ):
            zero = pred_video.sum() * 0.0
            return zero, {
                "loss_geometric_effect": 0.0,
                "geometric_effect/loss_weight": 0.0,
                "geometric_effect/geo_loss_weight": 0.0,
                "geometric_effect/geo_backbone_coupling_alpha": float(
                    effective_backbone_coupling_alpha
                ),
                "geometric_effect/global_lr": float(
                    getattr(self, "_training_global_lr", 0.0)
                ),
                "geometric_effect/effect_head_lr": float(
                    getattr(self, "_training_geometric_effect_lr", 0.0)
                ),
                "geometric_effect/geo_schedule_stage": float(
                    geo_schedule.stage
                ),
                "geometric_effect/geo_schedule_progress": float(
                    geo_schedule.progress
                ),
                "geometric_effect/shared_prefix_steps": float(
                    geo_schedule.stage1_steps
                ),
                "geometric_effect/geo_ramp_steps": float(
                    geo_schedule.ramp_steps
                ),
                "geometric_effect/coupling_ramp_steps": float(
                    geo_schedule.ramp_steps
                    if getattr(
                        self,
                        "geometric_effect_geo_schedule",
                        "from_start",
                    )
                    == "gradient_coupling_staged"
                    else 0
                ),
                "geometric_effect/stage1_imagewam_only": float(
                    geo_schedule.stage == 1
                    and getattr(
                        self,
                        "geometric_effect_geo_schedule",
                        "from_start",
                    )
                    == "shared_prefix_staged"
                ),
                "geometric_effect/stage1_effect_heads_only": 0.0,
                "geometric_effect/control_after_shared_prefix": float(
                    getattr(
                        self,
                        "geometric_effect_control_after_shared_prefix",
                        False,
                    )
                ),
            }
        supervision_mode = self.geometric_effect_supervision_mode
        teacher_3d_version = getattr(
            self, "geometric_effect_teacher_3d_version", "v1"
        )
        geo_loss_mode = getattr(
            self, "geometric_effect_geo_loss_mode", "current"
        )
        alignment_mode = getattr(
            self, "geometric_effect_alignment_mode", "current_symmetric"
        )
        coupling_schedule = getattr(
            self, "geometric_effect_coupling_schedule", "joint"
        )
        stage_ratios = getattr(
            self, "geometric_effect_stage_ratios", (0.2, 0.3, 0.5)
        )
        image_is_pad = sample.get("image_is_pad")
        endpoint_row_validity = torch.ones(
            pred_video.shape[0],
            device=self.device,
            dtype=torch.bool,
        )
        if image_is_pad is not None:
            image_is_pad = image_is_pad.to(
                self.device, dtype=torch.bool, non_blocking=True
            )
            if image_is_pad.ndim != 2 or int(image_is_pad.shape[1]) < 2:
                raise ValueError("image_is_pad must be [B,T] with T>=2.")
            endpoint_row_validity = ~image_is_pad[:, -1]
        targets = None
        if supervision_mode == "geometry_teacher" and "cached_effect_values" in sample:


            if teacher_3d_version != "v1" or self.geometric_effect_teacher is None or not self.geometric_effect_teacher.enable_3d:
                raise ValueError("Cached Astribot effects require the 2D+3D V1 teacher configuration")
            from .cached_effect_targets import cached_effect_targets

            targets = cached_effect_targets(
                sample, batch_size=pred_video.shape[0], device=self.device
            )
        elif supervision_mode == "geometry_teacher":
            if self.geometric_effect_teacher is None:
                raise RuntimeError(
                    "Geometry-teacher supervision requires an initialized teacher."
                )
            teacher_uses_3d = bool(self.geometric_effect_teacher.enable_3d)
            required = [
                "target_masks",
                "target_mask_valid",
                "target_mask_confidence",
            ]
            if teacher_uses_3d:
                required.extend(
                    (
                        "camera_intrinsics_cv",
                        "world_to_camera_cv",
                        "view_valid",
                        "camera_image_size",
                    )
                )
            missing = [name for name in required if sample.get(name) is None]
            if missing:
                requirement = (
                    "endpoint masks and calibrated views"
                    if teacher_uses_3d
                    else "endpoint masks"
                )
                raise ValueError(
                    f"Geometric effect binding requires {requirement}; "
                    f"missing={missing}."
                )
            target_masks_all = sample["target_masks"]
            if target_masks_all.ndim != 6 or int(target_masks_all.shape[2]) < 2:
                raise ValueError(
                    "Geometric effect binding requires a real current/endpoint "
                    "mask sequence [B,V,T,1,H,W] with T>=2."
                )

            def _at(name: str, time_index: int, trailing_dims: int, dtype):
                value = self._camera_value_at(
                    sample[name],
                    time_index=time_index,
                    trailing_dims=trailing_dims,
                )
                if value is None:
                    raise RuntimeError(
                        f"unexpected missing geometric field {name}."
                    )
                return value.to(
                    self.device, dtype=dtype, non_blocking=True
                )

            current_masks = _at("target_masks", 0, 3, torch.float32)
            endpoint_masks = _at("target_masks", -1, 3, torch.float32)
            current_mask_validity = _at(
                "target_mask_valid", 0, 0, torch.bool
            )
            endpoint_mask_validity = _at(
                "target_mask_valid", -1, 0, torch.bool
            )
            current_mask_confidence = _at(
                "target_mask_confidence", 0, 0, torch.float32
            )
            endpoint_mask_confidence = _at(
                "target_mask_confidence", -1, 0, torch.float32
            )
            current_intrinsics = None
            endpoint_intrinsics = None
            current_world_to_camera = None
            endpoint_world_to_camera = None
            current_image_sizes = None
            endpoint_image_sizes = None
            current_view_validity = current_mask_validity
            endpoint_view_validity = endpoint_mask_validity
            current_temporal_masks = None
            endpoint_temporal_masks = None
            current_temporal_mask_validity = None
            endpoint_temporal_mask_validity = None
            current_temporal_mask_confidence = None
            endpoint_temporal_mask_confidence = None
            current_temporal_intrinsics = None
            endpoint_temporal_intrinsics = None
            current_temporal_world_to_camera = None
            endpoint_temporal_world_to_camera = None
            current_temporal_image_sizes = None
            endpoint_temporal_image_sizes = None
            current_temporal_view_validity = None
            endpoint_temporal_view_validity = None
            current_temporal_offsets = None
            endpoint_temporal_offsets = None
            initial_translation = None
            if teacher_uses_3d:
                current_intrinsics = _at(
                    "camera_intrinsics_cv", 0, 2, torch.float32
                )
                endpoint_intrinsics = _at(
                    "camera_intrinsics_cv", -1, 2, torch.float32
                )
                current_world_to_camera = _at(
                    "world_to_camera_cv", 0, 2, torch.float32
                )
                endpoint_world_to_camera = _at(
                    "world_to_camera_cv", -1, 2, torch.float32
                )
                current_view_validity = _at("view_valid", 0, 0, torch.bool)
                endpoint_view_validity = _at(
                    "view_valid", -1, 0, torch.bool
                )
                current_image_sizes = _at(
                    "camera_image_size", 0, 1, torch.int64
                )
                endpoint_image_sizes = _at(
                    "camera_image_size", -1, 1, torch.int64
                )
                if teacher_3d_version in {"fast_v2", "fast_v3"}:
                    temporal_keys = {
                        "target_masks_temporal": (4, torch.float32),
                        "target_mask_valid_temporal": (1, torch.bool),
                        "target_mask_confidence_temporal": (1, torch.float32),
                        "camera_intrinsics_cv_temporal": (3, torch.float32),
                        "world_to_camera_cv_temporal": (3, torch.float32),
                        "camera_image_size_temporal": (2, torch.int64),
                        "view_valid_temporal": (1, torch.bool),
                        "target_frame_offsets_temporal": (1, torch.int64),
                    }
                    temporal_values: dict[str, tuple[Any, Any]] = {}
                    for name, (trailing_dims, dtype) in temporal_keys.items():
                        value = sample.get(name)
                        if value is None:
                            continue
                        temporal_values[name] = (
                            self._camera_value_at(
                                value,
                                time_index=0,
                                trailing_dims=trailing_dims,
                            ).to(
                                self.device,
                                dtype=dtype,
                                non_blocking=True,
                            ),
                            self._camera_value_at(
                                value,
                                time_index=-1,
                                trailing_dims=trailing_dims,
                            ).to(
                                self.device,
                                dtype=dtype,
                                non_blocking=True,
                            ),
                        )
                    if temporal_values:
                        temporal_missing = sorted(
                            set(temporal_keys) - set(temporal_values)
                        )
                        if temporal_missing:
                            raise ValueError(
                                "Fast V2/V3 temporal fallback received a partial "
                                f"temporal payload; missing={temporal_missing}."
                            )
                        (
                            current_temporal_masks,
                            endpoint_temporal_masks,
                        ) = temporal_values["target_masks_temporal"]
                        (
                            current_temporal_mask_validity,
                            endpoint_temporal_mask_validity,
                        ) = temporal_values["target_mask_valid_temporal"]
                        (
                            current_temporal_mask_confidence,
                            endpoint_temporal_mask_confidence,
                        ) = temporal_values["target_mask_confidence_temporal"]
                        (
                            current_temporal_intrinsics,
                            endpoint_temporal_intrinsics,
                        ) = temporal_values["camera_intrinsics_cv_temporal"]
                        (
                            current_temporal_world_to_camera,
                            endpoint_temporal_world_to_camera,
                        ) = temporal_values["world_to_camera_cv_temporal"]
                        (
                            current_temporal_image_sizes,
                            endpoint_temporal_image_sizes,
                        ) = temporal_values["camera_image_size_temporal"]
                        (
                            current_temporal_view_validity,
                            endpoint_temporal_view_validity,
                        ) = temporal_values["view_valid_temporal"]
                        (
                            current_temporal_offsets,
                            endpoint_temporal_offsets,
                        ) = temporal_values["target_frame_offsets_temporal"]
                    if sample.get("geoeffect_v1_translation") is not None:
                        initial_translation = sample[
                            "geoeffect_v1_translation"
                        ].to(
                            self.device,
                            dtype=torch.float32,
                            non_blocking=True,
                        )
            min_views = int(self.geometric_effect_config.get("min_views", 2))
            if min_views < 1:
                raise ValueError("geometric_effect.min_views must be positive.")
            if int(current_masks.shape[1]) < min_views:
                raise ValueError(
                    "Geometric effect binding received fewer views "
                    f"than preregistered: {current_masks.shape[1]} < {min_views}."
                )
            if image_is_pad is not None:
                current_mask_validity = current_mask_validity & (
                    ~image_is_pad[:, 0, None]
                )
                endpoint_mask_validity = endpoint_mask_validity & (
                    endpoint_row_validity[:, None]
                )
                current_view_validity = current_view_validity & (
                    ~image_is_pad[:, 0, None]
                )
                endpoint_view_validity = endpoint_view_validity & (
                    endpoint_row_validity[:, None]
                )
                if current_temporal_mask_validity is not None:
                    current_temporal_mask_validity = (
                        current_temporal_mask_validity
                        & (~image_is_pad[:, 0, None, None])
                    )
                    endpoint_temporal_mask_validity = (
                        endpoint_temporal_mask_validity
                        & endpoint_row_validity[:, None, None]
                    )
                    current_temporal_view_validity = (
                        current_temporal_view_validity
                        & (~image_is_pad[:, 0, None, None])
                    )
                    endpoint_temporal_view_validity = (
                        endpoint_temporal_view_validity
                        & endpoint_row_validity[:, None, None]
                    )

            with torch.no_grad(), torch.autocast(
                device_type=self.device.type, enabled=False
            ):
                teacher_kwargs = dict(
                    current_masks=current_masks.float(),
                    endpoint_masks=endpoint_masks.float(),
                    current_mask_validity=current_mask_validity,
                    endpoint_mask_validity=endpoint_mask_validity,
                    current_mask_confidence=current_mask_confidence.float(),
                    endpoint_mask_confidence=endpoint_mask_confidence.float(),
                    current_intrinsics=current_intrinsics,
                    endpoint_intrinsics=endpoint_intrinsics,
                    current_world_to_camera=current_world_to_camera,
                    endpoint_world_to_camera=endpoint_world_to_camera,
                    current_image_sizes=current_image_sizes,
                    endpoint_image_sizes=endpoint_image_sizes,
                    current_view_validity=current_view_validity,
                    endpoint_view_validity=endpoint_view_validity,
                )
                if teacher_3d_version in {"fast_v2", "fast_v3"}:
                    teacher_kwargs.update(
                        current_temporal_masks=current_temporal_masks,
                        endpoint_temporal_masks=endpoint_temporal_masks,
                        current_temporal_mask_validity=current_temporal_mask_validity,
                        endpoint_temporal_mask_validity=endpoint_temporal_mask_validity,
                        current_temporal_mask_confidence=current_temporal_mask_confidence,
                        endpoint_temporal_mask_confidence=endpoint_temporal_mask_confidence,
                        current_temporal_intrinsics=current_temporal_intrinsics,
                        endpoint_temporal_intrinsics=endpoint_temporal_intrinsics,
                        current_temporal_world_to_camera=current_temporal_world_to_camera,
                        endpoint_temporal_world_to_camera=endpoint_temporal_world_to_camera,
                        current_temporal_image_sizes=current_temporal_image_sizes,
                        endpoint_temporal_image_sizes=endpoint_temporal_image_sizes,
                        current_temporal_view_validity=current_temporal_view_validity,
                        endpoint_temporal_view_validity=endpoint_temporal_view_validity,
                        current_temporal_offsets=current_temporal_offsets,
                        endpoint_temporal_offsets=endpoint_temporal_offsets,
                        initial_translation=initial_translation,
                    )
                targets = self.geometric_effect_teacher(**teacher_kwargs)

        gt_sidecar_root = self.geometric_effect_config.get("gt_world_displacement_sidecar")
        if gt_sidecar_root:
            if supervision_mode != "geometry_teacher" or teacher_3d_version != "v1":
                raise ValueError("The fixed GT control requires the parent V1 geometry teacher")
            if not hasattr(self, "_gt_displacement_sidecar"):
                from .gt_displacement_sidecar import GTDisplacementSidecar
                self._gt_displacement_sidecar = GTDisplacementSidecar(gt_sidecar_root)
            targets = self._gt_displacement_sidecar.replace(
                targets, sample["gt_displacement_sample_index"],
                self.geometric_effect_teacher.xyz_scale,
            )

        sigma_video = self._scheduler_timestep_to_unit(
            timestep_video, self.train_video_scheduler
        ).float()
        sigma_action = self._scheduler_timestep_to_unit(
            timestep_action, self.train_action_scheduler
        ).float()
        video_sigma_view = sigma_video.view(
            -1, *([1] * (pred_video.ndim - 1))
        )
        action_sigma_view = sigma_action.view(
            -1, *([1] * (pred_action.ndim - 1))
        )
        clean_endpoint = noisy_latent.float() - (
            video_sigma_view * pred_video.float()
        )
        clean_action = noisy_action.float() - (
            action_sigma_view * pred_action.float()
        )
        ref_latent = inputs["ref_image_latents"].detach().float()
        if clean_endpoint.shape != ref_latent.shape:
            raise RuntimeError(
                "Predicted clean endpoint and current reference latent must "
                "share [B,N,C] for effect binding."
            )
        edit_delta = clean_endpoint - ref_latent

        action_is_pad = inputs.get("action_is_pad")
        if action_is_pad is None:
            action_validity = torch.ones(
                clean_action.shape[:2],
                device=clean_action.device,
                dtype=torch.bool,
            )
        else:
            action_validity = ~action_is_pad.bool()
        action_dim_is_pad = inputs.get("action_dim_is_pad")
        if action_dim_is_pad is not None:
            if tuple(action_dim_is_pad.shape) != (
                clean_action.shape[0],
                clean_action.shape[-1],
            ):
                raise ValueError(
                    "action_dim_is_pad must be [B,A] for effect binding."
                )
            clean_action = clean_action.masked_fill(
                action_dim_is_pad.bool()[:, None, :], 0.0
            )

        min_sigma = float(
            self.geometric_effect_config.get("min_training_sigma", 0.05)
        )
        max_sigma = float(
            self.geometric_effect_config.get("max_training_sigma", 0.90)
        )
        if not 0.0 <= min_sigma < max_sigma <= 1.0:
            raise ValueError(
                "Geometric effect sigma band must satisfy "
                "0 <= min < max <= 1."
            )
        noise_band_valid = (
            (sigma_video >= min_sigma)
            & (sigma_video <= max_sigma)
            & (sigma_action >= min_sigma)
            & (sigma_action <= max_sigma)
        )
        sample_weight = (
            noise_band_valid
            & endpoint_row_validity
            & action_validity.any(dim=1)
        ).float()
        weighting_mode = str(
            self.geometric_effect_config.get(
                "noise_weight_mode", "uniform_in_band"
            )
        ).strip().lower()
        if weighting_mode == "scheduler_in_band":
            video_weight = self.train_video_scheduler.training_weight(
                timestep_video
            ).float().clamp(0.0, 1.0)
            action_weight = self.train_action_scheduler.training_weight(
                timestep_action
            ).float().clamp(0.0, 1.0)
            sample_weight = sample_weight * torch.sqrt(
                video_weight * action_weight
            )
        elif weighting_mode != "uniform_in_band":
            raise ValueError(
                "geometric_effect.noise_weight_mode must be "
                "'uniform_in_band' or 'scheduler_in_band'."
            )

        from .geometric_effect_v3 import route_geometric_effect_inputs

        (
            routed_context,
            routed_edit_delta,
            routed_action,
        ) = route_geometric_effect_inputs(
            mode=getattr(
                self, "geometric_effect_gradient_routing_mode", "full"
            ),
            context_tokens=inputs["ref_image_latents"],
            edit_delta_tokens=edit_delta,
            action_tokens=clean_action,
            backbone_coupling_alpha=effective_backbone_coupling_alpha,
        )

        if supervision_mode == "direct_alignment":
            output = self.geometric_effect_module.forward_direct_alignment(
                context_tokens=routed_context,
                edit_delta_tokens=routed_edit_delta,
                action_tokens=routed_action,
                action_validity=action_validity,
                sample_weight=sample_weight,
            )
        else:
            if targets is None:
                raise RuntimeError("Geometry teacher returned no effect targets.")
            from .geometric_effect_v2 import resolve_coupling_decision

            stage1_ratio, stage2_ratio, stage3_ratio = stage_ratios
            coupling = resolve_coupling_decision(
                alignment_mode=alignment_mode,
                coupling_schedule=coupling_schedule,
                step=self._training_step,
                total_steps=getattr(self, "_training_total_steps", None),
                stage1_ratio=stage1_ratio,
                stage2_ratio=stage2_ratio,
                stage3_ratio=stage3_ratio,
            )
            output = self.geometric_effect_module(
                context_tokens=routed_context,
                edit_delta_tokens=routed_edit_delta,
                action_tokens=routed_action,
                targets=targets,
                action_validity=action_validity,
                sample_weight=sample_weight,
                geo_loss_mode=geo_loss_mode,
                alignment_mode=coupling.alignment_mode,
            )
        weighted_loss = effective_loss_weight * output.total_loss
        metrics = {
            "loss_geometric_effect": float(
                weighted_loss.detach().float().item()
            ),
            "geometric_effect/loss_weight": effective_loss_weight,
            "geometric_effect/geo_loss_weight": effective_loss_weight,
            "geometric_effect/geo_backbone_coupling_alpha": float(
                effective_backbone_coupling_alpha
            ),
            "geometric_effect/global_lr": float(
                getattr(self, "_training_global_lr", 0.0)
            ),
            "geometric_effect/effect_head_lr": float(
                getattr(self, "_training_geometric_effect_lr", 0.0)
            ),
            "geometric_effect/geo_schedule_stage": float(
                geo_schedule.stage
            ),
            "geometric_effect/geo_schedule_progress": float(
                geo_schedule.progress
            ),
            "geometric_effect/shared_prefix_steps": float(
                geo_schedule.stage1_steps
            ),
            "geometric_effect/geo_ramp_steps": float(
                geo_schedule.ramp_steps
            ),
            "geometric_effect/coupling_ramp_steps": float(
                geo_schedule.ramp_steps
                if getattr(
                    self, "geometric_effect_geo_schedule", "from_start"
                )
                == "gradient_coupling_staged"
                else 0
            ),
            "geometric_effect/stage1_effect_heads_only": float(
                getattr(
                    self, "geometric_effect_geo_schedule", "from_start"
                )
                == "gradient_coupling_staged"
                and geo_schedule.stage == 1
            ),
            "geometric_effect/control_after_shared_prefix": float(
                getattr(
                    self,
                    "geometric_effect_control_after_shared_prefix",
                    False,
                )
            ),
            "geometric_effect/gradient_routing_effect_heads_only": float(
                getattr(
                    self,
                    "geometric_effect_gradient_routing_mode",
                    "full",
                )
                == "effect_heads_only"
            ),
            "geometric_effect/direct_alignment_active": float(
                supervision_mode == "direct_alignment"
            ),
            "geometric_effect/v2_fast_teacher_active": float(
                teacher_3d_version == "fast_v2"
            ),
            "geometric_effect/v3_fast_teacher_active": float(
                teacher_3d_version == "fast_v3"
            ),
            "geometric_effect/noise_band_valid_fraction": float(
                noise_band_valid.float().mean().item()
            ),
            "geometric_effect/mean_sample_weight": float(
                sample_weight.mean().item()
            ),
            "geometric_effect/mean_sigma_video": float(
                sigma_video.mean().item()
            ),
            "geometric_effect/mean_sigma_action": float(
                sigma_action.mean().item()
            ),
            "geometric_effect/clean_edit_delta_rms": float(
                edit_delta.detach().float().square().mean().sqrt().item()
            ),
            "geometric_effect/clean_action_rms": float(
                clean_action.detach().float().square().mean().sqrt().item()
            ),
        }
        if supervision_mode == "geometry_teacher":
            metrics.update(
                {
                    "geometric_effect/shared_anchor_active": float(
                        geo_loss_mode == "shared_anchor"
                    ),
                    "geometric_effect/full_grounded_alignment_active": float(
                        geo_loss_mode == "full_grounded_alignment"
                    ),
                    "geometric_effect/coupling_stage": float(coupling.stage),
                    "geometric_effect/coupling_progress": float(
                        coupling.progress
                    ),
                }
            )
        for name, value in output.metrics.items():
            metrics[f"geometric_effect/{name}"] = float(
                value.detach().float().item()
            )
        return weighted_loss, metrics

    def _full_state_alignment_training_loss(
        self,
        *,
        pred_video: torch.Tensor,
        pred_action: torch.Tensor,
        noisy_latent: torch.Tensor,
        noisy_action: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_action: torch.Tensor,
        inputs: dict[str, Any],
        sample: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Align edit/action predictions to the complete endpoint VAE latent."""

        if (
            not self.full_state_alignment_enabled
            or self.full_state_alignment_module is None
        ):
            return pred_video.sum() * 0.0, {}
        loss_weight = float(
            self.full_state_alignment_config.get("loss_weight", 0.02)
        )
        if loss_weight < 0.0:
            raise ValueError(
                "full_state_alignment.loss_weight must be non-negative."
            )

        sigma_video = self._scheduler_timestep_to_unit(
            timestep_video, self.train_video_scheduler
        ).float()
        sigma_action = self._scheduler_timestep_to_unit(
            timestep_action, self.train_action_scheduler
        ).float()
        video_sigma_view = sigma_video.view(
            -1, *([1] * (pred_video.ndim - 1))
        )
        action_sigma_view = sigma_action.view(
            -1, *([1] * (pred_action.ndim - 1))
        )
        clean_endpoint = noisy_latent.float() - (
            video_sigma_view * pred_video.float()
        )
        clean_action = noisy_action.float() - (
            action_sigma_view * pred_action.float()
        )
        context_latent = inputs["ref_image_latents"].float()
        target_latent = inputs["target_latent"].detach().float()
        if (
            clean_endpoint.shape != context_latent.shape
            or target_latent.shape != context_latent.shape
        ):
            raise RuntimeError(
                "FullStateAlign requires current, predicted endpoint and demo "
                "endpoint to share [B,N,C]."
            )

        action_is_pad = inputs.get("action_is_pad")
        if action_is_pad is None:
            action_validity = torch.ones(
                clean_action.shape[:2],
                device=clean_action.device,
                dtype=torch.bool,
            )
        else:
            action_validity = ~action_is_pad.bool()
        action_dim_is_pad = inputs.get("action_dim_is_pad")
        if action_dim_is_pad is not None:
            if tuple(action_dim_is_pad.shape) != (
                clean_action.shape[0],
                clean_action.shape[-1],
            ):
                raise ValueError(
                    "action_dim_is_pad must be [B,A] for FullStateAlign."
                )
            clean_action = clean_action.masked_fill(
                action_dim_is_pad.bool()[:, None, :], 0.0
            )
        clean_action = clean_action.masked_fill(
            ~action_validity[:, :, None], 0.0
        )

        endpoint_validity = torch.ones(
            clean_endpoint.shape[0],
            device=clean_endpoint.device,
            dtype=torch.bool,
        )
        image_is_pad = sample.get("image_is_pad")
        if image_is_pad is not None:
            image_is_pad = image_is_pad.to(
                self.device, dtype=torch.bool, non_blocking=True
            )
            if image_is_pad.ndim != 2 or int(image_is_pad.shape[1]) < 2:
                raise ValueError("image_is_pad must be [B,T] with T>=2.")
            endpoint_validity = ~image_is_pad[:, -1]

        min_sigma = float(
            self.full_state_alignment_config.get("min_training_sigma", 0.05)
        )
        max_sigma = float(
            self.full_state_alignment_config.get("max_training_sigma", 0.90)
        )
        if not 0.0 <= min_sigma < max_sigma <= 1.0:
            raise ValueError(
                "FullStateAlign sigma band must satisfy 0 <= min < max <= 1."
            )
        noise_band_valid = (
            (sigma_video >= min_sigma)
            & (sigma_video <= max_sigma)
            & (sigma_action >= min_sigma)
            & (sigma_action <= max_sigma)
        )
        sample_weight = (
            noise_band_valid
            & endpoint_validity
            & action_validity.any(dim=1)
        ).float()
        weighting_mode = str(
            self.full_state_alignment_config.get(
                "noise_weight_mode", "uniform_in_band"
            )
        ).strip().lower()
        if weighting_mode == "scheduler_in_band":
            video_weight = self.train_video_scheduler.training_weight(
                timestep_video
            ).float().clamp(0.0, 1.0)
            action_weight = self.train_action_scheduler.training_weight(
                timestep_action
            ).float().clamp(0.0, 1.0)
            sample_weight = sample_weight * torch.sqrt(
                video_weight * action_weight
            )
        elif weighting_mode != "uniform_in_band":
            raise ValueError(
                "full_state_alignment.noise_weight_mode must be "
                "'uniform_in_band' or 'scheduler_in_band'."
            )

        spatial_shape = getattr(
            self, "_full_state_spatial_shape_cache", None
        )
        if (
            spatial_shape is None
            or int(spatial_shape[0]) * int(spatial_shape[1])
            != int(target_latent.shape[1])
        ):
            image_ids = inputs.get("target_img_ids")
            if (
                image_ids is None
                or image_ids.ndim != 3
                or int(image_ids.shape[1]) != int(target_latent.shape[1])
                or int(image_ids.shape[2]) < 3
            ):
                raise ValueError(
                    "FullStateAlign requires FLUX image ids [B,N,>=3] to "
                    "preserve the endpoint's two-dimensional spatial layout."
                )
            first_ids = image_ids[0].detach().float()
            min_y = int(first_ids[:, 1].min().item())
            min_x = int(first_ids[:, 2].min().item())
            spatial_shape = (
                int(first_ids[:, 1].max().item()) + 1,
                int(first_ids[:, 2].max().item()) + 1,
            )
            if (
                min_y != 0
                or min_x != 0
                or spatial_shape[0] * spatial_shape[1]
                != int(target_latent.shape[1])
            ):
                raise ValueError(
                    "FullStateAlign requires a dense row-major FLUX image "
                    f"grid; ids imply {spatial_shape} for "
                    f"{target_latent.shape[1]} tokens."
                )
            self._full_state_spatial_shape_cache = spatial_shape

        output = self.full_state_alignment_module(
            context_tokens=context_latent,
            edit_endpoint_tokens=clean_endpoint,
            action_tokens=clean_action,
            target_endpoint_tokens=target_latent,
            spatial_shape=spatial_shape,
            action_validity=action_validity,
            sample_weight=sample_weight,
        )
        weighted_loss = loss_weight * output.total_loss
        metrics = {
            "loss_full_state_alignment": float(
                weighted_loss.detach().float().item()
            ),
            "full_state_alignment/loss_weight": loss_weight,
            "full_state_alignment/noise_band_valid_fraction": float(
                noise_band_valid.float().mean().item()
            ),
            "full_state_alignment/mean_sample_weight": float(
                sample_weight.mean().item()
            ),
            "full_state_alignment/mean_sigma_video": float(
                sigma_video.mean().item()
            ),
            "full_state_alignment/mean_sigma_action": float(
                sigma_action.mean().item()
            ),
            "full_state_alignment/clean_endpoint_rms": float(
                clean_endpoint.detach().float().square().mean().sqrt().item()
            ),
            "full_state_alignment/clean_action_rms": float(
                clean_action.detach().float().square().mean().sqrt().item()
            ),
            "full_state_alignment/input_grid_height": float(
                spatial_shape[0]
            ),
            "full_state_alignment/input_grid_width": float(
                spatial_shape[1]
            ),
        }
        for name, value in output.metrics.items():
            metrics[f"full_state_alignment/{name}"] = float(
                value.detach().float().item()
            )
        return weighted_loss, metrics

    def _training_loss_flux2(self, sample, tiled: bool = False):
        inputs = self.build_inputs_flux2(sample, tiled=tiled)
        target_latent = inputs["target_latent"]
        action = inputs["action"]
        batch_size = int(target_latent.shape[0])
        target_output = None
        target_kv_cache = None
        noise_video = None
        timestep_video = None
        joint_flow_timestep = None
        target_rng_isolated = bool(
            self.target_module_config.get("target_rng_isolation_enabled", False)
        )
        if self.joint_target3d_stream is not None:


            noise_video = self._sample_flux2_training_noise(target_latent)
            timestep_video = self.train_video_scheduler.sample_training_t(
                batch_size=batch_size,
                device=self.device,
                dtype=target_latent.dtype,
            )
            joint_flow_timestep = self._scheduler_timestep_to_unit(
                timestep_video, self.train_video_scheduler
            )


        if target_rng_isolated:
            if noise_video is None:
                noise_video = self._sample_flux2_training_noise(target_latent)
            if timestep_video is None:
                timestep_video = self.train_video_scheduler.sample_training_t(
                    batch_size=batch_size,
                    device=self.device,
                    dtype=target_latent.dtype,
                )
            noise_action = torch.randn_like(action)
            timestep_action = self.train_action_scheduler.sample_training_t(
                batch_size=batch_size,
                device=self.device,
                dtype=action.dtype,
            )
        if self.target_module_enabled:
            source_video = sample.get("video")
            source_image = sample.get(
                "current_frame",
                sample.get("input_image"),
            )
            if source_image is None and source_video is not None:
                source_image = source_video[:, :, 0]
            if source_image is None:
                raise ValueError(
                    "Target-centric FLUX.2 training requires a current source image."
                )
            with self._target_rng_context(stream=0):
                target_output, target_kv_cache = self._forward_flux2_target_prefix(
                    inputs=inputs,
                    source_image=source_image,
                    sample=sample,
                    joint_flow_timestep=joint_flow_timestep,
                )

        if noise_video is None:
            noise_video = self._sample_flux2_training_noise(target_latent)
        if timestep_video is None:
            timestep_video = self.train_video_scheduler.sample_training_t(
                batch_size=batch_size,
                device=self.device,
                dtype=target_latent.dtype,
            )
        noisy_latent = self.train_video_scheduler.add_noise(target_latent, noise_video, timestep_video)
        target_video = self.train_video_scheduler.training_target(target_latent, noise_video, timestep_video)

        if not target_rng_isolated:
            noise_action = torch.randn_like(action)
            timestep_action = self.train_action_scheduler.sample_training_t(
                batch_size=batch_size,
                device=self.device,
                dtype=action.dtype,
            )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.train_action_scheduler.training_target(action, noise_action, timestep_action)

        video_pre = self.video_expert.pre_dit(
            x=noisy_latent,
            timestep=self._scheduler_timestep_to_unit(timestep_video, self.train_video_scheduler),
            context=inputs["text_hidden_states"],
            context_mask=inputs["text_attention_mask"],
            ref_image_hidden_states=inputs["ref_image_latents"],
            target_img_ids=inputs["target_img_ids"],
            ref_img_ids=inputs["ref_img_ids"],
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=self._scheduler_timestep_to_unit(timestep_action, self.train_action_scheduler),
        )
        clean_action_pre = None
        clean_action_validity = None
        clean_action_rms = None
        if self.action_conditioned_edit_enabled:


            clean_action = action
            action_dim_is_pad = inputs.get("action_dim_is_pad")
            if action_dim_is_pad is not None:
                clean_action = clean_action.masked_fill(
                    action_dim_is_pad.bool()[:, None, :], 0.0
                )
            action_is_pad = inputs.get("action_is_pad")
            if action_is_pad is None:
                clean_action_validity = torch.ones(
                    clean_action.shape[:2],
                    device=clean_action.device,
                    dtype=torch.bool,
                )
            else:
                clean_action_validity = ~action_is_pad.bool()
            clean_action = clean_action.masked_fill(
                ~clean_action_validity[:, :, None], 0.0
            )
            clean_action_pre = self.action_expert.pre_dit(
                action_tokens=clean_action,
                timestep=torch.zeros(
                    batch_size,
                    device=clean_action.device,
                    dtype=clean_action.dtype,
                ),
            )
            clean_action_rms = clean_action.detach().float().square().mean().sqrt()
        attention_mask = self._build_mot_attention_mask_flux2(
            batch_size=batch_size,
            txt_len=int(video_pre["txt_len"]),
            target_len=int(video_pre["target_len"]),
            cond_len=int(video_pre["cond_len"]),
            action_len=int(action_pre["tokens"].shape[1]),
            device=noisy_latent.device,
            text_attention_mask=video_pre["text_mask"],
            clean_action_len=(
                0
                if clean_action_pre is None
                else int(clean_action_pre["tokens"].shape[1])
            ),
            clean_action_validity=clean_action_validity,
        )
        video_context: dict[str, Any] = {}
        if self.geometry_alignment_enabled:
            video_context["geometry_capture"] = (
                self._geometry_alignment_capture_request()
            )
        if self.cross_view_fusion_enabled:
            source_video = sample.get("video")
            source_image = sample.get(
                "current_frame", sample.get("input_image")
            )
            if source_image is None and source_video is not None:
                source_image = source_video[:, :, 0]
            if source_image is None:
                raise ValueError(
                    "Cross-view fusion training requires the causal current image."
                )
            fusion_context = self._build_cross_view_fusion_context(
                source_image=source_image,
                target_masks=sample.get("target_masks"),
                target_mask_valid=sample.get("target_mask_valid"),
                target_mask_confidence=sample.get(
                    "target_mask_confidence"
                ),
                camera_intrinsics_cv=sample.get("camera_intrinsics_cv"),
                world_to_camera_cv=sample.get("world_to_camera_cv"),
                view_valid=sample.get("view_valid"),
                camera_image_size=sample.get("camera_image_size"),
                mask_prompt_present=inputs.get(
                    "current_mask_prompt_present"
                ),
                correspondence_supervision=bool(
                    self.cross_view_fusion_config.get(
                        "correspondence_supervision", {}
                    ).get("enabled", False)
                ),
                strict=True,
            )
            if fusion_context is None:
                raise RuntimeError(
                    "Enabled cross-view fusion unexpectedly produced no context."
                )
            fusion_context["cond_len"] = int(video_pre["cond_len"])
            video_context["cross_view_fusion"] = fusion_context
        mot_embeds = {
            "video": video_pre["tokens"],
            "action": action_pre["tokens"],
        }
        mot_context = {
            "video": video_context or None,
            "action": {
                "ids": action_pre["ids"],
                "target_kv_cache": target_kv_cache,
            },
        }
        mot_t_mod = {
            "video": video_pre["t_mod"],
            "action": action_pre["t_mod"],
        }
        if clean_action_pre is not None:
            mot_embeds["clean_action"] = clean_action_pre["tokens"]
            mot_context["clean_action"] = {
                "ids": clean_action_pre["ids"]
            }
            mot_t_mod["clean_action"] = clean_action_pre["t_mod"]
        tokens_out = self.mot(
            embeds_all=mot_embeds,
            attention_mask=attention_mask,
            freqs_all={"video": video_pre["freqs"]},
            context_all=mot_context,
            t_mod_all=mot_t_mod,
        )
        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)

        video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
            pred_video.device,
            dtype=torch.float32,
        )
        loss_mask = None
        if self.mask_enabled:
            rgb_channels = int(self.video_expert.rgb_latent_channels)
            if pred_video.shape[-1] != 2 * rgb_channels or target_video.shape[-1] != 2 * rgb_channels:
                raise ValueError(
                    f"Mask joint latent must have {2 * rgb_channels} channels, got "
                    f"pred={pred_video.shape[-1]} target={target_video.shape[-1]}."
                )
            pred_rgb, pred_mask = pred_video.split(rgb_channels, dim=-1)
            target_rgb, target_mask = target_video.split(rgb_channels, dim=-1)
            rgb_loss_per_sample = F.mse_loss(
                pred_rgb.float(), target_rgb.float(), reduction="none"
            ).flatten(1).mean(dim=1)
            loss_video = (rgb_loss_per_sample * video_weight).mean()
            loss_mask = self._flux2_mask_flow_loss(
                pred_mask,
                target_mask,
                inputs["target_mask_valid"],
                video_weight,
            )
        else:
            video_loss_per_sample = F.mse_loss(
                pred_video.float(), target_video.float(), reduction="none"
            ).flatten(1).mean(dim=1)
            loss_video = (video_loss_per_sample * video_weight).mean()
        action_loss_per_sample = self._compute_action_loss_per_sample(
            pred_action=pred_action,
            target_action=target_action,
            action_is_pad=inputs["action_is_pad"],
            action_dim_is_pad=inputs.get("action_dim_is_pad"),
        )
        action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
            action_loss_per_sample.device,
            dtype=action_loss_per_sample.dtype,
        )
        loss_action = (action_loss_per_sample * action_weight).mean()
        loss_total = self.loss_lambda_video * loss_video + self.loss_lambda_action * loss_action
        target_action_metrics: dict[str, float] = {}
        if self._target_action_conditioner_enabled():
            if target_output is None:
                raise RuntimeError(
                    "Target action residual training requires Target3D output."
                )
            target_action_loss, target_action_metrics = (
                self._target_action_residual_training_loss(
                    base_action_hidden=tokens_out["action"],
                    base_action=pred_action,
                    base_action_loss_per_sample=action_loss_per_sample,
                    target_action=target_action,
                    target_output=target_output,
                    timestep_action=timestep_action,
                    action_pre_state=action_pre,
                    action_weight=action_weight,
                    action_is_pad=inputs["action_is_pad"],
                    action_dim_is_pad=inputs.get("action_dim_is_pad"),
                )
            )
            loss_total = loss_total + target_action_loss
        weighted_joint_stream_losses: dict[str, tuple[float, torch.Tensor]] = {}
        if target_output is not None and self.joint_target3d_stream is not None:
            joint_default_weights = {
                "joint_flow": 1.0,
                "joint_causal_state": 0.5,
                "joint_token_state": 0.25,
                "joint_confidence": 0.05,
                "joint_uncertainty": 0.01,
                "joint_future_mask_projection": 0.10,
            }
            configured_joint_weights = dict(
                self.target_module_config.get("joint_stream_loss_weights", {})
            )
            for name, default_weight in joint_default_weights.items():
                value = target_output.auxiliary.get(
                    f"joint_stream_loss/{name}"
                )
                if value is None:
                    raise RuntimeError(
                        f"Joint Target3D training output is missing loss {name!r}."
                    )
                weight = float(
                    configured_joint_weights.get(name, default_weight)
                )
                if weight < 0:
                    raise ValueError(
                        f"joint_stream_loss_weights.{name} must be non-negative."
                    )
                loss_total = loss_total + weight * value
                weighted_joint_stream_losses[name] = (weight, value)
        shuffled_action_ranking = None
        shuffled_action_gap = None
        shuffled_action_valid_fraction = None
        shuffled_reference_distance = None
        safe_bypass_consistency = None
        safe_bypass_relative_l2 = None
        safe_bypass_valid_fraction = None
        shuffle_every = int(
            self.target_module_config.get("utilization_shuffle_every", 0)
        )
        shuffle_start_step = int(
            self.target_module_config.get("utilization_shuffle_start_step", 0)
        )
        if shuffle_every < 0:
            raise ValueError("utilization_shuffle_every must be non-negative.")


        scheduled_step = self._training_step + 1
        shuffle_candidates = torch.arange(batch_size, device=pred_action.device)
        shuffle_teacher_min = self.target_module_config.get(
            "utilization_teacher_reliability_min"
        )
        if shuffle_teacher_min is not None:
            if target_output is None:
                shuffle_candidates = shuffle_candidates[:0]
            else:
                teacher_reliability = target_output.auxiliary.get(
                    "semantic_reliability_target"
                )
                teacher_reliability_valid = target_output.auxiliary.get(
                    "semantic_reliability_target_valid"
                )
                if (
                    teacher_reliability is None
                    or teacher_reliability_valid is None
                ):
                    shuffle_candidates = shuffle_candidates[:0]
                else:
                    threshold = float(shuffle_teacher_min)
                    if not 0.0 <= threshold <= 1.0:
                        raise ValueError(
                            "utilization_teacher_reliability_min must be in [0,1]."
                        )
                    eligible = (
                        teacher_reliability_valid.reshape(-1).bool()
                        & (teacher_reliability.reshape(-1) >= threshold)
                    )
                    shuffle_candidates = shuffle_candidates[eligible]
        if (
            target_kv_cache is not None
            and batch_size > 1
            and shuffle_every > 0
            and scheduled_step >= shuffle_start_step
            and scheduled_step % shuffle_every == 0
        ):
            configured_counter_batch = int(
                self.target_module_config.get(
                    "utilization_shuffle_batch_size", 2
                )
            )
            if configured_counter_batch <= 0:
                raise ValueError(
                    "utilization_shuffle_batch_size must be positive."
                )
            counter_batch = min(
                configured_counter_batch,
                batch_size - 1,
            )
            offset = (
                (scheduled_step // shuffle_every) * counter_batch
            )
            correct_indices, shuffle_active = self._fixed_counterfactual_indices(
                shuffle_candidates,
                branch_size=counter_batch,
                source_batch_size=batch_size,
                offset=offset,
            )
            shuffle_strategy = str(
                self.target_module_config.get(
                    "utilization_shuffle_strategy", "cyclic"
                )
            ).strip().lower()
            if shuffle_strategy == "farthest_reference":
                if target_output is None:
                    raise RuntimeError(
                        "farthest_reference shuffling requires Target3D output."
                    )
                wrong_indices, per_row_reference_distance, pair_active = (
                    self._farthest_reference_indices(
                        target_output.current_reference,
                        correct_indices,
                        target_output.current_visibility.any(dim=1),
                    )
                )
                shuffle_active = shuffle_active * pair_active.to(
                    device=shuffle_active.device,
                    dtype=shuffle_active.dtype,
                )
                shuffled_reference_distance = self._masked_counterfactual_mean(
                    per_row_reference_distance, shuffle_active
                )
            elif shuffle_strategy == "cyclic":
                wrong_indices = (correct_indices + 1) % batch_size
            else:
                raise ValueError(
                    "utilization_shuffle_strategy must be cyclic or "
                    "farthest_reference."
                )
            shuffled_action_valid_fraction = shuffle_active.mean()
            force_ungated = bool(
                self.target_module_config.get(
                    "utilization_shuffle_force_ungated", False
                )
            )
            causal_source_cache = (
                self._without_target_reliability_gain(target_kv_cache)
                if force_ungated
                else target_kv_cache
            )
            counterfactual_cache = self._permute_target_kv_cache(
                causal_source_cache,
                wrong_indices,
                source_batch_size=batch_size,
            )
            counterfactual_action = self._counterfactual_action_prediction_flux2(
                indices=correct_indices,
                target_kv_cache=counterfactual_cache,
                video_pre=video_pre,
                action_pre=action_pre,
                attention_mask=attention_mask,
                source_batch_size=batch_size,
            )
            correct_action_loss = action_loss_per_sample.index_select(
                0, correct_indices
            )
            if force_ungated:
                correct_cache = self._permute_target_kv_cache(
                    causal_source_cache,
                    correct_indices,
                    source_batch_size=batch_size,
                )
                causal_correct_action = self._counterfactual_action_prediction_flux2(
                    indices=correct_indices,
                    target_kv_cache=correct_cache,
                    video_pre=video_pre,
                    action_pre=action_pre,
                    attention_mask=attention_mask,
                    source_batch_size=batch_size,
                )
                correct_action_loss = self._compute_action_loss_per_sample(
                    pred_action=causal_correct_action,
                    target_action=target_action.index_select(0, correct_indices),
                    action_is_pad=inputs["action_is_pad"].index_select(
                        0, correct_indices
                    ),
                    action_dim_is_pad=(
                        None
                        if inputs.get("action_dim_is_pad") is None
                        else inputs["action_dim_is_pad"].index_select(
                            0, correct_indices
                        )
                    ),
                )
            counterfactual_per_sample = self._compute_action_loss_per_sample(
                pred_action=counterfactual_action,
                target_action=target_action.index_select(0, correct_indices),
                action_is_pad=inputs["action_is_pad"].index_select(
                    0, correct_indices
                ),
                action_dim_is_pad=(
                    None
                    if inputs.get("action_dim_is_pad") is None
                    else inputs["action_dim_is_pad"].index_select(
                        0, correct_indices
                    )
                ),
            )
            counter_action_weight = (
                action_weight
                if action_weight.ndim == 0
                else action_weight.index_select(0, correct_indices)
            )
            weighted_correct = correct_action_loss * counter_action_weight
            weighted_counterfactual = (
                counterfactual_per_sample * counter_action_weight
            )
            shuffled_action_gap = self._masked_counterfactual_mean(
                weighted_counterfactual - weighted_correct,
                shuffle_active,
            )
            ranking_margin = float(
                self.target_module_config.get(
                    "utilization_shuffle_margin", 0.01
                )
            )
            if ranking_margin < 0:
                raise ValueError("utilization_shuffle_margin must be non-negative.")
            shuffled_action_ranking = self._masked_counterfactual_mean(
                F.relu(
                    ranking_margin
                    + weighted_correct
                    - weighted_counterfactual
                ),
                shuffle_active,
            )
            ranking_weight = float(
                self.target_module_config.get(
                    "utilization_shuffle_weight", 0.0
                )
            )
            loss_total = loss_total + ranking_weight * shuffled_action_ranking

        safe_bypass_enabled = bool(
            self.target_module_config.get("safe_bypass_enabled", False)
        )
        safe_bypass_every = int(
            self.target_module_config.get("safe_bypass_every", 0)
        )
        safe_bypass_start_step = int(
            self.target_module_config.get("safe_bypass_start_step", 0)
        )
        safe_bypass_phase = int(
            self.target_module_config.get("safe_bypass_phase", 0)
        )
        if safe_bypass_every < 0:
            raise ValueError("safe_bypass_every must be non-negative.")
        if safe_bypass_every > 0 and not 0 <= safe_bypass_phase < safe_bypass_every:
            raise ValueError("safe_bypass_phase must be in [0,safe_bypass_every).")
        run_safe_bypass = (
            safe_bypass_enabled
            and target_kv_cache is not None
            and target_output is not None
            and safe_bypass_every > 0
            and scheduled_step >= safe_bypass_start_step
            and scheduled_step % safe_bypass_every == safe_bypass_phase
        )
        if run_safe_bypass:
            low_teacher = target_output.auxiliary.get(
                "semantic_reliability_target"
            )
            low_teacher_valid = target_output.auxiliary.get(
                "semantic_reliability_target_valid"
            )
            low_candidates = torch.arange(
                batch_size, device=pred_action.device
            )[:0]
            if low_teacher is not None and low_teacher_valid is not None:
                low_threshold = float(
                    self.target_module_config.get(
                        "safe_bypass_teacher_reliability_max", 0.25
                    )
                )
                if not 0.0 <= low_threshold <= 1.0:
                    raise ValueError(
                        "safe_bypass_teacher_reliability_max must be in [0,1]."
                    )
                low_eligible = (
                    low_teacher_valid.reshape(-1).bool()
                    & (low_teacher.reshape(-1) <= low_threshold)
                )
                low_candidates = torch.arange(
                    batch_size, device=pred_action.device
                )[low_eligible]
            configured_low_batch = int(
                self.target_module_config.get("safe_bypass_batch_size", 1)
            )
            if configured_low_batch <= 0:
                raise ValueError("safe_bypass_batch_size must be positive.")
            low_batch = min(configured_low_batch, batch_size)
            low_offset = (scheduled_step // safe_bypass_every) * low_batch
            low_indices, low_active = self._fixed_counterfactual_indices(
                low_candidates,
                branch_size=low_batch,
                source_batch_size=batch_size,
                offset=low_offset,
            )
            safe_bypass_valid_fraction = low_active.mean()
            off_action = self._counterfactual_action_prediction_flux2(
                indices=low_indices,
                target_kv_cache=None,
                video_pre=video_pre,
                action_pre=action_pre,
                attention_mask=attention_mask,
                source_batch_size=batch_size,
            ).detach()
            conditioned_action = pred_action.index_select(0, low_indices)
            valid_element = (~inputs["action_is_pad"].index_select(
                0, low_indices
            ).bool())[:, :, None].expand_as(conditioned_action)
            action_dim_is_pad = inputs.get("action_dim_is_pad")
            if action_dim_is_pad is not None:
                valid_element = valid_element & (
                    ~action_dim_is_pad.index_select(0, low_indices).bool()
                )[:, None, :]
            element_weight = valid_element.float()
            squared_delta = (
                conditioned_action.float() - off_action.float()
            ).square()
            per_sample_elements = element_weight.flatten(1).sum(dim=1).clamp_min(
                1.0
            )
            per_sample_consistency = (
                squared_delta * element_weight
            ).flatten(1).sum(dim=1) / per_sample_elements
            per_sample_off_energy = (
                off_action.float().square() * element_weight
            ).flatten(1).sum(dim=1) / per_sample_elements
            safe_bypass_consistency = self._masked_counterfactual_mean(
                per_sample_consistency,
                low_active,
            )
            off_energy = self._masked_counterfactual_mean(
                per_sample_off_energy,
                low_active,
            )
            safe_bypass_relative_l2 = (
                safe_bypass_consistency.sqrt()
                / off_energy.sqrt().clamp_min(1e-6)
            )
            safe_bypass_weight = float(
                self.target_module_config.get("safe_bypass_weight", 0.0)
            )
            if safe_bypass_weight < 0:
                raise ValueError("safe_bypass_weight must be non-negative.")
            loss_total = loss_total + safe_bypass_weight * safe_bypass_consistency
        if loss_mask is not None:
            loss_total = loss_total + self.loss_lambda_mask * loss_mask
        cross_view_loss_metrics: dict[str, float] = {}
        cross_view_forward_metrics = tokens_out.get(
            "cross_view_fusion_metrics", {}
        )
        correspondence_config = self.cross_view_fusion_config.get(
            "correspondence_supervision", {}
        )
        if bool(correspondence_config.get("enabled", False)):
            correspondence_loss = cross_view_forward_metrics.get(
                "correspondence_loss"
            )
            if not torch.is_tensor(correspondence_loss) or correspondence_loss.numel() != 1:
                raise RuntimeError(
                    "Enabled correspondence supervision produced no scalar loss."
                )
            configured_weight = float(
                correspondence_config.get("loss_weight", 0.02)
            )
            if configured_weight < 0.0:
                raise ValueError(
                    "Cross-view correspondence loss_weight must be non-negative."
                )
            ramp = self._cross_view_correspondence_ramp()
            weighted_correspondence_loss = (
                configured_weight * ramp * correspondence_loss
            )
            loss_total = loss_total + weighted_correspondence_loss
            cross_view_loss_metrics = {
                "loss_cross_view_correspondence": float(
                    weighted_correspondence_loss.detach().float().item()
                ),
                "cross_view_fusion/correspondence_loss_weight": (
                    configured_weight * ramp
                ),
            }
        geometry_metrics: dict[str, float] = {}
        if self.geometry_alignment_enabled:
            geometry_hidden = tokens_out.get("geometry_hidden")
            if geometry_hidden is None:
                raise RuntimeError(
                    "Geometry alignment is enabled but MoT returned no captured "
                    "middle hidden state."
                )
            geometry_loss, geometry_metrics = (
                self._geometry_alignment_training_loss(
                    geometry_hidden=geometry_hidden,
                    video_pre=video_pre,
                    sample=sample,
                    timestep_video=timestep_video,
                )
            )
            loss_total = loss_total + geometry_loss
        geometric_effect_metrics: dict[str, float] = {}
        if self.geometric_effect_enabled:
            geometric_effect_loss, geometric_effect_metrics = (
                self._geometric_effect_training_loss(
                    pred_video=pred_video,
                    pred_action=pred_action,
                    noisy_latent=noisy_latent,
                    noisy_action=noisy_action,
                    timestep_video=timestep_video,
                    timestep_action=timestep_action,
                    inputs=inputs,
                    sample=sample,
                )
            )
            loss_total = loss_total + geometric_effect_loss
        full_state_alignment_metrics: dict[str, float] = {}
        if self.full_state_alignment_enabled:
            full_state_alignment_loss, full_state_alignment_metrics = (
                self._full_state_alignment_training_loss(
                    pred_video=pred_video,
                    pred_action=pred_action,
                    noisy_latent=noisy_latent,
                    noisy_action=noisy_action,
                    timestep_video=timestep_video,
                    timestep_action=timestep_action,
                    inputs=inputs,
                    sample=sample,
                )
            )
            loss_total = loss_total + full_state_alignment_loss
        self._attach_target_injection_diagnostics(target_output, target_kv_cache)
        metrics = {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
        }
        if clean_action_pre is not None:
            metrics.update(
                {
                    "action_conditioned_edit/enabled": 1.0,
                    "action_conditioned_edit/clean_action_valid_fraction": float(
                        clean_action_validity.float().mean().item()
                    ),
                    "action_conditioned_edit/clean_action_rms": float(
                        clean_action_rms.item()
                    ),
                    "action_conditioned_edit/clean_action_tokens": float(
                        clean_action_pre["tokens"].shape[1]
                    ),
                }
            )
        for name, value in cross_view_forward_metrics.items():
            metrics[f"cross_view_fusion/{name}"] = float(
                value.detach().float().item()
            )
        metrics.update(cross_view_loss_metrics)
        metrics.update(geometry_metrics)
        metrics.update(geometric_effect_metrics)
        metrics.update(full_state_alignment_metrics)
        metrics.update(target_action_metrics)
        for name, (weight, value) in weighted_joint_stream_losses.items():
            metrics[f"loss_target/{name}"] = weight * float(
                value.detach().item()
            )
        if target_output is not None:
            for key, value in target_output.auxiliary.items():
                if not key.startswith("joint_stream_diag/"):
                    continue
                if torch.is_tensor(value) and value.numel() > 0:
                    metrics[f"target/{key.split('/', 1)[1]}"] = float(
                        value.detach().float().mean().item()
                    )
        if shuffled_action_ranking is not None:
            ranking_weight = float(
                self.target_module_config.get(
                    "utilization_shuffle_weight", 0.0
                )
            )
            metrics["loss_target/shuffled_action_ranking"] = (
                ranking_weight
                * float(shuffled_action_ranking.detach().item())
            )
            metrics["target/shuffled_action_loss_gap"] = float(
                shuffled_action_gap.detach().item()
            )
            metrics["target/shuffled_action_valid_fraction"] = float(
                shuffled_action_valid_fraction.detach().item()
            )
            if shuffled_reference_distance is not None:
                metrics["target/shuffled_reference_distance_m"] = float(
                    shuffled_reference_distance.detach().item()
                )
        if safe_bypass_consistency is not None:
            safe_bypass_weight = float(
                self.target_module_config.get("safe_bypass_weight", 0.0)
            )
            metrics["loss_target/safe_bypass_consistency"] = (
                safe_bypass_weight
                * float(safe_bypass_consistency.detach().item())
            )
            metrics["target/safe_bypass_relative_l2"] = float(
                safe_bypass_relative_l2.detach().item()
            )
            metrics["target/safe_bypass_valid_fraction"] = float(
                safe_bypass_valid_fraction.detach().item()
            )
        if loss_mask is not None:
            metrics["loss_mask"] = self.loss_lambda_mask * float(loss_mask.detach().item())
        if target_output is not None:
            decoded_relative = (
                None
                if self.target_kv_adapter is None
                else self.target_kv_adapter.decode_action_geometry(
                    tokens_out["action"]
                )
            )
            if decoded_relative is not None:
                teacher_reference = target_output.auxiliary.get(
                    "teacher_reference"
                )
                teacher_valid = target_output.auxiliary.get(
                    "teacher_reference_valid"
                )
                agent_position = target_output.auxiliary.get(
                    "agent_position_world"
                )
                agent_valid = target_output.auxiliary.get(
                    "agent_position_valid"
                )
                utilization_loss = decoded_relative.sum() * 0.0
                utilization_valid_fraction = decoded_relative.new_zeros(())
                if (
                    teacher_reference is not None
                    and teacher_valid is not None
                    and agent_position is not None
                    and agent_valid is not None
                ):
                    valid_tokens = teacher_valid.bool()
                    teacher_point = (
                        teacher_reference.float()
                        * valid_tokens.float().unsqueeze(-1)
                    ).sum(dim=1) / valid_tokens.float().sum(
                        dim=1, keepdim=True
                    ).clamp_min(1.0)
                    teacher_batch_valid = valid_tokens.any(dim=1)
                    if agent_position.ndim == 2:
                        selected_agent_position = agent_position.float()
                        selected_agent_valid = agent_valid.bool()
                    elif agent_position.ndim == 3:
                        if agent_valid.ndim != 2 or agent_valid.shape != agent_position.shape[:2]:
                            raise ValueError(
                                "Bimanual agent positions require aligned [B,A] validity."
                            )
                        anchor_distance = (
                            teacher_point[:, None] - agent_position.float()
                        ).norm(dim=-1)
                        anchor_distance = anchor_distance.masked_fill(
                            ~agent_valid.bool(), float("inf")
                        )
                        selected_index = anchor_distance.argmin(dim=1)
                        selected_agent_position = agent_position.float()[
                            torch.arange(
                                agent_position.shape[0],
                                device=agent_position.device,
                            ),
                            selected_index,
                        ]
                        selected_agent_valid = agent_valid.bool().any(dim=1)
                    else:
                        raise ValueError(
                            "agent_position_world must be [B,3] or [B,A,3], got "
                            f"{tuple(agent_position.shape)}."
                        )
                    valid_batch = teacher_batch_valid & selected_agent_valid
                    utilization_teacher_min = self.target_module_config.get(
                        "utilization_teacher_reliability_min"
                    )
                    if utilization_teacher_min is not None:
                        utilization_teacher = target_output.auxiliary.get(
                            "semantic_reliability_target"
                        )
                        utilization_teacher_valid = target_output.auxiliary.get(
                            "semantic_reliability_target_valid"
                        )
                        if (
                            utilization_teacher is None
                            or utilization_teacher_valid is None
                        ):
                            valid_batch = torch.zeros_like(valid_batch)
                        else:
                            threshold = float(utilization_teacher_min)
                            if not 0.0 <= threshold <= 1.0:
                                raise ValueError(
                                    "utilization_teacher_reliability_min must be in [0,1]."
                                )
                            valid_batch = (
                                valid_batch
                                & utilization_teacher_valid.reshape(-1).bool()
                                & (
                                    utilization_teacher.reshape(-1)
                                    >= threshold
                                )
                            )
                    target_scale = float(
                        self.target_module_config.get(
                            "utilization_decode_target_scale", 0.25
                        )
                    )
                    if target_scale <= 0:
                        raise ValueError(
                            "utilization_decode_target_scale must be positive."
                        )
                    target_relative = (
                        teacher_point - selected_agent_position
                    ) / target_scale
                    per_sample_utilization = F.smooth_l1_loss(
                        decoded_relative.float(),
                        target_relative.detach(),
                        beta=0.2,
                        reduction="none",
                    ).mean(dim=-1)
                    utilization_loss = (
                        per_sample_utilization * valid_batch.float()
                    ).sum() / valid_batch.float().sum().clamp_min(1.0)
                    utilization_valid_fraction = valid_batch.float().mean()
                utilization_weight = float(
                    self.target_module_config.get(
                        "utilization_decode_weight", 0.0
                    )
                )
                loss_total = loss_total + utilization_weight * utilization_loss
                metrics["loss_target/action_geometry_decode"] = (
                    utilization_weight
                    * float(utilization_loss.detach().item())
                )
                metrics["target/utilization_decode_valid_fraction"] = float(
                    utilization_valid_fraction.detach().item()
                )
            target_masks = sample.get("target_masks")
            target_mask_valid = sample.get("target_mask_valid")
            target_mask_confidence = sample.get("target_mask_confidence")
            current_masks = None if target_masks is None else target_masks[:, :, 0]
            future_masks = None if target_masks is None else target_masks[:, :, -1]
            current_mask_valid = (
                None if target_mask_valid is None else target_mask_valid[:, :, 0]
            )
            future_mask_valid = (
                None if target_mask_valid is None else target_mask_valid[:, :, -1]
            )
            current_mask_confidence = (
                None
                if target_mask_confidence is None
                else target_mask_confidence[:, :, 0]
            )
            pseudo_depth = sample.get("pseudo_depth")
            pseudo_depth_valid = sample.get("pseudo_depth_valid")
            if pseudo_depth is not None:
                pseudo_depth = pseudo_depth[:, :, 0]
            if pseudo_depth_valid is not None:
                pseudo_depth_valid = pseudo_depth_valid[:, :, 0]
            pseudo_dropout = float(
                self.target_module_config.get("pseudo_depth_dropout", 0.0)
            )
            if (
                pseudo_depth_valid is not None
                and pseudo_dropout > 0
                and self.training
            ):
                with self._target_rng_context(stream=1):
                    keep_depth = (
                        torch.rand(
                            pseudo_depth_valid.shape,
                            device=pseudo_depth_valid.device,
                        )
                        >= pseudo_dropout
                    )
                pseudo_depth_valid = pseudo_depth_valid & keep_depth
            current_masks = (
                None
                if current_masks is None
                else current_masks.to(self.device, dtype=torch.float32, non_blocking=True)
            )
            future_masks = (
                None
                if future_masks is None
                else future_masks.to(self.device, dtype=torch.float32, non_blocking=True)
            )
            current_mask_valid = (
                None
                if current_mask_valid is None
                else current_mask_valid.to(self.device, dtype=torch.bool, non_blocking=True)
            )
            future_mask_valid = (
                None
                if future_mask_valid is None
                else future_mask_valid.to(self.device, dtype=torch.bool, non_blocking=True)
            )
            current_mask_confidence = (
                None
                if current_mask_confidence is None
                else current_mask_confidence.to(
                    self.device, dtype=torch.float32, non_blocking=True
                )
            )
            pseudo_depth = (
                None
                if pseudo_depth is None
                else pseudo_depth.to(self.device, dtype=torch.float32, non_blocking=True)
            )
            pseudo_depth_valid = (
                None
                if pseudo_depth_valid is None
                else pseudo_depth_valid.to(self.device, dtype=torch.bool, non_blocking=True)
            )
            target_losses = self.target_geometry_loss(
                target_output,
                target_masks=current_masks,
                future_target_masks=future_masks,
                target_mask_valid=current_mask_valid,
                future_mask_valid=future_mask_valid,
                target_mask_confidence=current_mask_confidence,
                pseudo_depth=pseudo_depth,
                pseudo_depth_valid=pseudo_depth_valid,
            )
            default_weights = {
                "attention_mask_alignment": 0.0,
                "teacher_reference": 0.0,
                "teacher_reference_set_matching": 0.0,
                "teacher_projection_correspondence": 0.0,
                "semantic_reliability_calibration": 0.0,
                "semantic_reliability_ranking": 0.0,
                "current_mask_projection": 0.20,
                "future_mask_projection": 0.20,
                "cross_view_consistency": 0.10,
                "current_reference_to_mask": 0.20,
                "future_reference_to_mask": 0.10,
                "current_reference_frustum": 0.10,
                "future_reference_frustum": 0.05,
                "pseudo_depth_prior": 0.05,
                "token_repulsion": 0.01,
                "reference_regularization": 0.05,
                "uncertainty_calibration": 0.01,
            }
            configured_weights = dict(
                self.target_module_config.get("loss_weights", {})
            )
            for loss_name, target_loss in target_losses.items():
                weight = float(
                    configured_weights.get(
                        loss_name,
                        default_weights.get(loss_name, 0.0),
                    )
                )
                loss_total = loss_total + weight * target_loss
                metrics[f"loss_target/{loss_name}"] = weight * float(
                    target_loss.detach().item()
                )
            target_diagnostics = self.target_geometry_loss.diagnostics(
                target_output,
                target_masks=current_masks,
                target_mask_valid=current_mask_valid,
            )
            for diagnostic_name, diagnostic_value in target_diagnostics.items():
                metrics[f"target/{diagnostic_name}"] = float(
                    diagnostic_value.detach().item()
                )
            for diagnostic_name in (
                "target_reliability_score",
                "target_geometry_reliability_score",
                "target_semantic_reliability_score",
                "target_reliability_gain",
                "target_reliability_suppressed",
                "target_kv_rms_before_reliability",
                "target_kv_rms_after_reliability",
                "target_film_rms_before_reliability",
                "target_film_rms_after_reliability",
            ):
                diagnostic_value = target_output.auxiliary.get(diagnostic_name)
                if torch.is_tensor(diagnostic_value) and diagnostic_value.numel() > 0:
                    metrics[f"target/{diagnostic_name}"] = float(
                        diagnostic_value.detach().float().mean().item()
                    )
            if self.target_kv_adapter is not None:
                effective_gates = self.target_kv_adapter.effective_layer_gates().float().abs()
                active = [
                    index
                    for index in range(effective_gates.numel())
                    if self.target_kv_adapter._layer_enabled(index)
                ]
                if active:
                    selected = effective_gates[active]
                    metrics["target/gate_abs_mean"] = float(
                        selected.mean().detach().item()
                    )
                    metrics["target/gate_abs_max"] = float(
                        selected.max().detach().item()
                    )
                if target_kv_cache is not None:
                    film_values = []
                    for layer in (
                        list(target_kv_cache.get("double", ()))
                        + list(target_kv_cache.get("single", ()))
                    ):
                        if layer is None or "film_scale" not in layer:
                            continue
                        strength = float(layer.get("film_strength", 0.0))
                        film_values.append(
                            strength
                            * torch.cat(
                                (layer["film_scale"], layer["film_shift"]),
                                dim=-1,
                            ).float().square().mean().sqrt()
                        )
                    if film_values:
                        effective_film = torch.stack(film_values)
                        metrics["target/film_effective_rms_mean"] = float(
                            effective_film.mean().detach().item()
                        )
                        metrics["target/film_effective_rms_max"] = float(
                            effective_film.max().detach().item()
                        )
        return loss_total, metrics

    def _training_loss_dim(self, sample, tiled: bool = False):
        inputs = self.build_inputs_dim(sample, tiled=tiled)
        target_latent = inputs["target_latent"]
        source_latent = inputs["source_latent"]
        condition = inputs["condition"]
        condition_mask = inputs["condition_mask"]
        action = inputs["action"]
        batch_size = int(target_latent.shape[0])

        noise_video = torch.randn_like(target_latent)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=target_latent.dtype,
        )
        noisy_latent = self.train_video_scheduler.add_noise(target_latent, noise_video, timestep_video)
        target_video = self.train_video_scheduler.training_target(target_latent, noise_video, timestep_video)

        cond_latent = torch.randn_like(target_latent)
        timestep_cond = torch.full(
            (batch_size,),
            float(self.train_video_scheduler.num_train_timesteps),
            device=self.device,
            dtype=target_latent.dtype,
        )

        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.train_action_scheduler.training_target(action, noise_action, timestep_action)

        video_pre = self.video_expert.pre_dit(
            x=noisy_latent,
            timestep=timestep_video,
            context=condition,
            context_mask=condition_mask,
            latents_condition=source_latent if self.dim_with_latents_condition else None,
        )
        cond_pre = self.video_expert.pre_dit(
            x=cond_latent,
            timestep=timestep_cond,
            context=condition,
            context_mask=condition_mask,
            latents_condition=source_latent if self.dim_with_latents_condition else None,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
        )
        tokens_out = self.mot(
            embeds_all={
                "video": video_pre["tokens"],
                "cond": cond_pre["tokens"],
                "action": action_pre["tokens"],
            },
            attention_mask=None,
            freqs_all={},
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                    "hw": (video_pre["meta"]["token_height"], video_pre["meta"]["token_width"]),
                },
                "cond": {
                    "context": cond_pre["context"],
                    "mask": cond_pre["context_mask"],
                    "hw": (cond_pre["meta"]["token_height"], cond_pre["meta"]["token_width"]),
                },
                "action": {
                    "context_tokens": cond_pre["context_tokens"],
                    "context_mask_bool": cond_pre["context_mask_bool"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "cond": cond_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
        )
        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)

        video_loss_per_sample = F.mse_loss(pred_video.float(), target_video.float(), reduction="none").flatten(1).mean(dim=1)
        video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
            video_loss_per_sample.device,
            dtype=video_loss_per_sample.dtype,
        )
        loss_video = (video_loss_per_sample * video_weight).mean()
        action_loss_per_sample = self._compute_action_loss_per_sample(
            pred_action=pred_action,
            target_action=target_action,
            action_is_pad=inputs["action_is_pad"],
            action_dim_is_pad=inputs.get("action_dim_is_pad"),
        )
        action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
            action_loss_per_sample.device,
            dtype=action_loss_per_sample.dtype,
        )
        loss_action = (action_loss_per_sample * action_weight).mean()
        loss_total = self.loss_lambda_video * loss_video + self.loss_lambda_action * loss_action
        return loss_total, {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
        }

    def training_loss(self, sample, tiled: bool = False):
        if self.stack == "dim":
            return self._training_loss_dim(sample, tiled=tiled)
        if self.stack == "flux2":
            return self._training_loss_flux2(sample, tiled=tiled)
        if self.stack == "ovis_u1":
            return self._training_loss_ovis_u1(sample, tiled=tiled)
        if self.stack == "omnigen2":
            return self._training_loss_omnigen2(sample, tiled=tiled)

        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        batch_size = input_latents.shape[0]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        image_is_pad = inputs["image_is_pad"]

        noise_video = torch.randn_like(input_latents)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=input_latents.dtype,
        )
        latents = self.train_video_scheduler.add_noise(input_latents, noise_video, timestep_video)
        target_video = self.train_video_scheduler.training_target(input_latents, noise_video, timestep_video)

        if inputs["first_frame_latents"] is not None:
            latents[:, :, 0:1] = inputs["first_frame_latents"]

        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.train_action_scheduler.training_target(action, noise_action, timestep_action)

        video_pre = self.video_expert.pre_dit(
            x=latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=action,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )

        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        video_tokens = video_pre["tokens"]
        action_tokens = action_pre["tokens"]

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_tokens.shape[1],
            action_seq_len=action_tokens.shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_tokens.device,
        )
        tokens_out = self.mot(
            embeds_all={
                "video": video_tokens,
                "action": action_tokens,
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)

        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)

        include_initial_video_step = inputs["first_frame_latents"] is None
        if inputs["first_frame_latents"] is not None:
            pred_video = pred_video[:, :, 1:]
            target_video = target_video[:, :, 1:]

        loss_video_per_sample = self._compute_video_loss_per_sample(
            pred_video=pred_video,
            target_video=target_video,
            image_is_pad=image_is_pad,
            include_initial_video_step=include_initial_video_step,
        )
        video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
            loss_video_per_sample.device, dtype=loss_video_per_sample.dtype
        )
        loss_video = (loss_video_per_sample * video_weight).mean()

        action_loss_per_sample = self._compute_action_loss_per_sample(
            pred_action=pred_action,
            target_action=target_action,
            action_is_pad=action_is_pad,
            action_dim_is_pad=inputs.get("action_dim_is_pad"),
        )

        action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
            action_loss_per_sample.device, dtype=action_loss_per_sample.dtype
        )
        loss_action = (action_loss_per_sample * action_weight).mean()

        loss_total = self.loss_lambda_video * loss_video + self.loss_lambda_action * loss_action
        loss_dict = {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
        }
        return loss_total, loss_dict

    @torch.no_grad()
    def _predict_joint_noise(
        self,
        latents_video: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        gt_action: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        video_pre = self.video_expert.pre_dit(
            x=latents_video,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=gt_action,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )

        tokens_out = self.mot(
            embeds_all={
                "video": video_pre["tokens"],
                "action": action_pre["tokens"],
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_video, pred_action

    @torch.no_grad()
    def _predict_action_noise(
        self,
        first_frame_latents: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
    ) -> torch.Tensor:
        timestep_video = torch.zeros_like(timestep_action, dtype=first_frame_latents.dtype, device=self.device)
        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )
        tokens_out = self.mot(
            embeds_all={
                "video": video_pre["tokens"],
                "action": action_pre["tokens"],
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
        )
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_action

    @torch.no_grad()
    def _predict_action_noise_with_cache(
        self,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
    ) -> torch.Tensor:
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        action_tokens = self.mot.forward_action_with_video_cache(
            action_tokens=action_pre["tokens"],
            action_freqs=action_pre["freqs"],
            action_t_mod=action_pre["t_mod"],
            action_context_payload={
                "context": action_pre["context"],
                "mask": action_pre["context_mask"],
            },
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
        )
        return self.action_expert.post_dit(action_tokens, action_pre)

    @torch.no_grad()
    def infer_joint(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_video_frames: int,
        action_horizon: int,
        action: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        test_action_with_infer_action: bool = True,
    ) -> dict[str, Any]:
        self.eval()
        if test_action_with_infer_action:
            if seed is None:
                raise ValueError("`test_action_with_infer_action=True` requires non-null `seed`.")
            action_only_out = self.infer_action(
                prompt=prompt,
                input_image=input_image.clone(),
                action_horizon=action_horizon,
                context=context.clone() if context is not None else None,
                context_mask=context_mask.clone() if context_mask is not None else None,
                num_inference_steps=num_inference_steps,
                sigma_shift=sigma_shift,
                seed=seed,
                rand_device=rand_device,
                tiled=tiled,
                proprio=proprio.clone() if proprio is not None else None,
            )["action"]

        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        checked_h, checked_w, checked_t = self._check_resize_height_width(height, width, num_video_frames)
        if (checked_h, checked_w) != (height, width):
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if checked_t != num_video_frames:
            raise ValueError(
                f"`num_video_frames` must satisfy T % 4 == 1, got {num_video_frames}"
            )
        if action is not None:
            if action.ndim == 2:
                action = action.unsqueeze(0)
            if action.ndim != 3 or action.shape[0] != 1 or action.shape[1] != action_horizon:

                raise ValueError(
                    f"`action` must have shape [1, T, a_dim] or [T, a_dim], got {tuple(action.shape)} with action_horizon={action_horizon}"
                )
            action = action.to(device=self.device, dtype=self.torch_dtype)
        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        latent_t = (num_video_frames - 1) // self.vae.temporal_downsample_factor + 1
        latent_h = height // self.vae.upsampling_factor
        latent_w = width // self.vae.upsampling_factor

        video_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        action_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_video = torch.randn(
            (1, self.vae.model.z_dim, latent_t, latent_h, latent_w),
            generator=video_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=action_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)
        latents_video[:, :, 0:1] = first_frame_latents.clone()
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

        infer_timesteps_video, infer_deltas_video = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )
        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for step_t_video, step_delta_video, step_t_action, step_delta_action in zip(
            infer_timesteps_video,
            infer_deltas_video,
            infer_timesteps_action,
            infer_deltas_action,
        ):
            timestep_video = step_t_video.unsqueeze(0).to(dtype=latents_video.dtype, device=self.device)
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)

            pred_video_posi, pred_action_posi = self._predict_joint_noise(
                latents_video=latents_video,
                latents_action=latents_action,
                timestep_video=timestep_video,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                fuse_vae_embedding_in_latents=fuse_flag,
                gt_action=action,
            )
            pred_video = pred_video_posi
            pred_action = pred_action_posi

            latents_video = self.infer_video_scheduler.step(pred_video, step_delta_video, latents_video)
            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)
            latents_video[:, :, 0:1] = first_frame_latents.clone()

        action_out = latents_action[0].detach().to(device="cpu", dtype=torch.float32)
        if test_action_with_infer_action:
            if not torch.allclose(action_out, action_only_out, atol=1e-2, rtol=1e-2):
                max_abs_diff = (action_out - action_only_out).abs().max().item()
                logger.warning(
                    f"Action from infer_joint and infer_action differ with max abs diff {max_abs_diff:.6f}. "
                )

        return {
            "video": self._decode_latents(latents_video, tiled=tiled),
            "action": action_out,
        }

    @torch.no_grad()
    def infer_action(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        input_mask: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        profile_infer_timing: bool = False,
        camera_intrinsics_cv: Optional[torch.Tensor] = None,
        world_to_camera_cv: Optional[torch.Tensor] = None,
        view_valid: Optional[torch.Tensor] = None,
        camera_image_size: Optional[torch.Tensor] = None,
        initial_target_mask: Optional[torch.Tensor] = None,
        agent_position_world: Optional[torch.Tensor] = None,
        agent_position_valid: Optional[torch.Tensor] = None,
        previous_target_state: Any = None,
        return_target_state: bool = False,
    ) -> dict[str, Any]:
        if self.stack == "dim":
            return self.infer_action_dim(
                prompt=prompt,
                input_image=input_image,
                action_horizon=action_horizon,
                proprio=proprio,
                context=context,
                context_mask=context_mask,
                num_inference_steps=num_inference_steps,
                sigma_shift=sigma_shift,
                seed=seed,
                rand_device=rand_device,
            )
        if self.stack == "flux2":
            return self.infer_action_flux2(
                prompt=prompt,
                input_image=input_image,
                input_mask=input_mask,
                action_horizon=action_horizon,
                proprio=proprio,
                context=context,
                context_mask=context_mask,
                num_inference_steps=num_inference_steps,
                sigma_shift=sigma_shift,
                seed=seed,
                rand_device=rand_device,
                camera_intrinsics_cv=camera_intrinsics_cv,
                world_to_camera_cv=world_to_camera_cv,
                view_valid=view_valid,
                camera_image_size=camera_image_size,
                initial_target_mask=initial_target_mask,
                agent_position_world=agent_position_world,
                agent_position_valid=agent_position_valid,
                previous_target_state=previous_target_state,
                return_target_state=return_target_state,
            )
        if self.stack == "ovis_u1":
            return self.infer_action_ovis_u1(
                prompt=prompt,
                input_image=input_image,
                action_horizon=action_horizon,
                proprio=proprio,
                context=context,
                context_mask=context_mask,
                num_inference_steps=num_inference_steps,
                sigma_shift=sigma_shift,
                seed=seed,
                rand_device=rand_device,
            )
        if self.stack == "omnigen2":
            return self.infer_action_omnigen2(
                prompt=prompt,
                input_image=input_image,
                action_horizon=action_horizon,
                proprio=proprio,
                context=context,
                context_mask=context_mask,
                num_inference_steps=num_inference_steps,
                sigma_shift=sigma_shift,
                seed=seed,
                rand_device=rand_device,
                profile_infer_timing=profile_infer_timing,
            )

        self.eval()
        if str(getattr(self.video_expert, "video_attention_mask_mode", "")) != "first_frame_causal":
            raise ValueError(
                "`infer_action` requires `video_attention_mask_mode='first_frame_causal'`."
            )

        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

        timestep_video = torch.zeros(
            (first_frame_latents.shape[0],),
            dtype=first_frame_latents.dtype,
            device=self.device,
        )
        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_flag,
        )
        video_seq_len = int(video_pre["tokens"].shape[1])
        patch_size = tuple(getattr(self.video_expert, "patch_size", (1, 1, 1)))
        condition_grid = (
            int(first_frame_latents.shape[3]) // int(patch_size[1]),
            int(first_frame_latents.shape[4]) // int(patch_size[2]),
        )
        self._configure_action_attention_capture(
            condition_slice=(0, video_seq_len),
            condition_grid=condition_grid,
            prefix_len=video_seq_len,
            action_len=int(latents_action.shape[1]),
            metadata={
                "stack": str(self.stack),
                "source": "imagewam_infer_action",
                "condition": "first_frame_latents",
                "input_size": [int(height), int(width)],
            },
        )
        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_seq_len,
            action_seq_len=latents_action.shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )
        video_kv_cache = self.mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload={
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
        )

        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for action_step_idx, (step_t_action, step_delta_action) in enumerate(zip(infer_timesteps_action, infer_deltas_action)):
            self._start_action_attention_capture_step(action_step_idx)
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)

            pred_action_posi = self._predict_action_noise_with_cache(
                latents_action=latents_action,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
            )
            pred_action = pred_action_posi

            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)

        return {
            "action": latents_action[0].detach().to(device="cpu", dtype=torch.float32),
        }

    @torch.no_grad()
    def infer_action_dim(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
    ) -> dict[str, Any]:
        self.eval()
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(f"`input_image` must be [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}")
        downsample = int(self.video_expert.vae_downsample_rate)
        if input_image.shape[-2] % downsample != 0 or input_image.shape[-1] % downsample != 0:
            raise ValueError(
                f"DIM input spatial dims must be multiples of {downsample}, got {tuple(input_image.shape[-2:])}."
            )
        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        batch_size = int(input_image.shape[0])

        if context is not None or context_mask is not None:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            condition = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            condition_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        else:
            if prompt is None:
                raise ValueError("DIM action inference requires `prompt` unless precomputed context is provided.")
            condition, condition_mask = self._encode_dim_condition_online(prompt, input_image)
        if self.proprio_encoder is not None or proprio is not None:
            condition, condition_mask = self._append_proprio_to_context_if_enabled(
                context=condition,
                context_mask=condition_mask,
                proprio=proprio,
                source="DIM action inference",
            )

        source_latent = self._encode_dim_image_latents(input_image)
        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        cond_latent = torch.randn(
            source_latent.shape,
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        latents_action = torch.randn(
            (batch_size, action_horizon, self.action_expert.action_dim),
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        timestep_cond = torch.full(
            (batch_size,),
            float(self.infer_video_scheduler.num_train_timesteps),
            device=self.device,
            dtype=source_latent.dtype,
        )
        cond_pre = self.video_expert.pre_dit(
            x=cond_latent,
            timestep=timestep_cond,
            context=condition,
            context_mask=condition_mask,
            latents_condition=source_latent if self.dim_with_latents_condition else None,
        )
        cond_cache = self.mot.prefill_sana_condition_cache(
            cond_tokens=cond_pre["tokens"],
            cond_t_mod=cond_pre["t_mod"],
            cond_context_payload={
                "context": cond_pre["context"],
                "mask": cond_pre["context_mask"],
                "hw": (cond_pre["meta"]["token_height"], cond_pre["meta"]["token_width"]),
            },
        )
        infer_timesteps, infer_deltas = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        action_context_payload = {
            "context_tokens": cond_pre["context_tokens"],
            "context_mask_bool": cond_pre["context_mask_bool"],
        }
        for step_t, step_delta in zip(infer_timesteps, infer_deltas):
            timestep_action = step_t.expand(batch_size).to(dtype=latents_action.dtype, device=self.device)
            action_pre = self.action_expert.pre_dit(
                action_tokens=latents_action,
                timestep=timestep_action,
            )
            action_tokens = self.mot.forward_sana_action_with_condition_cache(
                action_tokens=action_pre["tokens"],
                action_t_mod=action_pre["t_mod"],
                action_context_payload=action_context_payload,
                condition_cache=cond_cache,
            )
            pred_action = self.action_expert.post_dit(action_tokens, action_pre)
            latents_action = self.infer_action_scheduler.step(pred_action, step_delta, latents_action)
        return {"action": latents_action[0].detach().to(device="cpu", dtype=torch.float32)}

    @torch.no_grad()
    def infer_video_dim(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
    ) -> dict[str, Any]:
        self.eval()
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(f"`input_image` must be [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}")
        downsample = int(self.video_expert.vae_downsample_rate)
        if input_image.shape[-2] % downsample != 0 or input_image.shape[-1] % downsample != 0:
            raise ValueError(
                f"DIM input spatial dims must be multiples of {downsample}, got {tuple(input_image.shape[-2:])}."
            )
        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        batch_size = int(input_image.shape[0])

        if context is not None or context_mask is not None:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            condition = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            condition_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        else:
            if prompt is None:
                raise ValueError("DIM video inference requires `prompt` unless precomputed context is provided.")
            condition, condition_mask = self._encode_dim_condition_online(prompt, input_image)
        if self.proprio_encoder is not None or proprio is not None:
            condition, condition_mask = self._append_proprio_to_context_if_enabled(
                context=condition,
                context_mask=condition_mask,
                proprio=proprio,
                source="DIM video inference",
            )

        source_latent = self._encode_dim_image_latents(input_image)
        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_video = torch.randn(
            source_latent.shape,
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        infer_timesteps, infer_deltas = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )
        for step_t, step_delta in zip(infer_timesteps, infer_deltas):
            timestep_video = step_t.expand(batch_size).to(dtype=latents_video.dtype, device=self.device)
            video_pre = self.video_expert.pre_dit(
                x=latents_video,
                timestep=timestep_video,
                context=condition,
                context_mask=condition_mask,
                latents_condition=source_latent if self.dim_with_latents_condition else None,
            )
            x = video_pre["tokens"]
            context_payload = {
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
                "hw": (video_pre["meta"]["token_height"], video_pre["meta"]["token_width"]),
            }
            hw = tuple(context_payload["hw"])
            for layer_idx, block in enumerate(self.video_expert.blocks):
                state = self.mot._sana_video_io(block, x, video_pre["t_mod"], hw)
                attn = self.mot._sana_linear_attention(block.attn, state["q"], state["k"], state["v"])
                x = self.mot._sana_video_post(block, attn, state, context_payload)
            pred_video = self.video_expert.post_dit(x, video_pre)
            latents_video = self.infer_video_scheduler.step(pred_video, step_delta, latents_video)

        image = self._decode_dim_image_latents(latents_video)
        return {"image": image[0].detach().cpu()}

    @torch.no_grad()
    def infer_dim_separate(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
    ) -> dict[str, Any]:
        action_out = self.infer_action_dim(
            prompt=prompt,
            input_image=input_image,
            action_horizon=action_horizon,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
        )
        video_out = self.infer_video_dim(
            prompt=prompt,
            input_image=input_image,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
        )
        image = video_out["image"].detach().float().clamp(-1, 1)
        image = ((image + 1.0) * 127.5).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        return {"action": action_out["action"], "video": [Image.fromarray(image)]}

    @torch.no_grad()
    def infer_action_flux2(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        input_mask: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        camera_intrinsics_cv: Optional[torch.Tensor] = None,
        world_to_camera_cv: Optional[torch.Tensor] = None,
        view_valid: Optional[torch.Tensor] = None,
        camera_image_size: Optional[torch.Tensor] = None,
        initial_target_mask: Optional[torch.Tensor] = None,
        agent_position_world: Optional[torch.Tensor] = None,
        agent_position_valid: Optional[torch.Tensor] = None,
        previous_target_state: Any = None,
        return_target_state: bool = False,
    ) -> dict[str, Any]:
        self.eval()
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(f"`input_image` must be [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}")

        text_hidden, text_mask = self._prepare_flux2_infer_text(prompt, context, context_mask)
        if self.proprio_encoder is not None or proprio is not None:
            text_hidden, text_mask = self._append_proprio_to_context_if_enabled(
                context=text_hidden,
                context_mask=text_mask,
                proprio=proprio,
                source="FLUX.2 action inference",
            )
        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        ref_tokens, ref_img_ids = self._encode_flux2_joint_tokens(
            input_image,
            input_mask,
            time_value=10.0,
        )
        batch_size = int(ref_tokens.shape[0])
        empty_target = ref_tokens.new_zeros(batch_size, 0, ref_tokens.shape[-1])
        empty_target_ids = ref_img_ids.new_zeros(batch_size, 0, ref_img_ids.shape[-1])

        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_action = torch.randn(
            (batch_size, action_horizon, self.action_expert.action_dim),
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        video_timestep = torch.zeros((batch_size,), dtype=ref_tokens.dtype, device=self.device)
        video_pre = self.video_expert.pre_dit(
            x=empty_target,
            timestep=video_timestep,
            context=text_hidden,
            context_mask=text_mask,
            ref_image_hidden_states=ref_tokens,
            target_img_ids=empty_target_ids,
            ref_img_ids=ref_img_ids,
        )
        prefix_attention_mask = self._build_mot_attention_mask_flux2(
            batch_size=batch_size,
            txt_len=int(video_pre["txt_len"]),
            target_len=0,
            cond_len=int(video_pre["cond_len"]),
            action_len=0,
            device=latents_action.device,
            text_attention_mask=video_pre["text_mask"],
        )
        fusion_context = self._build_cross_view_fusion_context(
            source_image=input_image,
            target_masks=initial_target_mask,
            target_mask_valid=view_valid,
            target_mask_confidence=None,
            camera_intrinsics_cv=camera_intrinsics_cv,
            world_to_camera_cv=world_to_camera_cv,
            view_valid=view_valid,
            camera_image_size=camera_image_size,
            strict=False,
        )
        if fusion_context is not None:
            fusion_context["cond_len"] = int(video_pre["cond_len"])
        video_kv_cache = self.mot.prefill_flux2_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            attention_mask=prefix_attention_mask,
            video_context=(
                None
                if fusion_context is None
                else {"cross_view_fusion": fusion_context}
            ),
        )
        target_output = None
        target_kv_cache = None
        if self.target_module_enabled:
            target_output = self._build_target_output(
                image_features=video_kv_cache["final_video"]["img"],
                source_image=input_image,
                text_hidden_states=text_hidden,
                text_attention_mask=text_mask,
                camera_intrinsics_cv=camera_intrinsics_cv,
                world_to_camera_cv=world_to_camera_cv,
                view_valid=view_valid,
                camera_image_size=camera_image_size,
                initial_target_mask=initial_target_mask,
                agent_position_world=agent_position_world,
                agent_position_valid=agent_position_valid,
                previous_target_state=previous_target_state,
                apply_training_dropout=False,
            )
            target_output = self._apply_joint_target3d_inference(
                target_output=target_output,
                text_hidden_states=text_hidden,
                text_attention_mask=text_mask,
            )
            if not self._target_action_conditioner_enabled():
                target_kv_cache = self._build_target_kv_cache(target_output)
        full_attention_mask = self._build_mot_attention_mask_flux2(
            batch_size=batch_size,
            txt_len=int(video_pre["txt_len"]),
            target_len=0,
            cond_len=int(video_pre["cond_len"]),
            action_len=int(latents_action.shape[1]),
            device=latents_action.device,
            text_attention_mask=video_pre["text_mask"],
        )
        prefix_len = int(video_pre["txt_len"]) + int(video_pre["cond_len"])
        self._configure_action_attention_capture(
            condition_slice=(int(video_pre["txt_len"]), int(video_pre["txt_len"]) + int(video_pre["cond_len"])),
            condition_grid=(int(input_image.shape[-2]) // 16, int(input_image.shape[-1]) // 16),
            prefix_len=prefix_len,
            action_len=int(latents_action.shape[1]),
            metadata={
                "stack": str(self.stack),
                "source": "flux2_infer_action",
                "condition": "ref_image_tokens",
                "txt_len": int(video_pre["txt_len"]),
                "cond_len": int(video_pre["cond_len"]),
                "input_size": [int(input_image.shape[-2]), int(input_image.shape[-1])],
            },
        )
        for action_step_idx, (step_t_action, step_delta_action) in enumerate(zip(infer_timesteps_action, infer_deltas_action)):
            self._start_action_attention_capture_step(action_step_idx)
            timestep_action = step_t_action.expand(batch_size).to(dtype=latents_action.dtype, device=self.device)
            action_pre = self.action_expert.pre_dit(
                action_tokens=latents_action,
                timestep=self._scheduler_timestep_to_unit(timestep_action, self.infer_action_scheduler),
            )
            action_tokens = self.mot.forward_action_with_video_cache(
                action_tokens=action_pre["tokens"],
                action_freqs=None,
                action_t_mod=action_pre["t_mod"],
                action_context_payload={"ids": action_pre["ids"]},
                video_kv_cache=video_kv_cache,
                attention_mask=full_attention_mask,
                video_seq_len=prefix_len,
                target_kv_cache=target_kv_cache,
            )
            pred_action = self.action_expert.post_dit(action_tokens, action_pre)
            if self._target_action_conditioner_enabled():
                residual_output = self._apply_target_action_residual(
                    base_action_hidden=action_tokens,
                    base_action=pred_action,
                    target_output=target_output,
                    timestep=self._scheduler_timestep_to_unit(
                        timestep_action, self.infer_action_scheduler
                    ),
                    action_pre_state=action_pre,
                )
                pred_action = residual_output.action
            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)

        self._attach_target_injection_diagnostics(target_output, target_kv_cache)

        output = {
            "action": latents_action[0].detach().to(
                device="cpu", dtype=torch.float32
            )
        }
        if return_target_state:
            output["target_state"] = target_output
        return output

    def _debug_flux2_prefix_finite(
        self,
        boundary: str,
        tensors: dict[str, torch.Tensor],
        *,
        module: Optional[nn.Module] = None,
    ) -> None:
        """Fail at the first non-finite source-prefix boundary."""

        if os.environ.get(
            "IMAGEWAM_DEBUG_FLUX2_PREFIX_FINITE", ""
        ).strip().lower() not in {"1", "true", "yes", "on"}:
            return
        failures = []
        for name, value in tensors.items():
            if not torch.is_tensor(value) or not value.is_floating_point():
                continue
            detached = value.detach().float()
            finite = torch.isfinite(detached)
            if bool(finite.all().item()):
                continue
            failures.append(
                f"{name}:nonfinite={int((~finite).sum().item())}/"
                f"{value.numel()},nan={int(torch.isnan(detached).sum().item())},"
                f"posinf={int(torch.isposinf(detached).sum().item())},"
                f"neginf={int(torch.isneginf(detached).sum().item())},"
                f"shape={tuple(value.shape)}"
            )
        if not failures:
            return

        parameter_failures = []
        if module is not None:
            for name, parameter in module.named_parameters():
                if not parameter.is_floating_point():
                    continue
                finite = torch.isfinite(parameter.detach().float())
                if bool(finite.all().item()):
                    continue
                parameter_failures.append(
                    f"{name}:nonfinite={int((~finite).sum().item())}/"
                    f"{parameter.numel()}"
                )
                if len(parameter_failures) >= 16:
                    break
        raise FloatingPointError(
            "Non-finite FLUX.2 source prefix at "
            f"training_step={self._training_step} boundary={boundary}: "
            + "; ".join(failures)
            + f"; block_parameter_failures={parameter_failures}"
        )

    def _forward_flux2_video_only(
        self,
        video_pre: dict[str, Any],
        attention_mask: dict[str, torch.Tensor],
        video_context: Optional[dict[str, Any]] = None,
    ) -> dict[str, torch.Tensor]:
        video_state = video_pre["tokens"]
        if not isinstance(video_state, dict):
            raise ValueError("FLUX.2 video tokens must be a dict with `txt` and `img` tensors.")

        txt = video_state["txt"]
        img = video_state["img"]
        video_freqs = video_pre["freqs"]
        txt_pe = video_freqs["txt"]
        img_pe = video_freqs["img"]
        video_t_mod = video_pre["t_mod"]
        video_expert = self.video_expert
        video_context = video_context or {}
        cross_view_fusion = video_context.get("cross_view_fusion")
        self.mot._validate_flux2_cross_view_fusion(
            cross_view_fusion,
            double_layers=int(getattr(video_expert, "double_layers")),
            single_layers=int(getattr(video_expert, "single_layers")),
        )
        self._debug_flux2_prefix_finite(
            "video_only_entry",
            {
                "txt": txt,
                "img": img,
                "txt_pe": txt_pe,
                "img_pe": img_pe,
            },
        )

        def _flatten_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.transpose(1, 2).reshape(tensor.shape[0], tensor.shape[2], tensor.shape[1] * tensor.shape[3])

        from flux2.model import apply_rope

        for layer_idx in range(int(getattr(video_expert, "double_layers"))):
            block = video_expert.double_blocks[layer_idx]
            q, k, v, pe_full, num_txt_tokens, mods = block._prepare_qkv(
                img,
                txt,
                img_pe,
                txt_pe,
                video_t_mod["double_img"],
                video_t_mod["double_txt"],
            )
            double_qkv = {"q": q, "k": k, "v": v, "pe": pe_full}
            if isinstance(mods, (tuple, list)):
                double_qkv.update(
                    {
                        f"mod_{index}": value
                        for index, value in enumerate(mods)
                        if torch.is_tensor(value)
                    }
                )
            self._debug_flux2_prefix_finite(
                f"double_{layer_idx}_qkv",
                double_qkv,
                module=block,
            )
            q, k = apply_rope(q, k, pe_full)
            self._debug_flux2_prefix_finite(
                f"double_{layer_idx}_rope",
                {"q": q, "k": k, "v": v},
                module=block,
            )
            mixed = self.mot._mixed_attention(
                _flatten_heads(q),
                _flatten_heads(k),
                _flatten_heads(v),
                attention_mask["double_joint"],
            )
            self._debug_flux2_prefix_finite(
                f"double_{layer_idx}_attention",
                {"mixed": mixed},
                module=block,
            )
            txt_attn, img_attn = torch.split(mixed, [num_txt_tokens, img.shape[1]], dim=1)
            img, txt = block._apply_residuals(img, txt, img_attn, txt_attn, mods)
            img, _ = self.mot._apply_flux2_cross_view_fusion(
                img,
                cross_view_fusion,
                block_type="double",
                layer_idx=layer_idx,
            )
            self._debug_flux2_prefix_finite(
                f"double_{layer_idx}_residual",
                {"txt": txt, "img": img},
                module=block,
            )

        video_stream = torch.cat([txt, img], dim=1)
        stream_pe = torch.cat([txt_pe, img_pe], dim=2)
        for layer_idx in range(int(getattr(video_expert, "single_layers"))):
            block = video_expert.single_blocks[layer_idx]
            q, k, v, mlp, gate = block._qkv(video_stream, video_t_mod["single"])
            self._debug_flux2_prefix_finite(
                f"single_{layer_idx}_qkv",
                {"q": q, "k": k, "v": v, "mlp": mlp, "gate": gate},
                module=block,
            )
            q, k = apply_rope(q, k, stream_pe)
            self._debug_flux2_prefix_finite(
                f"single_{layer_idx}_rope",
                {"q": q, "k": k, "v": v},
                module=block,
            )
            mixed = self.mot._mixed_attention(
                _flatten_heads(q),
                _flatten_heads(k),
                _flatten_heads(v),
                attention_mask["single"],
            )
            self._debug_flux2_prefix_finite(
                f"single_{layer_idx}_attention",
                {"mixed": mixed},
                module=block,
            )
            video_stream = block._out(video_stream, mixed, mlp, gate)
            txt_len = int(txt.shape[1])
            image_stream, fusion_metrics = (
                self.mot._apply_flux2_cross_view_fusion(
                    video_stream[:, txt_len:],
                    cross_view_fusion,
                    block_type="single",
                    layer_idx=layer_idx,
                )
            )
            if fusion_metrics is not None:
                video_stream = torch.cat(
                    (video_stream[:, :txt_len], image_stream), dim=1
                )
            self._debug_flux2_prefix_finite(
                f"single_{layer_idx}_residual",
                {"video_stream": video_stream},
                module=block,
            )

        txt_len = int(txt.shape[1])
        txt, img = video_stream[:, :txt_len], video_stream[:, txt_len:]
        return {"txt": txt, "img": img}

    @torch.no_grad()
    def infer_video_flux2(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_condition: Optional[torch.Tensor] = None,
        input_mask: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        camera_intrinsics_cv: Optional[torch.Tensor] = None,
        world_to_camera_cv: Optional[torch.Tensor] = None,
        view_valid: Optional[torch.Tensor] = None,
        camera_image_size: Optional[torch.Tensor] = None,
        initial_target_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        from .flux2_video_expert import Flux2VideoExpert

        self.eval()
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(f"`input_image` must be [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}")
        _, _, height, width = input_image.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(f"FLUX.2 image spatial dims must be multiples of 16, got HxW=({height},{width})")

        text_hidden, text_mask = self._prepare_flux2_infer_text(prompt, context, context_mask)
        if self.proprio_encoder is not None or proprio is not None:
            text_hidden, text_mask = self._append_proprio_to_context_if_enabled(
                context=text_hidden,
                context_mask=text_mask,
                proprio=proprio,
                source="FLUX.2 video inference",
            )
        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        ref_tokens, ref_img_ids = self._encode_flux2_joint_tokens(
            input_image,
            input_mask,
            time_value=10.0,
        )
        batch_size = int(ref_tokens.shape[0])
        clean_action_pre = None
        empty_action_pre = None
        if self.action_conditioned_edit_enabled:
            if action_condition is None:
                raise ValueError(
                    "Action-conditioned edit inference requires an action "
                    "condition. Use the predicted policy action or provide a "
                    "candidate action explicitly."
                )
            if action_condition.ndim == 2:
                action_condition = action_condition.unsqueeze(0)
            if action_condition.ndim != 3:
                raise ValueError(
                    "`action_condition` must be [B,H,A] or [H,A], got "
                    f"{tuple(action_condition.shape)}."
                )
            if int(action_condition.shape[0]) != batch_size:
                raise ValueError(
                    "Action condition and image must share batch size."
                )
            if int(action_condition.shape[-1]) != int(
                self.action_expert.action_dim
            ):
                raise ValueError(
                    "Action-condition width does not match the action expert: "
                    f"{action_condition.shape[-1]} != "
                    f"{self.action_expert.action_dim}."
                )
            action_condition = action_condition.to(
                device=self.device,
                dtype=self.torch_dtype,
                non_blocking=True,
            )
            clean_timestep = torch.zeros(
                batch_size,
                device=self.device,
                dtype=self.torch_dtype,
            )
            clean_action_pre = self.action_expert.pre_dit(
                action_tokens=action_condition,
                timestep=clean_timestep,
            )
            empty_action_pre = self.action_expert.pre_dit(
                action_tokens=action_condition[:, :0],
                timestep=clean_timestep,
            )
        fusion_context = self._build_cross_view_fusion_context(
            source_image=input_image,
            target_masks=initial_target_mask,
            target_mask_valid=view_valid,
            target_mask_confidence=None,
            camera_intrinsics_cv=camera_intrinsics_cv,
            world_to_camera_cv=world_to_camera_cv,
            view_valid=view_valid,
            camera_image_size=camera_image_size,
            strict=False,
        )
        latent_h = int(height) // 16
        latent_w = int(width) // 16

        latents_video = self._sample_flux2_inference_noise(
            ref_tokens,
            seed=seed,
            rand_device=rand_device,
        )
        target_img_ids = Flux2VideoExpert.build_img_ids(
            batch_size=batch_size,
            token_height=latent_h,
            token_width=latent_w,
            time_value=0.0,
            device=self.device,
            dtype=self.torch_dtype,
        )

        infer_timesteps, infer_deltas = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )
        for step_t, step_delta in zip(infer_timesteps, infer_deltas):
            timestep_video = step_t.expand(batch_size).to(dtype=latents_video.dtype, device=self.device)
            video_pre = self.video_expert.pre_dit(
                x=latents_video,
                timestep=self._scheduler_timestep_to_unit(timestep_video, self.infer_video_scheduler),
                context=text_hidden,
                context_mask=text_mask,
                ref_image_hidden_states=ref_tokens,
                target_img_ids=target_img_ids,
                ref_img_ids=ref_img_ids,
            )
            attention_mask = self._build_mot_attention_mask_flux2(
                batch_size=batch_size,
                txt_len=int(video_pre["txt_len"]),
                target_len=int(video_pre["target_len"]),
                cond_len=int(video_pre["cond_len"]),
                action_len=0,
                device=latents_video.device,
                text_attention_mask=video_pre["text_mask"],
                clean_action_len=(
                    0
                    if clean_action_pre is None
                    else int(clean_action_pre["tokens"].shape[1])
                ),
            )
            video_context = None
            if fusion_context is not None:
                fusion_context["cond_len"] = int(video_pre["cond_len"])
                video_context = {"cross_view_fusion": fusion_context}
            if clean_action_pre is None:
                tokens_out = self._forward_flux2_video_only(
                    video_pre,
                    attention_mask,
                    video_context=video_context,
                )
            else:
                conditioned_out = self.mot(
                    embeds_all={
                        "video": video_pre["tokens"],
                        "action": empty_action_pre["tokens"],
                        "clean_action": clean_action_pre["tokens"],
                    },
                    attention_mask=attention_mask,
                    freqs_all={"video": video_pre["freqs"]},
                    context_all={
                        "video": video_context,
                        "action": {"ids": empty_action_pre["ids"]},
                        "clean_action": {
                            "ids": clean_action_pre["ids"]
                        },
                    },
                    t_mod_all={
                        "video": video_pre["t_mod"],
                        "action": empty_action_pre["t_mod"],
                        "clean_action": clean_action_pre["t_mod"],
                    },
                )
                tokens_out = conditioned_out["video"]
            pred_video = self.video_expert.post_dit(tokens_out, video_pre)
            latents_video = self.infer_video_scheduler.step(pred_video, step_delta, latents_video)

        if self.mask_enabled:
            rgb_channels = int(self.video_expert.rgb_latent_channels)
            rgb_tokens, mask_tokens = latents_video.split(rgb_channels, dim=-1)
            image = self._decode_flux2_image_tokens(rgb_tokens, height=height, width=width)
            mask_image = self._decode_flux2_image_tokens(mask_tokens, height=height, width=width)
            return {
                "image": image[0].detach().cpu(),
                "mask_image": mask_image[0].detach().cpu(),
            }
        image = self._decode_flux2_image_tokens(latents_video, height=height, width=width)
        return {"image": image[0].detach().cpu()}

    @torch.no_grad()
    def infer_action_omnigen2(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        profile_infer_timing: bool = False,
    ) -> dict[str, Any]:
        self.eval()
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(f"`input_image` must be [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}")
        _, _, height, width = input_image.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(f"`input_image` spatial dims must be multiples of 16, got HxW=({height},{width})")

        profile_segments: list[tuple[str, float]] = []
        profile_enabled = bool(profile_infer_timing)
        profile_last = 0.0

        def _sync_profile_device() -> None:
            if not profile_enabled:
                return
            device = torch.device(self.device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        def _mark_profile(name: str) -> None:
            nonlocal profile_last
            if not profile_enabled:
                return
            _sync_profile_device()
            now = time.perf_counter()
            profile_segments.append((name, now - profile_last))
            profile_last = now

        if profile_enabled:
            _sync_profile_device()
            profile_last = time.perf_counter()

        text_hidden, text_mask = self._prepare_omnigen2_infer_text(prompt, context, context_mask)
        _mark_profile("prepare_text_s")
        if self.proprio_encoder is not None or proprio is not None:
            text_hidden, text_mask = self._append_proprio_to_context_if_enabled(
                context=text_hidden,
                context_mask=text_mask,
                proprio=proprio,
                source="OmniGen2 action inference",
            )
        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        ref_latent = self._encode_omnigen2_image_latents(input_image)
        _mark_profile("encode_image_latents_s")
        batch_size = int(ref_latent.shape[0])

        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_action = torch.randn(
            (batch_size, action_horizon, self.action_expert.action_dim),
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        _mark_profile("sample_latents_s")

        timestep_video = torch.zeros((batch_size,), dtype=ref_latent.dtype, device=self.device)
        _mark_profile("prepare_video_timestep_s")
        video_pre = self.video_expert.pre_dit(
            x=None,
            timestep=timestep_video,
            context=text_hidden,
            context_mask=text_mask,
            ref_image_hidden_states=ref_latent,
        )
        _mark_profile("video_pre_dit_s")
        video_seq_len = int(video_pre["tokens"].shape[1])
        text_len = int(video_pre["encoder_seq_lengths"][0])
        ref_len = int(sum(video_pre["l_effective_ref_img_len"][0]))
        self._configure_action_attention_capture(
            condition_slice=(text_len, text_len + ref_len),
            condition_grid=(int(input_image.shape[-2]) // 16, int(input_image.shape[-1]) // 16),
            prefix_len=video_seq_len,
            action_len=int(latents_action.shape[1]),
            metadata={
                "stack": str(self.stack),
                "source": "omnigen2_infer_action",
                "condition": "ref_image_latents",
                "text_len": text_len,
                "ref_len": ref_len,
                "input_size": [int(input_image.shape[-2]), int(input_image.shape[-1])],
            },
        )
        attention_mask = self._build_mot_attention_mask_omnigen2(
            encoder_seq_lengths=video_pre["encoder_seq_lengths"],
            seq_lengths=video_pre["seq_lengths"],
            max_video_seq_len=video_seq_len,
            action_seq_len=latents_action.shape[1],
            l_effective_ref_img_len=video_pre["l_effective_ref_img_len"],
            device=video_pre["tokens"].device,
        )
        _mark_profile("build_attention_mask_s")
        video_kv_cache = self.mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload=None,
            video_attention_mask=attention_mask[:, :video_seq_len, :video_seq_len],
        )
        _mark_profile("prefill_video_cache_s")

        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        _mark_profile("build_action_schedule_s")
        action_predict_times: list[float] = []
        action_loop_start = 0.0
        timing_payload = None
        if profile_enabled:
            _sync_profile_device()
            action_loop_start = time.perf_counter()
        for action_step_idx, (step_t_action, step_delta_action) in enumerate(zip(infer_timesteps_action, infer_deltas_action)):
            self._start_action_attention_capture_step(action_step_idx)
            timestep_action = step_t_action.expand(batch_size).to(dtype=latents_action.dtype, device=self.device)
            if profile_enabled:
                _sync_profile_device()
                action_predict_start = time.perf_counter()
            pred_action = self._predict_action_noise_with_cache(
                latents_action=latents_action,
                timestep_action=timestep_action,
                context=text_hidden,
                context_mask=text_mask,
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
            )
            if profile_enabled:
                _sync_profile_device()
                action_predict_times.append(time.perf_counter() - action_predict_start)
            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)
        if profile_enabled:
            _sync_profile_device()
            action_denoise_loop_s = time.perf_counter() - action_loop_start
            profile_segments.append(("action_denoise_loop_s", action_denoise_loop_s))
            action_predict_total_s = sum(action_predict_times)
            action_predict_count = len(action_predict_times)
            action_predict_avg_s = action_predict_total_s / action_predict_count if action_predict_count > 0 else 0.0
            action_predict_min_s = min(action_predict_times) if action_predict_times else 0.0
            action_predict_max_s = max(action_predict_times) if action_predict_times else 0.0
            total_profiled_s = sum(value for _, value in profile_segments)
            timing_payload = {
                "segments": {name: float(value) for name, value in profile_segments},
                "action_horizon": int(action_horizon),
                "num_inference_steps": int(action_predict_count),
                "action_predict_total_s": float(action_predict_total_s),
                "action_predict_avg_s": float(action_predict_avg_s),
                "action_predict_min_s": float(action_predict_min_s),
                "action_predict_max_s": float(action_predict_max_s),
                "total_profiled_s": float(total_profiled_s),
            }

        result = {"action": latents_action[0].detach().to(device="cpu", dtype=torch.float32)}
        if timing_payload is not None:
            result["timing"] = timing_payload
        return result

    @torch.no_grad()
    def infer_action_ovis_u1(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
    ) -> dict[str, Any]:
        self.eval()
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(f"`input_image` must be [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}")
        _, _, height, width = input_image.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(f"`input_image` spatial dims must be multiples of 16, got HxW=({height},{width})")

        text_hidden, text_mask = self._prepare_ovis_u1_infer_text(prompt, input_image, context, context_mask)
        if self.proprio_encoder is not None or proprio is not None:
            text_hidden, text_mask = self._append_proprio_to_context_if_enabled(
                context=text_hidden,
                context_mask=text_mask,
                proprio=proprio,
                source="Ovis-U1 action inference",
            )
        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        ref_tokens, ref_img_ids = self._encode_ovis_u1_image_tokens(input_image, time_value=1.0)
        batch_size = int(ref_tokens.shape[0])
        empty_target = torch.empty(
            batch_size,
            0,
            int(self.video_expert.transformer.in_channels),
            device=self.device,
            dtype=self.torch_dtype,
        )
        empty_target_ids = torch.empty(batch_size, 0, 3, device=self.device, dtype=self.torch_dtype)
        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_action = torch.randn(
            (batch_size, action_horizon, self.action_expert.action_dim),
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        timestep_video = torch.zeros((batch_size,), dtype=self.torch_dtype, device=self.device)
        video_pre = self.video_expert.pre_dit(
            x=empty_target,
            timestep=timestep_video,
            context=text_hidden,
            context_mask=text_mask,
            ref_image_hidden_states=ref_tokens,
            target_img_ids=empty_target_ids,
            ref_img_ids=ref_img_ids,
        )
        prefix_attention_mask = self._build_mot_attention_mask_ovis_u1(
            batch_size=batch_size,
            txt_len=int(video_pre["txt_len"]),
            target_len=int(video_pre["target_len"]),
            cond_len=int(video_pre["cond_len"]),
            action_len=0,
            device=self.device,
            text_attention_mask=video_pre["text_mask"],
        )
        video_kv_cache = self.mot.prefill_yak_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            attention_mask=prefix_attention_mask,
        )
        full_attention_mask = self._build_mot_attention_mask_ovis_u1(
            batch_size=batch_size,
            txt_len=int(video_pre["txt_len"]),
            target_len=int(video_pre["target_len"]),
            cond_len=int(video_pre["cond_len"]),
            action_len=int(latents_action.shape[1]),
            device=self.device,
            text_attention_mask=video_pre["text_mask"],
        )
        prefix_len = int(video_pre["txt_len"]) + int(video_pre["cond_len"])
        cond_len = int(video_pre["cond_len"])
        action_len = int(latents_action.shape[1])
        action_attention_mask = {
            "joint_double": full_attention_mask["joint_double"][:, prefix_len : prefix_len + action_len, : prefix_len + action_len],
            "image_double": full_attention_mask["image_double"][:, cond_len : cond_len + action_len, : cond_len + action_len],
            "single": full_attention_mask["single"][:, prefix_len : prefix_len + action_len, : prefix_len + action_len],
        }
        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for step_t_action, step_delta_action in zip(infer_timesteps_action, infer_deltas_action):
            timestep_action = step_t_action.expand(batch_size).to(dtype=latents_action.dtype, device=self.device)
            action_pre = self.action_expert.pre_dit(
                action_tokens=latents_action,
                timestep=self._scheduler_timestep_to_unit(timestep_action, self.infer_action_scheduler),
            )
            action_tokens = self.mot.forward_action_with_video_cache(
                action_tokens=action_pre["tokens"],
                action_freqs=None,
                action_t_mod=action_pre["t_mod"],
                action_context_payload={"ids": action_pre["ids"]},
                video_kv_cache=video_kv_cache,
                attention_mask=action_attention_mask,
                video_seq_len=prefix_len,
            )
            pred_action = self.action_expert.post_dit(action_tokens, action_pre)
            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)

        return {"action": latents_action[0].detach().to(device="cpu", dtype=torch.float32)}

    @torch.no_grad()
    def infer_video_ovis_u1(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
    ) -> dict[str, Any]:
        from .ovis_u1_video_expert import OvisU1VideoExpert

        self.eval()
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(f"`input_image` must be [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}")
        _, _, height, width = input_image.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(f"`input_image` spatial dims must be multiples of 16, got HxW=({height},{width})")
        text_hidden, text_mask = self._prepare_ovis_u1_infer_text(prompt, input_image, context, context_mask)
        if self.proprio_encoder is not None or proprio is not None:
            text_hidden, text_mask = self._append_proprio_to_context_if_enabled(
                context=text_hidden,
                context_mask=text_mask,
                proprio=proprio,
                source="Ovis-U1 video inference",
            )
        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        ref_tokens, ref_img_ids = self._encode_ovis_u1_image_tokens(input_image, time_value=1.0)
        batch_size = int(ref_tokens.shape[0])
        latent_h = 2 * ((int(height) + 15) // 16)
        latent_w = 2 * ((int(width) + 15) // 16)
        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_video = torch.randn(
            (batch_size, (latent_h // 2) * (latent_w // 2), int(self.video_expert.transformer.in_channels)),
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        target_img_ids = OvisU1VideoExpert.build_img_ids(
            batch_size=batch_size,
            token_height=latent_h // 2,
            token_width=latent_w // 2,
            time_value=0.0,
            device=self.device,
            dtype=self.torch_dtype,
        )
        infer_timesteps, infer_deltas = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )
        for step_t, step_delta in zip(infer_timesteps, infer_deltas):
            timestep_video = step_t.expand(batch_size).to(dtype=latents_video.dtype, device=self.device)
            video_pre = self.video_expert.pre_dit(
                x=latents_video,
                timestep=self._scheduler_timestep_to_unit(timestep_video, self.infer_video_scheduler),
                context=text_hidden,
                context_mask=text_mask,
                ref_image_hidden_states=ref_tokens,
                target_img_ids=target_img_ids,
                ref_img_ids=ref_img_ids,
            )
            pred_video = self.video_expert.native_forward_from_pre_state(video_pre)
            latents_video = self.infer_video_scheduler.step(pred_video, step_delta, latents_video)

        image = self._decode_ovis_u1_image_tokens(latents_video, height=height, width=width)
        return {"image": image[0].detach().cpu()}

    @torch.no_grad()
    def infer_video_omnigen2(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
    ) -> dict[str, Any]:
        self.eval()
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(f"`input_image` must be [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}")

        text_hidden, text_mask = self._prepare_omnigen2_infer_text(prompt, context, context_mask)
        if self.proprio_encoder is not None or proprio is not None:
            text_hidden, text_mask = self._append_proprio_to_context_if_enabled(
                context=text_hidden,
                context_mask=text_mask,
                proprio=proprio,
                source="OmniGen2 video inference",
            )
        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        ref_latent = self._encode_omnigen2_image_latents(input_image)
        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_video = torch.randn(
            ref_latent.shape,
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        video_only_mot = MoT({"video": self.video_expert}, mot_checkpoint_mixed_attn=False).to(self.device)
        infer_timesteps, infer_deltas = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )
        for step_t, step_delta in zip(infer_timesteps, infer_deltas):
            timestep_video = step_t.expand(ref_latent.shape[0]).to(dtype=latents_video.dtype, device=self.device)
            video_pre = self.video_expert.pre_dit(
                x=latents_video,
                timestep=timestep_video,
                context=text_hidden,
                context_mask=text_mask,
                ref_image_hidden_states=ref_latent,
            )
            attention_mask = self._build_mot_attention_mask_omnigen2(
                encoder_seq_lengths=video_pre["encoder_seq_lengths"],
                seq_lengths=video_pre["seq_lengths"],
                max_video_seq_len=video_pre["tokens"].shape[1],
                action_seq_len=0,
                l_effective_ref_img_len=video_pre["l_effective_ref_img_len"],
                device=video_pre["tokens"].device,
            )
            tokens_out = video_only_mot(
                embeds_all={"video": video_pre["tokens"]},
                attention_mask=attention_mask,
                freqs_all={"video": video_pre["freqs"]},
                context_all={"video": None},
                t_mod_all={"video": video_pre["t_mod"]},
            )
            pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
            latents_video = self.infer_video_scheduler.step(pred_video, step_delta, latents_video)

        image = self._decode_omnigen2_image_latents(latents_video)
        return {"image": image[0].detach().cpu()}

    @torch.no_grad()
    def infer(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_frames: int,
        input_mask: Optional[torch.Tensor] = None,
        action: Optional[torch.Tensor] = None,
        action_horizon: Optional[int] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 5.0,
        action_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        camera_intrinsics_cv: Optional[torch.Tensor] = None,
        world_to_camera_cv: Optional[torch.Tensor] = None,
        view_valid: Optional[torch.Tensor] = None,
        camera_image_size: Optional[torch.Tensor] = None,
        initial_target_mask: Optional[torch.Tensor] = None,
        agent_position_world: Optional[torch.Tensor] = None,
        agent_position_valid: Optional[torch.Tensor] = None,
        previous_target_state: Any = None,
        return_target_state: bool = False,
    ):
        if self.stack == "ovis_u1":
            if action_horizon is None:
                raise ValueError("`action_horizon` is required for Ovis-U1 action inference.")
            action_out = self.infer_action_ovis_u1(
                prompt=prompt,
                input_image=input_image,
                action_horizon=action_horizon,
                proprio=proprio,
                context=context,
                context_mask=context_mask,
                num_inference_steps=num_inference_steps,
                sigma_shift=sigma_shift,
                seed=seed,
                rand_device=rand_device,
            )
            video_out = self.infer_video_ovis_u1(
                prompt=prompt,
                input_image=input_image,
                proprio=proprio,
                context=context,
                context_mask=context_mask,
                num_inference_steps=num_inference_steps,
                sigma_shift=sigma_shift,
                seed=seed,
                rand_device=rand_device,
            )
            image = video_out["image"].detach().float().clamp(-1, 1)
            image = ((image + 1.0) * 127.5).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
            return {
                "action": action_out["action"],
                "video": [Image.fromarray(image)],
            }
        if self.stack == "omnigen2":
            if action_horizon is None:
                raise ValueError("`action_horizon` is required for OmniGen2 action inference.")
            action_out = self.infer_action_omnigen2(
                prompt=prompt,
                input_image=input_image,
                action_horizon=action_horizon,
                proprio=proprio,
                context=context,
                context_mask=context_mask,
                num_inference_steps=num_inference_steps,
                sigma_shift=sigma_shift,
                seed=seed,
                rand_device=rand_device,
            )
            video_out = self.infer_video_omnigen2(
                prompt=prompt,
                input_image=input_image,
                proprio=proprio,
                context=context,
                context_mask=context_mask,
                num_inference_steps=num_inference_steps,
                sigma_shift=sigma_shift,
                seed=seed,
                rand_device=rand_device,
            )
            image = video_out["image"].detach().float().clamp(-1, 1)
            image = ((image + 1.0) * 127.5).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
            return {
                "action": action_out["action"],
                "video": [Image.fromarray(image)],
            }
        if self.stack == "dim":
            if action_horizon is None:
                raise ValueError("`action_horizon` is required for DIM action inference.")
            return self.infer_dim_separate(
                prompt=prompt,
                input_image=input_image,
                action_horizon=action_horizon,
                proprio=proprio,
                context=context,
                context_mask=context_mask,
                num_inference_steps=num_inference_steps,
                sigma_shift=sigma_shift,
                seed=seed,
                rand_device=rand_device,
            )
        if self.stack == "flux2":
            if action_horizon is None:
                raise ValueError("`action_horizon` is required for FLUX.2 action inference.")
            action_out = self.infer_action_flux2(
                prompt=prompt,
                input_image=input_image,
                input_mask=input_mask,
                action_horizon=action_horizon,
                proprio=proprio,
                context=context,
                context_mask=context_mask,
                num_inference_steps=num_inference_steps,
                sigma_shift=sigma_shift,
                seed=seed,
                rand_device=rand_device,
                camera_intrinsics_cv=camera_intrinsics_cv,
                world_to_camera_cv=world_to_camera_cv,
                view_valid=view_valid,
                camera_image_size=camera_image_size,
                initial_target_mask=initial_target_mask,
                agent_position_world=agent_position_world,
                agent_position_valid=agent_position_valid,
                previous_target_state=previous_target_state,
                return_target_state=return_target_state,
            )
            video_out = self.infer_video_flux2(
                prompt=prompt,
                input_image=input_image,
                action_condition=(
                    action
                    if action is not None
                    else action_out["action"]
                ),
                input_mask=input_mask,
                proprio=proprio,
                context=context,
                context_mask=context_mask,
                num_inference_steps=num_inference_steps,
                sigma_shift=sigma_shift,
                seed=seed,
                rand_device=rand_device,
                camera_intrinsics_cv=camera_intrinsics_cv,
                world_to_camera_cv=world_to_camera_cv,
                view_valid=view_valid,
                camera_image_size=camera_image_size,
                initial_target_mask=initial_target_mask,
            )
            image = video_out["image"].detach().float().clamp(-1, 1)
            image = ((image + 1.0) * 127.5).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
            output = {"action": action_out["action"], "video": [Image.fromarray(image)]}
            if "target_state" in action_out:
                output["target_state"] = action_out["target_state"]
            if "mask_image" in video_out:
                mask_image = video_out["mask_image"].detach().float().clamp(-1, 1)
                mask_image = ((mask_image + 1.0) * 127.5).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
                output["mask_video"] = [Image.fromarray(mask_image)]
            return output

        return self.infer_joint(
            prompt=prompt,
            input_image=input_image,
            num_video_frames=num_frames,
            action_horizon=action_horizon,
            action=action,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            negative_prompt=negative_prompt,
            text_cfg_scale=text_cfg_scale,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            tiled=tiled,
        )

    def save_checkpoint(self, path, optimizer=None, step=None):
        if bool(getattr(self, "save_lora_merged", False)):
            from .lora import lora_merged_state_dict

            mot_state = lora_merged_state_dict(self.mot)
            checkpoint_format = "lora_merged"
        elif bool(getattr(self, "save_trainable_only", False)):
            trainable_names = {name for name, param in self.mot.named_parameters() if param.requires_grad}
            mot_state = {
                key: value
                for key, value in self.mot.state_dict().items()
                if key in trainable_names
            }
            checkpoint_format = "trainable_only"
        else:
            mot_state = self.mot.state_dict()
            checkpoint_format = "full"
        payload = {
            "mot": mot_state,
            "step": step,
            "torch_dtype": str(self.torch_dtype),
            "mask_config": {
                "enabled": bool(self.mask_enabled),
                "dropout_prob": float(self.mask_dropout_prob),
                "loss_lambda_mask": float(self.loss_lambda_mask),
            },
            "target_module_config": dict(self.target_module_config),
            "geometry_alignment_config": dict(
                self.geometry_alignment_config
            ),
            "cross_view_fusion_config": dict(
                self.cross_view_fusion_config
            ),
            "geometric_effect_config": dict(
                self.geometric_effect_config
            ),
            "full_state_alignment_config": dict(
                self.full_state_alignment_config
            ),
            "action_conditioned_edit_config": dict(
                self.action_conditioned_edit_config
            ),
        }
        if checkpoint_format != "full":
            payload["checkpoint_format"] = checkpoint_format
            payload["save_trainable_only"] = bool(getattr(self, "save_trainable_only", False))
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if self.target_geometry_module is not None:
            payload["target_geometry_module"] = self.target_geometry_module.state_dict()
        if self.target_kv_adapter is not None:
            payload["target_kv_adapter"] = self.target_kv_adapter.state_dict()
        if self.joint_target3d_stream is not None:
            payload["joint_target3d_stream"] = (
                self.joint_target3d_stream.state_dict()
            )
        if self.target_action_residual_expert is not None:
            payload["target_action_residual_expert"] = (
                self.target_action_residual_expert.state_dict()
            )
        if self.target_action_xyz_adapter is not None:
            payload["target_action_xyz_adapter"] = (
                self.target_action_xyz_adapter.state_dict()
            )
        if self.geometry_alignment_module is not None:
            payload["geometry_alignment_module"] = (
                self.geometry_alignment_module.state_dict()
            )
        if self.cross_view_fusion_module is not None:
            payload["cross_view_fusion_module"] = (
                self.cross_view_fusion_module.state_dict()
            )
        if self.geometric_effect_module is not None:
            payload["geometric_effect_module"] = (
                self.geometric_effect_module.state_dict()
            )
        if self.full_state_alignment_module is not None:
            payload["full_state_alignment_module"] = (
                self.full_state_alignment_module.state_dict()
            )
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def _validate_target_action_checkpoint_contract(
        self,
        payload: dict[str, Any],
        path: Union[str, os.PathLike],
        *,
        require_residual_contract: bool = False,
    ) -> None:
        """Fail closed when residual weights would be run with new semantics."""

        if (
            "target_action_residual_expert" not in payload
            and "target_action_xyz_adapter" not in payload
            and not require_residual_contract
        ):
            return
        checkpoint_config = payload.get("target_module_config")
        if not isinstance(checkpoint_config, dict):
            raise RuntimeError(
                "Target3D action checkpoint contains residual weights but no "
                f"target_module_config contract: {path}"
            )
        behavior_keys = (
            "target_action_residual_enabled",
            "target_action_interface",
            "target_action_xyz_adapter_enabled",
            "target_action_xyz_use_target_tokens",
            "target_action_xyz_reference_frame",
            "target_action_xyz_adapter_dim",
            "target_action_xyz_num_heads",
            "target_action_xyz_workspace_scale",
            "target_action_xyz_coordinate_clip",
            "target_action_xyz_action_anchor_index",
            "target_action_conditional_minus_null_enabled",
            "target_action_geometry_contrast_enabled",
            "target_action_require_triangulated_reference",
            "target_action_residual_math_version",
            "target_action_residual_hidden_dim",
            "target_action_residual_num_layers",
            "target_action_residual_num_heads",
            "target_action_residual_cap_fraction",
            "target_action_residual_base_rms_floor",
            "num_tokens",
            "token_dim",
            "num_refine_layers",
            "samples_per_view",
            "refinement_input_normalization_enabled",


            "min_update_range",
            "max_update_range",
            "total_trust_radius",
            "runtime_refine_layers",
            "fallback_depth",
            "workspace_anchor_radius",
            "fallback_kv_confidence",
            "trust_boundary_kv_confidence",
            "temporal_reference_mode",
            "temporal_previous_max_weight",
            "temporal_reprojection_temperature",
            "temporal_history_confidence_enabled",
            "temporal_bridge_curriculum_enabled",
            "temporal_curriculum_current_only_fraction",
            "temporal_curriculum_both_valid_fraction",
            "temporal_curriculum_bridge_fraction",
            "temporal_curriculum_history_age",


            "num_agent_anchors",
            "require_agent_position",
            "rebuild_action_tokens",
            "action_geometry_embedding_enabled",
            "joint_stream_runtime_enabled",
            "target_kv_enabled",
            "target_film_enabled",
        )

        def _equal(left, right) -> bool:
            if isinstance(left, bool) or isinstance(right, bool):
                return type(left) is type(right) and left == right
            if isinstance(left, (int, float)) and isinstance(
                right, (int, float)
            ):
                return abs(float(left) - float(right)) <= 1e-12
            return left == right

        mismatches = []
        missing = object()


        legacy_defaults = {
            "target_action_residual_math_version": "legacy_v1",
            "target_action_geometry_contrast_enabled": False,
            "target_action_require_triangulated_reference": False,
            "refinement_input_normalization_enabled": False,
            "min_update_range": 0.005,
            "max_update_range": 0.04,
            "total_trust_radius": 0.03,
            "fallback_depth": 0.7,
            "workspace_anchor_radius": 0.04,
            "fallback_kv_confidence": 0.25,
            "trust_boundary_kv_confidence": 0.5,
            "temporal_reference_mode": "legacy_previous",
            "temporal_previous_max_weight": 0.35,
            "temporal_reprojection_temperature": 0.25,
            "num_agent_anchors": 1,
            "require_agent_position": False,
        }
        for key in behavior_keys:
            checkpoint_value = checkpoint_config.get(key, missing)
            runtime_value = self.target_module_config.get(key, missing)
            if key in legacy_defaults:
                if checkpoint_value is missing:
                    checkpoint_value = legacy_defaults[key]
                if runtime_value is missing:
                    runtime_value = legacy_defaults[key]
            if checkpoint_value is missing and runtime_value is missing:
                continue
            if (
                checkpoint_value is missing
                or runtime_value is missing
                or not _equal(checkpoint_value, runtime_value)
            ):
                mismatches.append(
                    {
                        "key": key,
                        "checkpoint": (
                            "<missing>"
                            if checkpoint_value is missing
                            else checkpoint_value
                        ),
                        "runtime": (
                            "<missing>" if runtime_value is missing else runtime_value
                        ),
                    }
                )
        if mismatches:
            raise RuntimeError(
                "Target3D action checkpoint behavior contract mismatch for "
                f"{path}: {mismatches}. Use the checkpoint's training-time "
                "conditional/cap/token configuration; only explicit runtime "
                "routing modes may change."
            )

    def _strict_target_checkpoint_components(
        self,
        payload: dict[str, Any],
        path: Union[str, os.PathLike],
    ) -> set[str]:
        """Validate the component envelope required by a formal Target3D eval."""

        required: set[str] = set()
        if not self.target_module_enabled:
            return required
        if self.target_geometry_module is None:
            raise RuntimeError(
                "Strict Target3D checkpoint loading was requested, but the "
                "runtime did not construct target_geometry_module."
            )
        required.add("target_geometry_module")
        if self.target_action_residual_expert is not None:
            required.add("target_action_residual_expert")
        if self.target_action_xyz_adapter is not None:
            required.add("target_action_xyz_adapter")

        checkpoint_config = payload.get("target_module_config")
        if not isinstance(checkpoint_config, dict):
            raise RuntimeError(
                "Strict Target3D checkpoint loading requires an embedded "
                f"target_module_config behavior contract: {path}"
            )
        if checkpoint_config.get("enabled") is not True:
            raise RuntimeError(
                "Strict Target3D checkpoint loading requires the embedded "
                f"behavior contract to declare enabled=true: {path}"
            )

        for key in sorted(required):
            state = payload.get(key)
            if state is None:
                raise RuntimeError(
                    "Strict Target3D checkpoint is missing required component "
                    f"{key!r}: {path}"
                )
            if not isinstance(state, Mapping):
                raise RuntimeError(
                    "Strict Target3D checkpoint component must be a state-dict "
                    f"mapping, got {type(state).__name__} for {key!r}: {path}"
                )
            if not state:
                raise RuntimeError(
                    "Strict Target3D checkpoint component is unexpectedly empty: "
                    f"{key!r} in {path}"
                )
        return required

    @staticmethod
    def _load_required_target_state(
        module: nn.Module,
        state: Mapping[str, Any],
        *,
        key: str,
        path: Union[str, os.PathLike],
    ) -> None:
        """Strictly load one required component with an attributable error."""

        try:
            module.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise RuntimeError(
                "Strict Target3D checkpoint failed to load every required key "
                f"for component {key!r} from {path}: {exc}"
            ) from exc

    def load_checkpoint(
        self,
        path,
        optimizer=None,
        *,
        strict_target_components: bool = False,
    ):
        payload = torch.load(path, map_location="cpu")
        if not isinstance(payload, dict):
            raise ValueError(
                f"ImageWAM checkpoint payload must be a dict, got {type(payload)}: {path}"
            )
        logger.info("Loading ImageWAM checkpoint from %s with payload keys=%s step=%s", path, sorted(payload.keys()), payload.get("step"))
        strict_target_components = bool(strict_target_components)
        self._validate_target_action_checkpoint_contract(
            payload,
            path,
            require_residual_contract=(
                strict_target_components
                and self._target_action_conditioner_enabled()
            ),
        )
        required_target_components = (
            self._strict_target_checkpoint_components(payload, path)
            if strict_target_components
            else set()
        )
        checkpoint_load_audit: dict[str, Any] = {
            "source": None,
            "missing_keys": [],
            "unexpected_keys": [],
            "proprio_encoder": "not_configured",
        }
        if "mot" in payload:
            mot_state = payload["mot"]
            if self.stack == "flux2":
                from .lora import merge_lora_state_dict_to_plain, remap_plain_linear_keys_to_lora_base

                mot_state = merge_lora_state_dict_to_plain(mot_state)
                mot_state = remap_plain_linear_keys_to_lora_base(self.mot, mot_state)
                mot_state = self.video_expert.adapt_checkpoint_state_for_mask(
                    mot_state,
                    prefix="mixtures.video.",
                )
            load_result = self.mot.load_state_dict(mot_state, strict=False)
            missing_keys = list(load_result.missing_keys)
            unexpected_keys = list(load_result.unexpected_keys)
            checkpoint_load_audit.update(
                {
                    "source": "mot",
                    "missing_keys": missing_keys,
                    "unexpected_keys": unexpected_keys,
                }
            )
            logger.info(
                "Loaded MoT weights from checkpoint: missing_keys=%d unexpected_keys=%d",
                len(missing_keys),
                len(unexpected_keys),
            )
            if missing_keys:
                logger.warning("First missing MoT keys: %s", missing_keys[:20])
            if unexpected_keys:
                logger.warning("First unexpected MoT keys: %s", unexpected_keys[:20])
        elif "dit" in payload:
            logger.warning("Loading legacy `dit` checkpoint into video expert only.")
            load_result = self.video_expert.load_state_dict(payload["dit"], strict=False)
            checkpoint_load_audit.update(
                {
                    "source": "legacy_dit",
                    "missing_keys": list(load_result.missing_keys),
                    "unexpected_keys": list(load_result.unexpected_keys),
                }
            )
            logger.info(
                "Loaded legacy video expert weights: missing_keys=%d unexpected_keys=%d",
                len(load_result.missing_keys),
                len(load_result.unexpected_keys),
            )
        else:
            raise ValueError(f"Checkpoint missing both `mot` and `dit` keys: {path}")
        if self.proprio_encoder is not None:
            if "proprio_encoder" in payload:
                self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
                checkpoint_load_audit["proprio_encoder"] = "loaded_strict"
                logger.info("Loaded proprio_encoder weights from checkpoint.")
            else:
                checkpoint_load_audit["proprio_encoder"] = "missing"
                logger.warning("Checkpoint has no `proprio_encoder` weights; keeping current `proprio_encoder` params.")
        elif "proprio_encoder" in payload:
            logger.warning("Checkpoint contains `proprio_encoder` weights but current model has `proprio_dim=None`; ignoring.")
        if self.target_geometry_module is not None:
            if "target_geometry_module" in payload:
                if "target_geometry_module" in required_target_components:
                    self._load_required_target_state(
                        self.target_geometry_module,
                        payload["target_geometry_module"],
                        key="target_geometry_module",
                        path=path,
                    )
                    logger.info(
                        "Strictly loaded complete Target3D geometry state from checkpoint."
                    )
                else:
                    allowed_missing_prefixes = tuple(
                        str(value)
                        for value in self.target_module_config.get(
                            "checkpoint_allowed_missing_prefixes", ()
                        )
                    )
                    if allowed_missing_prefixes:
                        target_load = self.target_geometry_module.load_state_dict(
                            payload["target_geometry_module"], strict=False
                        )
                        disallowed_missing = [
                            key
                            for key in target_load.missing_keys
                            if not key.startswith(allowed_missing_prefixes)
                        ]
                        if disallowed_missing or target_load.unexpected_keys:
                            raise RuntimeError(
                                "Target module checkpoint mismatch outside explicitly "
                                "allowed new prefixes: "
                                f"missing={disallowed_missing}, "
                                f"unexpected={list(target_load.unexpected_keys)}"
                            )
                        logger.info(
                            "Initialized new target-module parameters from scratch: %s",
                            list(target_load.missing_keys),
                        )
                    else:
                        self.target_geometry_module.load_state_dict(
                            payload["target_geometry_module"], strict=True
                        )
            else:
                logger.warning(
                    "Checkpoint has no target geometry weights; keeping initialized target module."
                )
        elif "target_geometry_module" in payload:
            logger.warning(
                "Checkpoint contains target geometry weights but the current target module is disabled; ignoring."
            )
        if self.target_kv_adapter is not None:
            if "target_kv_adapter" in payload:
                self.target_kv_adapter.load_state_dict(
                    payload["target_kv_adapter"], strict=True
                )
            else:
                logger.warning(
                    "Checkpoint has no target KV adapter weights; keeping its configured initialization."
                )
        elif "target_kv_adapter" in payload:
            logger.warning(
                "Checkpoint contains target KV weights but the current target module is disabled; ignoring."
            )
        if self.joint_target3d_stream is not None:
            if "joint_target3d_stream" in payload:
                self.joint_target3d_stream.load_state_dict(
                    payload["joint_target3d_stream"], strict=True
                )
                logger.info("Loaded native joint Target3D stream weights.")
            else:
                logger.warning(
                    "Checkpoint has no joint Target3D stream weights; keeping "
                    "the new stream initialization."
                )
        elif "joint_target3d_stream" in payload:
            logger.warning(
                "Checkpoint contains a joint Target3D stream but the current "
                "configuration disables it; ignoring."
            )
        if self.target_action_residual_expert is not None:
            if "target_action_residual_expert" in payload:
                if "target_action_residual_expert" in required_target_components:
                    self._load_required_target_state(
                        self.target_action_residual_expert,
                        payload["target_action_residual_expert"],
                        key="target_action_residual_expert",
                        path=path,
                    )
                else:
                    self.target_action_residual_expert.load_state_dict(
                        payload["target_action_residual_expert"], strict=True
                    )
                logger.info("Loaded Target3D action residual expert weights.")
            else:
                logger.warning(
                    "Checkpoint has no Target3D action residual weights; keeping "
                    "the zero-output initialization."
                )
        elif "target_action_residual_expert" in payload:
            logger.warning(
                "Checkpoint contains a Target3D action residual expert but the "
                "current configuration disables it; ignoring."
            )
        if self.target_action_xyz_adapter is not None:
            if "target_action_xyz_adapter" in payload:
                if "target_action_xyz_adapter" in required_target_components:
                    self._load_required_target_state(
                        self.target_action_xyz_adapter,
                        payload["target_action_xyz_adapter"],
                        key="target_action_xyz_adapter",
                        path=path,
                    )
                else:
                    self.target_action_xyz_adapter.load_state_dict(
                        payload["target_action_xyz_adapter"], strict=True
                    )
                logger.info("Loaded Target3D explicit-XYZ action adapter weights.")
            else:
                logger.warning(
                    "Checkpoint has no explicit-XYZ action adapter weights; "
                    "keeping the safe zero-output initialization."
                )
        elif "target_action_xyz_adapter" in payload:
            logger.warning(
                "Checkpoint contains an explicit-XYZ action adapter but the "
                "current configuration disables it; ignoring."
            )
        if self.geometric_effect_module is not None:
            if "geometric_effect_module" in payload:
                checkpoint_effect_config = payload.get(
                    "geometric_effect_config"
                )
                if not isinstance(checkpoint_effect_config, Mapping):
                    raise RuntimeError(
                        "Geometric-effect checkpoint is missing its behavior "
                        f"contract: {path}"
                    )

                def _effect_contract(config):
                    teacher = config.get("teacher", {})
                    alignment = config.get("alignment", {})
                    if not isinstance(teacher, Mapping) or not isinstance(
                        alignment, Mapping
                    ):
                        raise RuntimeError(
                            "Geometric-effect teacher/alignment contract must "
                            "be mappings."
                        )
                    supervision_mode = str(
                        config.get("supervision_mode", "geometry_teacher")
                    ).strip().lower()
                    max_views = int(teacher.get("max_views", 3))
                    return {
                        "supervision_mode": supervision_mode,
                        "effect_dim": int(
                            config.get("effect_dim", 3 * max_views + 3)
                        ),
                        "max_views": max_views,
                        "enable_3d": bool(teacher.get("enable_3d", True)),
                        "xyz_scale": tuple(
                            float(value)
                            for value in teacher.get(
                                "xyz_scale", (0.20, 0.20, 0.20)
                            )
                        ),
                        "hidden_dim": int(
                            alignment.get("hidden_dim", 256)
                        ),
                        "architecture_version": str(
                            alignment.get(
                                "architecture_version",
                                "conditional_difference_rms_v1",
                            )
                        ),
                        "detach_context": bool(
                            alignment.get("detach_context", True)
                        ),
                    }

                checkpoint_contract = _effect_contract(
                    checkpoint_effect_config
                )
                runtime_contract = _effect_contract(
                    self.geometric_effect_config
                )
                if checkpoint_contract != runtime_contract:
                    raise RuntimeError(
                        "Geometric-effect checkpoint contract mismatch: "
                        f"checkpoint={checkpoint_contract}, "
                        f"runtime={runtime_contract}."
                    )
                self.geometric_effect_module.load_state_dict(
                    payload["geometric_effect_module"], strict=True
                )
                logger.info(
                    "Loaded training-only geometric effect heads."
                )
            else:
                logger.warning(
                    "Checkpoint has no geometric effect heads; keeping their "
                    "initialized weights."
                )
        elif "geometric_effect_module" in payload:
            logger.info(
                "Ignoring training-only geometric effect heads because the "
                "runtime configuration disables the auxiliary loss."
            )
        if self.full_state_alignment_module is not None:
            if "full_state_alignment_module" in payload:
                checkpoint_full_state_config = payload.get(
                    "full_state_alignment_config"
                )
                if not isinstance(checkpoint_full_state_config, Mapping):
                    raise RuntimeError(
                        "Full-state-alignment checkpoint is missing its "
                        f"behavior contract: {path}"
                    )

                defaults = {
                    "architecture_version": "full_vae_latent_transition_v1",
                    "target_space": "flux2_vae_latent",
                    "state_grid": (8, 16),
                    "hidden_dim": 256,
                    "num_heads": 4,
                    "num_layers": 2,
                }
                contract_keys = tuple(defaults)
                checkpoint_contract = {
                    key: (
                        tuple(
                            checkpoint_full_state_config.get(
                                key, defaults[key]
                            )
                        )
                        if key == "state_grid"
                        else checkpoint_full_state_config.get(
                            key, defaults[key]
                        )
                    )
                    for key in contract_keys
                }
                runtime_contract = {
                    key: (
                        tuple(
                            self.full_state_alignment_config.get(
                                key, defaults[key]
                            )
                        )
                        if key == "state_grid"
                        else self.full_state_alignment_config.get(
                            key, defaults[key]
                        )
                    )
                    for key in contract_keys
                }
                if checkpoint_contract != runtime_contract:
                    raise RuntimeError(
                        "Full-state-alignment checkpoint contract mismatch: "
                        f"checkpoint={checkpoint_contract}, "
                        f"runtime={runtime_contract}."
                    )
                self.full_state_alignment_module.load_state_dict(
                    payload["full_state_alignment_module"], strict=True
                )
                logger.info(
                    "Loaded training-only full-state alignment module."
                )
            else:
                logger.warning(
                    "Checkpoint has no full-state alignment module; keeping "
                    "its initialized weights."
                )
        elif "full_state_alignment_module" in payload:
            logger.info(
                "Ignoring training-only full-state alignment module because "
                "the runtime configuration disables the auxiliary loss."
            )
        if self.geometry_alignment_module is not None:
            if "geometry_alignment_module" in payload:
                checkpoint_geometry_config = payload.get(
                    "geometry_alignment_config"
                )
                if not isinstance(checkpoint_geometry_config, Mapping):
                    raise RuntimeError(
                        "Geometry-alignment checkpoint is missing its behavior "
                        f"contract: {path}"
                    )
                contract_keys = (
                    "teacher_type",
                    "projector_hidden_dim",
                    "fourier_frequencies",
                    "fourier_include_input",
                    "capture_block_type",
                    "capture_layer",
                    "global_weighted_mean_enabled",
                )
                mismatches = []
                defaults = {
                    "teacher_type": "mask_visual_hull_fourier_v1",
                    "projector_hidden_dim": 256,
                    "fourier_frequencies": 4,
                    "fourier_include_input": True,
                    "capture_block_type": "single",
                    "capture_layer": 9,
                    "global_weighted_mean_enabled": True,
                }
                for key in contract_keys:
                    checkpoint_value = checkpoint_geometry_config.get(
                        key, defaults[key]
                    )
                    runtime_value = self.geometry_alignment_config.get(
                        key, defaults[key]
                    )
                    if checkpoint_value != runtime_value:
                        mismatches.append(
                            (key, checkpoint_value, runtime_value)
                        )
                if mismatches:
                    raise RuntimeError(
                        "Geometry-alignment checkpoint contract mismatch: "
                        f"{mismatches}"
                    )
                self.geometry_alignment_module.load_state_dict(
                    payload["geometry_alignment_module"], strict=True
                )
                logger.info(
                    "Loaded training-only geometry alignment projector."
                )
            else:
                logger.warning(
                    "Checkpoint has no geometry alignment projector; keeping "
                    "its initialized weights."
                )
        elif "geometry_alignment_module" in payload:
            logger.info(
                "Ignoring training-only geometry alignment projector because "
                "the runtime configuration disables the auxiliary loss."
            )
        if self.cross_view_fusion_module is not None:
            if "cross_view_fusion_module" in payload:
                checkpoint_fusion_config = payload.get(
                    "cross_view_fusion_config"
                )
                if not isinstance(checkpoint_fusion_config, Mapping):
                    raise RuntimeError(
                        "Cross-view-fusion checkpoint is missing its behavior "
                        f"contract: {path}"
                    )
                defaults = {
                    "fusion_type": "target_epipolar_attention_v1",
                    "block_type": "single",
                    "layer": 9,
                    "view_feature_size": [14, 14],
                    "attention_dim": 256,
                    "num_heads": 4,
                    "use_ray_encoding": True,
                    "epipolar_threshold_px": 24.0,
                    "geometry_temperature_px": 8.0,
                    "mask_threshold": 0.05,
                    "mask_pooling_mode": "bilinear",
                    "max_candidates": 32,
                    "min_camera_baseline": 1.0e-4,
                    "residual_strength": 1.0,
                    "max_relative_residual": None,
                    "correspondence_supervision": {},
                }
                mismatches = []
                for key, default in defaults.items():
                    checkpoint_value = checkpoint_fusion_config.get(
                        key, default
                    )
                    runtime_value = self.cross_view_fusion_config.get(
                        key, default
                    )
                    if checkpoint_value != runtime_value:
                        mismatches.append(
                            (key, checkpoint_value, runtime_value)
                        )
                if mismatches:
                    raise RuntimeError(
                        "Cross-view-fusion checkpoint contract mismatch: "
                        f"{mismatches}"
                    )
                self.cross_view_fusion_module.load_state_dict(
                    payload["cross_view_fusion_module"], strict=True
                )
                logger.info(
                    "Loaded target-centric epipolar fusion adapter."
                )
            else:
                logger.warning(
                    "Checkpoint has no cross-view fusion weights; keeping the "
                    "exact-identity zero-output initialization."
                )
        elif "cross_view_fusion_module" in payload:
            logger.info(
                "Ignoring cross-view fusion weights because the runtime "
                "configuration disables the adapter."
            )

        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        self.last_checkpoint_load_audit = checkpoint_load_audit
        return payload

    def load_target_components(self, path) -> dict[str, Any]:
        """Warm-start only Target3D components from a weights checkpoint."""

        payload = torch.load(path, map_location="cpu")
        if not isinstance(payload, dict):
            raise ValueError(
                f"Invalid target component checkpoint type: {type(payload)}"
            )
        loaded: list[str] = []
        for key, module in (
            ("target_geometry_module", self.target_geometry_module),
            ("joint_target3d_stream", self.joint_target3d_stream),
        ):
            if module is None:
                continue
            state = payload.get(key)
            if state is None:
                raise KeyError(
                    f"Target component checkpoint {path} is missing {key!r}."
                )
            module.load_state_dict(state, strict=True)
            loaded.append(key)
        logger.info(
            "Warm-started target-only components from %s: %s",
            path,
            loaded,
        )
        return {
            "path": str(path),
            "source_step": payload.get("step"),
            "loaded_components": loaded,
        }

    def set_training_step(
        self,
        step: int,
        *,
        microstep_override: Optional[int] = None,
        total_steps: Optional[int] = None,
    ) -> None:
        if int(step) < 0:
            raise ValueError("training step must be non-negative.")
        resolved_step = int(step)
        if microstep_override is not None:
            if int(microstep_override) < 0:
                raise ValueError("training microstep must be non-negative.")
            self._target_rng_last_step = resolved_step
            self._target_rng_microstep = int(microstep_override)
        elif self._target_rng_last_step == resolved_step:
            self._target_rng_microstep += 1
        else:
            self._target_rng_last_step = resolved_step
            self._target_rng_microstep = 0
        self._training_step = resolved_step
        if total_steps is not None:
            if int(total_steps) <= 0:
                raise ValueError("training total_steps must be positive.")
            self._training_total_steps = int(total_steps)

    def set_training_total_steps(self, total_steps: int) -> None:
        """Supply the finite horizon used only by opt-in staged coupling."""

        if int(total_steps) <= 0:
            raise ValueError("training total_steps must be positive.")
        self._training_total_steps = int(total_steps)

    def set_training_learning_rates(
        self,
        global_lr: float,
        *,
        geometric_effect_lr: Optional[float] = None,
    ) -> None:
        """Expose optimizer LRs to training-only GeoEffect diagnostics."""

        resolved_global = float(global_lr)
        resolved_effect = (
            resolved_global
            if geometric_effect_lr is None
            else float(geometric_effect_lr)
        )
        if (
            not math.isfinite(resolved_global)
            or resolved_global < 0.0
            or not math.isfinite(resolved_effect)
            or resolved_effect < 0.0
        ):
            raise ValueError("training learning rates must be finite and non-negative.")
        self._training_global_lr = resolved_global
        self._training_geometric_effect_lr = resolved_effect

    def apply_trainable_policy(self) -> None:
        """Refine trainer's default DiT-only policy for parameter-efficient modes."""
        if self.stack != "flux2":
            return
        video_expert = self.mot.mixtures["video"] if "video" in self.mot.mixtures else None
        action_expert = self.mot.mixtures["action"] if "action" in self.mot.mixtures else None
        freeze_base = bool(
            self.target_module_config.get("target_action_freeze_base", False)
        )
        freeze_target_condition = bool(
            self.target_module_config.get(
                "target_action_freeze_target_condition", False
            )
        )
        if action_expert is not None:
            if freeze_base:
                action_expert.eval()
                action_expert.requires_grad_(False)
            else:
                action_expert.train()
                action_expert.requires_grad_(True)
        if self.target_geometry_module is not None:
            self.target_geometry_module.train(not freeze_target_condition)
            self.target_geometry_module.requires_grad_(
                not freeze_target_condition
            )
        if self.target_kv_adapter is not None:
            if freeze_target_condition or (
                self._target_action_conditioner_enabled()
                and not bool(
                    self.target_module_config.get("target_kv_enabled", False)
                )
            ):
                self.target_kv_adapter.eval()
                self.target_kv_adapter.requires_grad_(False)
            else:
                self.target_kv_adapter.train()
                self.target_kv_adapter.requires_grad_(True)
        if self.joint_target3d_stream is not None:
            self.joint_target3d_stream.train(not freeze_target_condition)
            self.joint_target3d_stream.requires_grad_(
                not freeze_target_condition
            )
        if self.target_action_residual_expert is not None:
            self.target_action_residual_expert.train()
            self.target_action_residual_expert.requires_grad_(True)
        if self.target_action_xyz_adapter is not None:
            self.target_action_xyz_adapter.train()
            self.target_action_xyz_adapter.requires_grad_(True)
        if self.geometry_alignment_module is not None:
            self.geometry_alignment_module.train()
            self.geometry_alignment_module.requires_grad_(True)
        if self.cross_view_fusion_module is not None:
            self.cross_view_fusion_module.train()
            self.cross_view_fusion_module.requires_grad_(True)
        if self.geometric_effect_module is not None:
            self.geometric_effect_module.train()
            self.geometric_effect_module.requires_grad_(True)
        if self.full_state_alignment_module is not None:
            self.full_state_alignment_module.train()
            self.full_state_alignment_module.requires_grad_(True)
        if freeze_base:
            if video_expert is not None:
                video_expert.eval()
                video_expert.requires_grad_(False)
            if self.proprio_encoder is not None:
                self.proprio_encoder.eval()
                self.proprio_encoder.requires_grad_(False)
            return
        if (
            video_expert is not None
            and self.target_module_enabled
            and bool(self.target_module_config.get("freeze_video_backbone", True))
        ):
            video_expert.eval()
            video_expert.requires_grad_(False)
            return
        if video_expert is None or not bool(getattr(video_expert, "flux2_lora_enabled", False)):
            return
        video_expert.train()
        for param in video_expert.parameters():
            param.requires_grad = False
        for name, param in video_expert.named_parameters():
            if ".lora_A" in name or ".lora_B" in name:
                param.requires_grad = True

    def extra_trainable_parameters(self):
        """Parameters outside ``model.dit`` that must enter the optimizer."""
        modules = (
            self.target_geometry_module,
            self.target_kv_adapter,
            self.joint_target3d_stream,
            self.target_action_residual_expert,
            self.target_action_xyz_adapter,
            self.geometry_alignment_module,
            self.cross_view_fusion_module,
            self.geometric_effect_module,
            self.full_state_alignment_module,
        )
        for module in modules:
            if module is not None:
                yield from (param for param in module.parameters() if param.requires_grad)

    def forward(self, *args, **kwargs):
        return self.training_loss(*args, **kwargs)
