import hashlib
import os
import time
from typing import Optional
import numpy as np
import traceback
import torch
import torchvision.transforms.functional as transforms_F

from omegaconf import DictConfig, OmegaConf

from hydra.utils import instantiate
from .base_lerobot_dataset import BaseLerobotDataset
from .utils.normalizer import save_dataset_stats_to_json, load_dataset_stats_from_json
from ..dataset_utils import ResizeSmallestSideAspectPreserving, CenterCrop, Normalize
from gae_wam.utils.logging_config import get_logger
from gae_wam.utils import misc, pytorch_utils
from gae_wam.utils.mem_tools import PeriodicTrim
from .target_geometry import compose_robotwin_t_layout, resize_camera_intrinsics
from accelerate import PartialState
logger = get_logger(__name__)


DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"

class RobotVideoDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_dirs,
        shape_meta,
        num_frames=33,
        video_size=[384, 640],
        camera_key=None,
        processor=None,
        text_embedding_cache_dir=None,
        context_len=128,
        pretrained_norm_stats=None,
        val_set_proportion=0.05,
        is_training_set=False,
        val_split_level: str = "episode",
        global_sample_stride=1,
        sample_index_stride: int = 1,
        action_video_freq_ratio: int = 1,
        skip_padding_as_possible: bool = False,
        max_padding_retry: int = 3,
        concat_multi_camera: str = "horizontal", 
        robotwin_camera_layout: str = "compact_288x256",
        override_instruction: Optional[str] = None,
        require_text_cache: bool = True,
        qwen_text_cache_dir: Optional[str] = None,
        qwen_context_len: int = 128,
        qwen_text_cache_format: str = "qwen2_5_vl",
        endpoint_frames_only: bool = False,
        nonidle_filter_path: Optional[str] = None,
        profile_getitem: bool = False,
        condition_frame_augmentation: Optional[dict] = None,
        video_augmentation: Optional[dict] = None,
        hetero_bridge: Optional[dict] = None,
        lerobot_meta_cache: Optional[str] = None,
        arrow_cache_dir: Optional[str] = None,
        lerobot_backend: str = "v2",
        lerobot_v3_init_num_workers: int = 1,
        lerobot_v3_index_cache: Optional[str] = None,
        lerobot_v3_video_backend: Optional[str] = None,
        lerobot_tolerance_s: Optional[float] = None,
        episode_index_filter: Optional[dict] = None,
        slow_getitem_log_sec: float = 0.0,
    ):
        image_obs_indices = [0, num_frames - 1] if endpoint_frames_only else None
        self.slow_getitem_log_sec = float(
            os.environ.get("IMAGEWAM_SLOW_GETITEM_LOG_SEC", slow_getitem_log_sec)
        )
        effective_profile_getitem = bool(profile_getitem) or self.slow_getitem_log_sec > 0.0
        self.lerobot_dataset = BaseLerobotDataset(
            dataset_dirs=dataset_dirs,
            shape_meta=OmegaConf.to_container(shape_meta, resolve=True),
            obs_size=num_frames,
            action_size=num_frames - 1,
            val_set_proportion=val_set_proportion,
            is_training_set=is_training_set,
            val_split_level=val_split_level,
            global_sample_stride=global_sample_stride,
            sample_index_stride=sample_index_stride,
            image_obs_indices=image_obs_indices,
            nonidle_filter_path=nonidle_filter_path,
            profile_getitem=effective_profile_getitem,
            hetero_bridge=OmegaConf.to_container(hetero_bridge, resolve=True) if isinstance(hetero_bridge, DictConfig) else hetero_bridge,
            lerobot_meta_cache=lerobot_meta_cache,
            arrow_cache_dir=arrow_cache_dir,
            lerobot_backend=lerobot_backend,
            lerobot_v3_init_num_workers=lerobot_v3_init_num_workers,
            lerobot_v3_index_cache=lerobot_v3_index_cache,
            lerobot_v3_video_backend=lerobot_v3_video_backend,
            lerobot_tolerance_s=lerobot_tolerance_s,
            episode_index_filter=OmegaConf.to_container(episode_index_filter, resolve=True) if isinstance(episode_index_filter, DictConfig) else episode_index_filter,
        )

        self.num_frames = num_frames
        self.action_video_freq_ratio = action_video_freq_ratio

        assert (num_frames - 1) % self.action_video_freq_ratio == 0, \
            f"num_frames-1 must be divisible by action_video_freq_ratio, got {num_frames - 1} and {self.action_video_freq_ratio}"
        assert ((num_frames - 1) // self.action_video_freq_ratio) % 4 == 0, \
            f"video frames must be divisible by 4 for tokenization, got {(num_frames - 1) // self.action_video_freq_ratio}"
        self.video_sample_indices = list(range(0, num_frames, self.action_video_freq_ratio))

        self.camera_key = camera_key
        self.lerobot_dataset._set_return_images(True)

        self.video_size = video_size
        self.text_embedding_cache_dir = text_embedding_cache_dir
        self.context_len = context_len
        self.skip_padding_as_possible = skip_padding_as_possible
        self.max_padding_retry = max_padding_retry
        self.concat_multi_camera = concat_multi_camera
        self.robotwin_camera_layout = str(robotwin_camera_layout)
        self.override_instruction = override_instruction
        self.require_text_cache = bool(require_text_cache)
        self.qwen_text_cache_dir = qwen_text_cache_dir
        self.qwen_context_len = int(qwen_context_len)
        self.qwen_text_cache_format = str(qwen_text_cache_format)
        self.endpoint_frames_only = bool(endpoint_frames_only)
        self.profile_getitem = effective_profile_getitem
        augmentation_cfg = video_augmentation if video_augmentation is not None else condition_frame_augmentation
        if augmentation_cfg is not None and is_training_set:


            if isinstance(augmentation_cfg, torch.nn.Module):
                self.video_augmentation = augmentation_cfg
            else:
                self.video_augmentation = instantiate(augmentation_cfg)
        else:
            self.video_augmentation = None

        self.resize_transform = ResizeSmallestSideAspectPreserving(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.crop_transform = CenterCrop(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.normalize_transform = Normalize(
            args={"mean": 0.5, "std": 0.5},
        )
        if processor is not None:
            if isinstance(processor, DictConfig):
                processor = instantiate(processor)
            if not pretrained_norm_stats:
                if not is_training_set:
                    raise ValueError("pretrained_norm_stats must be provided for validation/test sets since we don't want to calculate stats on them.")
                if PartialState().is_main_process:
                    logger.info("Calculating dataset stats for normalization...")
                    dataset_stats = self.lerobot_dataset.get_dataset_stats(processor)
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))
                else:
                    dataset_stats = None
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    obj_list = [dataset_stats]
                    torch.distributed.broadcast_object_list(obj_list, src=0)
                    dataset_stats = obj_list[0]
            else:
                dataset_stats = load_dataset_stats_from_json(pretrained_norm_stats)
                logger.info(f"Using dataset stats: {pretrained_norm_stats}")
                if PartialState().is_main_process:
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))

            processor.set_normalizer_from_stats(dataset_stats)
            self.lerobot_dataset.set_processor(processor)


        self._mem_trim = PeriodicTrim(
            every=int(os.environ.get("IMAGEWAM_MEM_TRIM_EVERY", "0")),
            do_gc=os.environ.get("IMAGEWAM_MEM_TRIM_GC", "1") != "0",
        )

    def __len__(self):
        return len(self.lerobot_dataset)

    @staticmethod
    def _robotwin_camera_sizes(layout: str) -> tuple[list[int], list[int], list[int]]:
        layout = str(layout).strip().lower()
        if layout in {"compact", "compact_288x256", "288x256"}:
            return [192, 256], [96, 128], [96, 128]
        if layout in {"legacy", "legacy_384x320", "384x320"}:
            return [256, 320], [128, 160], [128, 160]
        raise ValueError(
            f"Unsupported robotwin_camera_layout={layout!r}. "
            "Expected one of: compact_288x256, legacy_384x320."
        )

    @classmethod
    def _compose_robotwin_layout(
        cls,
        views: torch.Tensor,
        layout: str,
        *,
        interpolation: transforms_F.InterpolationMode,
        antialias: bool,
    ) -> torch.Tensor:
        """Resize and compose ``[head,left,right]`` views in RoboTwin's T layout."""

        sizes = cls._robotwin_camera_sizes(layout)
        return compose_robotwin_t_layout(
            views,
            sizes,
            interpolation=interpolation,
            antialias=antialias,
        )

    def _get(self, idx):
        sample_idx = idx
        sample = None
        profile = {} if self.profile_getitem else None
        t0 = time.perf_counter()

        def _mark(name: str):
            nonlocal t0
            if profile is None:
                return
            now = time.perf_counter()
            profile[f"robot.{name}"] = now - t0
            t0 = now

        for attempt in range(self.max_padding_retry + 1):
            sample = self.lerobot_dataset[sample_idx]
            if profile is not None and "_profile" in sample:
                profile.update(sample["_profile"])
            _mark("lerobot_dataset_get")

            if not self.skip_padding_as_possible:
                break

            action_is_pad = sample["action_is_pad"]
            image_is_pad = sample["image_is_pad"]
            proprio_is_pad = sample["proprio_is_pad"]
            has_pad = False
            if bool(action_is_pad.any().item()):
                has_pad = True
            if bool(image_is_pad.any().item()):
                has_pad = True
            if bool(proprio_is_pad.any().item()):
                has_pad = True

            if not has_pad or attempt >= self.max_padding_retry:
                break

            sample_idx = np.random.randint(len(self.lerobot_dataset))
        _mark("padding_retry")

        image_is_pad = sample["image_is_pad"]

        video = sample["pixel_values"]  # [T, C, H, W] or [num_cameras, T, C, H, W]
        mask_video = sample.get("mask_values")
        mask_valid = sample.get("mask_valid")
        mask_confidence = sample.get("mask_confidence")
        temporal_mask_video = sample.get("mask_values_temporal")
        temporal_mask_valid = sample.get("mask_valid_temporal")
        temporal_mask_confidence = sample.get("mask_confidence_temporal")
        temporal_frame_offsets = sample.get(
            "target_frame_offsets_temporal"
        )
        camera_intrinsics_cv = sample.get("camera_intrinsics_cv")
        world_to_camera_cv = sample.get("world_to_camera_cv")
        view_valid = sample.get("view_valid")
        camera_image_size = sample.get("camera_image_size")
        temporal_camera_intrinsics_cv = sample.get(
            "camera_intrinsics_cv_temporal"
        )
        temporal_world_to_camera_cv = sample.get(
            "world_to_camera_cv_temporal"
        )
        temporal_view_valid = sample.get("view_valid_temporal")
        temporal_camera_image_size = sample.get(
            "camera_image_size_temporal"
        )
        pseudo_depth = sample.get("pseudo_depth")
        pseudo_depth_valid = sample.get("pseudo_depth_valid")
        agent_position_world = sample.get("agent_position_world")
        agent_position_valid = sample.get("agent_position_valid")
        num_cameras = 1
        if video.ndim == 5:
            if not self.endpoint_frames_only:
                video = video[:, self.video_sample_indices, :, :, :]
                if mask_video is not None:
                    mask_video = mask_video[:, self.video_sample_indices, :, :, :]
                    mask_valid = mask_valid[:, self.video_sample_indices]
                    mask_confidence = mask_confidence[:, self.video_sample_indices]
                if temporal_mask_video is not None:
                    temporal_mask_video = temporal_mask_video[
                        :, self.video_sample_indices
                    ]
                    temporal_mask_valid = temporal_mask_valid[
                        :, self.video_sample_indices
                    ]
                    temporal_mask_confidence = temporal_mask_confidence[
                        :, self.video_sample_indices
                    ]
                    temporal_frame_offsets = temporal_frame_offsets[
                        :, self.video_sample_indices
                    ]
                if camera_intrinsics_cv is not None:
                    camera_intrinsics_cv = camera_intrinsics_cv[:, self.video_sample_indices]
                    world_to_camera_cv = world_to_camera_cv[:, self.video_sample_indices]
                    view_valid = view_valid[:, self.video_sample_indices]
                    camera_image_size = camera_image_size[:, self.video_sample_indices]
                    if pseudo_depth is not None:
                        pseudo_depth = pseudo_depth[:, self.video_sample_indices]
                        pseudo_depth_valid = pseudo_depth_valid[:, self.video_sample_indices]
                if temporal_camera_intrinsics_cv is not None:
                    temporal_camera_intrinsics_cv = (
                        temporal_camera_intrinsics_cv[
                            :, self.video_sample_indices
                        ]
                    )
                    temporal_world_to_camera_cv = (
                        temporal_world_to_camera_cv[
                            :, self.video_sample_indices
                        ]
                    )
                    temporal_view_valid = temporal_view_valid[
                        :, self.video_sample_indices
                    ]
                    temporal_camera_image_size = temporal_camera_image_size[
                        :, self.video_sample_indices
                    ]
            num_cameras, T_video, C, H, W = video.shape
        else:
            assert video.ndim == 4, f"Expected video to have shape [T, C, H, W], but got {video.shape}"
            if not self.endpoint_frames_only:
                video = video[self.video_sample_indices, :, :, :]
            T_video, C, H, W = video.shape
        if not self.endpoint_frames_only:
            image_is_pad = image_is_pad[self.video_sample_indices]
        _mark("video_select")

        video = video.view(num_cameras, T_video, C, H, W)
        if self.video_augmentation is not None:
            has_crop = bool(
                getattr(self.video_augmentation, "random_resized_crop", {})
            )
            has_rotate = bool(getattr(self.video_augmentation, "rotate", {}))
            has_spatial = has_crop or has_rotate
            has_aligned_labels = (
                mask_video is not None
                or camera_intrinsics_cv is not None
                or pseudo_depth is not None
                or temporal_mask_video is not None
                or temporal_camera_intrinsics_cv is not None
            )
            if has_spatial and has_aligned_labels:
                if not bool(
                    getattr(
                        self.video_augmentation,
                        "geometry_consistent_spatial",
                        False,
                    )
                ):
                    raise ValueError(
                        "Mask/geometry-aligned training requires spatial augmentation "
                        "to be explicitly synchronized. Set random_resized_crop=null "
                        "and rotate=null, or set geometry_consistent_spatial=true for "
                        "the audited crop-only path."
                    )
                aligned = self.video_augmentation.forward_geometry_aligned(
                    video,
                    masks=mask_video,
                    camera_intrinsics_cv=camera_intrinsics_cv,
                    camera_image_size=camera_image_size,
                    pseudo_depth=pseudo_depth,
                    temporal_masks=temporal_mask_video,
                    temporal_camera_intrinsics_cv=temporal_camera_intrinsics_cv,
                    temporal_camera_image_size=temporal_camera_image_size,
                )
                video = aligned["frames"]
                mask_video = aligned["masks"]
                camera_intrinsics_cv = aligned["camera_intrinsics_cv"]
                camera_image_size = aligned["camera_image_size"]
                pseudo_depth = aligned["pseudo_depth"]
                temporal_mask_video = aligned["temporal_masks"]
                temporal_camera_intrinsics_cv = aligned[
                    "temporal_camera_intrinsics_cv"
                ]
                temporal_camera_image_size = aligned[
                    "temporal_camera_image_size"
                ]
            else:
                video = self.video_augmentation(video)

        if mask_video is not None:
            if mask_video.ndim != 5 or tuple(mask_video.shape[:3]) != (num_cameras, T_video, 1):
                raise ValueError(
                    "`mask_values` must align with video as [camera,time,1,H,W], "
                    f"got {tuple(mask_video.shape)} for video {tuple(video.shape)}"
                )
            mask_video = mask_video.to(dtype=torch.float32).clamp(0.0, 1.0)
            target_masks = mask_video
        else:
            target_masks = None
        if temporal_mask_video is not None:
            expected_prefix = (num_cameras, T_video)
            if (
                temporal_mask_video.ndim != 6
                or tuple(temporal_mask_video.shape[:2]) != expected_prefix
                or int(temporal_mask_video.shape[3]) != 1
            ):
                raise ValueError(
                    "Temporal target masks must be "
                    "[camera,time,candidate,1,H,W]."
                )
            temporal_target_masks = temporal_mask_video.to(
                dtype=torch.float32
            ).clamp(0.0, 1.0)
        else:
            temporal_target_masks = None

        if self.concat_multi_camera == "robotwin":
            if num_cameras != 3:
                raise ValueError(
                    f"`concat_multi_camera='robotwin'` requires exactly 3 cameras, got {num_cameras}"
                )
            top_size, left_size, right_size = self._robotwin_camera_sizes(self.robotwin_camera_layout)
            video = self._compose_robotwin_layout(
                video,
                self.robotwin_camera_layout,
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )
            if mask_video is not None:
                mask_video = self._compose_robotwin_layout(
                    mask_video,
                    self.robotwin_camera_layout,
                    interpolation=transforms_F.InterpolationMode.NEAREST,
                    antialias=False,
                )
            if camera_intrinsics_cv is not None:
                target_sizes = torch.as_tensor(
                    [top_size, left_size, right_size],
                    dtype=torch.int64,
                )
                source_sizes = camera_image_size[:, 0].to(dtype=torch.int64)
                camera_intrinsics_cv = resize_camera_intrinsics(
                    camera_intrinsics_cv,
                    source_sizes,
                    target_sizes,
                )
                camera_image_size = (
                    target_sizes.unsqueeze(1)
                    .expand(num_cameras, T_video, 2)
                    .clone()
                )
                if temporal_camera_intrinsics_cv is not None:
                    temporal_camera_intrinsics_cv = resize_camera_intrinsics(
                        temporal_camera_intrinsics_cv,
                        source_sizes,
                        target_sizes,
                    )
                    candidates = int(
                        temporal_camera_intrinsics_cv.shape[2]
                    )
                    temporal_camera_image_size = (
                        target_sizes.view(num_cameras, 1, 1, 2)
                        .expand(
                            num_cameras,
                            T_video,
                            candidates,
                            2,
                        )
                        .clone()
                    )
        elif num_cameras > 1:
            if self.concat_multi_camera == "horizontal":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-1)
                if mask_video is not None:
                    mask_video = torch.cat([mask_video[i] for i in range(num_cameras)], dim=-1)
            elif self.concat_multi_camera == "vertical":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-2)
                if mask_video is not None:
                    mask_video = torch.cat([mask_video[i] for i in range(num_cameras)], dim=-2)
            else:
                raise ValueError(
                    f"Invalid concat_multi_camera: {self.concat_multi_camera}. "
                    "Expected one of: horizontal, vertical, robotwin."
                )
        else:
            video = video.squeeze(0)
            if mask_video is not None:
                mask_video = mask_video.squeeze(0)


        if camera_intrinsics_cv is not None and tuple(video.shape[-2:]) != tuple(self.video_size):
            raise ValueError(
                "Geometry-aligned mosaics must already match `video_size` before the final "
                "resize/crop; otherwise per-view camera projection would be cropped. "
                f"Got mosaic {tuple(video.shape[-2:])} and video_size {tuple(self.video_size)}."
            )
        video = self.resize_transform(video)
        video = self.crop_transform(video)
        video = self.normalize_transform(video)
        video = video.permute(1, 0, 2, 3)
        if mask_video is not None:
            mask_resize = ResizeSmallestSideAspectPreserving(
                args={
                    "img_w": self.video_size[1],
                    "img_h": self.video_size[0],
                    "interpolation": transforms_F.InterpolationMode.NEAREST,
                },
            )
            mask_video = mask_resize(mask_video)
            mask_video = self.crop_transform(mask_video)
            mask_video = mask_video.mul(2.0).sub(1.0).permute(1, 0, 2, 3)
        _mark("image_postprocess")


        action = sample["action"] 
        proprio = sample["proprio"][:-1, :] 
        if video.shape[1] <= 1:
            raise ValueError(f"`video` must have at least 2 frames, got shape {tuple(video.shape)}")
        expected_video_transitions = (self.num_frames - 1) // self.action_video_freq_ratio
        if self.endpoint_frames_only:
            expected_video_transitions = max(expected_video_transitions, 1)
        else:
            expected_video_transitions = video.shape[1] - 1
        if action.shape[0] % expected_video_transitions != 0:
            raise ValueError(
                f"`action` horizon must be divisible by video transitions, got {action.shape[0]} and {expected_video_transitions}"
            )

        task = sample["instruction"]


        if self.override_instruction is not None:
            task = self.override_instruction
        instruction = DEFAULT_PROMPT.format(task=task)

        data = {


            "gt_displacement_sample_index": sample["idx"],
            "video": video,
            "action": action,
            "proprio": proprio,
            "prompt": instruction,
            "instruction": instruction,
            "image_is_pad": image_is_pad,
            "action_is_pad": sample["action_is_pad"],
            "proprio_is_pad": sample["proprio_is_pad"],
        }
        if mask_video is not None:
            data["mask_video"] = mask_video.expand(3, -1, -1, -1).contiguous()
            data["mask_valid"] = mask_valid.any(dim=0).to(dtype=torch.bool)
            data["mask_confidence"] = mask_confidence.amax(dim=0).to(dtype=torch.float32)
            data["target_masks"] = target_masks.to(dtype=torch.float32)
            data["target_mask_valid"] = mask_valid.to(dtype=torch.bool)
            data["target_mask_confidence"] = mask_confidence.to(dtype=torch.float32)
        if camera_intrinsics_cv is not None:
            data["camera_intrinsics_cv"] = camera_intrinsics_cv.to(dtype=torch.float32)
            data["world_to_camera_cv"] = world_to_camera_cv.to(dtype=torch.float32)
            data["view_valid"] = view_valid.to(dtype=torch.bool)
            data["camera_image_size"] = camera_image_size.to(dtype=torch.int64)
            if pseudo_depth is not None:
                data["pseudo_depth"] = pseudo_depth.to(dtype=torch.float16)
                data["pseudo_depth_valid"] = pseudo_depth_valid.to(dtype=torch.bool)
        if temporal_target_masks is not None:
            data["target_masks_temporal"] = temporal_target_masks
            data["target_mask_valid_temporal"] = temporal_mask_valid.to(
                dtype=torch.bool
            )
            data["target_mask_confidence_temporal"] = (
                temporal_mask_confidence.to(dtype=torch.float32)
            )
            data["target_frame_offsets_temporal"] = (
                temporal_frame_offsets.to(dtype=torch.int64)
            )
        if temporal_camera_intrinsics_cv is not None:
            data["camera_intrinsics_cv_temporal"] = (
                temporal_camera_intrinsics_cv.to(dtype=torch.float32)
            )
            data["world_to_camera_cv_temporal"] = (
                temporal_world_to_camera_cv.to(dtype=torch.float32)
            )
            data["view_valid_temporal"] = temporal_view_valid.to(
                dtype=torch.bool
            )
            data["camera_image_size_temporal"] = (
                temporal_camera_image_size.to(dtype=torch.int64)
            )
        if agent_position_world is not None:
            data["agent_position_world"] = agent_position_world.to(
                dtype=torch.float32
            )
            if agent_position_valid is not None:
                data["agent_position_valid"] = agent_position_valid.to(
                    dtype=torch.bool
                )
        if "action_dim_is_pad" in sample:
            data["action_dim_is_pad"] = sample["action_dim_is_pad"]
        if "proprio_dim_is_pad" in sample:
            data["proprio_dim_is_pad"] = sample["proprio_dim_is_pad"]
        if "embodiment" in sample:
            data["embodiment"] = sample["embodiment"]
        if self.require_text_cache:
            context, context_mask = self._get_cached_text_context(instruction)

            context[~context_mask] = 0.0
            context_mask = torch.ones_like(context_mask)
            data["context"] = context
            data["context_mask"] = context_mask
        if self.qwen_text_cache_dir is not None:
            text_hidden_states, text_attention_mask = self._get_cached_qwen_context(instruction)
            data["text_hidden_states"] = text_hidden_states
            data["text_attention_mask"] = text_attention_mask
        _mark("qwen_cache")
        if profile is not None:
            data["_profile"] = profile
        return data

    def _get_cached_text_context(self, prompt: str):
        if self.text_embedding_cache_dir is None:
            raise ValueError("text_embedding_cache_dir is not set.")
        cache_dir = self.text_embedding_cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_path = os.path.join(cache_dir, f"{hashed}.t5_len{self.context_len}.wan22ti2v5b.pt")
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Missing text embedding cache: {cache_path}. "
                "Run scripts/omnigen2/precompute_text_embeds.py first."
            )
        payload = torch.load(cache_path, map_location="cpu")
        context = payload["context"]
        context_mask = payload["mask"].bool()
        if context.ndim != 2:
            raise ValueError(
                f"Cached `context` must be 2D [L, D], got shape {tuple(context.shape)} in {cache_path}"
            )
        if context_mask.ndim != 1:
            raise ValueError(
                f"Cached `mask` must be 1D [L], got shape {tuple(context_mask.shape)} in {cache_path}"
            )
        if context.shape[0] != self.context_len:
            raise ValueError(
                f"Cached context_len mismatch: expected {self.context_len}, got {context.shape[0]} in {cache_path}"
            )
        if context_mask.shape[0] != self.context_len:
            raise ValueError(
                f"Cached mask_len mismatch: expected {self.context_len}, got {context_mask.shape[0]} in {cache_path}"
            )

        return context, context_mask

    def _get_cached_qwen_context(self, prompt: str):
        if self.qwen_text_cache_dir is None:
            raise ValueError("qwen_text_cache_dir is not set.")
        cache_dir = self.qwen_text_cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        suffix_by_format = {
            "qwen2_5_vl": "qwen2_5_vl",
            "qwen3_flux2": "qwen3_flux2",
        }
        if self.qwen_text_cache_format not in suffix_by_format:
            raise ValueError(
                f"Unsupported qwen_text_cache_format={self.qwen_text_cache_format!r}; "
                "expected 'qwen2_5_vl' or 'qwen3_flux2'."
            )
        suffix = suffix_by_format[self.qwen_text_cache_format]
        cache_path = os.path.join(cache_dir, f"{hashed}.{suffix}_len{self.qwen_context_len}.pt")
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Missing Qwen text embedding cache: {cache_path}. "
                "Use qwen_text_cache_format='qwen2_5_vl' with scripts/omnigen2/precompute_qwen_embeds.py, "
                "or qwen_text_cache_format='qwen3_flux2' with scripts/flux2/precompute_flux2_qwen3_embeds.py."
            )
        payload = torch.load(cache_path, map_location="cpu")
        context = payload["text_hidden_states"]
        context_mask = payload["text_attention_mask"].bool()
        if context.ndim != 2:
            raise ValueError(
                f"Cached `text_hidden_states` must be 2D [L, D], got shape {tuple(context.shape)} in {cache_path}"
            )
        if context_mask.ndim != 1:
            raise ValueError(
                f"Cached `text_attention_mask` must be 1D [L], got shape {tuple(context_mask.shape)} in {cache_path}"
            )
        token_indices = payload.get("text_token_indices")
        if token_indices is not None:
            token_indices = torch.as_tensor(token_indices, dtype=torch.long)
            if token_indices.ndim != 1 or token_indices.shape[0] != context.shape[0]:
                raise ValueError(
                    "Compact Qwen cache `text_token_indices` must be 1D and match "
                    f"`text_hidden_states`, got {tuple(token_indices.shape)} and "
                    f"{tuple(context.shape)} in {cache_path}"
                )
            stored_context_len = int(payload.get("qwen_context_len", self.qwen_context_len))
            if stored_context_len != self.qwen_context_len:
                raise ValueError(
                    f"Compact Qwen context_len mismatch: expected {self.qwen_context_len}, "
                    f"got {stored_context_len} in {cache_path}"
                )
            if token_indices.numel() and (
                int(token_indices.min()) < 0 or int(token_indices.max()) >= self.qwen_context_len
            ):
                raise ValueError(
                    f"Compact Qwen token indices are outside [0, {self.qwen_context_len}) in {cache_path}"
                )
            if context_mask.shape[0] != context.shape[0]:
                raise ValueError(
                    "Compact Qwen `text_attention_mask` must match the compact token count, "
                    f"got {context_mask.shape[0]} and {context.shape[0]} in {cache_path}"
                )
            expanded_context = torch.zeros(
                (self.qwen_context_len, context.shape[1]),
                dtype=context.dtype,
            )
            expanded_mask = torch.zeros(self.qwen_context_len, dtype=torch.bool)
            expanded_context[token_indices] = context
            expanded_mask[token_indices] = context_mask
            context = expanded_context
            context_mask = expanded_mask
        if context.shape[0] != self.qwen_context_len:
            raise ValueError(
                f"Cached qwen_context_len mismatch: expected {self.qwen_context_len}, got {context.shape[0]} in {cache_path}"
            )
        if context_mask.shape[0] != self.qwen_context_len:
            raise ValueError(
                f"Cached qwen mask length mismatch: expected {self.qwen_context_len}, got {context_mask.shape[0]} in {cache_path}"
            )
        return context, context_mask

    def __getitem__(self, idx):
        t0 = time.perf_counter()
        try:
            data = self._get(idx)
        except Exception as e:
            print(f"Error processing sample idx {idx}: {e}. Returning a random sample instead.")
            print(traceback.format_exc())
            random_idx = np.random.randint(len(self))
            data = self._get(random_idx)
        elapsed = time.perf_counter() - t0
        if self.slow_getitem_log_sec > 0.0 and elapsed >= self.slow_getitem_log_sec:
            profile = data.get("_profile", {})
            slow_parts = []
            if isinstance(profile, dict):
                time_profile = []
                counter_profile = []
                for key, value in profile.items():
                    if not isinstance(value, (int, float)):
                        continue
                    row = (key, float(value))
                    if (
                        key.endswith(".calls")
                        or key.endswith(".requested_frames")
                        or key.endswith(".frame_span")
                        or key.endswith(".max_frame_index")
                        or key.endswith(".frame_span_per_call_max")
                        or key.endswith(".max_frame_index_per_call_max")
                        or key.endswith(".frames_decoded")
                        or key.endswith(".pyav_eof_fallbacks")
                    ):
                        counter_profile.append(row)
                    else:
                        time_profile.append(row)
                for key, value in sorted(time_profile, key=lambda item: item[1], reverse=True)[:12]:
                    slow_parts.append(f"{key}={value:.3f}s")
                remaining = max(0, 12 - len(slow_parts))
                for key, value in sorted(counter_profile, key=lambda item: item[1], reverse=True)[:remaining]:
                    slow_parts.append(f"{key}={value:.1f}")
            logger.warning(
                "[slow-getitem] idx=%s elapsed=%.3fs %s",
                idx,
                elapsed,
                " | ".join(slow_parts),
            )

        self._mem_trim.tick()
        return data
