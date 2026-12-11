import torch
import torch.nn as nn
import torchvision.transforms as TF
import torchvision.transforms.functional as F

from ..target_geometry import (
    crop_resize_camera_intrinsics,
    rotate_camera_intrinsics,
)


class ToTensor(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor):
        assert x.dtype == torch.uint8
        x = x.to(torch.float32) / 255.0
        return x

class Pad(nn.Module):
    def __init__(self, padding, fill=0, padding_mode='constant'):
        super().__init__()
        self.padding = padding
        self.fill = fill
        self.padding_mode = padding_mode
        self.pad = TF.Pad(padding=tuple(padding), fill=fill, padding_mode=padding_mode)

    def forward(self, x: torch.Tensor):
        assert x.ndim == 4, "Can only pad tensor of 4 dims."
        return self.pad(x)


class LetterboxResize(nn.Module):
    """Aspect-preserving resize followed by symmetric padding to a fixed size."""

    def __init__(self, size, fill=0.0, padding_mode="constant"):
        super().__init__()
        if len(size) != 2:
            raise ValueError(f"`size` must be [height, width], got {size}")
        self.size = [int(size[0]), int(size[1])]
        self.fill = fill
        self.padding_mode = padding_mode

    def forward(self, x: torch.Tensor):
        if x.ndim not in {3, 4}:
            raise ValueError(f"`LetterboxResize` expects [C,H,W] or [T,C,H,W], got {tuple(x.shape)}")
        target_h, target_w = self.size
        height, width = int(x.shape[-2]), int(x.shape[-1])
        if height <= 0 or width <= 0:
            raise ValueError(f"Invalid image size: {(height, width)}")

        scale = min(target_h / height, target_w / width)
        resized_h = max(1, min(target_h, int(round(height * scale))))
        resized_w = max(1, min(target_w, int(round(width * scale))))
        x = F.resize(
            x,
            size=[resized_h, resized_w],
            interpolation=F.InterpolationMode.BILINEAR,
            antialias=True,
        )

        pad_h = target_h - resized_h
        pad_w = target_w - resized_w
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        if pad_h < 0 or pad_w < 0:
            raise RuntimeError(
                f"Letterbox resize produced oversized image {(resized_h, resized_w)} for target {(target_h, target_w)}"
            )
        return F.pad(
            x,
            [pad_left, pad_top, pad_right, pad_bottom],
            fill=self.fill,
            padding_mode=self.padding_mode,
        )


class VideoAugmentation(nn.Module):
    """Weak train-time augmentation for a camera clip in float [0, 1]."""

    def __init__(
        self,
        p: float = 1.0,
        augment_types: list[str] | tuple[str, ...] = ("corrupt_only", "color_only", "both"),
        color_jitter: dict | None = None,
        gamma: dict | None = None,
        exposure: dict | None = None,
        gaussian_noise: dict | None = None,
        random_resized_crop: dict | None = None,
        rotate: dict | None = None,
        geometry_consistent_spatial: bool = False,
    ):
        super().__init__()
        self.p = float(p)
        self.augment_types = tuple(augment_types)
        self.color_jitter = color_jitter or {}
        self.gamma = gamma or {}
        self.exposure = exposure or {}
        self.gaussian_noise = gaussian_noise or {}
        self.random_resized_crop = random_resized_crop or {}
        self.rotate = rotate or {}
        self.geometry_consistent_spatial = bool(geometry_consistent_spatial)

    @staticmethod
    def _rand(device: torch.device) -> torch.Tensor:
        return torch.rand((), device=device)

    @staticmethod
    def _uniform(device: torch.device, low: float, high: float) -> float:
        return float(torch.empty((), device=device).uniform_(float(low), float(high)).item())

    def _sample_augment_type(self) -> str:
        if not self.augment_types:
            return "both"
        index = int(torch.randint(0, len(self.augment_types), (), device=torch.device("cpu")).item())
        return str(self.augment_types[index])

    def _apply_color_jitter(self, frames: torch.Tensor) -> torch.Tensor:
        cfg = self.color_jitter
        if not cfg:
            return frames

        ops = []
        brightness = float(cfg.get("brightness", 0.0))
        if brightness > 0:
            factor = self._uniform(frames.device, max(0.0, 1.0 - brightness), 1.0 + brightness)
            ops.append(lambda img, factor=factor: F.adjust_brightness(img, factor))

        contrast = float(cfg.get("contrast", 0.0))
        if contrast > 0:
            factor = self._uniform(frames.device, max(0.0, 1.0 - contrast), 1.0 + contrast)
            ops.append(lambda img, factor=factor: F.adjust_contrast(img, factor))

        saturation = float(cfg.get("saturation", 0.0))
        if saturation > 0:
            factor = self._uniform(frames.device, max(0.0, 1.0 - saturation), 1.0 + saturation)
            ops.append(lambda img, factor=factor: F.adjust_saturation(img, factor))

        hue = float(cfg.get("hue", 0.0))
        if hue > 0:
            factor = self._uniform(frames.device, -min(hue, 0.5), min(hue, 0.5))
            ops.append(lambda img, factor=factor: F.adjust_hue(img, factor))

        if len(ops) > 1:
            order = torch.randperm(len(ops)).tolist()
            ops = [ops[i] for i in order]
        for op in ops:
            frames = op(frames)
        return frames

    def _apply_gamma(self, frames: torch.Tensor) -> torch.Tensor:
        cfg = self.gamma
        if not cfg:
            return frames
        gamma_range = cfg.get("range", [0.9, 1.1])
        gamma = self._uniform(frames.device, float(gamma_range[0]), float(gamma_range[1]))
        return F.adjust_gamma(frames.clamp(0.0, 1.0), gamma=gamma)

    def _apply_exposure(self, frames: torch.Tensor) -> torch.Tensor:
        cfg = self.exposure
        if not cfg:
            return frames
        ev_range = cfg.get("ev_range", cfg.get("range", [-0.1, 0.1]))
        ev = self._uniform(frames.device, float(ev_range[0]), float(ev_range[1]))
        return frames * (2.0 ** ev)

    def _sample_random_resized_crop(
        self, frames: torch.Tensor
    ) -> tuple[int, int, int, int] | None:
        cfg = self.random_resized_crop
        if not cfg:
            return None

        _, _, height, width = frames.shape
        scale = tuple(float(v) for v in cfg.get("scale", [0.95, 1.0]))
        ratio = cfg.get("ratio", "preserve")
        if ratio == "preserve":
            side_scale = self._uniform(frames.device, scale[0], scale[1])
            crop_h = max(1, min(height, int(round(height * side_scale))))
            crop_w = max(1, min(width, int(round(width * side_scale))))
            top = int(torch.randint(0, height - crop_h + 1, (), device=frames.device).item())
            left = int(torch.randint(0, width - crop_w + 1, (), device=frames.device).item())
            return top, left, crop_h, crop_w

        ratio = tuple(float(v) for v in ratio)
        top, left, crop_h, crop_w = TF.RandomResizedCrop.get_params(frames[0], scale=scale, ratio=ratio)
        return int(top), int(left), int(crop_h), int(crop_w)

    @staticmethod
    def _apply_resized_crop(
        frames: torch.Tensor,
        crop: tuple[int, int, int, int],
        *,
        output_size: tuple[int, int],
        interpolation: F.InterpolationMode,
        antialias: bool,
    ) -> torch.Tensor:
        top, left, crop_h, crop_w = crop
        return F.resized_crop(
            frames,
            top=top,
            left=left,
            height=crop_h,
            width=crop_w,
            size=list(output_size),
            interpolation=interpolation,
            antialias=antialias,
        )

    def _apply_random_resized_crop(self, frames: torch.Tensor) -> torch.Tensor:
        crop = self._sample_random_resized_crop(frames)
        if crop is None:
            return frames
        return self._apply_resized_crop(
            frames,
            crop,
            output_size=(int(frames.shape[-2]), int(frames.shape[-1])),
            interpolation=F.InterpolationMode.BILINEAR,
            antialias=True,
        )

    def _sample_rotate_angle(self, frames: torch.Tensor) -> float | None:
        cfg = self.rotate
        if not cfg:
            return None
        degrees = cfg.get("degrees", 5.0)
        if isinstance(degrees, (list, tuple)):
            return self._uniform(
                frames.device, float(degrees[0]), float(degrees[1])
            )
        max_degrees = float(degrees)
        return self._uniform(frames.device, -max_degrees, max_degrees)

    def _apply_rotate(
        self, frames: torch.Tensor, *, angle: float | None = None
    ) -> torch.Tensor:
        if angle is None:
            angle = self._sample_rotate_angle(frames)
        if angle is None:
            return frames
        cfg = self.rotate
        fill = cfg.get("fill", "mean")
        if fill == "mean":
            fill = float(frames.mean().item())
        return F.rotate(
            frames,
            angle=float(angle),
            interpolation=F.InterpolationMode.BILINEAR,
            fill=fill,
        )

    def _apply_gaussian_noise(self, frames: torch.Tensor) -> torch.Tensor:
        cfg = self.gaussian_noise
        if not cfg:
            return frames
        std = float(cfg.get("std", 0.01))
        noise = torch.randn((1,) + tuple(frames.shape[1:]), device=frames.device, dtype=frames.dtype) * std
        return frames + noise

    @staticmethod
    def _validate_input_range(frames: torch.Tensor) -> None:
        min_value = float(frames.min().item())
        max_value = float(frames.max().item())
        eps = 1e-6
        if min_value < -eps or max_value > 1.0 + eps:
            raise ValueError(
                "`VideoAugmentation` expects input frames in [0, 1] before augmentation, "
                f"got min={min_value:.6f}, max={max_value:.6f}."
            )

    def _augment_frames(self, frames: torch.Tensor) -> torch.Tensor:
        self._validate_input_range(frames)
        aug_type = self._sample_augment_type()
        if aug_type in {"color_only", "both"}:
            frames = self._apply_color_jitter(frames)
            frames = self._apply_gamma(frames)
            frames = self._apply_exposure(frames)
        if aug_type in {"corrupt_only", "both"}:
            frames = self._apply_gaussian_noise(frames)
        frames = self._apply_random_resized_crop(frames)
        frames = self._apply_rotate(frames)
        return frames.clamp(0.0, 1.0)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.ndim == 5:
            if not torch.is_floating_point(frames):
                raise TypeError(f"`VideoAugmentation` expects floating frames, got {frames.dtype}")
            if self._rand(torch.device("cpu")).item() >= self.p:
                return frames
            augmented = frames.clone()
            for cam_idx in range(frames.shape[0]):
                augmented[cam_idx] = self._augment_frames(frames[cam_idx])
            return augmented

        squeeze_time = False
        if frames.ndim == 3:
            frames = frames.unsqueeze(0)
            squeeze_time = True
        if frames.ndim != 4:
            raise ValueError(f"`VideoAugmentation` expects [T,C,H,W], got {tuple(frames.shape)}")
        if not torch.is_floating_point(frames):
            raise TypeError(f"`VideoAugmentation` expects floating frames, got {frames.dtype}")
        if self._rand(torch.device("cpu")).item() >= self.p:
            return frames.squeeze(0) if squeeze_time else frames

        frames = self._augment_frames(frames)
        return frames.squeeze(0) if squeeze_time else frames

    def forward_geometry_aligned(
        self,
        frames: torch.Tensor,
        *,
        masks: torch.Tensor | None = None,
        camera_intrinsics_cv: torch.Tensor | None = None,
        camera_image_size: torch.Tensor | None = None,
        pseudo_depth: torch.Tensor | None = None,
        temporal_masks: torch.Tensor | None = None,
        temporal_camera_intrinsics_cv: torch.Tensor | None = None,
        temporal_camera_image_size: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Augment RGB and geometric labels with one transform per camera."""

        if not self.geometry_consistent_spatial:
            raise ValueError(
                "Geometry-aligned spatial augmentation is disabled. Set "
                "video_augmentation.geometry_consistent_spatial=true explicitly."
            )
        if frames.ndim != 5:
            raise ValueError(
                "Geometry-aligned augmentation expects [camera,time,channel,height,width], "
                f"got {tuple(frames.shape)}."
            )
        if not torch.is_floating_point(frames):
            raise TypeError(f"Expected floating RGB frames, got {frames.dtype}.")
        self._validate_input_range(frames)

        cameras, steps, _, height, width = frames.shape
        if masks is not None and tuple(masks.shape) != (cameras, steps, 1, height, width):
            raise ValueError(
                "masks must be [camera,time,1,height,width] and align with RGB, "
                f"got {tuple(masks.shape)}."
            )
        temporal_candidates = None
        if temporal_masks is not None:
            if (
                temporal_masks.ndim != 6
                or tuple(temporal_masks.shape[:2]) != (cameras, steps)
                or int(temporal_masks.shape[3]) != 1
                or tuple(temporal_masks.shape[-2:]) != (height, width)
            ):
                raise ValueError(
                    "temporal_masks must be [camera,time,candidate,1,height,width], "
                    f"got {tuple(temporal_masks.shape)}."
                )
            temporal_candidates = int(temporal_masks.shape[2])
        if camera_intrinsics_cv is not None:
            if camera_intrinsics_cv.shape not in {
                torch.Size((cameras, 3, 3)),
                torch.Size((cameras, steps, 3, 3)),
            }:
                raise ValueError(
                    "camera_intrinsics_cv must be [camera,3,3] or "
                    f"[camera,time,3,3], got {tuple(camera_intrinsics_cv.shape)}."
                )
            if camera_image_size is None:
                raise ValueError(
                    "camera_image_size is required when camera intrinsics are provided."
                )
        if camera_image_size is not None:
            expected_sizes = {(cameras, 2), (cameras, steps, 2)}
            if tuple(camera_image_size.shape) not in expected_sizes:
                raise ValueError(
                    "camera_image_size must be [camera,2] or [camera,time,2], "
                    f"got {tuple(camera_image_size.shape)}."
                )
            if not bool(
                (
                    camera_image_size
                    == torch.tensor(
                        [height, width],
                        device=camera_image_size.device,
                        dtype=camera_image_size.dtype,
                    )
                ).all()
            ):
                raise ValueError(
                    "camera_image_size must match RGB before aligned augmentation; "
                    f"expected {(height, width)}."
                )
        if temporal_camera_intrinsics_cv is not None:
            expected = (
                cameras,
                steps,
                temporal_candidates,
                3,
                3,
            )
            if temporal_candidates is None or tuple(
                temporal_camera_intrinsics_cv.shape
            ) != expected:
                raise ValueError(
                    "temporal_camera_intrinsics_cv must align with temporal "
                    f"masks as {expected}, got "
                    f"{tuple(temporal_camera_intrinsics_cv.shape)}."
                )
            if temporal_camera_image_size is None:
                raise ValueError(
                    "temporal_camera_image_size is required with temporal intrinsics."
                )
        if temporal_camera_image_size is not None:
            expected = (cameras, steps, temporal_candidates, 2)
            if temporal_candidates is None or tuple(
                temporal_camera_image_size.shape
            ) != expected:
                raise ValueError(
                    f"temporal_camera_image_size must be {expected}."
                )
            expected_hw = torch.tensor(
                [height, width],
                device=temporal_camera_image_size.device,
                dtype=temporal_camera_image_size.dtype,
            )
            if not bool((temporal_camera_image_size == expected_hw).all()):
                raise ValueError(
                    "temporal_camera_image_size must match RGB before augmentation."
                )
        if pseudo_depth is not None:
            if pseudo_depth.ndim != 4 or tuple(pseudo_depth.shape[:2]) != (cameras, steps):
                raise ValueError(
                    "pseudo_depth must be [camera,time,height,width], got "
                    f"{tuple(pseudo_depth.shape)}."
                )

        augmented = frames.clone()
        aligned_masks = None if masks is None else masks.clone()
        aligned_temporal_masks = (
            None if temporal_masks is None else temporal_masks.clone()
        )
        aligned_intrinsics = (
            None if camera_intrinsics_cv is None else camera_intrinsics_cv.clone()
        )
        aligned_depth = None if pseudo_depth is None else pseudo_depth.clone()
        aligned_temporal_intrinsics = (
            None
            if temporal_camera_intrinsics_cv is None
            else temporal_camera_intrinsics_cv.clone()
        )
        if self._rand(torch.device("cpu")).item() >= self.p:
            return {
                "frames": augmented,
                "masks": aligned_masks,
                "camera_intrinsics_cv": aligned_intrinsics,
                "camera_image_size": camera_image_size,
                "pseudo_depth": aligned_depth,
                "temporal_masks": aligned_temporal_masks,
                "temporal_camera_intrinsics_cv": aligned_temporal_intrinsics,
                "temporal_camera_image_size": temporal_camera_image_size,
            }

        for camera_index in range(cameras):
            camera_frames = frames[camera_index]
            augment_type = self._sample_augment_type()
            if augment_type in {"color_only", "both"}:
                camera_frames = self._apply_color_jitter(camera_frames)
                camera_frames = self._apply_gamma(camera_frames)
                camera_frames = self._apply_exposure(camera_frames)
            if augment_type in {"corrupt_only", "both"}:
                camera_frames = self._apply_gaussian_noise(camera_frames)

            crop = self._sample_random_resized_crop(camera_frames)
            if crop is not None:
                camera_frames = self._apply_resized_crop(
                    camera_frames,
                    crop,
                    output_size=(height, width),
                    interpolation=F.InterpolationMode.BILINEAR,
                    antialias=True,
                )
                if aligned_masks is not None:
                    aligned_masks[camera_index] = self._apply_resized_crop(
                        masks[camera_index].float(),
                        crop,
                        output_size=(height, width),
                        interpolation=F.InterpolationMode.NEAREST,
                        antialias=False,
                    ).to(dtype=masks.dtype)
                if aligned_temporal_masks is not None:
                    temporal_shape = temporal_masks[camera_index].shape
                    transformed = self._apply_resized_crop(
                        temporal_masks[camera_index]
                        .flatten(0, 1)
                        .float(),
                        crop,
                        output_size=(height, width),
                        interpolation=F.InterpolationMode.NEAREST,
                        antialias=False,
                    ).to(dtype=temporal_masks.dtype)
                    aligned_temporal_masks[camera_index] = transformed.reshape(
                        temporal_shape
                    )
                if aligned_intrinsics is not None:
                    top, left, crop_h, crop_w = crop
                    aligned_intrinsics[camera_index] = crop_resize_camera_intrinsics(
                        camera_intrinsics_cv[camera_index],
                        crop_top=top,
                        crop_left=left,
                        crop_height=crop_h,
                        crop_width=crop_w,
                        output_height=height,
                        output_width=width,
                    )
                if aligned_temporal_intrinsics is not None:
                    top, left, crop_h, crop_w = crop
                    aligned_temporal_intrinsics[camera_index] = (
                        crop_resize_camera_intrinsics(
                            temporal_camera_intrinsics_cv[camera_index],
                            crop_top=top,
                            crop_left=left,
                            crop_height=crop_h,
                            crop_width=crop_w,
                            output_height=height,
                            output_width=width,
                        )
                    )
                if aligned_depth is not None:
                    depth_h, depth_w = map(int, pseudo_depth.shape[-2:])
                    top, left, crop_h, crop_w = crop
                    depth_top = int(round(top * depth_h / height))
                    depth_left = int(round(left * depth_w / width))
                    depth_bottom = int(round((top + crop_h) * depth_h / height))
                    depth_right = int(round((left + crop_w) * depth_w / width))
                    depth_bottom = max(depth_top + 1, min(depth_h, depth_bottom))
                    depth_right = max(depth_left + 1, min(depth_w, depth_right))
                    depth_crop = (
                        min(depth_top, depth_h - 1),
                        min(depth_left, depth_w - 1),
                        depth_bottom - min(depth_top, depth_h - 1),
                        depth_right - min(depth_left, depth_w - 1),
                    )
                    depth_dtype = pseudo_depth.dtype
                    aligned_depth[camera_index] = self._apply_resized_crop(
                        pseudo_depth[camera_index].unsqueeze(1).float(),
                        depth_crop,
                        output_size=(depth_h, depth_w),
                        interpolation=F.InterpolationMode.BILINEAR,
                        antialias=True,
                    ).squeeze(1).to(dtype=depth_dtype)

            angle = self._sample_rotate_angle(camera_frames)
            if angle is not None:
                camera_frames = self._apply_rotate(camera_frames, angle=angle)
                if aligned_masks is not None:
                    aligned_masks[camera_index] = F.rotate(
                        aligned_masks[camera_index].float(),
                        angle=float(angle),
                        interpolation=F.InterpolationMode.NEAREST,
                        fill=0.0,
                    ).to(dtype=masks.dtype)
                if aligned_temporal_masks is not None:
                    temporal_shape = aligned_temporal_masks[
                        camera_index
                    ].shape
                    rotated = F.rotate(
                        aligned_temporal_masks[camera_index]
                        .flatten(0, 1)
                        .float(),
                        angle=float(angle),
                        interpolation=F.InterpolationMode.NEAREST,
                        fill=0.0,
                    ).to(dtype=temporal_masks.dtype)
                    aligned_temporal_masks[camera_index] = rotated.reshape(
                        temporal_shape
                    )
                if aligned_intrinsics is not None:
                    aligned_intrinsics[camera_index] = rotate_camera_intrinsics(
                        aligned_intrinsics[camera_index],
                        angle_degrees=float(angle),
                        image_height=height,
                        image_width=width,
                    )
                if aligned_temporal_intrinsics is not None:
                    aligned_temporal_intrinsics[camera_index] = (
                        rotate_camera_intrinsics(
                            aligned_temporal_intrinsics[camera_index],
                            angle_degrees=float(angle),
                            image_height=height,
                            image_width=width,
                        )
                    )
                if aligned_depth is not None:
                    depth_dtype = aligned_depth.dtype
                    aligned_depth[camera_index] = F.rotate(
                        aligned_depth[camera_index].unsqueeze(1).float(),
                        angle=float(angle),
                        interpolation=F.InterpolationMode.BILINEAR,
                        fill=0.0,
                    ).squeeze(1).to(dtype=depth_dtype)
            augmented[camera_index] = camera_frames.clamp(0.0, 1.0)

        return {
            "frames": augmented,
            "masks": aligned_masks,
            "camera_intrinsics_cv": aligned_intrinsics,
            "camera_image_size": camera_image_size,
            "pseudo_depth": aligned_depth,
            "temporal_masks": aligned_temporal_masks,
            "temporal_camera_intrinsics_cv": aligned_temporal_intrinsics,
            "temporal_camera_image_size": temporal_camera_image_size,
        }


class ConditionFrameAugmentation(VideoAugmentation):
    """Backward-compatible alias for older configs."""
