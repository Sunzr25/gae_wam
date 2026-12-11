"""View-layout helpers for target-centric feature extraction."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def split_flux2_mosaic_features(
    image_features: torch.Tensor,
    *,
    image_height: int,
    image_width: int,
    num_views: int,
    view_layout: str,
    output_size: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split flattened FLUX.2 image states back into camera feature maps."""

    if image_features.ndim != 3:
        raise ValueError(
            "`image_features` must be flattened [B,N,D], "
            f"got {tuple(image_features.shape)}."
        )
    image_height = int(image_height)
    image_width = int(image_width)
    num_views = int(num_views)
    if image_height <= 0 or image_width <= 0:
        raise ValueError(
            f"`image_height` and `image_width` must be positive, got "
            f"{image_height}x{image_width}."
        )
    if image_height % 16 or image_width % 16:
        raise ValueError(
            "FLUX.2 mosaic dimensions must be divisible by 16, got "
            f"{image_height}x{image_width}."
        )
    if num_views < 1:
        raise ValueError(f"`num_views` must be positive, got {num_views}.")

    token_height = image_height // 16
    token_width = image_width // 16
    expected_tokens = token_height * token_width
    if int(image_features.shape[1]) != expected_tokens:
        raise ValueError(
            "FLUX.2 feature length does not match the mosaic grid: "
            f"N={image_features.shape[1]} vs {token_height}x{token_width}."
        )

    feature_grid = image_features.reshape(
        image_features.shape[0],
        token_height,
        token_width,
        image_features.shape[-1],
    )
    layout = str(view_layout).strip().lower()
    crops: list[torch.Tensor]
    if num_views == 1:
        crops = [feature_grid]
    elif layout in {"horizontal", "libero", "libero_horizontal"}:
        if token_width % num_views:
            raise ValueError(
                f"Horizontal token width {token_width} is not divisible by {num_views} views."
            )
        crop_width = token_width // num_views
        crops = [
            feature_grid[:, :, index * crop_width : (index + 1) * crop_width]
            for index in range(num_views)
        ]
    elif layout in {"vertical", "stacked_vertical"}:
        if token_height % num_views:
            raise ValueError(
                f"Vertical token height {token_height} is not divisible by {num_views} views."
            )
        crop_height = token_height // num_views
        crops = [
            feature_grid[:, index * crop_height : (index + 1) * crop_height]
            for index in range(num_views)
        ]
    elif layout in {
        "robotwin",
        "robotwin_t",
        "compact_288x256",
        "legacy_384x320",
    }:
        if num_views != 3:
            raise ValueError(f"RoboTwin T-layout requires 3 views, got {num_views}.")
        if token_height % 3 or token_width % 2:
            raise ValueError(
                "RoboTwin T-layout expects a 2/3-height top view and two "
                f"1/3-height bottom views, got token grid {token_height}x{token_width}."
            )
        top_height = 2 * token_height // 3
        half_width = token_width // 2
        crops = [
            feature_grid[:, :top_height, :],
            feature_grid[:, top_height:, :half_width],
            feature_grid[:, top_height:, half_width:],
        ]
    else:
        raise ValueError(
            f"Unsupported target-module view layout {view_layout!r} for {num_views} views."
        )

    native_feature_sizes = torch.tensor(
        [[int(crop.shape[1]), int(crop.shape[2])] for crop in crops],
        device=image_features.device,
        dtype=torch.int64,
    ).unsqueeze(0).expand(image_features.shape[0], -1, -1)
    if output_size is None:
        target_height = max(int(crop.shape[1]) for crop in crops)
        target_width = max(int(crop.shape[2]) for crop in crops)
    else:
        target_height, target_width = (int(output_size[0]), int(output_size[1]))
        if target_height <= 0 or target_width <= 0:
            raise ValueError(f"`output_size` must be positive, got {output_size}.")

    resized = []
    for crop in crops:
        feature = crop.permute(0, 3, 1, 2)
        if tuple(feature.shape[-2:]) != (target_height, target_width):
            feature = F.interpolate(
                feature.float(),
                size=(target_height, target_width),
                mode="bilinear",
                align_corners=False,
            ).to(dtype=image_features.dtype)
        resized.append(feature.permute(0, 2, 3, 1))
    return torch.stack(resized, dim=1), native_feature_sizes


def merge_flux2_mosaic_feature_deltas(
    view_deltas: torch.Tensor,
    *,
    image_height: int,
    image_width: int,
    num_views: int,
    view_layout: str,
    native_feature_sizes: torch.Tensor,
) -> torch.Tensor:
    """Merge per-view residual maps into a flattened FLUX.2 mosaic."""

    if view_deltas.ndim != 5:
        raise ValueError(
            "`view_deltas` must be [B,V,H,W,D], got "
            f"{tuple(view_deltas.shape)}."
        )
    batch, views, _, _, channels = map(int, view_deltas.shape)
    image_height = int(image_height)
    image_width = int(image_width)
    num_views = int(num_views)
    if views != num_views:
        raise ValueError(
            f"view_deltas has V={views}, but num_views={num_views}."
        )
    if image_height <= 0 or image_width <= 0 or image_height % 16 or image_width % 16:
        raise ValueError(
            "FLUX.2 mosaic dimensions must be positive multiples of 16, got "
            f"{image_height}x{image_width}."
        )
    if native_feature_sizes.shape not in {
        (num_views, 2),
        (batch, num_views, 2),
    }:
        raise ValueError(
            "native_feature_sizes must be [V,2] or [B,V,2], got "
            f"{tuple(native_feature_sizes.shape)}."
        )
    if native_feature_sizes.ndim == 3:
        if not torch.equal(
            native_feature_sizes,
            native_feature_sizes[:1].expand_as(native_feature_sizes),
        ):
            raise ValueError(
                "Mosaic crop sizes must be identical across a batch."
            )
        native_sizes = native_feature_sizes[0]
    else:
        native_sizes = native_feature_sizes
    native_sizes = native_sizes.detach().to(device="cpu", dtype=torch.int64)

    token_height = image_height // 16
    token_width = image_width // 16
    layout = str(view_layout).strip().lower()
    slices: list[tuple[int, int, int, int]]
    if num_views == 1:
        slices = [(0, token_height, 0, token_width)]
    elif layout in {"horizontal", "libero", "libero_horizontal"}:
        if token_width % num_views:
            raise ValueError(
                f"Horizontal token width {token_width} is not divisible by {num_views}."
            )
        crop_width = token_width // num_views
        slices = [
            (0, token_height, index * crop_width, (index + 1) * crop_width)
            for index in range(num_views)
        ]
    elif layout in {"vertical", "stacked_vertical"}:
        if token_height % num_views:
            raise ValueError(
                f"Vertical token height {token_height} is not divisible by {num_views}."
            )
        crop_height = token_height // num_views
        slices = [
            (index * crop_height, (index + 1) * crop_height, 0, token_width)
            for index in range(num_views)
        ]
    elif layout in {
        "robotwin",
        "robotwin_t",
        "compact_288x256",
        "legacy_384x320",
    }:
        if num_views != 3 or token_height % 3 or token_width % 2:
            raise ValueError(
                "RoboTwin T-layout requires three views on a grid divisible "
                f"as H%3=W%2=0, got V={num_views}, {token_height}x{token_width}."
            )
        top_height = 2 * token_height // 3
        half_width = token_width // 2
        slices = [
            (0, top_height, 0, token_width),
            (top_height, token_height, 0, half_width),
            (top_height, token_height, half_width, token_width),
        ]
    else:
        raise ValueError(
            f"Unsupported target-module view layout {view_layout!r}."
        )

    mosaic = view_deltas.new_zeros(batch, token_height, token_width, channels)
    for index, (row_start, row_end, col_start, col_end) in enumerate(slices):
        expected_size = (row_end - row_start, col_end - col_start)
        recorded_size = tuple(int(value) for value in native_sizes[index].tolist())
        if recorded_size != expected_size:
            raise ValueError(
                f"native_feature_sizes[{index}]={recorded_size} does not match "
                f"the {layout} crop {expected_size}."
            )
        delta = view_deltas[:, index].permute(0, 3, 1, 2)
        if tuple(delta.shape[-2:]) != expected_size:
            delta = F.interpolate(
                delta.float(),
                size=expected_size,
                mode="bilinear",
                align_corners=False,
            ).to(dtype=view_deltas.dtype)
        mosaic[:, row_start:row_end, col_start:col_end] = delta.permute(
            0, 2, 3, 1
        )
    return mosaic.reshape(batch, token_height * token_width, channels)
