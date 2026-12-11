import torch

from gae_wam.models.backbones.target_view_layout import split_flux2_mosaic_features


def _coordinate_features(height: int, width: int) -> torch.Tensor:
    rows = torch.arange(height, dtype=torch.float32)[:, None].expand(height, width)
    cols = torch.arange(width, dtype=torch.float32)[None, :].expand(height, width)
    return torch.stack([rows, cols], dim=-1).reshape(1, height * width, 2)


def test_split_horizontal_mosaic_features_preserves_camera_order():
    features = _coordinate_features(14, 28)
    views, native_sizes = split_flux2_mosaic_features(
        features,
        image_height=224,
        image_width=448,
        num_views=2,
        view_layout="horizontal",
    )

    assert views.shape == (1, 2, 14, 14, 2)
    assert native_sizes.tolist() == [[[14, 14], [14, 14]]]
    assert torch.equal(views[0, 0, :, :, 1], torch.arange(14).expand(14, 14))
    assert torch.equal(views[0, 1, :, :, 1], torch.arange(14, 28).expand(14, 14))


def test_split_robotwin_t_mosaic_features_resizes_wrist_views():
    features = _coordinate_features(24, 20)
    views, native_sizes = split_flux2_mosaic_features(
        features,
        image_height=384,
        image_width=320,
        num_views=3,
        view_layout="legacy_384x320",
    )

    assert views.shape == (1, 3, 16, 20, 2)
    assert native_sizes.tolist() == [[[16, 20], [8, 10], [8, 10]]]
    assert torch.allclose(views[0, 0], features.reshape(1, 24, 20, 2)[0, :16])
    assert float(views[0, 1, :, :, 1].max()) < 10.0
    assert float(views[0, 2, :, :, 1].min()) >= 10.0


def test_split_mosaic_features_rejects_wrong_token_count():
    features = torch.zeros(1, 10, 4)
    try:
        split_flux2_mosaic_features(
            features,
            image_height=224,
            image_width=448,
            num_views=2,
            view_layout="horizontal",
        )
    except ValueError as exc:
        assert "feature length" in str(exc)
    else:
        raise AssertionError("Expected a feature-grid shape error.")
