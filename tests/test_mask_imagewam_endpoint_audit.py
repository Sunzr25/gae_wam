import importlib.util
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/analysis/evaluate_mask_imagewam_endpoint.py"
SPEC = importlib.util.spec_from_file_location("mask_imagewam_endpoint_audit", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def test_region_error_uses_only_target_foreground_pixels():
    target = torch.zeros(3, 2, 2)
    prediction = target.clone()
    prediction[:, 0, 1] = 0.5
    prediction[:, 1, 1] = 1.0
    region = torch.tensor([[False, True], [False, False]])

    mae, rmse, pixels = AUDIT._rgb_region_error(prediction, target, region)

    assert pixels == 1
    assert mae == pytest.approx(0.5)
    assert rmse == pytest.approx(0.5)


def test_mask_overlap_handles_empty_masks_and_partial_overlap():
    empty = torch.zeros(2, 2, dtype=torch.bool)
    assert AUDIT._mask_overlap(empty, empty) == (1.0, 1.0)

    prediction = torch.tensor([[True, True], [False, False]])
    target = torch.tensor([[True, False], [False, False]])
    iou, dice = AUDIT._mask_overlap(prediction, target)
    assert iou == pytest.approx(0.5)
    assert dice == pytest.approx(2.0 / 3.0)


def test_select_indices_is_stable_and_rejects_duplicates():
    assert AUDIT._select_indices(10, indices=None, count=3, seed=7) == AUDIT._select_indices(
        10, indices=None, count=3, seed=7
    )
    with pytest.raises(ValueError, match="duplicates"):
        AUDIT._select_indices(10, indices="1,1", count=3, seed=7)


def test_single_process_audit_clears_stale_torchrun_environment(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "29500")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")

    removed = AUDIT._sanitize_single_process_environment()

    assert removed["WORLD_SIZE"] == "8"
    assert removed["RANK"] == "0"
    assert "WORLD_SIZE" not in AUDIT.os.environ
    assert "LOCAL_RANK" not in AUDIT.os.environ
    assert AUDIT.os.environ["CUDA_VISIBLE_DEVICES"] == "3"


def test_future_mask_contract_rejects_missing_or_invalid_endpoint_masks():
    with pytest.raises(ValueError, match="no usable mask_video/mask_valid"):
        AUDIT._required_future_mask({}, index=4)

    sample = {
        "mask_video": torch.full((1, 3, 2, 4, 4), -1.0),
        "mask_valid": torch.tensor([[True, False]]),
        "target_masks": torch.zeros(1, 1, 2, 1, 4, 4),
        "target_mask_valid": torch.tensor([[[True, False]]]),
    }
    with pytest.raises(ValueError, match="invalid future endpoint mask"):
        AUDIT._required_future_mask(sample, index=4)


def test_future_rgb_is_read_from_video_not_rendered_mask():
    sample = {
        "video": torch.zeros(1, 3, 2, 4, 4),
        "mask_video": torch.ones(1, 3, 2, 4, 4),
        "mask_valid": torch.ones(1, 2, dtype=torch.bool),
        "target_masks": torch.ones(1, 1, 2, 1, 4, 4),
        "target_mask_valid": torch.ones(1, 1, 2, dtype=torch.bool),
    }
    sample["video"][0, :, -1] = 0.25

    target_rgb = AUDIT._required_future_rgb(sample, index=3)
    target_mask, pixel_valid = AUDIT._required_future_mask(sample, index=3)

    torch.testing.assert_close(target_rgb, torch.full((3, 4, 4), 0.25))
    assert bool(target_mask.all())
    assert bool(pixel_valid.all())


def test_invalid_camera_is_excluded_from_future_mask_overlap():
    sample = {
        "mask_video": torch.ones(1, 3, 2, 4, 8),
        "mask_valid": torch.ones(1, 2, dtype=torch.bool),
        "target_masks": torch.ones(1, 2, 2, 1, 4, 4),
        "target_mask_valid": torch.tensor([[[True, True], [True, False]]]),
    }
    target, pixel_valid = AUDIT._required_future_mask(sample, index=8)
    prediction = torch.ones(4, 8, dtype=torch.bool)
    prediction[:, 4:] = False

    assert bool(pixel_valid[:, :4].all())
    assert not bool(pixel_valid[:, 4:].any())
    assert AUDIT._mask_overlap(prediction, target, pixel_valid) == (1.0, 1.0)


@pytest.mark.parametrize("canvas_shape", [(288, 256), (384, 320)])
def test_robotwin_t_layout_preserves_per_camera_future_mask_validity(canvas_shape):
    height, width = canvas_shape
    sample = {
        "mask_video": torch.ones(1, 3, 2, height, width),
        "mask_valid": torch.ones(1, 2, dtype=torch.bool),


        "target_masks": torch.ones(1, 3, 2, 1, 240, 320),
        "target_mask_valid": torch.tensor(
            [[[True, True], [True, False], [True, True]]]
        ),
    }

    target, pixel_valid = AUDIT._required_future_mask(sample, index=233)

    top_height = 2 * height // 3
    half_width = width // 2
    assert target.shape == (height, width)
    assert pixel_valid.shape == (height, width)
    assert bool(pixel_valid[:top_height].all())
    assert not bool(pixel_valid[top_height:, :half_width].any())
    assert bool(pixel_valid[top_height:, half_width:].all())


def test_unknown_three_camera_future_mask_layout_still_fails_closed():
    sample = {
        "mask_video": torch.ones(1, 3, 2, 300, 300),
        "mask_valid": torch.ones(1, 2, dtype=torch.bool),
        "target_masks": torch.ones(1, 3, 2, 1, 240, 320),
        "target_mask_valid": torch.ones(1, 3, 2, dtype=torch.bool),
    }

    with pytest.raises(ValueError, match="camera validity layout cannot be inferred"):
        AUDIT._required_future_mask(sample, index=17)


def test_future_geometry_inputs_select_endpoint_and_infer_horizontal_layout():
    sample = {
        "target_masks": torch.ones(1, 2, 2, 1, 4, 4),
        "target_mask_valid": torch.ones(1, 2, 2, dtype=torch.bool),
        "target_mask_confidence": torch.ones(1, 2, 2),
        "camera_intrinsics_cv": torch.eye(3).reshape(1, 1, 1, 3, 3).expand(1, 2, 2, 3, 3),
        "world_to_camera_cv": torch.eye(4).reshape(1, 1, 1, 4, 4).expand(1, 2, 2, 4, 4),
        "camera_image_size": torch.tensor([4, 4]).reshape(1, 1, 1, 2).expand(1, 2, 2, 2),
        "view_valid": torch.ones(1, 2, 2, dtype=torch.bool),
    }

    selected = AUDIT._future_geometry_inputs(
        sample, index=3, mosaic_shape=(4, 8), required=True
    )

    assert selected is not None
    assert selected["layout"] == "horizontal"
    assert selected["target_masks"].shape == (2, 1, 4, 4)
    assert selected["intrinsics"].shape == (2, 3, 3)


def test_future_geometry_auto_skips_missing_but_required_fails():
    assert AUDIT._future_geometry_inputs(
        {}, index=2, mosaic_shape=(4, 8), required=False
    ) is None
    with pytest.raises(ValueError, match="lacks calibrated geometry fields"):
        AUDIT._future_geometry_inputs(
            {}, index=2, mosaic_shape=(4, 8), required=True
        )


def test_evaluation_sidecars_are_attached_to_train_and_explicit_val(tmp_path):
    mask_root = tmp_path / "masks"
    geometry_root = tmp_path / "geometry"
    cfg = OmegaConf.create(
        {
            "data": {
                "train": {"processor": {"_target_": "fake.Processor"}},
                "val": {"processor": {"_target_": "fake.Processor"}},
            },
            "model": {"mask_enabled": False},
        }
    )

    result = AUDIT._attach_evaluation_sidecars(
        cfg,
        mask_sidecar_dir=mask_root,
        geometry_sidecar_dir=geometry_root,
    )

    for split in ("train", "val"):
        processor = result.data[split].processor
        assert processor.mask_sidecar_dir == str(mask_root.resolve())
        assert processor.mask_required is True
        assert processor.mask_sidecar_format == "packed_frames_subset_v1"
        assert processor.sidecar_index_key == "index"
        assert processor.geometry_sidecar_dir == str(geometry_root.resolve())
        assert processor.geometry_required is True
    assert result.model.mask_enabled is False
