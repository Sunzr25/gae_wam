from pathlib import Path

from hydra import compose, initialize_config_dir


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_libero_mask_geoalign_smoke_contract_is_training_only_and_calibrated():
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(
            config_name="train",
            overrides=["task=libero_flux2_klein_4b_mask_geoalign_smoke_imagewam"],
        )

    assert cfg.model.mask_enabled is True
    assert cfg.model.geometry_alignment.enabled is True
    assert (
        cfg.model.geometry_alignment.teacher_type
        == "mask_visual_hull_fourier_v1"
    )
    assert cfg.model.geometry_alignment.capture_block_type == "single"
    assert cfg.model.geometry_alignment.capture_layer == 9
    assert cfg.model.geometry_alignment.num_points == 8
    assert cfg.model.geometry_alignment.ray_seeds == 16
    assert cfg.model.geometry_alignment.global_weighted_mean_enabled is True
    assert cfg.model.geometry_alignment.loss_weight == 0.02
    assert cfg.data.train.processor.mask_required is True
    assert cfg.data.train.processor.geometry_required is True
    assert cfg.max_steps == 500
    assert cfg.batch_size == 8
    assert cfg.geometry_alignment_learning_rate == 1.0e-4


def test_baseline_model_has_no_geometry_alignment_branch():
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(
            config_name="train",
            overrides=["task=libero_flux2_klein_4b_mask_matched_rgb_smoke_imagewam"],
        )
    assert "geometry_alignment" not in cfg.model
