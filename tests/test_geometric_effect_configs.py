from pathlib import Path

from hydra import compose, initialize_config_dir


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _compose(task):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        return compose(config_name="train", overrides=[f"task={task}"])


def test_robotwin_geoeffect_contract_is_training_only_and_3d_enabled():
    cfg = _compose(
        "robotwin_flux2_klein_4b_mask_geoeffect_clean_imagewam"
    )
    assert cfg.model.mask_enabled is True
    assert cfg.model.geometric_effect.enabled is True
    assert cfg.model.geometric_effect.teacher.max_views == 3
    assert cfg.model.geometric_effect.teacher.enable_3d is True
    assert (
        cfg.model.geometric_effect.alignment.architecture_version
        == "conditional_difference_rms_v1"
    )
    assert cfg.model.geometric_effect.alignment.detach_context is True
    assert cfg.model.geometric_effect.alignment.shuffled_action_weight == 0.0
    assert cfg.model.geometric_effect.loss_weight == 0.02
    assert cfg.data.train.processor.mask_required is True
    assert cfg.data.train.processor.geometry_required is True
    assert cfg.geometric_effect_learning_rate == 1.0e-4


def test_robotwin_2d_falsification_control_keeps_same_head_width_contract():
    cfg = _compose(
        "robotwin_flux2_klein_4b_mask_geoeffect_2d_clean_imagewam"
    )
    assert cfg.model.geometric_effect.enabled is True
    assert cfg.model.geometric_effect.teacher.max_views == 3
    assert cfg.model.geometric_effect.teacher.enable_3d is False
    assert cfg.model.geometric_effect.alignment.hidden_dim == 256


def test_primary_geoeffect_config_has_no_mask_prediction_and_keeps_2d_plus_3d():
    cfg = _compose(
        "robotwin_flux2_klein_4b_geoeffect_from_init_scaleup15_s15000_imagewam"
    )
    assert cfg.model.get("mask_enabled", False) is False
    assert cfg.model.geometric_effect.enabled is True
    assert cfg.model.geometric_effect.teacher.enable_3d is True
    assert cfg.data.train.processor.mask_required is True
    assert cfg.data.train.processor.geometry_required is True
    assert cfg.max_steps == 15000
    assert cfg.save_every == 2500
    assert cfg.resume is None


def test_libero_geoeffect_screen_is_mask_free_and_cycle_gated():
    baseline = _compose(
        "libero_flux2_klein_4b_geoeffect_screen_base_imagewam"
    )
    method = _compose("libero_flux2_klein_4b_geoeffect_screen_imagewam")
    control_2d = _compose(
        "libero_flux2_klein_4b_geoeffect_2d_screen_imagewam"
    )

    assert baseline.model.get("mask_enabled", False) is False
    assert not baseline.model.get("geometric_effect", {}).get(
        "enabled", False
    )
    assert method.model.get("mask_enabled", False) is False
    assert method.model.geometric_effect.enabled is True
    assert method.model.geometric_effect.teacher.enable_3d is True
    assert (
        method.model.geometric_effect.teacher.three_d_cycle_consistency_scale
        == 0.20
    )
    assert (
        method.model.geometric_effect.teacher.three_d_cycle_min_confidence
        == 0.10
    )
    assert control_2d.model.get("mask_enabled", False) is False
    assert control_2d.model.geometric_effect.teacher.enable_3d is False
    for cfg in (baseline, method, control_2d):
        assert cfg.data.train.processor.mask_required is True
        assert cfg.data.train.processor.geometry_required is True
        assert cfg.max_steps == 2500
        assert cfg.save_every == 2500


def test_libero_direct_alignment_is_teacher_free_and_from_matched_raw_init():
    baseline = _compose(
        "libero_flux2_klein_4b_target3d_v5_matched_base_imagewam"
    )
    direct = _compose(
        "libero_flux2_klein_4b_geoeffect_direct_from_init_imagewam"
    )

    for key in (
        "batch_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "action_learning_rate",
        "video_learning_rate",
        "proprio_learning_rate",
        "warmup_steps",
        "max_steps",
        "save_every",
        "weight_decay",
        "mixed_precision",
    ):
        assert direct[key] == baseline[key], key
    assert direct.resume is None
    assert direct.max_steps == 30000
    assert direct.batch_size == 6
    assert direct.model.get("mask_enabled", False) is False
    assert direct.model.geometric_effect.enabled is True
    assert direct.model.geometric_effect.supervision_mode == "direct_alignment"
    assert direct.model.geometric_effect.effect_dim == 12
    assert "teacher" not in direct.model.geometric_effect
    assert direct.model.geometric_effect.alignment.edit_weight == 0.0
    assert direct.model.geometric_effect.alignment.action_weight == 0.0
    assert direct.model.geometric_effect.alignment.agreement_weight == 0.5
    assert direct.data.train.processor.get("mask_required") is None
    assert direct.data.train.processor.get("geometry_required") is None
    assert direct.data.train.processor.get("mask_sidecar_dir") is None
    assert direct.data.train.processor.get("geometry_sidecar_dir") is None
    assert direct.data.train.video_augmentation.random_resized_crop is None
    assert direct.data.train.video_augmentation.rotate is None
