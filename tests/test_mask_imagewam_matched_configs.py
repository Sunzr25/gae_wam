from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _compose(task: str):
    overrides = [
        f"task={task}",
        "data.train.dataset_dirs=[/tmp/spatial,/tmp/object,/tmp/goal,/tmp/ten]",
        "data.train.qwen_text_cache_dir=/tmp/qwen",
        "data.train.pretrained_norm_stats=/tmp/stats.json",
        "data.train.processor.mask_sidecar_dir=/tmp/masks",
        "data.train.processor.geometry_sidecar_dir=/tmp/geometry",
        "data.train.processor.geometry_required=true",
        "model.flux2_model_path=/tmp/flux.safetensors",
        "model.ae_model_path=/tmp/ae.safetensors",
    ]
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(config_name="train", overrides=overrides)
    OmegaConf.resolve(cfg)
    return cfg


def test_core_rgb_and_mask_arms_have_strict_matched_training_contract():
    rgb = _compose("libero_flux2_klein_4b_mask_matched_rgb_smoke_imagewam")
    mask = _compose("libero_flux2_klein_4b_mask_matched_full_smoke_imagewam")

    for key in (
        "batch_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "action_learning_rate",
        "video_learning_rate",
        "proprio_learning_rate",
        "weight_decay",
        "warmup_steps",
        "max_steps",
        "seed",
    ):
        assert rgb[key] == mask[key], key
    for key in (
        "dataset_dirs",
        "qwen_text_cache_dir",
        "pretrained_norm_stats",
        "val_set_proportion",
        "val_split_level",
        "video_size",
        "concat_multi_camera",
    ):
        assert rgb.data.train[key] == mask.data.train[key], key
    assert OmegaConf.to_container(
        rgb.data.train.video_augmentation, resolve=True
    ) == OmegaConf.to_container(mask.data.train.video_augmentation, resolve=True)
    assert not bool(rgb.model.get("mask_enabled", False))
    assert bool(mask.model.mask_enabled)
    assert float(mask.model.mask_dropout_prob) == 0.5
    assert float(rgb.model.loss.lambda_video) == float(mask.model.loss.lambda_video)
    assert float(rgb.model.loss.lambda_action) == float(mask.model.loss.lambda_action)


def test_future_mask_only_is_explicit_optional_control():
    future = _compose("libero_flux2_klein_4b_mask_matched_future_smoke_imagewam")
    assert bool(future.model.mask_enabled)
    assert float(future.model.mask_dropout_prob) == 1.0
    assert float(future.model.loss.lambda_mask) > 0.0


def test_geoalign_arm_changes_only_training_auxiliary_on_top_of_mask_arm():
    mask = _compose("libero_flux2_klein_4b_mask_matched_full_smoke_imagewam")
    geoalign = _compose("libero_flux2_klein_4b_mask_geoalign_smoke_imagewam")

    for key in (
        "batch_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "action_learning_rate",
        "video_learning_rate",
        "proprio_learning_rate",
        "weight_decay",
        "warmup_steps",
        "max_steps",
        "seed",
    ):
        assert mask[key] == geoalign[key], key
    for key in (
        "dataset_dirs",
        "qwen_text_cache_dir",
        "pretrained_norm_stats",
        "val_set_proportion",
        "val_split_level",
        "video_size",
        "concat_multi_camera",
    ):
        assert mask.data.train[key] == geoalign.data.train[key], key
    assert OmegaConf.to_container(
        mask.data.train.video_augmentation, resolve=True
    ) == OmegaConf.to_container(
        geoalign.data.train.video_augmentation, resolve=True
    )
    assert bool(mask.model.mask_enabled) and bool(geoalign.model.mask_enabled)
    assert float(mask.model.mask_dropout_prob) == float(
        geoalign.model.mask_dropout_prob
    )
    assert OmegaConf.to_container(mask.model.loss, resolve=True) == (
        OmegaConf.to_container(geoalign.model.loss, resolve=True)
    )
    assert "geometry_alignment" not in mask.model
    assert bool(geoalign.model.geometry_alignment.enabled)
