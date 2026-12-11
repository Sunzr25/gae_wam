from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf


CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"


def _compose(task: str):
    GlobalHydra.instance().clear()
    overrides = [f"task={task}", "data.train.qwen_text_cache_dir=/tmp/qwen"]
    if "target3d" in task:
        overrides.extend(
            (
                "data.train.processor.mask_sidecar_dir=/tmp/masks",
                "data.train.processor.geometry_sidecar_dir=/tmp/geometry",
            )
        )
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_ROOT)):
        return compose(config_name="train", overrides=overrides)


def _resolved(cfg, key: str):
    value = OmegaConf.select(cfg, key)
    return OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value


def test_robotwin_target3d_and_matched_base_share_training_contract():
    target = _compose("robotwin_flux2_klein_4b_target3d_clean_imagewam")
    base = _compose("robotwin_flux2_klein_4b_matched_clean_imagewam")
    shared_keys = (
        "data.train.num_frames",
        "data.train.video_size",
        "data.train.robotwin_camera_layout",
        "data.train.episode_index_filter",
        "batch_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "max_steps",
    )
    for key in shared_keys:
        assert _resolved(target, key) == _resolved(base, key)
    assert target.data.train.num_frames == 17
    assert list(target.data.train.video_size) == [288, 256]
    assert target.data.train.robotwin_camera_layout == "compact_288x256"
    assert target.data.train.video_augmentation.random_resized_crop is None
    assert target.data.train.video_augmentation.rotate is None
    assert base.data.train.video_augmentation.random_resized_crop is None
    assert base.data.train.video_augmentation.rotate is None


def test_robotwin_target3d_uses_sparse_global_sidecars_and_dual_anchors():
    target = _compose("robotwin_flux2_klein_4b_target3d_clean_imagewam")
    assert target.data.train.processor.sidecar_index_key == "index"
    assert target.data.train.processor.mask_sidecar_format == "packed_frames_subset_v1"
    assert target.model.target_module.enabled is True
    assert target.model.target_module.num_agent_anchors == 2
    assert target.model.target_module.require_agent_position is True


def test_joint_target3d_v5_keeps_endpoint_contract_and_three_view_capacity():
    target = _compose(
        "robotwin_flux2_klein_4b_target3d_v5_joint_clean_imagewam"
    )
    module = target.model.target_module
    assert module.joint_target3d_stream_enabled is True
    assert module.predict_future_tokens is False
    assert module.runtime_predict_future_tokens is False
    assert module.max_views == 3
    assert module.num_agent_anchors == 2
    assert target.data.train.endpoint_frames_only is True
    assert target.data.train.processor.mask_required is True
    assert target.data.train.processor.geometry_required is True


def test_robotwin_v51_keeps_global_masked_mean_disabled_for_gas8():
    target = _compose(
        "robotwin_flux2_klein_4b_target3d_v51_residual_clean_imagewam"
    )
    assert target.gradient_accumulation_steps == 8
    assert (
        target.model.target_module.target_action_global_masked_mean_enabled
        is False
    )
    assert (
        target.model.target_module.target_geometry_global_masked_mean_enabled
        is False
    )
    assert (
        target.model.target_module.joint_stream_global_masked_mean_enabled
        is False
    )
