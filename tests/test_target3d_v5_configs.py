import json
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf


CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"
REPO_ROOT = CONFIG_ROOT.parent


def _compose(task, *extra_overrides):
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_ROOT)):
        return compose(
            config_name="train",
            overrides=[
                f"task={task}",
                "data.train.qwen_text_cache_dir=/tmp/qwen",
                "data.train.processor.mask_sidecar_dir=/tmp/masks",
                "data.train.processor.geometry_sidecar_dir=/tmp/geometry",
                *extra_overrides,
            ],
        )


def test_libero_v5_is_one_joint_run_with_padded_three_view_stream():
    cfg = _compose("libero_flux2_klein_4b_target3d_v5_joint_imagewam")
    module = cfg.model.target_module
    assert module.joint_target3d_stream_enabled is True
    assert module.max_views == 3
    assert module.predict_future_tokens is False
    assert module.runtime_predict_future_tokens is False
    assert module.target_kv_pad_missing_future is False
    assert cfg.data.train.endpoint_frames_only is True
    assert cfg.resume is None
    assert cfg.max_steps == 30000
    assert module.teacher_forcing_start_ratio == 0.0
    assert module.teacher_forcing_end_ratio == 0.0


def test_libero_and_robotwin_share_joint_stream_but_keep_workspace_contracts():
    libero = _compose("libero_flux2_klein_4b_target3d_v5_joint_imagewam")
    robotwin = _compose(
        "robotwin_flux2_klein_4b_target3d_v5_joint_clean_imagewam"
    )
    for cfg in (libero, robotwin):
        module = cfg.model.target_module
        assert module.joint_stream_teacher_method == "visual_hull"
        assert module.joint_stream_num_layers == 2
        assert module.joint_stream_runtime_enabled is True
        assert module.joint_stream_projection_distance_size == 32
        assert module.joint_stream_projection_distance_scale == 0.20
        assert set(module.joint_stream_loss_weights) == {
            "joint_flow",
            "joint_causal_state",
            "joint_token_state",
            "joint_confidence",
            "joint_uncertainty",
            "joint_future_mask_projection",
        }
    assert list(libero.model.target_module.workspace_center) == [-0.25, 0.0, 0.5]
    assert list(robotwin.model.target_module.workspace_center) == [0.0, 0.0, 0.75]
    assert robotwin.model.target_module.num_agent_anchors == 2


def test_v5_matched_base_is_strict_except_for_target3d_module_and_losses():
    target3d = _compose("libero_flux2_klein_4b_target3d_v5_joint_imagewam")
    control = _compose(
        "libero_flux2_klein_4b_target3d_v5_matched_base_imagewam"
    )


    assert OmegaConf.to_container(target3d.data, resolve=True) == OmegaConf.to_container(
        control.data, resolve=True
    )

    shared_training_keys = (
        "batch_size",
        "num_workers",
        "prefetch_factor",
        "persistent_workers",
        "lr_scheduler_type",
        "learning_rate",
        "action_learning_rate",
        "video_learning_rate",
        "proprio_learning_rate",
        "warmup_steps",
        "num_epochs",
        "max_steps",
        "gradient_accumulation_steps",
        "mixed_precision",
        "seed",
        "max_grad_norm",
        "weight_decay",
    )
    for key in shared_training_keys:
        assert OmegaConf.select(target3d, key) == OmegaConf.select(control, key), key

    target_model = OmegaConf.to_container(target3d.model, resolve=True)
    control_model = OmegaConf.to_container(control.model, resolve=True)
    assert isinstance(target_model, dict)
    assert isinstance(control_model, dict)
    assert "target_module" in target_model
    assert "target_module" not in control_model
    target_model.pop("target_module")
    assert target_model == control_model


def test_geometry_consistent_crop_configs_are_explicit_for_two_and_three_views():
    libero = _compose(
        "libero_flux2_klein_4b_target3d_v5_joint_imagewam",
        "data=libero_target3d_pair_geometry_aug",
    )
    robotwin = _compose(
        "robotwin_flux2_klein_4b_target3d_v5_joint_clean_imagewam",
        "data=robotwin_target3d_geometry_aug",
    )
    for cfg, expected_views in ((libero, 2), (robotwin, 3)):
        augmentation = cfg.data.train.video_augmentation
        assert augmentation.geometry_consistent_spatial is True
        assert list(augmentation.random_resized_crop.scale) == [0.96, 1.0]
        assert augmentation.random_resized_crop.ratio == "preserve"
        assert augmentation.rotate is None
        assert cfg.data.train.processor.num_output_cameras == expected_views


def test_deepspeed_configs_guard_gradients_before_the_internal_step():
    for name in ("ds_zero1_config.json", "ds_zero2_config.json"):
        with (REPO_ROOT / "scripts" / "ds_configs" / name).open() as handle:
            config = json.load(handle)
        assert config["gradient_clipping"] == "auto"
        assert config["bf16"]["enabled"] == "auto"
        assert config["bf16"]["check_grad_overflow"] is True


def test_v51_uses_protected_current_only_residual_and_isolated_rng():
    cfg = _compose("libero_flux2_klein_4b_target3d_v51_residual_imagewam")
    module = cfg.model.target_module

    assert module.target_action_residual_enabled is True
    assert module.target_action_mode == "current"
    assert module.target_kv_enabled is False
    assert module.target_film_enabled is False
    assert module.utilization_decoder_enabled is False
    assert module.joint_stream_runtime_enabled is False
    assert module.joint_stream_detach_current_condition is True
    assert module.detach_target_text_features is True
    assert module.target_rng_isolation_enabled is True
    assert module.target_rng_seed == cfg.seed == 42
    assert module.target_action_residual_cap_fraction == 0.05
    assert module.target_action_conditional_minus_null_enabled is False
    assert module.target_action_detach_target_condition is False
    assert module.target_action_global_masked_mean_enabled is False
    assert module.target_action_utility_runtime_gate_enabled is False
    assert cfg.target_action_learning_rate == 5e-5
    assert cfg.max_steps == 30000


def test_v51_proof_freezes_base_but_final_recipe_does_not():
    proof = _compose(
        "libero_flux2_klein_4b_target3d_v51_residual_proof_imagewam"
    )
    final = _compose("libero_flux2_klein_4b_target3d_v51_residual_imagewam")

    assert proof.model.target_module.target_action_freeze_base is True
    assert proof.max_steps == 5000
    assert proof.warmup_steps == 200
    assert OmegaConf.select(
        final, "model.target_module.target_action_freeze_base"
    ) is None


def test_v51_final_keeps_the_matched_imagewam_base_training_contract():
    method = _compose(
        "libero_flux2_klein_4b_target3d_v51_residual_imagewam"
    )
    control = _compose(
        "libero_flux2_klein_4b_target3d_v5_matched_base_imagewam"
    )

    assert OmegaConf.to_container(method.data, resolve=True) == OmegaConf.to_container(
        control.data, resolve=True
    )
    for key in (
        "batch_size",
        "num_workers",
        "prefetch_factor",
        "persistent_workers",
        "lr_scheduler_type",
        "learning_rate",
        "action_learning_rate",
        "video_learning_rate",
        "proprio_learning_rate",
        "warmup_steps",
        "num_epochs",
        "max_steps",
        "gradient_accumulation_steps",
        "mixed_precision",
        "seed",
        "max_grad_norm",
        "weight_decay",
    ):
        assert OmegaConf.select(method, key) == OmegaConf.select(control, key), key

    method_model = OmegaConf.to_container(method.model, resolve=True)
    control_model = OmegaConf.to_container(control.model, resolve=True)
    method_model.pop("target_module")
    assert method_model == control_model


def test_v51_robotwin_reuses_residual_with_14d_dual_arm_contract():
    cfg = _compose(
        "robotwin_flux2_klein_4b_target3d_v51_residual_clean_imagewam"
    )
    module = cfg.model.target_module

    assert cfg.model.action_dit_config.action_dim == 14
    assert module.num_agent_anchors == 2
    assert module.max_views == 3
    assert module.target_action_residual_enabled is True
    assert module.target_kv_enabled is False
    assert module.joint_stream_runtime_enabled is False
