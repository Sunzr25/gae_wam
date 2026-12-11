from pathlib import Path

from hydra import compose, initialize_config_dir


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _compose(task: str):
    with initialize_config_dir(
        config_dir=str(CONFIG_DIR.resolve()), version_base=None
    ):
        return compose(config_name="train", overrides=[f"task={task}"])


def _assert_geometry_contrast_contract(config):
    target = config.model.target_module
    assert target.target_action_residual_enabled
    assert target.target_action_conditional_minus_null_enabled
    assert target.target_action_geometry_contrast_enabled
    assert target.target_action_require_triangulated_reference
    assert target.target_action_residual_math_version == "fp32_delta_v2"
    assert target.target_action_detach_target_condition
    assert target.refinement_input_normalization_enabled
    assert target.teacher_visual_hull_multi_point_enabled
    assert target.total_trust_radius == 0.05
    assert target.loss_weights.teacher_reference_set_matching == 0.01


    assert target.loss_weights.token_repulsion == 0.0
    assert target.target_action_supervision_scope == "geometry_valid"
    assert target.target_action_shuffled_objective == "fallback"
    assert target.target_action_counterfactual_decomposition_enabled
    assert target.target_action_local_reference_probe_enabled
    assert not target.target_action_utility_enabled
    assert not target.target_kv_enabled
    assert not target.target_film_enabled
    assert not target.joint_stream_runtime_enabled
    assert config.log_window_aggregation_enabled


def test_libero_v54_enables_exact_global_sparse_reductions():
    config = _compose(
        "libero_flux2_klein_4b_target3d_v54_geometry_contrast_imagewam"
    )
    _assert_geometry_contrast_contract(config)
    target = config.model.target_module
    assert config.gradient_accumulation_steps == 1
    assert target.target_action_global_masked_mean_enabled
    assert target.target_geometry_global_masked_mean_enabled
    assert target.joint_stream_global_masked_mean_enabled


def test_robotwin_v54_keeps_sparse_reductions_local_with_gas():
    config = _compose(
        "robotwin_flux2_klein_4b_target3d_v54_geometry_contrast_imagewam"
    )
    _assert_geometry_contrast_contract(config)
    target = config.model.target_module
    assert config.gradient_accumulation_steps > 1
    assert not target.target_action_global_masked_mean_enabled
    assert not target.target_geometry_global_masked_mean_enabled
    assert not target.joint_stream_global_masked_mean_enabled
    assert config.model.action_dit_config.action_dim == 14
    assert target.num_agent_anchors == 2
    assert target.require_agent_position
