from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra


CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"


def _compose_model():
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_ROOT)):
        return compose(
            config_name="train",
            overrides=["model=target3d_v51_residual_imagewam_flux2_klein_4b"],
        )


def _compose_v52_contract():
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_ROOT)):
        return compose(
            config_name="train",
            overrides=[
                "model=target3d_v51_residual_imagewam_flux2_klein_4b",
                "model.target_module."
                "target_action_conditional_minus_null_enabled=true",
                "model.target_module."
                "target_action_detach_target_condition=true",
            ],
        )


def test_v51_uses_current_only_independent_residual_contract():
    cfg = _compose_model()
    module = cfg.model.target_module

    assert module.target_action_residual_enabled is True
    assert module.target_action_mode == "current"
    assert module.target_action_residual_hidden_dim == 256
    assert module.target_action_residual_num_layers == 2
    assert module.target_action_residual_num_heads == 4
    assert module.target_action_residual_cap_fraction == 0.05
    assert module.target_action_conditional_minus_null_enabled is False
    assert module.target_action_detach_target_condition is False
    assert module.target_action_global_masked_mean_enabled is False
    assert module.target_geometry_global_masked_mean_enabled is False
    assert module.joint_stream_global_masked_mean_enabled is False
    assert module.target_action_utility_enabled is True
    assert module.target_action_utility_runtime_gate_enabled is False
    assert module.target_kv_enabled is False
    assert module.target_film_enabled is False
    assert module.joint_stream_runtime_enabled is False
    assert module.joint_stream_detach_current_condition is True


def test_v51_isolates_rng_and_disables_superseded_action_losses():
    cfg = _compose_model()
    module = cfg.model.target_module

    assert module.target_rng_isolation_enabled is True
    assert module.target_rng_seed == cfg.seed
    assert module.utilization_shuffle_every == 0
    assert module.utilization_shuffle_weight == 0.0
    assert module.safe_bypass_enabled is False
    assert module.utilization_decode_weight == 0.0
    assert module.target_action_high_teacher_min == 0.60
    assert module.target_action_low_teacher_max == 0.25
    assert module.target_action_shuffled_every == 2


def test_v52_structural_contract_can_be_enabled_without_schema_extension():
    cfg = _compose_v52_contract()
    module = cfg.model.target_module

    assert module.target_action_conditional_minus_null_enabled is True
    assert module.target_action_detach_target_condition is True


def test_v53_global_masked_mean_can_be_enabled_without_schema_extension():
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_ROOT)):
        cfg = compose(
            config_name="train",
            overrides=[
                "model=target3d_v51_residual_imagewam_flux2_klein_4b",
                "model.target_module."
                "target_action_global_masked_mean_enabled=true",
            ],
        )
    assert cfg.model.target_module.target_action_global_masked_mean_enabled is True


def test_geometry_and_joint_global_means_are_independent_opt_ins():
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_ROOT)):
        cfg = compose(
            config_name="train",
            overrides=[
                "model=target3d_v51_residual_imagewam_flux2_klein_4b",
                "model.target_module."
                "target_geometry_global_masked_mean_enabled=true",
                "model.target_module."
                "joint_stream_global_masked_mean_enabled=true",
            ],
        )
    module = cfg.model.target_module
    assert module.target_geometry_global_masked_mean_enabled is True
    assert module.joint_stream_global_masked_mean_enabled is True
