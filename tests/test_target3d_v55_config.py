from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from scripts.analysis.audit_target3d_v55_config import audit


CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"


def _compose(task: str, *, satisfy_required_paths: bool = True):
    GlobalHydra.instance().clear()
    overrides = [f"task={task}"]
    if satisfy_required_paths:
        overrides.extend(
            (
                "data.train.qwen_text_cache_dir=/tmp/qwen",
                "data.train.processor.mask_sidecar_dir=/tmp/masks",
                "data.train.processor.geometry_sidecar_dir=/tmp/geometry",
            )
        )
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_ROOT)):
        return compose(config_name="train", overrides=overrides)


def _assert_shared_v55_contract(cfg) -> None:
    target = cfg.model.target_module
    assert target.target_action_interface == "explicit_xyz_late_adapter_v1"
    assert target.target_action_xyz_adapter_enabled is True
    assert target.target_action_xyz_reference_frame == "agent_relative_world_xyz"
    assert target.target_action_xyz_use_target_tokens is False
    assert target.target_action_residual_enabled is False
    assert target.target_action_conditional_minus_null_enabled is False
    assert target.target_action_geometry_contrast_enabled is False
    assert target.target_kv_enabled is False
    assert target.target_film_enabled is False
    assert target.target_action_residual_cap_fraction == 0.05

    assert target.target_action_supervision_scope == "geometry_valid"
    assert target.target_action_xyz_continuous_quality_enabled is True
    assert target.target_action_xyz_quality_floor == 0.25
    assert target.target_action_xyz_fit_weight == 1.0
    assert target.target_action_xyz_on_weight == 0.25
    assert target.target_action_xyz_pair_ranking_weight == 0.25
    assert target.target_action_xyz_local_reference_weight == 0.10
    assert target.target_action_shuffled_objective == "fallback"
    assert target.target_action_xyz_pair_ranking_enabled is True
    assert target.target_action_xyz_pair_ranking_wrong_stop_gradient is True
    assert target.target_action_xyz_local_reference_training_enabled is True
    assert list(target.target_action_xyz_local_reference_offsets_m) == [
        0.01,
        0.02,
        0.05,
    ]

    assert target.temporal_reference_mode == "fuse"
    assert target.temporal_state_augmentation_prob == 0.0
    assert target.temporal_bridge_curriculum_enabled is True
    assert target.temporal_curriculum_current_only_fraction == 0.15
    assert target.temporal_curriculum_both_valid_fraction == 0.20
    assert target.temporal_curriculum_bridge_fraction == 0.65
    assert target.temporal_history_confidence_enabled is True

    assert target.predict_future_tokens is False
    assert target.runtime_predict_future_tokens is False
    assert target.joint_target3d_stream_enabled is False
    assert target.joint_stream_runtime_enabled is False
    assert target.target_kv_pad_missing_future is False

    assert cfg.max_steps == 1000
    assert cfg.save_every == 1000
    assert cfg.eval_every == 0
    assert cfg.model.target_module.target_action_freeze_base is True
    assert cfg.model.target_module.target_action_freeze_target_condition is False
    assert cfg.resume is None
    assert cfg.target_component_resume is None
    assert cfg.wandb.enabled is False
    assert cfg.tensorboard.enabled is False


def test_libero_v55_explicit_xyz_smoke_contract() -> None:
    cfg = _compose(
        "libero_flux2_klein_4b_target3d_v55_xyz_adapter_warmstart_smoke_imagewam"
    )
    _assert_shared_v55_contract(cfg)
    target = cfg.model.target_module
    assert list(target.target_action_xyz_workspace_scale) == [0.5, 0.5, 0.5]
    assert cfg.gradient_accumulation_steps == 1
    assert target.target_action_xyz_global_weighted_mean_enabled is True
    assert target.target_geometry_global_masked_mean_enabled is True
    assert target.target_action_global_masked_mean_enabled is False


def test_robotwin_v55_explicit_dual_anchor_contract() -> None:
    cfg = _compose(
        "robotwin_flux2_klein_4b_target3d_v55_xyz_adapter_warmstart_smoke_imagewam"
    )
    _assert_shared_v55_contract(cfg)
    target = cfg.model.target_module
    assert cfg.model.action_dit_config.action_dim == 14
    assert target.num_agent_anchors == 2
    assert target.require_agent_position is True
    assert list(target.target_action_xyz_workspace_scale) == [0.8, 0.8, 0.8]
    assert list(target.target_action_xyz_action_anchor_index) == [0] * 7 + [1] * 7
    assert cfg.gradient_accumulation_steps == 8
    assert target.target_action_xyz_global_weighted_mean_enabled is False
    assert target.target_geometry_global_masked_mean_enabled is False
    assert target.joint_stream_global_masked_mean_enabled is False


def test_robotwin_v55_task_keeps_required_sidecars_fail_closed() -> None:
    cfg = _compose(
        "robotwin_flux2_klein_4b_target3d_v55_xyz_adapter_warmstart_smoke_imagewam",
        satisfy_required_paths=False,
    )
    train = cfg.data.train
    assert OmegaConf.is_missing(train, "qwen_text_cache_dir")
    assert OmegaConf.is_missing(train.processor, "mask_sidecar_dir")
    assert OmegaConf.is_missing(train.processor, "geometry_sidecar_dir")
    assert train.processor.mask_required is True
    assert train.processor.geometry_required is True
    assert train.endpoint_frames_only is True


def test_v54_historical_configs_keep_the_old_residual_interface() -> None:


    cfg = _compose(
        "libero_flux2_klein_4b_target3d_v54_geometry_contrast_warmstart_smoke_imagewam"
    )
    target = cfg.model.target_module
    assert target.target_action_residual_enabled is True
    assert target.target_action_conditional_minus_null_enabled is True
    assert target.target_action_geometry_contrast_enabled is True
    assert OmegaConf.select(target, "target_action_xyz_adapter_enabled") is None


def test_v55_resolved_config_audit_accepts_controlled_warmstarts(
    tmp_path: Path,
) -> None:
    cfg = _compose(
        "libero_flux2_klein_4b_target3d_v55_xyz_adapter_warmstart_smoke_imagewam"
    )
    base = tmp_path / "base.pt"
    target = tmp_path / "target.pt"
    base.write_bytes(b"base")
    target.write_bytes(b"target")
    cfg.resume = str(base)
    cfg.target_component_resume = str(target)
    candidate = tmp_path / "config.yaml"
    candidate.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")
    reference_cfg = _compose(
        "libero_flux2_klein_4b_target3d_v54_geometry_contrast_warmstart_smoke_imagewam"
    )
    reference_cfg.resume = str(base)
    reference_cfg.target_component_resume = str(tmp_path / "v54_target.pt")
    reference = tmp_path / "v54_config.yaml"
    reference.write_text(
        OmegaConf.to_yaml(reference_cfg, resolve=True), encoding="utf-8"
    )

    report = audit(
        reference_path=reference,
        candidate_path=candidate,
        expected_base_checkpoint=base,
        expected_target_checkpoint=target,
    )
    assert report["status"] == "PASS"
    assert report["reference_config"] == str(reference.resolve())
    assert report["required_flag_enabled"] is True
    assert report["required_flag_transition_valid"] is True
    assert report["unexpected_differences"] == []


def test_v55_resolved_config_audit_rejects_non_transitioning_reference(
    tmp_path: Path,
) -> None:
    cfg = _compose(
        "libero_flux2_klein_4b_target3d_v55_xyz_adapter_warmstart_smoke_imagewam"
    )
    base = tmp_path / "base.pt"
    target = tmp_path / "target.pt"
    base.write_bytes(b"base")
    target.write_bytes(b"target")
    cfg.resume = str(base)
    cfg.target_component_resume = str(target)
    candidate = tmp_path / "candidate.yaml"
    candidate.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")
    reference = tmp_path / "already_v55.yaml"
    reference.write_text(
        OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8"
    )

    report = audit(
        reference_path=reference,
        candidate_path=candidate,
        expected_base_checkpoint=base,
        expected_target_checkpoint=target,
    )

    assert report["status"] == "FAIL"
    assert report["required_flag_enabled"] is True
    assert report["required_flag_transition_valid"] is False
    assert report["violations"]
    assert report["unexpected_differences"] == []


def test_v55_resolved_config_audit_rejects_unrelated_geometry_change(
    tmp_path: Path,
) -> None:
    candidate_cfg = _compose(
        "libero_flux2_klein_4b_target3d_v55_xyz_adapter_warmstart_smoke_imagewam"
    )
    reference_cfg = _compose(
        "libero_flux2_klein_4b_target3d_v54_geometry_contrast_warmstart_smoke_imagewam"
    )
    base = tmp_path / "base.pt"
    target = tmp_path / "target.pt"
    base.write_bytes(b"base")
    target.write_bytes(b"target")
    candidate_cfg.resume = str(base)
    candidate_cfg.target_component_resume = str(target)
    reference_cfg.resume = str(base)
    reference_cfg.target_component_resume = str(tmp_path / "v54_target.pt")
    candidate_cfg.model.target_module.total_trust_radius = 0.123

    candidate = tmp_path / "candidate.yaml"
    reference = tmp_path / "reference.yaml"
    candidate.write_text(
        OmegaConf.to_yaml(candidate_cfg, resolve=True), encoding="utf-8"
    )
    reference.write_text(
        OmegaConf.to_yaml(reference_cfg, resolve=True), encoding="utf-8"
    )
    report = audit(
        reference_path=reference,
        candidate_path=candidate,
        expected_base_checkpoint=base,
        expected_target_checkpoint=target,
    )

    assert report["status"] == "FAIL"
    assert [
        item["path"] for item in report["unexpected_differences"]
    ] == ["model.target_module.total_trust_radius"]
