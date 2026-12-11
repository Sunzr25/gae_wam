from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from scripts.analysis.resolve_target_action_checkpoint_contract import (
    ContractError,
    discover_run_config,
    resolve_contract,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
TASK = "libero_flux2_klein_4b_target3d_v51_residual_proof_imagewam"


def _checkpoint_run(tmp_path: Path, **updates) -> tuple[Path, Path]:
    run = tmp_path / "run"
    checkpoint = run / "checkpoints" / "weights" / "step_001000.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"small checkpoint fixture")
    target = {
        "enabled": True,
        "target_action_residual_enabled": True,
        "target_action_conditional_minus_null_enabled": True,
        "target_action_residual_hidden_dim": 256,
        "target_action_residual_num_layers": 2,
        "target_action_residual_num_heads": 4,
        "target_action_residual_cap_fraction": 0.05,
        "target_action_residual_base_rms_floor": 0.001,
        "num_tokens": 8,
        "token_dim": 256,
        "num_refine_layers": 2,
        "samples_per_view": 4,
        "total_trust_radius": 0.015,
        "rebuild_action_tokens": True,
        "action_geometry_embedding_enabled": True,
        "joint_stream_runtime_enabled": False,
        "target_kv_enabled": False,
        "target_film_enabled": False,
    }
    target.update(updates)
    config = run / "config.yaml"
    config.write_text(
        yaml.safe_dump({"model": {"target_module": target}}),
        encoding="utf-8",
    )
    return checkpoint, config


def test_contract_uses_nearest_run_config_without_loading_checkpoint(tmp_path: Path):
    checkpoint, config = _checkpoint_run(tmp_path)
    report = resolve_contract(
        checkpoint=checkpoint,
        run_config=None,
        runtime_config_dir=CONFIG_DIR,
        task=TASK,
    )
    assert report["run_config"] == str(config.resolve())
    assert (
        "model.target_module.target_action_conditional_minus_null_enabled=true"
        in report["hydra_overrides"]
    )


    assert (
        "~model.target_module.refinement_input_normalization_enabled"
        in report["hydra_overrides"]
    )
    assert "target_action_mode" not in report["actions"]
    assert report["checkpoint_component_contract"] == {
        "loading_policy": "strict",
        "required_components": [
            "target_geometry_module",
            "target_action_residual_expert",
        ],
        "source": "embedded target_module_config plus resolved run config",
    }


def test_contract_rejects_non_residual_only_checkpoint_run(tmp_path: Path):
    checkpoint, config = _checkpoint_run(tmp_path, target_kv_enabled=True)
    with pytest.raises(ContractError, match="incompatible with residual-only"):
        resolve_contract(
            checkpoint=checkpoint,
            run_config=config,
            runtime_config_dir=CONFIG_DIR,
            task=TASK,
        )


def test_contract_supports_v55_explicit_xyz_component(tmp_path: Path):
    checkpoint, config = _checkpoint_run(
        tmp_path,
        target_action_residual_enabled=False,
        target_action_interface="explicit_xyz_late_adapter_v1",
        target_action_xyz_adapter_enabled=True,
        target_action_xyz_use_target_tokens=False,
        target_action_xyz_reference_frame="agent_relative_world_xyz",
        target_action_xyz_adapter_dim=128,
        target_action_xyz_num_heads=4,
        target_action_xyz_workspace_scale=[0.5, 0.5, 0.5],
        target_action_xyz_coordinate_clip=4.0,
    )
    report = resolve_contract(
        checkpoint=checkpoint,
        run_config=config,
        runtime_config_dir=CONFIG_DIR,
        task=(
            "libero_flux2_klein_4b_target3d_v55_xyz_adapter_"
            "warmstart_smoke_imagewam"
        ),
    )
    assert report["action_interface"] == "explicit_xyz_late_adapter_v1"
    assert report["checkpoint_component_contract"]["required_components"] == [
        "target_geometry_module",
        "target_action_xyz_adapter",
    ]
    assert (
        "model.target_module.target_action_xyz_adapter_enabled=true"
        in report["hydra_overrides"]
    )


def test_contract_rejects_disabled_target_checkpoint_run(tmp_path: Path):
    checkpoint, config = _checkpoint_run(tmp_path, enabled=False)
    with pytest.raises(ContractError, match="enabled=False"):
        resolve_contract(
            checkpoint=checkpoint,
            run_config=config,
            runtime_config_dir=CONFIG_DIR,
            task=TASK,
        )


def test_contract_fails_closed_when_owning_config_is_missing(tmp_path: Path):
    checkpoint = tmp_path / "orphan" / "step.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"fixture")
    with pytest.raises(ContractError, match="cannot find.*config.yaml"):
        discover_run_config(checkpoint)


def test_contract_rejects_wrong_explicit_config_filename(tmp_path: Path):
    checkpoint, config = _checkpoint_run(tmp_path)
    renamed = config.with_name("resolved.yaml")
    config.rename(renamed)
    with pytest.raises(ContractError, match="must name.*config.yaml"):
        resolve_contract(
            checkpoint=checkpoint,
            run_config=renamed,
            runtime_config_dir=CONFIG_DIR,
            task=TASK,
        )


def test_contract_adds_new_checkpoint_behavior_key_with_hydra_plus(
    tmp_path: Path,
):
    checkpoint, _ = _checkpoint_run(
        tmp_path,
        target_action_residual_math_version="fp32_delta_v2",
        target_action_geometry_contrast_enabled=True,
        target_action_require_triangulated_reference=True,
        refinement_input_normalization_enabled=True,
    )

    report = resolve_contract(
        checkpoint=checkpoint,
        run_config=None,
        runtime_config_dir=CONFIG_DIR,
        task=TASK,
    )

    math_override = (
        "+model.target_module.target_action_residual_math_version="
        '"fp32_delta_v2"'
    )
    assert math_override in report["hydra_overrides"]
    assert (
        "model.target_module.target_action_geometry_contrast_enabled=true"
        in report["hydra_overrides"]
    )
    assert (
        "model.target_module.target_action_require_triangulated_reference=true"
        in report["hydra_overrides"]
    )


    from hydra import compose, initialize_config_dir

    with initialize_config_dir(
        config_dir=str(CONFIG_DIR.resolve()), version_base=None
    ):
        runtime = compose(
            config_name="train",
            overrides=[f"task={TASK}", *report["hydra_overrides"]],
        )
    assert (
        runtime.model.target_module.target_action_residual_math_version
        == "fp32_delta_v2"
    )
    assert runtime.model.target_module.target_action_geometry_contrast_enabled
    assert (
        runtime.model.target_module.target_action_require_triangulated_reference
    )
    assert runtime.model.target_module.refinement_input_normalization_enabled


def test_contract_restores_bimanual_agent_anchor_semantics(tmp_path: Path):
    checkpoint, _ = _checkpoint_run(
        tmp_path,
        num_agent_anchors=2,
        require_agent_position=True,
    )

    report = resolve_contract(
        checkpoint=checkpoint,
        run_config=None,
        runtime_config_dir=CONFIG_DIR,
        task=TASK,
    )

    assert (
        "+model.target_module.num_agent_anchors=2"
        in report["hydra_overrides"]
    )
    assert (
        "model.target_module.require_agent_position=true"
        in report["hydra_overrides"]
    )
    assert report["actions"]["num_agent_anchors"]["changed"]


def test_contract_restores_metric_refinement_ceiling(tmp_path: Path):
    checkpoint, _ = _checkpoint_run(
        tmp_path,
        total_trust_radius=0.05,
    )

    report = resolve_contract(
        checkpoint=checkpoint,
        run_config=None,
        runtime_config_dir=CONFIG_DIR,
        task=TASK,
    )

    assert (
        "model.target_module.total_trust_radius=0.05"
        in report["hydra_overrides"]
    )
    assert report["actions"]["total_trust_radius"]["changed"]
