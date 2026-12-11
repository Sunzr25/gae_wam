from copy import deepcopy
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from scripts.analysis.audit_mask_epipolar_correspondence_contract import audit


def _write(path: Path, value: dict) -> None:
    OmegaConf.save(OmegaConf.create(value), path)


def _configs() -> tuple[dict, dict]:
    mask = {
        "output_dir": "mask",
        "wandb": {"name": "mask"},
        "cross_view_fusion_learning_rate": 1.0e-4,
        "model": {"mask_enabled": True, "mask_dropout_prob": 0.5},
        "data": {"train": {"processor": {}}},
    }
    v2 = deepcopy(mask)
    v2["output_dir"] = "v2"
    v2["wandb"]["name"] = "v2"
    v2["geometry_alignment_learning_rate"] = None
    v2["data"]["train"]["processor"].update(
        geometry_sidecar_dir="geometry", geometry_required=True
    )
    v2["model"]["cross_view_fusion"] = {
        "enabled": True,
        "fusion_type": "target_epipolar_attention_v2",
        "block_type": "single",
        "layer": 9,
        "view_feature_size": [16, 16],
        "use_ray_encoding": True,
        "mask_pooling_mode": "max",
        "mask_threshold": 0.02,
        "max_candidates": 48,
        "max_relative_residual": 0.02,
        "correspondence_supervision": {
            "enabled": True,
            "teacher_type": "mask_visual_hull_projection_v1",
            "supervision_ignores_mask_prompt_dropout": True,
            "loss_weight": 0.02,
            "loss_start_step": 0,
            "loss_ramp_steps": 25,
            "global_weighted_mean_enabled": True,
            "hard_negative_margin": 0.20,
            "hard_negative_weight": 0.25,
        },
    }
    return mask, v2


def test_v2_contract_accepts_only_preregistered_method_changes(tmp_path):
    mask, v2 = _configs()
    mask_path, v2_path = tmp_path / "mask.yaml", tmp_path / "v2.yaml"
    _write(mask_path, mask)
    _write(v2_path, v2)
    assert audit(mask_path, v2_path)["status"] == "PASS"

    v2["batch_size"] = 4
    _write(v2_path, v2)
    with pytest.raises(ValueError, match="batch_size"):
        audit(mask_path, v2_path)


def test_v2_contract_rejects_disabling_correspondence(tmp_path):
    mask, v2 = _configs()
    v2["model"]["cross_view_fusion"]["correspondence_supervision"][
        "enabled"
    ] = False
    mask_path, v2_path = tmp_path / "mask.yaml", tmp_path / "v2.yaml"
    _write(mask_path, mask)
    _write(v2_path, v2)
    with pytest.raises(ValueError, match="correspondence_supervision.enabled"):
        audit(mask_path, v2_path)
