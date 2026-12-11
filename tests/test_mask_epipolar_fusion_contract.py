from copy import deepcopy
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from scripts.analysis.audit_mask_epipolar_fusion_contract import audit


def _write(path: Path, value: dict) -> None:
    OmegaConf.save(OmegaConf.create(value), path)


def _mask_config() -> dict:
    return {
        "output_dir": "mask",
        "wandb": {"name": "mask"},
        "batch_size": 8,
        "model": {
            "mask_enabled": True,
            "mask_dropout_prob": 0.5,
        },
        "data": {"train": {"processor": {}}},
    }


def _fusion_config(mask: dict) -> dict:
    value = deepcopy(mask)
    value["output_dir"] = "fusion"
    value["wandb"]["name"] = "fusion"
    value["cross_view_fusion_learning_rate"] = 1.0e-4
    value["geometry_alignment_learning_rate"] = None
    value["data"]["train"]["processor"].update(
        geometry_sidecar_dir="geometry",
        geometry_required=True,
    )
    value["model"]["cross_view_fusion"] = {
        "enabled": True,
        "fusion_type": "target_epipolar_attention_v1",
        "block_type": "single",
        "layer": 9,
        "use_ray_encoding": True,
    }
    return value


def test_contract_accepts_only_missing_to_null_schema_compatibility(tmp_path):
    mask = _mask_config()
    fusion = _fusion_config(mask)
    mask_path = tmp_path / "mask.yaml"
    fusion_path = tmp_path / "fusion.yaml"
    _write(mask_path, mask)
    _write(fusion_path, fusion)

    report = audit(mask_path, fusion_path)
    assert report["status"] == "PASS"
    assert report["optional_null_schema_compatibility"] == [
        "geometry_alignment_learning_rate"
    ]

    fusion["geometry_alignment_learning_rate"] = 2.0e-4
    _write(fusion_path, fusion)
    with pytest.raises(ValueError, match="geometry_alignment_learning_rate"):
        audit(mask_path, fusion_path)
