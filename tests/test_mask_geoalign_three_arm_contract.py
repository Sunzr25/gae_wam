import importlib.util
from copy import deepcopy
from pathlib import Path

import pytest
from omegaconf import OmegaConf


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts/analysis/audit_mask_geoalign_three_arm_contract.py"
)
SPEC = importlib.util.spec_from_file_location("three_arm_contract", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
CONTRACT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CONTRACT)


def _write(path: Path, payload: dict) -> None:
    OmegaConf.save(OmegaConf.create(payload), path)


def _configs():
    common = {
        "output_dir": "/tmp/rgb",
        "batch_size": 8,
        "max_steps": 500,
        "seed": 42,
        "wandb": {"name": "rgb"},
        "geometry_alignment_learning_rate": None,
        "data": {"train": {"processor": {"mask_sidecar_dir": "/masks"}}},
        "model": {"loss": {"lambda_video": 0.5, "lambda_action": 1.0}},
    }
    rgb = deepcopy(common)
    mask = deepcopy(common)
    mask["output_dir"] = "/tmp/mask"
    mask["wandb"]["name"] = "mask"
    mask["model"].update(mask_enabled=True, mask_dropout_prob=0.5)
    mask["model"]["loss"]["lambda_mask"] = 0.5
    geo = deepcopy(mask)
    geo["output_dir"] = "/tmp/geo"
    geo["wandb"]["name"] = "geo"
    geo["geometry_alignment_learning_rate"] = 1.0e-4
    geo["data"]["train"]["processor"].update(
        geometry_sidecar_dir="/geometry", geometry_required=True
    )
    geo["model"]["geometry_alignment"] = {
        "enabled": True,
        "teacher_type": "mask_visual_hull_fourier_v1",
        "loss_weight": 0.02,
        "global_weighted_mean_enabled": True,
    }
    return rgb, mask, geo


def test_three_arm_contract_accepts_only_preregistered_method_additions(tmp_path):
    rgb, mask, geo = _configs()
    paths = [tmp_path / name for name in ("rgb.yaml", "mask.yaml", "geo.yaml")]
    for path, payload in zip(paths, (rgb, mask, geo), strict=True):
        _write(path, payload)

    report = CONTRACT.audit(paths[0], paths[1], paths[2])

    assert report["status"] == "PASS"
    assert report["rgb_to_mask_unexpected_difference_count"] == 0
    assert report["mask_to_geo_unexpected_difference_count"] == 0


def test_three_arm_contract_rejects_training_budget_drift(tmp_path):
    rgb, mask, geo = _configs()
    geo["batch_size"] = 4
    paths = [tmp_path / name for name in ("rgb.yaml", "mask.yaml", "geo.yaml")]
    for path, payload in zip(paths, (rgb, mask, geo), strict=True):
        _write(path, payload)

    with pytest.raises(ValueError, match="batch_size"):
        CONTRACT.audit(paths[0], paths[1], paths[2])
