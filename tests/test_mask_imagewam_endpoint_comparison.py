import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts/analysis/compare_mask_imagewam_endpoint_audits.py"
)
SPEC = importlib.util.spec_from_file_location("mask_imagewam_endpoint_comparison", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
COMPARISON = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMPARISON)


def _write_report(path: Path, *, provider: str, residual: float, psnr: float) -> None:
    payload = {
        "audit": "flux2_mask_imagewam_heldout_endpoint",
        "heldout_dataset_size": 100,
        "heldout_indices": [3, 7],
        "num_samples": 2,
        "num_inference_steps": 10,
        "selection_seed": 42,
        "selection_strategy": "geometry_eligible_mask_visual_hull",
        "selection_candidates_screened": 9,
        "calibrated_geometry": "required",
        "mask_provider": provider,
        "metrics": {
            "rgb_psnr": psnr,
            "rgb_ssim": 0.5,
            "target_mask_region_rgb_mae": 0.2,
            "target_mask_region_rgb_rmse": 0.3,
            "background_rgb_mae": 0.1,
            "background_rgb_rmse": 0.2,
            "cross_view_residual_disagreement_l1": residual,
            "future_mask_iou": None if provider == "none" else 0.6,
            "future_mask_dice": None if provider == "none" else 0.7,
            "predicted_mask_probe_support": None if provider == "none" else 0.8,
            "predicted_mask_all_view_probe_support": None if provider == "none" else 0.75,
            "geometry_teacher_valid_fraction": 1.0,
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_three_arm_comparison_reports_geoalign_vs_mask_improvement(tmp_path: Path):
    rgb = tmp_path / "rgb.json"
    mask = tmp_path / "mask.json"
    geoalign = tmp_path / "geoalign.json"
    _write_report(rgb, provider="none", residual=0.30, psnr=20.0)
    _write_report(mask, provider="none", residual=0.25, psnr=20.2)
    _write_report(geoalign, provider="none", residual=0.18, psnr=20.1)

    report = COMPARISON.compare(rgb, mask, None, geoalign)

    residual = report["geoalign_vs_mask"][
        "cross_view_residual_disagreement_l1"
    ]
    assert residual["raw_delta_geoalign_minus_mask"] == pytest.approx(-0.07)
    assert residual["improvement_positive"] == pytest.approx(0.07)
    assert report["calibrated_geometry_contract"]["primary_metric"] == (
        "cross_view_residual_disagreement_l1"
    )


def test_comparison_rejects_different_geometry_selection(tmp_path: Path):
    rgb = tmp_path / "rgb.json"
    mask = tmp_path / "mask.json"
    _write_report(rgb, provider="none", residual=0.30, psnr=20.0)
    _write_report(mask, provider="none", residual=0.25, psnr=20.2)
    payload = json.loads(mask.read_text(encoding="utf-8"))
    payload["selection_candidates_screened"] = 10
    mask.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="selection_candidates_screened"):
        COMPARISON.compare(rgb, mask, None, None)


def test_current_mask_report_is_labeled_as_oracle_not_primary(tmp_path: Path):
    rgb = tmp_path / "rgb.json"
    mask = tmp_path / "mask.json"
    oracle = tmp_path / "oracle.json"
    _write_report(rgb, provider="none", residual=0.30, psnr=20.0)
    _write_report(mask, provider="none", residual=0.25, psnr=20.2)
    _write_report(oracle, provider="dataset", residual=0.20, psnr=20.4)

    report = COMPARISON.compare(
        rgb,
        mask,
        None,
        None,
        mask_oracle_path=oracle,
    )

    assert report["primary_inference_contract"] == "mask_free"
    assert "mask_oracle_vs_mask_free" in report
