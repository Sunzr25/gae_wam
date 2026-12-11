import importlib.util
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (
    REPO_ROOT
    / "scripts/analysis/compare_libero_geoeffect_v31_training.py"
)
SPEC = importlib.util.spec_from_file_location("compare_geoeffect_v31", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_parser_and_offline_exposure_distinguish_head_and_backbone(tmp_path):
    log = tmp_path / "train.log"
    log.write_text(
        """
[train] epoch=0 step=10/100 loss=1.0 geometric_effect/geo_2d_edit=0.4 geometric_effect/geo_loss_weight=0.02 geometric_effect/geo_backbone_coupling_alpha=0.0 geometric_effect/global_lr=1e-4 geometric_effect/effect_head_lr=1e-4
[timer] step=10 rank-wise total=1.0s
[train] epoch=0 step=20/100 loss=0.8 geometric_effect/geo_2d_edit=0.2 geometric_effect/geo_loss_weight=0.02 geometric_effect/geo_backbone_coupling_alpha=0.5 geometric_effect/global_lr=1e-4 geometric_effect/effect_head_lr=1e-4
[timer] step=20 rank-wise total=1.0s
""".strip()
        + "\n",
        encoding="utf-8",
    )
    records = MODULE.parse_training_log(log)
    assert len(records) == 2
    exposure = MODULE.offline_exposure(records)
    assert exposure["nominal"] == pytest.approx(0.4)
    assert exposure["lr_weighted_head"] == pytest.approx(4.0e-5)
    assert exposure["lr_weighted_backbone"] == pytest.approx(1.0e-5)
    assert exposure["source"] == "offline_logged_step_integral"


def test_exact_trainer_exposure_takes_precedence():
    records = [
        {
            "step": 10.0,
            "max_steps": 100.0,
            "geometric_effect/geo_loss_weight": 0.02,
            "geometric_effect/geo_backbone_coupling_alpha": 0.0,
            "geometric_effect/global_lr": 1.0e-4,
            "geometric_effect/effect_head_lr": 1.0e-4,
            "geometric_effect/geo_nominal_exposure": 0.2,
            "geometric_effect/geo_lr_weighted_head_exposure": 2.0e-5,
            "geometric_effect/geo_lr_weighted_backbone_exposure": 0.0,
        }
    ]
    exposure = MODULE.offline_exposure(records)
    assert exposure == {
        "nominal": 0.2,
        "lr_weighted_head": 2.0e-5,
        "lr_weighted_backbone": 0.0,
        "source": "exact_trainer_accumulator",
    }
