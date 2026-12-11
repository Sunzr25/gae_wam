from pathlib import Path

import pytest

from scripts.analysis.audit_mask_epipolar_correspondence_overfit import audit


NAMES = {
    "cross_view_fusion/correspondence_attention_ce": (1.1, 0.6),
    "cross_view_fusion/correspondence_hard_negative_loss": (0.2, 0.0),
    "cross_view_fusion/correspondence_positive_attention": (0.4, 0.65),
    "cross_view_fusion/correspondence_positive_candidate_fraction": (1.0, 1.0),
    "cross_view_fusion/correspondence_positive_pairs": (24.0, 24.0),
    "cross_view_fusion/correspondence_top1_accuracy": (0.5, 0.75),
    "cross_view_fusion/teacher_mean_points_per_row": (12.0, 12.0),
    "cross_view_fusion/relative_residual_rms": (0.0, 0.0),
}


def _log(path: Path, *, final_coverage: float = 1.0) -> None:
    chunks = []
    for offset, step in enumerate((10, 100)):
        values = []
        for name, pair in NAMES.items():
            value = pair[offset]
            if step == 100 and name.endswith("positive_candidate_fraction"):
                value = final_coverage


            split = len(name) // 2
            values.append(f"{name[:split]}\n  {name[split:]}={value:.4f}")
        chunks.append(
            f"00:00 INFO [train] epoch=0 step={step}/100 loss=1.0\n  "
            + "\n  ".join(values)
            + "\n INFO [timer] done"
        )
    path.write_text("\n".join(chunks), encoding="utf-8")


def test_overfit_audit_accepts_learned_full_coverage(tmp_path):
    log = tmp_path / "train.log"
    _log(log)
    report = audit(log)
    assert report["status"] == "PASS"
    assert report["scope"] == "mechanism_only_not_endpoint_quality"


def test_overfit_audit_rejects_partial_candidate_coverage(tmp_path):
    log = tmp_path / "train.log"
    _log(log, final_coverage=0.5)
    with pytest.raises(ValueError, match="candidate_coverage_complete"):
        audit(log)
