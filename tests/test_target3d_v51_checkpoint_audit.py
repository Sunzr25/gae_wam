from pathlib import Path

import torch

from scripts.analysis.audit_target3d_v51_checkpoint import audit


def _write(path: Path, *, changed: bool) -> None:
    value = torch.arange(6.0)
    if changed:
        value = value + 1
    torch.save(
        {
            "mot": {"weight": value},
            "target_geometry_module": {"weight": torch.ones(1)},
            "joint_target3d_stream": {"weight": torch.ones(1)},
            "target_action_residual_expert": {"weight": torch.ones(1)},
        },
        path,
    )


def test_checkpoint_audit_accepts_exact_frozen_base(tmp_path):
    base = tmp_path / "base.pt"
    proof = tmp_path / "proof.pt"
    _write(base, changed=False)
    _write(proof, changed=False)
    assert audit(base, proof)["status"] == "PASS"


def test_checkpoint_audit_rejects_base_drift(tmp_path):
    base = tmp_path / "base.pt"
    proof = tmp_path / "proof.pt"
    _write(base, changed=False)
    _write(proof, changed=True)
    report = audit(base, proof)
    assert report["status"] == "FAIL"
    assert "mot" in report["failed_checks"]
