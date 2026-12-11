from pathlib import Path

import torch

from scripts.analysis.audit_target3d_v55_checkpoint import audit


def _write_pair(tmp_path: Path, *, learned: bool = True):
    base_path = tmp_path / "base.pt"
    proof_path = tmp_path / "proof.pt"
    mot = {"weight": torch.arange(4.0)}
    torch.save({"mot": mot}, base_path)
    torch.save(
        {
            "mot": mot,
            "target_geometry_module": {"weight": torch.ones(1)},
            "target_action_xyz_adapter": {
                "hidden_projection.weight": torch.ones(2, 2)
                * (0.1 if learned else 0.0)
            },
            "target_module_config": {
                "target_action_interface": "explicit_xyz_late_adapter_v1",
                "target_action_xyz_adapter_enabled": True,
                "target_action_xyz_use_target_tokens": False,
                "target_action_residual_enabled": False,
                "target_kv_enabled": False,
                "target_film_enabled": False,
            },
        },
        proof_path,
    )
    return base_path, proof_path


def test_v55_checkpoint_audit_accepts_learned_xyz_adapter(tmp_path: Path):
    base, proof = _write_pair(tmp_path)
    report = audit(base, proof)
    assert report["status"] == "PASS"


def test_v55_checkpoint_audit_rejects_zero_adapter(tmp_path: Path):
    base, proof = _write_pair(tmp_path, learned=False)
    report = audit(base, proof)
    assert report["status"] == "FAIL"
    assert "xyz_hidden_projection_updated" in report["failed_checks"]
