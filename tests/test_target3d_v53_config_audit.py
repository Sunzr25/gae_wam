from pathlib import Path

import yaml

from scripts.analysis.audit_target3d_v53_config import compare


def _write(path: Path, payload: dict) -> None:
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")


def test_v53_config_audit_allows_only_global_mean_and_run_identity(tmp_path):
    reference = tmp_path / "reference.yaml"
    candidate = tmp_path / "candidate.yaml"
    base = {
        "max_steps": 1000,
        "output_dir": "/runs/v52",
        "wandb": {"name": "v52", "group": "target3d"},
        "model": {
            "target_module": {
                "target_action_conditional_minus_null_enabled": True,
                "target_action_detach_target_condition": True,
            }
        },
    }
    updated = {
        **base,
        "output_dir": "/runs/v53",
        "wandb": {"name": "v53", "group": "target3d"},
        "model": {
            "target_module": {
                **base["model"]["target_module"],
                "target_action_global_masked_mean_enabled": True,
            }
        },
    }
    _write(reference, base)
    _write(candidate, updated)

    report = compare(reference, candidate)
    assert report["status"] == "PASS"
    assert report["required_flag_transition_valid"] is True
    assert not report["unexpected_differences"]


def test_v53_config_audit_rejects_any_training_change_or_disabled_flag(tmp_path):
    reference = tmp_path / "reference.yaml"
    candidate = tmp_path / "candidate.yaml"
    _write(
        reference,
        {
            "max_steps": 1000,
            "model": {"target_module": {"target_action_on_weight": 1.0}},
        },
    )
    _write(
        candidate,
        {
            "max_steps": 2000,
            "model": {
                "target_module": {
                    "target_action_on_weight": 2.0,
                    "target_action_global_masked_mean_enabled": False,
                }
            },
        },
    )

    report = compare(reference, candidate)
    assert report["status"] == "FAIL"
    assert report["required_flag_enabled"] is False
    assert report["required_flag_transition_valid"] is False
    assert {item["path"] for item in report["unexpected_differences"]} == {
        "max_steps",
        "model.target_module.target_action_on_weight",
    }


def test_v53_config_audit_requires_the_flag_to_change(tmp_path):
    reference = tmp_path / "reference.yaml"
    candidate = tmp_path / "candidate.yaml"
    payload = {
        "max_steps": 1000,
        "model": {
            "target_module": {
                "target_action_global_masked_mean_enabled": True,
            }
        },
    }
    _write(reference, payload)
    _write(candidate, payload)

    report = compare(reference, candidate)
    assert report["required_flag_enabled"] is True
    assert report["required_flag_transition_valid"] is False
    assert report["status"] == "FAIL"
