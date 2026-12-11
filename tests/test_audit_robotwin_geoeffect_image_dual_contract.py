import copy
import importlib.util
import json
from pathlib import Path

import pytest
import yaml


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "analysis"
    / "audit_robotwin_geoeffect_image_dual_contract.py"
)
SPEC = importlib.util.spec_from_file_location("audit_robotwin_dual", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _protocol(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "format": "robotwin_geoeffect_threeway_checkpoint_gate_v1",
                "training": {
                    "steps": 30000,
                    "stop_after_steps": 2500,
                    "micro_batch_per_gpu": 6,
                    "gradient_accumulation_steps": 8,
                    "main_learning_rate": 5e-5,
                    "action_learning_rate": 5e-5,
                    "video_learning_rate": 1e-5,
                    "proprio_learning_rate": 5e-5,
                    "warmup_steps": 1500,
                    "save_every": 2500,
                    "seed": 42,
                    "new_module_learning_rate": 1e-4,
                },
            }
        ),
        encoding="utf-8",
    )


def _configs() -> tuple[dict, dict]:
    image = {
        "batch_size": 6,
        "gradient_accumulation_steps": 8,
        "learning_rate": 5e-5,
        "action_learning_rate": 5e-5,
        "video_learning_rate": 1e-5,
        "proprio_learning_rate": 5e-5,
        "geometric_effect_learning_rate": None,
        "warmup_steps": 1500,
        "max_steps": 30000,
        "stop_after_steps": None,
        "save_every": 2500,
        "save_training_state": True,
        "keep_latest_state_only": True,
        "seed": 42,
        "resume": "/checkpoints/released.pt",
        "data": {
            "train": {
                "dataset_dirs": ["/data"],
                "qwen_text_cache_dir": "/qwen",
                "pretrained_norm_stats": "/stats.json",
                "episode_index_filter": {"mode": "fixed"},
                "val_set_proportion": 0.1,
                "val_split_level": "episode",
                "video_augmentation": {"brightness": 0.1},
                "processor": {"mask_required": False},
            },
            "val": {
                "dataset_dirs": ["/data"],
                "qwen_text_cache_dir": "/qwen",
                "pretrained_norm_stats": "/stats.json",
                "val_set_proportion": 0.1,
                "val_split_level": "episode",
            },
        },
        "model": {
            "flux2_model_path": "/flux.pt",
            "ae_model_path": "/ae.pt",
            "qwen3_model_spec": "/qwen-model",
            "action_dit_pretrained_path": "/action.pt",
            "mask_enabled": False,
            "loss": {"lambda_video": 0.5, "lambda_action": 1.0},
        },
    }
    effect = copy.deepcopy(image)
    effect["stop_after_steps"] = 2500
    effect["geometric_effect_learning_rate"] = 1e-4
    effect["data"]["train"]["processor"] = {
        "mask_required": True,
        "geometry_required": True,
    }
    effect["model"]["mask_enabled"] = True
    effect["model"]["geometric_effect"] = {
        "enabled": True,
        "teacher": {"enable_3d": True},
    }
    return image, effect


def _write_yaml(path: Path, value: dict) -> None:
    path.write_text(yaml.safe_dump(value), encoding="utf-8")


def test_dual_contract_accepts_external_image_gate(tmp_path: Path) -> None:
    protocol = tmp_path / "protocol.json"
    image_path = tmp_path / "image.yaml"
    effect_path = tmp_path / "effect.yaml"
    _protocol(protocol)
    image, effect = _configs()
    _write_yaml(image_path, image)
    _write_yaml(effect_path, effect)
    report = MODULE.audit(protocol, image_path, effect_path)
    assert report["status"] == "PASS"
    assert report["checkpoint_step"] == 2500
    assert report["imagewam_stop_after_steps"] is None


def test_dual_contract_rejects_base_lr_drift(tmp_path: Path) -> None:
    protocol = tmp_path / "protocol.json"
    image_path = tmp_path / "image.yaml"
    effect_path = tmp_path / "effect.yaml"
    _protocol(protocol)
    image, effect = _configs()
    effect["action_learning_rate"] = 1e-4
    _write_yaml(image_path, image)
    _write_yaml(effect_path, effect)
    with pytest.raises(ValueError, match="Unexpected two-arm config drift"):
        MODULE.audit(protocol, image_path, effect_path)
