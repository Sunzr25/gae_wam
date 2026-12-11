#!/usr/bin/env python3
"""Fail-closed contract audit for ImageWAM vs GeoEffect checkpoint gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


COMMON_PATHS = (
    "batch_size",
    "gradient_accumulation_steps",
    "learning_rate",
    "action_learning_rate",
    "video_learning_rate",
    "proprio_learning_rate",
    "warmup_steps",
    "max_steps",
    "save_every",
    "save_training_state",
    "keep_latest_state_only",
    "seed",
    "data.train.dataset_dirs",
    "data.train.qwen_text_cache_dir",
    "data.train.pretrained_norm_stats",
    "data.train.episode_index_filter",
    "data.train.val_set_proportion",
    "data.train.val_split_level",
    "data.train.video_augmentation",
    "data.val.dataset_dirs",
    "data.val.qwen_text_cache_dir",
    "data.val.pretrained_norm_stats",
    "data.val.val_set_proportion",
    "data.val.val_split_level",
    "model.flux2_model_path",
    "model.ae_model_path",
    "model.qwen3_model_spec",
    "model.action_dit_pretrained_path",
    "model.loss.lambda_video",
    "model.loss.lambda_action",
)


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return value


def _get(value: dict[str, Any], dotted: str) -> Any:
    current: Any = value
    for key in dotted.split("."):
        if not isinstance(current, dict) or key not in current:
            raise KeyError(f"Missing required config field: {dotted}")
        current = current[key]
    return current


def _optional(value: dict[str, Any], dotted: str, default: Any = None) -> Any:
    try:
        return _get(value, dotted)
    except KeyError:
        return default


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(
    protocol_path: Path,
    image_path: Path,
    geoeffect_path: Path,
) -> dict[str, Any]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("format") != "robotwin_geoeffect_threeway_checkpoint_gate_v1":
        raise ValueError(f"Unexpected checkpoint-gate protocol: {protocol_path}")
    image = _load_yaml(image_path)
    geoeffect = _load_yaml(geoeffect_path)
    unexpected: list[dict[str, Any]] = []
    for dotted in COMMON_PATHS:
        expected = _get(image, dotted)
        actual = _get(geoeffect, dotted)
        if actual != expected:
            unexpected.append(
                {"field": dotted, "imagewam": expected, "geoeffect": actual}
            )
    if unexpected:
        raise ValueError(f"Unexpected two-arm config drift: {unexpected}")

    training = protocol["training"]
    expected_fields = {
        "max_steps": training["steps"],
        "batch_size": training["micro_batch_per_gpu"],
        "gradient_accumulation_steps": training["gradient_accumulation_steps"],
        "learning_rate": training["main_learning_rate"],
        "action_learning_rate": training["action_learning_rate"],
        "video_learning_rate": training["video_learning_rate"],
        "proprio_learning_rate": training["proprio_learning_rate"],
        "warmup_steps": training["warmup_steps"],
        "save_every": training["save_every"],
        "seed": training["seed"],
    }
    for dotted, expected in expected_fields.items():
        actual = _get(image, dotted)
        if actual != expected:
            raise ValueError(
                f"Protocol mismatch for {dotted}: {actual!r} != {expected!r}"
            )

    checkpoint_step = int(training["stop_after_steps"])
    image_stop = _optional(image, "stop_after_steps")
    effect_stop = _optional(geoeffect, "stop_after_steps")
    if image_stop not in (None, checkpoint_step):
        raise ValueError(f"Unexpected ImageWAM stop_after_steps={image_stop!r}")
    if effect_stop != checkpoint_step:
        raise ValueError(
            f"GeoEffect stop_after_steps={effect_stop!r}, expected {checkpoint_step}"
        )
    if _optional(image, "model.mask_enabled", False) is not False:
        raise ValueError("ImageWAM arm unexpectedly enables mask prediction")
    if _get(geoeffect, "model.mask_enabled") is not True:
        raise ValueError("GeoEffect arm does not enable mask prediction")
    if _get(geoeffect, "model.geometric_effect.enabled") is not True:
        raise ValueError("GeoEffect module is disabled")
    if _get(geoeffect, "model.geometric_effect.teacher.enable_3d") is not True:
        raise ValueError("GeoEffect 3D teacher is disabled")
    if _get(geoeffect, "geometric_effect_learning_rate") != training[
        "new_module_learning_rate"
    ]:
        raise ValueError("GeoEffect module LR differs from protocol")
    if _get(image, "resume") != _get(geoeffect, "resume"):
        raise ValueError("The two arms do not share the same initialization")
    if _optional(image, "data.train.processor.mask_required", False) is not False:
        raise ValueError("ImageWAM unexpectedly requires masks")
    if _get(geoeffect, "data.train.processor.mask_required") is not True:
        raise ValueError("GeoEffect does not require training masks")
    if _get(geoeffect, "data.train.processor.geometry_required") is not True:
        raise ValueError("GeoEffect does not require geometry labels")

    return {
        "format": "robotwin_geoeffect_image_dual_contract_v1",
        "status": "PASS",
        "protocol": str(protocol_path.resolve()),
        "protocol_sha256": _sha256(protocol_path),
        "checkpoint_step": checkpoint_step,
        "scheduler_max_steps": int(training["steps"]),
        "imagewam_stop_after_steps": image_stop,
        "geoeffect_stop_after_steps": effect_stop,
        "unexpected_difference_count": 0,
        "configs": {
            "imagewam": {"path": str(image_path.resolve()), "sha256": _sha256(image_path)},
            "geoeffect": {
                "path": str(geoeffect_path.resolve()),
                "sha256": _sha256(geoeffect_path),
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--imagewam", type=Path, required=True)
    parser.add_argument("--geoeffect", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.protocol, args.imagewam, args.geoeffect)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
