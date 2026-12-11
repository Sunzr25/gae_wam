#!/usr/bin/env python3
"""Fail-closed audit for the three-arm RoboTwin GeoEffect long run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


ARMS = {
    "imagewam": "robotwin_flux2_klein_4b_matched_clean_imagewam",
    "mask_imagewam": "robotwin_flux2_klein_4b_mask_clean_imagewam",
    "geoeffect_imagewam": "robotwin_flux2_klein_4b_mask_geoeffect_clean_imagewam",
}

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


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected mapping in {path}")
    return value


def _get(value: dict[str, Any], dotted: str) -> Any:
    current: Any = value
    for key in dotted.split("."):
        if not isinstance(current, dict) or key not in current:
            raise KeyError(f"Missing required config field: {dotted}")
        current = current[key]
    return current


def _get_optional(value: dict[str, Any], dotted: str, default: Any) -> Any:
    try:
        return _get(value, dotted)
    except KeyError:
        return default


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(protocol_path: Path, paths: dict[str, Path]) -> dict[str, Any]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("format") not in {
        "robotwin_geoeffect_threeway_long_v1",
        "robotwin_geoeffect_threeway_checkpoint_gate_v1",
    }:
        raise ValueError(f"Unexpected protocol: {protocol_path}")
    configs = {name: _load(path) for name, path in paths.items()}

    unexpected: list[dict[str, Any]] = []
    reference = configs["imagewam"]
    for name, config in configs.items():
        for dotted in COMMON_PATHS:
            actual = _get(config, dotted)
            expected = _get(reference, dotted)
            if actual != expected:
                unexpected.append(
                    {
                        "arm": name,
                        "field": dotted,
                        "expected": expected,
                        "actual": actual,
                    }
                )
    if unexpected:
        raise ValueError(f"Unexpected cross-arm config drift: {unexpected}")

    expected_training = protocol["training"]
    checks = {
        "batch_size": expected_training["micro_batch_per_gpu"],
        "gradient_accumulation_steps": expected_training[
            "gradient_accumulation_steps"
        ],
        "learning_rate": expected_training["main_learning_rate"],
        "action_learning_rate": expected_training["action_learning_rate"],
        "video_learning_rate": expected_training["video_learning_rate"],
        "proprio_learning_rate": expected_training["proprio_learning_rate"],
        "warmup_steps": expected_training["warmup_steps"],
        "max_steps": expected_training["steps"],
        "save_every": expected_training["save_every"],
        "save_training_state": expected_training["save_training_state"],
        "keep_latest_state_only": expected_training["keep_latest_state_only"],
        "seed": expected_training["seed"],
    }
    for field, expected in checks.items():
        actual = _get(reference, field)
        if actual != expected:
            raise ValueError(
                f"Training protocol mismatch for {field}: {actual!r} != {expected!r}"
            )

    expected_stop = expected_training.get("stop_after_steps")
    externally_gated = set(
        expected_training.get("externally_gated_arms", [])
    )
    for name, config in configs.items():
        actual_stop = _get_optional(config, "stop_after_steps", None)
        if actual_stop == expected_stop:
            continue
        if name in externally_gated and actual_stop is None:
            continue
        raise ValueError(
            "Checkpoint-gate mismatch for "
            f"{name}: stop_after_steps={actual_stop!r}, "
            f"expected={expected_stop!r}."
        )

    task_indices = protocol["dataset"]["task_indices"]
    expected_filter = {
        "mode": "periodic_task_prefix",
        "period": int(protocol["dataset"]["task_stride"]),
        "keep_first": int(protocol["dataset"]["episodes_per_task"]),
        "task_indices": task_indices,
    }
    if _get(reference, "data.train.episode_index_filter") != expected_filter:
        raise ValueError("Training episode filter does not match the protocol.")

    if _get_optional(configs["imagewam"], "model.mask_enabled", False) is not False:
        raise ValueError("ImageWAM arm unexpectedly enables mask prediction.")
    if _get(configs["mask_imagewam"], "model.mask_enabled") is not True:
        raise ValueError("Mask arm does not enable mask prediction.")
    if _get(configs["geoeffect_imagewam"], "model.mask_enabled") is not True:
        raise ValueError("GeoEffect arm does not enable mask prediction.")
    if _get(configs["geoeffect_imagewam"], "model.geometric_effect.enabled") \
            is not True:
        raise ValueError("GeoEffect module is disabled in the candidate arm.")
    if _get(
        configs["geoeffect_imagewam"],
        "model.geometric_effect.teacher.enable_3d",
    ) is not True:
        raise ValueError("GeoEffect candidate does not use the 3D teacher.")
    if _get(configs["geoeffect_imagewam"], "geometric_effect_learning_rate") \
            != expected_training["new_module_learning_rate"]:
        raise ValueError("GeoEffect new-module learning rate differs from protocol.")

    if _get_optional(
        configs["imagewam"], "data.train.processor.mask_required", False
    ) is not False:
        raise ValueError("ImageWAM unexpectedly requires mask labels.")
    if _get(configs["mask_imagewam"], "data.train.processor.mask_required") \
            is not True:
        raise ValueError("Mask arm does not require mask labels.")
    if _get_optional(
        configs["mask_imagewam"], "data.train.processor.geometry_required", False
    ) is not False:
        raise ValueError("Mask control unexpectedly requires geometry labels.")
    if _get(
        configs["geoeffect_imagewam"],
        "data.train.processor.geometry_required",
    ) is not True:
        raise ValueError("GeoEffect arm does not require geometry labels.")
    if _get(
        configs["mask_imagewam"], "data.train.processor.mask_sidecar_dir"
    ) != _get(
        configs["geoeffect_imagewam"], "data.train.processor.mask_sidecar_dir"
    ):
        raise ValueError("Mask and GeoEffect arms use different mask stores.")

    return {
        "format": "robotwin_geoeffect_threeway_long_contract_v1",
        "status": "PASS",
        "protocol": str(protocol_path.resolve()),
        "protocol_sha256": _sha256(protocol_path),
        "configs": {
            name: {"path": str(path.resolve()), "sha256": _sha256(path)}
            for name, path in paths.items()
        },
        "common_fields": list(COMMON_PATHS),
        "unexpected_difference_count": 0,
        "method_differences": {
            "mask_imagewam": "mask head/loss and target-only mask sidecar",
            "geoeffect_imagewam": (
                "Mask arm plus training-only 2D/3D geometric-effect module"
            ),
        },
        "resume_sources": {
            name: _get(config, "resume") for name, config in configs.items()
        },
        "scheduler_max_steps": expected_training["steps"],
        "evaluation_checkpoint_step": expected_training.get(
            "stop_after_steps", expected_training["steps"]
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--imagewam", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--geoeffect", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(
        args.protocol,
        {
            "imagewam": args.imagewam,
            "mask_imagewam": args.mask,
            "geoeffect_imagewam": args.geoeffect,
        },
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
