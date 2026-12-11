#!/usr/bin/env python3
"""Audit the matched training contract for the four RoboTwin GeoProof arms."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(value, dict):
        raise ValueError(f"Resolved config must be a mapping: {path}")
    return value


def _get(value: dict[str, Any], path: str) -> Any:
    current: Any = value
    for component in path.split("."):
        if not isinstance(current, dict) or component not in current:
            raise ValueError(f"Missing contract key: {path}")
        current = current[component]
    return current


def _get_optional(value: dict[str, Any], path: str, default: Any = None) -> Any:
    current: Any = value
    for component in path.split("."):
        if not isinstance(current, dict) or component not in current:
            return default
        current = current[component]
    return current


def audit(paths: dict[str, Path], protocol_path: Path) -> dict[str, Any]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    configs = {name: _load(path) for name, path in paths.items()}
    reference = configs["imagewam"]
    common_keys = (
        "data.train.dataset_dirs",
        "data.train.episode_index_filter",
        "data.train.val_set_proportion",
        "data.train.val_split_level",
        "data.train.num_frames",
        "data.train.video_size",
        "data.train.robotwin_camera_layout",
        "data.train.endpoint_frames_only",
        "data.train.video_augmentation",
        "data.train.pretrained_norm_stats",
        "data.train.qwen_text_cache_dir",
        "data.train.qwen_context_len",
        "data.val.episode_index_filter",
        "data.val.val_set_proportion",
        "data.val.val_split_level",
        "batch_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "action_learning_rate",
        "video_learning_rate",
        "proprio_learning_rate",
        "warmup_steps",
        "max_steps",
        "save_training_state",
        "seed",
        "resume",
        "model.flux2_model_path",
        "model.ae_model_path",
        "model.action_dit_pretrained_path",
    )
    differences = []
    for name, config in configs.items():
        if name == "imagewam":
            continue
        for key in common_keys:
            left = _get(reference, key)
            right = _get(config, key)
            if left != right:
                differences.append(
                    {"arm": name, "key": key, "imagewam": left, "candidate": right}
                )
    if differences:
        raise ValueError(f"Unexpected matched-contract drift: {differences[:20]}")

    training = protocol["training"]
    expected_filter = {
        "mode": "periodic_task_prefix",
        "period": protocol["dataset"]["task_stride"],
        "keep_first": protocol["dataset"]["episodes_per_task"],
        "task_indices": protocol["dataset"]["task_indices"],
    }
    required = {
        "data.train.episode_index_filter": expected_filter,
        "data.train.val_set_proportion": protocol["dataset"]["val_set_proportion"],
        "batch_size": training["micro_batch_per_gpu"],
        "gradient_accumulation_steps": training["gradient_accumulation_steps"],
        "max_steps": training["steps"],
        "seed": training["seed"],
        "learning_rate": training["main_learning_rate"],
        "action_learning_rate": training["action_learning_rate"],
        "video_learning_rate": training["video_learning_rate"],
        "warmup_steps": training["warmup_steps"],
        "save_training_state": training["save_training_state"],
    }
    for key, expected in required.items():
        actual = _get(reference, key)
        if actual != expected:
            raise ValueError(f"Preregistered contract mismatch for {key}: {actual!r} != {expected!r}")
    if training["num_gpus"] * _get(reference, "batch_size") * _get(
        reference, "gradient_accumulation_steps"
    ) != training["effective_global_batch"]:
        raise ValueError("Effective global batch differs from preregistration.")

    if _get_optional(configs["imagewam"], "model.mask_enabled", False) is not False:
        raise ValueError("ImageWAM control unexpectedly enables mask modeling.")
    for name in ("mask_imagewam", "geoalign_imagewam"):
        if _get(configs[name], "model.mask_enabled") is not True:
            raise ValueError(f"{name} must enable target-mask modeling.")
    if _get_optional(
        configs["target3d_v54_imagewam"], "model.mask_enabled", False
    ) is not False:
        raise ValueError(
            "Historical Target3D V5.4 must retain its original no-mask-head contract."
        )
    if _get(configs["target3d_v54_imagewam"], "model.target_module.enabled") is not True:
        raise ValueError("Target3D V5.4 arm does not enable target_module.")
    if _get(
        configs["target3d_v54_imagewam"],
        "model.target_module.teacher_visual_hull_multi_point_enabled",
    ) is not True:
        raise ValueError("Target3D arm is not the preregistered V5.4 multi-point version.")
    if _get(configs["geoalign_imagewam"], "model.geometry_alignment.enabled") is not True:
        raise ValueError("GeoAlign arm does not enable geometry_alignment.")

    mask_path = _get(configs["mask_imagewam"], "data.train.processor.mask_sidecar_dir")
    for name in ("target3d_v54_imagewam", "geoalign_imagewam"):
        if _get(configs[name], "data.train.processor.mask_sidecar_dir") != mask_path:
            raise ValueError(f"{name} uses a different mask teacher.")
    geometry_path = _get(
        configs["target3d_v54_imagewam"], "data.train.processor.geometry_sidecar_dir"
    )
    if _get(
        configs["geoalign_imagewam"], "data.train.processor.geometry_sidecar_dir"
    ) != geometry_path:
        raise ValueError("Target3D and GeoAlign use different geometry teachers.")

    return {
        "format": "robotwin_geoproof_fourway_training_contract_v1",
        "status": "PASS",
        "protocol": str(protocol_path.resolve()),
        "configs": {
            name: {
                "path": str(path.resolve()),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for name, path in paths.items()
        },
        "common_keys_checked": list(common_keys),
        "unexpected_difference_count": 0,
        "effective_global_batch": training["effective_global_batch"],
        "teacher_paths": {"mask": mask_path, "geometry": geometry_path},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--imagewam", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--target3d", type=Path, required=True)
    parser.add_argument("--geoalign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(
        {
            "imagewam": args.imagewam,
            "mask_imagewam": args.mask,
            "target3d_v54_imagewam": args.target3d,
            "geoalign_imagewam": args.geoalign,
        },
        args.protocol,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
