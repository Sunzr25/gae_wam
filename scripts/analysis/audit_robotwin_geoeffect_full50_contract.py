#!/usr/bin/env python3
"""Audit one full RoboTwin-50 ImageWAM/GeoEffect training arm."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import yaml

from scripts.geometry.export_robotwin2_official_raw import OFFICIAL_TASK_NAMES


def _yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return value


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _get(value: dict[str, Any], dotted: str) -> Any:
    current: Any = value
    for key in dotted.split("."):
        if not isinstance(current, dict) or key not in current:
            raise KeyError(f"Missing required field: {dotted}")
        current = current[key]
    return current


def _optional(value: dict[str, Any], dotted: str, default: Any = None) -> Any:
    try:
        return _get(value, dotted)
    except KeyError:
        return default


def _require_file(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file() or path.stat().st_size <= 0:
        raise FileNotFoundError(f"{label}: {path}")
    return path


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--matched-control-config", type=Path)
    parser.add_argument("--official-config", type=Path, required=True)
    parser.add_argument(
        "--arm",
        choices=("imagewam", "mask_imagewam", "geoeffect_imagewam"),
        required=True,
    )
    parser.add_argument(
        "--initialization",
        choices=("release_adaptation", "foundation_matched"),
        required=True,
    )
    parser.add_argument("--sidecar-audit", type=Path)
    parser.add_argument("--allow-pending-sidecar", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    protocol = _json(args.protocol.resolve())
    config = _yaml(args.config.resolve())
    official = _yaml(args.official_config.resolve())
    if protocol.get("format") != "robotwin_geoeffect_full50_clean_epoch5_v1":
        raise ValueError("Unexpected full-50 protocol format")

    dataset = protocol["dataset"]
    task_indices = [int(value) for value in dataset["task_indices"]]
    task_names = [str(value) for value in dataset["task_names"]]
    if task_indices != list(range(50)) or task_names != list(OFFICIAL_TASK_NAMES):
        raise ValueError("Protocol does not contain the official aligned 50-task order")
    if int(dataset["episodes_per_task"]) != 50:
        raise ValueError("Training must use exactly the 50 clean episodes per task")
    if int(official["batch_size"]) * 8 * int(official["gradient_accumulation_steps"]) != 384:
        raise ValueError("Saved ImageWAM recipe does not have effective global batch 384")

    if args.matched_control_config is not None:
        control = _yaml(args.matched_control_config.resolve())
        shared_fields = (
            "batch_size",
            "num_workers",
            "prefetch_factor",
            "persistent_workers",
            "gradient_accumulation_steps",
            "learning_rate",
            "action_learning_rate",
            "video_learning_rate",
            "proprio_learning_rate",
            "lr_scheduler_type",
            "warmup_steps",
            "num_epochs",
            "max_steps",
            "stop_after_steps",
            "weight_decay",
            "mixed_precision",
            "seed",
            "max_grad_norm",
            "data.train.dataset_dirs",
            "data.train.qwen_text_cache_dir",
            "data.train.qwen_context_len",
            "data.train.pretrained_norm_stats",
            "data.train.episode_index_filter",
            "data.train.val_set_proportion",
            "data.train.val_split_level",
            "data.train.video_augmentation",
            "data.val.dataset_dirs",
            "data.val.qwen_text_cache_dir",
            "data.val.qwen_context_len",
            "data.val.pretrained_norm_stats",
            "data.val.episode_index_filter",
            "data.val.val_set_proportion",
            "data.val.val_split_level",
            "model.flux2_src_path",
            "model.flux2_model_path",
            "model.ae_model_path",
            "model.qwen3_model_spec",
            "model.action_dit_pretrained_path",
            "model.action_dit_config",
            "model.video_scheduler",
            "model.action_scheduler",
            "model.loss.lambda_video",
            "model.loss.lambda_action"
        )
        for dotted in shared_fields:
            if _get(config, dotted) != _get(control, dotted):
                raise ValueError(
                    f"Method/control mismatch at {dotted}: "
                    f"{_get(config, dotted)!r} != {_get(control, dotted)!r}"
                )

    expected_filter = {
        "mode": "periodic_task_prefix",
        "period": 550,
        "keep_first": 50,
        "task_indices": list(range(50)),
    }
    for split in ("train", "val"):
        if _get(config, f"data.{split}.episode_index_filter") != expected_filter:
            raise ValueError(f"{split} does not select all 50 clean task prefixes")
        if _get(config, f"data.{split}.val_split_level") != "episode":
            raise ValueError(f"{split} validation split is not episode-level")

    recipe = protocol["training"][args.initialization]
    exact_fields = {
        "num_epochs": 5,
        "batch_size": 6,
        "gradient_accumulation_steps": 8,
        "mixed_precision": "bf16",
        "seed": 42,
        "save_every": int(recipe["optimizer_steps_per_epoch"]),
    }
    for field, expected in exact_fields.items():
        if config.get(field) != expected:
            raise ValueError(f"Training contract mismatch at {field}: {config.get(field)!r} != {expected!r}")
    if int(config["batch_size"]) * 8 * int(config["gradient_accumulation_steps"]) != 384:
        raise ValueError("Effective global batch is not 384")
    expected_val = float(recipe["val_set_proportion"])
    for split in ("train", "val"):
        if float(_get(config, f"data.{split}.val_set_proportion")) != expected_val:
            raise ValueError(f"{split} validation fraction differs from the protocol")

    if args.initialization == "release_adaptation":
        resume = _require_file(Path(str(config.get("resume"))), "released ImageWAM resume")
        if resume.name != "model.pt" or "imagewam_release/robotwin" not in str(resume):
            raise ValueError(f"Release adaptation uses the wrong policy checkpoint: {resume}")
        expected_schedule = {
            "learning_rate": 5.0e-5,
            "action_learning_rate": 5.0e-5,
            "video_learning_rate": 1.0e-5,
            "proprio_learning_rate": 5.0e-5,
            "warmup_steps": 322,
            "max_steps": 6440,
        }
        augmentation = _get(config, "data.train.video_augmentation")
        if augmentation.get("random_resized_crop") is not None or augmentation.get("rotate") is not None:
            raise ValueError("Release-adaptation arms must share photometric-only augmentation")
    else:
        if config.get("resume") is not None:
            raise ValueError("Foundation-matched training must not load the released policy")
        if config.get("target_component_resume") is not None:
            raise ValueError("Foundation-matched training unexpectedly loads target components")
        action_init = _require_file(
            Path(str(_get(config, "model.action_dit_pretrained_path"))),
            "RoboTwin Action-DiT initializer",
        )
        if action_init.name != "action_dit_flux2_4b_robotwin_init.pt":
            raise ValueError(f"Wrong Action-DiT initializer: {action_init}")
        expected_schedule = {
            "learning_rate": 1.0e-4,
            "action_learning_rate": None,
            "video_learning_rate": None,
            "proprio_learning_rate": None,
            "warmup_steps": None,
            "max_steps": None,
        }
        for field, expected in {
            "learning_rate": 1.0e-4,
            "lr_scheduler_type": "cosine",
            "warmup_steps": None,
            "num_epochs": 5,
            "max_steps": None,
            "weight_decay": 1.0e-2,
            "mixed_precision": "bf16",
            "seed": 42,
            "max_grad_norm": 1.0,
        }.items():
            if official.get(field) != expected:
                raise ValueError(f"Saved ImageWAM recipe drift at {field}")
        augmentation = _get(config, "data.train.video_augmentation")
        if not bool(augmentation.get("geometry_consistent_spatial")):
            raise ValueError("Foundation crop is not synchronized with masks/intrinsics")
        if augmentation.get("random_resized_crop") != {
            "scale": [0.95, 1.0],
            "ratio": "preserve",
        }:
            raise ValueError("Foundation random-resized-crop differs from the matched recipe")
        if augmentation.get("rotate") is not None:
            raise ValueError("Rotation must be disabled identically in both matched arms")

    for field, expected in expected_schedule.items():
        if config.get(field) != expected:
            raise ValueError(f"Schedule mismatch at {field}: {config.get(field)!r} != {expected!r}")

    mask_enabled = bool(_optional(config, "model.mask_enabled", False))
    effect_enabled = bool(_optional(config, "model.geometric_effect.enabled", False))
    expected_modules = {
        "imagewam": (False, False),
        "mask_imagewam": (True, False),
        "geoeffect_imagewam": (True, True),
    }[args.arm]
    if (mask_enabled, effect_enabled) != expected_modules:
        raise ValueError(
            f"Arm/module mismatch: arm={args.arm}, mask={mask_enabled}, effect={effect_enabled}"
        )

    sidecar_status = "not_required"
    if args.arm != "imagewam":
        for split in ("train", "val"):
            mask_root = Path(str(_get(config, f"data.{split}.processor.mask_sidecar_dir")))
            if not bool(_get(config, f"data.{split}.processor.mask_required")):
                raise ValueError(f"{split} mask sidecar is not fail-closed")
            if not args.allow_pending_sidecar:
                _require_file(mask_root / "manifest.json", f"{split} full-50 mask manifest")
            if args.arm == "geoeffect_imagewam":
                geometry_root = Path(
                    str(_get(config, f"data.{split}.processor.geometry_sidecar_dir"))
                )
                if not bool(_get(config, f"data.{split}.processor.geometry_required")):
                    raise ValueError(f"{split} geometry sidecar is not fail-closed")
                if not args.allow_pending_sidecar:
                    _require_file(
                        geometry_root / "manifest.json",
                        f"{split} full-50 geometry manifest",
                    )
        if args.allow_pending_sidecar:
            sidecar_status = "pending_allowed_for_preflight_only"
        else:
            if args.sidecar_audit is None:
                raise ValueError("Method training requires --sidecar-audit")
            sidecar = _json(_require_file(args.sidecar_audit, "full-50 sidecar audit"))
            if sidecar.get("status") != "PASS":
                raise ValueError("Full-50 sidecar audit is not PASS")
            if sidecar.get("task_indices") != list(range(50)):
                raise ValueError("Sidecar audit does not cover all 50 tasks")
            if int(sidecar.get("episodes", -1)) != 2500:
                raise ValueError("Sidecar audit does not cover exactly 2,500 clean episodes")
            sidecar_status = "PASS"

    receipt = {
        "format": "robotwin_geoeffect_full50_training_contract_v1",
        "status": "PASS",
        "arm": args.arm,
        "initialization": args.initialization,
        "config": str(args.config.resolve()),
        "training": {
            "tasks": 50,
            "clean_episodes_per_task": 50,
            "total_episodes": 2500,
            "data_epochs": 5,
            "optimizer_steps_per_epoch": int(recipe["optimizer_steps_per_epoch"]),
            "total_optimizer_steps": int(recipe["total_optimizer_steps"]),
            "effective_global_batch": 384,
        },
        "randomized_training_episodes": 0,
        "sidecar_status": sidecar_status,
        "matched_control_config": (
            None
            if args.matched_control_config is None
            else str(args.matched_control_config.resolve())
        ),
        "official_recipe": str(args.official_config.resolve()),
    }
    _write(args.output.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
