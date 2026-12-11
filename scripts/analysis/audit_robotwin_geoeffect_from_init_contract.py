#!/usr/bin/env python3
"""Fail-closed audit for matched 15-task from-init ImageWAM variants."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import yaml


TASK_INDICES = [0, 1, 3, 6, 8, 17, 19, 25, 26, 28, 35, 37, 41, 44, 46]
TASK_NAMES = [
    "adjust_bottle",
    "beat_block_hammer",
    "blocks_ranking_size",
    "dump_bin_bigbin",
    "handover_block",
    "open_microwave",
    "pick_dual_bottles",
    "place_can_basket",
    "place_cans_plasticbox",
    "place_dual_shoes",
    "place_phone_stand",
    "press_stapler",
    "scan_object",
    "stack_blocks_three",
    "stack_bowls_three",
]


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return value


def _load_json(path: Path) -> dict[str, Any]:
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


def _require_file(raw: Any, dotted: str) -> Path:
    if raw is None or not str(raw).strip():
        raise ValueError(f"{dotted} must name a file")
    path = Path(str(raw)).expanduser().resolve()
    if not path.is_file() or path.stat().st_size <= 0:
        raise FileNotFoundError(f"{dotted}: {path}")
    return path


def _write_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-config", type=Path, required=True)
    parser.add_argument("--control-config", type=Path, required=True)
    parser.add_argument("--mask-config", type=Path)
    parser.add_argument("--geoeffect-config", type=Path, required=True)
    parser.add_argument("--selfwam-config", type=Path)
    parser.add_argument("--sidecar-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    official = _load_yaml(args.official_config.resolve())
    control = _load_yaml(args.control_config.resolve())
    method = _load_yaml(args.geoeffect_config.resolve())
    mask = _load_yaml(args.mask_config.resolve()) if args.mask_config else None
    selfwam = _load_yaml(args.selfwam_config.resolve()) if args.selfwam_config else None
    sidecar = _load_json(args.sidecar_audit.resolve())

    candidates: list[tuple[str, dict[str, Any]]] = [
        ("control", control),
        ("geoeffect", method),
    ]
    if mask is not None:
        candidates.append(("mask", mask))
    if selfwam is not None:
        candidates.append(("selfwam_style", selfwam))


    for name, cfg in candidates:
        if cfg.get("resume") is not None:
            raise ValueError(f"{name} is not from-init: resume={cfg.get('resume')}")
        if cfg.get("target_component_resume") is not None:
            raise ValueError(f"{name} unexpectedly loads target components")

    common_paths = (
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
        "save_every",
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
        "model.loss.lambda_action",
    )
    for name, cfg in candidates[1:]:
        for dotted in common_paths:
            control_value = _get(control, dotted)
            candidate_value = _get(cfg, dotted)
            if control_value != candidate_value:
                raise ValueError(
                    f"{name} mismatch at {dotted}: "
                    f"{control_value!r} != {candidate_value!r}"
                )

    expected_filter = {
        "mode": "periodic_task_prefix",
        "period": 550,
        "keep_first": 50,
        "task_indices": TASK_INDICES,
    }
    for name, cfg in candidates:
        for split in ("train", "val"):
            if _get(cfg, f"data.{split}.episode_index_filter") != expected_filter:
                raise ValueError(f"Unexpected {name} {split} episode filter")
            if float(_get(cfg, f"data.{split}.val_set_proportion")) != 0.01:
                raise ValueError(
                    f"{name} {split} must retain ImageWAM's 1% validation split"
                )
            if _get(cfg, f"data.{split}.val_split_level") != "episode":
                raise ValueError(f"{name} {split} split must be episode-level")

    if int(method["batch_size"]) * 8 * int(method["gradient_accumulation_steps"]) != 384:
        raise ValueError("Method effective global batch is not 384")
    if int(official["batch_size"]) * 8 * int(official["gradient_accumulation_steps"]) != 384:
        raise ValueError("Saved ImageWAM effective global batch is not 384")

    exact_initialization_optimizer_fields = {
        "learning_rate": 1.0e-4,
        "lr_scheduler_type": "cosine",
        "warmup_steps": None,
        "mixed_precision": "bf16",
        "seed": 42,
        "max_grad_norm": 1.0,
        "weight_decay": 0.01,
    }
    for dotted, expected in exact_initialization_optimizer_fields.items():
        if _get(official, dotted) != expected:
            raise ValueError(f"Saved ImageWAM config drift at {dotted}")
        for name, cfg in candidates:
            if _get(cfg, dotted) != expected:
                raise ValueError(
                    f"{name} config does not match ImageWAM at {dotted}"
                )

    if _get(official, "num_epochs") != 5 or _get(official, "max_steps") is not None:
        raise ValueError("Saved ImageWAM epoch/step contract drift")
    expected_small_data_training = {
        "num_epochs": 100,
        "max_steps": 30000,
        "save_every": 5000,
    }
    for name, cfg in candidates:
        for dotted, expected in expected_small_data_training.items():
            if _get(cfg, dotted) != expected:
                raise ValueError(
                    f"{name} does not satisfy the 30k small-data contract at "
                    f"{dotted}: {_get(cfg, dotted)!r} != {expected!r}"
                )

    for dotted in (
        "model.flux2_model_path",
        "model.ae_model_path",
        "model.action_dit_pretrained_path",
    ):
        _require_file(_get(method, dotted), dotted)
    action_init = Path(_get(method, "model.action_dit_pretrained_path"))
    if action_init.name != "action_dit_flux2_4b_robotwin_init.pt":
        raise ValueError(f"Wrong RoboTwin Action-DiT initializer: {action_init}")

    if _optional(control, "model.mask_enabled", False):
        raise ValueError("ImageWAM control unexpectedly enables masks")
    if _optional(control, "model.geometric_effect.enabled", False):
        raise ValueError("ImageWAM control unexpectedly enables GeoEffect")
    if _optional(control, "model.action_conditioned_edit.enabled", False):
        raise ValueError("ImageWAM control unexpectedly enables action conditioning")
    if not bool(_get(method, "model.mask_enabled")):
        raise ValueError("GeoEffect method must retain target-mask supervision")
    if not bool(_get(method, "model.geometric_effect.enabled")):
        raise ValueError("GeoEffect method is disabled")
    if _optional(method, "model.action_conditioned_edit.enabled", False):
        raise ValueError("GeoEffect unexpectedly enables action conditioning")
    if float(method.get("geometric_effect_learning_rate")) != 1.0e-4:
        raise ValueError("GeoEffect heads must use the common 1e-4 learning rate")
    for split in ("train", "val"):
        _require_file(
            Path(_get(method, f"data.{split}.processor.mask_sidecar_dir"))
            / "manifest.json",
            f"data.{split}.processor.mask_sidecar_dir/manifest.json",
        )
        _require_file(
            Path(_get(method, f"data.{split}.processor.geometry_sidecar_dir"))
            / "manifest.json",
            f"data.{split}.processor.geometry_sidecar_dir/manifest.json",
        )
        if not bool(_get(method, f"data.{split}.processor.mask_required")):
            raise ValueError(f"{split} masks must be fail-closed")
        if not bool(_get(method, f"data.{split}.processor.geometry_required")):
            raise ValueError(f"{split} geometry must be fail-closed")

    if mask is not None:
        if not bool(_get(mask, "model.mask_enabled")):
            raise ValueError("Mask-ImageWAM mask objective is disabled")
        if _optional(mask, "model.geometric_effect.enabled", False):
            raise ValueError("Mask-ImageWAM unexpectedly enables GeoEffect")
        if _optional(mask, "model.action_conditioned_edit.enabled", False):
            raise ValueError("Mask-ImageWAM unexpectedly enables action conditioning")
        for split in ("train", "val"):
            _require_file(
                Path(_get(mask, f"data.{split}.processor.mask_sidecar_dir"))
                / "manifest.json",
                f"mask.data.{split}.processor.mask_sidecar_dir/manifest.json",
            )
            if not bool(_get(mask, f"data.{split}.processor.mask_required")):
                raise ValueError(f"Mask-ImageWAM {split} labels must be fail-closed")
            if _optional(mask, f"data.{split}.processor.geometry_required", False):
                raise ValueError(f"Mask-ImageWAM {split} unexpectedly requires geometry")

    if selfwam is not None:
        if _optional(selfwam, "model.mask_enabled", False):
            raise ValueError("SelfWAM-style arm unexpectedly enables masks")
        if _optional(selfwam, "model.geometric_effect.enabled", False):
            raise ValueError("SelfWAM-style arm unexpectedly enables GeoEffect")
        expected_action_conditioning = {
            "enabled": True,
            "architecture_version": "clean_action_kv_v1",
            "clean_action_timestep": 0.0,
        }
        if _get(selfwam, "model.action_conditioned_edit") != expected_action_conditioning:
            raise ValueError("SelfWAM-style action-conditioning contract drift")

    augmentation = _get(method, "data.train.video_augmentation")
    if not bool(augmentation.get("geometry_consistent_spatial")):
        raise ValueError("Random crop is not synchronized to masks/intrinsics")
    if augmentation.get("rotate") is not None:
        raise ValueError("Un-audited geometric rotation must remain disabled")
    crop = augmentation.get("random_resized_crop")
    if crop != {"scale": [0.95, 1.0], "ratio": "preserve"}:
        raise ValueError(f"Unexpected synchronized crop contract: {crop}")

    if sidecar.get("status") != "PASS":
        raise ValueError("GeoEffect sidecar audit is not PASS")
    if sidecar.get("task_indices") != TASK_INDICES:
        raise ValueError("Sidecar task indices differ from training")
    if sidecar.get("task_names") != TASK_NAMES:
        raise ValueError("Sidecar task names differ from training")
    if int(sidecar.get("episodes", -1)) != 750:
        raise ValueError("Sidecar coverage is not exactly 750 episodes")

    receipt = {
        "format": "robotwin_fourway_from_init_scaleup15_30k_contract_v2",
        "status": "PASS",
        "initialization": {
            "resume": None,
            "flux2": str(Path(_get(method, "model.flux2_model_path")).resolve()),
            "autoencoder": str(Path(_get(method, "model.ae_model_path")).resolve()),
            "action_dit": str(action_init.resolve()),
            "released_imagewam_policy_loaded": False,
        },
        "pair": {
            "control_config": str(args.control_config.resolve()),
            "geoeffect_config": str(args.geoeffect_config.resolve()),
            "mask_config": (
                str(args.mask_config.resolve()) if args.mask_config else None
            ),
            "selfwam_style_config": (
                str(args.selfwam_config.resolve()) if args.selfwam_config else None
            ),
            "shared_fields_checked": list(common_paths),
        },
        "training": {
            "tasks": TASK_NAMES,
            "episodes": 750,
            "train_episodes": 742,
            "val_episodes": 8,
            "effective_global_batch": 384,
            "optimizer_steps_per_epoch": 514,
            "configured_num_epochs": 100,
            "scheduler_optimizer_steps": 30000,
            "approximate_data_epochs": 30000 / 514,
            "warmup_steps": 1500,
            "checkpoint_steps": [5000, 10000, 15000, 20000, 25000, 30000],
        },
        "official_recipe_matches": {
            "initial_backbones": True,
            "effective_global_batch": True,
            "optimizer_and_scheduler_family": True,
            "training_horizon": False,
            "data_scale": False,
            "seed_and_precision": True,
        },
        "declared_non_gradient_operational_differences": [
            "micro_batch=6 and grad_accum=8 instead of 12 and 4; global batch remains 384",
            "5k-step checkpoints, closed-loop eval deferred, W&B/TensorBoard disabled",
        ],
        "declared_scope_differences_from_saved_official_run": [
            "15 selected clean tasks / 750 episodes because strict GeoEffect sidecars do not cover all 27,500 episodes",
            "30k optimizer steps correspond to approximately 58.37 passes over this small training panel",
            "the run tests sufficient from-init optimization and is not an official full-data reproduction",
            "local Qwen cache/context contract is 512 rather than the saved release config's 128",
            "random resized crop is synchronized to masks/intrinsics; 5-degree rotation is disabled pending projection audit",
        ],
        "sidecar_audit": str(args.sidecar_audit.resolve()),
    }
    _write_atomic(args.output.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
