#!/usr/bin/env python3
"""Audit the primary 15k ImageWAM versus mask-free GeoEffect comparison."""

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


def _require_file(path: Path, label: str) -> None:
    path = path.expanduser().resolve()
    if not path.is_file() or path.stat().st_size <= 0:
        raise FileNotFoundError(f"{label}: {path}")


def _write_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-config", type=Path, required=True)
    parser.add_argument("--baseline-config", type=Path, required=True)
    parser.add_argument("--method-config", type=Path, required=True)
    parser.add_argument("--sidecar-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    official = _load_yaml(args.official_config.resolve())
    baseline = _load_yaml(args.baseline_config.resolve())
    method = _load_yaml(args.method_config.resolve())
    sidecar = _load_json(args.sidecar_audit.resolve())

    for name, config in (("imagewam", baseline), ("geoeffect", method)):
        if config.get("resume") is not None:
            raise ValueError(f"{name} loads a policy checkpoint: {config['resume']}")
        if config.get("target_component_resume") is not None:
            raise ValueError(f"{name} loads target components")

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
        "model.variant",
        "model.action_dit_config",
        "model.video_scheduler",
        "model.action_scheduler",
        "model.loss.lambda_video",
        "model.loss.lambda_action",
    )
    for dotted in common_paths:
        left = _get(baseline, dotted)
        right = _get(method, dotted)
        if left != right:
            raise ValueError(f"Pair mismatch at {dotted}: {left!r} != {right!r}")

    expected_training = {
        "batch_size": 8,
        "gradient_accumulation_steps": 6,
        "learning_rate": 1.0e-4,
        "action_learning_rate": None,
        "video_learning_rate": None,
        "proprio_learning_rate": None,
        "lr_scheduler_type": "cosine",
        "warmup_steps": None,
        "num_epochs": 100,
        "max_steps": 15000,
        "stop_after_steps": None,
        "save_every": 2500,
        "weight_decay": 0.01,
        "mixed_precision": "bf16",
        "seed": 42,
        "max_grad_norm": 1.0,
    }
    for name, config in (("imagewam", baseline), ("geoeffect", method)):
        for dotted, expected in expected_training.items():
            actual = _get(config, dotted)
            if actual != expected:
                raise ValueError(
                    f"{name} training drift at {dotted}: {actual!r} != {expected!r}"
                )
        if int(config["batch_size"]) * 8 * int(config["gradient_accumulation_steps"]) != 384:
            raise ValueError(f"{name} effective global batch is not 384")

    expected_filter = {
        "mode": "periodic_task_prefix",
        "period": 550,
        "keep_first": 50,
        "task_indices": TASK_INDICES,
    }
    for name, config in (("imagewam", baseline), ("geoeffect", method)):
        for split in ("train", "val"):
            if _get(config, f"data.{split}.episode_index_filter") != expected_filter:
                raise ValueError(f"{name} {split} episode filter drift")
            if float(_get(config, f"data.{split}.val_set_proportion")) != 0.01:
                raise ValueError(f"{name} {split} validation split drift")
            if _get(config, f"data.{split}.val_split_level") != "episode":
                raise ValueError(f"{name} {split} split is not episode-level")

    for dotted in (
        "model.flux2_model_path",
        "model.ae_model_path",
        "model.action_dit_pretrained_path",
    ):
        _require_file(Path(str(_get(method, dotted))), dotted)
    action_init = Path(str(_get(method, "model.action_dit_pretrained_path")))
    if action_init.name != "action_dit_flux2_4b_robotwin_init.pt":
        raise ValueError(f"Wrong Action-DiT initializer: {action_init}")
    if int(official["batch_size"]) * 8 * int(official["gradient_accumulation_steps"]) != 384:
        raise ValueError("Saved ImageWAM effective global batch drift")

    if _optional(baseline, "model.mask_enabled", False):
        raise ValueError("ImageWAM baseline unexpectedly predicts masks")
    if _optional(baseline, "model.geometric_effect.enabled", False):
        raise ValueError("ImageWAM baseline unexpectedly enables GeoEffect")
    if _optional(method, "model.mask_enabled", False):
        raise ValueError("Primary GeoEffect must not predict masks")
    if _optional(method, "model.loss.lambda_mask") is not None:
        raise ValueError("Primary GeoEffect unexpectedly defines a mask loss")
    if not bool(_get(method, "model.geometric_effect.enabled")):
        raise ValueError("Primary GeoEffect is disabled")
    if int(_get(method, "model.geometric_effect.teacher.max_views")) != 3:
        raise ValueError("GeoEffect teacher max_views drift")
    if not bool(_get(method, "model.geometric_effect.teacher.enable_3d")):
        raise ValueError("GeoEffect world-frame displacement supervision is disabled")
    if float(_get(method, "model.geometric_effect.loss_weight")) != 0.02:
        raise ValueError("GeoEffect loss weight drift")
    if float(method.get("geometric_effect_learning_rate")) != 1.0e-4:
        raise ValueError("GeoEffect head learning rate drift")

    for split in ("train", "val"):
        processor = _get(method, f"data.{split}.processor")
        if not bool(processor.get("mask_required")):
            raise ValueError(f"{split} teacher target-region labels are not fail-closed")
        if not bool(processor.get("geometry_required")):
            raise ValueError(f"{split} calibrated geometry is not fail-closed")
        _require_file(
            Path(str(processor["mask_sidecar_dir"])) / "manifest.json",
            f"{split} mask sidecar manifest",
        )
        _require_file(
            Path(str(processor["geometry_sidecar_dir"])) / "manifest.json",
            f"{split} geometry sidecar manifest",
        )

    if sidecar.get("status") != "PASS":
        raise ValueError("GeoEffect sidecar audit is not PASS")
    if sidecar.get("task_indices") != TASK_INDICES:
        raise ValueError("Sidecar task indices differ from training")
    if sidecar.get("task_names") != TASK_NAMES:
        raise ValueError("Sidecar task names differ from training")
    if int(sidecar.get("episodes", -1)) != 750:
        raise ValueError("Sidecar coverage is not exactly 750 episodes")

    receipt = {
        "format": "robotwin_geoeffect_primary_from_init_15k_contract_v1",
        "status": "PASS",
        "comparison": "ImageWAM versus ImageWAM_plus_GeoEffect",
        "initialization": {
            "resume": None,
            "flux2": str(Path(str(_get(method, "model.flux2_model_path"))).resolve()),
            "autoencoder": str(Path(str(_get(method, "model.ae_model_path"))).resolve()),
            "action_dit": str(action_init.resolve()),
            "released_imagewam_policy_loaded": False,
        },
        "training": {
            "tasks": TASK_NAMES,
            "episodes": 750,
            "train_episodes": 742,
            "val_episodes": 8,
            "micro_batch_per_gpu": 8,
            "effective_global_batch": 384,
            "optimizer_steps_per_data_epoch": 514,
            "optimizer_steps": 15000,
            "approximate_data_epochs": 15000 / 514,
            "warmup_steps": 750,
            "checkpoint_steps": [2500, 5000, 7500, 10000, 12500, 15000],
        },
        "method": {
            "mask_prediction": False,
            "mask_loss": False,
            "teacher_uses_target_region_labels": True,
            "effect_components": [
                "per_view_du_dv_dlog_area",
                "world_frame_dx_dy_dz",
            ],
            "inference_module_added": False,
        },
        "configs": {
            "baseline": str(args.baseline_config.resolve()),
            "method": str(args.method_config.resolve()),
            "shared_fields_checked": list(common_paths),
        },
        "sidecar_audit": str(args.sidecar_audit.resolve()),
        "claim_boundary": (
            "15-task clean small-data from-init comparison; target masks are "
            "training-label inputs, not a predicted representation"
        ),
    }
    _write_atomic(args.output.resolve(), receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
