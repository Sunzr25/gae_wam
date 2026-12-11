#!/usr/bin/env python3
"""Audit the mask-free GeoEffect released-ImageWAM continuation arm."""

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


def load(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    value = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    if not isinstance(value, dict):
        raise ValueError(f"Expected mapping: {path}")
    return value


def get(value: dict[str, Any], dotted: str) -> Any:
    current: Any = value
    for key in dotted.split("."):
        if not isinstance(current, dict) or key not in current:
            raise KeyError(f"Missing required field: {dotted}")
        current = current[key]
    return current


def optional(value: dict[str, Any], dotted: str, default: Any = None) -> Any:
    try:
        return get(value, dotted)
    except KeyError:
        return default


def require_file(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file() or resolved.stat().st_size <= 0:
        raise FileNotFoundError(f"{label}: {resolved}")
    return resolved


def write_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-config", type=Path, required=True)
    parser.add_argument("--method-config", type=Path, required=True)
    parser.add_argument("--released-policy", type=Path, required=True)
    parser.add_argument("--sidecar-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reference = load(args.reference_config.resolve())
    method = load(args.method_config.resolve())
    sidecar = load(args.sidecar_audit.resolve())
    released = require_file(args.released_policy, "released ImageWAM policy")

    for label, config in (("reference", reference), ("method", method)):
        resume = config.get("resume")
        if resume is None or Path(str(resume)).expanduser().resolve() != released:
            raise ValueError(f"{label} does not initialize from {released}: {resume!r}")
        if config.get("target_component_resume") is not None:
            raise ValueError(f"{label} unexpectedly loads target components")

    common = (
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
    for dotted in common:
        left, right = get(reference, dotted), get(method, dotted)
        if left != right:
            raise ValueError(f"Continuation mismatch at {dotted}: {left!r} != {right!r}")

    expected = {
        "batch_size": 6,
        "gradient_accumulation_steps": 8,
        "learning_rate": 5.0e-5,
        "action_learning_rate": 5.0e-5,
        "video_learning_rate": 1.0e-5,
        "proprio_learning_rate": 5.0e-5,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 117,
        "num_epochs": 5,
        "max_steps": 2345,
        "stop_after_steps": None,
        "save_every": 469,
        "weight_decay": 0.01,
        "mixed_precision": "bf16",
        "seed": 42,
        "max_grad_norm": 1.0,
    }
    for dotted, wanted in expected.items():
        actual = get(method, dotted)
        if actual != wanted:
            raise ValueError(f"Training drift at {dotted}: {actual!r} != {wanted!r}")
    if int(method["batch_size"]) * 8 * int(method["gradient_accumulation_steps"]) != 384:
        raise ValueError("Effective global batch is not 384")

    expected_filter = {
        "mode": "periodic_task_prefix",
        "period": 550,
        "keep_first": 50,
        "task_indices": TASK_INDICES,
    }
    for split in ("train", "val"):
        if get(method, f"data.{split}.episode_index_filter") != expected_filter:
            raise ValueError(f"{split} episode filter drift")
        if float(get(method, f"data.{split}.val_set_proportion")) != 0.1:
            raise ValueError(f"{split} validation split drift")

    if optional(method, "model.mask_enabled", False):
        raise ValueError("Current GeoEffect must not predict masks")
    if optional(method, "model.loss.lambda_mask") is not None:
        raise ValueError("Current GeoEffect unexpectedly defines mask loss")
    if not bool(get(method, "model.geometric_effect.enabled")):
        raise ValueError("GeoEffect is disabled")
    if not bool(get(method, "model.geometric_effect.teacher.enable_3d")):
        raise ValueError("World-frame 3D effect supervision is disabled")
    if int(get(method, "model.geometric_effect.teacher.max_views")) != 3:
        raise ValueError("Teacher max_views drift")
    if float(get(method, "model.geometric_effect.loss_weight")) != 0.02:
        raise ValueError("GeoEffect loss weight drift")
    if float(method.get("geometric_effect_learning_rate", -1.0)) != 1.0e-4:
        raise ValueError("GeoEffect head learning rate drift")

    for split in ("train", "val"):
        processor = get(method, f"data.{split}.processor")
        if not bool(processor.get("mask_required")) or not bool(
            processor.get("geometry_required")
        ):
            raise ValueError(f"{split} teacher sidecars are not fail-closed")
        require_file(Path(str(processor["mask_sidecar_dir"])) / "manifest.json", "mask manifest")
        require_file(
            Path(str(processor["geometry_sidecar_dir"])) / "manifest.json",
            "geometry manifest",
        )

    if sidecar.get("status") != "PASS":
        raise ValueError("Sidecar audit is not PASS")
    if sidecar.get("task_indices") != TASK_INDICES or sidecar.get("task_names") != TASK_NAMES:
        raise ValueError("Sidecar task panel drift")
    if int(sidecar.get("episodes", -1)) != 750:
        raise ValueError("Sidecar coverage is not 750 episodes")

    receipt = {
        "format": "robotwin_geoeffect_nomask_continuation_epoch5_contract_v1",
        "status": "PASS",
        "initialization": {
            "resume": str(released),
            "released_imagewam_policy_loaded": True,
            "optimizer_state_loaded": False,
        },
        "training": {
            "task_names": TASK_NAMES,
            "episodes": 750,
            "micro_batch_per_gpu": 6,
            "effective_global_batch": 384,
            "optimizer_steps": 2345,
            "data_epochs": 5,
            "checkpoint_steps": [469, 938, 1407, 1876, 2345],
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
        "reference_config": str(args.reference_config.resolve()),
        "method_config": str(args.method_config.resolve()),
        "shared_fields_checked": list(common),
        "sidecar_audit": str(args.sidecar_audit.resolve()),
    }
    write_atomic(args.output.resolve(), receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
