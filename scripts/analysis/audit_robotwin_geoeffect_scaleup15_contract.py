#!/usr/bin/env python3
"""Fail-closed contract audit for the RoboTwin 15-task GeoEffect comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_FORMAT = "robotwin_geoeffect_scaleup15_threeway_epoch5_v1"
RESOLVED_PROTOCOL_FORMAT = (
    "robotwin_geoeffect_scaleup15_threeway_epoch5_resolved_v2"
)
ARMS = ("imagewam", "mask_imagewam", "geoeffect_imagewam")
TASK_CONFIGS = {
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
    "lr_scheduler_type",
    "warmup_steps",
    "max_steps",
    "stop_after_steps",
    "num_epochs",
    "save_every",
    "save_training_state",
    "keep_latest_state_only",
    "seed",
    "weight_decay",
    "mixed_precision",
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
    "model.loss.lambda_video",
    "model.loss.lambda_action",
)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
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


def _resolve(raw: str | Path) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_bound_file(
    contract: dict[str, Any], *, verify_hash: bool
) -> dict[str, Any]:
    path = _resolve(str(contract["path"]))
    if not path.is_file():
        raise FileNotFoundError(path)
    size = path.stat().st_size
    if size != int(contract["size_bytes"]):
        raise ValueError(f"Bound file size drift: {path}: {size}")
    receipt = {
        "path": str(path),
        "size_bytes": size,
        "expected_sha256": str(contract["sha256"]),
        "sha256_verified": False,
    }
    if verify_hash:
        digest = _sha256(path)
        if digest != contract["sha256"]:
            raise ValueError(f"Bound file SHA-256 drift: {path}")
        receipt["sha256"] = digest
        receipt["sha256_verified"] = True
    return receipt


def _validate_protocol(protocol_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol = _load_json(protocol_path)
    expected_status = {
        PROTOCOL_FORMAT: "preregistered_before_training",
        RESOLVED_PROTOCOL_FORMAT: (
            "preregistered_after_sidecar_and_clean_seed_freeze_before_training"
        ),
    }
    if protocol.get("format") not in expected_status:
        raise ValueError(f"Unexpected protocol format: {protocol_path}")
    if protocol.get("status") != expected_status[protocol["format"]]:
        raise ValueError(f"Protocol is not preregistered: {protocol_path}")

    parent_path = _resolve(protocol["parent_scaleup_protocol"])
    if _sha256(parent_path) != protocol["parent_scaleup_protocol_sha256"]:
        raise ValueError("Parent scale-up protocol SHA-256 drift")
    parent = _load_json(parent_path)
    sidecar_protocol_path = _resolve(protocol["sidecar_protocol"])
    if _sha256(sidecar_protocol_path) != protocol["sidecar_protocol_sha256"]:
        raise ValueError("Sidecar protocol SHA-256 drift")
    sidecar_protocol = _load_json(sidecar_protocol_path)

    dataset = protocol["dataset"]
    development = parent["development_15"]
    if dataset["task_indices"] != sidecar_protocol["dataset"]["task_indices"]:
        raise ValueError("Training and sidecar task indices differ")
    if dataset["task_names"] != sidecar_protocol["dataset"]["task_names"]:
        raise ValueError("Training and sidecar task names differ")
    if int(dataset["expected_episodes"]) != 750:
        raise ValueError("15-task protocol must contain exactly 750 episodes")

    parent_training = parent["training"]
    training = protocol["training"]
    expected_parent_common = {
        "data_epochs": parent_training["data_epochs"],
        "num_gpus": parent_training["num_gpus"],
        "micro_batch_per_gpu": parent_training["micro_batch_per_gpu"],
        "gradient_accumulation_steps": parent_training[
            "gradient_accumulation_steps"
        ],
        "effective_global_batch": parent_training["effective_global_batch"],
        "seed": parent_training["seed"],
    }
    for key, expected in expected_parent_common.items():
        if training.get(key) != expected:
            raise ValueError(
                f"Training protocol drifts from scaleup-v1 at {key}: "
                f"{training.get(key)!r} != {expected!r}"
            )
    receipts: dict[str, Any] = {
        "parent_protocol": str(parent_path),
        "sidecar_protocol": str(sidecar_protocol_path),
    }
    if protocol["format"] == PROTOCOL_FORMAT:
        if dataset["task_indices"] != development["task_indices"]:
            raise ValueError("Training task indices differ from scaleup-v1")
        if dataset["task_names"] != development["task_names"]:
            raise ValueError("Training task names differ from scaleup-v1")
        expected_budget = {
            "optimizer_steps_per_epoch": parent_training[
                "development_optimizer_steps_per_epoch"
            ],
            "steps": parent_training["development_total_optimizer_steps"],
            "checkpoint_steps": parent_training["development_checkpoint_steps"],
            "primary_checkpoint_step": parent_training["primary_checkpoint_step"],
            "warmup_steps": parent_training["development_warmup_steps"],
        }
    else:
        if sidecar_protocol.get("format") != (
            "robotwin_geoeffect_scaleup_sidecars_resolved_v2"
        ):
            raise ValueError("Resolved training does not bind a resolved sidecar")
        resolution = protocol.get("resolution", {})
        if resolution.get("policy_metrics_inspected") is not False:
            raise ValueError("Resolved task selection is not policy-independent")
        if resolution.get("primary_task") != {"index": 11, "name": "lift_pot"}:
            raise ValueError("Resolved primary task drift")
        if resolution.get("fallback_task") != {
            "index": 25,
            "name": "place_can_basket",
        }:
            raise ValueError("Resolved fallback task drift")
        for key in (
            "resolved_sidecar_protocol",
            "resolved_sidecar_audit",
            "fixed_epoch_budget",
            "clean_seed_manifest",
        ):
            receipts[key] = _verify_bound_file(
                resolution[key], verify_hash=True
            )
        if _resolve(resolution["resolved_sidecar_protocol"]["path"]) != (
            sidecar_protocol_path
        ):
            raise ValueError("Resolved sidecar binding path drift")
        budget_path = _resolve(resolution["fixed_epoch_budget"]["path"])
        budget = _load_json(budget_path)
        if budget.get("format") != "robotwin_fixed_epoch_budget_v1" or budget.get(
            "status"
        ) != "PASS":
            raise ValueError("Resolved fixed-epoch budget is not PASS")
        fixed = budget["budget"]
        if int(dataset["expected_train_windows"]) != int(fixed["train_windows"]):
            raise ValueError("Resolved train-window count differs from its audit")
        expected_budget = {
            "optimizer_steps_per_epoch": fixed["optimizer_steps_per_epoch"],
            "steps": fixed["total_optimizer_steps"],
            "checkpoint_steps": fixed["checkpoint_steps"],
            "primary_checkpoint_step": fixed["total_optimizer_steps"],
            "warmup_steps": fixed["warmup_steps"],
        }
        clean_path = _resolve(resolution["clean_seed_manifest"]["path"])
        if clean_path != _resolve(protocol["evaluation"]["clean_seed_manifest"]["path"]):
            raise ValueError("Resolved clean-seed binding path drift")
    for key, expected in expected_budget.items():
        if training.get(key) != expected:
            raise ValueError(
                f"Training protocol budget mismatch at {key}: "
                f"{training.get(key)!r} != {expected!r}"
            )
    if [row["id"] for row in protocol["arms"]] != parent_training["arms"]:
        raise ValueError("Three-arm order differs from scaleup-v1")
    if [row["task_config"] for row in protocol["arms"]] != [
        TASK_CONFIGS[arm] for arm in ARMS
    ]:
        raise ValueError("Task-config order differs from the method contract")
    return protocol, receipts


def _validate_sidecar(
    protocol: dict[str, Any],
    sidecar_audit_path: Path,
    *,
    allow_pending: bool,
) -> tuple[str, dict[str, Any]]:
    if not sidecar_audit_path.is_file():
        if allow_pending:
            return "pending", {"path": str(sidecar_audit_path), "exists": False}
        raise FileNotFoundError(sidecar_audit_path)
    report = _load_json(sidecar_audit_path)
    if report.get("status") != protocol["sidecars"]["required_audit_status"]:
        raise ValueError("15-task sidecar audit is not PASS")
    expected_sidecar_format = (
        "robotwin_geoeffect_scaleup_sidecars_resolved_v2"
        if protocol.get("format") == RESOLVED_PROTOCOL_FORMAT
        else "robotwin_geoeffect_scaleup_sidecars_v1"
    )
    if report.get("source_protocol_format") != expected_sidecar_format:
        raise ValueError("Unexpected sidecar audit source protocol")
    for key in ("task_indices", "task_names"):
        if report.get(key) != protocol["dataset"][key]:
            raise ValueError(f"Sidecar audit task mismatch at {key}")
    if int(report.get("episodes", -1)) != int(
        protocol["sidecars"]["required_episode_count"]
    ):
        raise ValueError("Sidecar audit episode count drift")
    geometry = report.get("geometry", {})
    if bool(geometry.get("contains_sensor_depth", True)):
        raise ValueError("Sidecar audit contains sensor depth")
    if bool(geometry.get("contains_simulator_object_pose", True)):
        raise ValueError("Sidecar audit contains simulator object pose")
    quality = report.get("teacher_quality", {})
    quality_gate = report.get("teacher_quality_gate", {})
    if float(quality.get("row_valid_fraction", -1.0)) < float(
        quality_gate.get("min_row_valid_fraction", 1.0)
    ):
        raise ValueError("Teacher row-valid fraction misses its frozen gate")
    if float(quality.get("mean_points_per_row", -1.0)) < float(
        quality_gate.get("min_mean_points_per_row", float("inf"))
    ):
        raise ValueError("Teacher point count misses its frozen gate")
    if int(quality.get("num_tasks_meeting_primary_quality", -1)) < int(
        quality_gate.get("min_tasks_meeting_primary_quality", 15)
    ):
        raise ValueError("Too few tasks meet primary teacher quality")
    expected_mask_root = _resolve(protocol["sidecars"]["mask_root"])
    expected_geometry_root = _resolve(protocol["sidecars"]["geometry_root"])
    if Path(report["mask_root"]).resolve() != expected_mask_root:
        raise ValueError("Sidecar audit mask root drift")
    if Path(report["geometry_root"]).resolve() != expected_geometry_root:
        raise ValueError("Sidecar audit geometry root drift")
    for root in (expected_mask_root, expected_geometry_root):
        if not (root / "manifest.json").is_file():
            raise FileNotFoundError(root / "manifest.json")
    return "pass", {
        "path": str(sidecar_audit_path),
        "sha256": _sha256(sidecar_audit_path),
        "episodes": int(report["episodes"]),
        "frames": int(report["frames"]),
        "row_valid_fraction": float(quality["row_valid_fraction"]),
        "mean_points_per_row": float(quality["mean_points_per_row"]),
        "tasks_meeting_primary_quality": int(
            quality["num_tasks_meeting_primary_quality"]
        ),
    }


def audit(
    *,
    protocol_path: Path,
    config_paths: dict[str, Path],
    sidecar_audit_path: Path,
    allow_pending_sidecar: bool,
    verify_large_input_hashes: bool,
    completed_run_root: Path | None = None,
) -> dict[str, Any]:
    protocol, protocol_receipts = _validate_protocol(protocol_path)
    configs = {arm: _load_yaml(path) for arm, path in config_paths.items()}
    reference = configs["imagewam"]
    drift: list[dict[str, Any]] = []
    for arm, config in configs.items():
        for dotted in COMMON_PATHS:
            expected = _get(reference, dotted)
            actual = _get(config, dotted)
            if actual != expected:
                drift.append(
                    {
                        "arm": arm,
                        "field": dotted,
                        "expected": expected,
                        "actual": actual,
                    }
                )
    if drift:
        raise ValueError(f"Unexpected cross-arm config drift: {drift}")

    training = protocol["training"]
    expected_values = {
        "batch_size": training["micro_batch_per_gpu"],
        "gradient_accumulation_steps": training["gradient_accumulation_steps"],
        "learning_rate": training["main_learning_rate"],
        "action_learning_rate": training["action_learning_rate"],
        "video_learning_rate": training["video_learning_rate"],
        "proprio_learning_rate": training["proprio_learning_rate"],
        "lr_scheduler_type": training["scheduler"],
        "warmup_steps": training["warmup_steps"],
        "max_steps": training["steps"],
        "stop_after_steps": None,
        "num_epochs": training["data_epochs"],
        "save_every": training["save_every"],
        "save_training_state": training["save_training_state"],
        "keep_latest_state_only": training["keep_latest_state_only"],
        "seed": training["seed"],
    }
    for dotted, expected in expected_values.items():
        actual = _get(reference, dotted)
        if actual != expected:
            raise ValueError(
                f"Training config/protocol mismatch at {dotted}: "
                f"{actual!r} != {expected!r}"
            )

    expected_filter = {
        "mode": "periodic_task_prefix",
        "period": int(protocol["dataset"]["task_stride"]),
        "keep_first": int(protocol["dataset"]["episodes_per_task"]),
        "task_indices": protocol["dataset"]["task_indices"],
    }
    for split in ("train", "val"):
        if _get(reference, f"data.{split}.episode_index_filter") != expected_filter:
            raise ValueError(f"{split} episode filter differs from the 15-task panel")
        if float(_get(reference, f"data.{split}.val_set_proportion")) != float(
            protocol["dataset"]["val_set_proportion"]
        ):
            raise ValueError(f"{split} validation fraction drift")
        if _get(reference, f"data.{split}.val_split_level") != protocol[
            "dataset"
        ]["val_split_level"]:
            raise ValueError(f"{split} validation split-level drift")
    augmentation = _get(reference, "data.train.video_augmentation")
    if augmentation.get("random_resized_crop") is not None:
        raise ValueError("Geometry comparison cannot use random crop")
    if augmentation.get("rotate") is not None:
        raise ValueError("Geometry comparison cannot use image rotation")

    expected_resume = str(_resolve(protocol["initialization"]["imagewam_release"]["path"]))
    expected_run_root = (
        _resolve(protocol["run_layout"]["output_root"])
        / protocol["run_layout"]["run_id"]
    ).resolve()
    if completed_run_root is not None:
        completed_run_root = completed_run_root.resolve()
        if completed_run_root != expected_run_root:
            raise ValueError(
                f"Completed run root drift: {completed_run_root} != {expected_run_root}"
            )
    for arm, config in configs.items():
        actual_resume = str(_resolve(_get(config, "resume")))
        if actual_resume == expected_resume:
            continue
        if completed_run_root is None:
            raise ValueError(f"{arm} does not use the common released initialization")
        state_root = (completed_run_root / arm / "checkpoints" / "state").resolve()
        resume_path = Path(actual_resume)
        try:
            relative = resume_path.relative_to(state_root)
        except ValueError as error:
            raise ValueError(
                f"{arm} resume path is neither the release checkpoint nor an "
                f"in-arm state checkpoint: {actual_resume}"
            ) from error
        if len(relative.parts) != 1 or not relative.name.startswith("step_"):
            raise ValueError(f"Invalid in-arm resume state for {arm}: {actual_resume}")

    image = configs["imagewam"]
    mask = configs["mask_imagewam"]
    effect = configs["geoeffect_imagewam"]
    if _optional(image, "model.mask_enabled", False) is not False:
        raise ValueError("ImageWAM unexpectedly enables mask prediction")
    for arm, config in (("mask_imagewam", mask), ("geoeffect_imagewam", effect)):
        if _get(config, "model.mask_enabled") is not True:
            raise ValueError(f"{arm} does not enable mask prediction")
        if _get(config, "model.mask_dropout_prob") != 0.5:
            raise ValueError(f"{arm} mask dropout differs from 0.5")
        if _get(config, "data.train.processor.mask_required") is not True:
            raise ValueError(f"{arm} does not require training masks")
    if _optional(mask, "data.train.processor.geometry_required", False) is not False:
        raise ValueError("Mask control unexpectedly requires geometry")
    if _get(effect, "data.train.processor.geometry_required") is not True:
        raise ValueError("GeoEffect does not require geometry")
    if _get(effect, "model.geometric_effect.enabled") is not True:
        raise ValueError("GeoEffect module is disabled")
    if _get(effect, "model.geometric_effect.teacher.enable_3d") is not True:
        raise ValueError("GeoEffect 3D teacher is disabled")
    if _get(effect, "geometric_effect_learning_rate") != training[
        "new_module_learning_rate"
    ]:
        raise ValueError("GeoEffect learning rate differs from preregistration")
    mask_root = str(_resolve(protocol["sidecars"]["mask_root"]))
    geometry_root = str(_resolve(protocol["sidecars"]["geometry_root"]))
    for arm, config in (("mask_imagewam", mask), ("geoeffect_imagewam", effect)):
        if str(_resolve(_get(config, "data.train.processor.mask_sidecar_dir"))) != mask_root:
            raise ValueError(f"{arm} mask sidecar path drift")
    if str(_resolve(_get(effect, "data.train.processor.geometry_sidecar_dir"))) != geometry_root:
        raise ValueError("GeoEffect geometry sidecar path drift")

    normalization = _resolve(protocol["dataset"]["normalization"]["path"])
    if _sha256(normalization) != protocol["dataset"]["normalization"]["sha256"]:
        raise ValueError("Normalization statistics SHA-256 drift")
    clean_manifest = _resolve(protocol["evaluation"]["clean_seed_manifest"]["path"])
    if _sha256(clean_manifest) != protocol["evaluation"]["clean_seed_manifest"]["sha256"]:
        raise ValueError("Clean frozen-seed manifest SHA-256 drift")

    input_receipts = {
        name: _verify_bound_file(
            contract, verify_hash=verify_large_input_hashes
        )
        for name, contract in protocol["initialization"].items()
        if isinstance(contract, dict) and "path" in contract
    }
    sidecar_state, sidecar_receipt = _validate_sidecar(
        protocol,
        sidecar_audit_path,
        allow_pending=allow_pending_sidecar,
    )
    status = "PASS" if sidecar_state == "pass" else "CONFIG_PASS_SIDECAR_PENDING"
    completion: dict[str, Any] | None = None
    if completed_run_root is not None:
        if sidecar_state != "pass":
            raise ValueError("A completed training contract requires a PASS sidecar")
        checkpoint_steps = [int(value) for value in training["checkpoint_steps"]]
        final_step = int(training["primary_checkpoint_step"])
        step_tag = f"step_{final_step:06d}"
        arms: dict[str, Any] = {}
        for arm in ARMS:
            arm_root = completed_run_root / arm
            weights_root = arm_root / "checkpoints" / "weights"
            weight_receipts: list[dict[str, Any]] = []
            for step in checkpoint_steps:
                path = weights_root / f"step_{step:06d}.pt"
                if not path.is_file() or path.stat().st_size < 1_000_000_000:
                    raise ValueError(f"Missing or truncated fixed checkpoint: {path}")
                weight_receipts.append(
                    {"step": step, "path": str(path), "size_bytes": path.stat().st_size}
                )

            state_dir = arm_root / "checkpoints" / "state" / step_tag
            trainer_path = state_dir / "trainer_state.json"
            scheduler_path = state_dir / "scheduler.bin"
            latest_path = state_dir / "latest"
            for path in (trainer_path, scheduler_path, latest_path):
                if not path.is_file() or path.stat().st_size <= 0:
                    raise ValueError(f"Missing final resumable-state input: {path}")
            trainer = _load_json(trainer_path)
            if int(trainer.get("global_step", -1)) != final_step:
                raise ValueError(f"Final trainer step mismatch for {arm}: {trainer}")
            model_subdir = state_dir / latest_path.read_text(encoding="utf-8").strip()
            model_states = list(model_subdir.glob("mp_rank_*_model_states.pt"))
            optimizer_states = list(model_subdir.glob("*_optim_states.pt"))
            random_states = list(state_dir.glob("random_states_*.pkl"))
            world_size = int(training["num_gpus"])
            if len(model_states) != 1 or model_states[0].stat().st_size < 1_000_000_000:
                raise ValueError(f"Invalid final DeepSpeed model state for {arm}")
            if len(optimizer_states) != world_size or any(
                path.stat().st_size < 100_000_000 for path in optimizer_states
            ):
                raise ValueError(f"Invalid final optimizer-state shards for {arm}")
            if len(random_states) != world_size or any(
                path.stat().st_size <= 0 for path in random_states
            ):
                raise ValueError(f"Invalid final RNG-state shards for {arm}")
            arms[arm] = {
                "config": str(config_paths[arm]),
                "resume_source": str(_resolve(_get(configs[arm], "resume"))),
                "weights": weight_receipts,
                "final_state": str(state_dir),
                "global_step": final_step,
                "optimizer_state_shards": len(optimizer_states),
                "random_state_shards": len(random_states),
            }
        completion = {
            "status": "PASS",
            "run_root": str(completed_run_root),
            "checkpoint_selection": "fixed_epoch_5_same_step_all_arms",
            "primary_checkpoint_step": final_step,
            "arms": arms,
        }

    report = {
        "format": "robotwin_geoeffect_scaleup15_training_contract_v1",
        "status": status,
        "protocol": {
            "path": str(protocol_path.resolve()),
            "sha256": _sha256(protocol_path),
            **protocol_receipts,
        },
        "configs": {
            arm: {"path": str(path.resolve()), "sha256": _sha256(path)}
            for arm, path in config_paths.items()
        },
        "sidecar": sidecar_receipt,
        "inputs": input_receipts,
        "task_count": len(protocol["dataset"]["task_names"]),
        "episode_count": int(protocol["dataset"]["expected_episodes"]),
        "optimizer_steps": int(training["steps"]),
        "checkpoint_steps": training["checkpoint_steps"],
        "unexpected_difference_count": 0,
        "primary_comparison": protocol["comparisons"]["primary"],
        "secondary_comparison": protocol["comparisons"]["secondary"],
    }
    if completion is not None:
        report["training_completion"] = completion
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--imagewam", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--geoeffect", type=Path, required=True)
    parser.add_argument("--sidecar-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-pending-sidecar", action="store_true")
    parser.add_argument("--verify-large-input-hashes", action="store_true")
    parser.add_argument("--completed-run-root", type=Path)
    args = parser.parse_args()
    report = audit(
        protocol_path=args.protocol.resolve(),
        config_paths={
            "imagewam": args.imagewam.resolve(),
            "mask_imagewam": args.mask.resolve(),
            "geoeffect_imagewam": args.geoeffect.resolve(),
        },
        sidecar_audit_path=args.sidecar_audit.resolve(),
        allow_pending_sidecar=args.allow_pending_sidecar,
        verify_large_input_hashes=args.verify_large_input_hashes,
        completed_run_root=(
            None
            if args.completed_run_root is None
            else args.completed_run_root.resolve()
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
