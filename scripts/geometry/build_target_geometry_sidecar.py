#!/usr/bin/env python3
"""Build validated LIBERO or RoboTwin target geometry sidecars."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from gae_wam.datasets.lerobot.target_geometry import (
    compose_dynamic_world_to_camera,
    write_target_geometry_sidecar,
)


CONTRACTS = {
    "libero": """
LIBERO NPZ keys:
  external_intrinsic_cv       [3,3] or [F,3,3]
  wrist_intrinsic_cv          [3,3] or [F,3,3]
  external_world_to_camera_cv [4,4] or [F,4,4]
  world_to_ee                 [F,4,4]
  ee_to_wrist_camera_cv       [4,4] (measured fixed calibration)
  view_valid                  optional [F,2], default true
  episode_starts/episode_ends [E]
  image_sizes_hw              [2,2], camera order external,wrist
No default camera transform is invented.

Alternatively pass --libero-dataset-dir and --libero-calibration-bddl. The
builder will call export_libero_geometry.py in-process, then package the exact
same validated fields.
""".strip(),
    "robotwin": """
RoboTwin NPZ keys:
  intrinsic_cv                [F,3,3,3], order head,left_wrist,right_wrist
  extrinsic_cv                [F,3,4,4], world_to_camera from Camera.get_config()
  view_valid                  optional [F,3], default true
  episode_starts/episode_ends [E]
  image_sizes_hw              [3,2]
Enable actor_segmentation in collection separately; depth is not required.
""".strip(),
}


def _broadcast_frames(array: np.ndarray, num_frames: int, matrix_size: int, name: str) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    if array.shape == (matrix_size, matrix_size):
        array = np.broadcast_to(array, (num_frames, matrix_size, matrix_size)).copy()
    if array.shape != (num_frames, matrix_size, matrix_size):
        raise ValueError(
            f"{name} must be [{matrix_size},{matrix_size}] or "
            f"[{num_frames},{matrix_size},{matrix_size}], got {array.shape}."
        )
    return array


def _payload_keys(payload: Mapping[str, Any] | np.lib.npyio.NpzFile) -> set[str]:
    files = getattr(payload, "files", None)
    return set(files if files is not None else payload.keys())


def _optional_pseudo_depth(
    payload: Mapping[str, Any] | np.lib.npyio.NpzFile,
    num_frames: int,
    num_cameras: int,
) -> dict:
    keys = _payload_keys(payload)
    has_depth = "pseudo_depth" in keys
    has_valid = "pseudo_depth_valid" in keys
    if has_depth != has_valid:
        raise ValueError("pseudo_depth and pseudo_depth_valid must either both exist or both be absent.")
    if not has_depth:
        return {}
    depth = np.asarray(payload["pseudo_depth"])
    valid = np.asarray(payload["pseudo_depth_valid"], dtype=np.bool_)
    if depth.ndim != 4 or depth.shape[:2] != (num_frames, num_cameras):
        raise ValueError(f"pseudo_depth must start with [{num_frames},{num_cameras}], got {depth.shape}.")
    if valid.shape != (num_frames, num_cameras):
        raise ValueError(f"pseudo_depth_valid must be [{num_frames},{num_cameras}], got {valid.shape}.")
    return {"pseudo_depth": depth, "pseudo_depth_valid": valid}


def build_libero(payload: Mapping[str, Any] | np.lib.npyio.NpzFile) -> dict:
    required = {
        "external_intrinsic_cv",
        "wrist_intrinsic_cv",
        "external_world_to_camera_cv",
        "world_to_ee",
        "ee_to_wrist_camera_cv",
        "episode_starts",
        "episode_ends",
        "image_sizes_hw",
    }
    keys = _payload_keys(payload)
    missing = sorted(required.difference(keys))
    if missing:
        raise ValueError(f"LIBERO calibration input is missing keys: {missing}")
    world_to_ee = np.asarray(payload["world_to_ee"], dtype=np.float32)
    if world_to_ee.ndim != 3 or world_to_ee.shape[-2:] != (4, 4):
        raise ValueError(f"world_to_ee must be [F,4,4], got {world_to_ee.shape}.")
    num_frames = len(world_to_ee)
    external_k = _broadcast_frames(payload["external_intrinsic_cv"], num_frames, 3, "external_intrinsic_cv")
    wrist_k = _broadcast_frames(payload["wrist_intrinsic_cv"], num_frames, 3, "wrist_intrinsic_cv")
    external_w2c = _broadcast_frames(
        payload["external_world_to_camera_cv"], num_frames, 4, "external_world_to_camera_cv"
    )
    wrist_w2c = compose_dynamic_world_to_camera(world_to_ee, payload["ee_to_wrist_camera_cv"])
    values = {
        "intrinsics": np.stack([external_k, wrist_k], axis=1),
        "world_to_camera": np.stack([external_w2c, wrist_w2c], axis=1),
        "view_valid": np.asarray(
            payload["view_valid"]
            if "view_valid" in keys
            else np.ones((num_frames, 2), dtype=np.bool_),
            dtype=np.bool_,
        ),
        "episode_starts": payload["episode_starts"],
        "episode_ends": payload["episode_ends"],
        "image_sizes_hw": payload["image_sizes_hw"],
        "camera_names": ["external", "wrist"],
    }
    values.update(_optional_pseudo_depth(payload, num_frames, 2))
    return values


def build_robotwin(payload: Mapping[str, Any] | np.lib.npyio.NpzFile) -> dict:
    required = {
        "intrinsic_cv",
        "extrinsic_cv",
        "episode_starts",
        "episode_ends",
        "image_sizes_hw",
    }
    keys = _payload_keys(payload)
    missing = sorted(required.difference(keys))
    if missing:
        raise ValueError(f"RoboTwin geometry input is missing keys: {missing}")
    intrinsics = np.asarray(payload["intrinsic_cv"], dtype=np.float32)
    extrinsics = np.asarray(payload["extrinsic_cv"], dtype=np.float32)
    if intrinsics.ndim != 4 or intrinsics.shape[1:] != (3, 3, 3):
        raise ValueError(f"intrinsic_cv must be [F,3,3,3], got {intrinsics.shape}.")
    if extrinsics.shape != (len(intrinsics), 3, 4, 4):
        raise ValueError(f"extrinsic_cv must be [{len(intrinsics)},3,4,4], got {extrinsics.shape}.")
    values = {
        "intrinsics": intrinsics,
        "world_to_camera": extrinsics,
        "view_valid": np.asarray(
            payload["view_valid"]
            if "view_valid" in keys
            else np.ones(intrinsics.shape[:2], dtype=np.bool_),
            dtype=np.bool_,
        ),
        "episode_starts": payload["episode_starts"],
        "episode_ends": payload["episode_ends"],
        "image_sizes_hw": payload["image_sizes_hw"],
        "camera_names": ["head", "left_wrist", "right_wrist"],
    }
    values.update(_optional_pseudo_depth(payload, len(intrinsics), 3))
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=sorted(CONTRACTS))
    parser.add_argument("--input-npz", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--observation-offsets", type=int, nargs="+", default=[0, 16])
    parser.add_argument("--print-contract", action="store_true")
    parser.add_argument("--libero-dataset-dir", type=Path, nargs="+")
    parser.add_argument("--libero-calibration-bddl", type=Path)
    parser.add_argument("--libero-bddl-root", type=Path)
    parser.add_argument("--libero-export-npz", type=Path)
    parser.add_argument("--libero-report-json", type=Path)
    parser.add_argument("--libero-max-episodes-per-dataset", type=int)
    parser.add_argument("--libero-calibrate-all-dataset-tasks", action="store_true")
    parser.add_argument("--libero-validation-steps", type=int, default=8)
    parser.add_argument("--libero-image-height", type=int, default=512)
    parser.add_argument("--libero-image-width", type=int, default=512)
    parser.add_argument("--libero-seed", type=int, default=0)
    args = parser.parse_args()

    if args.print_contract:
        if args.platform:
            print(CONTRACTS[args.platform])
        else:
            print("\n\n".join(CONTRACTS.values()))
        return
    if args.platform is None or args.output_dir is None:
        parser.error("--platform and --output-dir are required unless --print-contract is used")
    direct_libero_export = args.libero_dataset_dir is not None
    if direct_libero_export and args.platform != "libero":
        parser.error("--libero-dataset-dir is only valid with --platform libero")
    if direct_libero_export and args.input_npz is not None:
        parser.error("Choose either --input-npz or direct LIBERO export arguments, not both")
    if not direct_libero_export and args.input_npz is None:
        parser.error("--input-npz is required unless --libero-dataset-dir is used")

    report = None
    if direct_libero_export:
        if (
            args.libero_calibration_bddl is None
            and args.libero_bddl_root is None
        ):
            parser.error(
                "--libero-bddl-root (recommended) or --libero-calibration-bddl "
                "is required with --libero-dataset-dir"
            )
        if (
            args.libero_calibration_bddl is not None
            and args.libero_bddl_root is not None
        ):
            parser.error(
                "--libero-bddl-root and --libero-calibration-bddl are mutually exclusive"
            )
        from export_libero_geometry import (
            export_libero_geometry,
            save_export,
        )

        payload, report = export_libero_geometry(
            dataset_dirs=args.libero_dataset_dir,
            calibration_bddl=args.libero_calibration_bddl,
            bddl_root=args.libero_bddl_root,
            image_size_hw=(args.libero_image_height, args.libero_image_width),
            seed=args.libero_seed,
            validation_steps=args.libero_validation_steps,
            max_episodes_per_dataset=args.libero_max_episodes_per_dataset,
            calibrate_all_dataset_tasks=args.libero_calibrate_all_dataset_tasks,
        )
        values = build_libero(payload)
        if args.libero_export_npz is not None:
            report_json = (
                args.libero_report_json
                or args.libero_export_npz.with_suffix(".report.json")
            )
            save_export(
                payload,
                report,
                output_npz=args.libero_export_npz,
                report_json=report_json,
            )
        source = {
            "kind": "libero_mujoco_truth_and_episode_ee",
            "dataset_dirs": [str(path) for path in args.libero_dataset_dir],
            "calibration_bddl": (
                str(args.libero_calibration_bddl)
                if args.libero_calibration_bddl is not None
                else None
            ),
            "bddl_root": (
                str(args.libero_bddl_root)
                if args.libero_bddl_root is not None
                else None
            ),
        }
    else:
        if not args.input_npz.exists():
            parser.error(f"Input calibration file does not exist: {args.input_npz}")
        with np.load(args.input_npz, allow_pickle=False) as payload:
            values = (
                build_libero(payload)
                if args.platform == "libero"
                else build_robotwin(payload)
            )
        source = {"kind": "npz", "path": str(args.input_npz)}
    write_target_geometry_sidecar(
        args.output_dir,
        observation_offsets=args.observation_offsets,
        extra_manifest={
            "platform": args.platform,
            "source": source,
            **(
                {"calibration_validation": report["calibration_validation"]}
                if report is not None
                else {}
            ),
        },
        **values,
    )
    print(f"Wrote validated target_geometry_v1 sidecar to {args.output_dir}")


if __name__ == "__main__":
    main()
