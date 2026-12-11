"""Dense real-data teachers matching the current ImageWAM clamped endpoint protocol."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gae_wam.models.backbones.geometric_effect_alignment import TargetGeometryEffectTeacher
from scripts.data.prepare_astribot_four_task_assets import read_rows, write_frozen
from scripts.mask.reuse_astribot_four_task_masks import load_store


def window_frames(length, offset=16):
    if offset < 1:
        raise ValueError("offset must be positive")
    current = np.arange(length, dtype=np.int64)
    return current, np.minimum(current + offset, length - 1)


def batch_inputs(arrays, manifest, current, endpoint, device):
    result = {}
    for prefix, indices in (("current", current), ("endpoint", endpoint)):
        masks = np.unpackbits(np.asarray(arrays["masks"][indices]), axis=-1,
                              count=manifest["width"], bitorder="big")
        result[prefix + "_masks"] = torch.tensor(masks[:, :, None], dtype=torch.float32, device=device)
        result[prefix + "_mask_validity"] = torch.tensor(np.asarray(arrays["valid"][indices]), dtype=torch.bool, device=device)
        confidence = np.asarray(arrays["confidence"][indices])
        if not np.isfinite(confidence).all():
            raise ValueError("Mask store confidence must be finite")
        result[prefix + "_mask_confidence"] = torch.tensor(confidence, dtype=torch.float32, device=device)
    return result


def episode_sim_geometry(model, root_info, record, manifest):
    import mujoco
    import pyarrow.parquet as pq
    from scripts.analysis.astribot_selfcalibration_20260907 import camera_poses, inv_t
    root = Path(root_info["path"])
    info = json.loads((root / "meta/info.json").read_text())
    ep = record["local_episode"]
    path = root / info["data_path"].format(episode_index=ep, episode_chunk=ep // int(info.get("chunks_size", 1000)))
    key = "joints_dict.joints_position_state"
    states = np.asarray(pq.read_table(path, columns=[key])[key].to_pylist())
    if len(states) != record["length"] or not np.isfinite(states).all():
        raise ValueError(f"Invalid joint states: {path}")
    names = info["features"][key]["names"]
    data = mujoco.MjData(model)
    poses = np.asarray([inv_t(camera_poses(model, data, state, names)) for state in states], dtype=np.float32)

    k = np.array([[[748.0288, 0, 633.3759], [0, 747.6880, 355.1975], [0, 0, 1]],
                  [[323.31, 0, 318.715], [0, 323.31, 181.155], [0, 0, 1]],
                  [[323.31, 0, 318.715], [0, 323.31, 181.155], [0, 0, 1]]], dtype=np.float32)
    for view, (h, w) in enumerate(((720, 1280), (360, 640), (360, 640))):
        k[view, 0] *= manifest["width"] / w
        k[view, 1] *= manifest["height"] / h
    return poses, k


def export_episode(manifest, arrays, record, start, teacher, device="cpu", batch_size=8,
                   offset=16, geometry=None, candidate_teacher=None):
    current, endpoint = window_frames(record["length"], offset)
    n = len(current)
    result = dict(current_local_frame=current, endpoint_local_frame=endpoint,
                  endpoint_clamped=current + offset >= record["length"],
                  current_source_frame=current + record["global_start"],
                  endpoint_source_frame=endpoint + record["global_start"],
                  values=np.zeros((n, 12), np.float32), weights=np.zeros((n, 12), np.float32),
                  validity=np.zeros((n, 12), bool))
    if candidate_teacher is not None:
        result.update(candidate_xyz_normalized=np.zeros((n, 3), np.float32),
                      candidate_weights=np.zeros((n, 3), np.float32),
                      candidate_validity=np.zeros((n, 3), bool))
    with torch.no_grad():
        for begin in range(0, n, batch_size):
            sl = slice(begin, min(begin + batch_size, n))
            a, b = current[sl], endpoint[sl]
            for local in (a, b):
                if not np.array_equal(arrays["source_frame_indices"][start + local], record["global_start"] + local):
                    raise ValueError("Mask/source frame mapping mismatch")
            kwargs = batch_inputs(arrays, manifest, start + a, start + b, device)
            targets = teacher(**kwargs)
            for field in ("values", "weights", "validity"):
                result[field][sl] = getattr(targets, field).cpu().numpy()
            if candidate_teacher is not None and geometry is not None:
                poses, k = geometry
                size = np.tile([manifest["height"], manifest["width"]], (len(a), 3, 1))
                for prefix, local in (("current", a), ("endpoint", b)):
                    kwargs[prefix + "_world_to_camera"] = torch.tensor(poses[local], device=device)
                    kwargs[prefix + "_intrinsics"] = torch.tensor(np.broadcast_to(k, (len(a), 3, 3, 3)).copy(), device=device)
                    kwargs[prefix + "_image_sizes"] = torch.tensor(size, dtype=torch.float32, device=device)
                    kwargs[prefix + "_view_validity"] = torch.ones((len(a), 3), dtype=torch.bool, device=device)
                candidate = candidate_teacher(**kwargs)
                for field, key in (("values", "candidate_xyz_normalized"), ("weights", "candidate_weights"),
                                   ("validity", "candidate_validity")):
                    result[key][sl] = getattr(candidate, field)[:, 9:].cpu().numpy()
    for key, value in result.items():
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite teacher {key}; no completed output written")
    if result["validity"][:, 9:].any() or result["weights"][:, 9:].any():
        raise ValueError("Unverified 3D must not enter training fields")
    return result


def audit_outputs(output, records, offset):
    totals = dict(episodes=len(records), completed_episodes=0, windows=0, expected_windows=0,
                  two_d_any_valid=0, candidate_three_d_valid=0,
                  three_d_training_admission="HOLD", finite=True)
    for record in records:
        current, endpoint = window_frames(record["length"], offset)
        totals["expected_windows"] += len(current)
        path = output / f"episode-{record['global_episode']:06d}.npz"
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data["current_local_frame"], current) or not np.array_equal(data["endpoint_local_frame"], endpoint):
                raise ValueError(f"Incomplete/wrong episode window mapping: {path}")
            if not np.array_equal(data["current_source_frame"], record["global_start"] + current):
                raise ValueError(f"Wrong source index: {path}")
            if not np.array_equal(data["endpoint_source_frame"], record["global_start"] + endpoint):
                raise ValueError(f"Wrong endpoint source index: {path}")
            if not np.array_equal(data["endpoint_clamped"], current + offset >= record["length"]):
                raise ValueError(f"Wrong tail-window flag: {path}")
            for name in data.files:
                if not np.isfinite(data[name]).all():
                    raise ValueError(f"Nonfinite output: {path}: {name}")
            for key in ("values", "validity", "weights"):
                if data[key].shape != (len(current), 12):
                    raise ValueError(f"Wrong teacher shape: {path}")
            if data["validity"][:, 9:].any() or data["weights"][:, 9:].any():
                raise ValueError("Unverified 3D admitted")
            totals["two_d_any_valid"] += int(data["validity"][:, :9].any(1).sum())
            if "candidate_validity" in data:
                totals["candidate_three_d_valid"] += int(data["candidate_validity"].all(1).sum())
            totals["windows"] += len(current)
            totals["completed_episodes"] += 1
    totals["complete"] = totals["completed_episodes"] == totals["episodes"] and totals["windows"] == totals["expected_windows"]
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mask-store", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--offset", type=int, default=16)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--candidate-3d", action="store_true", help="Also export uncalibrated simulation-mount diagnostics, never training 3D")
    p.add_argument("--model", type=Path, default=Path("/data/user/projects/astribot_simulation/astribot_descriptions/mjcf/astribot_s1_mjcf/astribot_s1_with_gripper_without_texture.xml"))
    p.add_argument("--initialize-only", action="store_true")
    p.add_argument("--audit-only", action="store_true")
    args = p.parse_args()
    if args.batch_size < 1 or args.offset < 1 or not 0 <= args.shard_index < args.num_shards:
        p.error("Invalid batch, offset or shard")
    torch.set_num_threads(2)
    manifest, arrays, _ = load_store(args.mask_store)
    records = read_rows(args.mask_store / manifest["files"]["episodes"])
    if manifest["status"] != "complete" or not arrays["processed"].all():
        raise ValueError("Mask store is not complete")
    if len(arrays["selected_episode_indices"]) != len(records):
        raise ValueError("Expected the full four-task store, not historical diagnostic subsets")
    descriptor = dict(format="astribot_dense_effect_v1", mask_store=str(args.mask_store),
                      generation_signature=manifest["generation_signature"], endpoint_offset=args.offset,
                      stride=1, endpoint_rule="min(t+offset, episode_length-1), matching AstribotBasketballDataset; all starts retained",
                      augmentations="none: spatial training augmentation requires online mask/K transform and teacher recomputation",
                      effect_dim=12, candidate_3d=args.candidate_3d,
                      candidate_model=str(args.model) if args.candidate_3d else None,
                      candidate_reference_frame="base-fixed FK, not verified metric/world displacement",
                      calibration_verified=False, three_d_training_admission="HOLD",
                      teacher="TargetGeometryEffectTeacher defaults; xyz_scale=[0.2,0.2,0.2]",
                      invalid_windows="retained; zero weights only, never remove image/action supervision")
    write_frozen(args.output / "manifest.json", descriptor)
    if args.initialize_only:
        return
    if args.audit_only:
        report = audit_outputs(args.output, records, args.offset)
        print(json.dumps(report), flush=True)
        if not report["complete"]:
            raise ValueError("Teacher export incomplete")
        write_frozen(args.output / "complete.json", report)
        return
    teacher = TargetGeometryEffectTeacher(enable_3d=False).to(args.device)
    model = candidate_teacher = None
    if args.candidate_3d:
        import mujoco
        model = mujoco.MjModel.from_xml_path(str(args.model))
        candidate_teacher = TargetGeometryEffectTeacher(enable_3d=True).to(args.device)
    for position, gid in enumerate(arrays["selected_episode_indices"]):
        if position % args.num_shards != args.shard_index:
            continue
        record = records[int(gid)]
        path = args.output / f"episode-{int(gid):06d}.npz"
        if path.exists():
            continue
        geometry = None
        if model is not None:
            geometry = episode_sim_geometry(model, manifest["roots"][record["root_index"]], record, manifest)
        result = export_episode(manifest, arrays, record, int(arrays["selected_stored_starts"][position]),
                                teacher, args.device, args.batch_size, args.offset, geometry, candidate_teacher)
        temporary = path.with_suffix(".npz.partial")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **result)
        temporary.replace(path)
        print(f"[teacher] {manifest['profile']} ep={int(gid)} windows={len(result['values'])} 3D_training=HOLD", flush=True)


if __name__ == "__main__":
    main()
