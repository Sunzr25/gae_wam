"""Task-balanced CPU audit for explicit partial supervision, without policy training."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from gae_wam.datasets.lerobot.partial_mask_store import validate_partial_mask_store
from gae_wam.models.backbones.geometric_effect_alignment import TargetGeometryEffectTeacher
from scripts.analysis.audit_robotwin_geoproof_sidecars import _teacher_quality
from scripts.analysis.audit_robotwin_geoeffect_full50_sidecars import _array, _read, _write
from scripts.geometry.export_robotwin2_official_raw import OFFICIAL_TASK_NAMES
from scripts.mask.audit_robotwin2_mask_store import audit as audit_mask_store


ROOT = Path(__file__).resolve().parents[2]


def effect_teacher():
    cfg = OmegaConf.to_container(OmegaConf.load(ROOT / "configs/standalone/robotwin_fastwam_20260907/geoeffect_v1.yaml"), resolve=True)["geometric_effect"]
    assert cfg["teacher_3d"]["version"] == "v1" and cfg["geo_loss"]["mode"] == "current"
    common = {"max_views", "enable_3d", "xyz_scale", "min_mask_fraction", "log_area_clip"}
    kwargs = {key if key in common or key.startswith("three_d_cycle_") else "visual_hull_"+key: value
              for key, value in cfg["teacher"].items()}
    return TargetGeometryEffectTeacher(**kwargs), cfg


@torch.no_grad()
def paired_quality(mask_root, mm, geometry_root, gm, *, sample_windows=4096, audit_seed=42):
    teacher, config = effect_teacher()
    ma = {k: _array(mask_root, mm, k) for k in ("masks", "valid", "confidence", "source_frame_indices", "episode_ends")}
    ga = {k: _array(geometry_root, gm, k) for k in ("intrinsics", "world_to_camera", "view_valid")}
    source = np.asarray(ma["source_frame_indices"])
    episodes = np.searchsorted(ma["episode_ends"], source, side="right")
    task_ids = episodes // 550
    rng = np.random.default_rng(audit_seed)
    quota, remainder = divmod(sample_windows, 50)
    positions = np.concatenate([rng.choice(np.flatnonzero(task_ids == t), quota+int(t < remainder), replace=False)
                                for t in range(50)])
    sources = source[positions]
    offset = mm["observation_offsets"][-1]
    assert mm["observation_offsets"] == [0, 16]
    endpoint_valid = sources+offset < ma["episode_ends"][episodes[positions]]
    endpoints = np.minimum(sources+offset, ma["episode_ends"][episodes[positions]]-1)
    endpoint_positions = np.searchsorted(source, endpoints)
    np.testing.assert_array_equal(source[endpoint_positions], endpoints)
    results = []
    for start in range(0, len(positions), 32):
        stop = min(start+32, len(positions))
        kwargs = {}
        for side, indexes, frames in (("current", positions[start:stop], sources[start:stop]),
                                      ("endpoint", endpoint_positions[start:stop], endpoints[start:stop])):
            masks = np.unpackbits(ma["masks"][indexes], axis=-1, count=mm["width"], bitorder="big")
            valid = np.array(ma["valid"][indexes], copy=True)
            views = np.array(ga["view_valid"][frames], copy=True)
            if side == "endpoint":
                valid &= endpoint_valid[start:stop, None]
                views &= endpoint_valid[start:stop, None]
            kwargs.update({side+"_masks": torch.from_numpy(masks).float().unsqueeze(2),
                side+"_mask_validity": torch.from_numpy(valid).bool(),
                side+"_mask_confidence": torch.from_numpy(np.array(ma["confidence"][indexes])).float(),
                side+"_intrinsics": torch.from_numpy(np.array(ga["intrinsics"][frames])).float(),
                side+"_world_to_camera": torch.from_numpy(np.array(ga["world_to_camera"][frames])).float(),
                side+"_view_validity": torch.from_numpy(views).bool(),
                side+"_image_sizes": torch.tensor(gm["image_sizes_hw"]).unsqueeze(0).expand(stop-start,-1,-1)})
        targets = teacher(**kwargs)
        assert torch.isfinite(targets.values).all() and torch.isfinite(targets.weights).all(), "Non-finite paired teacher"
        usable = targets.validity & (targets.weights > 0)
        results.append(torch.stack((usable[:, :9].any(1), usable[:, 9:].all(1)), dim=1).numpy())
    valid = np.concatenate(results)

    def summarize(selector):
        values = valid[selector]
        return dict(sampled_windows=int(selector.sum()), usable_2d_windows=int(values[:,0].sum()),
                    usable_3d_windows=int(values[:,1].sum()), usable_2d_fraction=float(values[:,0].mean()),
                    usable_3d_fraction=float(values[:,1].mean()))
    return dict(overall=summarize(np.ones(len(positions), bool)),
        tasks={name:summarize(task_ids[positions] == t) for t,name in enumerate(OFFICIAL_TASK_NAMES)},
        audit_seed=audit_seed, task_balanced=True, endpoint_offsets=[0,16], teacher_config=config["teacher"],
        all_values_and_weights_finite=True, padded_endpoints_masked=True,
        limitation="Native sidecar resolution, before stochastic image augmentation/noise-band weighting; not measured training-step yield")


def audit(mask_root, geometry_root):
    mm, gm = _read(mask_root / "manifest.json"), _read(geometry_root / "manifest.json")
    expected = np.array([t*550+i for t in range(50) for i in range(50)])
    accounting = validate_partial_mask_store(mask_root, mm, check_masks=True)
    np.testing.assert_array_equal(_array(mask_root, mm, "selected_episode_indices"), expected)
    assert mm["source"] == "robotwin_simulator_native_target_actor_segmentation"
    assert mm["target_policy"] == "all_manipulated_task_objects_no_robot_arm_gripper_or_receptacle"
    assert mm["rgb_alignment"] == dict(required=True, sampled_frames_per_episode_camera=3, max_mae=2.0, min_psnr=35.0)
    for key, value in dict(format="target_geometry_v1", status="complete", num_cameras=3,
            coordinate_convention="opencv_x_right_y_down_z_forward", extrinsic_convention="world_to_camera",
            contains_sensor_depth=False, selected_task_indices=list(range(50))).items():
        assert gm[key] == value, key
    np.testing.assert_array_equal(np.flatnonzero(_array(geometry_root, gm, "episode_geometry_valid")), expected)
    for key in ("episode_starts", "episode_ends"):
        np.testing.assert_array_equal(_array(mask_root, mm, key), _array(geometry_root, gm, key))
    sources = _array(mask_root, mm, "source_frame_indices")
    assert _array(geometry_root, gm, "view_valid")[sources].all()
    for key in ("intrinsics", "world_to_camera"):
        assert np.isfinite(_array(geometry_root, gm, key)[sources]).all(), key
    protocol = _read(ROOT / "configs/eval/robotwin_geoeffect_full50_clean_epoch5_v1.json")

    legacy = _teacher_quality(protocol=protocol, mask_root=mask_root, mask_manifest=mm,
                              geometry_root=geometry_root, geometry_manifest=gm)
    gate = protocol["geometry_teacher"]["quality_gate"]
    blockers, primary = [], []
    if legacy["row_valid_fraction"] < gate["min_row_valid_fraction"] or legacy["mean_points_per_row"] < gate["min_mean_points_per_row"]:
        blockers.append("Overall single-frame visual-hull quality misses existing floor")
    for name,row in legacy["tasks"].items():
        if row["row_valid_fraction"] < gate["min_per_task_row_valid_fraction"] or row["mean_points_per_row"] < gate["min_per_task_mean_points_per_row"]:
            blockers.append(name+": below existing single-frame teacher floor")
        if row["row_valid_fraction"] >= gate["min_row_valid_fraction"] and row["mean_points_per_row"] >= gate["min_mean_points_per_row"]:
            primary.append(name)
    if len(primary) < gate["min_tasks_meeting_primary_quality"]:
        blockers.append(f"Only {len(primary)} tasks meet existing primary quality floor")
    paired = paired_quality(mask_root, mm, geometry_root, gm)
    for name,row in paired["tasks"].items():
        for kind in ("2d", "3d"):
            if row[f"usable_{kind}_windows"] == 0:
                blockers.append(f"{name}: no usable {kind} teacher in task-balanced paired sample; inspect before training")
    return dict(status="BLOCKED" if blockers else "PASS", blockers=blockers, mask_root=str(mask_root),
        geometry_root=str(geometry_root), episodes=2500, task_indices=list(range(50)),
        accounting=accounting, mask=audit_mask_store(mask_root), single_frame_visual_hull=legacy,
        existing_quality_gate=gate, primary_quality_tasks=primary, paired_effect_teacher=paired,
        every_task_has_sampled_2d_and_3d=all(r["usable_2d_windows"] > 0 and r["usable_3d_windows"] > 0 for r in paired["tasks"].values()),
        policy_training_started=False, formal_training_ready=False,
        formal_training_note="Teacher audit only; dedicated training-config preflight still required")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--geometry-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        report = audit(args.mask_root, args.geometry_root)
    except Exception as error:
        report = dict(status="BLOCKED", blockers=[repr(error)], policy_training_started=False)
    _write(args.output, report)
    print(json.dumps(report, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
