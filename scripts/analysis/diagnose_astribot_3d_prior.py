"""Real-mask geometry diagnostic using UNVERIFIED simulation mounting priors."""
import argparse
import itertools
import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq
import torch

from gae_wam.models.backbones.geometric_effect_alignment import TargetGeometryEffectTeacher


def stats(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return dict(n=len(a), median=float(np.median(a)) if len(a) else None,
                p95=float(np.quantile(a, .95)) if len(a) else None)


def camera_poses(model, state, names):
    data = mujoco.MjData(model)
    mapping = {}
    for part, model_part, count in [('torso', 'torso', 4), ('left_arm', 'arm_left', 7), ('right_arm', 'arm_right', 7)]:
        for i in range(count):
            mapping[f'{part}_state_{i}'] = f'astribot_{model_part}_joint_{i+1}'
    mapping.update(head_state_yaw='astribot_head_joint_1', head_state_pitch='astribot_head_joint_2')
    for name, joint in mapping.items():
        data.qpos[model.joint(joint).qposadr[0]] = state[names.index(name)]
    mujoco.mj_forward(model, data)
    poses = []
    for name in ['head_rgbd', 'left_wrist_rgbd', 'right_wrist_rgbd']:
        index = model.camera(name).id
        pose = np.eye(4)
        pose[:3, :3] = data.cam_xmat[index].reshape(3, 3) @ np.diag([1, -1, -1])
        pose[:3, 3] = data.cam_xpos[index]
        poses.append(np.linalg.inv(pose))
    return np.asarray(poses)


def triangulate(projections, centers, views):
    rows = []
    for v in views:
        p = projections[v]
        x, y = centers[v]
        rows.extend([x*p[2]-p[0], y*p[2]-p[1]])
    _, _, vt = np.linalg.svd(rows)
    point = vt[-1]
    if abs(point[3]) < 1e-9:
        return None
    return point / point[3]


def diagnose(store, model, episodes_per_root=2, pairs_per_episode=8, pose_function=None):
    pose_function = camera_poses if pose_function is None else pose_function
    manifest = json.loads((store/'manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise ValueError(f'Incomplete mask store: {store}')
    arrays = {k: np.load(store/v, mmap_mode='r') for k, v in manifest['files'].items() if v.endswith('.npy')}
    records = [json.loads(line) for line in (store/'episodes.jsonl').read_text().splitlines()]
    h, w = manifest['height'], manifest['width']
    k = np.asarray([[[748.0288,0,633.3759],[0,747.6880,355.1975],[0,0,1]],
                    [[323.31,0,318.715],[0,323.31,181.155],[0,0,1]],
                    [[323.31,0,318.715],[0,323.31,181.155],[0,0,1]]])
    k[:, 0] *= np.asarray([w/1280, w/640, w/640])[:, None]
    k[:, 1] *= np.asarray([h/720, h/360, h/360])[:, None]
    selected = arrays['selected_episode_indices']
    chosen = []
    represented_roots = sorted({records[int(ep)]['root_index'] for ep in selected})

    root_sample = [represented_roots[i] for i in np.unique(np.linspace(
        0,len(represented_roots)-1,min(4,len(represented_roots))).astype(int))]
    for root_index in root_sample:
        candidates = [pos for pos, ep in enumerate(selected) if records[int(ep)]['root_index'] == root_index]
        if candidates:
            chosen.extend(candidates[i] for i in np.unique(np.linspace(0, len(candidates)-1, min(episodes_per_root,len(candidates))).astype(int)))
    inputs = {prefix+'_'+field: [] for prefix in ['current','endpoint']
              for field in ['masks','mask_validity','mask_confidence','intrinsics','world_to_camera','image_sizes']}
    residuals, heldout, positive, inside, samples = [], [], [], [], []
    for pos in chosen:
        record = records[int(selected[pos])]
        root = Path(manifest['roots'][record['root_index']]['path'])
        info = json.loads((root/'meta/info.json').read_text())
        ep = record['local_episode']
        path = root/info['data_path'].format(episode_chunk=ep//int(info.get('chunks_size',1000)), episode_index=ep)
        state_key = 'joints_dict.joints_position_state'
        states = np.asarray(pq.read_table(path, columns=[state_key])[state_key].to_pylist())
        names = info['features'][state_key]['names']


        chassis = states[:, [names.index(f'chassis_state_{i}') for i in range(3)]]
        start = int(arrays['selected_stored_starts'][pos])
        for frame in np.unique(np.linspace(0, len(states)-17, pairs_per_episode).astype(int)):
            samples.append(dict(root=str(root), episode=ep, frame=int(frame),
                                chassis_state_span_native_units=np.ptp(chassis,axis=0).tolist()))
            for prefix, local in [('current',frame),('endpoint',frame+16)]:
                index = start+local
                masks = np.unpackbits(np.asarray(arrays['masks'][index]), axis=-1, count=w, bitorder='big')
                valid = np.asarray(arrays['valid'][index]).copy()
                poses = pose_function(model, states[local], names)
                for field,value in dict(masks=masks[:,None], mask_validity=valid,
                                        mask_confidence=np.asarray(arrays['confidence'][index]), intrinsics=k,
                                        world_to_camera=poses,image_sizes=np.tile([h,w],(3,1))).items():
                    inputs[prefix+'_'+field].append(value)
                centers = np.asarray([(np.argwhere(m)[:,::-1].mean(0) if m.any() else [np.nan,np.nan]) for m in masks])
                views = np.flatnonzero(valid & np.isfinite(centers).all(1))
                if len(views) < 2:
                    continue
                projections = k @ poses[:,:3]
                point = triangulate(projections,centers,views)
                if point is None:
                    continue
                projected = projections @ point
                positive.append(bool((projected[views,2]>0).all()))
                xy = projected[:,:2]/projected[:,2:]
                residuals.extend(np.linalg.norm(xy[views]-centers[views],axis=1).tolist())
                for v in views:
                    x,y = np.rint(xy[v]).astype(int)
                    inside.append(bool(projected[v,2]>0 and 0<=x<w and 0<=y<h and masks[v,y,x]))
                if len(views)==3:
                    for pair in itertools.combinations(views,2):
                        other = next(v for v in views if v not in pair)
                        point2 = triangulate(projections,centers,pair)
                        if point2 is not None:
                            q = projections[other] @ point2
                            if q[2]>0:
                                heldout.append(float(np.linalg.norm(q[:2]/q[2]-centers[other])))
    tensors = {key: torch.as_tensor(np.asarray(value),dtype=torch.bool if 'validity' in key else torch.float32) for key,value in inputs.items()}
    for prefix in ['current','endpoint']:
        tensors[prefix+'_view_validity'] = torch.ones((len(samples),3),dtype=torch.bool)
    teacher = TargetGeometryEffectTeacher(enable_3d=True)
    runs = {}
    with torch.no_grad():
        for variant in ['sim_mount_prior','wrist_translation_10mm','wrist_rotation_1deg','wrist_stream_swap']:
            kwargs = dict(tensors)
            if variant != 'sim_mount_prior':
                for prefix in ['current','endpoint']:
                    poses = torch.linalg.inv(tensors[prefix+'_world_to_camera']).clone()
                    delta = torch.eye(4)
                    if variant == 'wrist_stream_swap':
                        poses = poses[:,[0,2,1]]
                    elif variant == 'wrist_translation_10mm':
                        delta[0,3] = .01
                    else:
                        a = np.deg2rad(1)
                        delta[:3,:3] = torch.tensor([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
                    poses[:,1:] = poses[:,1:] @ delta
                    kwargs[prefix+'_world_to_camera'] = torch.linalg.inv(poses)
            out = teacher(**kwargs)
            valid = out.validity[:,9:].all(1)
            xyz = out.values[:,9:]*teacher.xyz_scale
            result = dict(metrics={key:float(value) for key,value in out.metrics.items()},
                          valid_pairs=int(valid.sum()),total_pairs=len(valid),
                          displacement_m=stats(torch.linalg.vector_norm(xyz[valid],dim=-1).numpy()))
            if variant == 'sim_mount_prior':
                baseline, base_valid = xyz.clone(),valid.clone()
                identity = dict(kwargs)
                for key in list(identity):
                    if key.startswith('endpoint_'):
                        identity[key] = identity[key.replace('endpoint_','current_',1)]
                result['identity_max_abs'] = float(teacher(**identity).values.abs().max())
            else:
                common = valid & base_valid
                result['effect_change_m_common_valid'] = stats(torch.linalg.vector_norm((xyz-baseline)[common],dim=-1).numpy())
            runs[variant] = result
    return dict(store=str(store),sampled_episodes=len(chosen),sampled_pairs=len(samples),samples=samples,
                sampled_root_indices=root_sample,represented_root_count=len(represented_roots),
                centroid_reprojection_error_mask_pixels=stats(residuals),
                heldout_view_centroid_error_mask_pixels=stats(heldout),
                triangulations_positive_depth_fraction=float(np.mean(positive)) if positive else None,
                reprojected_centroid_inside_mask_fraction=float(np.mean(inside)) if inside else None,
                mask_size_hw=[h,w],teacher_runs=runs,training_admission='HOLD',
                calibration_verified=False,absolute_3d_accuracy=None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mask-store',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output-json',type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    model = mujoco.MjModel.from_xml_path(str(args.model))
    report = diagnose(args.mask_store,model)
    report['model'] = str(args.model)
    report['assumptions'] = ['User head K and shared left/right wrist K at native resolution; no distortion correction.',
                             'MJCF installation poses are unverified simulation priors, not real calibration.',
                             'Camera names follow MJCF nodes without wrapper swaps or image flips.',
                             'Joint state and video frame indices assumed aligned; base-fixed model reference, no odometry applied.',
                             '3D effects are base-relative diagnostics, not verified world-frame displacements.',
                             'Silhouette centroid residuals are diagnostics, not point-correspondence accuracy.',
                             'Set/union or deformable masks do not establish a rigid object identity or rigid displacement.',
                             'Mask ground truth and object 3D ground truth unavailable; no training labels written.']
    args.output_json.parent.mkdir(parents=True,exist_ok=True)
    args.output_json.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='samples'},indent=2))


if __name__ == '__main__':
    main()
