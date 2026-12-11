"""Offline trial of real reset files, never robot control or training geometry."""
import json
from pathlib import Path

import h5py
import mujoco
import numpy as np
import pyarrow.parquet as pq
import torch

from scripts.analysis.diagnose_astribot_3d_prior import camera_poses, diagnose, stats


def main():
    torch.set_num_threads(4)
    base = Path('/data/user/mask3dimagewam')
    assets = Path('/data/mycroft/lingbot-va-codex/assets')
    model_path = Path('/data/user/projects/astribot_simulation/astribot_descriptions/mjcf/astribot_s1_mjcf/astribot_s1_with_gripper_without_texture.xml')
    model = mujoco.MjModel.from_xml_path(str(model_path))
    output = base/'maskimagewam/artifacts/astribot_real_masks/selection_3000_v3/real_initial_pose_trial'
    output.mkdir(parents=True,exist_ok=True)
    cases = [('pnp', 'pnp', 'selected_3000_v3/pnp_validation_target_v6'),
             ('fold_towel', 'fold_cloth', 'selected_1700_v2/fold_towel_smoke_target_v6')]
    for task, asset, relative_store in cases:
        pose_file = assets/f'{asset}_pose.hdf5'
        with h5py.File(pose_file,'r') as f:
            reset = np.asarray(f['joints_dict/joints_position_command'][0])
        assert reset.shape == (25,) and np.isfinite(reset).all()
        reference = pq.read_table(assets/f'{asset}_pose.parquet', columns=['joints_dict.joints_position_command'])
        commands = np.asarray(reference['joints_dict.joints_position_command'].to_pylist())
        distances = np.max(np.abs(commands-reset),axis=1)
        store = base/'data/astribot_real_masks'/relative_store
        baseline = diagnose(store, model, episodes_per_root=1, pairs_per_episode=4)
        deltas, head_deltas, pose_changes = [], [], []
        def frozen(model, state, names):


            ids = [i for i,name in enumerate(names) if name.startswith(('torso_','left_arm_','right_arm_'))]
            head = [names.index('head_state_yaw'),names.index('head_state_pitch')]
            deltas.extend(np.abs(state[ids]-reset[ids]).tolist())
            head_deltas.extend(np.abs(state[head]-reset[head]).tolist())
            current = np.linalg.inv(camera_poses(model,state,names))
            fixed = np.linalg.inv(camera_poses(model,reset,names))
            pose_changes.extend(np.linalg.norm(current[:,:3,3]-fixed[:,:3,3],axis=1).tolist())
            return np.linalg.inv(fixed)
        control = diagnose(store, model, episodes_per_root=1, pairs_per_episode=4, pose_function=frozen)
        report = dict(task=task,pose_file=str(pose_file),model=str(model_path),
                      reference_parquet=str(assets/f'{asset}_pose.parquet'),
                      closest_reference_command_row=int(distances.argmin()),
                      closest_reference_command_max_abs=float(distances.min()),
                      torso_arm_reset_vs_sampled_state_abs_radians=stats(deltas),
                      head_reset_vs_sampled_state_abs_radians=stats(head_deltas),
                      camera_position_change_from_freezing_m=stats(pose_changes),
                      measured_state_baseline=baseline,frozen_reset_negative_control=control,
                      training_admission='HOLD',robot_connected=False,training_geometry_written=False,
                      limitations=['Reset files contain commands, not camera extrinsics or per-frame state.',
                                   '25D ordering assumed from SDK convention; source HDF5 has no names/rig provenance.',
                                   'Camera mounts remain the same unverified MJCF priors in both conditions.',
                                   'Frozen reset control ignores actual head and wrist movement; never use as labels.',
                                   'Using reset only to initialize FK then assigning all measured camera-chain joints leaves the same camera poses as baseline.',
                                   'Source pose files are not established as initial states of these selected episodes.'])
        (output/f'{task}.json').write_text(json.dumps(report,indent=2)+'\n')
        def compact(d):
            run=d['teacher_runs']['sim_mount_prior']
            return dict(pairs=run['total_pairs'],valid_3d_pairs=run['valid_pairs'],
                        reprojection_median_pixels=d['centroid_reprojection_error_mask_pixels']['median'])
        print(json.dumps(dict(task=task,baseline=compact(baseline),frozen_control=compact(control),
                              joint_difference=report['torso_arm_reset_vs_sampled_state_abs_radians'],
                              camera_position_change=report['camera_position_change_from_freezing_m']),indent=2),flush=True)


if __name__ == '__main__':
    main()
