"""Bounded sample gate, never launches training or evaluates a policy."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
TASK = 'pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate'
DATASET = Path('/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2/libero_spatial_no_noops_lerobot')


def retained_indices(actions):
    kept = []
    for i, action in enumerate(actions):
        no_motion = np.linalg.norm(action[:-1]) < 1e-4
        no_grip_change = not kept or action[-1] == actions[kept[-1], -1]
        if not (no_motion and no_grip_change):
            kept.append(i)
    return np.asarray(kept, dtype=np.int64)


def normalize_actions(actions):
    normalized = np.asarray(actions, dtype=np.float32).copy()
    normalized[:, -1] = (1. - normalized[:, -1])/2.
    return normalized


def unique_match(reference, demos):
    matches = []
    for name, actions in demos.items():
        idx = retained_indices(actions)
        source = normalize_actions(actions)[idx]
        if source.shape == reference.shape and np.allclose(source, reference, atol=1e-6, rtol=0):
            matches.append((name, idx))
    if len(matches) != 1:
        raise ValueError(f'Expected one complete filtered-action match, found {len(matches)}')
    return matches[0]


def read_reference(ep):
    table = pq.read_table(DATASET / f'data/chunk-000/episode_{ep:06d}.parquet')
    return {k: np.asarray(table[k].to_pylist()) for k in ('action', 'observation.states.joint_state',
                'observation.states.ee_state', 'observation.states.gripper_state')}


def joint_comparison(group, reference, indices):
    records = []
    raw = group['obs/joint_states'][()]
    for shift in (-1, 0, 1):
        selected = indices+shift
        valid = (selected >= 0) & (selected < len(raw))
        error = np.abs(raw[selected[valid]] - reference['observation.states.joint_state'][valid])
        records.append(dict(source_index_shift=shift, compared_frames=int(valid.sum()),
                            max_abs_rad=float(error.max()), mean_abs_rad=float(error.mean())))
    return records


def replay_sample(handle, matches, output):
    import av
    import cv2
    import mujoco
    import robosuite
    from libero.libero.envs.env_wrapper import ControlEnv
    from scipy.spatial.transform import Rotation
    assert mujoco.__version__ == '3.3.2' and robosuite.__version__ == '1.4.0'
    bddl = REPO / 'third_party/LIBERO/libero/libero/bddl_files/libero_spatial' / (TASK+'.bddl')
    env = ControlEnv(bddl_file_name=str(bddl), use_camera_obs=False, has_renderer=False,
                     has_offscreen_renderer=True, camera_heights=512, camera_widths=512,
                     ignore_done=True)
    results = []
    try:
        for record in matches:
            ep, name = record['episode'], record['source_demo']
            reference = read_reference(ep)
            source = handle['data'][name]
            actions, states = source['actions'][()], source['states'][()]
            idx = np.asarray(record['source_action_indices'])
            n = len(idx)
            np.random.seed(0)
            env.seed(0)
            env.reset()
            obs = env.set_init_state(states[0])
            for _ in range(10):
                obs, _, _, _ = env.step([0., 0., 0., 0., 0., 0., -1.])
            samples = sorted(set(np.linspace(0, n-1, 8, dtype=int).tolist()))
            joint_errors, eef_errors, rotation_errors, objects, frame_errors = [], [], [], [], []
            sampled_rgb = {}
            for cam, key in [('agentview','image'),('robot0_eye_in_hand','wrist_image')]:
                video = DATASET/f'videos/chunk-000/observation.images.{key}/episode_{ep:06d}.mp4'
                with av.open(str(video)) as container:
                    sampled_rgb[cam] = {t: frame.to_ndarray(format='rgb24')
                                        for t, frame in enumerate(container.decode(video=0)) if t in samples}
                if set(sampled_rgb[cam]) != set(samples):
                    raise ValueError(f'Missing decoded sample frames in {video}')
            for t, raw_index in enumerate(idx):
                    joint_errors.append(np.abs(np.asarray(obs['robot0_joint_pos']) - reference['observation.states.joint_state'][t]))
                    eef_errors.append(np.linalg.norm(np.asarray(obs['robot0_eef_pos']) - reference['observation.states.ee_state'][t, :3]))
                    q = Rotation.from_quat(obs['robot0_eef_quat'])
                    r = Rotation.from_rotvec(reference['observation.states.ee_state'][t, 3:6])
                    rotation_errors.append((q.inv()*r).magnitude())
                    objects.append(env.sim.data.body_xpos[env.env.obj_body_id['akita_black_bowl_1']].copy())
                    if t in samples:
                        for cam, frames in sampled_rgb.items():
                            rgb = frames[t]
                            rendered = env.sim.render(camera_name=cam, width=512, height=512)[::-1, ::-1].copy()

                            mae = float(np.abs(rgb.astype(float)-rendered.astype(float)).mean())
                            frame_errors.append(dict(frame=t, camera=cam, mae_255=mae))
                            cv2.imwrite(str(output/f'ep{ep}_{cam}_f{t}_pair.jpg'),
                                        cv2.cvtColor(np.concatenate([rgb,rendered],axis=1),cv2.COLOR_RGB2BGR))
                    obs, _, _, _ = env.step(actions[raw_index].tolist())
            joints, eef, rotation = np.array(joint_errors), np.array(eef_errors), np.array(rotation_errors)
            results.append(dict(episode=ep, frames=n, joint_max_rad=float(joints.max()), joint_p95_rad=float(np.percentile(joints,95)),
                                ee_max_m=float(eef.max()), ee_p95_m=float(np.percentile(eef,95)),
                                rotation_max_deg=float(np.rad2deg(rotation.max())),
                                rotation_p95_deg=float(np.rad2deg(np.percentile(rotation,95))),
                                rgb=frame_errors,
                                object_displacement_m=(np.asarray(objects)[-1]-objects[0]).tolist()))
            np.savez_compressed(output/f'ep{ep}_sample_states.npz', positions_world=np.asarray(objects),
                                joint_error=joints, ee_error=eef, rotation_error=rotation)
            print(json.dumps(results[-1]), flush=True)
    finally:
        env.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-hdf5', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replay-sample', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status='MAPPING_UNAVAILABLE_SKIP', fixed_episodes=[0,1,2], matches=[], training_started=False,
                  thresholds=dict(action_atol=1e-6, joint_p95_rad=.01, ee_p95_m=.002,
                                  rotation_p95_deg=1., max_sample_frame_mae_255=15.))
    try:
        with h5py.File(args.source_hdf5, 'r') as handle:
            demos = {name: group['actions'][()] for name, group in handle['data'].items()}
            report['source_demo_count'] = len(demos)
            for ep in report['fixed_episodes']:
                reference = read_reference(ep)
                name, idx = unique_match(reference['action'], demos)
                report['matches'].append(dict(episode=ep, source_demo=name, source_action_indices=idx.tolist(),
                                             source_joint_comparison=joint_comparison(handle['data'][name],reference,idx)))
            report['status'] = 'MAPPING_PASS_STATE_NOT_CHECKED'
            if args.replay_sample:
                report['replay'] = replay_sample(handle,report['matches'],args.output)
                limits = report['thresholds']
                passed = all(r['joint_p95_rad']<=limits['joint_p95_rad'] and r['ee_p95_m']<=limits['ee_p95_m']
                             and r['rotation_p95_deg']<=limits['rotation_p95_deg']
                             and max(v['mae_255'] for v in r['rgb'])<=limits['max_sample_frame_mae_255']
                             for r in report['replay'])
                report['status'] = 'NUMERIC_SAMPLE_PASS_REVIEW_OBJECT_RGB' if passed else 'SAMPLE_MISMATCH_SKIP'
    except Exception as exc:
        if report['status'] == 'MAPPING_PASS_STATE_NOT_CHECKED':
            report['status'] = 'VALIDATION_ERROR_SKIP'
        report['error'] = f'{type(exc).__name__}: {exc}'
    (args.output/'pilot_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2), flush=True)


if __name__ == '__main__':
    main()
