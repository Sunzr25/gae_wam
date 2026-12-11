"""CPU-only negative-control checks; never emits training geometry sidecars."""
import argparse
import filecmp
import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.optimize import least_squares

from scripts.analysis.astribot_selfcalibration_20260907 import (
    K, LAGS, MODEL, MASK_STORE, camera_poses, correction, inv_t, residual,
    temporal_residual, summarize, triangulation_summary, write_json,
)
from gae_wam.models.backbones.geometric_effect_alignment import TargetGeometryEffectTeacher


def bounded_probes(source):
    cache = np.load(source/'correspondences.npz')
    observations = json.loads((source/'observations.json').read_text())
    ps = cache['poses'][:, 3]
    p, q, obs = [cache[k] for k in ['p', 'q', 'observation_index']]
    tp, tq, ta, tb = [cache[k] for k in ['temporal_p', 'temporal_q', 'temporal_a', 'temporal_b']]
    groups = np.array([observations[i]['group'] for i in obs])
    tgroups = np.array([observations[i]['group'] for i in ta])
    fit, dev = groups == 'fit', groups == 'development'
    tf, td = tgroups == 'fit', tgroups == 'development'
    weights = np.sqrt(20 / np.bincount(obs)[obs])
    _, inverse, counts = np.unique(np.c_[ta, tb], axis=0, return_inverse=True, return_counts=True)
    tw = np.sqrt(20 / counts[inverse])
    tw *= np.sqrt(len(np.unique(obs[fit])) / len(np.unique(inverse[tf])))
    bound = np.tile(np.r_[np.full(3, np.deg2rad(30)), np.full(3, .1)], 2)
    results = []
    for head_roll in [0., np.pi]:
        for wrist_roll in [0., np.pi]:
            seed = np.zeros(12); seed[2] = head_roll; seed[8] = wrist_roll
            def loss(delta):
                x = seed + delta
                return np.r_[residual(x, ps, obs[fit], p[fit], q[fit])*weights[fit],
                             temporal_residual(x, ps, ta[tf], tb[tf], tp[tf], tq[tf])*tw[tf]]
            fitted = least_squares(loss, np.zeros(12), bounds=(-bound, bound),
                                   loss='soft_l1', f_scale=2., max_nfev=120, x_scale='jac')
            x = seed + fitted.x
            item = dict(head_roll_start=head_roll, wrist_roll_start=wrist_roll,
                        x=x.tolist(), nfev=fitted.nfev,
                        active_bounds=int(np.sum(np.isclose(abs(fitted.x), bound, atol=1e-5))))
            for group, rows, tr in [('fit', fit, tf), ('development', dev, td)]:
                item[group] = summarize(residual(x, ps, obs[rows], p[rows], q[rows]))
                item[group]['geometry'] = triangulation_summary(x, ps, obs[rows], p[rows], q[rows])
                item[group]['temporal'] = summarize(temporal_residual(x, ps, ta[tr], tb[tr], tp[tr], tq[tr]))
            results.append(item)
            print('bounded exploratory probe:', json.dumps(item), flush=True)
    return dict(status='EXPLORATORY_NOT_CALIBRATION', candidates=results,
                bounds='Per rotvec coordinate +/-30 degrees from 0/pi starts; each translation coordinate +/-0.10m. These are sensitivity assumptions, not measured hardware bounds.',
                holdout_used=False, fit_stereo_frames=len(np.unique(obs[fit])),
                fit_stereo_episodes=len({observations[i]['episode'] for i in obs[fit]}),
                limitations='Axis-angle coordinate bounds are not a geodesic rotation bound; no positive-depth residual was optimized; no candidate promoted.')


def teacher_check(source, exploratory_candidate=None, episodes_override=None):
    report = json.loads((source/'calibration_fit_report.json').read_text())
    selection = json.loads((source/'source_manifest.json').read_text())
    if episodes_override is not None:
        selection['episodes'] = episodes_override
    best = report['selected'] if exploratory_candidate is None else dict(exploratory_candidate, wrist_parent=2, lag_frames=0)
    x = np.array(best['x'])
    group = 'holdout' if exploratory_candidate is None else 'development'
    label = 'rejected_fit_negative_control' if exploratory_candidate is None else 'bounded_exploratory_not_validated'
    manifest = json.loads((MASK_STORE/'manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise ValueError('Only completed mask stores may be read')
    arrays = {k: np.load(MASK_STORE/v, mmap_mode='r') for k, v in manifest['files'].items() if v.endswith('.npy')}
    records = [json.loads(s) for s in (MASK_STORE/'episodes.jsonl').read_text().splitlines()]
    model = mujoco.MjModel.from_xml_path(str(MODEL)); data = mujoco.MjData(model)
    h, w = manifest['height'], manifest['width']
    k = K[[0, 1, 1]].copy(); k[:, 0] *= w/640; k[:, 1] *= h/360
    inputs = {prefix+'_'+key: [] for prefix in ['current', 'endpoint']
              for key in ['masks', 'mask_validity', 'mask_confidence', 'intrinsics', 'image_sizes', 'view_validity']}
    poses = {prefix: [] for prefix in ['current', 'endpoint']}
    lagged = {prefix: [] for prefix in ['current', 'endpoint']}
    samples = []
    for entry in selection['episodes']:
        if entry['group'] != group:
            continue
        ep = entry['episode']; root = Path(selection['source_root'])
        info = json.loads((root/'meta/info.json').read_text())
        key = 'joints_dict.joints_position_state'
        path = root/info['data_path'].format(episode_index=ep, episode_chunk=ep//info.get('chunks_size',1000))
        states = np.asarray(pq.read_table(path, columns=[key])[key].to_pylist())
        names = info['features'][key]['names']
        hits = [pos for pos, gid in enumerate(arrays['selected_episode_indices'])
                if records[int(gid)]['root_index'] == 1 and records[int(gid)]['local_episode'] == ep]
        staged_root = Path(manifest['roots'][1]['path'])
        if len(hits) != 1 or not filecmp.cmp(path, staged_root/path.relative_to(root), shallow=False):
            raise ValueError('Mask/source episode mismatch')
        for view in ['head','right']:
            rel = info['video_path'].format(episode_index=ep, episode_chunk=ep//info.get('chunks_size',1000), video_key=f'images_dict.{view}.rgb')
            if not filecmp.cmp(root/rel, staged_root/rel, shallow=False):
                raise ValueError('Mask/source video identity mismatch')
        start = int(arrays['selected_stored_starts'][hits[0]])
        for frame in np.linspace(4, len(states)-21, 8).astype(int):
            samples.append(dict(episode=ep, frame=int(frame), endpoint=int(frame+16)))
            for prefix, f in [('current', frame), ('endpoint', frame+16)]:
                idx = start+f
                masks = np.unpackbits(np.asarray(arrays['masks'][idx]), axis=-1, count=w, bitorder='big')
                values = dict(masks=masks[:, None], mask_validity=np.asarray(arrays['valid'][idx]),
                              mask_confidence=np.asarray(arrays['confidence'][idx]), intrinsics=k,
                              image_sizes=np.tile([h,w], (3,1)), view_validity=[True,False,True])
                for field, value in values.items():
                    inputs[prefix+'_'+field].append(value)
                poses[prefix].append(camera_poses(model, data, states[f], names))
                c = camera_poses(model, data, states[f+best['lag_frames']], names)
                c[0] = c[0] @ correction(x[:6])
                c[2] = c[best['wrist_parent']] @ correction(x[6:])
                lagged[prefix].append(c)
    tensors = {key: torch.as_tensor(np.asarray(value), dtype=torch.bool if 'validity' in key else torch.float32)
               for key, value in inputs.items()}
    runs = {}
    variants = [('simulation_prior', poses), (label, lagged)]
    if exploratory_candidate is not None:
        for variant in ['wrist_translation_10mm', 'wrist_rotation_1deg']:
            delta = np.zeros(6)
            delta[3 if variant == 'wrist_translation_10mm' else 1] = .01 if variant == 'wrist_translation_10mm' else np.deg2rad(1)
            changed = {prefix: np.array(value).copy() for prefix, value in lagged.items()}
            for prefix in changed:
                changed[prefix][:, 2] = changed[prefix][:, 2] @ correction(delta)
            variants.append((variant, changed))
    for cycle in [0., .2]:
        teacher = TargetGeometryEffectTeacher(enable_3d=True, three_d_cycle_consistency_scale=cycle,
                                             three_d_cycle_min_confidence=.1 if cycle else 0.)
        for variant, cams in variants:
            kwargs = dict(tensors)
            for prefix in poses:
                kwargs[prefix+'_world_to_camera'] = torch.tensor(inv_t(np.array(cams[prefix])), dtype=torch.float32)
            with torch.no_grad():
                out = teacher(**kwargs)
                valid = out.validity[:, 9:].all(1)
                xyz = out.values[:, 9:] * teacher.xyz_scale
                identity = dict(kwargs)
                for key in kwargs:
                    if key.startswith('endpoint_'):
                        identity[key] = kwargs[key.replace('endpoint_', 'current_', 1)]
                ident = teacher(**identity)
            runs[f'{variant}_cycle_{cycle}'] = dict(total_pairs=len(samples), valid_3d_pairs=int(valid.sum()),
                per_sample_valid=valid.tolist(), per_sample_xyz_m=xyz.tolist(),
                per_sample_confidence=out.weights[:, 9:].mean(1).tolist(),
                finite=bool(torch.isfinite(out.values).all() and torch.isfinite(out.weights).all()),
                identity_max_abs=float(ident.values.abs().max()),
                metrics={key: float(value) for key, value in out.metrics.items()})
            if variant == label:
                reference_xyz, reference_valid = xyz.clone(), valid.clone()
            elif variant.startswith('wrist_'):
                common = valid & reference_valid
                changes = torch.linalg.vector_norm(xyz[common]-reference_xyz[common], dim=-1).numpy()
                runs[f'{variant}_cycle_{cycle}']['sensitivity'] = dict(common_valid_pairs=int(common.sum()),
                    valid_set_changed_pairs=int((valid != reference_valid).sum()),
                    delta_xyz_change_m_median=float(np.median(changes)) if len(changes) else None,
                    delta_xyz_change_m_max=float(np.max(changes)) if len(changes) else None)
    return dict(status='NOT_ADMITTED_FOR_TRAINING', group=group, samples=samples, runs=runs,
                source_identity='Sampled parquet and head/right videos byte-compared against staged mask sources; all identical.',
                views='head+right; left explicitly disabled because no fitted left mounting',
                meaning='Teacher validity is an internal consistency indicator, not metric ground-truth accuracy. Rejected extrinsics are a negative control only.',
                absolute_3d_accuracy=None, labels_written=False, robot_connected=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--teacher-only', action='store_true', help='Resume diagnostics from existing frozen bounded_probes.json without refitting')
    args = parser.parse_args()
    if args.output.exists() and not args.teacher_only:
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=args.teacher_only)
    torch.set_num_threads(1)
    if not args.teacher_only:
        write_json(args.output/'bounded_probes.json', bounded_probes(args.source))
    for name in ['teacher_diagnostic.json', 'bounded_development_teacher.json']:
        if (args.output/name).exists():
            raise FileExistsError(args.output/name)
    result = teacher_check(args.source)
    write_json(args.output/'teacher_diagnostic.json', result)
    print(json.dumps(result, indent=2), flush=True)
    probes = json.loads((args.output/'bounded_probes.json').read_text())['candidates']
    eligible = [r for r in probes if r['development']['geometry']['positive_depth_fraction'] >= .8]
    if eligible:
        selected = min(eligible, key=lambda r: r['development']['median']+r['development']['temporal']['median'])
        result = teacher_check(args.source, selected)
        write_json(args.output/'bounded_development_teacher.json', result)
        print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
