"""Admit existing FK-prior candidates into a NEW run-owned cache, never edit exports."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.data.prepare_astribot_four_task_imagewam import PLAN, PROFILES

TEACHER_ROOT = Path('/data/user/mask3dimagewam/data/astribot_four_tasks_full_v1/teachers')


def ready_source(profile, spec):
    source = TEACHER_ROOT / f'{profile}_target'
    if not (source / 'complete.json').exists():
        raise RuntimeError(f'Teacher pending: {source}; no automatic 2D-only fallback')
    complete = json.loads((source / 'complete.json').read_text())
    descriptor = json.loads((source / 'manifest.json').read_text())
    if not complete['complete'] or not complete['finite'] or complete['episodes'] != spec['source_episodes'] or complete['windows'] != spec['source_frames']:
        raise ValueError('Teacher is incomplete or differs from the full-data selection')
    if not complete['candidate_three_d_valid']:
        raise ValueError('No valid 3D candidate; do not label this 2D+3D')
    if descriptor['format'] != 'astribot_dense_effect_v1' or descriptor['endpoint_offset'] != 16 or descriptor['stride'] != 1 or descriptor['effect_dim'] != 12 or not descriptor['candidate_3d']:
        raise ValueError('Wrong teacher format or endpoint protocol')
    mask_manifest = json.loads((Path(descriptor['mask_store']) / 'manifest.json').read_text())
    if [r['path'] for r in mask_manifest['roots']] != spec['dataset_dirs'] or mask_manifest['generation_signature'] != descriptor['generation_signature']:
        raise ValueError('Teacher mask roots/generation differ from the selected source data')
    return source, descriptor, complete


def merge_episode(data, record, mask_record):
    n = record['frames']
    for a, b in (('root_index', 'root_index'), ('episode_index', 'local_episode'), ('frames', 'length'), ('task', 'task')):
        if record[a] != mask_record[b]:
            raise ValueError(f'Teacher/source identity mismatch: {a}')
    current = np.arange(n)
    endpoint = np.minimum(current + 16, n - 1)
    for key, expected in dict(current_local_frame=current, endpoint_local_frame=endpoint,
                              current_source_frame=current + mask_record['global_start'],
                              endpoint_source_frame=endpoint + mask_record['global_start'],
                              endpoint_clamped=current + 16 >= n).items():
        if not np.array_equal(data[key], expected):
            raise ValueError(f'Teacher frame identity mismatch: {key}')
    result = {}
    for key, candidate in (('values', 'candidate_xyz_normalized'), ('weights', 'candidate_weights'), ('validity', 'candidate_validity')):
        if data[key].shape != (n, 12) or data[candidate].shape != (n, 3):
            raise ValueError('Teacher width or episode length mismatch')
        if not np.isfinite(data[key]).all() or not np.isfinite(data[candidate]).all():
            raise ValueError('Nonfinite teacher cache')
        result[key] = np.concatenate((data[key][:, :9], data[candidate]), axis=1)
    if result['validity'].dtype != np.bool_ or np.any((result['weights'] < 0) | (result['weights'] > 1)):
        raise ValueError('Invalid teacher confidence or validity type')

    result['weights'] *= result['validity']
    result['values'][~result['validity']] = 0
    return result


def prepare(profile, spec, output):
    source, descriptor, complete = ready_source(profile, spec)
    if output.exists():
        saved = json.loads((output / 'manifest.json').read_text())
        if saved['profile'] != profile or saved['source_descriptor'] != descriptor or saved['source_complete'] != complete:
            raise ValueError('Existing run teacher cache differs; refuse overwrite')
        return saved
    mask_root = Path(descriptor['mask_store'])
    mask_manifest = json.loads((mask_root / 'manifest.json').read_text())
    mask_records = {r['global_episode']: r for r in
                    map(json.loads, (mask_root / mask_manifest['files']['episodes']).read_text().splitlines())}
    arrays = {k: [] for k in ('values', 'weights', 'validity')}
    episodes, offset, split_counts = [], 0, {}
    for split, records in spec['splits'].items():
        count = dict(windows=0, two_d_any_valid=0, three_d_valid=0)
        for record in records:
            ep = record['global_episode']
            with np.load(source / f'episode-{ep:06d}.npz', allow_pickle=False) as z:
                merged = merge_episode(z, record, mask_records[ep])
            for key in arrays:
                arrays[key].append(merged[key])
            episodes.append({k: record[k] for k in ('global_episode', 'root_index', 'episode_index', 'frames', 'task')} | dict(offset=offset, split=split))
            offset += record['frames']
            count['windows'] += record['frames']
            count['two_d_any_valid'] += int(merged['validity'][:, :9].any(1).sum())
            count['three_d_valid'] += int(merged['validity'][:, 9:].all(1).sum())
        split_counts[split] = count
    if not split_counts['train']['three_d_valid']:
        raise ValueError('No train-split 3D supervision')
    manifest = dict(profile=profile, admission='candidate_fk_uncalibrated_v1',
                    calibration_verified=False, xyz_scale=[.2, .2, .2],
                    source=str(source), source_descriptor=descriptor, source_complete=complete,
                    source_exports_modified=False, episodes=episodes, split_counts=split_counts,
                    note='2D: saved values[:9]; 3D: candidate_xyz_normalized. Same exported confidence/validity; all image/action windows retained. Target role only, including pack_gift; container role not added.')
    output.mkdir(parents=True)
    for key, chunks in arrays.items():
        np.save(output / f'{key}.npy', np.concatenate(chunks))
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('preflight', 'prepare'))
    p.add_argument('--profile', choices=PROFILES, required=True)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    spec = json.loads(PLAN.read_text())['profiles'][a.profile]
    if a.mode == 'preflight':
        source, descriptor, complete = ready_source(a.profile, spec)
        print(json.dumps(dict(source=str(source), admission='candidate_fk_uncalibrated_v1', calibration_verified=False, complete=complete), indent=2))
    else:
        if a.output is None:
            p.error('--output required')
        manifest = prepare(a.profile, spec, a.output)
        print(json.dumps(dict(profile=a.profile, admission=manifest['admission'], split_counts=manifest['split_counts']), indent=2))


if __name__ == '__main__':
    main()
