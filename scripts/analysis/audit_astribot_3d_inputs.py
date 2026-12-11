"""Inspect the selected real data and exercise the actual teacher's 3D input boundary."""
import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import numpy as np
import pyarrow.parquet as pq
import torch

from gae_wam.models.backbones.geometric_effect_alignment import TargetGeometryEffectTeacher


GEOMETRY = re.compile(
    r'intrinsic|extrinsic|calibr|world_to_camera|camera_to_world|camera_pose|'
    r'camera_matrix|camera_info|hand.?eye|distort', re.I
)
STATE = 'cartesian_so3_dict.cartesian_pose_state'


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def data_path(row, info):
    index = int(row['episode_index'])
    return Path(row['root']) / info['data_path'].format(
        episode_index=index, episode_chunk=index // int(info['chunks_size'])
    )


def inspect_episode(row, infos):
    path = data_path(row, infos[row['root']])
    pf = pq.ParquetFile(path)
    fields = pf.schema_arrow.names
    assert pf.metadata.num_rows == row['frames'], str(path)
    return {
        'profile': row['profile'], 'root': row['original_root'],
        'episode_index': row['episode_index'],
        'geometry_columns': [key for key in fields if GEOMETRY.search(key)],
        'depth_columns': [key for key in fields if 'depth' in key.lower()],
        'timestamp_columns': [key for key in fields if 'timestamp' in key.lower()],
        'parquet_metadata_keys': [key.decode() for key in (pf.schema_arrow.metadata or {})],
    }


def inspect_parent_motion(row, info):
    """Record motion in native source units, not inferred camera poses."""
    values = np.asarray(pq.read_table(data_path(row, info), columns=[STATE])[STATE].to_pylist())
    names = info['features'][STATE]['names']
    span = np.ptp(values, axis=0)
    result = {'root': row['original_root'], 'episode_index': row['episode_index']}
    for name in ('head_state_yaw', 'head_state_pitch'):
        result[name + '_span_source_units'] = float(span[names.index(name)])
    for part in ('torso', 'left_arm', 'right_arm'):
        ids = [names.index(f'{part}_state_{axis}') for axis in range(3)]
        result[part + '_xyz_range_norm_source_units'] = float(np.linalg.norm(span[ids]))
    result['head_state_fields'] = [key for key in names if key.startswith('head_')]
    return result


def constant(path, name):

    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            value = node.value.args[0] if isinstance(node.value, ast.Call) else node.value
            return np.asarray(ast.literal_eval(value), dtype=float)
    raise KeyError((path, name))


def inspect_head_candidates():
    specs = [
        (Path('/data/user/astribot_eval/script/base/hist_trace.py'), 'T_HEAD_TO_CAM', 'CAMERA_MATRIX_HEAD'),
        (Path('/data/mycroft/astribot_data/DSPv2/dataset/constants.py'), 'T_HEAD_CAM', 'CAM_INTRINSIC'),
    ]
    result, transforms = [], []
    for path, t_name, k_name in specs:
        transform, intrinsics = constant(path, t_name), constant(path, k_name)
        rotation = transform[:3, :3]
        result.append({
            'path': str(path), 'transform_variable': t_name, 'intrinsics_variable': k_name,
            'intrinsics': intrinsics.tolist(), 'camera_to_head': transform.tolist(),
            'rotation_determinant': float(np.linalg.det(rotation)),
            'rotation_orthogonality_max_abs': float(np.max(np.abs(rotation.T @ rotation - np.eye(3)))),
            'applicable_capture_rig_verified': False, 'wrist_calibration_in_this_file': False,
        })
        transforms.append(transform)
    relative_r = transforms[0][:3, :3].T @ transforms[1][:3, :3]
    return {'candidates': result,
            'translation_difference_source_units': float(np.linalg.norm(transforms[0][:3, 3] - transforms[1][:3, 3])),
            'rotation_difference_degrees': float(np.degrees(np.arccos(np.clip((np.trace(relative_r)-1)/2, -1, 1)))),
            'conclusion': 'Two standalone head-only candidates; neither applied to real recordings.'}


def inspect_real_mask_boundary(store, teacher):
    manifest = json.loads((store / 'manifest.json').read_text())
    if manifest['status'] != 'complete':
        return {'store': str(store), 'status': 'mask_generation_incomplete'}
    arrays = {key: np.load(store / manifest['files'][key], mmap_mode='r') for key in
              ('masks', 'valid', 'confidence', 'processed', 'selected_episode_indices',
               'selected_stored_starts', 'episode_starts', 'episode_ends')}
    assert np.all(arrays['processed'])
    offset = int(manifest['observation_offsets'][-1])
    pairs = []
    for episode, start in zip(arrays['selected_episode_indices'], arrays['selected_stored_starts']):
        length = int(arrays['episode_ends'][episode] - arrays['episode_starts'][episode])
        if length > offset:
            for local in np.unique(np.linspace(0, length-offset-1, min(16, length-offset)).astype(int)):
                pairs.append((int(episode), int(start+local), int(start+local+offset)))
    assert pairs


    episode, a, b = max(pairs, key=lambda p: int((arrays['valid'][p[1]] & arrays['valid'][p[2]]).sum()))
    kwargs = {}
    for prefix, index in [('current', a), ('endpoint', b)]:
        mask = np.unpackbits(np.asarray(arrays['masks'][index]), axis=-1, count=manifest['width'], bitorder='big')
        valid = torch.tensor(np.asarray(arrays['valid'][index]).copy())[None]
        kwargs[prefix+'_masks'] = torch.tensor(mask, dtype=torch.float32)[None, :, None]
        kwargs[prefix+'_mask_validity'] = valid
        kwargs[prefix+'_mask_confidence'] = torch.tensor(np.asarray(arrays['confidence'][index]).copy(), dtype=torch.float32)[None]
        kwargs[prefix+'_view_validity'] = valid
        kwargs[prefix+'_image_sizes'] = torch.tensor([manifest['height'], manifest['width']])[None, None].expand(1, 3, 2)
    try:
        teacher(**kwargs)
    except ValueError as error:
        if 'requires calibrated views' not in str(error):
            raise
        message = str(error)
    else:
        raise AssertionError('3D teacher unexpectedly accepted uncalibrated real masks')
    existing = json.loads((store/'teacher_audit.json').read_text())
    return {'store': str(store), 'status': 'blocked_missing_calibrated_geometry',
            'sample_global_episode': episode, 'sample_stored_indices': [a, b],
            'sample_pair_valid_views': int((arrays['valid'][a] & arrays['valid'][b]).sum()),
            'uncalibrated_input_rejected': True, 'actual_exception': message,
            'sampled_two_view_mask_pair_coverage': existing['two_d']['two_view_pair_valid'],
            'three_d_accuracy': None, 'metric_3d_teacher_executed': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--staging', type=Path, required=True)
    parser.add_argument('--pilot-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    selection = args.staging/'selection'
    plan = json.loads((selection/'plan.json').read_text())
    rows = [row for profile in plan['profiles'] for split in ('train', 'validation')
            for row in read_rows(selection/f'{profile}_{split}.jsonl')]
    root_examples = {row['root']: row for row in rows}
    infos = {root: json.loads((Path(root)/'meta/info.json').read_text()) for root in root_examples}
    with ThreadPoolExecutor(max_workers=8) as pool:
        episodes = list(pool.map(lambda row: inspect_episode(row, infos), rows))
        motion = list(pool.map(lambda row: inspect_parent_motion(row, infos[row['root']]), root_examples.values()))
    profiles = {}
    for profile in plan['profiles']:
        subset = [row for row in episodes if row['profile'] == profile]
        profiles[profile] = {'selected_episodes': len(subset), 'selected_roots': len({r['root'] for r in subset}),
                             'episodes_with_geometry_columns': sum(bool(r['geometry_columns']) for r in subset),
                             'episodes_with_depth_columns': sum(bool(r['depth_columns']) for r in subset)}
    teacher = TargetGeometryEffectTeacher(max_views=3, enable_3d=True)
    masks = [inspect_real_mask_boundary(store, teacher) for store in sorted(args.pilot_root.glob('*_smoke_*_v6'))]
    report = {
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'selection': str(selection), 'selected_episodes': len(rows), 'selected_roots': len(infos),
        'profiles': profiles, 'episode_schema_checks': episodes,
        'info_keys': sorted({key for info in infos.values() for key in info}),
        'info_geometry_feature_candidates': {root: [key for key in info['features'] if GEOMETRY.search(key)] for root, info in infos.items()},
        'parquet_timestamp_schemas': dict(Counter('|'.join(row['timestamp_columns']) for row in episodes)),
        'metadata_files': sorted({p.name for root in infos for p in (Path(root)/'meta').iterdir() if p.is_file()}),
        'parent_motion_one_selected_episode_per_root': motion,
        'head_calibration_candidates': inspect_head_candidates(), 'real_mask_3d_input_checks': masks,
        'decision': 'HOLD: no verified batch-matched camera geometry has been supplied',
        'three_d_accuracy': None, 'policy_training_started': False,
        'warnings': ['Schema absence is scoped to the selected data, not every shared filesystem.',
                     'Parent motion spans are in native source units; they are not camera extrinsics.',
                     'Two-view mask coverage is a necessary observation condition, not 3D accuracy.',
                     'This script never fills missing calibration with simulator or identity matrices.'],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key: report[key] for key in ('generated_at','selected_episodes','selected_roots','profiles','parquet_timestamp_schemas','decision')}, indent=2))


if __name__ == '__main__':
    main()
