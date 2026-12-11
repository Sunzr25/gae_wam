"""Evaluate the actual GeoEffect 2D teacher on real masks; do not invent calibration."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gae_wam.models.backbones.geometric_effect_alignment import TargetGeometryEffectTeacher


def quantiles(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {'median': None, 'p95': None, 'p99': None}
    return {k: float(np.quantile(values, q)) for k, q in [('median', .5), ('p95', .95), ('p99', .99)]}


def sample_pairs(starts, lengths, offset, pairs_per_episode):
    current, endpoint, episode_positions = [], [], []
    for position, (start, length) in enumerate(zip(starts, lengths)):
        if length <= offset:
            continue
        local = np.unique(np.linspace(0, length-offset-1, min(pairs_per_episode, length-offset)).astype(int))
        current.extend((local + start).tolist())
        endpoint.extend((local + start + offset).tolist())
        episode_positions.extend([position] * len(local))
    return np.asarray(current, dtype=int), np.asarray(endpoint, dtype=int), np.asarray(episode_positions, dtype=int)


def audit(mask_store, *, device='cpu', pairs_per_episode=16, batch_size=32):
    manifest = json.loads((mask_store/'manifest.json').read_text())
    if manifest['format'] != 'packed_frames_subset_v1' or manifest['status'] != 'complete':
        raise ValueError('Teacher audit requires a complete Astribot subset mask store.')
    arrays = {name: np.load(mask_store/manifest['files'][name], mmap_mode='r') for name in
              ['masks', 'valid', 'confidence', 'processed', 'selected_episode_indices', 'selected_stored_starts', 'episode_starts', 'episode_ends']}
    if not np.all(arrays['processed']):
        raise ValueError('Unprocessed episode/camera slots remain.')
    selected = arrays['selected_episode_indices']
    starts = arrays['selected_stored_starts']
    lengths = arrays['episode_ends'][selected] - arrays['episode_starts'][selected]
    offset = int(manifest['observation_offsets'][-1])
    current, endpoint, positions = sample_pairs(starts, lengths, offset, pairs_per_episode)
    if not len(current):
        raise ValueError('No non-clamped endpoint pairs available.')
    teacher = TargetGeometryEffectTeacher(max_views=3, enable_3d=False).to(device)
    values, weights, validity = [], [], []
    identity_max = reverse_max = 0.0
    with torch.no_grad():
        for begin in range(0, len(current), batch_size):
            a, b = current[begin:begin+batch_size], endpoint[begin:begin+batch_size]
            kwargs = {}
            for prefix, indices in [('current', a), ('endpoint', b)]:
                masks = np.unpackbits(np.asarray(arrays['masks'][indices]), axis=-1, count=manifest['width'], bitorder='big')
                kwargs[prefix+'_masks'] = torch.as_tensor(masks[:, :, None], device=device, dtype=torch.float32)
                kwargs[prefix+'_mask_validity'] = torch.as_tensor(np.asarray(arrays['valid'][indices]), device=device)
                kwargs[prefix+'_mask_confidence'] = torch.as_tensor(np.asarray(arrays['confidence'][indices]), device=device, dtype=torch.float32)
            output = teacher(**kwargs)
            values.append(output.values.cpu().numpy()); weights.append(output.weights.cpu().numpy()); validity.append(output.validity.cpu().numpy())
            if begin == 0:
                identity = dict(kwargs)
                for key in kwargs:
                    if key.startswith('endpoint_'):
                        identity[key] = kwargs[key.replace('endpoint_', 'current_', 1)]
                identity_max = float(teacher(**identity).values.abs().max())
                reverse = {key: kwargs[key.replace('current_', 'endpoint_', 1) if key.startswith('current_') else key.replace('endpoint_', 'current_', 1)] for key in kwargs}
                reverse_max = float((teacher(**reverse).values + output.values).abs().max())
    values, weights, validity = map(np.concatenate, (values, weights, validity))
    finite = bool(np.isfinite(values).all() and np.isfinite(weights).all())
    per_view = validity[:, :9].reshape(-1, 3, 3).all(-1)
    effects = values[:, :9].reshape(-1, 3, 3)
    displacement = np.linalg.norm(effects[:, :, :2], axis=-1)
    per_episode = []
    for i, global_episode in enumerate(selected):
        chosen = positions == i
        per_episode.append({'global_episode': int(global_episode), 'sampled_pairs': int(chosen.sum()),
                            'any_view_pair_valid': float(per_view[chosen].any(-1).mean()) if chosen.any() else None,
                            'two_view_pair_valid': float((per_view[chosen].sum(-1)>=2).mean()) if chosen.any() else None})
    warnings = ['No manual mask ground truth: coverage/confidence/continuity are not accuracy.',
                '2D image-space motion includes head/wrist camera motion; it is not world-frame displacement.']
    profile = manifest['profile']
    if profile in ('test_tubes','pen_cap','penholder'):
        warnings.append('Set/union masks do not identify the currently manipulated instance; rigid-object 3D effect is not established.')
    if profile in ('fold_towel','unpack_parcel'):
        warnings.append('Deformation/opening changes mask shape; centroid change is not a rigid-object pose target.')
    if profile == 'unpack_parcel':
        warnings.append('Package-only masks do not supervise extracted contents; tool/content roles must be evaluated separately.')
    if profile == 'pack_gift':
        warnings.append('Gift disappearance inside the closed box is occlusion, not a valid zero-area endpoint label.')
    return {
        'mask_store': str(mask_store), 'profile': profile, 'target_policy': manifest['target_policy'],
        'generation_signature': manifest['generation_signature'], 'source_status': manifest['status'],
        'sampled_pairs': len(current), 'selected_episodes': len(selected), 'endpoint_offset_frames': offset,
        'sampling': 'uniform_over_full_episode_no_endpoint_clamping',
        'two_d': {'status': 'computed_pending_visual_accuracy_review', 'finite': finite,
                  'per_view_pair_valid': {name: float(per_view[:, i].mean()) for i,name in enumerate(manifest['camera_names'])},
                  'any_view_pair_valid': float(per_view.any(-1).mean()),
                  'two_view_pair_valid': float((per_view.sum(-1)>=2).mean()),
                  'valid_slot_fraction': float(per_view.mean()),
                  'nontrivial_displacement_fraction_valid': float((displacement[per_view]>.01).mean()) if per_view.any() else None,
                  'normalized_displacement_valid': quantiles(displacement[per_view]),
                  'absolute_log_area_change_valid': quantiles(np.abs(effects[:,:,2][per_view])),
                  'log_area_clip_fraction_valid': float((np.abs(effects[:,:,2][per_view])>=1.999).mean()) if per_view.any() else None,
                  'mean_valid_weight': float(weights[:, :9][validity[:, :9]].mean()) if validity[:, :9].any() else None,
                  'identity_effect_max_abs': identity_max, 'reverse_effect_max_abs_error': reverse_max,
                  'implementation_checks_pass': finite and identity_max<1e-6 and reverse_max<1e-5},
        'three_d': {'status': 'blocked_missing_calibrated_geometry', 'accuracy': None,
                    'supervision_enabled': False, 'xyz_weight_nonzero_count': int(np.count_nonzero(weights[:,9:])),
                    'required': ['intrinsics and distortion/rectification per camera and capture rig',
                                 'timestamp-aligned world-to-camera transforms including moving head and wrists',
                                 'camera frame/unit conventions and batch-to-calibration mapping',
                                 'cross-view identity, reprojection and perturbation checks after geometry export']},
        'training_admission': 'not_certified_by_automatic_audit', 'warnings': warnings, 'per_episode': per_episode,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mask-store', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--pairs-per-episode', type=int, default=16)
    args = parser.parse_args()
    report = audit(args.mask_store, device=args.device, pairs_per_episode=args.pairs_per_episode)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='per_episode'},indent=2))
    return 0 if report['two_d']['implementation_checks_pass'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
