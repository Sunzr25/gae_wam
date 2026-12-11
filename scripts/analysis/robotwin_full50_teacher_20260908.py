"""Pilot geometry gate and exact reuse of this run's pilot masks; no training."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.analysis.audit_robotwin_geoproof_sidecars import _teacher_quality
from scripts.mask.generate_robotwin2_sam3_masks import _update_store_manifest


def read(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    arrays = {key: np.load(root / value, mmap_mode='r', allow_pickle=False)
              for key, value in manifest['files'].items()}
    return manifest, arrays


def reuse_native(native, target, certificate):
    audit = json.loads(certificate.read_text())
    assert audit['status'] == 'PASS' and audit['episodes'] == 750
    assert Path(audit['mask_root']).resolve() == native.resolve()
    nm, na = read(native)
    tm, ta = read(target)
    assert nm['status'] == 'complete' and na['processed'].all()
    assert nm['source'] == 'robotwin_simulator_native_target_actor_segmentation'
    for key in ('height', 'width', 'camera_names', 'observation_offsets'):
        assert nm[key] == tm[key], key
    np.testing.assert_array_equal(na['episode_starts'], ta['episode_starts'])
    np.testing.assert_array_equal(na['episode_ends'], ta['episode_ends'])
    native_tasks = sorted(set((na['selected_episode_indices'] // 550).tolist()))
    assert native_tasks == audit['task_indices'] and len(native_tasks) == 15
    writable = {k: np.load(target / tm['files'][k], mmap_mode='r+')
                for k in ('masks', 'valid', 'confidence', 'processed')}
    copied = []
    for n, episode in enumerate(na['selected_episode_indices']):
        t = int(np.searchsorted(ta['selected_episode_indices'], episode))
        if t >= len(ta['selected_episode_indices']) or ta['selected_episode_indices'][t] != episode:
            continue
        start = int(na['selected_stored_starts'][n])
        length = int(na['episode_ends'][episode] - na['episode_starts'][episode])
        dst = int(ta['selected_stored_starts'][t])
        np.testing.assert_array_equal(na['source_frame_indices'][start:start+length],
                                      ta['source_frame_indices'][dst:dst+length])
        for camera in range(3):
            if writable['processed'][t, camera]:
                continue
            for key in ('masks', 'valid', 'confidence'):
                writable[key][dst:dst+length, camera] = na[key][start:start+length, camera]
            copied.append((t, camera))
    for key in ('masks', 'valid', 'confidence'):
        writable[key].flush()
    for t, camera in copied:
        writable['processed'][t, camera] = True
    writable['processed'].flush()
    _update_store_manifest(target, dict(
        source='robotwin_native_and_lerobot_v3_sam3_training_only',
        native_source_root=str(native), native_source_audit=str(certificate),
        native_task_indices=native_tasks, sam3_task_indices=[i for i in range(50) if i not in native_tasks],
        source_policy='Reuse all 15 previously certified native tasks; SAM3 on training MP4 for the other 35'))
    print(f'Reused certified native masks: {len(copied)} episode-cameras; source unchanged', flush=True)


def reuse_pilot(pilot, full):
    pm, pa = read(pilot)
    fm, fa = read(full)
    assert pm['status'] == 'complete'
    for key in ('source', 'raw_episode_order', 'height', 'width', 'camera_names', 'observation_offsets'):
        assert pm[key] == fm[key], key
    assert np.array_equal(pa['selected_episode_indices'], np.arange(50) * 550)
    assert np.array_equal(fa['selected_episode_indices'], np.array([t*550+i for t in range(50) for i in range(50)]))
    writable = {k: np.load(full / fm['files'][k], mmap_mode='r+')
                for k in ('masks', 'valid', 'confidence', 'processed')}
    for p, episode in enumerate(pa['selected_episode_indices']):
        f = int(np.searchsorted(fa['selected_episode_indices'], episode))
        start = int(pa['selected_stored_starts'][p])
        length = int(pa['episode_ends'][episode] - pa['episode_starts'][episode])
        target = int(fa['selected_stored_starts'][f])
        assert np.array_equal(pa['source_frame_indices'][start:start+length],
                              fa['source_frame_indices'][target:target+length])
        for camera in range(3):
            if writable['processed'][f, camera]:
                continue
            for key in ('masks', 'valid', 'confidence'):
                writable[key][target:target+length, camera] = pa[key][start:start+length, camera]
                writable[key].flush()
            writable['processed'][f, camera] = True
            writable['processed'].flush()
    _update_store_manifest(full, dict(pilot_reused_from=str(pilot), pilot_reused_episodes=50))
    print('Reused 50 exact pilot episodes (150 episode-cameras); no mask recomputation', flush=True)


def pilot_gate(protocol_path, pilot, geometry, output):
    import torch
    torch.set_num_threads(8)
    protocol = json.loads(protocol_path.read_text())
    pm = json.loads((pilot / 'manifest.json').read_text())
    gm = json.loads((geometry / 'manifest.json').read_text())
    quality = _teacher_quality(protocol=protocol, mask_root=pilot, mask_manifest=pm,
                               geometry_root=geometry, geometry_manifest=gm)
    gate = protocol['geometry_teacher']['quality_gate']
    reasons = []
    if quality['row_valid_fraction'] < gate['min_row_valid_fraction']:
        reasons.append('overall visual-hull valid row fraction below fixed gate')
    if quality['mean_points_per_row'] < gate['min_mean_points_per_row']:
        reasons.append('overall visual-hull point count below fixed gate')
    weak, primary = [], []
    for name, row in quality['tasks'].items():
        if (row['row_valid_fraction'] < gate['min_per_task_row_valid_fraction'] or
                row['mean_points_per_row'] < gate['min_per_task_mean_points_per_row']):
            weak.append(name)
        if (row['row_valid_fraction'] >= gate['min_row_valid_fraction'] and
                row['mean_points_per_row'] >= gate['min_mean_points_per_row']):
            primary.append(name)
    if weak:
        reasons.append('tasks below teacher floor: ' + ', '.join(weak))
    if len(primary) < gate['min_tasks_meeting_primary_quality']:
        reasons.append(f'only {len(primary)} tasks pass primary quality')
    report = dict(status='FAIL' if reasons else 'PASS', reasons=reasons, quality=quality,
                  weak_tasks=weak, primary_tasks=primary, pilot_episodes=50,
                  protocol=str(protocol_path), quality_gate=gate,
                  limitation='Pilot coverage is not full-data certification or teacher accuracy ground truth.')
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    if reasons:
        raise SystemExit('Pilot teacher needs correction; full generation and training NOT started.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['pilot-gate', 'reuse-pilot', 'reuse-native'])
    p.add_argument('--pilot', type=Path)
    p.add_argument('--native', type=Path)
    p.add_argument('--target', type=Path)
    p.add_argument('--certificate', type=Path)
    p.add_argument('--full', type=Path)
    p.add_argument('--geometry', type=Path)
    p.add_argument('--protocol', type=Path)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    if a.mode == 'reuse-native':
        reuse_native(a.native, a.target, a.certificate)
    elif a.mode == 'reuse-pilot':
        reuse_pilot(a.pilot, a.full)
    else:
        pilot_gate(a.protocol, a.pilot, a.geometry, a.output)


if __name__ == '__main__':
    main()
