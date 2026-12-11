"""Validate and stage only selected real-robot episodes for the personal-disk GPU pod."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil

import av
import numpy as np
import pyarrow.parquet as pq

from scripts.mask.generate_astribot_sam3_masks import CAMERA_KEYS, discover_dataset_roots


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def copy_file(source, destination, reuse=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size == source.stat().st_size:
        return
    if not destination.exists() and reuse is not None and reuse.is_file() and reuse.stat().st_size == source.stat().st_size:


        os.link(reuse, destination)
        return
    temporary = destination.with_suffix(destination.suffix + '.copying')
    shutil.copy2(source, temporary)
    temporary.replace(destination)


def stage_episode(row, destination, reuse=None):
    root = Path(row['root'])
    info = json.loads((root/'meta/info.json').read_text())
    index = row['episode_index']
    fmt = dict(episode_index=index, episode_chunk=index//int(info.get('chunks_size', 1000)))
    relative = info['data_path'].format(**fmt)
    source = root/relative
    pf = pq.ParquetFile(source)
    columns = ['timestamp', 'frame_index', 'cartesian_so3_dict.cartesian_pose_command',
               'cartesian_so3_dict.cartesian_pose_state', 'joints_dict.joints_position_command',
               'joints_dict.joints_position_state']
    table = pf.read(columns=columns)
    if table.num_rows != row['frames']:
        raise ValueError(f'Parquet length mismatch: {source}')
    ts = np.asarray(table['timestamp'])
    if not np.isfinite(ts).all() or not np.all(np.diff(ts) > 0):
        raise ValueError(f'Nonfinite/nonmonotonic timestamps: {source}')
    if not np.array_equal(np.asarray(table['frame_index']), np.arange(row['frames'])):
        raise ValueError(f'Frame indices not contiguous: {source}')
    for name in columns[2:]:
        values = np.asarray(table[name].to_pylist())
        expected = 34 if name.startswith('cartesian') else 25
        if values.shape != (row['frames'], expected) or not np.isfinite(values).all():
            raise ValueError(f'Invalid action/state {name}: {source}')
    files = [relative]
    for key in CAMERA_KEYS:
        relative = info['video_path'].format(**fmt, video_key=key)
        with av.open(str(root/relative)) as container:
            stream = container.streams.video[0]
            if stream.frames and stream.frames != row['frames']:
                raise ValueError(f'Video length mismatch: {root/relative}: {stream.frames} != {row["frames"]}')
            if next(container.decode(stream), None) is None:
                raise ValueError(f'No decodable first frame: {root/relative}')
        files.append(relative)
    for relative in files:
        copy_file(root/relative, destination/relative, reuse/relative if reuse is not None else None)
    return {'root': str(root), 'episode_index': index, 'frames': row['frames'],
            'parquet_and_video_header_check': 'pass',
            'full_video_decode': 'deferred_to_mask_generator',
            'timestamp_step_median': float(np.median(np.diff(ts))),
            'bytes': sum((root/p).stat().st_size for p in files),
            'geometry_columns': [x for x in pf.schema_arrow.names if any(k in x.lower() for k in ('intrinsic','extrinsic','camera_pose','calibr'))]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--worker-output-dir', type=Path, required=True)
    p.add_argument('--profiles', nargs='+')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--reuse-staging-dir', type=Path)
    args = p.parse_args()
    plan = json.loads((args.selection_dir/'plan.json').read_text())
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    manifests = out/'selection'
    manifests.mkdir(exist_ok=True)
    shutil.copy2(args.selection_dir/'plan.json', manifests/'plan.json')
    for profile in args.profiles or list(plan['profiles']):
        roots = discover_dataset_roots(Path(plan['profiles'][profile]['source_root']))
        mapping = {str(root): Path(profile)/f'root-{i:03d}' for i, root in enumerate(roots)}

        for root in roots:
            for source in (root/'meta').iterdir():
                if source.is_file():
                    copy_file(source, out/mapping[str(root)]/'meta'/source.name)
        train = read_rows(args.selection_dir/f'{profile}_train.jsonl')
        val = read_rows(args.selection_dir/f'{profile}_validation.jsonl')
        assert not ({r['root'] for r in train} & {r['root'] for r in val})
        train_sources = {r['source_recording'] for r in train if r.get('source_recording')}
        val_sources = {r['source_recording'] for r in val if r.get('source_recording')}
        if train_sources & val_sources:
            raise ValueError(f'Source recording overlaps train/validation: {profile}')
        rows = train + val
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = pool.map(lambda row: stage_episode(row, out/mapping[row['root']],
                args.reuse_staging_dir/mapping[row['root']] if args.reuse_staging_dir else None), rows)
            reports = []
            with (out/f'{profile}_source_audit.jsonl').open('w') as handle:
                for i, result in enumerate(results, 1):
                    reports.append(result)
                    handle.write(json.dumps(result)+'\n'); handle.flush()
                    if i % 25 == 0 or i == len(rows):
                        print(f'[stage] {profile} {i}/{len(rows)}', flush=True)
        for source in sorted(args.selection_dir.glob(f'{profile}_*.jsonl')):
            staged = []
            for row in read_rows(source):
                row['original_root'] = row['root']
                row['root'] = str(args.worker_output_dir/mapping[row['root']])
                staged.append(row)
            (manifests/source.name).write_text(''.join(json.dumps(row)+'\n' for row in staged))

        pilot = read_rows(manifests/f'{profile}_pilot.jsonl')
        positions = np.unique(np.linspace(0, len(pilot)-1, min(4,len(pilot))).astype(int))
        (manifests/f'{profile}_smoke.jsonl').write_text(''.join(json.dumps(pilot[int(i)])+'\n' for i in positions))
        report = {'profile': profile, 'status': 'ready', 'episodes': len(rows),
                  'train': len(train), 'validation': len(val), 'frames': sum(r['frames'] for r in rows),
                  'bytes': sum(r['bytes'] for r in reports), 'root_disjoint': True,
                  'three_d_status': 'missing_calibration' if not any(r['geometry_columns'] for r in reports) else 'requires_geometry_export',
                  'success_counts': {key: sum(r['success_status']==key for r in rows)
                                     for key in ('source_label_success','unlabelled_not_verified')}}
        (out/f'{profile}_ready.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
