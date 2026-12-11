"""CPU/read-only source audit."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[2]
MOTHER = Path('/data/user/gae_wam/ImageWAM/runs/libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1')
ROBOT_ONLY_COLUMNS = {'observation.state', 'observation.states.ee_state',
                      'observation.states.joint_state', 'observation.states.gripper_state',
                      'action', 'timestamp', 'frame_index', 'episode_index', 'index', 'task_index'}


def audit(run):
    config = yaml.safe_load((run / 'config.yaml').read_text())
    data = config['data']['train']
    processor = data['processor']
    masks = Path(processor['mask_sidecar_dir'])
    prompts = json.loads((masks / 'prompt_map.json').read_text())
    oracle = json.loads((ROOT / 'configs/mask/libero_oracle_target_instances.json').read_text())
    mask_episodes = {(r['suite'], r['episode_index']): r
                     for line in (masks / 'episodes.jsonl').read_text().splitlines()
                     if line.strip() for r in [json.loads(line)]}
    roots, tasks, total_frames, total_episodes = [], [], 0, 0
    for source in data['dataset_dirs']:
        root = Path(source)
        info = json.loads((root / 'meta/info.json').read_text())
        episodes = [json.loads(line) for line in (root / 'meta/episodes.jsonl').read_text().splitlines() if line.strip()]
        task_list = [json.loads(line) for line in (root / 'meta/tasks.jsonl').read_text().splitlines() if line.strip()]
        schemas, parquet_frames = Counter(), 0
        for ep in episodes:
            path = root / info['data_path'].format(episode_chunk=ep['episode_index']//info['chunks_size'], episode_index=ep['episode_index'])
            meta = pq.read_metadata(path)
            columns = tuple(meta.schema.to_arrow_schema().names)
            if set(columns) != ROBOT_ONLY_COLUMNS:
                raise ValueError('Unexpected schema: inspect possible GT fields before reporting unavailable: ' + str(path))
            schemas[columns] += 1
            parquet_frames += meta.num_rows
            mask_ep = mask_episodes[(root.name, ep['episode_index'])]
            if meta.num_rows != ep['length'] or mask_ep['length'] != ep['length'] or [mask_ep['task']] != ep['tasks']:
                raise ValueError('Existing mask/episode/frame/instruction mapping mismatch: ' + str(path))
        if len(episodes) != info['total_episodes'] or parquet_frames != info['total_frames']:
            raise ValueError('Released dataset counts do not match parquet metadata')
        for item in task_list:
            task = item['task']
            entries = prompts[task]
            mask_targets = sorted({entry['target'] for view in entries.values() for entry in view})
            instances = oracle.get(task, [])
            multi = len(instances) > 1 or any(entry.get('min_instances', 1) > 1 for view in entries.values() for entry in view)
            part = any(any(token in target for token in ('handle', 'door', 'knob', 'drawer', 'switch')) for target in mask_targets)
            tasks.append(dict(suite=root.name, task_index=item['task_index'], instruction=task,
                              sam3_targets=' | '.join(mask_targets),
                              candidate_oracle_instances=' | '.join(instances),
                              multi_target=multi, part_target=part,
                              gt_point_definition='UNRESOLVED', recorded_frame_mapping='UNAVAILABLE'))
        roots.append(dict(root=str(root), episodes=len(episodes), frames=parquet_frames, tasks=len(task_list),
                          schemas=[dict(columns=list(k), file_count=v) for k, v in schemas.items()]))
        total_frames += parquet_frames
        total_episodes += len(episodes)
    if (len(tasks), total_episodes, total_frames) != (40, 1712, 277713):
        raise ValueError('Not the fixed mother dataset')
    return dict(status='BLOCKED_ON_GT_PROVENANCE_AND_TARGET_MAPPING',
                mother_run=str(run), mother_checkpoint=str(run / 'checkpoints/weights/step_034720.pt'),
                training_seed=config['seed'], evaluation_seeds=[42, 43, 44],
                horizon=data['num_frames']-1, frame_stride=data['global_sample_stride'],
                xyz_scale=config['model']['geometric_effect']['teacher']['xyz_scale'],
                roots=roots, task_count=len(tasks), episode_count=total_episodes, frame_count=total_frames,
                mask_episode_alignment='PASS', mask_prompt_map=str(masks / 'prompt_map.json'),
                oracle_candidates=str(ROOT / 'configs/mask/libero_oracle_target_instances.json'),
                tasks_requiring_multi_target_definition=sum(t['multi_target'] for t in tasks),
                tasks_with_subpart_mask_targets=sum(t['part_target'] for t in tasks),
                source_search_scope='Local rg-visible HDF5/H5 under imagewam and mask3dimagewam: no LIBERO source files found; not a claim about all KPFS.',
                gt_positions_available=False, verified_raw_to_published_frame_map=False,
                gpu_jobs_started=0, simulator_environments_created=0), tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mother-run', type=Path, default=MOTHER)
    parser.add_argument('--output', type=Path, required=True, help='New directory; refuses to overwrite')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report, tasks = audit(args.mother_run)
    args.output.mkdir(parents=True)
    (args.output / 'source_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    with (args.output / 'task_mapping_review.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(tasks[0]))
        writer.writeheader()
        writer.writerows(tasks)
    print(json.dumps({k: v for k, v in report.items() if k != 'roots'}, indent=2))


if __name__ == '__main__':
    main()
