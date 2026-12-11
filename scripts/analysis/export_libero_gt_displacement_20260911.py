"""One extraction pass after the fixed sample gate; no full replay-validation pass."""
import argparse
import csv
import json
import multiprocessing
import re
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq

from pilot_libero_gt_mapping_20260911 import unique_match

REPO = Path(__file__).resolve().parents[2]
ROOT = Path('/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2')
PILOT = REPO/'artifacts/reports/libero_gt_displacement_pilot_20260911'
SUITES = ['libero_spatial', 'libero_object', 'libero_goal', 'libero_10']


def point_definitions(instruction, candidates):
    points = []
    for obj in candidates:
        if obj == 'wooden_cabinet_1':
            level = 'middle' if instruction == 'open the middle drawer of the cabinet' else 'top'
            points.append(dict(body=f'{obj}_cabinet_{level}', local=[0., 0., 0.]))
        elif obj == 'white_cabinet_1':
            points.append(dict(body=f'{obj}_cabinet_bottom', local=[0., 0., 0.]))
        elif obj == 'microwave_1':


            points.append(dict(body=f'{obj}_microdoorroot', local=[.1295, -.013, 0.]))
        elif obj == 'flat_stove_1':

            points.append(dict(body=f'{obj}_button', local=[0., 0., 0.]))
        else:
            points.append(dict(object=obj, local=[0., 0., 0.]))
    return points


def build_tasks(output):
    rows = list(csv.DictReader((REPO/'artifacts/reports/libero_gt_displacement_20260911/task_mapping_review.csv').open()))
    tasks, all_episodes = [], []
    offset = 0
    for suite in SUITES:
        dataset = ROOT/f'{suite}_no_noops_lerobot'
        bddls = {}
        for path in (REPO/f'third_party/LIBERO/libero/libero/bddl_files/{suite}').glob('*.bddl'):


            instruction = re.sub(r'^[A-Z_]+_SCENE\d+_', '', path.stem).replace('_', ' ')
            if instruction in bddls:
                raise ValueError(f'Duplicate BDDL language: {suite}/{instruction}')
            bddls[instruction] = path
        episodes = [json.loads(line) for line in (dataset/'meta/episodes.jsonl').read_text().splitlines()]
        for ep in episodes:
            assert ep['episode_index'] == len([e for e in all_episodes if e['suite'] == suite])
            ep = dict(ep, suite=suite, global_start=offset)
            offset += ep['length']
            ep['global_end'] = offset
            all_episodes.append(ep)
        for row in [r for r in rows if r['suite'] == dataset.name]:
            instruction = row['instruction']
            bddl = bddls[instruction]
            selected = [e for e in all_episodes if e['suite'] == suite and e['tasks'] == [instruction]]
            assert selected, instruction
            task_id = f'{suite}__{int(row["task_index"]):02d}'
            tasks.append(dict(id=task_id, suite=suite, dataset=str(dataset), bddl=str(bddl),
                              instruction=instruction, episodes=selected,
                              url=f'https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/resolve/main/{suite}/{bddl.stem}_demo.hdf5',
                              points=point_definitions(instruction, row['candidate_oracle_instances'].split(' | ')),
                              aggregation='fixed_equal_weight_mean', output=str(output)))
    assert len(tasks) == 40 and len(all_episodes) == 1712 and offset == 277713
    return tasks, all_episodes


def extract_task(task, *, source_hdf5=None):
    import mujoco
    import robosuite
    from libero.libero.envs.env_wrapper import ControlEnv
    assert mujoco.__version__ == '3.3.2' and robosuite.__version__ == '1.4.0'
    started = time.monotonic()
    output = Path(task['output'])
    source = output/'raw'/f'{task["id"]}.hdf5'
    if source_hdf5 is not None:
        source = Path(source_hdf5)
        assert source.is_file(), source
    elif task['id'] == 'libero_spatial__00':
        source = PILOT/'source_task.hdf5'
    else:
        assert not source.exists(), f'Refusing to overwrite {source}'
        print(json.dumps(dict(stage='download', task=task['id'], url=task['url'])), flush=True)
        subprocess.run(['curl', '--silent', '--show-error', '--location', '--fail',
                        '--connect-timeout', '15', '--max-time', '1800', '--retry', '1',
                        '--output', str(source), task['url']], check=True)
    mappings = []
    with h5py.File(source, 'r') as handle:
        instruction = json.loads(handle['data'].attrs['problem_info'])['language_instruction']
        assert instruction.strip() == task['instruction']
        actions_by_demo = {name: group['actions'][()] for name, group in handle['data'].items()}
        used = set()
        for ep in task['episodes']:
            table = pq.read_table(Path(task['dataset'])/f'data/chunk-000/episode_{ep["episode_index"]:06d}.parquet',
                                  columns=['action', 'frame_index', 'episode_index'])
            assert table.num_rows == ep['length']
            assert np.array_equal(np.asarray(table['frame_index']), np.arange(ep['length']))
            assert (np.asarray(table['episode_index']) == ep['episode_index']).all()
            reference = np.asarray(table['action'].to_pylist())
            name, idx = unique_match(reference, actions_by_demo)
            if name in used:
                raise ValueError(f'Source demo reused: {task["id"]}/{name}')
            used.add(name)
            mappings.append(dict(**ep, source_demo=name, source_hdf5=str(source),
                                 source_action_indices=idx.tolist()))
        print(json.dumps(dict(stage='mapping_pass_extract_once', task=task['id'], episodes=len(mappings))), flush=True)
        env = ControlEnv(bddl_file_name=task['bddl'], use_camera_obs=False, has_renderer=False,
                         has_offscreen_renderer=False, ignore_done=True)
        records = {}
        try:
            resolved = [(env.env.obj_body_id[p['object']] if 'object' in p else env.sim.model.body_name2id(p['body']),
                         np.array(p['local'])) for p in task['points']]
            for ep in mappings:
                group = handle['data'][ep['source_demo']]
                np.random.seed(0)
                env.seed(0)
                env.reset()
                env.set_init_state(group['states'][0])
                for _ in range(10):
                    env.step([0., 0., 0., 0., 0., 0., -1.])
                positions = []
                for raw_index in ep['source_action_indices']:
                    pts = [env.sim.data.body_xpos[body] + env.sim.data.body_xmat[body].reshape(3,3) @ local
                           for body, local in resolved]
                    positions.append(np.mean(pts, axis=0))
                    env.step(actions_by_demo[ep['source_demo']][raw_index].tolist())
                positions = np.asarray(positions, dtype=np.float64)
                assert positions.shape == (ep['length'],3) and np.isfinite(positions).all()
                records[f'ep_{ep["episode_index"]:06d}'] = positions
        finally:
            env.close()
        np.savez_compressed(output/'tasks'/f'{task["id"]}.npz', **records)
        (output/'tasks'/f'{task["id"]}.json').write_text(json.dumps(dict(task=task, mappings=mappings), indent=2)+'\n')
    result = dict(task=task['id'], episodes=len(mappings), frames=sum(e['length'] for e in mappings),
                  elapsed_seconds=time.monotonic()-started, source_bytes=source.stat().st_size)
    print(json.dumps(dict(stage='task_done', **result)), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    gate = json.loads((PILOT/'fixed_sample_pyav/pilot_report.json').read_text())
    assert gate['status'] == 'NUMERIC_SAMPLE_PASS_REVIEW_OBJECT_RGB'
    assert (PILOT/'sample_gate_passed.json').is_file(), 'Numerical pass also requires the recorded image review.'
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'raw').mkdir()
    (args.output/'tasks').mkdir()
    summary = dict(status='RUNNING', source='initial_state_plus_validated_mujoco_3_3_2_filtered_action_replay',
                   extraction_passes=1, full_dataset_replay_validation=False, training_started=False)
    try:
        tasks, episodes = build_tasks(args.output)
        (args.output/'task_plan.json').write_text(json.dumps(tasks,indent=2)+'\n')
        (args.output/'episode_index.json').write_text(json.dumps(episodes,indent=2)+'\n')
        pool = ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn'))
        futures = {pool.submit(extract_task, task): task for task in tasks}
        results = []
        try:
            for future in as_completed(futures):
                results.append(future.result())
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        positions = np.full((277713,3), np.nan, dtype=np.float64)
        for task in tasks:
            with np.load(args.output/'tasks'/f'{task["id"]}.npz') as values:
                for ep in task['episodes']:
                    positions[ep['global_start']:ep['global_end']] = values[f'ep_{ep["episode_index"]:06d}']
        assert np.isfinite(positions).all()
        np.save(args.output/'positions_world.npy',positions)
        np.save(args.output/'episode_starts.npy',np.array([e['global_start'] for e in episodes],dtype=np.int64))
        np.save(args.output/'episode_ends.npy',np.array([e['global_end'] for e in episodes],dtype=np.int64))
        summary.update(status='READY', tasks=40, episodes=1712, frames=277713, results=results,
                       units='metre', frame='world', observation_offsets=[0,16],
                       dataset_dirs=[str(ROOT/f'{s}_no_noops_lerobot') for s in SUITES])
    except Exception as exc:
        summary.update(status='FAILED_SKIP_EXPERIMENT', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        (args.output/'completion.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
