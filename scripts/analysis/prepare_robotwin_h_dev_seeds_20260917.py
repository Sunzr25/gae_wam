"""Shared HPO dev panel: official expert only, 50 tasks x 2 phases x 10."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

import yaml

REPO = Path(__file__).resolve().parents[2]
BUNDLE = REPO/'artifacts/launch_bundles/robotwin_imagewam_full50_eval_20260910_r2_official'
PHASES = {'clean': ('demo_clean', 6100000), 'random': ('demo_randomized', 7100000)}


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def make_jobs(output, limits):
    selector = output/'code/scripts/analysis/build_robotwin_expert_seed_manifest.py'
    jobs = []
    for phase, (config, start) in PHASES.items():
        for task, limit in limits.items():
            shard = output/phase/'shards'/f'{task}.json'
            jobs.append(dict(id=f'{phase}__{task}', phase=phase, task=task, shard=str(shard),
                approximate_work=limit*(2.3 if phase == 'random' else 1),
                command=[sys.executable, str(selector), 'select',
                    '--robotwin-root', str(output/'code/third_party/RoboTwin'),
                    '--task-name', task, '--task-config', config, '--episodes', '10',
                    '--candidate-start', str(start), '--max-candidates', '400',
                    '--instruction-seed', '42', '--setup-replay-checks', '0', '--output', str(shard)]))
    return sorted(jobs, key=lambda j: (-j['approximate_work'], j['id']))


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    code = output/'code'; code.mkdir()
    with tarfile.open(BUNDLE/'source.tar') as archive:
        archive.extractall(code, filter='data')
    simulator = code/'third_party/RoboTwin'
    for relative in ('assets', 'envs/curobo'):
        (simulator/relative).symlink_to(REPO/'third_party/RoboTwin'/relative, target_is_directory=True)
    limits = yaml.safe_load((simulator/'task_config/_eval_step_limit.yml').read_text())
    if len(limits) != 50:
        raise ValueError('Expected exactly the frozen official 50 tasks')
    for phase in PHASES:
        (output/phase/'shards').mkdir(parents=True)
    (output/'logs').mkdir()
    plan = dict(format='robotwin_h_dev_seed_plan_v1', tasks=list(limits),
        episodes_per_task=10, expected_accepted=1000, instruction_seed=42,
        source_bundle=str(BUNDLE/'source.tar'), selection_reads_policy_outputs=False,
        phases=PHASES, jobs=make_jobs(output, limits), automatic_retries=False,
        policy_evaluation_started=False, training_started=False)
    write_json(output/'plan.json', plan)
    return plan


def run(output):
    plan = json.loads((output/'plan.json').read_text())
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(visible) != 8 or len(set(visible)) != 8 or any(not x for x in visible):
        raise ValueError('Requires exactly eight explicitly allocated GPUs')
    ledger_path = output/'ledger.json'
    with ledger_path.open('x') as handle:
        json.dump({'starting': True}, handle)
    ledger = dict(started=time.time(), jobs={}, automatic_retries=False,
                  policy_evaluation_started=False, training_started=False)
    pending, free, running = deque(plan['jobs']), deque(visible), []
    failed = False
    cache_root = Path(os.environ['ROBOTWIN_H_DEV_CACHE'])
    while pending or running:
        while pending and free and not failed:
            job, gpu = pending.popleft(), free.popleft()
            env = os.environ.copy()
            for key in ('RANK','LOCAL_RANK','WORLD_SIZE','MASTER_ADDR','MASTER_PORT'):
                env.pop(key, None)
            env['CUDA_VISIBLE_DEVICES'] = gpu
            env['PYTHONPATH'] = f'{output}/code:{output}/code/src'
            for key, suffix in [('TORCH_EXTENSIONS_DIR','torch'), ('WARP_CACHE_PATH','warp'),
                                ('IMAGEWAM_WARP_CACHE_ROOT','warp'), ('TRITON_CACHE_DIR','triton'),
                                ('NUMBA_CACHE_DIR','numba')]:
                env[key] = str(cache_root/f'gpu-{gpu}'/suffix)
            record = dict(status='starting', gpu=gpu, started=time.time(), command=job['command'])
            ledger['jobs'][job['id']] = record
            write_json(ledger_path, ledger)
            log = (output/'logs'/f'{job["id"]}.log').open('x')
            process = subprocess.Popen(job['command'], env=env, cwd=output/'code',
                                       stdout=log, stderr=subprocess.STDOUT)
            record.update(status='running', pid=process.pid)
            running.append((process, log, job, gpu))
            print(f'[expert-start] {job["id"]} gpu={gpu}', flush=True)
            write_json(ledger_path, ledger)
        for entry in list(running):
            process, log, job, gpu = entry
            code = process.poll()
            if code is None:
                continue
            log.close()
            record = ledger['jobs'][job['id']]
            record.update(returncode=code, seconds=time.time()-record['started'])
            try:
                if code != 0:
                    raise RuntimeError(f'Expert selector exit {code}; inspect task log')
                shard = json.loads(Path(job['shard']).read_text())
                if shard['status'] != 'complete' or len(shard['accepted']) != 10:
                    raise ValueError('Incomplete expert shard')
                record.update(status='complete', accepted=10, candidates=shard['candidate_denominator'])
            except Exception as exc:
                record.update(status='technical_error', error=str(exc))
                failed = True
            running.remove(entry); free.append(gpu)
            write_json(ledger_path, ledger)
            print(f'[expert-finish] {job["id"]} {record["status"]}', flush=True)
        if failed and not running:
            ledger['not_started'] = [j['id'] for j in pending]
            write_json(ledger_path, ledger)
            raise RuntimeError('Expert selector error; no automatic retry or replacement panel')
        if running:
            time.sleep(1)
    selector = output/'code/scripts/analysis/build_robotwin_expert_seed_manifest.py'
    sys.path.insert(0, str(output/'code/third_party/RoboTwin/script'))
    from eval_seed_manifest import load_task_records
    for phase, (config, _) in PHASES.items():
        manifest = output/f'{phase}.json'
        if manifest.exists():
            raise FileExistsError(manifest)
        command = [sys.executable, str(selector), 'merge', '--task-config', config,
                   '--episodes', '10', '--instruction-seed', '42', '--output', str(manifest)]
        for task in plan['tasks']:
            command.extend(['--expected-task', task, '--shard', str(output/phase/'shards'/f'{task}.json')])
        subprocess.run(command, check=True)
        for task in plan['tasks']:
            load_task_records(manifest, task_name=task, task_config=config,
                              expected_episodes=10, instruction_type='unseen')
    ledger.update(complete=True, seconds=time.time()-ledger['started'], accepted=1000)
    write_json(ledger_path, ledger)
    write_json(output/'completion.json', dict(complete=True, accepted=1000,
        policy_evaluation_started=False, training_started=False,
        manifests={p:str(output/f'{p}.json') for p in PHASES}))
    print(f'[expert-done] 1000 fixed scenes/instructions: {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare','run'])
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.absolute()
    if args.mode == 'prepare':
        plan = prepare(output)
        print(f'Prepared {len(plan["jobs"])} task/phase jobs; no simulator started: {output}')
    else:
        run(output)
