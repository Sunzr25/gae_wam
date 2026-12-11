"""Task/phase queue for NEW prepared formal-evaluation packets."""
from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def load(path):
    return json.loads(Path(path).read_text())


def overrides_dict(items):
    result = {}
    for item in items:
        key, value = item.split('=', 1)
        if key in result:
            raise ValueError(f'Duplicate override: {key}')
        result[key] = value
    return result


def make_jobs(packet, manifest, shards=1, shard_index=0):
    if not 0 <= shard_index < shards:
        raise ValueError('Invalid shard index/count')
    tasks = manifest['tasks']
    if len(tasks) != len(set(tasks)):
        raise ValueError('Duplicate tasks')
    limits = manifest['task_step_limits']
    jobs = []
    for phase in ('clean', 'random'):
        original = manifest['command_overrides'][phase]
        values = overrides_dict(original)
        for key, expected in {'EVALUATION.action_horizon':'16', 'EVALUATION.replan_steps':'16',
                              'EVALUATION.num_inference_steps':'10',
                              'EVALUATION.skip_get_obs_within_replan':'false'}.items():
            if values.get(key) != expected:
                raise ValueError(f'Unsupported/changed formal protocol: {key}')
        episode_count = int(values['EVALUATION.eval_num_episodes'])
        for task in tasks:
            args = [item for item in original if not item.startswith('MULTIRUN.')
                    and item.split('=', 1)[0] not in {'gpu_id', 'EVALUATION.task_name'}]
            args.append(f'EVALUATION.task_name={task}')
            jobs.append(dict(id=f'{phase}__{task}', task=task, phase=phase,
                episodes=episode_count,
                approximate_work=limits[task]*episode_count*(2.3 if phase == 'random' else 1),
                argv=[sys.executable, str(packet/'code/experiments/robotwin/eval_robotwin_single.py'), *args],
                result=str(Path(manifest['result_dirs'][phase])/task/f'_result_{phase}.txt'),
                seed_manifest=values.get('EVALUATION.eval_seed_manifest', 'null')))


    jobs.sort(key=lambda j: (-j['approximate_work'], j['id']))
    bins, costs = [[] for _ in range(shards)], [0]*shards
    for job in jobs:
        selected = min(range(shards), key=lambda i: (costs[i], i))
        bins[selected].append(job)
        costs[selected] += job['approximate_work']
    return bins[shard_index]


def result_value(path):
    value = None
    for line in Path(path).read_text().splitlines():
        try:
            value = float(line.strip())
        except ValueError:
            pass
    if value is None or not 0 <= value <= 1:
        raise ValueError(f'Missing/invalid formal result: {path}')
    return value


def run(packet, jobs, output, gpu_ids, workers, retained_jobs=None, completion_reader=None):


    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if not visible or set(gpu_ids) - set(visible.split(',')):
        raise ValueError('Set CUDA_VISIBLE_DEVICES to the formally allocated GPU IDs; requested IDs must be a subset')
    if workers not in (1, 2):
        raise ValueError('Use one worker/GPU; two only after a measured concurrency pilot')
    retained_jobs = retained_jobs or {}
    if set(retained_jobs) & {j['id'] for j in jobs}:
        raise ValueError('A retained completed job must never be launched again')
    if any(r['status'] != 'complete' or r['returncode'] != 0 for r in retained_jobs.values()):
        raise ValueError('Only validated complete jobs may be retained')
    for job in jobs:
        if Path(job['result']).exists():
            raise FileExistsError(f'Refusing to overwrite an existing result: {job["result"]}')
        if job['seed_manifest'].strip('"\'').lower() in ('none', 'null', ''):
            raise ValueError('HPO evaluation requires a prepared shared scene/instruction manifest for each phase')
        if not Path(job['seed_manifest'].strip('"\'')).is_file():
            raise FileNotFoundError(job['seed_manifest'])
    cache = Path(tempfile.mkdtemp(prefix='robotwin-eval-queue-'))
    ledger_path = output/'ledger.json'
    ledger = dict(jobs=dict(retained_jobs), automatic_retries=False, peak_workers=0, cache=str(cache))
    def save():
        temp = ledger_path.with_suffix('.tmp')
        temp.write_text(json.dumps(ledger, indent=2)+'\n')
        temp.replace(ledger_path)
    queue = deque(jobs)
    free = [(gpu, i) for gpu in gpu_ids for i in range(workers)]
    running = []
    failed = False
    locks = packet/'parallel_queue_claims'
    locks.mkdir(exist_ok=True)


    for job in jobs:
        with (locks/f'{job["id"]}.json').open('x') as f:
            json.dump(dict(output=str(output), job=job['id']), f)
    save()
    while queue or running:
        while queue and free and not failed:
            job = queue.popleft()
            gpu, slot = free.pop(0)
            env = os.environ.copy()
            env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')
            local = cache/f'gpu-{gpu}-slot-{slot}'
            for key, suffix in [('WARP_CACHE_PATH','warp'), ('IMAGEWAM_WARP_CACHE_ROOT','warp'), ('TRITON_CACHE_DIR','triton'),
                                ('TORCH_EXTENSIONS_DIR','torch'), ('NUMBA_CACHE_DIR','numba')]:
                env[key] = str(local/suffix)
            flux = '/data/user/gae_wam/ImageWAM/third_party/flux2'


            curobo_src=packet/'code/third_party/RoboTwin/envs/curobo/src'
            env['PYTHONPATH'] = f'{curobo_src}:{packet}/code:{packet}/code/src:{flux}/src:{flux}'
            command = [*job['argv'], f'gpu_id={gpu}', f'hydra.run.dir={output}/hydra/{job["id"]}']
            record = dict(status='starting', started=time.time(), gpu=gpu, slot=slot,
                          episodes=job['episodes'], command=command, result=job['result'])
            ledger['jobs'][job['id']] = record
            save()
            log = (output/f'{job["id"]}.log').open('x')
            try:
                process = subprocess.Popen(command, cwd=packet/'code', env=env,
                                           stdout=log, stderr=subprocess.STDOUT)
            except Exception as exc:
                log.close()
                record.update(status='technical_error', error=repr(exc))
                save()
                raise
            record.update(status='running', pid=process.pid)
            running.append((process, log, job, gpu, slot))
            ledger['peak_workers'] = max(ledger['peak_workers'], len(running))
            save()
        for entry in list(running):
            process, log, job, gpu, slot = entry
            code = process.poll()
            if code is None:
                continue
            log.close()
            record = ledger['jobs'][job['id']]
            record.update(returncode=code, seconds=time.time()-record['started'])
            try:
                if code != 0:
                    raise RuntimeError(f'Worker exit {code}')
                if completion_reader is None:
                    record.update(status='complete', success_rate=result_value(job['result']))
                else:


                    record.update(completion_reader(job))
            except Exception as exc:
                record.update(status='technical_error', error=repr(exc))
                log_path=output/f'{job["id"]}.log'
                record['log']=str(log_path)
                print(f'[worker-error] {job["id"]} exit={code} log={log_path}',flush=True)
                print('\n'.join(log_path.read_text(errors='replace').splitlines()[-30:]),flush=True)
                failed = True
            running.remove(entry)
            free.append((gpu, slot))
            save()
        if failed and not running:
            ledger['not_started'] = [j['id'] for j in queue]
            save()
            raise RuntimeError('Technical error: stopped launching new jobs; running jobs were allowed to finish; no retries')
        if running:
            time.sleep(1)
    ledger['complete'] = True
    save()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['plan', 'run'])
    p.add_argument('--packet', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu-ids', default='0,1,2,3,4,5,6,7')
    p.add_argument('--workers-per-gpu', type=int, choices=[1,2], default=1)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--shard-index', type=int, default=0)
    a = p.parse_args()
    packet = a.packet.resolve()
    manifest = load(packet/'manifest.json')
    if not manifest.get('ready'):
        raise ValueError('A ready, freshly prepared evaluation packet is required')
    if a.mode == 'run':

        if (any(Path(path).exists() for path in manifest['result_dirs'].values())
                and not (packet/'parallel_queue_claims').is_dir()):
            raise FileExistsError('Use a NEW packet; historical/active result directories already exist')
    jobs = make_jobs(packet, manifest, a.num_shards, a.shard_index)
    gpu_ids = a.gpu_ids.split(',')
    if len(gpu_ids) != len(set(gpu_ids)) or any(not g for g in gpu_ids):
        raise ValueError('GPU IDs must be nonempty and unique')
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output/'plan.json').write_text(json.dumps(dict(jobs=jobs, num_shards=a.num_shards,
        shard_index=a.shard_index, gpu_ids=gpu_ids, workers_per_gpu=a.workers_per_gpu,
        episode_total=sum(j['episodes'] for j in jobs),
        scheduling_only=True, model_inference_started=False), indent=2)+'\n')
    if a.mode == 'run':
        run(packet, jobs, a.output, gpu_ids, a.workers_per_gpu)
    print(f'{a.mode}: {len(jobs)} task/phase jobs; {sum(j["episodes"] for j in jobs)} episodes; {a.output}')
