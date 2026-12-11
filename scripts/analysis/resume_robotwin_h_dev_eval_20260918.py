"""New, one-shot recovery packets for the three stopped HPO evaluations."""
import argparse
import copy
import json
from pathlib import Path
import yaml

from scripts.analysis.prepare_robotwin_h_tuning_eval_20260917 import prepare
from scripts.analysis.robotwin_fixed_task_init_20260918 import PATCHES
from scripts.analysis.robotwin_parallel_eval_queue_20260917 import make_jobs, run
from scripts.analysis.summarize_robotwin_h_dev_eval_20260917 import validated_task


def load(path):
    return json.loads(path.read_text())


def inspect_previous(work):
    packet = work/'evaluation'
    manifest = load(packet/'manifest.json')
    ledger = load(work/'queue/ledger.json')
    planned = {j['id']: j for j in make_jobs(packet, manifest)}
    jobs = ledger['jobs']
    if (any(r['status'] not in ('complete', 'technical_error') for r in jobs.values())
            or set(jobs) & set(ledger.get('not_started', []))
            or set(jobs) | set(ledger.get('not_started', [])) != set(planned)):
        raise ValueError('Previous queue is active or lacks a final, complete stopped-job ledger')
    retained = {}
    failed = []
    for key, job in planned.items():
        phase, task = job['phase'], job['task']
        directory = Path(manifest['result_dirs'][phase])/task
        record = jobs.get(key)
        if record and record['status'] == 'complete':
            if record['command'][:len(job['argv'])] != job['argv']:
                raise ValueError(f'Unexpected original worker command: {key}')
            if task in PATCHES:
                raise ValueError(f'Cannot retain a task whose initialization is being fixed: {key}')
            rows, _ = validated_task(packet, manifest, phase, task, record)
            retained[key] = dict(copy.deepcopy(record), retained_from=str(work/'queue/ledger.json'),
                                 retained_episodes=len(rows))
        else:
            rows = directory/'episode_end_states.jsonl'
            if Path(job['result']).exists() or (rows.exists() and rows.read_text().strip()):
                raise ValueError(f'Unfinished task has outcomes; do not replay them: {key}')
            if record:
                log = Path(record['log']).read_text(errors='replace')
                if key != 'random__open_laptop' or "'open_laptop' object has no attribute 'arm_tag'" not in log:
                    raise ValueError(f'Unreviewed technical failure: {key}')
                failed.append(key)
    if failed != ['random__open_laptop']:
        raise ValueError(f'Expected the reviewed open_laptop failure, got {failed}')
    return manifest, retained


def compare_protocol(previous_packet, packet, old, new):
    for key in ('source', 'training_seed', 'evaluation_seed', 'tasks',
                'task_step_limits', 'episodes_per_task_per_phase', 'expected_rollouts'):
        if old[key] != new[key]:
            raise ValueError(f'Recovery changed {key}')


    allowed = {}
    for phase in ('clean', 'random'):
        for filename in (f'{phase}_resolved.yaml', f'assets/{phase}_seed_manifest.json',
                         'assets/dataset_stats.json'):
            a = (previous_packet/filename).read_text().replace(str(previous_packet), '<PACKET>')
            b = (packet/filename).read_text().replace(str(packet), '<PACKET>')
            if filename.endswith('_resolved.yaml'):
                a, b = yaml.safe_load(a), yaml.safe_load(b)
                old_output, new_output = a.pop('output_dir'), b.pop('output_dir')
                if old_output != new_output:
                    allowed[phase] = dict(path='output_dir', previous=old_output, recovery=new_output)
            if a != b:
                raise ValueError(f'Recovery changed effective config/panel/stats: {filename}')
        a = [v.replace(str(previous_packet), '<PACKET>') for v in old['command_overrides'][phase]]
        b = [v.replace(str(packet), '<PACKET>') for v in new['command_overrides'][phase]]
        if a != b:
            raise ValueError(f'Recovery changed inference command: {phase}')
    return dict(packet_paths_remapped=True, output_timestamp_changes=allowed,
                other_effective_config_changes=[])


def remaining_jobs(packet, manifest, retained):
    jobs = [j for j in make_jobs(packet, manifest) if j['id'] not in retained]

    jobs.sort(key=lambda j: j['task'] not in PATCHES)
    return jobs


def prepare_recovery(previous, work):
    previous, work = previous.resolve(), work.resolve()
    if work.exists():
        raise FileExistsError(f'Recovery directory already exists: {work}')
    old, retained = inspect_previous(previous)
    packet = work/'evaluation'
    source_packet = previous/'evaluation'
    manifests = {p: source_packet/'assets'/f'{p}_seed_manifest.json' for p in ('clean', 'random')}
    new = prepare(Path(old['source']['config']).parent, packet, manifests,
                  old['episodes_per_task_per_phase'])
    config_diff = compare_protocol(source_packet, packet, old, new)
    (packet/'parent_child_config_diff.json').write_text(json.dumps(config_diff, indent=2)+'\n')
    for phase, root in new['result_dirs'].items():
        destination = Path(root)
        destination.mkdir(parents=True, exist_ok=False)
        destination.chmod(0o1777)
        for task in new['tasks']:
            if f'{phase}__{task}' in retained:
                (destination/task).symlink_to(Path(old['result_dirs'][phase])/task, target_is_directory=True)
    new['recovery'] = dict(previous_work=str(previous), retained_jobs=retained,
                           retained_episodes=sum(r['retained_episodes'] for r in retained.values()),
                           retry_reason='Reviewed technical initialization exception, before any completed episode',
                           no_success_based_selection=True)
    new['limitations'].append('Three task setup methods initialize expert-only success metadata; see task_initialization.patch. Other tasks reuse unchanged outcomes.')
    (packet/'manifest.json').write_text(json.dumps(new, indent=2)+'\n')
    plan = remaining_jobs(packet, new, retained)
    (work/'remaining_plan.json').write_text(json.dumps(dict(
        retained_jobs=sorted(retained), remaining_jobs=[j['id'] for j in plan],
        retained_episodes=new['recovery']['retained_episodes'],
        remaining_episodes=sum(j['episodes'] for j in plan),
        total_episodes=new['expected_rollouts'], training_started=False,
        evaluation_started=False), indent=2)+'\n')


    work.chmod(0o1777)
    packet.chmod(0o1777)
    return check_recovery(work)


def check_recovery(work):
    packet = work/'evaluation'
    manifest = load(packet/'manifest.json')
    recovery = manifest['recovery']
    previous = Path(recovery['previous_work'])
    old, retained = inspect_previous(previous)
    if retained != recovery['retained_jobs']:
        raise ValueError('Original completed results/ledger changed after recovery preparation')
    compare_protocol(previous/'evaluation', packet, old, manifest)
    for key, record in retained.items():
        phase, task = key.split('__', 1)
        path = Path(manifest['result_dirs'][phase])/task
        original = Path(old['result_dirs'][phase])/task
        if not path.is_symlink() or path.resolve() != original.resolve():
            raise ValueError(f'Incorrect retained-result link: {key}')
        validated_task(packet, manifest, phase, task, record)
    jobs = remaining_jobs(packet, manifest, retained)
    kept = sum(r['retained_episodes'] for r in retained.values())
    count = sum(j['episodes'] for j in jobs)
    if kept + count != manifest['expected_rollouts']:
        raise ValueError('Recovery rollout denominator differs from original panel')
    if (work/'queue').exists() or (packet/'parallel_queue_claims').exists():
        raise FileExistsError('Recovery already claimed/started; do not submit it twice')
    return dict(ready=True, packet=str(packet), retained_episodes=kept,
                remaining_episodes=count, remaining_task_phases=len(jobs),
                total_episodes=kept+count, new_gpu_work_started=False)


def run_recovery(work, gpu_ids):
    check_recovery(work)
    packet = work/'evaluation'
    manifest = load(packet/'manifest.json')
    retained = manifest['recovery']['retained_jobs']
    jobs = remaining_jobs(packet, manifest, retained)
    output = work/'queue'
    output.mkdir(exist_ok=False)
    (output/'plan.json').write_text(json.dumps(dict(jobs=jobs, retained_jobs=list(retained),
            episode_total=sum(j['episodes'] for j in jobs),gpu_ids=gpu_ids), indent=2)+'\n')
    run(packet, jobs, output, gpu_ids, 1, retained_jobs=retained)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'check', 'run'])
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--previous', type=Path)
    parser.add_argument('--gpu-ids', default='0,1,2,3,4,5,6,7')
    args = parser.parse_args()
    if args.mode == 'prepare':
        if args.previous is None:
            parser.error('prepare requires --previous')
        print(json.dumps(prepare_recovery(args.previous, args.work), indent=2))
    elif args.mode == 'check':
        print(json.dumps(check_recovery(args.work), indent=2))
    else:
        ids = args.gpu_ids.split(',')
        if len(ids) != 8 or len(set(ids)) != 8:
            parser.error('Assign exactly eight distinct GPUs')
        run_recovery(args.work, ids)
