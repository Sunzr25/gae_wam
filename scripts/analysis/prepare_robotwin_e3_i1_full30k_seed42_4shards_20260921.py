"""E3 / I1 final-30k evaluation (eval seed42): four independent 8-GPU jobs, 50 x 100 x 2."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import yaml

from scripts.analysis.prepare_robotwin_imagewam_full50_eval_20260910 import (
    BUNDLE, FLUX, ROBOTWIN, TASK_CONFIG, task_override, phase_overrides,
    checkpoint_structure,
)
from scripts.analysis.prepare_robotwin_h_tuning_eval_20260917 import deployment_config
from scripts.analysis.prepare_robotwin_geoeffect_full50_eval_20260911 import differences
from scripts.analysis.summarize_robotwin_imagewam_full50_eval_20260910 import task_records
from scripts.setup.build_robotwin_h_dev_curobo_20260917 import RUNTIME, require_runtime

RUNS = Path('/data/user/mask3dimagewam/runs')
TRAINING_RUNS = {
    'e3': RUNS/'robotwin-h-tuning-clean-20260917/e3_weakagree-seed42-sched30000-stop30000-r1',
    'i1': RUNS/'robotwin-h-tuning-clean-20260917/i1_matched-seed42-sched30000-stop30000-r1',
}
EVAL_ROOTS = {
    method: RUNS/f'robotwin-{method}-full30k-eval-seed42-4x8gpu-20260921-r1'
    for method in TRAINING_RUNS
}
SEED_PROTOCOL = ('Existing expert-solvable candidate filter starts at 4,300,000 '
                 '(100000*(1+42)); policy inference seed also follows 42. '
                 'Actual accepted seeds/instructions must be recorded. Not a frozen paired scene set.')
REFERENCE = RUNS/'robotwin-seed43-full50-eval-20260916/imagewam-eval-4eDvE9d4/evaluation'
PHASES = {'clean': 'demo_clean', 'random': 'demo_randomized'}
JOBS = ('shard1', 'shard2', 'shard3', 'shard4')


def load(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2)
        f.write('\n')


def partition(limits):
    """Longest time-limit first, balanced task counts; no success-based selection."""
    if len(limits) != 50:
        raise ValueError('Exactly 50 tasks required')
    groups = {j: [] for j in JOBS}
    loads = dict.fromkeys(JOBS, 0)
    caps = dict(zip(JOBS, (13, 13, 12, 12)))
    for task in sorted(limits, key=lambda t: (-limits[t], t)):
        job = min((j for j in JOBS if len(groups[j]) < caps[j]), key=lambda j: (loads[j], j))
        groups[job].append(task)
        loads[job] += limits[task]
    return groups


def final_gate(run, require=False):
    checkpoint = run/'checkpoints/weights/step_030000.pt'
    completion = run/'completion.json'
    missing = [str(p) for p in (checkpoint, completion) if not p.is_file()]
    if missing:
        if require:
            raise RuntimeError('Final 30k save not complete; no GPU work started. Await: ' + ', '.join(missing))
        return {'ready': False, 'awaiting': missing}
    done = load(completion)
    if (done['step'] != 30000 or done['scheduler_horizon'] != 30000
            or Path(done['final_weights']).resolve() != checkpoint.resolve()):
        raise ValueError('Completion record does not identify the exact final 30k weights')
    structure = checkpoint_structure(checkpoint, 30000)

    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    with FakeTensorMode():
        stored = torch.load(checkpoint, weights_only=True, mmap=True, map_location='cpu')
    training = yaml.safe_load((run/'config.yaml').read_text())
    if (stored.get('geometric_effect_config') or {}) != (training['model'].get('geometric_effect') or {}):
        raise ValueError('Final checkpoint method metadata differs from the training configuration')
    return {'ready': True, 'checkpoint_check': structure}


def resolved(packet, args):
    with initialize_config_dir(config_dir=str(packet/'code/configs'), version_base='1.3'):
        return OmegaConf.to_container(compose(config_name='sim_robotwin', overrides=args), resolve=True)


def prepare(method, root):
    train = TRAINING_RUNS[method]
    training = yaml.safe_load((train/'config.yaml').read_text())
    if training['max_steps'] != 30000 or training.get('stop_after_steps') is not None or training['seed'] != 42:
        raise ValueError('This packet is exclusively for the selected independent seed42 full30k run')
    if bool(training['model'].get('geometric_effect', {}).get('enabled', False)) != (method == 'e3'):
        raise ValueError('Selected method does not match the training configuration')
    deployed = deployment_config(training)
    reference_training = yaml.safe_load((REFERENCE/'assets/source_training_config.yaml').read_text())
    diff = differences(task_override(reference_training, Path('/stats')),
                       task_override(deployed, Path('/stats')))
    if diff or load(train/'dataset_stats.json') != load(REFERENCE/'assets/dataset_stats.json'):
        raise ValueError(f'Deployment or normalization differs from the existing baseline: {diff}')
    with tarfile.open(BUNDLE/'source.tar') as archive:
        limits = yaml.safe_load(archive.extractfile('third_party/RoboTwin/task_config/_eval_step_limit.yml'))
    groups = partition(limits)
    runtime = require_runtime()
    gate = final_gate(train)
    root.mkdir(parents=True, exist_ok=False)
    root.chmod(0o1777)
    plan = dict(method=method, training_run=str(train), training_seed=42, evaluation_seed=42,
        checkpoint_step=30000, tasks=list(limits), groups=groups, jobs={},
        expected_rollouts={'clean': 5000, 'random': 5000, 'total': 10000},
        split_rule='Deterministic longest task time-limit first, capacities 13/13/12/12; no outcomes read.',
        resources='Four independent 8-GPU allocations; 1 task/GPU; clean then random in each allocation.',
        created_utc=datetime.now(timezone.utc).isoformat(), training_started=False, evaluation_started=False)
    reference = load(REFERENCE/'manifest.json')
    checkpoint = train/'checkpoints/weights/step_030000.pt'
    for job, tasks in groups.items():
        packet = root/job/'evaluation'
        packet.mkdir(parents=True)
        code = packet/'code'
        code.mkdir()
        with tarfile.open(BUNDLE/'source.tar') as archive:
            archive.extractall(code, filter='data')
        simulator = code/'third_party/RoboTwin'
        (simulator/'assets').symlink_to(ROBOTWIN/'assets', target_is_directory=True)
        (simulator/'envs/curobo').symlink_to(RUNTIME, target_is_directory=True)
        (simulator/'policy').mkdir(exist_ok=True)
        (simulator/'policy/imagewam_policy').symlink_to(code/'experiments/robotwin/imagewam_policy', target_is_directory=True)
        assets = packet/'assets'
        assets.mkdir()
        shutil.copyfile(train/'config.yaml', assets/'source_training_config.yaml')
        shutil.copyfile(train/'dataset_stats.json', assets/'dataset_stats.json')
        generated = task_override(deployed, assets/'dataset_stats.json')
        (code/f'configs/task/{TASK_CONFIG}.yaml').write_text(
            '# @package _global_\n' + yaml.safe_dump(generated, sort_keys=False))
        write(packet/'reference_deployment_diff.json', dict(effective_deployment_diff=diff,
            normalization_statistics_equal=True, reference=str(REFERENCE),
            note='Auxiliary training geometry removed ONLY from action-only deployment, not from training.'))
        commands = {}
        for phase in PHASES:
            full_args = phase_overrides(packet, checkpoint, list(limits), phase, list(range(8)))
            full = resolved(packet, full_args)
            commands[phase] = [f'EVALUATION.task_name="{",".join(tasks)}"'
                if a.startswith('EVALUATION.task_name=') else a for a in full_args]
            shard = resolved(packet, commands[phase])
            full['output_dir'] = shard['output_dir']  
            delta = differences(full, shard)
            if {d['path'] for d in delta} != {'EVALUATION.task_name'}:
                raise ValueError(f'Unexpected sharding protocol change: {delta}')
            OmegaConf.save(OmegaConf.create(shard), packet/f'{phase}_resolved.yaml')
            write(packet/f'{phase}_full50_to_shard_diff.json', delta)
        tag = '_'.join(checkpoint.relative_to(RUNS).parts[:2])
        result_dirs = {p: str(code/'evaluate_results/robotwin'/tag/p) for p in PHASES}
        for result in result_dirs.values():
            Path(result).mkdir(parents=True)
            Path(result).chmod(0o1777)

        packet.chmod(0o1777)
        code.chmod(0o1777)
        manifest = dict(profile=method+'_independent_full30k', shard_id=job,
            packet=str(packet), training_seed=42, evaluation_seed=42,
            source=dict(checkpoint=str(checkpoint), config=str(train/'config.yaml'),
                stats=str(train/'dataset_stats.json'), step=30000),
            tasks=tasks, task_step_limits={t: limits[t] for t in tasks},
            episodes_per_task={p: 100 for p in PHASES}, phase_task_configs=PHASES,
            expected_rollouts={**{p: len(tasks)*100 for p in PHASES}, 'total': len(tasks)*200},
            command_overrides=commands, result_dirs=result_dirs, preparation_final_gate=gate,
            source_bundle=str(BUNDLE/'source.tar'), reference_packet=str(REFERENCE),
            inference=reference['inference'], seed_protocol=SEED_PROTOCOL,
            candidate_seed_start=4300000, failure_policy=reference['failure_policy'],
            simulator_vendor_commit=reference['simulator_vendor_commit'],
            runtime_change=dict(curobo_path=str(RUNTIME), source_commit=runtime['commit'],
                arch_list=runtime['arch_list'], numerical_compiler_flags_unchanged=True),
            historical_evaluator_unchanged=True, hpo_fixed_panel_patch_applied=False,
            limitations=['Same historical expert-admission protocol, not a strictly paired scene panel.',
                'Retains the existing main-table simulator code including its known clutter-reset limitation; no HPO r2 patch.',
                'This allocation CUDA/Vulkan/planner checks occur at launch, before evaluation.',
                'No intermediate checkpoint fallback; no automatic retry or resume.'],
            evaluation_started=False)
        write(packet/'manifest.json', manifest)
        plan['jobs'][job] = dict(packet=str(packet), tasks=tasks,
            task_count=len(tasks), rollouts=len(tasks)*200)
    write(root/'plan.json', plan)
    return plan


def check(method, root, job, launch=False):
    train = TRAINING_RUNS[method]
    plan = load(root/'plan.json')
    if (plan.get('method') != method or plan['training_run'] != str(train)
            or plan['training_seed'] != 42 or plan['evaluation_seed'] != 42):
        raise ValueError('Wrong method/training run/evaluation seed in plan')
    flat = [t for j in JOBS for t in plan['groups'][j]]
    if len(flat) != 50 or len(set(flat)) != 50 or set(flat) != set(plan['tasks']):
        raise ValueError('Missing/overlapping shard task coverage')
    packet = Path(plan['jobs'][job]['packet'])
    m = load(packet/'manifest.json')
    if (m['profile'] != method+'_independent_full30k' or m['tasks'] != plan['groups'][job] or m['tasks'] != plan['jobs'][job]['tasks']
            or m['evaluation_seed'] != 42 or m['training_seed'] != 42
            or m['source']['checkpoint'] != str(train/'checkpoints/weights/step_030000.pt')
            or m['expected_rollouts']['total'] != len(m['tasks'])*200):
        raise ValueError('Shard identity changed')
    training = yaml.safe_load((train/'config.yaml').read_text())
    if training != yaml.safe_load((packet/'assets/source_training_config.yaml').read_text()):
        raise ValueError('Training configuration changed since preparation')
    if load(train/'dataset_stats.json') != load(packet/'assets/dataset_stats.json'):
        raise ValueError('Normalization statistics changed')
    for phase, config in PHASES.items():
        c = yaml.safe_load((packet/f'{phase}_resolved.yaml').read_text())
        live = resolved(packet, m['command_overrides'][phase])
        live['output_dir'] = c['output_dir']
        if differences(c, live):
            raise ValueError('Saved config and launch command differ')
        e = c['EVALUATION']
        if (c['seed'] != 42 or c['ckpt'] != m['source']['checkpoint'] or e['task_config'] != config
                or e['task_name'].split(',') != m['tasks'] or e['eval_num_episodes'] != 100
                or e['action_horizon'] != 16 or e['replan_steps'] != 16 or e['num_inference_steps'] != 10
                or e['eval_seed_manifest'] is not None or e['skip_get_obs_within_replan']
                or e['instruction_type'] != 'unseen' or e['text_cfg_scale'] != 1.0
                or e['robotwin_camera_layout'] != 'compact_288x256'
                or c['model'].get('geometric_effect', {}).get('enabled', False)
                or c['model'].get('mask_enabled', False)):
            raise ValueError('Formal action-only inference protocol changed')
    require_runtime()

    model = c['model']
    weight_files = [Path(model[k]) for k in ('flux2_model_path', 'ae_model_path')]
    qwen = Path(model['qwen3_model_spec'])
    weight_files += [qwen/name for name in set(load(qwen/'model.safetensors.index.json')['weight_map'].values())]
    for path in weight_files:
        with path.open('rb') as f:
            f.read(1)
    for task in m['tasks']:
        (packet/f'code/third_party/RoboTwin/envs/{task}.py').read_text()
    for folder in ('objects', 'background_texture/seen', 'background_texture/unseen', 'embodiments/aloha-agilex'):
        path = ROBOTWIN/'assets'/folder
        if not path.is_dir() or not os.access(path, os.R_OK | os.X_OK):
            raise PermissionError(f'Simulator assets unreadable: {path}')
    for folder in (packet, packet/'code', *(Path(d) for d in m['result_dirs'].values())):

        with tempfile.TemporaryDirectory(prefix='permission-probe-', dir=folder):
            pass
    if (packet/'execution_claim.json').exists():
        raise FileExistsError('Already started: no implicit retry or overwrite')
    gate = final_gate(train, require=launch)
    return dict(cpu_ready=True, submission_ready=gate['ready'], final_gate=gate,
        shard=job, task_count=len(m['tasks']), rollouts=len(m['tasks'])*200,
        evaluation_seed=42, packet=str(packet), gpu_work_started=False)


def collect_shard(packet, phase):
    m = load(packet/'manifest.json')
    d = Path(m['result_dirs'][phase])
    if not (d/'failed_tasks.txt').exists() or (d/'failed_tasks.txt').read_text().strip():
        raise ValueError('Manager incomplete or technical task failure')
    s = load(d/'summary.json')
    expected = dict(checkpoint=m['source']['checkpoint'], seed=42, eval_num_episodes=100,
        instruction_type='unseen', action_horizon=16, replan_steps=16, num_inference_steps=10,
        robotwin_camera_layout='compact_288x256', eval_seed_manifest=None,
        task_configs={phase: PHASES[phase]})
    if s['phases'] != [phase] or any(s['contract'][k] != v for k, v in expected.items()):
        raise ValueError('Result protocol/checkpoint differs from prepared evaluation')
    rates = {r['task_name']: r[f'{phase}_success_rate'] for r in s['per_task']}
    if len(s['per_task']) != len(m['tasks']) or set(rates) != set(m['tasks']):
        raise ValueError('Duplicate/missing result tasks')
    records = []
    for task in m['tasks']:
        rows = task_records(d/task/'episode_end_states.jsonl', 100)
        success = sum(r['success'] for r in rows)
        if rates[task] is None or abs(rates[task] - success/100) > 1e-10:
            raise ValueError('Per-task success mismatch')
        records.append(dict(phase=phase, task=task, N=100, success=success, success_rate=success/100))
    return dict(N=len(records)*100, success=sum(r['success'] for r in records), per_task=records)


def execute(method, root, job):
    authorization = check(method, root, job, launch=True)
    packet = Path(authorization['packet'])
    m = load(packet/'manifest.json')
    write(packet/'execution_claim.json', dict(started_utc=datetime.now(timezone.utc).isoformat(), authorization=authorization))
    env = os.environ.copy()
    env['PYTHONPATH'] = f'{packet}/code/third_party/RoboTwin/envs/curobo/src:{packet}/code:{packet}/code/src:{FLUX}/src:{FLUX}'
    reports = {}
    for phase in PHASES:
        command = [sys.executable, str(packet/'code/experiments/robotwin/run_robotwin_manager.py'),
                   *m['command_overrides'][phase]]
        with (packet/f'manager_{phase}.log').open('x') as log:
            subprocess.run(command, cwd=packet/'code', env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        reports[phase] = collect_shard(packet, phase)
        write(packet/f'summary_{phase}_shard.json', reports[phase])
    return reports


def aggregate(method, root):
    train = TRAINING_RUNS[method]
    plan = load(root/'plan.json')
    if plan.get('method') != method or plan['training_run'] != str(train):
        raise ValueError('Wrong method/training run in aggregation')
    reports = {p: [] for p in PHASES}
    for job in JOBS:
        packet = Path(plan['jobs'][job]['packet'])
        m = load(packet/'manifest.json')
        if (m['source']['checkpoint'] != str(train/'checkpoints/weights/step_030000.pt')
                or m['training_seed'] != 42 or m['evaluation_seed'] != 42
                or m['profile'] != method+'_independent_full30k'):
            raise ValueError('Mixed checkpoint/method/seed in aggregation')
        for phase in PHASES:
            reports[phase].extend(collect_shard(packet, phase)['per_task'])
    result = dict(evaluation_seed=42, training_seed=42, checkpoint=str(train/'checkpoints/weights/step_030000.pt'), overall={})
    for phase, rows in reports.items():
        if len(rows) != 50 or {r['task'] for r in rows} != set(plan['tasks']):
            raise ValueError('Full50 aggregation duplicate/missing tasks')
        success = sum(r['success'] for r in rows)
        result['overall'][phase] = dict(N=5000, success=success, success_rate=success/5000)
    output = root/'summary_full50'
    output.mkdir(exist_ok=False)
    write(output/'summary.json', result)
    with (output/'per_task.csv').open('x') as f:
        writer = csv.DictWriter(f, fieldnames=['phase', 'task', 'N', 'success', 'success_rate'])
        writer.writeheader()
        writer.writerows(r for p in PHASES for r in reports[p])
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'preflight', 'check-launch', 'run', 'aggregate'])
    p.add_argument('--method', required=True, choices=tuple(TRAINING_RUNS))
    p.add_argument('--root', type=Path)
    p.add_argument('--job', choices=JOBS)
    a = p.parse_args()
    root = a.root or EVAL_ROOTS[a.method]
    if a.mode == 'prepare':
        report = prepare(a.method, root)
    elif a.mode == 'aggregate':
        report = aggregate(a.method, root)
    elif not a.job:
        p.error('--job is required')
    elif a.mode == 'run':
        report = execute(a.method, root, a.job)
    else:
        report = check(a.method, root, a.job, launch=a.mode == 'check-launch')
    print(json.dumps(report, indent=2))
