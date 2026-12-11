"""One authorized technical restart of E3 shard4 RANDOM, unchanged evaluator."""
import argparse
import copy
import csv
from datetime import datetime, timezone
import filecmp
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from omegaconf import OmegaConf
import yaml

from scripts.analysis.prepare_robotwin_e3_i1_full30k_seed42_4shards_20260921 import (
    EVAL_ROOTS, TRAINING_RUNS, FLUX, TASK_CONFIG, collect_shard, differences,
    final_gate, load, require_runtime, resolved, write,
)

SOURCE_ROOT = EVAL_ROOTS['e3']
SOURCE = SOURCE_ROOT / 'shard4/evaluation'
ROOT = Path('/data/user/mask3dimagewam/runs/robotwin-e3-shard4-random-recovery-20260922-r1')
ERROR = 'Objects is unstable in seed(4300002), unstable objects: garbage'


def remap(value, source, destination):
    if isinstance(value, dict):
        return {k: remap(v, source, destination) for k, v in value.items()}
    if isinstance(value, list):
        return [remap(v, source, destination) for v in value]
    return value.replace(str(source), str(destination)) if isinstance(value, str) else value


def inspect_source(source=SOURCE):
    m = load(source / 'manifest.json')
    if (m['profile'] != 'e3_independent_full30k' or m['shard_id'] != 'shard4'
            or m['evaluation_seed'] != 42 or m['training_seed'] != 42
            or m['source']['checkpoint'] != str(TRAINING_RUNS['e3'] / 'checkpoints/weights/step_030000.pt')
            or len(m['tasks']) != 12):
        raise ValueError('Not the reviewed E3 final30k seed42 shard4')
    clean = collect_shard(source, 'clean')
    if clean != load(source / 'summary_clean_shard.json'):
        raise ValueError('Saved clean summary differs from raw episodes')
    directory = Path(m['result_dirs']['random'])
    log = (source / 'manager_random.log').read_text()
    if ERROR not in log or 'worker failed: task=dump_bin_bigbin, phase=random, gpu=4, return_code=1' not in log:
        raise ValueError('Source is not the reviewed failed random attempt')
    if 'manager finished successfully' in log:
        raise ValueError('Original random completed; do not duplicate it')
    for task in m['tasks']:
        rows = directory / task / 'episode_end_states.jsonl'
        if rows.exists() and rows.read_text().strip():
            raise ValueError(f'Original random now has completed episodes: {task}; reassess recovery')
        if (directory / task / '_result_random.txt').exists():
            raise ValueError(f'Original random now has a task result: {task}')
    st = (source / 'manager_random.log').stat()
    return dict(source_packet=str(source), original_random_log_bytes=st.st_size,
        original_random_log_mtime_ns=st.st_mtime_ns, original_random_completed_episodes=0,
        clean_N=clean['N'], clean_success=clean['success'],
        technical_error=ERROR, error_stage='post-expert policy setup, before any completed policy episode')


def recovery_manifest(old, packet, receipt):
    m = remap(copy.deepcopy(old), SOURCE, packet)
    m['command_overrides'] = {'random': m['command_overrides']['random']}
    m['result_dirs'] = {'random': m['result_dirs']['random']}
    m['episodes_per_task'] = {'random': 100}
    m['phase_task_configs'] = {'random': 'demo_randomized'}
    m['expected_rollouts'] = {'random': 1200, 'total': 1200}
    m['evaluation_started'] = False
    m['recovery'] = dict(source=receipt, authorized_technical_restart=1,
        original_clean_reused=True, original_failed_random_preserved=True,
        automatic_retries=0, physics_and_stability_checks_unchanged=True,
        seed_protocol_unchanged=True, source_episode_outcomes_used_for_selection=False)
    m['limitations'] += [
        'One explicitly authorized restart after a technical setup failure; NOT a continuation of saved simulator state.',
        'Same evaluation seed/start and admission protocol; accepted scenes can differ because the historical evaluator is not a fixed panel.',
        'An unstable post-admission setup still aborts; no seed replacement, failure padding, or automatic retries.',
    ]
    return m


def validate_config_pair(old_cfg, new_cfg, source=SOURCE, packet=None):
    expected = remap(old_cfg, source, packet)

    expected['output_dir'] = new_cfg['output_dir']
    diff = differences(expected, new_cfg)
    if diff:
        raise ValueError(f'Unexpected evaluation protocol change: {diff}')


def check_code(source, packet):

    compared = 0
    task_file = f'configs/task/{TASK_CONFIG}.yaml'
    for part in ('src', 'configs', 'scripts', 'experiments', 'third_party'):
        for directory, dirs, files in os.walk(packet / 'code' / part, followlinks=False):
            dirs[:] = [d for d in dirs if d != '__pycache__' and not (Path(directory) / d).is_symlink()]
            for name in files:
                path = Path(directory) / name
                rel = path.relative_to(packet / 'code')
                if path.is_symlink() or path.suffix in ('.pyc', '.log'):
                    continue
                old = source / 'code' / rel
                if str(rel) == task_file:
                    if path.read_text() != old.read_text().replace(str(source), str(packet)):
                        raise ValueError('Generated task config changed beyond output/stat path relocation')
                elif not filecmp.cmp(old, path, shallow=False):
                    raise ValueError(f'Frozen evaluator/source differs: {rel}')
                compared += 1
    for rel in ('third_party/RoboTwin/assets', 'third_party/RoboTwin/envs/curobo'):
        if (packet / 'code' / rel).resolve() != (source / 'code' / rel).resolve():
            raise ValueError(f'Shared read-only resource changed: {rel}')
    if (packet / 'code/third_party/RoboTwin/policy/imagewam_policy').resolve() != (packet / 'code/experiments/robotwin/imagewam_policy').resolve():
        raise ValueError('Policy link must use the new frozen code, not an old output directory')
    return compared


def prepare(root):
    receipt = inspect_source()
    packet = root / 'evaluation'
    root.mkdir(parents=True, exist_ok=False)
    root.chmod(0o1777)
    packet.mkdir()
    code = packet / 'code'
    code.mkdir()
    for part in ('src', 'configs', 'scripts', 'experiments', 'third_party'):
        shutil.copytree(SOURCE / 'code' / part, code / part, symlinks=True,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.log'))
    policy = code / 'third_party/RoboTwin/policy/imagewam_policy'
    policy.unlink()
    policy.symlink_to(code / 'experiments/robotwin/imagewam_policy', target_is_directory=True)
    shutil.copytree(SOURCE / 'assets', packet / 'assets')
    task = code / f'configs/task/{TASK_CONFIG}.yaml'
    task.write_text((SOURCE / 'code' / task.relative_to(code)).read_text().replace(str(SOURCE), str(packet)))
    m = recovery_manifest(load(SOURCE / 'manifest.json'), packet, receipt)
    cfg = resolved(packet, m['command_overrides']['random'])
    old = yaml.safe_load((SOURCE / 'random_resolved.yaml').read_text())
    validate_config_pair(old, cfg, packet=packet)
    OmegaConf.save(OmegaConf.create(cfg), packet / 'random_resolved.yaml')
    write(packet / 'parent_child_config_diff.json', differences(old, cfg))
    write(packet / 'manifest.json', m)
    for path in (packet, code, Path(m['result_dirs']['random'])):
        path.mkdir(parents=True, exist_ok=True)
        path.chmod(0o1777)
    write(root / 'result_sources.json', {
        'training_run': str(TRAINING_RUNS['e3']), 'evaluation_seed': 42,
        'sources': {f'{shard}/{phase}': str(packet if (shard, phase) == ('shard4', 'random')
                      else SOURCE_ROOT / shard / 'evaluation')
                    for shard in ('shard1', 'shard2', 'shard3', 'shard4') for phase in ('clean', 'random')},
        'old_results_modified': False,
    })
    return check(root)


def check(root):
    packet = root / 'evaluation'
    receipt = inspect_source()
    m = load(packet / 'manifest.json')
    expected = recovery_manifest(load(SOURCE / 'manifest.json'), packet, receipt)
    if m != expected:
        raise ValueError('Recovery/source identity changed after preparation')
    if (packet / 'execution_claim.json').exists():
        raise FileExistsError('This authorized restart was already launched; no implicit second retry')
    if (packet / 'manager_random.log').exists():
        raise FileExistsError('Recovery already has a manager log; no overwrite')
    cfg = resolved(packet, m['command_overrides']['random'])
    saved = yaml.safe_load((packet / 'random_resolved.yaml').read_text())
    validate_config_pair(saved, cfg, source=packet, packet=packet)
    validate_config_pair(yaml.safe_load((SOURCE / 'random_resolved.yaml').read_text()), cfg, packet=packet)
    for name in ('dataset_stats.json', 'source_training_config.yaml'):
        if not filecmp.cmp(SOURCE / 'assets' / name, packet / 'assets' / name, shallow=False):
            raise ValueError(f'Recovery asset changed: {name}')
    if yaml.safe_load((packet / 'assets/source_training_config.yaml').read_text()) != yaml.safe_load((TRAINING_RUNS['e3'] / 'config.yaml').read_text()):
        raise ValueError('Training config changed')
    count = check_code(SOURCE, packet)
    gate = final_gate(TRAINING_RUNS['e3'], require=True)
    require_runtime()
    model = cfg['model']
    weights = [Path(model[k]) for k in ('flux2_model_path', 'ae_model_path')]
    qwen = Path(model['qwen3_model_spec'])
    weights += [qwen / n for n in set(load(qwen / 'model.safetensors.index.json')['weight_map'].values())]
    for path in weights:
        with path.open('rb') as f:
            f.read(1)
    for path in (root, packet, packet / 'code', Path(m['result_dirs']['random'])):
        with tempfile.TemporaryDirectory(prefix='permission-probe-', dir=path):
            pass
    return dict(ready=True, task_count=12, episodes_per_task=100, planned_rollouts=1200,
        phases=['random'], evaluation_seed=42, candidate_seed_start=m['candidate_seed_start'],
        checkpoint=gate, verified_source_files=count, clean_reused=receipt,
        original_results_modified=False, evaluation_started=False, gpu_work_started=False)


def execute(root):
    authorization = check(root)
    packet = root / 'evaluation'
    m = load(packet / 'manifest.json')
    write(packet / 'execution_claim.json', dict(started_utc=datetime.now(timezone.utc).isoformat(),
        authorization=authorization, maximum_authorized_manager_launches=1))
    env = os.environ.copy()
    env['PYTHONPATH'] = f'{packet}/code/third_party/RoboTwin/envs/curobo/src:{packet}/code:{packet}/code/src:{FLUX}/src:{FLUX}'
    command = [sys.executable, str(packet / 'code/experiments/robotwin/run_robotwin_manager.py'),
               *m['command_overrides']['random']]
    try:
        with (packet / 'manager_random.log').open('x') as log:
            subprocess.run(command, cwd=packet / 'code', env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    except subprocess.CalledProcessError as exc:
        write(packet / 'attempt_status.json', dict(status='manager_failed', return_code=exc.returncode,
            log=str(packet / 'manager_random.log'), automatic_retry=False, clean_preserved=True))
        raise RuntimeError(f'Random-only recovery failed; no retry/seed replacement. Inspect {packet}/manager_random.log') from exc
    random = collect_shard(packet, 'random')
    clean = collect_shard(SOURCE, 'clean')
    write(packet / 'summary_random_shard.json', random)
    write(packet / 'summary_shard4_clean_random.json', dict(clean=clean, random=random,
        clean_source=str(SOURCE), random_source=str(packet)))
    write(packet / 'attempt_status.json', dict(status='complete', random_N=random['N'], clean_reused=True))
    return dict(random=random, clean_reused_N=clean['N'])


def aggregate(root):
    """Explicit full50 merge after all shards finish; never modify the old table."""
    plan = load(SOURCE_ROOT / 'plan.json')
    sources = load(root / 'result_sources.json')
    all_rows, overall = [], {}
    checkpoint = str(TRAINING_RUNS['e3'] / 'checkpoints/weights/step_030000.pt')
    for phase in ('clean', 'random'):
        rows = []
        for shard in ('shard1', 'shard2', 'shard3', 'shard4'):
            p = Path(sources['sources'][f'{shard}/{phase}'])
            m = load(p / 'manifest.json')
            if (m['source']['checkpoint'] != checkpoint or m['evaluation_seed'] != 42
                    or m['training_seed'] != 42 or m['tasks'] != plan['groups'][shard]):
                raise ValueError('Wrong method/checkpoint/seed/task set in result sources')
            rows.extend(collect_shard(p, phase)['per_task'])
        if len(rows) != 50 or {r['task'] for r in rows} != set(plan['tasks']):
            raise ValueError('Duplicate/missing tasks in full50 merge')
        n, successes = sum(r['N'] for r in rows), sum(r['success'] for r in rows)
        overall[phase] = dict(N=n, success=successes, success_rate=successes/n)
        all_rows.extend(rows)
    output = root / 'summary_full50'
    output.mkdir(exist_ok=False)
    report = dict(checkpoint=checkpoint, training_seed=42, evaluation_seed=42, overall=overall,
                  result_sources=sources, technical_recovery='one unchanged-protocol shard4 random restart')
    write(output / 'summary.json', report)
    with (output / 'per_task.csv').open('x') as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'preflight', 'run', 'aggregate'))
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    fn = {'prepare': prepare, 'preflight': check, 'run': execute, 'aggregate': aggregate}[args.mode]
    print(json.dumps(fn(args.root), indent=2))
