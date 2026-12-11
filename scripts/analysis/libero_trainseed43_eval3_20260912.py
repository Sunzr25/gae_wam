"""Two fixed from-init training-seed-43 runs, each followed by six fixed eval cases."""
import argparse
import copy
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

import hydra
from omegaconf import OmegaConf
import yaml

from scripts.analysis.grounding_only_eval_seeds42_43_44_20260907 import (
    build_specs, command, normalized_protocol, runtime_environment,
)
from scripts.analysis.target3d_eval_manifest import checkpoint_fingerprint, inspect_libero_results
from scripts.analysis.compare_target3d_paired_eval import _load_results, _read_success_vector

REPO = Path('/data/user/mask3dimagewam/maskimagewam')
BUNDLE = REPO/'artifacts/launch_bundles/libero_trainseed43_eval3_20260912_r2'
RUN_PARENT = Path('/data/user/gae_wam/ImageWAM/runs/libero-trainseed43-20260912')
PARENTS = {
    'imagewam': Path('/data/user/gae_wam/ImageWAM/runs/libero-imagewam-paper-repro-e10-seed42-r1'),
    '2d3d': Path('/data/user/gae_wam/ImageWAM/runs/libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1'),
}
RUN_NAMES = {'imagewam': 'libero-imagewam-e10-trainseed43-r1',
             '2d3d': 'libero-geoeffect-e10-lw0p02-trainseed43-r1'}
PYTHON = '/data/user/mask3dimagewam/.target3d_venv/bin/python'
STEPS = 34720


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def sha256(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def config_diff(a, b, prefix=''):
    differences = []
    for key in sorted(set(a) | set(b)):
        name = f'{prefix}.{key}' if prefix else key
        av, bv = a.get(key), b.get(key)
        if isinstance(av, dict) and isinstance(bv, dict):
            differences.extend(config_diff(av, bv, name))
        elif av != bv or (key in a) != (key in b):
            differences.append(dict(key=name, parent=av, child=bv))
    return differences


def training_config(method, parent):
    c = copy.deepcopy(parent)
    c.update(seed=43, output_dir=str(RUN_PARENT/RUN_NAMES[method]))
    c['wandb']['name'] = RUN_NAMES[method]
    assert {d['key'] for d in config_diff(parent, c)} == {'seed', 'output_dir', 'wandb.name'}
    assert parent['seed'] == 42 and c['resume'] is None
    assert (c['batch_size'], c['gradient_accumulation_steps'], c['num_epochs']) == (10, 1, 10)
    assert c['max_steps'] is None and c['learning_rate'] == 1e-4
    assert c['mixed_precision'] == 'bf16' and c['model']['qwen_context_len'] == 512
    assert c['data']['train']['qwen_context_len'] == 512
    assert not c['model'].get('mask_enabled', False)
    assert c['model']['loss'] == {'lambda_video': .5, 'lambda_action': 1.0}
    g = c['model'].get('geometric_effect', {})
    if method == '2d3d':
        assert g['enabled'] and g['teacher']['enable_3d'] and g['loss_weight'] == .02
        assert g['alignment']['agreement_weight'] == .5
        assert g['alignment']['edit_weight'] == g['alignment']['action_weight'] == 1
        assert g['alignment']['shuffled_action_weight'] == 0
        assert 'gt_world_displacement_sidecar' not in g
    else:
        assert not g.get('enabled', False)
    return c


def evaluation_specs(method, templates):
    run = RUN_PARENT/RUN_NAMES[method]


    checkpoint_tag = '_'.join(run.relative_to(RUN_PARENT.parent).parts)
    specs = []

    for template in sorted(templates, key=lambda s: (s['benchmark'] != 'standard', s['evaluation_seed'])):
        s = copy.deepcopy(template)
        case = run/'evaluation'/f'seed{s["evaluation_seed"]}'/s['benchmark']
        result = case/'results'/checkpoint_tag/f'{s["benchmark"]}-eval-seed{s["evaluation_seed"]}-step34720'
        replacements = {
            'ckpt=': str(run/'checkpoints/weights/step_034720.pt'),
            'output_dir=': str(case),
            '++EVALUATION.output_dir=': json.dumps(str(result)),
            '++EVALUATION.dataset_stats_path=': json.dumps(str(run/'dataset_stats.json')),
        }
        overrides = [next((k+v for k, v in replacements.items() if arg.startswith(k)), arg)
                     for arg in s['overrides']]
        with hydra.initialize_config_dir(config_dir=str(REPO/'configs'), version_base='1.3'):
            resolved = OmegaConf.to_container(hydra.compose(config_name='sim_libero_omnigen2', overrides=overrides), resolve=True)
        assert resolved['model'] == template['resolved_config']['model']
        assert normalized_protocol(resolved) == normalized_protocol(template['resolved_config'])
        s.update(method=method, training_seed=43, training_run=str(run),
                 checkpoint=str(run/'checkpoints/weights/step_034720.pt'),
                 case_dir=str(case), result_dir=str(result), overrides=overrides, resolved_config=resolved,
                 reference_result=None, comparison_status='New independent training seed43; no old-seed42 outcome reuse')
        specs.append(s)
    assert len(specs) == 6 and sum(s['rollouts'] for s in specs) == 33090
    return specs


def package():
    """Freeze current implementation and actual parent resolved configs once."""
    BUNDLE.mkdir(parents=True, exist_ok=False)
    code = BUNDLE/'code'; code.mkdir()
    relatives = [Path('scripts/train.py'), Path('scripts/accelerate_configs/accelerate_zero1_ds.yaml'),
                 Path('scripts/ds_configs/ds_zero1_config.json')]
    relatives += [Path('scripts/analysis')/name for name in [
        Path(__file__).name, 'grounding_only_eval_seeds42_43_44_20260907.py',
        'target3d_eval_manifest.py', 'compare_target3d_paired_eval.py']]
    relatives += [p.relative_to(REPO) for base in ['src', 'configs']
                  for p in sorted((REPO/base).rglob('*'))
                  if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc']
    for relative in relatives:
        dest = code/relative; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO/relative, dest)


    trainer = code/'src/gae_wam/trainer.py'
    source = trainer.read_text()
    anchor = '                self._prune_old_state_checkpoints(keep_step_tag=step_tag)\n'
    assert source.count(anchor) == 1
    retention = '''                # Seed43 packet only: retain 5k milestones, final, and latest.
                for path in Path(self.weights_dir).iterdir():
                    match = re.fullmatch(r"step_(\\d{6})\\.pt", path.name)
                    if (match and path.stem != step_tag
                            and int(match.group(1)) % 5000 != 0
                            and int(match.group(1)) != 34720):
                        path.unlink()
                        logger.info("Pruned this seed43 run's intermediate weight: %s", path)
'''
    trainer.write_text(source.replace(anchor, anchor+retention))
    import difflib
    (BUNDLE/'training_code_retention.diff').write_text(''.join(difflib.unified_diff(
        source.splitlines(True), trainer.read_text().splitlines(True),
        fromfile='current/src/gae_wam/trainer.py', tofile='frozen/src/gae_wam/trainer.py')))
    templates = build_specs()
    plans = {}
    (BUNDLE/'parents').mkdir()
    for method, parent_run in PARENTS.items():
        parent = yaml.safe_load((parent_run/'config.yaml').read_text())
        c = training_config(method, parent)
        config_name = f'libero_{method}_e10_trainseed43_20260912'
        config = code/'configs/standalone'/f'{config_name}.yaml'
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(yaml.safe_dump(c, sort_keys=False))
        shutil.copyfile(parent_run/'config.yaml', BUNDLE/'parents'/f'{method}.yaml')
        shutil.copyfile(parent_run/'dataset_stats.json', BUNDLE/'parents'/f'{method}_dataset_stats.json')
        plans[method] = dict(method=method, parent_run=str(parent_run), config_name=config_name,
                             config=c, parent_child_diff=config_diff(parent, c),
                             evaluation=evaluation_specs(method, templates))
    write_json(BUNDLE/'plans.json', plans)
    with tarfile.open(BUNDLE/'training_source.tar', 'x') as archive:
        for path in sorted(code.rglob('*')):
            if path.is_file():
                archive.add(path, arcname=str(path.relative_to(code)), recursive=False)
    old_eval = REPO/'artifacts/launch_bundles/grounding_only_eval_seeds42_43_44_20260907_r1/source.tar'
    shutil.copyfile(old_eval, BUNDLE/'evaluation_source.tar')
    write_json(BUNDLE/'manifest.json', dict(
        training_source_sha256=sha256(BUNDLE/'training_source.tar'),
        evaluation_source_sha256=sha256(BUNDLE/'evaluation_source.tar'),
        plans_sha256=sha256(BUNDLE/'plans.json'),
        source_git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
        source_git_status=subprocess.check_output(['git', 'status', '--short', '--untracked-files=no'], cwd=REPO, text=True),
        provenance_note='Current implementation frozen for both arms; exact historical dirty source is unavailable.',
        optimization_changes='Only training seed42 -> 43; own checkpoint retention is 5k + final + latest.',
        training_started=False, rollouts_executed=0))
    print(f'PACKAGED {BUNDLE}', flush=True)


def preflight(method, require_training_space=True):
    manifest = json.loads((BUNDLE/'manifest.json').read_text())
    for name, key in [('training_source.tar', 'training_source_sha256'),
                      ('evaluation_source.tar', 'evaluation_source_sha256'), ('plans.json', 'plans_sha256')]:
        if sha256(BUNDLE/name) != manifest[key]:
            raise RuntimeError(f'Frozen packet changed: {name}')
    plan = json.loads((BUNDLE/'plans.json').read_text())[method]
    c = plan['config']
    config_path = BUNDLE/'code/configs/standalone'/f'{plan["config_name"]}.yaml'
    assert yaml.safe_load(config_path.read_text()) == c
    resources = [Path(c['model'][key]) for key in ['flux2_model_path', 'ae_model_path', 'action_dit_pretrained_path']]
    resources += [Path(c['model']['qwen3_model_spec'])/'config.json']
    episodes = frames = tasks = parquet_count = 0
    for root in map(Path, c['data']['train']['dataset_dirs']):
        info = json.loads((root/'meta/info.json').read_text())
        episodes += info['total_episodes']; frames += info['total_frames']; tasks += info['total_tasks']
        parquet_count += sum(1 for _ in (root/'data').rglob('*.parquet'))
    assert (tasks, episodes, frames, parquet_count) == (40, 1712, 277713, 1712)
    assert math.ceil(frames/(8*c['batch_size']))*c['num_epochs'] == STEPS
    cache = Path(c['data']['train']['qwen_text_cache_dir'])
    if not cache.is_dir() or not os.access(cache, os.R_OK | os.X_OK):
        raise PermissionError(cache)
    if method == '2d3d':
        resources += [Path(c['data']['train']['processor'][key])/'manifest.json'
                      for key in ['mask_sidecar_dir', 'geometry_sidecar_dir']]
    for path in resources:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
        with path.open('rb') as stream: stream.read(1)
    if not RUN_PARENT.is_dir() or not os.access(RUN_PARENT, os.W_OK | os.X_OK):
        raise PermissionError(f'Run parent must be writable by the submitting account: {RUN_PARENT}')
    if require_training_space and shutil.disk_usage(RUN_PARENT).free < 220*1024**3:
        raise RuntimeError('Need at least 220 GiB free per new training run; no automatic cleanup of other jobs.')
    print(f'PREFLIGHT PASS {method}: train seed43, from-init, Qwen512, 1712 demos, global batch80, '
          f'34720 steps; eval seeds42/43/44: Standard3000 + Plus30090. No GPU work.', flush=True)
    return plan


def check_final(plan):
    """Metadata-only final-checkpoint gate, also used for evaluation resume."""
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    run = Path(plan['config']['output_dir'])
    if yaml.safe_load((run/'config.yaml').read_text()) != plan['config']:
        raise RuntimeError('Training resolved config differs from this fixed seed43 run')
    receipt = json.loads((run/'training_complete.json').read_text())
    assert receipt['step'] == STEPS and receipt['training_seed'] == 43
    checkpoint = run/'checkpoints/weights/step_034720.pt'
    with FakeTensorMode():
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    assert int(payload['step']) == STEPS
    effect = payload.get('geometric_effect_config') or {}
    assert effect == plan['config']['model'].get('geometric_effect', {})
    assert 'mot' in payload and 'proprio_encoder' in payload
    assert payload['proprio_encoder']['weight'].shape[1] == 8

    def bounds(value):
        if isinstance(value, dict):
            return {k: (v if k.endswith(('_min', '_max')) or k in ('min', 'max') else bounds(v))
                    for k, v in value.items()
                    if k.endswith(('_min', '_max')) or k in ('min', 'max') or isinstance(v, dict)}
        return value
    stats = json.loads((run/'dataset_stats.json').read_text())
    parent_stats = json.loads((BUNDLE/'parents'/f'{plan["method"]}_dataset_stats.json').read_text())
    assert bounds(stats) == bounds(parent_stats), 'Normalization mismatch; do not evaluate'
    return checkpoint_fingerprint(checkpoint)['id']


def audit_case(spec, code, fingerprint):
    audit = inspect_libero_results(result_dir=Path(spec['result_dir']), task_file=code/spec['task_file'],
        num_trials=spec['trials_per_task'], trial_start=0, expected_task_count=spec['tasks'],
        expected_action_mode='baseline', expected_checkpoint_fingerprint=fingerprint)
    if not audit['complete']: raise RuntimeError(audit['errors'])
    rows = _load_results(Path(spec['result_dir']))
    for row in rows.values():
        assert row['evaluation_seed'] == spec['evaluation_seed']
        _read_success_vector(row, list(range(spec['trials_per_task'])))
    summary = json.loads((Path(spec['result_dir'])/'summary.json').read_text())
    assert summary['ckpt'] == spec['checkpoint']
    audit.update(method=spec['method'], benchmark=spec['benchmark'], training_seed=43,
                 evaluation_seed=spec['evaluation_seed'], successes=sum(r['successes'] for r in rows.values()))
    audit['success_rate'] = audit['successes']/spec['rollouts']
    return audit


def evaluate(plan, resume=False):
    fingerprint = check_final(plan)
    completed = []
    for spec in plan['evaluation']:
        case = Path(spec['case_dir']); code = case/'code'
        receipt = dict(spec=spec, checkpoint_fingerprint=fingerprint,
                       evaluation_source_sha256=sha256(BUNDLE/'evaluation_source.tar'))
        if case.exists():
            if not resume: raise FileExistsError(f'Use explicit eval-resume after old job exits: {case}')
            if json.loads((case/'launch_manifest.json').read_text()) != receipt:
                raise RuntimeError('Mixed checkpoint/config/source resume refused')
            if (case/'completion_audit.json').is_file():
                completed.append(audit_case(spec, code, fingerprint))
                continue
        else:
            code.mkdir(parents=True, exist_ok=False)
            subprocess.run(['tar', '--keep-old-files', '-xf', str(BUNDLE/'evaluation_source.tar'), '-C', str(code)], check=True)
            write_json(case/'launch_manifest.json', receipt)
        with (case/'execution.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            cache = Path(tempfile.mkdtemp(prefix=f'libero-train43-{plan["method"]}-'))
            for name in ['numba', 'matplotlib', 'xdg', 'tmux']: (cache/name).mkdir()
            env = runtime_environment(spec, code, cache)
            if Path('/tmp/robosuite.log').exists() and not os.access('/tmp/robosuite.log', os.W_OK):
                raise PermissionError('/tmp/robosuite.log is not writable in this allocation')
            print(f'EVAL {spec["benchmark"]} eval-seed{spec["evaluation_seed"]}: {case}/launcher.log', flush=True)
            with (case/'launcher.log').open('a') as log:
                subprocess.run(command(spec, code, fingerprint), cwd=code, env=env,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            audit = audit_case(spec, code, fingerprint)
            write_json(case/'completion_audit.json', audit)
            completed.append(audit)
            print(f'DONE {spec["benchmark"]} seed{spec["evaluation_seed"]}: {audit["successes"]}/{spec["rollouts"]}', flush=True)
    output = Path(plan['config']['output_dir'])/'evaluation'
    write_json(output/'all_seeds_summary.json', completed)
    with (output/'all_seeds_summary.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['method', 'benchmark', 'training_seed', 'evaluation_seed',
            'successes', 'expected_episodes', 'success_rate', 'result_dir'], extrasaction='ignore')
        writer.writeheader(); writer.writerows(completed)


def execute(plan, mode):
    import torch
    if torch.cuda.device_count() != 8:
        raise RuntimeError('Allocate exactly eight GPUs to this script; no queue borrowing')
    run = Path(plan['config']['output_dir'])
    if mode == 'eval-resume':
        evaluate(plan, resume=True)
        return
    run.mkdir(exist_ok=False)
    (run/'code').mkdir(); (run/'logs').mkdir()
    subprocess.run(['tar', '--keep-old-files', '-xf', str(BUNDLE/'training_source.tar'), '-C', str(run/'code')], check=True)
    write_json(run/'launch_manifest.json', dict(plan=plan, bundle_manifest=json.loads((BUNDLE/'manifest.json').read_text()),
        runtime_versions={p: importlib.metadata.version(p) for p in ['torch', 'accelerate', 'deepspeed', 'mujoco', 'robosuite']}))
    env = dict(os.environ)
    flux = plan['config']['model']['flux2_src_path']
    env.update(PYTHONPATH=f'{run}/code:{run}/code/src:{flux}/src:{flux}',
        PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
        WANDB_DISABLED='true', IMAGEWAM_LEROBOT_VIDEO_BACKEND='pyav',
        IMAGEWAM_MEM_TRIM_EVERY='50', IMAGEWAM_MEM_TRIM_GC='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    cache = Path(tempfile.mkdtemp(prefix=f'libero-train43-{plan["method"]}-train-'))
    env.update(XDG_CACHE_HOME=str(cache/'xdg'), MPLCONFIGDIR=str(cache/'matplotlib'),
               TORCH_EXTENSIONS_DIR=str(cache/'torch_extensions'), TRITON_CACHE_DIR=str(cache/'triton'))
    cmd = [PYTHON, '-m', 'accelerate.commands.launch', '--config_file',
           'scripts/accelerate_configs/accelerate_zero1_ds.yaml', '--num_processes', '8',
           '--main_process_port', '29581' if plan['method'] == 'imagewam' else '29583',
           'scripts/train.py', '--config-path', str(run/'code/configs/standalone'),
           '--config-name', plan['config_name'], f'hydra.run.dir={run}/hydra']
    print(f'TRAIN {plan["method"]} train-seed43: {run}/logs/train.log', flush=True)
    with (run/'logs/train.log').open('x') as log:
        subprocess.run(cmd, cwd=run/'code', env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    state = json.loads((run/'checkpoints/state/step_034720/trainer_state.json').read_text())
    assert state['global_step'] == STEPS
    write_json(run/'training_complete.json', dict(step=STEPS, training_seed=43, training_exit_code=0))
    evaluate(plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=['imagewam', '2d3d'])
    parser.add_argument('mode', choices=['package', 'preflight', 'run', 'eval-resume'])
    args = parser.parse_args()
    if args.mode == 'package':
        package(); return
    plan = preflight(args.method, require_training_space=args.mode != 'eval-resume')
    if args.mode != 'preflight': execute(plan, args.mode)


if __name__ == '__main__':
    main()
