"""Fixed Mask-ImageWAM step34720: Standard1000 then Plus10030, seeds42/43/44."""
import argparse
import ast
import copy
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import hydra
from omegaconf import OmegaConf
import yaml

from scripts.analysis.grounding_only_eval_seeds42_43_44_20260907 import (
    REPO, SHARED_REPO, BUNDLE_REL, PYTHON, build_specs, command,
    normalized_protocol, runtime_environment,
)
from scripts.analysis.target3d_eval_manifest import checkpoint_fingerprint, inspect_libero_results
from scripts.analysis.compare_target3d_paired_eval import _load_results, _read_success_vector

RUN = Path('/data/user/gae_wam/ImageWAM/runs/libero-mask-imagewam-paper-matched-e10-seed42-20260913-r1')
CHECKPOINT = RUN/'checkpoints/weights/step_034720.pt'
BUNDLE = SHARED_REPO/'artifacts/launch_bundles/libero_mask_imagewam_eval_20260915_r1'
OUTPUT = SHARED_REPO/'evaluate_results/libero_mask_imagewam_eval_20260915_r1'
ROBOSUITE = Path('/data/user/mask3dimagewam/.target3d_venv/lib/python3.11/site-packages/robosuite')


def norm_bounds(value):
    return {k: (v if k.endswith(('_min', '_max')) else norm_bounds(v))
            for k, v in value.items() if k.endswith(('_min', '_max')) or isinstance(v, dict)}


def final_checkpoint():
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    c = yaml.safe_load((RUN/'config.yaml').read_text())
    state = json.loads((RUN/'checkpoints/state/step_034720/trainer_state.json').read_text())
    complete = json.loads((RUN/'training_complete.json').read_text())
    assert (complete['step'], complete['training_seed']) == (34720, 42)
    assert (state['global_step'], state['scheduler_horizon'], state['seed']) == (34720, 34720, 42)
    assert (state['world_size'], state['batch_size_per_rank'], state['train_dataset_size']) == (8, 10, 277713)
    assert c['seed'] == 42 and c['resume'] is None and c['num_epochs'] == 10
    assert c['model']['qwen_context_len'] == 512 and c['model']['mask_enabled']
    assert c['model']['mask_dropout_prob'] == .5 and c['model']['loss']['lambda_mask'] == .5
    assert not c['model'].get('geometric_effect', {}).get('enabled', False)
    with FakeTensorMode():
        p = torch.load(CHECKPOINT, map_location='cpu', weights_only=False, mmap=True)
    assert p['step'] == 34720 and p['torch_dtype'] == 'torch.bfloat16'
    assert p['mask_config'] == dict(enabled=True, dropout_prob=.5, loss_lambda_mask=.5)
    assert not p['geometric_effect_config']
    assert tuple(p['mot']['mixtures.video.transformer.img_in.weight'].shape) == (3072, 256)
    assert tuple(p['mot']['mixtures.video.transformer.final_layer.linear.weight'].shape) == (256, 3072)
    assert p['proprio_encoder']['weight'].shape[1] == 8
    mother = RUN.parent/'libero-imagewam-paper-repro-e10-seed42-r1'
    assert norm_bounds(json.loads((RUN/'dataset_stats.json').read_text())) == norm_bounds(json.loads((mother/'dataset_stats.json').read_text()))
    return checkpoint_fingerprint(CHECKPOINT)['id']


def replace_overrides(overrides, replacements):
    result = [next((k+v for k, v in replacements.items() if a.startswith(k)), a) for a in overrides]
    result += [k+v for k, v in replacements.items() if not any(a.startswith(k) for a in overrides)]
    return result


def make_spec(template, fingerprint):
    s = copy.deepcopy(template)
    seed = s['evaluation_seed']; gpus = 1 if seed == 42 else 8
    case = OUTPUT/f'seed{seed}'/s['benchmark']
    result = case/'results'/RUN.name/f'mask-imagewam-{s["benchmark"]}-seed{seed}-step34720-r1'
    changes = {
        'ckpt=': str(CHECKPOINT), 'output_dir=': str(case),
        '++EVALUATION.output_dir=': json.dumps(str(result)),
        '++EVALUATION.dataset_stats_path=': json.dumps(str(RUN/'dataset_stats.json')),
        '++EVALUATION.checkpoint_fingerprint=': json.dumps(fingerprint),
        '++model.mask_enabled=': 'true', '++model.mask_dropout_prob=': '0.5',
        '++model.loss.lambda_mask=': '0.5', 'MULTIRUN.num_gpus=': str(gpus),
    }
    overrides = replace_overrides(s['overrides'], changes)
    with hydra.initialize_config_dir(config_dir=str(REPO/'configs'), version_base='1.3'):
        c = OmegaConf.to_container(hydra.compose(config_name='sim_libero_omnigen2', overrides=overrides), resolve=True)
    expected = copy.deepcopy(template['resolved_config']['model'])
    expected.update(mask_enabled=True, mask_dropout_prob=.5)
    expected.setdefault('loss', {})['lambda_mask'] = .5
    assert c['model'] == expected, 'Unexpected inference model config change'
    assert normalized_protocol(c) == normalized_protocol(template['resolved_config']), 'Evaluation protocol drift'
    assert c['EVALUATION']['mask_provider'] == 'none'
    assert c['EVALUATION']['action_mode'] == 'baseline'
    assert c['model']['qwen_context_len'] == 512
    s.update(method='Mask-ImageWAM', training_run=str(RUN), checkpoint=str(CHECKPOINT),
             checkpoint_fingerprint=fingerprint, case_dir=str(case), result_dir=str(result),
             num_gpus=gpus, overrides=overrides, resolved_config=c,
             comparison_status='Formal mask-trained policy; action-only; no oracle mask. Training seed42, evaluation seed independent.')
    return s


def macro_values(path):
    return {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}


def source_checksums(code):

    paths = list((code/'src').rglob('*.py')) + list((code/'experiments/libero').rglob('*.py'))
    paths += list((code/'experiments/libero').rglob('*.sh')) + [code/'vendor/robosuite/macros.py']
    return {str(p.relative_to(code)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def prepare():
    if BUNDLE.exists(): raise FileExistsError(f'Immutable bundle already exists: {BUNDLE}')
    fingerprint = final_checkpoint()
    specs = [make_spec(t, fingerprint) for t in build_specs()]
    assert len(specs) == 6 and sum(s['rollouts'] for s in specs) == 33090
    code = BUNDLE/'code'; code.mkdir(parents=True)
    subprocess.run(['tar', '--no-same-owner', '--keep-old-files', '--exclude=src', '-xf',
                    str(REPO/BUNDLE_REL/'source.tar'), '-C', str(code)], check=True)
    shutil.copytree(RUN/'code/src', code/'src', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    vendor = code/'vendor/robosuite'; vendor.mkdir(parents=True)
    for p in ROBOSUITE.iterdir():
        if p.name not in {'macros.py', '__pycache__'}: (vendor/p.name).symlink_to(p)
    shutil.copyfile(REPO/'scripts/analysis/mask_imagewam_eval_robosuite_macros.py', vendor/'macros.py')
    expected = macro_values(ROBOSUITE/'macros.py'); expected['FILE_LOGGING_LEVEL'] = None
    assert macro_values(vendor/'macros.py') == expected, 'Only global debug-file logging may change'
    for name in ['eval_libero_mask_imagewam_20260915.py', 'target3d_eval_manifest.py',
                 'grounding_only_eval_seeds42_43_44_20260907.py', 'compare_target3d_paired_eval.py']:
        shutil.copyfile(REPO/'scripts/analysis'/name, code/'scripts/analysis'/name)
    plan = dict(checkpoint_fingerprint=fingerprint, specs=specs, code=str(code),
                model_source=str(RUN/'code/src'), evaluator_source=str(REPO/BUNDLE_REL/'source.tar'),
                source_checksums=source_checksums(code),
                logging_exception='Private robosuite overlay disables /tmp/robosuite.log only; console warnings retained.',
                mask_inference='mask_enabled=true; input_mask=None -> VAE-encoded -1 RGB sentinel. No oracle mask, teacher, or future-image sampling.')
    (BUNDLE/'plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    for s in specs:
        (BUNDLE/f'{s["benchmark"]}_seed{s["evaluation_seed"]}.yaml').write_text(yaml.safe_dump(s['resolved_config'], sort_keys=False))
    OUTPUT.mkdir(parents=True, exist_ok=False)
    OUTPUT.chmod(0o1777)
    for p in [BUNDLE, *BUNDLE.rglob('*')]:
        if not p.is_symlink(): p.chmod(0o755 if p.is_dir() or p.suffix == '.sh' else 0o644)
    return plan


def preflight(seed):
    plan = json.loads((BUNDLE/'plan.json').read_text())
    assert final_checkpoint() == plan['checkpoint_fingerprint'], 'Checkpoint changed; refuse mixed results'
    code = Path(plan['code'])
    assert source_checksums(code) == plan['source_checksums'], 'Frozen evaluation/model source changed'
    specs = [s for s in plan['specs'] if s['evaluation_seed'] == seed]
    assert [s['benchmark'] for s in specs] == ['standard', 'plus']
    assert [s['rollouts'] for s in specs] == [1000, 10030]
    assert os.access(OUTPUT, os.W_OK | os.X_OK), f'Output parent not writable: {OUTPUT}'
    for s in specs:
        assert os.access(code/s['task_file'], os.R_OK)
        assert os.access(RUN/'dataset_stats.json', os.R_OK)
        assert s['resolved_config']['EVALUATION']['mask_provider'] == 'none'
    return plan, specs


def environment(spec, code, cache):
    env = runtime_environment(spec, code, cache)
    env['PYTHONPATH'] = str(code/'vendor')+':'+env['PYTHONPATH']
    env['WORKER_PYTHONPATH'] = env['PYTHONPATH']
    env['OPENBLAS_NUM_THREADS'] = '1'
    return env


def audit(spec, code):
    result_dir = Path(spec['result_dir'])
    result = inspect_libero_results(result_dir=result_dir, task_file=code/spec['task_file'],
        num_trials=spec['trials_per_task'], trial_start=0, expected_task_count=spec['tasks'],
        expected_action_mode='baseline', expected_checkpoint_fingerprint=spec['checkpoint_fingerprint'])
    if not result['complete']: raise RuntimeError(result['errors'])
    rows = _load_results(result_dir)
    for row in rows.values():
        assert row['evaluation_seed'] == spec['evaluation_seed'] and row['mask_provider'] == 'none'
        _read_success_vector(row, list(range(spec['trials_per_task'])))
    assert json.loads((result_dir/'summary.json').read_text())['ckpt'] == str(CHECKPOINT)
    result.update(method='Mask-ImageWAM', benchmark=spec['benchmark'], training_seed=42,
                  evaluation_seed=spec['evaluation_seed'], successes=sum(r['successes'] for r in rows.values()))
    result['success_rate'] = result['successes']/spec['rollouts']
    return result


def run(plan, specs, resume=False):
    import torch
    gpus = specs[0]['num_gpus']; seed = specs[0]['evaluation_seed']; code = Path(plan['code'])
    if torch.cuda.device_count() != gpus:
        raise RuntimeError(f'Eval seed{seed} requires exactly {gpus} allocated visible GPUs')
    root = OUTPUT/f'seed{seed}'
    if not resume: root.mkdir(exist_ok=False)
    elif not root.is_dir(): raise FileNotFoundError('No owned seed directory to resume')
    with (root/'execution.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        completed = []
        for spec in specs:
            case = Path(spec['case_dir'])
            if case.exists():
                if not resume: raise FileExistsError(case)
                if json.loads((case/'launch_manifest.json').read_text())['spec'] != spec:
                    raise RuntimeError('Checkpoint/config mismatch; resume refused')
                if (case/'completion_audit.json').exists():
                    completed.append(audit(spec, code)); continue
            else:
                case.mkdir()
                (case/'launch_manifest.json').write_text(json.dumps(dict(spec=spec, source_bundle=str(BUNDLE),
                    runtime_versions={p: importlib.metadata.version(p) for p in ['torch', 'mujoco', 'robosuite']}), indent=2)+'\n')
            cache = Path(tempfile.mkdtemp(prefix=f'mask-imagewam-seed{seed}-{spec["benchmark"]}-'))
            for name in ['numba', 'matplotlib', 'xdg', 'tmux']: (cache/name).mkdir()
            env = environment(spec, code, cache)
            with (case/'runtime_environments.jsonl').open('a') as f:
                f.write(json.dumps(dict(cache=str(cache), cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                                       hostname=os.uname().nodename, pid=os.getpid()))+'\n')
            print(f'RUN Mask-ImageWAM {spec["benchmark"]} eval seed{seed}: {spec["rollouts"]} rollouts, {gpus} GPUs; {case}/launcher.log', flush=True)

            with (case/'launcher.log').open('a') as log:
                subprocess.run(command(spec, code, spec['checkpoint_fingerprint']), cwd=code, env=env,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            result = audit(spec, code)
            (case/'completion_audit.json').write_text(json.dumps(result, indent=2)+'\n')
            completed.append(result)
            print(f'DONE {spec["benchmark"]}: {result["successes"]}/{spec["rollouts"]}', flush=True)
        (root/'summary_both.json').write_text(json.dumps(completed, indent=2)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'preflight', 'run', 'resume'])
    p.add_argument('--seed', type=int, choices=[42, 43, 44], default=42)
    a = p.parse_args()
    if a.mode == 'prepare': prepare()
    plan, specs = preflight(a.seed)
    print(json.dumps(dict(preflight='PASS', training_seed=42, evaluation_seed=a.seed,
        checkpoint=str(CHECKPOINT), checkpoint_step=34720, num_gpus=specs[0]['num_gpus'],
        standard_rollouts=1000, plus_rollouts=10030, action_only=True, oracle_mask=False,
        output=str(OUTPUT/f'seed{a.seed}')), indent=2), flush=True)
    if a.mode in {'run', 'resume'}: run(plan, specs, resume=a.mode == 'resume')


if __name__ == '__main__': main()
