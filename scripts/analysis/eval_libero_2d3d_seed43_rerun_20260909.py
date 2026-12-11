"""Authorized Standard LIBERO 2D+3D seed43 repeat; preserve the original result."""
import argparse
import copy
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import tempfile

import hydra
from omegaconf import OmegaConf
import yaml

from scripts.analysis.grounding_only_eval_seeds42_43_44_20260907 import (
    REPO, SHARED_REPO, BUNDLE_REL, build_specs, command, runtime_environment,
    normalized_protocol,
)
from scripts.analysis.target3d_eval_manifest import checkpoint_fingerprint, inspect_libero_results
from scripts.analysis.compare_target3d_paired_eval import _load_results, _read_success_vector

RUN = Path('/data/user/gae_wam/ImageWAM/runs/libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1')
ORIGINAL = (SHARED_REPO/'evaluate_results/libero_fourway_eval_seed43_full40'/RUN.name/
            'libero-fourway-eval-seed43-full40-t0-24-r1-2d3d')
CASE = SHARED_REPO/'evaluate_results/libero_2d3d_seed43_rerun_20260909_r1'
RESULT = CASE/'results'/RUN.name/'libero-standard-eval-seed43-full40-t0-24-rerun-20260909-r1'


def prepare():
    spec = copy.deepcopy(next(s for s in build_specs()
                              if s['benchmark'] == 'standard' and s['evaluation_seed'] == 43))
    checkpoint = RUN/'checkpoints/weights/step_034720.pt'
    bundle = REPO/BUNDLE_REL/'source.tar'
    for path in [checkpoint, RUN/'dataset_stats.json', RUN/'config.yaml', bundle]:
        if not path.is_file() or not os.access(path, os.R_OK):
            raise FileNotFoundError(path)
    if CASE.exists():
        raise FileExistsError(f'Existing rerun directory; no implicit resume or overwrite: {CASE}')
    train = yaml.safe_load((RUN/'config.yaml').read_text())
    assert train['seed'] == 42 and train['model']['qwen_context_len'] == 512
    assert not train['model'].get('mask_enabled', False)
    parent = yaml.safe_load((ORIGINAL/'manager_config.yaml').read_text())
    parent_model = yaml.safe_load((ORIGINAL/'model_overrides.yaml').read_text())
    fingerprint = checkpoint_fingerprint(checkpoint)['id']
    assert parent['seed'] == 43 and parent['ckpt'] == str(checkpoint)
    assert fingerprint == parent['EVALUATION']['checkpoint_fingerprint']
    old_audit = inspect_libero_results(result_dir=ORIGINAL, task_file=REPO/spec['task_file'],
        num_trials=25, trial_start=0, expected_task_count=40, expected_action_mode='baseline',
        expected_checkpoint_fingerprint=fingerprint)
    assert old_audit['complete'], old_audit['errors']
    original_raw = _load_results(ORIGINAL)
    for row in original_raw.values():
        assert row['evaluation_seed'] == 43 and len(row['initial_state_fingerprints']) == 25
        _read_success_vector(row, list(range(25)))
    replacements = {
        'ckpt=': str(checkpoint), 'output_dir=': str(CASE),
        '++EVALUATION.output_dir=': json.dumps(str(RESULT)),
        '++EVALUATION.dataset_stats_path=': json.dumps(str(RUN/'dataset_stats.json')),
        '++EVALUATION.checkpoint_fingerprint=': json.dumps(fingerprint),
        'MULTIRUN.task_sample_ratio=': 'null',
    }
    overrides = [next((key+value for key, value in replacements.items() if arg.startswith(key)), arg)
                 for arg in spec['overrides']]
    with hydra.initialize_config_dir(config_dir=str(REPO/'configs'), version_base='1.3'):
        resolved = OmegaConf.to_container(hydra.compose(config_name='sim_libero_omnigen2',
                                                       overrides=overrides), resolve=True)
    old_protocol = OmegaConf.to_container(OmegaConf.create(dict(seed=43,
        eval_num_inference_steps=parent['eval_num_inference_steps'], EVALUATION=parent['EVALUATION'])), resolve=True)
    assert resolved['seed'] == 43 and resolved['model'] == parent_model
    assert normalized_protocol(resolved) == normalized_protocol(old_protocol)
    assert resolved['MULTIRUN'] == parent['MULTIRUN']
    assert resolved['EVALUATION']['dataset_stats_path'] == parent['EVALUATION']['dataset_stats_path']
    spec.update(method='2D+3D', checkpoint=str(checkpoint), training_run=str(RUN),
        case_dir=str(CASE), result_dir=str(RESULT), overrides=overrides, resolved_config=resolved,
        checkpoint_fingerprint=fingerprint, reference_result=str(ORIGINAL),
        original_successes=sum(r['successes'] for r in original_raw.values()),
        comparison_status='Authorized repeat; keep both results, never select the better one',
        evaluator_note='Uses the frozen bundle used for the completed 20260909 evaluations; '
                       'the original historical evaluator version is not fully certified.')
    return spec


def audit(spec, code):
    out = inspect_libero_results(result_dir=RESULT, task_file=code/spec['task_file'],
        num_trials=25, trial_start=0, expected_task_count=40, expected_action_mode='baseline',
        expected_checkpoint_fingerprint=spec['checkpoint_fingerprint'])
    if not out['complete']:
        raise RuntimeError(out['errors'])
    old, new = _load_results(ORIGINAL), _load_results(RESULT)
    assert set(old) == set(new)
    fields = ['evaluation_seed', 'trial_ids', 'task_description', 'initial_state_fingerprints',
              'action_horizon', 'replan_steps', 'action_mode', 'mask_provider', 'checkpoint_fingerprint']
    for key, row in new.items():
        _read_success_vector(row, list(range(25)))
        for field in fields:
            assert row[field] == old[key][field], (key, field)
    assert json.loads((RESULT/'summary.json').read_text())['ckpt'] == spec['checkpoint']
    out.update(method='2D+3D', training_seed=42, evaluation_seed=43,
        successes=sum(r['successes'] for r in new.values()), original_successes=spec['original_successes'],
        original_result=str(ORIGINAL), initial_state_and_protocol_match=True,
        result_policy=spec['comparison_status'])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['preflight', 'run'])
    args = parser.parse_args()
    spec = prepare()
    print(f'PREFLIGHT PASS 2D+3D repeat: train seed42, eval seed43, step34720, '
          f'40 x 25 = 1000. Original {spec["original_successes"]}/1000 preserved. Output={CASE}', flush=True)
    if args.mode == 'preflight':
        return
    import torch
    if torch.cuda.device_count() != 8:
        raise RuntimeError('Requires the allocated eight-GPU worker')
    if Path('/tmp/robosuite.log').exists() and not os.access('/tmp/robosuite.log', os.W_OK):
        raise PermissionError('/tmp/robosuite.log is not writable by this worker')
    CASE.mkdir(parents=True, exist_ok=False)
    code = CASE/'code'; code.mkdir()
    bundle = REPO/BUNDLE_REL/'source.tar'
    subprocess.run(['tar', '--keep-old-files', '-xf', str(bundle), '-C', str(code)], check=True)
    receipt = dict(spec=spec, source_bundle=str(bundle),
                   runtime_versions={p: importlib.metadata.version(p) for p in ['torch', 'mujoco', 'robosuite']})
    (CASE/'launch_manifest.json').write_text(json.dumps(receipt, indent=2)+'\n')
    cache = Path(tempfile.mkdtemp(prefix='libero-2d3d-seed43-rerun-'))
    for name in ['numba', 'matplotlib', 'xdg', 'tmux']:
        (cache/name).mkdir()
    env = runtime_environment(spec, code, cache)
    print(f'RUN Standard LIBERO 2D+3D seed43 repeat; log={CASE/"launcher.log"}', flush=True)
    with (CASE/'launcher.log').open('x') as log:
        subprocess.run(command(spec, code, spec['checkpoint_fingerprint']), cwd=code, env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    result = audit(spec, code)
    (CASE/'completion_audit.json').write_text(json.dumps(result, indent=2)+'\n')
    print(f'DONE 2D+3D seed43 repeat: {result["successes"]}/1000; original retained separately', flush=True)


if __name__ == '__main__':
    main()
