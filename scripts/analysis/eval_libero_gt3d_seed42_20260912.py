"""Fixed final GT3D r2 checkpoint: Standard1000 then Plus10030, eval seed42 only."""
import argparse
import copy
import fcntl
import hashlib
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
    REPO, SHARED_REPO, BUNDLE_REL, build_specs, command, normalized_protocol, runtime_environment,
)
from scripts.analysis.target3d_eval_manifest import checkpoint_fingerprint, inspect_libero_results
from scripts.analysis.compare_target3d_paired_eval import _load_results, _read_success_vector

RUN = Path('/data/user/gae_wam/ImageWAM/runs/libero-geoeffect-gt-displacement-e10-lw0p02-seed42-r2')
CHECKPOINT = RUN/'checkpoints/weights/step_034720.pt'
OUTPUT = SHARED_REPO/'evaluate_results/libero_gt3d_eval_seed42_20260912_r1'
BUNDLE = REPO/BUNDLE_REL/'source.tar'


def norm_bounds(value):
    return {k: (v if k.endswith(('_min', '_max')) else norm_bounds(v))
            for k, v in value.items() if k.endswith(('_min', '_max')) or isinstance(v, dict)}


def final_checkpoint():
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    c = yaml.safe_load((RUN/'config.yaml').read_text())
    frozen = yaml.safe_load((RUN/'code/configs/standalone/libero_geoeffect_gt_displacement_e10_seed42.yaml').read_text())
    assert c == frozen, 'Actual training config differs from the frozen GT r2 recipe'
    assert c['seed'] == 42 and c['resume'] is None and c['num_epochs'] == 10
    assert c['model']['qwen_context_len'] == 512 and not c['model']['mask_enabled']
    g = c['model']['geometric_effect']
    assert g['enabled'] and g['teacher']['enable_3d'] and g['alignment']['agreement_weight'] == .5
    assert g['gt_world_displacement_sidecar'].endswith('libero_gt_displacement_full_20260911_r3')
    state = json.loads((RUN/'checkpoints/state/step_034720/trainer_state.json').read_text())
    assert (state['global_step'], state['scheduler_horizon'], state['seed']) == (34720, 34720, 42)
    assert (state['world_size'], state['batch_size_per_rank'], state['train_dataset_size']) == (8, 10, 277713)
    with (RUN/'logs/train.log').open('rb') as stream:
        stream.seek(max(0, (RUN/'logs/train.log').stat().st_size-16000))
        tail = stream.read().decode(errors='replace')
    assert f'GT control complete: {CHECKPOINT}' in tail, 'Training completion marker absent'
    with FakeTensorMode():
        payload = torch.load(CHECKPOINT, map_location='cpu', weights_only=False, mmap=True)
    assert int(payload['step']) == 34720
    assert payload['geometric_effect_config'] == g
    assert 'mot' in payload and 'geometric_effect_module' in payload
    assert payload['proprio_encoder']['weight'].shape[1] == 8
    mother = Path('/data/user/gae_wam/ImageWAM/runs/libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1')
    assert norm_bounds(json.loads((RUN/'dataset_stats.json').read_text())) == norm_bounds(json.loads((mother/'dataset_stats.json').read_text()))
    return checkpoint_fingerprint(CHECKPOINT)['id']


def prepare():
    fingerprint = final_checkpoint()
    source_digest = hashlib.sha256(BUNDLE.read_bytes()).hexdigest()
    specs = []
    for template in build_specs():
        if template['evaluation_seed'] != 42:
            continue
        s = copy.deepcopy(template)
        case = OUTPUT/s['benchmark']
        result = case/'results'/RUN.name/f'gt3d-{s["benchmark"]}-eval-seed42-step34720-r1'
        replacements = {
            'ckpt=': str(CHECKPOINT), 'output_dir=': str(case),
            '++EVALUATION.output_dir=': json.dumps(str(result)),
            '++EVALUATION.dataset_stats_path=': json.dumps(str(RUN/'dataset_stats.json')),
            '++EVALUATION.checkpoint_fingerprint=': json.dumps(fingerprint),
        }
        overrides = [next((key+value for key, value in replacements.items() if arg.startswith(key)), arg)
                     for arg in s['overrides']]
        with hydra.initialize_config_dir(config_dir=str(REPO/'configs'), version_base='1.3'):
            c = OmegaConf.to_container(hydra.compose(config_name='sim_libero_omnigen2', overrides=overrides), resolve=True)
        assert c['model'] == template['resolved_config']['model']
        assert normalized_protocol(c) == normalized_protocol(template['resolved_config'])
        assert not c['model'].get('geometric_effect', {}).get('enabled', False)
        assert not c['model'].get('mask_enabled', False)
        assert 'gt_world_displacement_sidecar' not in json.dumps(c['model'])
        s.update(method='GT3D displacement', training_run=str(RUN), training_seed=42,
            checkpoint=str(CHECKPOINT), checkpoint_fingerprint=fingerprint, case_dir=str(case),
            result_dir=str(result), overrides=overrides, resolved_config=c,
            source_bundle=str(BUNDLE), source_sha256=source_digest,
            comparison_status='GT-trained policy; original action-only inference, no GT input at deployment')
        specs.append(s)
    assert [(s['benchmark'], s['evaluation_seed']) for s in specs] == [('standard', 42), ('plus', 42)]
    assert sum(s['rollouts'] for s in specs) == 11030
    return specs


def audit(spec, code):
    result_dir = Path(spec['result_dir'])
    out = inspect_libero_results(result_dir=result_dir, task_file=code/spec['task_file'],
        num_trials=spec['trials_per_task'], trial_start=0, expected_task_count=spec['tasks'],
        expected_action_mode='baseline', expected_checkpoint_fingerprint=spec['checkpoint_fingerprint'])
    if not out['complete']: raise RuntimeError(out['errors'])
    rows = _load_results(result_dir)
    for row in rows.values():
        assert row['evaluation_seed'] == 42
        _read_success_vector(row, list(range(spec['trials_per_task'])))
    assert json.loads((result_dir/'summary.json').read_text())['ckpt'] == str(CHECKPOINT)
    out.update(method=spec['method'], benchmark=spec['benchmark'], evaluation_seed=42,
               training_seed=42, successes=sum(r['successes'] for r in rows.values()))
    out['success_rate'] = out['successes']/spec['rollouts']
    return out


def run(specs, resume=False):
    import torch
    if torch.cuda.device_count() != 8:
        raise RuntimeError('Use the allocated eight-GPU worker; do not borrow other jobs')
    for spec in specs:
        if not resume and Path(spec['case_dir']).exists():
            raise FileExistsError(f'Existing case; no implicit rerun/overwrite: {spec["case_dir"]}')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT/'execution.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        completed = []
        for spec in specs:
            case = Path(spec['case_dir']); code = case/'code'
            receipt = dict(spec=spec)
            if case.exists():
                if json.loads((case/'launch_manifest.json').read_text())['spec'] != spec:
                    raise RuntimeError('Checkpoint/config/source mismatch; resume refused')
                if (case/'completion_audit.json').is_file():
                    completed.append(audit(spec, code))
                    continue
            else:
                code.mkdir(parents=True, exist_ok=False)
                subprocess.run(['tar', '--keep-old-files', '-xf', str(BUNDLE), '-C', str(code)], check=True)
                receipt['runtime_versions'] = {p: importlib.metadata.version(p) for p in ['torch', 'mujoco', 'robosuite']}
                (case/'launch_manifest.json').write_text(json.dumps(receipt, indent=2)+'\n')
            cache = Path(tempfile.mkdtemp(prefix=f'libero-gt3d-seed42-{spec["benchmark"]}-'))
            for name in ['numba', 'matplotlib', 'xdg', 'tmux']: (cache/name).mkdir()
            env = runtime_environment(spec, code, cache)
            if Path('/tmp/robosuite.log').exists() and not os.access('/tmp/robosuite.log', os.W_OK):
                raise PermissionError('/tmp/robosuite.log is not writable in this allocation')
            print(f'RUN GT3D {spec["benchmark"]} eval seed42: {spec["rollouts"]} rollouts; log={case}/launcher.log', flush=True)
            with (case/'launcher.log').open('a') as log:
                subprocess.run(command(spec, code, spec['checkpoint_fingerprint']), cwd=code, env=env,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            result = audit(spec, code)
            (case/'completion_audit.json').write_text(json.dumps(result, indent=2)+'\n')
            completed.append(result)
            print(f'DONE GT3D {spec["benchmark"]}: {result["successes"]}/{spec["rollouts"]}', flush=True)
        (OUTPUT/'summary_seed42_both.json').write_text(json.dumps(completed, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['preflight', 'run', 'resume'])
    args = parser.parse_args()
    specs = prepare()
    print(json.dumps(dict(preflight='PASS', checkpoint=str(CHECKPOINT), training_seed=42,
        evaluation_seeds=[42], standard_rollouts=1000, plus_rollouts=10030,
        checkpoint_fingerprint=specs[0]['checkpoint_fingerprint'], output=str(OUTPUT)), indent=2), flush=True)
    if args.mode != 'preflight': run(specs, resume=args.mode == 'resume')


if __name__ == '__main__':
    main()
