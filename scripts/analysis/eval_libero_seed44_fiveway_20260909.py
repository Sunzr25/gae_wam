"""Fill five missing Standard LIBERO seed44 arms on the retained eight-GPU worker."""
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

OUTPUT = SHARED_REPO/'evaluate_results/libero_fourway_eval_seed44_full40'
SPECS = [
    ('imagewam', 'libero-imagewam-paper-repro-e10-seed42-r1'),
    ('2d3d', 'libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1'),
    ('directalign', 'libero-geoeffect-direct-paper-matched-e10-lw0p02-seed42-r1'),
    ('only2d', 'libero-geoeffect-2d-paper-matched-e10-lw0p02-seed42-r2'),
    ('full-state-align', 'libero-full-state-align-paper-matched-e10-lw0p02-seed42-r1'),
]


def prepare():
    template = next(s for s in build_specs() if s['benchmark'] == 'standard' and s['evaluation_seed'] == 44)
    cases = []
    historical = json.loads((REPO/'artifacts/reports/libero_three_seeds_20260909/source_manifest.json').read_text())['results']
    for label, run_id in SPECS:
        run = Path('/data/user/gae_wam/ImageWAM/runs')/run_id
        ckpt = run/'checkpoints/weights/step_034720.pt'
        for p in [ckpt, run/'dataset_stats.json', run/'config.yaml']:
            if not p.is_file() or not os.access(p, os.R_OK):
                raise FileNotFoundError(p)
        train = yaml.safe_load((run/'config.yaml').read_text())
        assert train['seed'] == 42 and train['model']['qwen_context_len'] == 512
        fingerprint = checkpoint_fingerprint(ckpt)['id']
        historic = [r for r in historical if r['training_run'] == str(run)]
        assert historic and {r['recorded_checkpoint_fingerprint'] for r in historic} == {fingerprint}
        spec = copy.deepcopy(template)
        case = OUTPUT/'_execution_20260909'/label
        result = OUTPUT/run_id/f'libero-fourway-eval-seed44-full40-t0-24-r1-{label}'
        replacements = {
            'ckpt=': f'ckpt={ckpt}', 'output_dir=': f'output_dir={case}',
            '++EVALUATION.output_dir=': f'++EVALUATION.output_dir={json.dumps(str(result))}',
            '++EVALUATION.dataset_stats_path=': f'++EVALUATION.dataset_stats_path={json.dumps(str(run/"dataset_stats.json"))}',
        }
        overrides = [next((v for k, v in replacements.items() if a.startswith(k)), a) for a in spec['overrides']]
        with hydra.initialize_config_dir(config_dir=str(REPO/'configs'), version_base='1.3'):
            resolved = OmegaConf.to_container(hydra.compose(config_name='sim_libero_omnigen2', overrides=overrides), resolve=True)
        assert resolved['model'] == template['resolved_config']['model']
        assert normalized_protocol(resolved) == normalized_protocol(template['resolved_config'])
        spec.update(method=label, checkpoint=str(ckpt), training_run=str(run), case_dir=str(case),
                    result_dir=str(result), overrides=overrides, resolved_config=resolved,
                    checkpoint_fingerprint=fingerprint, comparison_status='New Standard seed44 evaluation; not a LIBERO-Plus rollout')
        cases.append(spec)
    return cases


def audit(spec, code):
    p = Path(spec['result_dir'])
    out = inspect_libero_results(result_dir=p, task_file=code/spec['task_file'], num_trials=25,
        trial_start=0, expected_task_count=40, expected_action_mode='baseline',
        expected_checkpoint_fingerprint=spec['checkpoint_fingerprint'])
    if not out['complete']:
        raise RuntimeError(out['errors'])
    raw = _load_results(p)
    for row in raw.values():
        assert row['evaluation_seed'] == 44
        _read_success_vector(row, list(range(25)))
    summary = json.loads((p/'summary.json').read_text())
    assert summary['ckpt'] == spec['checkpoint']
    out.update(method=spec['method'], evaluation_seed=44, training_seed=42,
               successes=sum(r['successes'] for r in raw.values()), rollouts=1000)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['preflight', 'run'])
    args = p.parse_args()
    cases = prepare()
    bundle = REPO/BUNDLE_REL/'source.tar'
    assert bundle.is_file()
    for spec in cases:
        case = Path(spec['case_dir'])
        if case.exists() or Path(spec['result_dir']).exists():
            raise FileExistsError(f'Existing case/result; do not overwrite or retry implicitly: {case}')
        print(f'PREFLIGHT PASS {spec["method"]}: eval seed44, step34720, Qwen512, 40 x 25 = 1000 rollouts', flush=True)
    if args.mode == 'preflight':
        return
    import torch
    if torch.cuda.device_count() != 8:
        raise RuntimeError('Requires the allocated eight-GPU worker')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    completed = []
    for spec in cases:
        case = Path(spec['case_dir'])
        case.mkdir(parents=True, exist_ok=False)
        code = case/'code'; code.mkdir()
        subprocess.run(['tar', '--keep-old-files', '-xf', str(bundle), '-C', str(code)], check=True)
        receipt = dict(spec=spec, source_bundle=str(bundle),
                       runtime_versions={p: importlib.metadata.version(p) for p in ['torch', 'mujoco', 'robosuite']})
        (case/'launch_manifest.json').write_text(json.dumps(receipt, indent=2)+'\n')
        cache = Path(tempfile.mkdtemp(prefix=f'libero-seed44-{spec["method"]}-'))
        for name in ['numba', 'matplotlib', 'xdg', 'tmux']:
            (cache/name).mkdir()
        env = runtime_environment(spec, code, cache)
        if Path('/tmp/robosuite.log').exists() and not os.access('/tmp/robosuite.log', os.W_OK):
            raise PermissionError('/tmp/robosuite.log is not writable by this worker')
        cmd = command(spec, code, spec['checkpoint_fingerprint'])
        print(f'RUN {spec["method"]} Standard LIBERO seed44; log={case/"launcher.log"}', flush=True)
        with (case/'launcher.log').open('x') as log:
            subprocess.run(cmd, cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = audit(spec, code)
        (case/'completion_audit.json').write_text(json.dumps(result, indent=2)+'\n')
        completed.append(result)
        print(f'DONE {spec["method"]}: {result["successes"]}/1000', flush=True)
    (OUTPUT/'_execution_20260909/completed_fiveway.json').write_text(json.dumps(completed, indent=2)+'\n')


if __name__ == '__main__':
    main()
