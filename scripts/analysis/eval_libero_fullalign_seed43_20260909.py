"""Additional authorized Standard LIBERO FullAlign seed43; no other evaluations."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import tempfile

import hydra
from omegaconf import OmegaConf

from scripts.analysis.grounding_only_eval_seeds42_43_44_20260907 import (
    REPO, SHARED_REPO, BUNDLE_REL, build_specs, command, runtime_environment, normalized_protocol,
)
from scripts.analysis.target3d_eval_manifest import checkpoint_fingerprint, inspect_libero_results
from scripts.analysis.compare_target3d_paired_eval import _load_results, _read_success_vector


def prepare():
    spec = copy.deepcopy(next(s for s in build_specs() if s['benchmark'] == 'standard' and s['evaluation_seed'] == 43))
    run = Path('/data/user/gae_wam/ImageWAM/runs/libero-full-state-align-paper-matched-e10-lw0p02-seed42-r1')
    ckpt = run/'checkpoints/weights/step_034720.pt'
    root = SHARED_REPO/'evaluate_results/libero_fourway_eval_seed43_full40'
    case = root/'_fullalign_execution_20260909'
    result = root/run.name/'libero-fourway-eval-seed43-full40-t0-24-r1-full-state-align'
    fingerprint = checkpoint_fingerprint(ckpt)['id']
    history = json.loads((REPO/'artifacts/reports/libero_three_seeds_20260909/source_manifest.json').read_text())['results']
    previous = [r for r in history if r['training_run'] == str(run)]
    assert previous and {r['recorded_checkpoint_fingerprint'] for r in previous} == {fingerprint}
    overrides = []
    for a in spec['overrides']:
        for prefix, value in [('ckpt=', str(ckpt)), ('output_dir=', str(case)),
                              ('++EVALUATION.output_dir=', json.dumps(str(result))),
                              ('++EVALUATION.dataset_stats_path=', json.dumps(str(run/'dataset_stats.json')))]:
            if a.startswith(prefix):
                a = prefix+value
                break
        overrides.append(a)
    with hydra.initialize_config_dir(config_dir=str(REPO/'configs'), version_base='1.3'):
        resolved = OmegaConf.to_container(hydra.compose(config_name='sim_libero_omnigen2', overrides=overrides), resolve=True)
    assert resolved['seed'] == 43 and resolved['model'] == spec['resolved_config']['model']
    assert normalized_protocol(resolved) == normalized_protocol(spec['resolved_config'])
    spec.update(checkpoint=str(ckpt), case_dir=str(case), result_dir=str(result), overrides=overrides,
                resolved_config=resolved, checkpoint_fingerprint=fingerprint, method='FullAlign')
    if case.exists() or result.exists():
        raise FileExistsError('Case or result already exists; refuse implicit restart/overwrite')
    return spec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['preflight', 'run'])
    args = p.parse_args()
    spec = prepare()
    print('PREFLIGHT PASS FullAlign: training seed42, evaluation seed43, step34720, 40 x 25 = 1000', flush=True)
    if args.mode == 'preflight':
        return
    import torch
    if torch.cuda.device_count() != 8:
        raise RuntimeError('Requires allocated eight-GPU worker')
    case = Path(spec['case_dir']); case.mkdir(parents=True, exist_ok=False)
    code = case/'code'; code.mkdir()
    bundle = REPO/BUNDLE_REL/'source.tar'
    subprocess.run(['tar', '--keep-old-files', '-xf', str(bundle), '-C', str(code)], check=True)
    (case/'launch_manifest.json').write_text(json.dumps(dict(spec=spec, source_bundle=str(bundle)), indent=2)+'\n')
    cache = Path(tempfile.mkdtemp(prefix='libero-fullalign-seed43-'))
    for name in ['numba', 'matplotlib', 'xdg', 'tmux']:
        (cache/name).mkdir()
    env = runtime_environment(spec, code, cache)
    print(f'RUN FullAlign Standard seed43; log={case/"launcher.log"}', flush=True)
    with (case/'launcher.log').open('x') as log:
        subprocess.run(command(spec, code, spec['checkpoint_fingerprint']), cwd=code, env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    result = Path(spec['result_dir'])
    audit = inspect_libero_results(result_dir=result, task_file=code/spec['task_file'], num_trials=25,
        trial_start=0, expected_task_count=40, expected_action_mode='baseline',
        expected_checkpoint_fingerprint=spec['checkpoint_fingerprint'])
    if not audit['complete']:
        raise RuntimeError(audit['errors'])
    raw = _load_results(result)
    for row in raw.values():
        assert row['evaluation_seed'] == 43
        _read_success_vector(row, list(range(25)))
    assert json.loads((result/'summary.json').read_text())['ckpt'] == spec['checkpoint']
    audit.update(successes=sum(r['successes'] for r in raw.values()), evaluation_seed=43, training_seed=42)
    (case/'completion_audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    print(f'DONE FullAlign seed43: {audit["successes"]}/1000', flush=True)


if __name__ == '__main__':
    main()
