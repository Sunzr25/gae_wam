"""Prepare, gate and (only in explicit run mode) evaluate the fixed Grounding-only run."""
import argparse
import copy
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import tempfile

import hydra
from omegaconf import OmegaConf
import yaml

from gae_wam.utils.config_resolvers import register_default_resolvers
from scripts.analysis.target3d_eval_manifest import checkpoint_fingerprint, inspect_libero_results, parse_task_file

REPO = Path(__file__).resolve().parents[2]
SHARED_REPO = Path('/data/user/mask3dimagewam/maskimagewam')
RUN_ID = 'libero-geoeffect-grounding-only-e10-lw0p02-seed42-r1'
RUN = Path('/data/user/gae_wam/ImageWAM/runs') / RUN_ID
CHECKPOINT = RUN/'checkpoints/weights/step_034720.pt'
PYTHON = '/data/user/mask3dimagewam/.target3d_venv/bin/python'
BUNDLE_REL = Path('artifacts/launch_bundles/grounding_only_eval_seeds42_43_44_20260907_r1')
REPORT_REL = Path('artifacts/reports/grounding_only_eval_seeds42_43_44_20260907')
CACHE_REL = BUNDLE_REL/'references'
DEFAULT_OUTPUT = SHARED_REPO/'evaluate_results/grounding_only_eval_seeds42_43_44_v1'
SEEDS = [42, 43, 44]
BENCHMARKS = ['standard', 'plus']
TASK_FILES = {'standard': 'configs/eval/libero_all_40_tasks.list',
              'plus': 'artifacts/libero_plus/protocol/full10030_v1/tasks.list'}


def flatten(value, prefix=''):
    for key, val in value.items():
        name = f'{prefix}.{key}' if prefix else key
        if isinstance(val, dict):
            yield from flatten(val, name)
        else:
            yield name, val


def normalized_protocol(manager):
    ignored = {'output_dir', 'dataset_stats_path', 'checkpoint_fingerprint'}
    return {k: v for k, v in manager['EVALUATION'].items() if k not in ignored}


def references():
    table = REPO/'artifacts/reports/libero_completed_seeds42_43_44_20260906/overall.csv'
    result = {}
    for row in csv.DictReader(table.open()):
        if row['method'] != '2D+3D': continue
        benchmark = 'standard' if row['benchmark'] == 'LIBERO' else 'plus'

        directory = Path(row['summary'].replace('/data/user/', '/data/user/')).parent
        result[benchmark, int(row['evaluation_seed'])] = directory
    return result


def build_specs(output_root=DEFAULT_OUTPUT):
    refs = references(); specs = []
    register_default_resolvers()
    for seed in SEEDS:
        for benchmark in BENCHMARKS:
            reference = refs.get((benchmark, seed))
            protocol_reference = reference or refs[benchmark, 43]
            cache = REPO/CACHE_REL/f'{benchmark}_seed{seed if reference else 43}'
            parent = yaml.safe_load((cache/'manager_config.yaml').read_text())
            parent_model = yaml.safe_load((cache/'model_overrides.yaml').read_text())
            parent_summary = json.loads((cache/'summary.json').read_text())
            trials, n_tasks = (25, 40) if benchmark == 'standard' else (1, 10030)
            assert sum(s['total_trials'] for s in parent_summary['suite_stats'].values()) == trials*n_tasks
            assert not parent_summary.get('failed_tasks')
            assert len(parse_task_file(REPO/TASK_FILES[benchmark])) == n_tasks
            assert parent_model['qwen_context_len'] == 512 and not parent_model.get('mask_enabled', False)
            assert not parent_model.get('geometric_effect', {}).get('enabled', False)
            assert Path(parent_summary['ckpt']).name == 'step_034720.pt'
            parent['seed'] = seed  
            protocol = OmegaConf.to_container(OmegaConf.create({'seed': seed,
                'eval_num_inference_steps': parent['eval_num_inference_steps'], 'EVALUATION': parent['EVALUATION']}), resolve=True)
            evaluation = copy.deepcopy(protocol['EVALUATION'])
            case_dir = output_root/f'seed{seed}'/benchmark
            eval_id = f'grounding-only-{benchmark}-eval-seed{seed}-step34720-r1'
            result_dir = case_dir/'results'/RUN_ID/eval_id
            evaluation.update(num_trials=trials, trial_start=0, output_dir=str(result_dir),
                dataset_stats_path=str(RUN/'dataset_stats.json'), checkpoint_fingerprint='PENDING_FINAL_CHECKPOINT')
            overrides = ['task=libero_flux2_klein_4b_base_imagewam', f'ckpt={CHECKPOINT}', f'seed={seed}', f'output_dir={case_dir}',
                f'eval_num_inference_steps={parent["eval_num_inference_steps"]}',
                f'data.train.qwen_text_cache_dir={parent["data"]["train"]["qwen_text_cache_dir"]}',
                'data.train.qwen_context_len=512', 'data.train.qwen_text_cache_format=qwen3_flux2']
            overrides += [f'++model.{key}={json.dumps(value)}' for key, value in flatten(parent_model)]
            overrides += [f'++EVALUATION.{key}={json.dumps(value)}' for key, value in flatten(evaluation)]
            overrides += [f'MULTIRUN.task_file={SHARED_REPO/TASK_FILES[benchmark]}',
                'MULTIRUN.num_gpus=8', 'MULTIRUN.gpu_ids=null', 'MULTIRUN.max_tasks_per_gpu=1',
                f'MULTIRUN.chunk_size={1 if benchmark == "standard" else 20}',
                'MULTIRUN.task_sample_ratio=1.0', 'MULTIRUN.create_only=false']
            with hydra.initialize_config_dir(config_dir=str(REPO/'configs'), version_base='1.3'):
                cfg = hydra.compose(config_name='sim_libero_omnigen2', overrides=overrides)
                resolved = OmegaConf.to_container(cfg, resolve=True)
            assert resolved['model'] == parent_model, f'Model inference drift: {benchmark}/{seed}'
            assert normalized_protocol(resolved) == normalized_protocol(protocol), f'Protocol drift: {benchmark}/{seed}'
            specs.append(dict(benchmark=benchmark, evaluation_seed=seed, training_seed=42,
                checkpoint=str(CHECKPOINT), checkpoint_step=34720, case_dir=str(case_dir), result_dir=str(result_dir),
                task_file=TASK_FILES[benchmark], tasks=n_tasks, trials_per_task=trials, trial_start=0,
                rollouts=trials*n_tasks, num_gpus=8, reference_result=str(reference) if reference else None,
                protocol_reference=str(protocol_reference), reference_evaluation_seed=seed if reference else 43,
                comparison_status='parent_result_available' if reference else 'DEFERRED: no Standard seed44 2D+3D result; never auto-evaluate parent',
                overrides=overrides, resolved_config=resolved))
    return specs


def checkpoint_blockers(run=RUN):
    required = [run/'checkpoints/weights/step_034720.pt', run/'dataset_stats.json', run/'config.yaml', run/'logs/train.log']
    errors = [f'missing/unreadable: {p}' for p in required if not p.is_file() or not os.access(p, os.R_OK) or p.stat().st_size == 0]
    if errors: return errors
    c = yaml.safe_load((run/'config.yaml').read_text())
    template = yaml.safe_load((REPO/'configs/standalone/libero_geoeffect_grounding_only_e10_seed42.yaml').read_text())
    g = c['model']['geometric_effect']
    checks = [c['seed'] == 42, c['resume'] is None, c['num_epochs'] == 10,
        c['batch_size']*8*c['gradient_accumulation_steps'] == 80,
        c['model']['qwen_context_len'] == 512, not c['model']['mask_enabled'],
        g['teacher']['enable_3d'], g['alignment']['agreement_weight'] == 0,
        g['alignment']['edit_weight'] == g['alignment']['action_weight'] == 1,
        c['model'] == template['model']]
    if not all(checks): errors.append('run config is not the fixed Grounding-only recipe')
    from scripts.analysis.report_libero_plus_seed44_threeway_20260907 import norm_minmax
    parent_stats = REPO/CACHE_REL/'mother_dataset_stats.json'
    if norm_minmax(json.loads((run/'dataset_stats.json').read_text())) != norm_minmax(json.loads(parent_stats.read_text())):
        errors.append('used min/max normalization differs from the evaluated 2D+3D mother')
    complete = f'Training complete: {run}/checkpoints/weights/step_034720.pt'
    if complete not in (run/'logs/train.log').read_text():
        errors.append('34720-step training completion marker missing; no partial checkpoint allowed')
    return errors


def select_specs(specs, seed, benchmark):
    return [s for s in specs if (seed == 'all' or s['evaluation_seed'] == int(seed))
            and (benchmark == 'both' or s['benchmark'] == benchmark)]


def runtime_environment(spec, code, cache):
    benchmark_root = (Path('/data/user/gae_wam/ImageWAM/third_party/LIBERO')
                      if spec['benchmark'] == 'standard' else SHARED_REPO/'third_party/LIBERO-plus')
    libero_config = (Path('/data/user/mask3dimagewam/.libero_target3d')
                     if spec['benchmark'] == 'standard' else SHARED_REPO/'configs/eval/libero_plus_runtime')
    flux = Path('/data/user/gae_wam/ImageWAM/third_party/flux2')
    env = dict(os.environ)

    for key in ['SESSION_NAME', 'TMUX', 'TMUX_PANE', 'EXP_NAME', 'LOCAL_CKPT_ROOT', 'DRY_RUN', 'REPO_ROOT']:
        env.pop(key, None)
    env.update(PYTHONPATH=':'.join(map(str, [code, code/'src', benchmark_root, flux/'src', flux])),
        PYTHON_BIN=PYTHON, WORKER_PYTHON_BIN=PYTHON,
        LIBERO_WORKER_ENV_SOURCE='/data/user/mask3dimagewam/.target3d_venv/bin/activate',
        WORKER_ENV_SOURCE='/data/user/mask3dimagewam/.target3d_venv/bin/activate',
        LIBERO_BENCHMARK_PROVIDER='libero', LIBERO_CONFIG_PATH=str(libero_config),
        MUJOCO_GL='osmesa', PYOPENGL_PLATFORM='osmesa',
        NUMBA_CACHE_DIR=str(cache/'numba'), MPLCONFIGDIR=str(cache/'matplotlib'),
        XDG_CACHE_HOME=str(cache/'xdg'), TMUX_TMPDIR=str(cache/'tmux'),
        PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
        TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    env['WORKER_PYTHONPATH'] = env['PYTHONPATH']
    return env


def command(spec, code, fingerprint):
    args = []
    for arg in spec['overrides']:
        if arg.startswith('++EVALUATION.checkpoint_fingerprint='):
            arg = f'++EVALUATION.checkpoint_fingerprint={json.dumps(fingerprint)}'
        if arg.startswith('MULTIRUN.task_file='):
            arg = f'MULTIRUN.task_file={code/spec["task_file"]}'
        args.append(arg)
    return [PYTHON, str(code/'experiments/libero/run_libero_manager.py'),
            '--config-name', 'sim_libero_omnigen2', *args]


def audit_finished_case(spec, code, fingerprint):
    from scripts.analysis.compare_target3d_paired_eval import _load_results, _read_success_vector
    result_dir = Path(spec['result_dir'])
    audit = inspect_libero_results(result_dir=result_dir, task_file=code/spec['task_file'],
        num_trials=spec['trials_per_task'], trial_start=0, expected_task_count=spec['tasks'],
        expected_action_mode='baseline', expected_checkpoint_fingerprint=fingerprint)
    if not audit['complete']: raise RuntimeError(audit['errors'])
    raw = _load_results(result_dir)
    expected_trials = list(range(spec['trials_per_task']))
    for row in raw.values():
        assert row['evaluation_seed'] == spec['evaluation_seed']
        _read_success_vector(row, expected_trials)
    summary = json.loads((result_dir/'summary.json').read_text())
    assert Path(summary['ckpt']) == CHECKPOINT
    audit['successes'] = sum(r['successes'] for r in raw.values())
    audit['evaluation_seed'] = spec['evaluation_seed']
    audit['comparison_status'] = spec['comparison_status']
    if spec['reference_result']:
        parent_cache = REPO/CACHE_REL/f'{spec["benchmark"]}_seed{spec["evaluation_seed"]}'/'raw_results.json'
        parent_rows = json.loads(parent_cache.read_text())
        parent = {(r['task_suite'],int(r['task_id'])):r for r in parent_rows}
        assert len(parent)==len(parent_rows), 'Duplicate parent cache keys'
        assert set(parent) == set(raw)
        n11 = n10 = n01 = n00 = 0
        for key, child in raw.items():
            mother = parent[key]
            for field in ['task_description','initial_state_fingerprints','evaluation_seed','trial_ids',
                          'action_horizon','replan_steps','action_mode','mask_provider']:
                assert mother[field] == child[field], (key, field)
            a, b = _read_success_vector(mother, expected_trials), _read_success_vector(child, expected_trials)
            for m, c in zip(a, b):
                n11 += int(m and c); n10 += int(m and not c)
                n01 += int(not m and c); n00 += int(not m and not c)
        audit['log_paired_counts'] = dict(direction='2D+3D - Grounding-only', n11=n11, n10=n10,
            n01=n01, n00=n00, delta_pp=100*(n10-n01)/spec['rollouts'],
            note='Descriptive counts only. Historical simulator/evaluator provenance not fully verified; no legacy rollout-bootstrap CI.')
    return audit


def run_cases(specs, resume=False):
    errors = checkpoint_blockers()
    if errors: raise RuntimeError('NOT READY: '+ '; '.join(errors))
    import torch
    if torch.cuda.device_count() != 8: raise RuntimeError('Allocate exactly eight GPUs; no queue borrowing')
    bundle = REPO/BUNDLE_REL/'source.tar'
    if not bundle.is_file(): raise FileNotFoundError(bundle)
    fingerprint = checkpoint_fingerprint(CHECKPOINT)['id']
    for spec in specs:
        case = Path(spec['case_dir']); receipt = case/'launch_manifest.json'
        if case.exists():
            if not receipt.is_file(): raise RuntimeError(f'Existing case has no ownership receipt: {case}')
            old = json.loads(receipt.read_text())
            if old['spec'] != spec or old['checkpoint_fingerprint'] != fingerprint:
                raise RuntimeError('Refusing mixed checkpoint/config resume')
            if (case/'completion_audit.json').is_file():
                audit_finished_case(spec, case/'code', fingerprint)
                print(f'Reuse complete {spec["benchmark"]} seed{spec["evaluation_seed"]}; no new rollouts', flush=True)
                continue
            if not resume: raise RuntimeError(f'Incomplete case exists: {case}; explicit --resume required after confirming old job exited')
        else:
            case.mkdir(parents=True, exist_ok=False)
            (case/'code').mkdir(); (case/'logs').mkdir()
            subprocess.run(['tar','--keep-old-files','-xf',str(bundle),'-C',str(case/'code')], check=True)
            receipt.write_text(json.dumps(dict(spec=spec, checkpoint_fingerprint=fingerprint,
                runtime_versions={p: importlib.metadata.version(p) for p in ['torch','mujoco','robosuite','hydra-core']},
                source_bundle=str(bundle)), indent=2))
        import fcntl
        with (case/'execution.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            cache = Path(tempfile.mkdtemp(prefix=f'grounding-eval-{spec["benchmark"]}-{spec["evaluation_seed"]}-'))
            for name in ['numba','matplotlib','xdg','tmux']: (cache/name).mkdir()
            env = runtime_environment(spec, case/'code', cache)
            if Path('/tmp/robosuite.log').exists() and not os.access('/tmp/robosuite.log', os.W_OK):
                raise PermissionError('/tmp/robosuite.log is not writable; fix this job environment before evaluation, not shared source permissions')

            cmd = command(spec, case/'code', fingerprint)
            print(f'RUN {spec["benchmark"]} seed{spec["evaluation_seed"]}: {spec["rollouts"]} rollouts', flush=True)
            with (case/'logs/launcher.log').open('a') as log:
                subprocess.run(cmd, cwd=case/'code', env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            audit = audit_finished_case(spec, case/'code', fingerprint)
            (case/'completion_audit.json').write_text(json.dumps(audit, indent=2))
            print(json.dumps(audit), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['plan','preflight','run'], default='plan')
    p.add_argument('--seed', choices=['42','43','44','all'], default='all')
    p.add_argument('--benchmark', choices=['standard','plus','both'], default='both')
    p.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--report-dir', type=Path)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    if a.resume and a.mode != 'run': p.error('--resume is only valid in explicit run mode')
    specs = select_specs(build_specs(a.output_root), a.seed, a.benchmark)
    result = dict(code_config_preflight='PASS', training_seed=42,
        evaluation_seeds=sorted({s['evaluation_seed'] for s in specs}), total_new_rollouts=sum(s['rollouts'] for s in specs),
        checkpoint=str(CHECKPOINT), checkpoint_blockers=checkpoint_blockers(),
        missing_parent_results=[f'{s["benchmark"]}/seed{s["evaluation_seed"]}' for s in specs if not s['reference_result']],
        plans=specs, new_rollouts_executed=0, gpu_job_submissions=0)
    if a.report_dir:
        a.report_dir.mkdir(parents=True, exist_ok=False)
        (a.report_dir/'plan.json').write_text(json.dumps(result, indent=2))
        for s in specs:
            (a.report_dir/f'{s["benchmark"]}_seed{s["evaluation_seed"]}.yaml').write_text(yaml.safe_dump(s['resolved_config'], sort_keys=False))
    print(json.dumps({k:v for k,v in result.items() if k != 'plans'}, indent=2), flush=True)
    for s in specs:
        print(f'PLAN {s["benchmark"]} seed{s["evaluation_seed"]}: {s["rollouts"]} rollouts -> {s["result_dir"]}', flush=True)
    if a.mode == 'preflight' and result['checkpoint_blockers']:
        raise SystemExit('BLOCKED: final Grounding-only checkpoint/training completion is not ready. No rollout launched.')
    if a.mode == 'run': run_cases(specs, resume=a.resume)


if __name__ == '__main__': main()
