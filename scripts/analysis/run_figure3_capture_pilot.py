#!/usr/bin/env python3
"""Explicitly allocated, sequential Figure 3 capture using the formal evaluator."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import types

import yaml

from scripts.analysis.figure3_capture_recorder import (
    ObservationRecorder, dump, no_retry_reset, reserve_attempt, update_attempt)

ROOT = Path(__file__).resolve().parents[2]


def cases(output):
    return json.loads((output/'locked_candidates.json').read_text())['candidates']


def preflight(output):
    checks = []
    pairing = []
    for case in cases(output):
        pair_configs = []
        for method, audit in case['recovery_audit'].items():
            cfg = yaml.safe_load(Path(audit['capture_config']).read_text())
            pair_configs.append(cfg)
            e = cfg['EVALUATION']
            problems = []
            if case['current_identity']['status'] != 'CPU_identity_match':
                problems.append('initial_identity_not_verified')
            if audit['recovery_type'] != 'R3':
                problems.append('historical_payload_requires_audit')
            if not (e['num_trials']==1 and e['trial_start']==case['trial'] and e['task_chunk_file'] is None):
                problems.append('not_exactly_one_locked_trial')
            if (cfg['seed'], e['task_id'], e['task_suite_name']) != (case['evaluation_seed'],case['config_id'],case['suite']):
                problems.append('seed_or_task_mismatch')
            if e['visualize_future_video'] or e['mask_provider'] != 'none' or e['action_mode'] != 'baseline':
                problems.append('not_action_only')
            if cfg['model_effective'] != case['arms'][method]['model'] or cfg['mixed_precision'] != 'bf16':
                problems.append('model_or_precision_mismatch')
            for name in ('ckpt', 'model_overrides_path'):
                if not Path(cfg[name]).is_file(): problems.append('missing:'+name)
            if not Path(e['dataset_stats_path']).is_file(): problems.append('missing:dataset_stats')
            checks.append(dict(case_id=case['case_id'], method=method, problems=problems))
        def bounds(x):
            return {k: bounds(v) if isinstance(v,dict) else v for k,v in x.items()
                    if isinstance(v,dict) or k.endswith(('_min','_max'))}
        left,right=pair_configs
        modes=[c['data']['train']['processor'] for c in pair_configs]
        stats=[json.loads(Path(c['EVALUATION']['dataset_stats_path']).read_text()) for c in pair_configs]
        input_match=left['data']==right['data']
        normalizer_match=all(m['norm_default_mode']=='min/max' and m['norm_exception_mode'] is None
                             and not m['use_stepwise_action_norm'] for m in modes) and bounds(stats[0])==bounds(stats[1])
        pairing.append(dict(case_id=case['case_id'], input_config_equal=input_match,
            active_normalization_bounds_equal=normalizer_match,
            unused_mean_std_may_differ=stats[0]!=stats[1],
            note='Preserve each historical stats file; active global min/max bounds, not unused mean/std, govern normalization'))
    return dict(offline_checks_pass=all(not c['problems'] for c in checks) and
                all(c['input_config_equal'] and c['active_normalization_bounds_equal'] for c in pairing),
                checks=checks, pairing=pairing,
                allocation='must be supplied explicitly', actual_pilot_pass=False,
                note='No model, simulator or renderer has been imported by this preflight')


def worker(output, case_id, method, allocation):
    check = preflight(output)
    if not check['offline_checks_pass']:
        raise ValueError(check)
    case = next(c for c in cases(output) if c['case_id']==case_id)
    number = reserve_attempt(output, case_id, method, allocation)
    before = time.monotonic()
    recorder = None
    try:

        from omegaconf import OmegaConf
        import torch
        from experiments.libero import eval_libero_single as evaluator
        from libero.libero.envs.env_wrapper import ControlEnv
        import inspect
        source_dir = output/'runtime_sources'/f'attempt_{number:02d}'
        source_dir.mkdir(parents=True)
        source_files = [Path(evaluator.__file__), Path(inspect.getsourcefile(ControlEnv)),
                        ROOT/'experiments/libero/libero_utils.py', ROOT/'experiments/libero/benchmark_backend.py',
                        Path(__file__), ROOT/'scripts/analysis/figure3_capture_recorder.py']
        for source in source_files:
            shutil.copyfile(source, source_dir/source.name)
        versions = {}
        for package in ('torch','mujoco','mujoco-py','robosuite','Pillow'):
            try: versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError: versions[package] = 'unknown/not installed'
        dump(source_dir/'runtime.json', dict(packages=versions, source_files=[str(p) for p in source_files],
            git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            source_snapshot_scope='evaluator, env wrapper, utilities and recording adapter; not all imported dependencies',
            historical_runtime='unknown', allocation=allocation))
        cfg = OmegaConf.load(case['recovery_audit'][method]['capture_config'])
        expected = case['arms'][method]
        raw_dir = output/'raw_frames'/case_id/method
        reference = output/'raw_frames'/case_id/'imagewam' if method=='geoeffect' else None
        original_env = evaluator.get_libero_env
        original_episode = evaluator.run_single_episode
        original_query = evaluator._predict_action_chunk
        single_reset = no_retry_reset(ControlEnv.reset)

        def get_env(task, *args, **kwargs):
            nonlocal recorder
            if task.name != case['config_name'] or task.language != case['instruction']:
                raise ValueError('Current runtime task/instruction mismatch; no substitution')
            update_attempt(output, number, status='environment_starting', actual_episode_started=True)
            env, language = original_env(task, *args, **kwargs)
            env.reset = types.MethodType(single_reset, env)
            recorder = ObservationRecorder(env, raw_dir, case['initial_state_fingerprint'],
                                           wait_steps=cfg.EVALUATION.num_steps_wait, reference=reference)
            dump(raw_dir/'load_cost.json', dict(seconds_before_environment_ready=time.monotonic()-before))
            return recorder, language

        def query(*args, **kwargs):
            result = original_query(*args, **kwargs)
            if result[2] is not None:
                raise RuntimeError('Unexpected future-image generation on action-only path')
            recorder.note_query(result[0])
            return result

        def episode(*args, **kwargs):
            if evaluator.model_uses_target3d(kwargs['model']):
                raise RuntimeError('Target3D runtime must not run in action-only capture')
            result = original_episode(*args, **kwargs)
            recorder.finish(success=bool(result[0]), max_policy_steps=evaluator._get_max_steps(case['suite']))
            return result

        evaluator.get_libero_env = get_env
        evaluator._predict_action_chunk = query
        evaluator.run_single_episode = episode
        torch.cuda.reset_peak_memory_stats()
        result = evaluator.eval_single_process(cfg)
        if (result['task_id'],result['evaluation_seed'],result['trial_ids']) != (case['config_id'],case['evaluation_seed'],[case['trial']]):
            raise ValueError('Formal evaluator result identity mismatch')
        if result['checkpoint_fingerprint'] != expected['checkpoint_fingerprint']:
            raise ValueError('Formal evaluator checkpoint identity mismatch')
        update_attempt(output, number, status='valid', finished_at=datetime.now(timezone.utc).isoformat(),
                       success=bool(result['successes']), elapsed_s=time.monotonic()-before,
                       peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
                       peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(),
                       note='Allocator peaks do not include all renderer/driver memory')
        provenance = dict(case_id=case_id, method=method, benchmark='LIBERO-Plus', recovery_type='R3',
            description='current-environment new matched visualization, not historical video',
            historical_success=expected['success'], captured_success=bool(result['successes']),
            task=case['task'], config_id=case['config_id'], config_name=case['config_name'], axis=case['axis'],
            training_seed=42, evaluation_seed=case['evaluation_seed'], trial=case['trial'],
            checkpoint=expected['checkpoint'], recorded_checkpoint_fingerprint=expected['checkpoint_fingerprint'],
            historical_source=expected['source_result'], raw_frames=str(raw_dir),
            resolved_config=case['recovery_audit'][method]['capture_config'],
            historical_binary_provenance='unknown', new_success_source='formal evaluator result, saved separately',
            original_result_table_modified=False, model_inference_mode='action-only',
            ROI=None, ROI_status='pending shared current/endpoint visual review',
            frame_step_index=str(raw_dir/'frames.json'), budget_attempt=number)
        provenance['runtime_source_snapshot'] = str(source_dir)
        dump(raw_dir/'provenance.json', provenance)
        with (output/'capture_manifest.jsonl').open('a') as f:
            f.write(json.dumps(provenance, ensure_ascii=False)+'\n')
    except BaseException as exc:
        reason = f'{type(exc).__name__}: {exc}'
        if recorder is not None:
            recorder.finish(exception=reason)
        update_attempt(output, number, status='technical_exception', error=reason,
                       finished_at=datetime.now(timezone.utc).isoformat())
        raise


def sequential(output, allocation, mode):
    if not preflight(output)['offline_checks_pass']:
        raise ValueError('Offline preflight failed')
    chosen = cases(output)[:1] if mode=='pilot' else cases(output)[1:]
    if mode=='remaining':
        acceptance = json.loads((output/'pilot_acceptance.json').read_text())
        if not all(acceptance.get(k) is True for k in ('protocol_pass','visual_review_pass','resource_cost_review_pass')):
            raise ValueError('Pilot not accepted')

    grant = json.loads(allocation.read_text())
    if grant.get('scope') != str(output.resolve()) or grant.get('authority') not in ('user','scheduler') or not grant.get('reference'):
        raise ValueError('No task-specific resource grant')
    for case in chosen:
        for method in ('imagewam','geoeffect'):
            ledger = json.loads((output/'budget_ledger.json').read_text())
            existing = [a for a in ledger['attempts'] if (a['case_id'],a['method'])==(case['case_id'],method)]
            if existing:
                if existing[0]['status']=='valid': continue
                raise ValueError('Interrupted/failed attempt retained; report, do not retry')
            env = dict(os.environ)
            flux = Path(case['arms'][method]['model']['flux2_src_path'])
            env.update(CUDA_VISIBLE_DEVICES=str(grant['cuda_visible_devices']),
                PYTHONPATH=':'.join(map(str,[ROOT,ROOT/'src',ROOT/'experiments/libero',ROOT/'third_party/LIBERO-plus',flux/'src',flux])),
                LIBERO_CONFIG_PATH=str(ROOT/'configs/eval/libero_plus_runtime'), LIBERO_BENCHMARK_PROVIDER='libero',
                MUJOCO_GL='osmesa', PYOPENGL_PLATFORM='osmesa', PYTHONDONTWRITEBYTECODE='1',
                HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                NUMBA_CACHE_DIR=str(output/'runtime_cache/numba'), MPLCONFIGDIR=str(output/'runtime_cache/matplotlib'))
            logfile = output/'logs'/f'{case["case_id"]}__{method}.log'


            command = [sys.executable, str(Path(__file__).resolve()), '--output', str(output),
                       '--mode', 'worker', '--case-id',case['case_id'],'--method',method,'--allocation',str(allocation)]
            with logfile.open('x') as stream:
                subprocess.run(command, env=env, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
    print('Selected capture batch finished. Run offline composition and inspect the pilot; no automatic continuation.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['preflight','pilot','remaining','worker'], default='preflight')
    parser.add_argument('--allocation', type=Path)
    parser.add_argument('--case-id')
    parser.add_argument('--method', choices=['imagewam','geoeffect'])
    parser.add_argument('--report', type=Path, help='Write a NEW preflight report; refuse overwrite')
    args = parser.parse_args()
    if args.mode=='preflight':
        report=preflight(args.output.resolve())
        if args.report:
            with args.report.open('x') as stream:
                json.dump(report,stream,indent=2);stream.write('\n')
        print(json.dumps(report, indent=2))
    elif args.allocation is None:
        parser.error('A task-specific allocation file supplied by user/platform is required')
    elif args.mode=='worker':
        with (args.output/'active_worker.lock').open('a') as active:
            fcntl.flock(active, fcntl.LOCK_EX | fcntl.LOCK_NB)
            worker(args.output.resolve(), args.case_id, args.method, json.loads(args.allocation.read_text()))
    else:
        sequential(args.output.resolve(), args.allocation.resolve(), args.mode)
