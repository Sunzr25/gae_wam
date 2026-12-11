"""One user-approved matched pair, sequential formal evaluation with attention."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src'), str(Path(__file__).parent)]
from scripts.analysis import run_figure3_capture_pilot as formal_capture
from scripts.analysis.figure3_capture_recorder import dump
from scripts.analysis import libero_replan_attention_video_20260925 as video

CASE = video.CASES[0]


def prepare(out, device):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    case = copy.deepcopy(next(c for c in video.read(video.SOURCE/'locked_candidates.json')['candidates'] if c['case_id'] == CASE))
    changes = {}
    for arm in video.ARMS:
        old_path = Path(case['recovery_audit'][arm]['capture_config'])
        cfg = yaml.safe_load(old_path.read_text())
        old = copy.deepcopy(cfg)
        dest = out/'resolved_configs'/CASE/arm
        dest.mkdir(parents=True)
        shutil.copy2(cfg['model_overrides_path'], dest/'model_overrides.yaml')
        cfg['model_overrides_path'] = str(dest/'model_overrides.yaml')
        cfg['output_dir'] = str(out/'formal_capture_results'/CASE/arm)
        cfg['EVALUATION']['output_dir'] = cfg['output_dir']
        new_path = dest/'capture.yaml'
        with new_path.open('x') as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        case['recovery_audit'][arm]['historical_capture_config'] = str(old_path)
        case['recovery_audit'][arm]['capture_config'] = str(new_path)
        changes[arm] = {k: {'old': old[k], 'new': cfg[k]} for k in ('output_dir', 'model_overrides_path')}
        assert {k:v for k,v in cfg['EVALUATION'].items() if k != 'output_dir'} == {k:v for k,v in old['EVALUATION'].items() if k != 'output_dir'}
        assert all(cfg[k] == old[k] for k in cfg if k not in ('output_dir', 'model_overrides_path', 'EVALUATION'))
    video.write_new(out/'locked_candidates.json', dict(candidates=[case], locked_at=datetime.now(timezone.utc).isoformat(),
        selection='Previously shortlisted BBQ case; locked before new outcomes; user approved one pair only.'))
    video.write_new(out/'config_path_diff.json', changes)
    video.write_new(out/'allocation.json', dict(authority='user',
        reference='2026-09-25 user 好的, approving the preceding explicit request for local single GPU and one BBQ pair, each method once, no retries.',
        scope=str(out.resolve()), cuda_visible_devices=device))
    video.write_new(out/'budget_ledger.json', dict(hard_episode_limit=2, attempts=[], spent=0, remaining=2))
    (out/'logs').mkdir()
    shutil.copy2(__file__, out/Path(__file__).name)
    check = formal_capture.preflight(out)
    video.write_new(out/'preflight.json', check)
    if not check['offline_checks_pass']:
        raise RuntimeError(check)
    print(json.dumps(check, indent=2), flush=True)


def reserve_pair(out, cid, arm, grant):
    if cid != CASE or arm not in video.ARMS:
        raise ValueError('Only the one approved pair is allowed')
    if (grant.get('authority') != 'user' or not grant.get('reference') or
        grant.get('scope') != str(out.resolve()) or
        os.environ.get('CUDA_VISIBLE_DEVICES') != grant.get('cuda_visible_devices') or
        len(grant['cuda_visible_devices'].split(',')) != 1):
        raise ValueError('Task-specific single-GPU approval/device mismatch')
    with (out/'budget.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = video.read(out/'budget_ledger.json')
        if ledger['hard_episode_limit'] != 2 or len(ledger['attempts']) >= 2:
            raise ValueError('Two-attempt budget exhausted')
        if any(a['method'] == arm for a in ledger['attempts']):
            raise ValueError('Method already reserved: no retry, even after an exception')
        n = len(ledger['attempts']) + 1
        ledger['attempts'].append(dict(attempt=n, case_id=cid, method=arm, status='reserved',
            reserved_at=datetime.now(timezone.utc).isoformat(), actual_episode_started=False, allocation=grant))
        ledger.update(spent=n, remaining=2-n)
        dump(out/'budget_ledger.json', ledger)
    return n


def worker(out, arm):

    grant = video.read(out/'allocation.json')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != grant['cuda_visible_devices']:
        raise ValueError('Visible GPU differs from explicit allocation')
    import torch
    from experiments.libero import eval_libero_single as evaluator
    from visualize_geoeffect_action_attention import Capture, LAYERS, observational_attention

    original_query = evaluator._predict_action_chunk
    original_input = evaluator._obs_to_model_input
    input_values = {}
    checks = []
    started = time.monotonic()
    attn_dir = video.attention_dir(out, CASE, arm)
    inp_dir = video.inputs_dir(out, CASE, arm)
    attn_dir.mkdir(parents=True)
    inp_dir.mkdir(parents=True)

    def input_tap(obs, *args, **kwargs):
        result = original_input(obs, *args, **kwargs)
        x, proprio, imgs = result
        rgb = np.concatenate([evaluator._center_crop_resize(imgs[k], width=224, height=224)
                              for k in ('image','wrist_image')], axis=1)
        input_values.clear()
        input_values.update(rgb=rgb, model_image=x.detach().float().cpu().numpy(),
            proprio=proprio.detach().float().cpu().numpy(), raw_proprio=evaluator._extract_sim_state(obs))
        return result

    def query(*args, **kwargs):
        model, cfg, env = kwargs['model'], kwargs['cfg'], kwargs['env']
        idx = len(checks)
        env_step = int(env.steps)
        policy_step = env_step - int(cfg.EVALUATION.num_steps_wait)
        assert not model.geometric_effect_enabled and not model.target_module_enabled
        assert not cfg.EVALUATION.visualize_future_video
        load_audit = model.last_checkpoint_load_audit
        assert not load_audit['missing_keys'] and not load_audit['unexpected_keys']
        assert load_audit['proprio_encoder'] == 'loaded_strict'
        normal = None
        if idx == 0:


            py_state, np_state = random.getstate(), np.random.get_state()
            try:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    normal = original_query(*args, **kwargs)[0].copy()
            finally:
                random.setstate(py_state)
                np.random.set_state(np_state)
            observational_attention(model.mot)
        cap = Capture()
        model.mot.action_attention_capture = cap
        query_start = time.monotonic()
        try:
            result = original_query(*args, **kwargs)
        finally:
            delattr(model.mot, 'action_attention_capture')
        unchanged = normal is None or np.array_equal(normal, result[0])
        check = dict(query_index=idx, environment_step=env_step, policy_control_step=policy_step,
            observer_test_performed=normal is not None, observer_unchanged=unchanged,
            observer_action_max_abs_error=None if normal is None else float(np.max(np.abs(normal-result[0]))),
            elapsed_s=time.monotonic()-query_start, passed=unchanged,
            provenance='Attention captured during this actual closed-loop query; no restored input.',
            inference_seed=int(cfg.seed))
        video.write_new(attn_dir/f'query_{idx:04d}.json', check)
        if not unchanged:
            raise RuntimeError('Attention observer changed policy action; stop before executing it')
        rows = sorted(cap.rows, key=lambda r:(r['layer'],r['step']))
        assert len(rows) == len(LAYERS)*int(cfg.EVALUATION.num_inference_steps)
        maps = np.stack([r['map'] for r in rows]).reshape(len(LAYERS), int(cfg.EVALUATION.num_inference_steps), 16, *cap.grid)
        assert cap.grid == (14,28) and np.isfinite(maps).all()
        np.savez_compressed(attn_dir/f'query_{idx:04d}.npz', maps=maps, action=result[0],
            text_proprio_mass=np.stack([r['text_proprio_mass'] for r in rows]),
            action_self_mass=np.stack([r['action_self_mass'] for r in rows]))
        np.savez_compressed(inp_dir/f'query_{idx:04d}.npz', **input_values,
            recorded_action=result[0], environment_step=env_step, policy_control_step=policy_step)
        checks.append(check)
        print(f'[attention] {arm} query={idx} policy_step={policy_step} seconds={check["elapsed_s"]:.3f} finite=true observer_unchanged={unchanged}', flush=True)
        return result

    evaluator._obs_to_model_input = input_tap
    evaluator._predict_action_chunk = query
    formal_capture.reserve_attempt = reserve_pair
    with (out/'active_worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        formal_capture.worker(out, CASE, arm, grant)
    raw = out/'raw_frames'/CASE/arm
    queries = video.read(raw/'action_queries.json')
    assert len(queries) == len(checks)
    for q, check in zip(queries, checks):
        assert all(q[k] == check[k] for k in ('query_index','environment_step','policy_control_step'))
        with np.load(attn_dir/f'query_{q["query_index"]:04d}.npz') as data:
            assert np.array_equal(data['action'], np.asarray(q['denormalized_chunk']))
    video.write_new(attn_dir/'inference.json', dict(passed=True, checks=checks,
        provenance='live_closed_loop_capture', elapsed_s=time.monotonic()-started,
        query_seconds=sum(c['elapsed_s'] for c in checks), layers_zero_indexed=list(LAYERS),
        aggregation='All heads, all 16 action queries, 10 denoising steps, fixed six layers; original SDPA output returned.',
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


def capture(out):
    grant = video.read(out/'allocation.json')
    case = formal_capture.cases(out)[0]
    for arm in video.ARMS:
        ledger = video.read(out/'budget_ledger.json')
        existing = [a for a in ledger['attempts'] if a['method'] == arm]
        if existing:
            if existing[0]['status'] == 'valid' and (video.attention_dir(out,CASE,arm)/'inference.json').exists():
                continue
            raise RuntimeError('Previous attempt incomplete/failed; report it, do not automatically retry')
        flux = Path(case['arms'][arm]['model']['flux2_src_path'])
        env = dict(os.environ)
        env.update(CUDA_VISIBLE_DEVICES=grant['cuda_visible_devices'],
            PYTHONPATH=':'.join(map(str,[ROOT,ROOT/'src',ROOT/'experiments/libero',ROOT/'third_party/LIBERO-plus',flux/'src',flux])),
            LIBERO_CONFIG_PATH=str(ROOT/'configs/eval/libero_plus_runtime'), LIBERO_BENCHMARK_PROVIDER='libero',
            MUJOCO_GL='osmesa', PYOPENGL_PLATFORM='osmesa', PYTHONDONTWRITEBYTECODE='1',
            HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
            NUMBA_CACHE_DIR=str(out/'runtime_cache/numba'), MPLCONFIGDIR=str(out/'runtime_cache/matplotlib'))
        command = [sys.executable, str(Path(__file__).resolve()), 'worker', '--output', str(out), '--arm', arm]
        print('Starting allocated sequential worker: '+arm, flush=True)
        with (out/'logs'/f'{arm}.log').open('x') as log:
            subprocess.run(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    summarize(out)


def summarize(out):
    case = formal_capture.cases(out)[0]
    item = {k:case[k] for k in ('case_id','task','suite','config_id','config_name','axis','instruction','evaluation_seed','trial')}
    item['arms'] = {}
    summary = {}
    for arm in video.ARMS:
        raw = out/'raw_frames'/CASE/arm
        ep, queries = video.read(raw/'episode.json'), video.read(raw/'action_queries.json')
        attn = video.read(video.attention_dir(out,CASE,arm)/'inference.json')
        assert ep['exception'] is None and attn['passed']
        item['arms'][arm] = dict(raw_frames=str(raw), config=case['recovery_audit'][arm]['capture_config'],
            checkpoint=case['arms'][arm]['checkpoint'], training_seed=42, checkpoint_step=34720,
            episode=ep, queries=queries, recorded_proprio=True, recorded_attention=True, recovery_type='R3',
            historical_success=case['arms'][arm]['success'], initial_pair_checks=ep['paired_start_checks'])
        summary[arm] = dict(success=ep['success'], steps=ep['policy_control_steps'], replans=len(queries),
            elapsed_s=attn['elapsed_s'], query_seconds=attn['query_seconds'], peak_reserved_gib=attn['peak_reserved_gib'],
            historical_success=case['arms'][arm]['success'], september13_capture_success=video.read(video.SOURCE/'raw_frames'/CASE/arm/'episode.json')['success'])
    assert len(item['arms']['geoeffect']['initial_pair_checks']) == 2
    assert all(not c['errors'] for c in item['arms']['geoeffect']['initial_pair_checks'])
    video.write_new(out/'source_manifest.json', dict(cases=[item], capture_mode='live_closed_loop', source=str(video.SOURCE),
        selection='One previously selected pair, user-approved before new outcomes. Not a performance sample.',
        references=video.REFERENCES, new_rollouts_allowed=2, new_rollouts_started=2,
        inference='Original action-only evaluator, process-local attention observer, no model input/config changes.'))
    video.write_new(out/'pilot_report.json', dict(passed=True, methods=summary, starting_rgb_and_states_exact_equal=True,
        first_query_observer_action_exact_equal=True, attempts=2, remaining=0,
        historical_binary_provenance='unknown; these are new matched recordings in the current environment'))
    print(json.dumps(summary, indent=2), flush=True)


def validate(out):
    from PIL import Image
    manifest = video.read(out/'source_manifest.json')
    case = manifest['cases'][0]
    checks = {}
    for arm in video.ARMS:
        rec = case['arms'][arm]
        raw = Path(rec['raw_frames'])
        ep = rec['episode']
        frames = video.read(raw/'frames.json')
        expected_keys = {(cam,s) for cam in video.CAMERAS for s in range(ep['environment_steps']+1)}
        assert len(frames) == len(expected_keys)
        assert {(f['camera'],f['environment_step']) for f in frames} == expected_keys
        for cam,s in expected_keys:
            with Image.open(raw/cam/f'{s:06d}.png') as image:
                image.verify()
        actions = video.read(raw/'executed_actions.json')
        assert len(actions) == ep['environment_steps']
        assert all(a['exception'] is None for a in actions)
        queries = rec['queries']
        assert all(q['query_index']==idx for idx,q in enumerate(queries))
        for q in queries:
            idx, step = q['query_index'], q['environment_step']
            with np.load(video.inputs_dir(out,CASE,arm)/f'query_{idx:04d}.npz') as payload:
                assert int(payload['environment_step']) == step
                assert int(payload['policy_control_step']) == step-ep['wait_steps']
                assert all(np.isfinite(payload[k]).all() for k in payload.files)
                assert np.array_equal(payload['recorded_action'], np.asarray(q['denormalized_chunk']))
            with np.load(video.attention_dir(out,CASE,arm)/f'query_{idx:04d}.npz') as payload:
                assert payload['maps'].shape == (6,10,16,14,28)
                assert np.isfinite(payload['maps']).all() and (payload['maps']>=0).all()
                assert np.array_equal(payload['action'], np.asarray(q['denormalized_chunk']))
                image_mass = payload['maps'].reshape(60,16,14,28).sum((2,3))
                np.testing.assert_allclose(image_mass+payload['text_proprio_mass']+payload['action_self_mass'], 1, atol=2e-6)
        for a in actions:
            if a['phase'] == 'policy':
                q = queries[a['query_index']]
                assert a['environment_step_before'] == q['environment_step']+a['query_offset']
                assert a['query_offset'] < 12
                np.testing.assert_array_equal(a['actual_env_step_action'],q['denormalized_chunk'][a['query_offset']])
        checks[arm] = dict(native_pngs=len(frames),replans=len(queries),actual_env_actions=len(actions),
            inputs_attention_actions_finite=True,query_action_step_mapping_exact=True,attention_mass_conserved=True,
            success=ep['success'],control_steps=ep['policy_control_steps'])
    for step in (0,case['arms']['imagewam']['episode']['wait_steps']):
        raws=[Path(case['arms'][a]['raw_frames']) for a in video.ARMS]
        np.testing.assert_array_equal(np.load(raws[0]/f'start_state_{step:06d}.npy'),np.load(raws[1]/f'start_state_{step:06d}.npy'))
        for cam in video.CAMERAS:
            np.testing.assert_array_equal(np.asarray(Image.open(raws[0]/cam/f'{step:06d}.png')),
                                          np.asarray(Image.open(raws[1]/cam/f'{step:06d}.png')))
    ledger=video.read(out/'budget_ledger.json')
    assert ledger['spent']==2 and ledger['remaining']==0
    assert all(a['status']=='valid' for a in ledger['attempts'])
    result=dict(passed=True,methods=checks,common_initial_state_and_rgb_exact=True,
        episode_attempts=2,no_retries=True,no_training=True,no_historical_outputs_modified=True,
        manual_visual_review='pending',video_decode_validation='separate videos/<case>/validation_report.json')
    video.write_new(out/'validation_report.json',result)
    print(json.dumps(result,indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare','capture','worker','summarize','validate'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', help='GPU UUID explicitly allocated by the user')
    parser.add_argument('--arm', choices=video.ARMS)
    args = parser.parse_args()
    out = args.output.resolve()
    if args.stage == 'prepare':
        if not args.device: parser.error('--device required')
        prepare(out,args.device)
    elif args.stage == 'capture': capture(out)
    elif args.stage == 'summarize': summarize(out)
    elif args.stage == 'validate': validate(out)
    else:
        if not args.arm: parser.error('--arm required')
        worker(out,args.arm)


if __name__ == '__main__': main()
