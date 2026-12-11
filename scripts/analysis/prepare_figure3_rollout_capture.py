#!/usr/bin/env python3
"""CPU-only recovery audit and immutable six-pair Figure 3 capture lock."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import copy
import csv
from datetime import datetime, timezone
import hashlib
import html
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace

import numpy as np
import yaml

from scripts.analysis import prepare_figure3_candidates as previous

ROOT = Path(__file__).resolve().parents[2]
METHODS = ('imagewam', 'geoeffect')
SELECTION_SEED = 20260913
DIRS = ('resolved_configs', 'historical_records', 'videos', 'raw_frames',
        'contact_sheets', 'figure3_candidates', 'logs')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def selected_candidates(pool):
    """Metadata only; retain one non-camera main case and both reference types."""
    selected = []
    quotas = [('effect_only_success', True)] * 3 + [
        ('effect_only_success', False), ('both_success', True), ('image_only_success', True)]
    for group, camera in quotas:
        used = {(x['suite'], x['config_id']) for x in selected}
        counts = Counter((x['suite'], x['original_task_id']) for x in selected)
        eligible = [r for r in pool if r.get('formal_eligible') and
                    r['outcome_group'] == group and (r['axis'] == 'Camera Viewpoints') == camera
                    and (r['suite'], r['config_id']) not in used
                    and counts[r['suite'], r['original_task_id']] < 2]
        if not eligible:
            continue
        key = lambda r: (sum(x['suite'] == r['suite'] for x in selected),
                         counts[r['suite'], r['original_task_id']], r['case_id'])
        selected.append(copy.deepcopy(min(eligible, key=key)))
    return selected


def load_function(path, name, namespace):
    """Reuse a pure source function without importing its simulator/model module."""
    tree = ast.parse(Path(path).read_text())
    matches = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(matches) != 1:
        raise ValueError(f'Expected one {name} in {path}')
    node = copy.deepcopy(matches[0]); node.decorator_list = []
    code = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(code), str(path), 'exec'), namespace)
    return namespace[name]


def current_initial_identity(case):
    import torch
    benchmark = ROOT / 'third_party/LIBERO-plus/libero/libero/benchmark/__init__.py'
    runtime_path = ROOT / 'configs/eval/libero_plus_runtime/config.yaml'
    runtime = yaml.safe_load(runtime_path.read_text())
    paths = []

    class StateReader:
        @staticmethod
        def load(path, **kwargs):
            paths.append(str(path))
            return torch.load(path, map_location='cpu', **kwargs)

    namespace = dict(torch=StateReader, os=os, re=re,
                     get_libero_path=lambda key: runtime[key])
    get_states = load_function(benchmark, 'get_task_init_states', namespace)
    name = case['config_name']
    task = SimpleNamespace(init_states_file=name + '.pruned_init', problem_folder=case['suite'])
    states = get_states(SimpleNamespace(tasks=[task]), 0)
    state = np.asarray(states[case['trial']])
    fingerprinter = load_function(ROOT / 'experiments/libero/eval_libero_single.py',
                                  'fingerprint_initial_state', dict(np=np, hashlib=hashlib, json=json))
    fingerprint = fingerprinter(state)
    language = load_function(benchmark, 'grab_language_from_filename', {})
    instruction = language(case['suite'], name + '.bddl')


    bddl_name = name
    perturbation = {}
    if '_view_' in name and '_initstate_' in name:
        bddl_name, suffix = name.split('_view_')
        angle, init = suffix.split('_initstate_')
        robot_init, sep, noise = init.partition('_noise_')
        h, v, scale, end_rot, end_vertical = angle.split('_')
        perturbation = dict(horizon_view=int(h), vertical_view=int(v), scale_factor=int(scale)/100,
                            end_point_rot=int(end_rot), end_point_vertical=int(end_vertical),
                            robot_init_state=int(robot_init), noise=int(noise) if sep else 0)
    bddl = Path(runtime['bddl_files']) / case['suite'] / (bddl_name + '.bddl')
    if not bddl.is_file():
        raise FileNotFoundError(bddl)
    task_map_tree = ast.parse((benchmark.parent / 'libero_suite_task_map.py').read_text())
    mapping = next(ast.literal_eval(n.value) for n in task_map_tree.body
                   if isinstance(n, ast.Assign) and any(getattr(t, 'id', None) == 'libero_task_map' for t in n.targets))
    if mapping[case['suite']][case['config_id']] != name:
        raise ValueError('Current task map differs from historical classification')
    if fingerprint != case['initial_state_fingerprint'] or instruction != case['instruction']:
        raise ValueError('Initial state or instruction does not match the locked historical record')
    return dict(status='CPU_identity_match', initial_state_file=paths[0], trial=case['trial'],
                state_shape=list(state.shape), state_dtype=str(state.dtype), fingerprint=fingerprint,
                instruction=instruction, bddl_file=str(bddl), benchmark_source=str(benchmark),
                runtime_perturbation=perturbation,
                perturbation_parser_source=str(ROOT/'third_party/LIBERO-plus/libero/libero/envs/env_wrapper.py'),
                runtime_config=str(runtime_path), simulator_started=False,
                actual_start_rgb_match='pending_resource_allocated_pilot',
                limitation='Input-state fingerprint matches; post-reset simulator state/RGB not yet rendered')


def config_diff(a, b, prefix=''):
    if isinstance(a, dict) and isinstance(b, dict):
        result = []
        for key in sorted(set(a) | set(b)):
            result.extend(config_diff(a.get(key), b.get(key), f'{prefix}.{key}' if prefix else key))
        return result
    return [] if a == b else [dict(field=prefix, historical=a, capture=b)]


def recovery_arm(case, method, output):
    arm = case['arms'][method]
    source = Path(arm['source_result'])
    raw = read(source)
    duplicates = sorted(source.parent.glob(f'gpu*_task{case["config_id"]}_results.json'))
    if duplicates != [source]:
        raise ValueError(f'Duplicate/missing source for {case["case_id"]}/{method}: {duplicates}')
    if previous.outcome(raw, case['trial']) != arm['success']:
        raise ValueError('Historical outcome changed since previous inventory')
    for key, expected in [('task_suite', case['suite']), ('task_id', case['config_id']),
                          ('evaluation_seed', case['evaluation_seed']), ('task_description', case['instruction']),
                          ('checkpoint_fingerprint', arm['checkpoint_fingerprint'])]:
        if raw.get(key) != expected:
            raise ValueError(f'Historical identity changed: {key}')
    if raw['initial_state_fingerprints'][raw['trial_ids'].index(case['trial'])] != case['initial_state_fingerprint']:
        raise ValueError('Initial-state fingerprint changed')
    configs = list(source.parent.glob(f'eval_config_gpu*_task{case["config_id"]}.yaml'))
    if len(configs) != 1:
        raise ValueError('Ambiguous or missing per-task resolved config')
    config = yaml.safe_load(configs[0].read_text())
    cp = previous.checkpoint_info(config['ckpt'])
    if cp.get('status') != 'verified' or cp.get('method') != method or cp.get('training_seed') != 42 or cp.get('checkpoint_step') != 34720:
        raise ValueError('Checkpoint/run provenance does not match the main comparison')
    if not previous.same_path(config['ckpt'], arm['checkpoint']):
        raise ValueError('Checkpoint mismatch')
    if config['model_effective'] != arm['model']:
        raise ValueError('Per-task effective inference model mismatch')
    e = config['EVALUATION']
    if any(e.get(k) != arm['protocol'][k] for k in previous.PROTOCOL_KEYS):
        raise ValueError('Per-task inference protocol mismatch')

    payload_extensions = {'.mp4', '.avi', '.mov', '.png', '.jpg', '.jpeg', '.npz', '.npy', '.h5', '.hdf5', '.pkl'}
    files = [p for p in source.parent.rglob('*') if p.is_file() and p.suffix.lower() in payload_extensions]
    embedded = {k: raw.get(k) for k in ['rollout_videos', 'frames', 'rgb', 'states', 'sim_states',
                'executed_actions', 'episode_action_traces', 'episode_target3d_traces'] if raw.get(k)}
    if files or embedded:

        recovery = 'needs_manual_payload_identity_audit'
    else:
        recovery = 'R3'
    record_dir = output / 'historical_records' / case['case_id'] / method
    record_dir.mkdir(parents=True)
    write(record_dir / 'results.json', raw)
    (record_dir / 'eval_config.yaml').write_text(configs[0].read_text())
    child = copy.deepcopy(config)
    child['output_dir'] = str(output / 'formal_capture_results' / case['case_id'] / method)
    child['EVALUATION']['output_dir'] = child['output_dir']
    child['EVALUATION']['task_chunk_file'] = None
    child['gpu_id'] = 0  
    child['model_overrides_path'] = str(output / 'resolved_configs' / case['case_id'] / method / 'model_overrides.yaml')
    cdir = output / 'resolved_configs' / case['case_id'] / method
    cdir.mkdir(parents=True)
    (cdir / 'model_overrides.yaml').write_text(yaml.safe_dump(arm['model'], sort_keys=False))
    (cdir / 'capture.yaml').write_text(yaml.safe_dump(child, sort_keys=False))
    differences = config_diff(config, child)
    write(cdir / 'config_diff.json', differences)
    allowed = {'output_dir', 'EVALUATION.output_dir', 'EVALUATION.task_chunk_file', 'gpu_id', 'model_overrides_path'}
    if not {d['field'] for d in differences} <= allowed:
        raise ValueError('Unexpected capture config change')
    return dict(method=method, recovery_type=recovery, source_result=str(source), source_config=str(configs[0]),
                capture_config=str(cdir / 'capture.yaml'), checkpoint=cp, recorded_fingerprint=arm['checkpoint_fingerprint'],
                source_keys=list(raw), exact_scope=str(source.parent), unlinked_payload_files=[str(p) for p in files],
                embedded_payload_keys=list(embedded), save_rollout_video=raw.get('save_rollout_video'),
                save_action_trace=e['target3d_runtime'].get('save_action_trace'),
                save_trace=e['target3d_runtime'].get('save_trace'),
                R0='no RGB sequence/video found' if not files and not embedded else 'requires audit',
                R1='no recorded sequence of full simulator states',
                R2='no actual env.step action sequence; initial-state file alone is insufficient',
                R3='new matched capture required; historical simulator/evaluator version unknown',
                config_differences=differences, large_checkpoint_hash_computed=False)


def prepare(source, output):
    source, output = source.resolve(), output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Refusing nonempty output: {output}')
    output.mkdir(parents=True, exist_ok=True)
    for name in DIRS:
        (output / name).mkdir()
    source_manifest = read(source / 'source_manifest.json')
    inventory = read(source / 'inventory.json')['B']
    by_id = {r['case_id']: r for r in inventory}
    with (source / 'candidates_B.csv').open() as stream:
        pool = [by_id[r['case_id']] for r in csv.DictReader(stream)]
    selected = selected_candidates(pool)
    rules = dict(selection_seed=SELECTION_SEED, randomness_used=False,
                 pool='previous 24 B log candidates; no expanded A/B screening',
                 source=str(source), metadata_order=['verified identity', 'historical category quota',
                 '3 camera + 1 noncamera positive; camera references', 'least represented suite',
                 'least represented original task', 'stable case_id'], max_pairs=6, max_per_original_task=2,
                 max_per_perturbation_across_seeds=1, quotas={'effect_only_success': 4, 'both_success': 1, 'image_only_success': 1},
                 post_hoc=True, candidate_success_fraction_is_not_performance=True,
                 first_pair_is_pilot=True, continue_only_after_technical_and_visual_pilot_acceptance=True,
                 retry_policy='No automatic retries. Any reserved/started arm is not automatically rerunnable.')
    write(output / 'selection_rules.json', rules)
    for order, case in enumerate(selected):
        if previous.pair_b(case['arms']['imagewam'], case['arms']['geoeffect']):
            raise ValueError(f'Invalid pairing: {case["case_id"]}')
        case['locked_order'] = order
        case['pilot'] = order == 0
        case['benchmark'] = 'LIBERO-Plus'
        case['recovery_audit'] = {m: recovery_arm(case, m, output) for m in METHODS}
        try:
            case['current_identity'] = current_initial_identity(case)
        except Exception as exc:
            case['current_identity'] = dict(status='blocked', reason=f'{type(exc).__name__}: {exc}')
        case['new_capture_outcomes'] = {m: None for m in METHODS}
        case['capture_status'] = 'awaiting_explicit_resource_allocation'
    write(output / 'locked_candidates.json', dict(locked_at=datetime.now(timezone.utc).isoformat(),
         source_inventory=str(source / 'inventory.json'), selection_rules='selection_rules.json', candidates=selected))
    write(output / 'budget_ledger.json', dict(hard_episode_limit=12, max_pairs=6, attempts=[],
         spent=0, remaining=12, auto_retry=False, allocation=None,
         count_policy='Reserve durably before environment/model attempt; interrupted reservations remain spent'))
    (output / 'capture_manifest.jsonl').write_text('')
    historical_rows = [dict(case_id=r['case_id'], historical_imagewam_success=r['imagewam_success'],
        historical_effectwam_success=r['geoeffect_success'], captured_imagewam_success=None,
        captured_effectwam_success=None, historical_category=r['outcome_group'],
        historical_category_reproduced=None, recovery_type='R3' if all(a['recovery_type']=='R3' for a in r['recovery_audit'].values()) else 'audit_needed',
        status=r['capture_status']) for r in selected]
    previous.write_csv(output / 'historical_vs_captured.csv', historical_rows)
    audit = ['# Historical B recovery audit', '', 'No A screening expanded. No renderer, model or rollout started.', '',
             'Historical log counts (not a newly selected performance estimate):',
             json.dumps(source_manifest['B']['by_seed'], indent=2), '',
             'Duplicate rule: ambiguous duplicate/retry records are excluded; no success-based retry selection.', '',
             '## Recovery and provenance', '',
             'Only the exact selected result suite directories were searched for RGB/video/state/action payloads. '
             'Small benchmark initial-state files were read on CPU using source-extracted existing loader code; '
             'this does not recover a trajectory or certify historical simulator binaries.', '']
    for r in selected:
        audit += [f'### {r["case_id"]}', '', f'{r["task"]}; {r["axis"]}; historical category={r["outcome_group"]}',
                  f'Current task/instruction/initial-state audit: {r["current_identity"]["status"]}', '']
        for m, a in r['recovery_audit'].items():
            audit += [f'- {m}: {a["recovery_type"]}; raw={a["source_result"]}; '
                      f'video={a["save_rollout_video"]}, action_trace={a["save_action_trace"]}, state_trace={a["save_trace"]}; '
                      f'payload files={len(a["unlinked_payload_files"])}.']
        audit += ['']
    audit += ['## Runtime issues that must be checked at pilot', '',
              '- Current LIBERO-Plus ControlEnv.reset contains a retry loop with a finally/continue; recorder must disable only that retry behavior in-process, leaving the normal reset and observation postprocessing intact.',
              '- Benchmark module construction consumes Python RNG at import. Use one fresh worker at a time for each method, with the original evaluator reseeding; do not inherit the preceding method RNG.',
              '- Formal historical videos would contain pre-action images only and omit the final post-action image. Use env.step observation interception to preserve every post-step frame including the terminal frame.',
              '- Native obs are saved unmodified; previews apply the same evaluator 180-degree orientation correction to both cameras/methods.',
              '- Exact historical simulator/evaluator binaries are unknown. New results must be labeled current-environment matched visualizations, never historical videos.',
              '- No GPU allocation for this task has been supplied. Device visibility is not authorization. No queue was changed.', '']
    (output / 'recovery_audit.md').write_text('\n'.join(audit))
    validation = dict(candidate_count=len(selected), historical_category_counts=dict(Counter(r['outcome_group'] for r in selected)),
        recovery_counts=dict(Counter(a['recovery_type'] for r in selected for a in r['recovery_audit'].values())),
        original_task_count=len({(r['suite'], r['original_task_id']) for r in selected}),
        max_original_task_count=max(Counter((r['suite'],r['original_task_id']) for r in selected).values(), default=0),
        unique_perturbations=len({(r['suite'],r['config_id']) for r in selected})==len(selected),
        per_task_protocol_and_checkpoint_checked=True, historical_duplicates_excluded=True,
        current_initial_identity_matches=sum(r['current_identity']['status']=='CPU_identity_match' for r in selected),
        current_start_rgb_checked=False, actual_pilot_run=False, video_playback_checked=False,
        new_training=0, new_model_inference=0, new_simulator_episodes=0, new_gpu_jobs=0,
        status='OFFLINE_PREPARATION_ONLY; resource and actual pilot acceptance pending')
    write(output / 'validation_report.json', validation)
    versions = {}
    for name in ['torch', 'mujoco', 'mujoco-py', 'robosuite', 'Pillow', 'imageio', 'imageio-ffmpeg', 'omegaconf']:
        try: versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name] = 'unknown/not installed in audit interpreter'
    write(output / 'runtime_inventory.json', dict(python=os.sys.executable, packages=versions,
        gpu_allocation='not supplied', visible_gpu_is_not_allocation=True,
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        dirty_worktree=True, historical_runtime_version='unknown'))
    (output / 'pilot_report.md').write_text('# Pilot report\n\nNOT RUN: no task-specific GPU allocation supplied.\n'
        'Loading time, episode/recording time, peak resources, file sizes and historical outcome reproduction: unknown.\n'
        'Budget spent: 0 / 12. No measured ETA is available before the pilot.\n')
    (output / 'review_shortlist.md').write_text('# Review shortlist\n\nNo newly captured images exist yet. '
        'No final Figure 3 case is recommended from outcomes alone. All six locked cases, including both references, '
        'remain visible in the index. A clear comparison may support representative closed-loop behavior, '
        'not visual-action consistency, causal mechanisms, or overall improvement.\n')
    (output / 'README.md').write_text('# Figure 3: limited closed-loop capture preparation\n\n'
        'This bundle contains verified historical identities and locked recording inputs, **not videos**.\n'
        'No A screening, rendering, inference, episode or queue submission was performed.\n\n'
        'The 6 pairs are selected post hoc from the previous 24 B candidates: 4 EffectWAM-only historical successes, '
        '1 both-success and 1 reverse reference. Sources and all known ambiguities are retained.\n\n'
        'Budget: 12 reserved attempts maximum, no automatic retries. First pair is the pilot. '
        'No later pair may run until its technical checks and visual review pass. '
        'Resource allocation is still required; a visible or idle GPU is insufficient.\n\n'
        'See recovery_audit.md, locked_candidates.json, selection_rules.json, pilot_report.md and validation_report.json.\n')
    rows = ''.join('<tr><td>'+html.escape(r['case_id'])+'</td><td>'+html.escape(r['task'])+'</td><td>'+html.escape(r['axis'])+
        '</td><td>'+r['outcome_group']+'</td><td>'+r['current_identity']['status']+'</td><td>R3 / 未补录</td></tr>' for r in selected)
    (output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Figure 3 — locked capture plan</title>'
        '<style>body{font:16px sans-serif;max-width:1400px;margin:32px}td,th{padding:10px;border:1px solid #bbb}table{border-collapse:collapse}code{overflow-wrap:anywhere}</style>'
        '<h1>Figure 3：已锁定的闭环补录候选</h1><p>尚未补录，没有视频或关键帧。12 次预算全部保留；等待本任务资源分配。历史胜负不保证复现。</p>'
        '<p><a href="recovery_audit.md">恢复审计</a> · <a href="locked_candidates.json">来源与候选</a> · '
        '<a href="budget_ledger.json">预算</a> · <a href="pilot_report.md">试录状态</a> · <a href="validation_report.json">验证</a></p>'
        '<table><tr><th>Case ID</th><th>Task</th><th>Axis</th><th>Historical category</th><th>Current identity</th><th>Assets</th></tr>'+rows+'</table>')
    for name in ('videos', 'contact_sheets', 'figure3_candidates'):
        (output / name / 'README.md').write_text('No captured assets yet. Awaiting resource allocation and a verified pilot.\n')
    print(json.dumps(dict(output=str(output), **validation), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)
