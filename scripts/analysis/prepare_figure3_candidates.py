#!/usr/bin/env python3
"""Offline Figure 3 asset inventory, conservative pairing and lossless gallery."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from functools import lru_cache
import html
import json
import math
import os
from pathlib import Path
import random
import shutil
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import yaml

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / 'artifacts/future_action_targeted_replay/v2_phase_balanced/full320_r3'
TABLE = ROOT / 'artifacts/reports/libero_completed_seeds42_43_44_20260906/overall.csv'
HISTORICAL = 'libero_spatial__task05__active_manipulation__s1'
ARMS = ('imagewam', 'geoeffect')
LABELS = {'imagewam': 'ImageWAM', 'geoeffect': 'EffectWAM (GeoEffect V1)'}
CAMERAS = ('agentview', 'robot0_eye_in_hand')
IMAGE_TYPES = {'current': 'current.png', 'predicted': 'predicted_future.png',
               'executed': 'executed_endpoint.png', 'demo': 'demo_future.png'}
RUNS = {
    'imagewam': '/data/user/gae_wam/ImageWAM/runs/libero-imagewam-paper-repro-e10-seed42-r1',
    'geoeffect': '/data/user/gae_wam/ImageWAM/runs/libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1',
}
PROTOCOL_KEYS = ('num_trials', 'trial_start', 'num_steps_wait', 'replan_steps',
    'binarize_gripper', 'use_action_ensembler', 'action_horizon', 'num_inference_steps',
    'sigma_shift', 'text_cfg_scale', 'negative_prompt', 'rand_device', 'tiled',
    'mask_provider', 'action_mode', 'target3d_runtime')
GROUPS = ('both_success', 'effect_only_success', 'image_only_success', 'both_failure')


def read_json(path):
    return json.loads(Path(path).read_text())


def safe(value):
    if isinstance(value, Path): return str(value)
    if isinstance(value, dict): return {k: safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [safe(v) for v in value]
    if isinstance(value, np.generic): return safe(value.item())
    if isinstance(value, float) and not math.isfinite(value): return None
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(safe(value), indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def write_csv(path, rows, default_fields=('case_id', 'status')):
    fields = list(dict.fromkeys(k for row in rows for k in row)) or list(default_fields)
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(safe(v), ensure_ascii=False) if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})


def finite(value):
    try: return float(value) if math.isfinite(float(value)) else None
    except (TypeError, ValueError): return None


def same_path(a, b):
    return bool(a and b and Path(a).resolve() == Path(b).resolve())


@lru_cache(None)
def checkpoint_info(checkpoint):
    p = Path(checkpoint)
    if len(p.parents) < 3: return {'status': 'unknown', 'training_seed': None}
    run = p.parents[2]
    config = run/'config.yaml'
    if not config.is_file(): return {'status': 'unknown', 'training_seed': None, 'run': str(run)}
    c = yaml.safe_load(config.read_text())
    method = next((m for m, r in RUNS.items() if same_path(run, r)), None)
    g = c.get('model', {}).get('geometric_effect', {})
    recipe_ok = (method == 'imagewam' and not g.get('enabled', False)) or (
        method == 'geoeffect' and g.get('enabled') and g.get('teacher', {}).get('enable_3d')
        and g.get('alignment', {}).get('agreement_weight') == .5)
    return dict(status='verified' if recipe_ok and p.name == 'step_034720.pt' and c.get('seed') == 42 else 'unknown',
        method=method, checkpoint=str(p), run=str(run), training_seed=c.get('seed'),
        checkpoint_step=34720 if p.name == 'step_034720.pt' else None,
        training_config=str(config), checkpoint_hash_computed=False,
        code_version='unknown; historical checkpoint identity reused from run/config and existing audit')


def prediction_evidence():
    """Trace producer semantics without executing/importing the producer."""
    helper = ROOT/'src/gae_wam/diagnostics/future_action.py'
    model = ROOT/'src/gae_wam/models/backbones/imagewam.py'
    replay = ROOT/'scripts/analysis/run_future_action_targeted_replay.py'
    try:
        a, b, c = helper.read_text(), model.read_text(), replay.read_text()
        tree = ast.parse(b)
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'infer_video_flux2')
        body = ast.get_source_segment(b, fn)
        verified = ('infer_action_and_endpoint(model, infer_kwargs)' in c
            and 'model.infer_video_flux2(**video_kwargs)' in a
            and '_sample_flux2_inference_noise(' in body
            and 'build_inference_schedule(' in body
            and not any(x.arg in ('target_latent', 'future_image', 'target_image') for x in fn.args.args))
    except (OSError, StopIteration, SyntaxError): verified = False
    return dict(mode='full_sample_from_noise' if verified else 'unknown',
        verification='producer source trace; not an assertion of byte-identical historical runtime',
        evidence=[str(replay), str(helper), str(model)], historical_source_snapshot='unknown',
        detail='Independent infer_action then infer_video_flux2; current RGB/text/proprio only, noise initialization and multi-step schedule. Demo endpoint is replayed separately after inference. Not teacher-conditioned one-step reconstruction.')


def compare_a_records(left, right):
    problems = []
    required = ('identity_id', 'base_suite', 'base_task_index', 'demo_episode_index',
        'demo_frame_index', 'demo_endpoint_frame_index', 'temporal_horizon', 'phase',
        'phase_slot', 'initial_state_index', 'diagnostic_state', 'primary_target_instance')
    for field in required:
        a, b = left.get('identity', {}).get(field), right.get('identity', {}).get(field)
        if a is None or b is None: problems.append('unknown_identity:'+field)
        elif a != b: problems.append('identity_mismatch:'+field)
    for field in ('task_language', 'target_instance', 'temporal_horizon', 'object_pose_before'):
        if left.get(field) is None or left.get(field) != right.get(field): problems.append('snapshot_mismatch:'+field)
    for field in ['_evaluation_seed','_inference_steps']:
        if left.get(field) is None or left.get(field)!=right.get(field):problems.append('inference_identity_mismatch:'+field)
    for arm, r in zip(ARMS, (left, right)):
        if r.get('arm') != arm: problems.append('method_mismatch:'+arm)
        info = checkpoint_info(r.get('checkpoint', 'unknown'))
        if info['status'] != 'verified' or info.get('method') != arm: problems.append('checkpoint_unknown_or_wrong:'+arm)
        for key in ('snapshot_restore_max_abs_state_error', 'snapshot_restore_max_abs_rgb_error',
                    'open_loop_repeat_max_abs_state_error', 'open_loop_repeat_max_abs_rgb_error'):
            if r.get(key) != 0: problems.append('snapshot_contract:'+arm+':'+key)
        i = r.get('identity', {})
        if i.get('demo_endpoint_frame_index', -1)-i.get('demo_frame_index', -1) != r.get('temporal_horizon'):
            problems.append('horizon_mismatch:'+arm)
    return problems


def inventory_a(root, missing, evidence):
    index_path = root/'replay_index.json'
    if not index_path.is_file():
        missing.append(dict(case_id='A', reason='missing_audit_index', source=str(index_path)))
        return [], {'missing_root': str(root)}
    index = read_json(index_path)
    manifest = read_json(index['manifest']) if Path(index.get('manifest', '')).is_file() else {}
    frozen = {r['identity_id']: r for r in manifest.get('full_primary', [])}
    csv_path = root/'formal_analysis/paired_identity_metrics.csv'
    pairs = {r['identity_id']: r for r in csv.DictReader(csv_path.open())} if csv_path.is_file() else {}
    qualitative_path = root/'formal_analysis/qualitative_cases.json'
    historical = read_json(qualitative_path) if qualitative_path.is_file() else {}
    groups = defaultdict(list)
    for group, entries in historical.items():
        for e in entries: groups[e['identity_id']].append(group)
    indexed = defaultdict(list)
    for r in index.get('records', []): indexed[(r['identity']['identity_id'], r['arm'])].append(r)
    ids = sorted(set(pairs) | set(frozen) | {k[0] for k in indexed})
    results = []
    configs = {}
    for identity in ids:
        problems, records, assets, metrics, masks, cp = [], {}, {}, {}, {}, {}
        for arm in ARMS:
            run = root/'runs'/arm/identity
            record_path = run/'record.json'
            if not record_path.is_file():
                problems.append('missing_record:'+arm);continue
            r = read_json(record_path);records[arm]=r
            if len(indexed[(identity,arm)]) != 1: problems.append('ambiguous_index:'+arm)
            elif any(indexed[(identity,arm)][0].get(k) != r.get(k) for k in ['identity','checkpoint','paths']):
                problems.append('record_index_mismatch:'+arm)
            if frozen.get(identity) != r.get('identity'): problems.append('sampling_manifest_mismatch:'+arm)
            info = checkpoint_info(r.get('checkpoint','unknown'));cp[arm]=info
            config_path = r.get('config_path')
            if config_path and Path(config_path).is_file():
                if config_path not in configs: configs[config_path]=yaml.safe_load(Path(config_path).read_text())
                config = configs[config_path]
                if not same_path(config.get('ckpt'), r.get('checkpoint')): problems.append('config_checkpoint_mismatch:'+arm)
                images = config.get('data',{}).get('train',{}).get('processor',{}).get('shape_meta',{}).get('images',[])
                if [i['key'] for i in images] != ['image','wrist_image']: problems.append('unknown_camera_layout:'+arm)
                if config.get('EVALUATION',{}).get('action_horizon') != r.get('temporal_horizon'): problems.append('config_horizon_mismatch:'+arm)
            else: config={};problems.append('unknown_config:'+arm)
            r['_evaluation_seed']=config.get('seed')
            r['_inference_steps']=config.get('EVALUATION',{}).get('num_inference_steps')
            r['_checkpoint_fingerprint']=config.get('EVALUATION',{}).get('checkpoint_fingerprint')
            r['_source_record']=str(record_path)
            assets[arm]={}
            for kind, fallback in IMAGE_TYPES.items():
                key = {'predicted':'predicted_future','executed':'executed_endpoint','demo':'demo_future'}.get(kind,kind)
                name = r.get('paths',{}).get(key)
                p=run/name if name else run/fallback
                assets[arm][kind]=str(p)
                if not name or not p.is_file():
                    problems.append('missing_image:'+arm+':'+kind)
                    missing.append(dict(case_id=identity,package='A',method=arm,asset_type=kind,source=str(p),reason='missing_asset'))
            metrics[arm]=read_json(run/'metrics.json') if (run/'metrics.json').is_file() else {}
            diag=read_json(run/'mask_diagnostics.json') if (run/'mask_diagnostics.json').is_file() else {}
            masks[arm]={k:diag.get(k) for k in ['current_valid','predicted_valid','current_oracle_iou_by_view','current_confidence','predicted_confidence']}
            masks[arm]['oracle_path']=str(run/'oracle_masks.npz')
            masks[arm]['sam_path']=str(run/'sam3_masks.npz')
        if len(records)==2:
            problems+=compare_a_records(records['imagewam'],records['geoeffect'])
            if records['imagewam']['_evaluation_seed'] is None or records['imagewam']['_evaluation_seed'] != records['geoeffect']['_evaluation_seed']:
                problems.append('evaluation_seed_mismatch_or_unknown')
            if not any(x.startswith('missing_image') for x in problems):
                for kind in ['current','demo']:
                    with Image.open(assets['imagewam'][kind]) as a, Image.open(assets['geoeffect'][kind]) as b:
                        if a.size != (448,224) or b.size != a.size or not np.array_equal(np.asarray(a),np.asarray(b)):
                            problems.append('paired_common_image_mismatch:'+kind)
        i=next(iter(records.values()),{}).get('identity',frozen.get(identity,{}))
        gains={}
        for metric in ['visual','action','closure']:
            key=f'e_{metric}_2d';a=finite(metrics.get('imagewam',{}).get(key));b=finite(metrics.get('geoeffect',{}).get(key))
            gains[metric+'_gain']=a-b if a is not None and b is not None else None
            old=pairs.get(identity,{})
            for arm,val in [('imagewam',a),('geoeffect',b)]:
                v=finite(old.get(arm+'_'+key))
                if v is not None and (val is None or abs(v-val)>1e-10): problems.append('csv_metric_mismatch:'+arm+':'+key)
        joint=[]
        for arm in ARMS:
            d=masks.get(arm,{})
            joint.append([bool(a and b) for a,b in zip(d.get('current_valid') or [],d.get('predicted_valid') or [])])
        motion=finite(i.get('selection_signals',{}).get('demo_horizon_effect_magnitude_m'))
        warnings=[]
        if not (len(joint[0])==2 and len(joint[1])==2 and joint[0][0] and joint[1][0]):warnings.append('external_camera_predicted_mask_invalid_in_at_least_one_arm')
        if joint[0]!=joint[1]:warnings.append('metric_valid_view_support_differs_between_methods')
        if evidence['mode']=='unknown':problems.append('prediction_mode_unknown')
        row=dict(case_id=identity,package='A',task=i.get('base_task_name'),suite=i.get('base_suite'),original_task_id=i.get('base_task_index'),
            phase=i.get('phase'),snapshot=identity,serialized_snapshot_file=None,episode=i.get('demo_episode_index'),trial=None,
            initial_state_index=i.get('initial_state_index'),frame=i.get('demo_frame_index'),endpoint_frame=i.get('demo_endpoint_frame_index'),
            horizon=i.get('temporal_horizon'),evaluation_seed=records.get('imagewam',{}).get('_evaluation_seed'),
            target=i.get('primary_target_instance'),demo_motion_m=motion,motion_filter_pass=motion is not None and motion>.002,
            prediction_mode=evidence['mode'],prediction_mode_evidence=evidence,checkpoint_info=cp,records=records,assets=assets,
            metrics=metrics,masks=masks,historical_groups=groups[identity],warnings=warnings,problems=sorted(set(problems)),
            source_status='verified_record_pair' if not problems else 'quarantine',formal_eligible=not problems,
            external_metric_supported=not warnings,success=None,success_source=None,**gains)
        results.append(row)
    meta={k:v for k,v in index.items() if k!='records'}
    meta.update(metric_definition='Existing confidence-weighted L1 distances of [du,dv,dlogA] over intersecting valid views; weights=min(left,right); zero valid weight => unavailable. E_visual: visual vs demo; E_action: executed vs demo; E_closure: visual vs executed. Not network self-reported loss.',
        metric_source=str(ROOT/'src/gae_wam/diagnostics/effect_consistency.py'), paired_metrics_source=str(csv_path),
        warning='Different valid views/confidence can change metric comparability. No high-confidence V1 3D ranking. Demo endpoint is a replayed demonstration action chunk, not necessarily original dataset RGB.',
        historical_qualitative_source=str(qualitative_path),prediction_evidence=evidence)
    return results,meta


def diversified(rows, limit, max_per_task, *, across_seeds=False):
    selected=[];tasks=Counter();instances=set()
    for row in rows:
        task=(row['suite'],row['original_task_id'])
        instance=(task,row.get('config_id'),row.get('trial'))
        if tasks[task]>=max_per_task or (across_seeds and instance in instances):continue
        selected.append(row);tasks[task]+=1;instances.add(instance)
        if len(selected)>=limit:break
    return selected if limit else []


def select_a(rows, top_k, reference_k, max_per_task):
    usable=[r for r in rows if r['formal_eligible'] and r['visual_gain'] is not None]
    preferred=[r for r in usable if r['phase'] in ['active_manipulation','placement_late_effect'] and r['motion_filter_pass'] and r['external_metric_supported']]
    positive=sorted([r for r in preferred if r['visual_gain']>0],key=lambda r:(-r['visual_gain'],r['case_id']))
    chosen=diversified(positive,top_k,max_per_task)
    output=[dict(r,selection_group='improvement') for r in chosen];used={r['case_id'] for r in output}
    references=[]
    historical=next((r for r in usable if r['case_id']==HISTORICAL and r['case_id'] not in used),None)
    if historical and reference_k:references.append(dict(historical,selection_group='historical_requested_mask_risk'))
    reverse=sorted([r for r in preferred if r['visual_gain']<0 and r['case_id'] not in used],key=lambda r:(r['visual_gain'],r['case_id']))
    neutral=sorted([r for r in preferred if r['case_id'] not in used],key=lambda r:(abs(r['visual_gain']),r['case_id']))
    for pool,group,quota in [(reverse,'reverse_reference',2),(neutral,'near_tie_reference',reference_k)]:
        for r in diversified(pool,quota,max_per_task):
            if len(references)>=reference_k:break
            if r['case_id'] not in {x['case_id'] for x in references}:references.append(dict(r,selection_group=group))
    return output+references[:reference_k]


def task_map():
    p=ROOT/'third_party/LIBERO/libero/libero/benchmark/libero_suite_task_map.py'
    tree=ast.parse(p.read_text())
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(getattr(t,'id',None)=='libero_task_map' for t in n.targets))


def eval_sources(roots):
    table=list(csv.DictReader(TABLE.open()));sources=[]
    chosen=[r for r in table if r['benchmark']=='LIBERO-Plus' and r['method'] in ['ImageWAM','2D+3D'] and int(r['evaluation_seed']) in [42,43,44]]
    known={str(Path(r['summary']).parent.resolve()):r for r in chosen}
    paths=[Path(p) for p in roots] if roots else [Path(r['summary']).parent for r in chosen]
    for p in paths:
        item=known.get(str(p.resolve()))
        if item is None: sources.append(dict(root=str(p),status='quarantine',reason='not_in_audited_formal_result_table'));continue
        summary=read_json(p/'summary.json');manager=yaml.safe_load((p/'manager_config.yaml').read_text())
        model=yaml.safe_load((p/'model_overrides.yaml').read_text());cp=checkpoint_info(summary.get('ckpt','unknown'))
        method='imagewam' if item['method']=='ImageWAM' else 'geoeffect'
        e=manager['EVALUATION'];protocol={k:e.get(k) for k in PROTOCOL_KEYS}

        if protocol['num_inference_steps']=='${eval_num_inference_steps}':
            protocol['num_inference_steps']=manager.get('eval_num_inference_steps')
        if isinstance(protocol.get('target3d_runtime'),dict):
            runtime=dict(protocol['target3d_runtime'])
            if runtime.get('perturbation_seed')=='${seed}':runtime['perturbation_seed']=manager.get('seed')
            protocol['target3d_runtime']=runtime
        protocol_known=protocol['num_inference_steps'] is not None and '${' not in json.dumps(protocol)
        sources.append(dict(root=str(p),method=method,status='verified' if protocol_known and cp['status']=='verified' and cp.get('method')==method and same_path(manager.get('ckpt'),summary.get('ckpt')) else 'quarantine',
            evaluation_seed=int(item['evaluation_seed']),checkpoint_info=cp,checkpoint=summary['ckpt'],protocol=protocol,model=model,
            expected_N=int(item['episodes']),expected_S=int(item['successes']),save_rollout_video=e.get('save_rollout_video'),
            expected_checkpoint_fingerprint=e.get('checkpoint_fingerprint'),
            summary_source=str(p/'summary.json'),config_source=str(p/'manager_config.yaml'),historical_simulator_binary_version='unknown',historical_evaluator_snapshot='unknown'))
    return sources


def outcome(record, trial):
    ids=record.get('trial_ids');good=record.get('success_episodes');bad=record.get('failure_episodes')
    if not all(isinstance(x,list) for x in [ids,good,bad]):return None
    if len(set(ids))!=len(ids) or set(good)&set(bad) or set(good)|set(bad)!=set(ids):return None
    if len(good)!=record.get('successes') or len(ids)!=record.get('total_episodes') or trial not in ids:return None
    return trial in good


def outcome_group(i,e):
    if type(i) is not bool or type(e) is not bool:return 'unknown_outcome'
    return {(True,True):'both_success',(False,True):'effect_only_success',(True,False):'image_only_success',(False,False):'both_failure'}[i,e]


def pair_b(left,right):
    issues=[]
    for key in ['suite','original_task_id','config_id','config_name','axis','evaluation_seed','trial','initial_state_fingerprint','instruction']:
        if left.get(key) is None or right.get(key) is None:issues.append('unknown:'+key)
        elif left[key]!=right[key]:issues.append('mismatch:'+key)
    if left['source_status']!='verified' or right['source_status']!='verified':issues.append('unknown_checkpoint_or_protocol')
    if left['protocol']!=right['protocol'] or left['model']!=right['model']:issues.append('inference_protocol_mismatch')
    if left.get('success') is None or right.get('success') is None:issues.append('unknown_outcome')
    return issues


def load_b_source(source, classification, base):
    rows=[];issues=[]
    if source['status']!='verified':return rows,[source]
    root=Path(source['root']);files=sorted(root.glob('*/*_results.json'))
    counts=Counter();videos=list(root.glob('*/videos/*.mp4'))
    for p in files:
        try:r=read_json(p)
        except (ValueError,OSError) as err:issues.append(dict(source=str(p),reason=str(err)));continue
        suite=r.get('task_suite');config_id=r.get('task_id')
        try:
            label=classification[suite][config_id];name=label['name'];axis=label['category']
            matches=[i for i,n in enumerate(base[suite]) if name.lower()==n.lower() or name.lower().startswith(n.lower()+'_')]
        except (KeyError,IndexError,TypeError):issues.append(dict(source=str(p),reason='unknown_original_task_mapping'));continue
        if len(matches)!=1:issues.append(dict(source=str(p),reason='ambiguous_original_task_mapping'));continue
        original=matches[0]
        for trial in r.get('trial_ids', [None]):
            counts[(suite,config_id,trial)]+=1;index=r.get('trial_ids',[]).index(trial)
            fps=r.get('initial_state_fingerprints') or []
            fingerprint=fps[index] if index<len(fps) else None
            protocol_ok=all(r.get(k)==source['protocol'].get(k) for k in ['action_horizon','replan_steps','action_mode','mask_provider'])
            protocol_ok=protocol_ok and r.get('evaluation_seed')==source['evaluation_seed'] and r.get('checkpoint_fingerprint') is not None
            if source.get('expected_checkpoint_fingerprint'):
                protocol_ok=protocol_ok and r.get('checkpoint_fingerprint')==source['expected_checkpoint_fingerprint']

            video_link=None;video_meta=None
            links=r.get('rollout_videos',{})
            if isinstance(links,dict) and isinstance(links.get(str(trial)),dict):
                video_meta=links[str(trial)];video_link=video_meta.get('path')
                if video_link and not Path(video_link).is_absolute():video_link=str(root/video_link)
            rows.append(dict(method=source['method'],suite=suite,original_task_id=original,task=base[suite][original],
                config_id=config_id,config_name=name,axis=axis,evaluation_seed=r.get('evaluation_seed'),trial=trial,
                initial_state_fingerprint=fingerprint,instruction=r.get('task_description'),success=outcome(r,trial),
                source_result=str(p),success_source=str(p)+'#success_episodes/failure_episodes',
                checkpoint=source['checkpoint'],checkpoint_fingerprint=r.get('checkpoint_fingerprint'),
                training_seed=source['checkpoint_info']['training_seed'],protocol=source['protocol'],model=source['model'],
                source_status='verified' if protocol_ok else 'quarantine',video_path=video_link,video_metadata=video_meta,
                start_time=r.get('start_time'),duration_s=r.get('duration'),horizon=r.get('action_horizon')))
    source['raw_files']=len(files);source['video_file_count']=len(videos)
    source['unassociated_videos']=[str(p) for p in videos]
    source['duplicate_keys']=[list(k) for k,n in counts.items() if n>1]
    source['read_N']=len(rows);source['read_S']=sum(r['success'] is True for r in rows)
    source['count_regression_pass']=source['read_N']==source['expected_N'] and source['read_S']==source['expected_S']
    source['fingerprints']=sorted(set(str(r['checkpoint_fingerprint']) for r in rows))
    if not source['count_regression_pass'] or len(source['fingerprints'])!=1:
        for r in rows:r['source_status']='quarantine'
        issues.append(dict(source=str(root),reason='marginal_count_or_fingerprint_regression_failed'))
    return rows,issues


def inventory_b(sources, missing, workers):
    classification=read_json(ROOT/'third_party/LIBERO-plus/libero/libero/benchmark/task_classification.json');base=task_map()
    rows=[];issues=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for rs,es in pool.map(lambda s:load_b_source(s,classification,base),sources):rows+=rs;issues+=es
    grouped=defaultdict(lambda:defaultdict(list))
    for r in rows:grouped[(r['suite'],r['config_id'],r['evaluation_seed'],r['trial'])][r['method']].append(r)
    pairs=[];counts=defaultdict(Counter)
    for key,arms in sorted(grouped.items()):
        case_id=f'B__{key[0]}__config{key[1]:04d}__seed{key[2]}__trial{key[3]}'
        errors=[]
        if any(len(arms.get(m,[]))>1 for m in ARMS):errors.append('ambiguous_duplicate_or_retry')
        if any(len(arms.get(m,[]))==0 for m in ARMS):errors.append('missing_pair')
        if errors:
            counts[str(key[2])]['unpaired_or_ambiguous']+=1
            pairs.append(dict(case_id=case_id,package='B',formal_eligible=False,problems=errors,arms=dict(arms)))
            continue
        i,e=arms['imagewam'][0],arms['geoeffect'][0];errors+=pair_b(i,e)
        group=outcome_group(i['success'],e['success'])
        counts[str(key[2])][group if not errors else 'unpaired_or_ambiguous']+=1
        valid_video=all(a['video_path'] and Path(a['video_path']).is_file() and a['video_metadata'].get('camera') in CAMERAS for a in [i,e])
        for arm in [i,e]:
            if not arm['video_path'] or not Path(arm['video_path']).is_file():
                missing.append(dict(case_id=case_id,package='B',method=arm['method'],asset_type='closed_loop_video',source=arm['source_result'],reason='no_exact_rollout_video; formal save_rollout_video=false' if not arm['video_path'] else 'linked_video_missing'))
        pairs.append(dict(case_id=case_id,package='B',suite=i['suite'],original_task_id=i['original_task_id'],task=i['task'],
            config_id=i['config_id'],config_name=i['config_name'],axis=i['axis'],evaluation_seed=i['evaluation_seed'],trial=i['trial'],
            initial_state_fingerprint=i['initial_state_fingerprint'],instruction=i['instruction'],outcome_group=group,
            imagewam_success=i['success'],geoeffect_success=e['success'],formal_eligible=not errors,
            usable_visual_candidate=not errors and valid_video,problems=errors,arms={'imagewam':i,'geoeffect':e},phenomenon='unclear; video unavailable or not visually reviewed',
            historical_protocol_limitation='Log pairing verified; exact historical simulator/evaluator versions unknown'))
    audit=dict(by_seed={k:dict(v) for k,v in counts.items()},sources=sources,issues=issues,
        pair_count=sum(sum(v[g] for g in GROUPS) for v in counts.values()),
        four_categories_sum_check=all(sum(v[g] for g in GROUPS)+v['unpaired_or_ambiguous']==sum(v.values()) for v in counts.values()),
        duplicate_rule='Retain ambiguity and exclude duplicates; follows existing comparison audit which rejects duplicates, never selects successful retry',
        missing_videos=sum(not r.get('usable_visual_candidate',False) for r in pairs))
    return pairs,audit


def select_b(rows,top_k,reference_k,max_per_task,seed):
    usable=[r for r in rows if r.get('formal_eligible')]
    rng=random.Random(seed);order=list(sorted(r['case_id'] for r in usable));rng.shuffle(order);ties={x:i for i,x in enumerate(order)}
    key=lambda r:(not r['usable_visual_candidate'],r['axis']!='Camera Viewpoints',ties[r['case_id']])
    pool=sorted([r for r in usable if r['outcome_group']=='effect_only_success'],key=key)


    reserved=[]
    other_axes=sorted({r['axis'] for r in pool if r['axis']!='Camera Viewpoints'})
    if top_k>=len(other_axes)+1:
        for axis in other_axes:
            for row in pool:
                if row['axis']!=axis:continue
                trial=diversified(reserved+[row],top_k,max_per_task,across_seeds=True)
                if len(trial)>len(reserved):reserved=trial;break
    reserved_ids={r['case_id'] for r in reserved}
    main=diversified(reserved+[r for r in pool if r['case_id'] not in reserved_ids],top_k,max_per_task,across_seeds=True)
    main.sort(key=key)
    refs=[]
    for group in ['image_only_success','both_success']:
        pool=sorted([r for r in usable if r['outcome_group']==group],key=key)
        refs+=diversified(pool,min(2,reference_k-len(refs)),max_per_task,across_seeds=True)
    return [dict(r,selection_group='improvement' if r in main else 'reference') for r in main+refs]


def shared_roi(current_mask,demo_mask,width,height):
    mask=np.asarray(current_mask,dtype=bool)|np.asarray(demo_mask,dtype=bool)
    ys,xs=np.nonzero(mask)
    if not len(xs):return [0,0,width,height],'full_frame_no_common_target_mask'


    x0,x1=int(xs.min()),int(xs.max())+1;y0,y1=int(ys.min()),int(ys.max())+1
    pad=max(28,int(.35*max(x1-x0,y1-y0)))
    x0=max(0,x0-pad);x1=min(width,x1+pad);y0=max(0,y0-pad);y1=min(height,y1+pad)
    if (x1-x0)*(y1-y0)>.85*width*height:return [0,0,width,height],'full_frame_union_large'
    return [x0,y0,x1,y1],'union_common_current_demo_oracle_target_plus_padding; destination inferred only from demo target position, no destination segmentation'


def validate_roi(roi,w,h):
    assert len(roi)==4 and 0<=roi[0]<roi[2]<=w and 0<=roi[1]<roi[3]<=h,roi


def font(size):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',size)


def fitted(image,w,h):
    canvas=Image.new('RGB',(w,h),'white');im=image.copy();im.thumbnail((w,h),Image.Resampling.LANCZOS)

    scale=min(w/image.width,h/image.height)
    im=image.resize((max(1,round(image.width*scale)),max(1,round(image.height*scale))),Image.Resampling.LANCZOS)
    canvas.paste(im,((w-im.width)//2,(h-im.height)//2));return canvas


def render_a(case,out):
    cid=case['case_id'];exports=[];previews=[];zoom_previews=[]
    raw=out/'raw_assets'/cid;crop=out/'cropped_assets'/cid;raw.mkdir(parents=True);crop.mkdir(parents=True)
    for arm in ARMS:
        for kind,path in case['assets'][arm].items():
            dest=raw/f'{arm}__{kind}__original_stitched.png'
            shutil.copyfile(path,dest)
            dest.chmod(0o644)
    oracle=np.load(case['masks']['imagewam']['oracle_path'],allow_pickle=False)
    for view,camera in enumerate(CAMERAS):
        roi,rule=shared_roi(oracle['current'][view],oracle['demo'][view],224,224);validate_roi(roi,224,224)
        canvas=Image.new('RGB',(1440,1060),'#f7f8fa');draw=ImageDraw.Draw(canvas)
        draw.text((16,12),cid,font=font(19),fill='#101820')
        for j,line in enumerate(textwrap.wrap(str(case['task']),115)):
            draw.text((16,38+20*j),line,font=font(16),fill='#27303b')
        draw.text((16,86),f'{camera} | {"moving wrist camera" if view else "fixed external camera"} | demo frame {case["frame"]} -> {case["endpoint_frame"]} | H={case["horizon"]} | train/eval seed=42/{case["evaluation_seed"]}',font=font(16),fill='#27303b')
        draw.text((16,110),f'{case["prediction_mode"]}; separate image/action samples. No closed-loop success label.',font=font(16),fill='#27303b')
        zoom=Image.new('RGB',(1440,970),'#f7f8fa');zd=ImageDraw.Draw(zoom)
        zoom.paste(canvas.crop((0,0,1440,135)),(0,0))
        zoompath=out/'A_contact_sheets'/f'{cid}__{camera}__roi_zoom.png'
        previewpath=out/'A_contact_sheets'/f'{cid}__{camera}.png'
        titles=['Current','Predicted endpoint','Executed endpoint','Demo endpoint (replay)']
        for row,arm in enumerate(ARMS):
            y=146+row*426
            draw.text((16,y),LABELS[arm],font=font(20),fill='#101820')
            zy=144+row*388
            zd.text((16,zy),LABELS[arm]+f' | identical ROI {roi}',font=font(18),fill='#101820')
            for col,kind in enumerate(IMAGE_TYPES):
                src=Path(case['assets'][arm][kind]);im=Image.open(src).convert('RGB')
                box=[view*224,0,(view+1)*224,224];viewim=im.crop(box);roiim=viewim.crop(roi)
                rawpath=raw/f'{arm}__{kind}__{camera}.png';croppath=crop/f'{arm}__{kind}__{camera}.png'
                viewim.save(rawpath);roiim.save(croppath)
                x=16+col*356
                draw.text((x,y+27),titles[col],font=font(17),fill='#27303b')
                canvas.paste(fitted(viewim,336,252),(x,y+50))

                canvas.paste(fitted(roiim,174,104),(x,y+310))
                zd.text((x,zy+26),titles[col],font=font(16),fill='#27303b')
                zoom.paste(fitted(roiim,336,336),(x,zy+46))
                draw.text((x+180,y+314),'Shared target ROI',font=font(13),fill='#465364')
                draw.text((x+180,y+335),str(roi),font=font(11),fill='#465364')
                data=dict(case_id=cid,package='A',method=arm,task=case['task'],phase=case['phase'],axis=None,
                    training_seed=case['checkpoint_info'][arm]['training_seed'],evaluation_seed=case['evaluation_seed'],
                    checkpoint=case['checkpoint_info'][arm]['checkpoint'],checkpoint_fingerprint=case['records'][arm].get('_checkpoint_fingerprint'),
                    snapshot=case['snapshot'],episode=case['episode'],trial=None,horizon=case['horizon'],camera=camera,
                    wrist_camera=bool(view),image_type=kind,prediction_mode=case['prediction_mode'] if kind=='predicted' else 'not_applicable',
                    success=None,success_source=None,source_path=str(src),source_record=case['records'][arm]['_source_record'],
                    video_frame=None,video_time_s=None,control_step=None,
                    demo_frame=case['frame'] if kind=='current' else case['endpoint_frame'],
                    relative_control_step=0 if kind=='current' else case['horizon'],
                    timing_note='executed/predicted are t+H diagnostic endpoints; demo frame index is only the reference, not a shared closed-loop state',
                    camera_box=box,roi=roi,roi_rule=rule,source_status=case['source_status'],unresolved=case['warnings']+['exact historical source snapshot unknown','wrist camera moves' if view else 'destination segmentation unavailable; padded target/demo union'],
                    raw_output=str(rawpath.relative_to(out)),crop_output=str(croppath.relative_to(out)),
                    preview_output=str(previewpath.relative_to(out)),zoom_preview_output=str(zoompath.relative_to(out)),
                    stitched_output=str((raw/f'{arm}__{kind}__original_stitched.png').relative_to(out)))
                exports.append(data)
        draw.text((16,1002),f'visual_gain={case["visual_gain"]:+.5f} | closure_gain={case["closure_gain"]:+.5f} | {case["selection_group"]}',font=font(17),fill='#27303b')
        warning='; '.join(case['warnings']) or '2D mask metric is a diagnostic, not proof that every alternative endpoint is wrong.'
        draw.text((16,1032),warning[:156],font=font(13),fill='#9b4520')
        dest=out/'A_contact_sheets'/f'{cid}__{camera}.png';canvas.save(dest)
        previews.append(str(dest.relative_to(out)))
        zd.text((16,936),'Shared target/demo ROI only; use the full-context preview for destination and scene context.',font=font(16),fill='#9b4520')
        zoom.save(zoompath);zoom_previews.append(str(zoompath.relative_to(out)))
    oracle.close()
    return dict(case_id=cid,package='A',previews=previews+zoom_previews,exports=exports)


def aligned_frames(lengths, mappings=None, slots=5):
    """None after termination; never repeat a final frame as continued action."""
    if mappings is not None:
        assert all(len(v)==n and all(a<b for a,b in zip(v,v[1:])) for v,n in zip(mappings,lengths))
        start=min(v[0] for v in mappings);end=max(v[-1] for v in mappings)
        targets=np.linspace(start,end,slots).round().astype(int).tolist()
        plans=[]
        for mapping in mappings:
            plans.append([None if t>mapping[-1] else min(range(len(mapping)),key=lambda i:abs(mapping[i]-t)) for t in targets])
        return targets,plans,'recorded_control_step'
    targets=np.linspace(0,max(lengths)-1,slots).round().astype(int).tolist()
    return targets,[[t if t<n else None for t in targets] for n in lengths],'video_frame_only'


def decode_frames(path,indices):
    import cv2
    cv2.setNumThreads(1);cap=cv2.VideoCapture(str(path));out={}
    if not cap.isOpened():raise ValueError('Cannot open existing video: '+str(path))
    try:
        for index in sorted(set(indices)):
            cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,frame=cap.read()
            if not ok:raise ValueError(f'Cannot decode frame {index}: {path}')
            out[index]=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    finally:cap.release()
    return out


def render_b(case,out):
    """Requires an explicit per-rollout video link/camera; no filename matching."""
    import cv2
    cv2.setNumThreads(1);arms=[case['arms'][a] for a in ARMS];meta=[]
    for a in arms:
        c=cv2.VideoCapture(a['video_path'])
        meta.append(dict(n=int(c.get(cv2.CAP_PROP_FRAME_COUNT)),fps=float(c.get(cv2.CAP_PROP_FPS))))
        c.release()
    cams=[a['video_metadata']['camera'] for a in arms]
    if cams[0]!=cams[1]:raise ValueError('Video camera mismatch')
    maps=[a['video_metadata'].get('frame_to_control_step') for a in arms]
    maps=maps if all(m is not None for m in maps) else None
    targets,plans,alignment=aligned_frames([m['n'] for m in meta],maps)
    cid=case['case_id'];canvas=Image.new('RGB',(1760,690),'white');draw=ImageDraw.Draw(canvas);exports=[]
    draw.text((12,10),cid+' | '+cams[0],font=font(20),fill='black')
    draw.text((12,42),'Closed-loop trajectories diverge after initialization; '+alignment,font=font(17),fill='black')
    decoded=[]
    for a,plan,m in zip(arms,plans,meta):

        decoded.append(decode_frames(a['video_path'],[x for x in plan if x is not None]+[m['n']-1]))
    sizes=[decoded[j][next(iter(decoded[j]))].size for j in range(2)]
    if sizes[0]!=sizes[1]:raise ValueError('Paired videos have different scales')
    roi=[0,0,*sizes[0]]
    for row,(arm,a,plan,m,frames) in enumerate(zip(ARMS,arms,plans,meta,decoded)):
        y=78+row*294;draw.text((12,y),LABELS[arm],font=font(19),fill='black')
        for col,index in enumerate(plan):
            x=12+col*348
            if index is None:
                draw.rectangle((x,y+32,x+336,y+255),fill='#ededed')
                last=maps[row][-1] if maps else m['n']-1
                draw.text((x+12,y+95),f'Terminated; last {last}',font=font(17),fill='black')
                continue
            im=frames[index];raw=out/'raw_assets'/cid/f'{arm}__frame{index:06d}.png';raw.parent.mkdir(parents=True,exist_ok=True);im.save(raw)
            canvas.paste(fitted(im,336,224),(x,y+32))
            control=maps[row][index] if maps else None
            text=f'control {control}' if maps else f'video frame {index}, {index/m["fps"]:.2f}s' if m['fps']>0 else f'video frame {index}'
            draw.text((x,y+262),text,font=font(14),fill='black')
            exports.append(dict(case_id=cid,package='B',method=arm,task=case['task'],axis=case['axis'],phase=None,
                training_seed=a['training_seed'],evaluation_seed=case['evaluation_seed'],checkpoint=a['checkpoint'],
                snapshot=None,episode=None,trial=case['trial'],horizon=a['horizon'],camera=cams[row],prediction_mode='not_applicable',
                success=a['success'] if index==m['n']-1 else None,success_source=a['success_source'],source_path=a['video_path'],
                video_frame=index,video_time_s=index/m['fps'] if m['fps']>0 else None,control_step=control,roi=roi,
                raw_output=str(raw.relative_to(out)),unresolved=['no target ROI available; full frame retained']))
        last=m['n']-1;raw=out/'raw_assets'/cid/f'{arm}__true_end_frame{last:06d}.png';frames[last].save(raw)

        exports.append(dict(case_id=cid,package='B',method=arm,source_path=a['video_path'],raw_output=str(raw.relative_to(out)),
            video_frame=last,control_step=maps[row][-1] if maps else None,video_time_s=last/m['fps'] if m['fps']>0 else None,
            camera=cams[row],roi=roi,success=a['success'],success_source=a['success_source'],image_type='true_execution_endpoint'))
    p=out/'B_contact_sheets'/f'{cid}.png';canvas.save(p)
    return dict(case_id=cid,package='B',previews=[str(p.relative_to(out))],exports=exports)


STYLE='body{font:16px system-ui,sans-serif;max-width:1500px;margin:24px auto;padding:0 18px;color:#17212b;background:#f7f8fa}a{color:#164f8f}img{max-width:100%;height:auto}article{background:white;border:1px solid #ccd3dc;border-radius:8px;padding:18px;margin:22px 0}small{color:#535d68}table{border-collapse:collapse}td,th{border:1px solid #ccd3dc;padding:8px}code{overflow-wrap:anywhere}.warn{color:#99451a}.thumbs{display:flex;flex-wrap:wrap;gap:10px}.thumbs a{max-width:23%}'


def page(title,body):
    return '<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(title)+'</title><style>'+STYLE+'</style><body><h1>'+html.escape(title)+'</h1>'+body+'</body></html>'


def make_gallery(out,selected_a,selected_b,rendered):
    rendering={r['case_id']:r for r in rendered}
    for package,selected in [('A',selected_a),('B',selected_b)]:
        folder=out/f'{package}_contact_sheets';cards=[];sheet_images=[]
        for c in selected:
            cid=c['case_id'];r=rendering.get(cid);body=f'<h2>{html.escape(cid)}</h2><p>{html.escape(c["task"])}</p>'
            if r:
                for preview in r['previews']:
                    body+=f'<p><a href="../{preview}"><img src="../{preview}"></a></p>'
                body+='<details><summary>无标注原图 / 统一 ROI / 原始出处</summary><div class="thumbs">'
                for asset in r['exports']:
                    label=f'{asset["method"]} / {asset.get("image_type","frame")} / {asset.get("camera", "unknown")}'
                    body+=f'<a href="../{asset["raw_output"]}"><img src="../{asset["raw_output"]}"><small>{html.escape(label)}</small></a>'
                body+='</div></details>'
                body+='<details><summary>逐张图片出处与裁剪下载</summary><ul>'
                for asset in r['exports']:
                    links=f'<a href="../{asset["raw_output"]}">无标注图</a>'
                    if asset.get('crop_output'):links+=f' / <a href="../{asset["crop_output"]}">统一 ROI</a>'
                    if asset.get('stitched_output'):links+=f' / <a href="../{asset["stitched_output"]}">原始拼接 PNG</a>'
                    body+=f'<li>{links}<br><code>{html.escape(asset["source_path"])}</code></li>'
                body+='</ul></details>'
                if package=='A':sheet_images.append((cid,out/r['previews'][0]))
            else:
                body+='<p class="warn">MISSING ASSETS：没有与这条正式 rollout 精确关联的视频。此页仅是日志候选，不是可用序列素材。</p>'
                body+=f'<p>axis={html.escape(c["axis"])}; eval seed={c["evaluation_seed"]}; ImageWAM={c["imagewam_success"]}; EffectWAM={c["geoeffect_success"]}</p>'
                body+='<ul>'
                for arm in ARMS:
                    row=c['arms'][arm]
                    body+=f'<li>{LABELS[arm]}<br>Checkpoint: <code>{html.escape(row["checkpoint"])}</code><br>正式 outcome 来源: <code>{html.escape(row["source_result"])}</code></li>'
                body+='</ul><p>Initial state fingerprint: <code>'+html.escape(c['initial_state_fingerprint'])+'</code></p>'
            body+='<details><summary>来源与风险（JSON）</summary><pre style="white-space:pre-wrap">'+html.escape(json.dumps(safe({k:v for k,v in c.items() if k not in ['records','assets','metrics','masks','arms']}),indent=2,ensure_ascii=False))+'</pre></details>'
            (folder/f'{cid}.html').write_text(page(cid,body))
            thumb=f'<a href="{cid}.html"><img src="../{r["previews"][0]}"></a>' if r else ''
            cards.append(f'<article><a href="{cid}.html">{html.escape(cid)}</a><p>{html.escape(c["task"])}</p>{thumb}<small>{c["selection_group"]}</small></article>')

        sheets=[]
        for start in range(0,len(sheet_images),2):
            chunk=sheet_images[start:start+2];canvas=Image.new('RGB',(1440,1060*len(chunk)),'white')
            for j,(_,p) in enumerate(chunk):canvas.paste(Image.open(p),(0,j*1060))
            name=f'page_{start//2+1:03d}.png';canvas.save(folder/name);sheets.append(name)
        header='<p><a href="../index.html">返回总览</a></p>'
        if sheets:header+='<p>分页 contact sheets：'+' | '.join(f'<a href="{x}">{x}</a>' for x in sheets)+'</p>'
        if package=='B' and not any(c['case_id'] in rendering for c in selected):header+='<p class="warn">0 组可用闭环视频；以下候选全部待补采。本轮没有生成替代画面。</p>'
        (folder/'index.html').write_text(page(f'{package} 候选浏览',header+''.join(cards)))


def compact_candidate(r):
    keys=['case_id','package','selection_group','task','suite','original_task_id','phase','axis','evaluation_seed',
        'frame','endpoint_frame','snapshot','episode','trial','horizon','prediction_mode','visual_gain','action_gain','closure_gain',
        'external_metric_supported','outcome_group','imagewam_success','geoeffect_success','usable_visual_candidate','formal_eligible','warnings','problems']
    return {k:r.get(k) for k in keys}


def validate_exports(exports,out):
    groups=defaultdict(set);count=0
    for a in exports:
        assert Path(a['source_path']).is_file(),a['source_path']
        for key in ['raw_output','crop_output','stitched_output']:
            if not a.get(key):continue
            with Image.open(out/a[key]) as im:im.verify()
            count+=1
        if a['package']=='A':
            validate_roi(a['roi'],224,224);groups[(a['case_id'],a['camera'])].add(tuple(a['roi']))
            assert a['image_type'] in IMAGE_TYPES
            with Image.open(a['source_path']) as im:
                view=im.convert('RGB').crop(a['camera_box'])
                assert np.array_equal(np.asarray(view),np.asarray(Image.open(out/a['raw_output'])))
                assert np.array_equal(np.asarray(view.crop(a['roi'])),np.asarray(Image.open(out/a['crop_output'])))
    assert all(len(v)==1 for v in groups.values())
    return dict(export_records=len(exports),image_file_checks=count,all_original_paths_exist=True,
        raw_pixels_match_source_camera_crop=True,roi_crop_pixels_exact=True,paired_roi_uniform=True,
        roi_in_bounds=True,missing_or_unknown_sources_not_rendered_as_formal=True,
        new_training=0,new_model_inference=0,new_simulator_rollouts=0,new_gpu_jobs=0,
        video_alignment_contract='Explicit step maps only; otherwise video frame/time. None after termination, exact endpoint separately linked.')


def write_composition_manifest(out,exports):
    """Every exported PNG, including labelled composites, maps to source records."""
    images=defaultdict(list)
    keys=('raw_output','crop_output','stitched_output','preview_output','zoom_preview_output','contact_sheet_output')
    for index,asset in enumerate(exports):
        for key in keys:
            if asset.get(key):images[asset[key]].append(index)
    actual={str(p.relative_to(out)) for p in out.rglob('*.png')}
    assert actual==set(images), {'unindexed':sorted(actual-set(images)),'missing':sorted(set(images)-actual)}
    for name in images:
        with Image.open(out/name) as im:im.verify()
    write_json(out/'composition_manifest.json',dict(
        asset_manifest='asset_manifest.jsonl',index_base=0,
        mapping='Each PNG maps to zero-based asset_manifest record indices; only crop, isotropic resize, border and text.',
        images=dict(images)))
    return dict(all_exported_pngs_source_indexed=True,unique_pngs_checked=len(images))


def write_reports(out,a,b,ma,mb,sa,sb,exports,args):
    ca=Counter(r['source_status'] for r in a);valid_b=[r for r in b if r.get('formal_eligible')]
    summary=dict(A_identity_count=len(a),A_arm_records=sum(len(r['records']) for r in a),A_source_status=dict(ca),
        A_native_image_count=sum(Path(p).is_file() for r in a for assets in r['assets'].values() for p in assets.values()),
        A_improvement_candidates=sum(r['selection_group']=='improvement' for r in sa),A_reference_candidates=sum(r['selection_group']!='improvement' for r in sa),
        B_log_paired_count=len(valid_b),B_four_categories=dict(Counter(r['outcome_group'] for r in valid_b)),
        B_video_pairs=sum(r.get('usable_visual_candidate',False) for r in b),B_selected_log_candidates=len(sb))
    rules=dict(selection_seed=args.selection_seed,post_hoc_exploratory=True,max_per_task=args.max_per_task,
        A='Complete unfiltered inventory retained. Main pool: verified identities, active_manipulation/placement, common demonstration displacement >2mm, both external masks valid and identical valid-view support. Rank solely descending visual_gain; closure_gain separate. <=2 per original task. References: requested historical mask-risk case, two reverse cases, near-tie if room. No 3D ranking.',
        B='Exact formal log pairing first. Reserve one available Effect-only-success case per non-camera axis if budget permits, then prioritize exact video availability and Camera Viewpoints with seeded tie-break. <=2/original task, only one seed per concrete configuration/trial across the main set. <=20 positives, <=4 reverse/both-success references. No videos => log-only recapture suggestions, not visual candidates.',
        ROI='Common current/demo target-mask union plus symmetric padding=max(28px,35% extent); large union => full frame. Same ROI for both arms/all columns. No model-output-based crop. Destination is demo target position, not a separately segmented receptacle.',
        unavailable_values='null/unknown; no inference from similar names or success rates')
    write_json(out/'selection_rules.json',rules)
    write_json(out/'inventory.json',dict(summary=summary,A=a,B=b))
    write_json(out/'source_manifest.json',dict(A=ma,B=mb,checkpoint_policy='Existing run/config/record and stored evaluation fingerprints; no model load or new checkpoint hash'))
    page_for_case={c['case_id']:f'A_contact_sheets/page_{i//2+1:03d}.png' for i,c in enumerate(sa)}
    for asset in exports:
        if asset['package']=='A' and asset['camera']=='agentview':
            asset['contact_sheet_output']=page_for_case[asset['case_id']]
    with (out/'asset_manifest.jsonl').open('w') as f:
        for asset in exports:f.write(json.dumps(safe(asset),ensure_ascii=False,allow_nan=False)+'\n')
    write_csv(out/'candidates_A.csv',[compact_candidate(r) for r in sa]);write_csv(out/'candidates_B.csv',[compact_candidate(r) for r in sb])
    write_csv(out/'unfiltered_A.csv',[compact_candidate(r) for r in a])
    (out/'pairing_audit.md').write_text('# Pairing audit\n\n'+json.dumps(summary,indent=2,ensure_ascii=False)+'\n\n## A\n\n'+ma.get('metric_definition','unknown')+'\n\nPairing uses recorded task/episode/demo frame/initial state/horizon/target/pose, frozen selection manifest, config checkpoint and seed, and pixel-exact current/demo images. Snapshot bytes and exact historical execution source revision were not archived. Prediction mode is producer-code-traced, not historically binary-certified. Both 16-action endpoint images are diagnostics, not whole-task success.\n\n## B\n\n'+json.dumps(mb.get('by_seed',{}),indent=2)+'\n\nNo method in canonical key. Match original task, config, axis, seed, trial, initial-state fingerprint, instruction and inference model/protocol. Duplicate/retry => ambiguous; no success-based selection. Same-task different videos never substitute. Historical simulator binary and evaluator source remain unverified. Four outcome categories describe all paired logs, not selection frequencies.\n')
    (out/'review_shortlist.md').write_text('# 视觉复查待完成\n\n自动排序不是论文推荐。必须实际打开候选及反向参考后更新本文档。B 若无精确关联视频，不推荐闭环画面。\n')
    recapture=sb[:3]
    lines=['# 小规模补采计划（本轮不执行）','', 'B 正式评测关闭视频保存。以下仅是日志支持的补采优先项，画面现象仍 unknown；新 rollout 可能不复现历史 outcome，必须独立标记。','']
    for c in recapture:
        durations=[c['arms'][arm].get('duration_s') for arm in ARMS]
        estimate=sum(durations) if all(finite(x) is not None for x in durations) else None
        lines += [f'## {c["case_id"]}','',f'- {c["task"]}；{c["axis"]}；eval seed {c["evaluation_seed"]}；config {c["config_id"]}；trial {c["trial"]}。',
            '- 缺少两侧原视频、精确 frame-to-control-step、最后真实控制步和 terminal frame、目标/目的地共同 ROI 元数据。',
            '- 值得补采：真实配对日志中仅 EffectWAM 成功，相机轴优先；尚不知道具体视觉原因。',
            f'- 历史两侧任务 duration 合计 {estimate:.1f} 秒（包含当时任务开销）是粗略参考；新环境启动、视频编码和协议复现耗时 unknown，不据此保证完成时间。' if estimate is not None else '- 成本 unknown。',
            '- 可复用 experiments/libero/eval_libero_single.py / run_libero_manager.py；须另行批准并使用独立输出、锁定双方 step034720、原 initial-state fingerprint、config、指令、seed和推理设置。不能静默回填历史结果。','']
    lines+=['A 补采：优先不补。先检查本包外部相机和反向案例；历史 spatial/task05 因外部预测 mask 无效、腕部运动，不应只为强化故事而复跑。若要精确历史源代码认证或新相机素材，成本 unknown，需另行批准。']
    (out/'recapture_plan.md').write_text('\n'.join(lines)+'\n')
    cmd='CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 '+str(Path('/data/user/mask3dimagewam/.target3d_venv/bin/python'))+' scripts/analysis/prepare_figure3_candidates.py --stage '+args.stage+' --audit-root '+str(args.audit_root)+' --output artifacts/figure3_candidates/reproduce_20260913_01 --top-k '+str(args.top_k)+' --reference-k '+str(args.reference_k)+' --max-per-task '+str(args.max_per_task)+' --workers '+str(args.workers)+' --selection-seed '+str(args.selection_seed)
    if args.eval_root:cmd+=' '+ ' '.join('--eval-root '+str(p) for p in args.eval_root)
    (out/'README.md').write_text('# Figure 3：真实离线候选包\n\n'+json.dumps(summary,indent=2,ensure_ascii=False)+'\n\n打开 `index.html`；A 为16步固定状态诊断，B 为完整闭环日志候选，二者不可混用。无视频时 B 不生成序列图。所有选图是 post-hoc exploratory，不是总体效果证据。\n\n## 复现（在代码库根目录）\n\n```bash\n'+cmd+'\n```\n\n目录非空则拒绝覆盖。默认2 workers，最高2，视频按选中案例按需解码；不安装依赖、不加载模型。source_manifest / inventory / asset_manifest 提供来源。PNG原图、统一ROI和标注预览分别保留。\n')
    (out/'index.html').write_text(page('Figure 3 · 真实离线候选',
        '<p>A：固定状态16步诊断；B：LIBERO-Plus 闭环素材。禁止互换时序或把缺视频补成示意画面。</p>'
        '<p><a href="A_contact_sheets/index.html">A 图片候选 / contact sheets</a> · <a href="B_contact_sheets/index.html">B 闭环候选 / 缺失清单</a> · <a href="quarantine/index.html">隔离素材</a></p>'
        '<pre>'+html.escape(json.dumps(summary,indent=2,ensure_ascii=False))+'</pre>'
        '<p><a href="review_shortlist.md">视觉复查推荐</a> · <a href="pairing_audit.md">配对审计</a> · <a href="selection_rules.json">选择规则</a> · <a href="missing_assets.csv">缺失素材</a> · <a href="recapture_plan.md">补采计划（未执行）</a> · <a href="inventory.json">完整 inventory</a> · <a href="asset_manifest.jsonl">导出图逐张出处</a></p>'))
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['inventory','audit','rollout','all'],default='all')
    p.add_argument('--audit-root',type=Path,default=AUDIT);p.add_argument('--eval-root',type=Path,action='append')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--top-k',type=int,default=20);p.add_argument('--reference-k',type=int,default=4)
    p.add_argument('--max-per-task',type=int,default=2);p.add_argument('--workers',type=int,choices=[1,2],default=2)
    p.add_argument('--selection-seed',type=int,default=20260913)
    args=p.parse_args()
    if not 0<=args.top_k<=20 or not 0<=args.reference_k<=4 or args.max_per_task<1:p.error('top-k<=20, reference-k<=4, max-per-task>=1 required')
    out=args.output.resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError('Refusing nonempty output directory: '+str(out))
    out.mkdir(parents=True,exist_ok=True)
    for d in ['A_contact_sheets','B_contact_sheets','raw_assets','cropped_assets','quarantine']:(out/d).mkdir(exist_ok=True)
    missing=[];evidence=prediction_evidence()
    print('Inventory A (existing images/records only)',flush=True)
    a,ma=inventory_a(args.audit_root.resolve(),missing,evidence) if args.stage!='rollout' else ([],{})
    print('Inventory B (existing formal rollout logs only)',flush=True)
    sources=eval_sources(args.eval_root)
    b,mb=inventory_b(sources,missing,args.workers) if args.stage!='audit' else ([],{})
    sa=select_a(a,args.top_k,args.reference_k,args.max_per_task);sb=select_b(b,args.top_k,args.reference_k,args.max_per_task,args.selection_seed)
    print(f'Selected A={len(sa)}, B log candidates={len(sb)}; B exact video pairs={sum(r.get("usable_visual_candidate",False) for r in b)}',flush=True)
    rendered=[]
    if args.stage!='inventory':
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for item in pool.map(lambda c:render_a(c,out),sa):rendered.append(item)
        for c in sb:
            if c.get('usable_visual_candidate'):rendered.append(render_b(c,out))
    exports=[x for r in rendered for x in r['exports']]
    make_gallery(out,sa,sb,rendered)
    summary=write_reports(out,a,b,ma,mb,sa,sb,exports,args)
    write_csv(out/'missing_assets.csv',missing)
    excluded=read_json(ROOT/'artifacts/future_action_bad_cases/v1/selection_manifest.json') if (ROOT/'artifacts/future_action_bad_cases/v1/selection_manifest.json').exists() else {}
    write_json(out/'quarantine/excluded_standard_video_package.json',dict(source=str(ROOT/'artifacts/future_action_bad_cases/v1'),reason='Standard LIBERO, not the requested LIBERO-Plus benchmark. Do not substitute its eight closed-loop videos for B.',manifest=excluded))
    (out/'quarantine/index.html').write_text(page('隔离与不适用素材','<p>来源/身份未知的 A 条目保留在 inventory，未进入正式候选。另找到的旧闭环视频属于 Standard/旧诊断，不冒充 LIBERO-Plus。</p><a href="excluded_standard_video_package.json">Standard 视频包来源与排除原因</a><p><a href="../index.html">返回</a></p>'))
    validation=validate_exports(exports,out)
    validation.update(write_composition_manifest(out,exports))
    validation.update(created_utc=datetime.now(timezone.utc).isoformat(),summary=summary,
        paired_success_counts_consistent=mb.get('four_categories_sum_check'),
        source_count_regression=all(s.get('count_regression_pass',False) for s in mb.get('sources',[])),
        visual_review='pending; open candidates and update review_shortlist before handoff',workers=args.workers,
        experimental_videos_decoded=sum(r['package']=='B' for r in rendered)*2)
    write_json(out/'validation_report.json',validation)
    print(json.dumps(summary,indent=2),flush=True);print('GALLERY',out/'index.html',flush=True)


if __name__=='__main__':main()
