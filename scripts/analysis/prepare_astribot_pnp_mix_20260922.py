"""CPU audit and isolated ImageWAM PnP preparation; never submits training."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import tempfile

REPO = Path(__file__).resolve().parents[2]
SOURCE = Path('/data/datasets/s1_data/pnp_bak2/pnp_all/pnp_all')
PARENT = Path('/data/user/mask3dimagewam/runs/astribot-towel-fluxinit-30k-20260921/fold_towel-imagewam-s30000-seed42-r1')
INIT_REPORT = REPO / 'artifacts/astribot_towel_fluxinit_20260921_r1/initialization_validation.json'
PACKET = REPO / 'artifacts/astribot_pnp_mix_20260922_r2'
RUN_PARENT = Path('/data/user/mask3dimagewam/runs/astribot-pnp-mix-30k-20260922')
OBJECTS = ('green lemon', 'yellow lemon', 'cola can', 'sprite can',
           'plastic strawberry', 'plastic carrot', 'yellow rubber duck', 'blue rubber duck')
PROMPTS = tuple(f'put the {o} in woven basket' for o in OBJECTS)
SUPPORT = 'scripts/analysis/prepare_astribot_pnp_mix_20260922.py'
ENTRY = 'scripts/flux2/train_astribot_pnp_mix_20260922.py'
SELECTION_SEED = 20260922


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write('\n')


def paths(row):
    root, ep = Path(row['root']), row['episode_index']
    chunk = row['episode_chunk']
    return {'parquet': root / f'data/chunk-{chunk:03d}/episode_{ep:06d}.parquet',
            **{v: root / f'videos/chunk-{chunk:03d}/images_dict.{v}.rgb/episode_{ep:06d}.mp4'
               for v in ('head', 'left', 'right')}}


def inventory():
    rows = []
    for ri, p in enumerate(sorted(SOURCE.glob('*/meta/episodes.jsonl'))):
        info = load(p.parent / 'info.json')
        if (info.get('fps'), info.get('robot_type'), info.get('codebase_version')) != (30, 'S1-stationary', 'v2.0'):
            raise ValueError(f'Unreviewed source schema: {p}')
        for line in p.read_text().splitlines():
            e = json.loads(line)
            match = [t for t in e.get('tasks', []) if t in PROMPTS]
            if not match:
                continue
            if len(match) != 1 or len(e['tasks']) != 1:
                raise ValueError(f'Ambiguous episode instruction: {p}: {e}')
            ep = e['episode_index']
            rows.append(dict(profile='pnp_mix', root=str(p.parent.parent), original_root=str(p.parent.parent),
                root_index=ri, episode_index=ep, episode_chunk=e.get('episode_chunk', ep//1000),
                global_episode=len(rows), frames=e['length'], task=match[0],
                source_success=e.get('is_episode_success'), success_status='unlabelled_not_verified'))
    return rows


def audit_one(row):
    import cv2
    import numpy as np
    import pyarrow.parquet as pq
    from gae_wam.datasets.astribot_basketball import encode_actions, decode_actions
    reasons, notes, metrics, identities = [], [], {}, {}
    try:
        pp = paths(row)
        for k, p in pp.items():
            st = p.stat()
            if not st.st_size:
                raise ValueError(f'empty {k}')
            identities[k] = dict(path=str(p), bytes=st.st_size, mtime_ns=st.st_mtime_ns)
        if row['episode_chunk'] != row['episode_index']//1000:
            raise ValueError('Unexpected chunk mapping')
        columns = ['cartesian_so3_dict.cartesian_pose_state', 'cartesian_so3_dict.cartesian_pose_command', 'timestamp', 'prompt']
        table = pq.read_table(pp['parquet'], columns=columns)
        state, command = (np.asarray(table.column(j).to_pylist(), dtype=np.float64) for j in (0,1))
        times = np.asarray(table.column(2).to_pylist()).reshape(-1)
        n = row['frames']
        if state.shape != (n,34) or command.shape != state.shape or n < 17:
            raise ValueError('Bad dimensions/length')
        if not np.isfinite(state).all() or not np.isfinite(command).all() or not np.isfinite(times).all():
            raise ValueError('Nonfinite data')
        if not np.allclose(np.diff(times), 1/30, atol=2e-5):
            raise ValueError('Non-30Hz or nonmonotonic timestamps')

        prompts = {v if isinstance(v,str) else bytes(v).split(b'\0',1)[0].decode('utf-8')
                   for v in table.column(3).to_pylist()}
        if prompts != {row['task']}:
            raise ValueError(f'Frame prompt mismatch: {sorted(prompts)}')
        grip = command[:,[18,28]]
        if grip.min() < -1e-4 or grip.max() > 100.0001:
            raise ValueError('Command gripper outside [0,100]')

        reconstructed = decode_actions(encode_actions(command, state[0]), state[0])
        error = float(np.max(np.abs(reconstructed-command)))
        if error >= 2e-4:
            raise ValueError(f'34D SO3 codec roundtrip {error}')
        xyz_step = max(float(np.linalg.norm(np.diff(command[:,j:j+3],axis=0),axis=1).max()) for j in (0,9,19))
        if xyz_step > .10:
            reasons.append('command_translation_jump_gt_10cm_per_frame_requires_review')
        torso_motion = float(np.linalg.norm(command[-1,:3]-command[0,:3]))
        if torso_motion > .10:
            notes.append('torso_moves_over_10cm_not_compatible_with_assumed_fixed_torso_without_review')
        metrics.update(codec_max_abs=error, max_command_translation_step_m=xyz_step,
                       torso_endpoint_translation_m=torso_motion, measured_gripper_min=float(state[:,[18,28]].min()))
        for camera in ('head','left','right'):
            cap = cv2.VideoCapture(str(pp[camera]), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS,1])
            try:
                if not cap.isOpened():
                    raise ValueError(f'{camera}: video cannot open')
                frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
                w,h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                if frames != n or abs(fps-30) > .01:
                    raise ValueError(f'{camera}: video frames/fps mismatch {frames}/{fps}')
                metrics[camera] = dict(frames=frames, fps=fps, width=w, height=h)
            finally:
                cap.release()

        h = hashlib.sha256()
        for x in (state,command,times):h.update(x.tobytes())
        fingerprint = h.hexdigest()
    except Exception as exc:
        reasons.append(f'{type(exc).__name__}: {exc}')
        fingerprint = None
    return dict(row, technical_pass=not reasons, reject_reasons=reasons, review_notes=notes,
                numeric_media_metrics=metrics, file_identities=identities, motion_fingerprint=fingerprint)


def audit(output):
    import cv2
    cv2.setNumThreads(1)
    output.mkdir(parents=True, exist_ok=False)
    rows = inventory()
    result = []
    seen = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,r in enumerate(pool.map(audit_one, rows),1):
            fp = r['motion_fingerprint']
            if r['technical_pass']:
                if fp in seen:
                    r['technical_pass'] = False
                    r['reject_reasons'].append('duplicate_state_command_recording')
                    r['duplicate_of'] = seen[fp]
                else:
                    seen[fp] = [r['root'],r['episode_index']]
            result.append(r)
            if i%100 == 0:print(f'[CPU audit] {i}/{len(rows)}', flush=True)
    write(output/'audit.json',result)
    report = dict(total=len(rows),technical_pass=sum(r['technical_pass'] for r in result),
        rejection_counts=dict(Counter(x for r in result for x in r['reject_reasons'])),
        by_prompt={p:sum(r['technical_pass'] and r['task']==p for r in result) for p in PROMPTS},
        success_labels=dict(Counter(str(r['source_success']) for r in rows)),
        policy='No success certification. Header checks now; full three-camera decoding before training.',
        selection_seed=SELECTION_SEED, training_started=False)
    write(output/'audit_summary.json',report)
    return report


def balanced(rows, count, rng):
    buckets = {p:[r for r in rows if r['task']==p] for p in PROMPTS}
    for values in buckets.values():rng.shuffle(values)
    selected = []
    while len(selected)<count:
        changed=False
        for p in PROMPTS:
            if buckets[p] and len(selected)<count:
                selected.append(buckets[p].pop());changed=True
        if not changed:raise ValueError('Not enough eligible trajectories')
    return selected


def select(rows):
    eligible = [r for r in rows if r['technical_pass']]
    byroot = defaultdict(list)
    for r in eligible:byroot[r['root']].append(r)
    remaining = dict.fromkeys(PROMPTS,10)
    held = set()
    while any(remaining.values()):
        candidates=[]
        for root,rr in byroot.items():
            if root in held:continue
            counts=Counter(r['task'] for r in rr)
            gain=sum(min(remaining[p],counts[p]) for p in PROMPTS)
            if gain:candidates.append((gain/len(rr),gain,root))
        if not candidates:raise ValueError('Cannot create eight-object batch-disjoint validation')
        _,_,root=max(candidates)
        held.add(root)
        counts=Counter(r['task'] for r in byroot[root])
        remaining={p:max(0,remaining[p]-counts[p]) for p in PROMPTS}
    train_pool=[r for r in eligible if r['root'] not in held]
    val_pool=[r for r in eligible if r['root'] in held]
    count=min(900,len(train_pool))
    if count<800:raise ValueError(f'Only {count} eligible train episodes after root-held-out split; do not silently shrink')
    rng=random.Random(SELECTION_SEED)
    splits={'train':balanced(train_pool,count,rng),'validation':balanced(val_pool,80,rng)}
    assert not ({r['root'] for r in splits['train']} & {r['root'] for r in splits['validation']})
    fields=('profile','root','original_root','root_index','episode_index','episode_chunk','global_episode','frames','task','source_success','success_status')
    splits={s:[{k:r[k] for k in fields} for r in rr] for s,rr in splits.items()}
    frames={s:sum(r['frames'] for r in rr) for s,rr in splits.items()}
    return dict(splits=splits,frames=frames,episodes={s:len(rr) for s,rr in splits.items()},
        steps_per_epoch=math.ceil(frames['train']/64),source_frames=sum(frames.values()),
        source_episodes=sum(len(rr) for rr in splits.values()),
        dataset_dirs=sorted({r['root'] for rr in splits.values() for r in rr}),prompts=list(PROMPTS),
        held_out_roots=sorted(held),selection_seed=SELECTION_SEED,
        quality_status='numeric_media_header_screened_unlabelled_not_success_certified')


def build(packet):
    from omegaconf import OmegaConf
    if (packet/'manifest.json').exists():raise FileExistsError('Packet already built')
    spec=select(load(packet/'audit.json'))
    write(packet/'selection.json',spec)
    shutil.copytree(PARENT/'code',packet/'code',ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.log'))
    for rel in (SUPPORT,ENTRY):shutil.copy2(REPO/rel,packet/'code'/rel)
    shutil.copy2(INIT_REPORT,packet/'initialization_validation.json')
    cfg=OmegaConf.to_container(OmegaConf.load(PARENT/'config.yaml'),resolve=True)
    cfg['output_dir']='${oc.env:ASTRIBOT_RUN_DIR}'
    cfg['num_epochs']=math.ceil(30000/spec['steps_per_epoch'])+1
    cfg['wandb']['name']='astribot_pnp_mix_imagewam_30k_seed42'
    cfg['save_every']=0;cfg['save_training_state']=False
    for split,d in cfg['data'].items():
        d['prepared_root']='${oc.env:ASTRIBOT_PREPARED_ROOT}'
        d['pretrained_norm_stats']='${oc.env:ASTRIBOT_RUN_DIR}/assets/dataset_stats.json'
        d['qwen_text_cache_dir']='${oc.env:ASTRIBOT_RUN_DIR}/assets/qwen512'
        d['dataset_dirs']=['${oc.env:ASTRIBOT_RUN_DIR}/assets/prompt_catalog']
    (packet/'configs').mkdir()
    OmegaConf.save(OmegaConf.create(cfg),packet/'configs/train.yaml')
    write(packet/'manifest.json',dict(parent=str(PARENT),method='ImageWAM',steps=30000,global_batch=64,
        train_episodes=spec['episodes']['train'],validation_episodes=80,training_seed=42,
        action_initializer=cfg['model']['action_dit_pretrained_path'],
        data='four PnP object families, eight original instructions; no mask or teacher',
        quality=spec['quality_status'],requires_explicit_unlabelled_demo_acceptance=True,
        save_final_only=True,exact_resume_available=False,training_started=False))
    RUN_PARENT.mkdir(parents=True,exist_ok=True);RUN_PARENT.chmod(0o1777)
    return dict(prepared=True,**load(packet/'manifest.json'))


def check(packet, accept_unlabelled=False, launch=False):
    import yaml
    spec=load(packet/'selection.json');cfg=yaml.safe_load((packet/'configs/train.yaml').read_text())
    if cfg['max_steps']!=30000 or cfg['batch_size']!=8 or cfg['gradient_accumulation_steps']!=1 or cfg['resume'] is not None:
        raise ValueError('Unexpected training recipe')
    if cfg['save_every']!=0 or cfg['save_training_state'] or cfg['model']['mask_enabled']:
        raise ValueError('Final-only RGB ImageWAM required')
    report=load(packet/'initialization_validation.json')
    for key in ('initializer','foundation'):
        i=report[key];p=Path(i['path']);st=p.stat()
        if st.st_size!=i['bytes'] or st.st_mtime_ns!=i['mtime_ns']:raise ValueError(f'{key} changed since validation')
        with p.open('rb') as f:f.read(1)
    approved={(r['root'],r['episode_index']):r for r in load(packet/'audit.json') if r['technical_pass']}
    for rr in spec['splits'].values():
        for r in rr:
            source=approved[(r.get('original_root',r['root']),r['episode_index'])]
            for k in ('frames','task','root_index','global_episode'):
                if source[k]!=r[k]:raise ValueError('Selection differs from audited identity')


            runtime_files=paths(r)
            for key,i in source['file_identities'].items():
                p=runtime_files[key];st=p.stat()
                if st.st_size!=i['bytes'] or st.st_mtime_ns!=i['mtime_ns']:raise ValueError(f'Source changed: {p}')
                with p.open('rb') as f:
                    if not f.read(1):raise ValueError(f'Empty runtime data: {p}')
    if launch and not accept_unlabelled:
        raise ValueError('Success labels/complete visual acceptance are absent. Explicit --accept-unlabelled is required; do not call this all-success data.')
    with tempfile.TemporaryDirectory(prefix='permission-check-',dir=RUN_PARENT):pass
    return dict(technical_preflight_pass=True,train=spec['episodes']['train'],validation=80,
        acceptance='unlabelled demonstrations explicitly accepted' if accept_unlabelled else 'awaiting user choice',
        source_success_certified=False,full_decode_required_before_training=True,training_started=False)


def materialize(packet, run):
    from omegaconf import OmegaConf
    run.mkdir(exist_ok=False)
    for d in ('logs','assets','launch_config'):(run/d).mkdir()
    shutil.copytree(packet/'code',run/'code')
    for n in ('manifest.json','selection.json','audit_summary.json','initialization_validation.json'):
        shutil.copy2(packet/n,run/n)
    cfg=OmegaConf.load(packet/'configs/train.yaml')
    if cfg.output_dir!=str(run):raise ValueError('Run path mismatch')
    OmegaConf.save(cfg,run/'launch_config/train.yaml',resolve=True)
    meta=run/'assets/prompt_catalog/meta';meta.mkdir(parents=True)
    with (meta/'tasks.jsonl').open('x') as f:
        for i,t in enumerate(PROMPTS):f.write(json.dumps(dict(task_index=i,task=t))+'\n')


def cache(packet, run, output):
    from scripts.data.prepare_astribot_four_task_imagewam import prepare_cache
    summary=prepare_cache(load(packet/'selection.json'),output,workers=2)
    for n in ('dataset_stats.json','train.json','validation.json','preparation_summary.json'):
        if (run/'assets'/n).exists():raise FileExistsError(n)
        shutil.copy2(output/n,run/'assets'/n)
    return summary


def qwen_check(run):
    from types import SimpleNamespace
    import torch
    from gae_wam.datasets.lerobot.robot_video_dataset import RobotVideoDataset,DEFAULT_PROMPT
    reader=SimpleNamespace(qwen_text_cache_dir=str(run/'assets/qwen512'),qwen_context_len=512,qwen_text_cache_format='qwen3_flux2')
    for t in PROMPTS:
        h,m=RobotVideoDataset._get_cached_qwen_context(reader,DEFAULT_PROMPT.format(task=t))
        if not torch.isfinite(h).all() or not m.any():raise ValueError('Invalid text embedding')
    return dict(qwen_prompts_verified=8,context=512)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=('audit','build','preflight','launch-check','materialize','cache','qwen-check'))
    ap.add_argument('--packet',type=Path,default=PACKET)
    ap.add_argument('--run',type=Path)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--accept-unlabelled',action='store_true')
    a=ap.parse_args()
    if a.mode=='audit':result=audit(a.packet)
    elif a.mode=='build':result=build(a.packet)
    elif a.mode in ('preflight','launch-check'):result=check(a.packet,a.accept_unlabelled,a.mode=='launch-check')
    elif a.mode=='materialize':result=materialize(a.packet,a.run)
    elif a.mode=='cache':result=cache(a.packet,a.run,a.output)
    else:result=qwen_check(a.run)
    print(json.dumps(result,indent=2,ensure_ascii=False))
