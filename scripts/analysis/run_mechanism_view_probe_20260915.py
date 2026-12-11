"""Bounded fixed-state camera probe; CPU state preparation, sequential GPU policies."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / 'artifacts/mechanism_analysis/20260915_paper_r2/view_probe/locked_states.json'
METHODS = ['ImageWAM', '2D+3D', 'Grounding-only', '2D-only']
SLUG = dict(zip(METHODS, ['imagewam', 'effectwam', 'grounding_only', '2d_only']))
CAM_FIELDS = ['horizon_view', 'vertical_view', 'scale_factor', 'end_point_rot', 'end_point_vertical']
GPU_UUID = 'GPU-e9213389-ac73-65a5-b561-de03d1f2fae4'


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)
    path.chmod(0o644)


def now():
    return datetime.now(timezone.utc).isoformat()


def environment(out, gpu=False):
    flux = Path('/data/user/gae_wam/ImageWAM/third_party/flux2')
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES='0' if gpu else '',
        PYTHONPATH=':'.join(map(str, [ROOT, ROOT/'src', ROOT/'experiments/libero',
                                    ROOT/'third_party/LIBERO-plus', flux/'src', flux])),
        LIBERO_CONFIG_PATH=str(ROOT/'configs/eval/libero_plus_runtime'), LIBERO_BENCHMARK_PROVIDER='libero',
        MUJOCO_GL='osmesa', PYOPENGL_PLATFORM='osmesa', PYTHONDONTWRITEBYTECODE='1',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1', NUMBA_CACHE_DIR=str(out/'runtime_cache/numba'),
        MPLCONFIGDIR=str(out/'runtime_cache/matplotlib'))
    return env


def camera_candidates(identity, classification):
    eligible = []
    for config_id, row in enumerate(classification[identity['base_suite']]):
        name = row['name']
        if row['category'] != 'Camera Viewpoints' or '_view_' not in name:
            continue
        base, suffix = name.split('_view_')
        if base.lower() != identity['base_task_name'].lower():
            continue
        params, init = suffix.split('_initstate_')
        if init != '0':
            continue
        h, v, scale, er, ev = map(int, params.split('_'))
        eligible.append(dict(config_id=config_id, config_name=name, horizon_view=h, vertical_view=v,
            scale_factor=scale/100., end_point_rot=er, end_point_vertical=ev))
    if len(eligible) < 2:
        raise ValueError(f'Fewer than two official camera settings: {identity["identity_id"]}')

    return [eligible[int((len(eligible)-1)*q)] for q in (.25, .75)]


def active_bounds(value):
    return {k: active_bounds(v) if isinstance(v,dict) else v for k,v in value.items()
            if isinstance(v,dict) or k.endswith(('_min','_max'))}


def config_preflight(configs):
    import yaml
    loaded={m:yaml.safe_load(Path(r['config']).read_text()) for m,r in configs.items()}
    ref=loaded['ImageWAM']; ref_bounds=active_bounds(read(ref['EVALUATION']['dataset_stats_path']))
    for method,cfg in loaded.items():
        for field in ['model_effective','mixed_precision']:
            if cfg[field]!=ref[field]:raise ValueError(f'{method}: different {field}')
        for field in ['processor','video_size','concat_multi_camera']:
            if cfg['data']['train'].get(field)!=ref['data']['train'].get(field):raise ValueError(f'{method}: different {field}')
        proc=cfg['data']['train']['processor']
        if proc['norm_default_mode']!='min/max' or proc['use_stepwise_action_norm'] or proc['norm_exception_mode'] is not None:
            raise ValueError('Unexpected active normalization mode')
        if active_bounds(read(cfg['EVALUATION']['dataset_stats_path']))!=ref_bounds:
            raise ValueError(f'{method}: different active normalization')
        if cfg['model_effective']['qwen_context_len']!=512 or cfg['model_effective'].get('mask_enabled',False):
            raise ValueError('Not mask-disabled Qwen512')
    return dict(common_model_config=True,common_processor=True,common_active_normalization=True,
                qwen_context=512,mask_input=False,teacher_input=False,precision='bf16')


def init(out):
    import yaml
    if out.exists(): raise FileExistsError(out)
    out.mkdir(parents=True)
    for name in ['configs', 'states', 'results', 'logs', 'runtime_cache', 'sources']:
        (out/name).mkdir()
    lock = read(LOCK)
    classification = read(ROOT/'third_party/LIBERO-plus/libero/libero/benchmark/task_classification.json')
    states = []
    for row in lock['states']:
        row = deepcopy(row)
        row['camera_variants'] = camera_candidates(row['identity'], classification)
        states.append(row)
    manifests = [ROOT/'artifacts/reports/geoeffect_grounding_paired_20260907/B_paired_statistics/source_manifest.json',
                 ROOT/'artifacts/reports/grounding_only_seed42_complete_20260910/source_manifest.json']
    sources = [r for p in manifests for r in read(p)['sources']]
    configs = {}
    for method in METHODS:
        src = next(r for r in sources if r['method'] == method and r['benchmark'] in ['LIBERO', 'standard']
                   and r['evaluation_seed'] == 42)
        d = Path(src['summary']).parent if 'summary' in src else Path(src['result_dir'])
        paths = list((d/'libero_spatial').glob('eval_config_gpu*_task0.yaml'))
        if len(paths) != 1: raise ValueError((method, paths))
        cfg = yaml.safe_load(paths[0].read_text())
        if not (cfg['seed'] == 42 and Path(cfg['ckpt']).name == 'step_034720.pt' and cfg['mixed_precision'] == 'bf16'):
            raise ValueError('Wrong formal checkpoint/seed/precision')
        e = cfg['EVALUATION']
        if (e['action_horizon'], e['replan_steps'], e['num_inference_steps'], e['num_steps_wait'],
            e['mask_provider'], e['visualize_future_video']) != (16, 12, 10, 30, 'none', False):
            raise ValueError('Not formal action-only protocol')
        dest = out/'configs'/f'{SLUG[method]}.yaml'
        shutil.copyfile(paths[0], dest)
        configs[method] = dict(config=str(dest), original_config=str(paths[0]), source_manifest=src)
    preflight=config_preflight(configs)
    dump(out/'plan.json', dict(created_utc=now(), source_lock=str(LOCK), states=states, methods=METHODS,
        configs=configs, config_preflight=preflight, pilot_identity_ids=lock['pilot_identity_ids'], planned_queries=960,
        camera_selection='Official per-task Camera Viewpoints config-ID order at 25% and 75%; initstate=0; no outcome/visibility filter.',
        allocation=dict(uuid=GPU_UUID, user_authorized=True, shared_with_existing_eval_authorized=False),
        scope='Current reconstructed fixed states, not historical rollout reproduction. No policy actions executed.',
        state_preparation_budget=80, action_only_queries_per_state_per_method=3))
    dump(out/'ledger.json', dict(state_preparations={}, action_queries={}, worker_attempts={},
        maximum_state_preparations=80, maximum_action_queries=960, policy_rollouts=0, training=0))
    paths = [Path(__file__), ROOT/'experiments/libero/eval_libero_single.py', ROOT/'experiments/libero/libero_utils.py',
             ROOT/'src/gae_wam/diagnostics/targeted_replay.py', ROOT/'scripts/analysis/run_future_action_targeted_replay.py',
             ROOT/'third_party/LIBERO-plus/libero/libero/envs/env_wrapper.py']
    for path in paths: shutil.copyfile(path, out/'sources'/path.name)
    dump(out/'sources/provenance.json', dict(sources=[str(p) for p in paths],
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        snapshot_scope='Selected source files only; not a complete environment freeze. No new weight hashes.'))
    print('Initialized', out, '80 locked states, 4 fixed checkpoints, 960-query limit', flush=True)


def reserve(out, category, key):
    ledger = read(out/'ledger.json')
    if key in ledger[category]:
        raise ValueError(f'Attempt already recorded; no automatic retry: {category}/{key}')
    limit = {'state_preparations': 80, 'action_queries': 960, 'worker_attempts': 8}[category]
    if len(ledger[category]) >= limit: raise ValueError('Budget exhausted')
    ledger[category][key] = dict(status='started', started_utc=now())
    dump(out/'ledger.json', ledger)


def finish(out, category, key, **data):
    ledger = read(out/'ledger.json')
    ledger[category][key].update(finished_utc=now(), **data)
    dump(out/'ledger.json', ledger)


def selected(plan, phase):
    pilot = set(plan['pilot_identity_ids'])
    return [r for r in plan['states'] if (r['identity']['identity_id'] in pilot) == (phase == 'pilot')]


def scale_controls(actions, controller):
    amin, amax = np.asarray(controller['input_min']), np.asarray(controller['input_max'])
    omin, omax = np.asarray(controller['output_min']), np.asarray(controller['output_max'])
    clipped = np.clip(np.asarray(actions)[..., :6], amin, amax)
    return (clipped-(amin+amax)/2)*(omax-omin)/(amax-amin)+(omin+omax)/2


class ArenaCameraCollector:
    def __init__(self): self.cameras = {}
    def set_camera(self, camera_name, pos, quat, **kwargs):
        self.cameras[camera_name] = dict(pos=list(pos), quat=list(quat))


def camera_pose(env, params):
    obj = env.env
    previous = {k: getattr(obj, k) for k in CAM_FIELDS}
    try:
        for key in CAM_FIELDS: setattr(obj, key, params[key])
        collector = ArenaCameraCollector()
        obj._setup_camera(collector)
        pose=collector.cameras['agentview']


        q=np.asarray(pose['quat'],dtype=float); norm=float(np.linalg.norm(q))
        if not np.isfinite(norm) or norm==0:raise ValueError('Invalid official camera quaternion')
        return dict(pos=pose['pos'],quat=(q/norm).tolist(),producer_quat_before_xml_normalization=pose['quat'])
    finally:
        for k, v in previous.items(): setattr(obj, k, v)


def prepare_state(out, row):

    import torch
    from PIL import Image
    from scripts.analysis.run_future_action_targeted_replay import _standard_task, _demo_actions, _target_pose
    from experiments.libero.libero_utils import get_libero_env, get_libero_dummy_action, get_libero_image
    from gae_wam.diagnostics.targeted_replay import capture_simulator_snapshot, restore_simulator_snapshot, snapshot_state_error
    from gae_wam.utils.pytorch_utils import set_global_seed
    ident = row['identity']; key = ident['identity_id']; env = None
    reserve(out, 'state_preparations', key)
    begin = time.monotonic(); directory = out/'states'/key; directory.mkdir()
    try:
        if torch.cuda.is_available(): raise ValueError('State preparation must be CPU-only')
        set_global_seed(42, get_worker_init_fn=False)
        task, initial = _standard_task(ident)
        actions = _demo_actions(ident['base_suite'], ident['demo_episode_index'])
        t = ident['demo_frame_index']
        if t+16 > len(actions): raise ValueError('Demo frame/horizon out of bounds')
        env, _ = get_libero_env(task, 256, 42, segmentation=True)
        env.reset(); env.set_init_state(initial)
        for _ in range(30): env.step(get_libero_dummy_action())
        for action in actions[:t]: env.step(action)
        snapshot = capture_simulator_snapshot(env)
        nominal = restore_simulator_snapshot(env, snapshot)
        repeat = restore_simulator_snapshot(env, snapshot)
        rgb_keys = ['agentview_image', 'robot0_eye_in_hand_image']
        if snapshot_state_error(env, snapshot) != 0 or not all(np.array_equal(nominal[k], repeat[k]) for k in rgb_keys):
            raise ValueError('Current state/RGB restore check failed')
        torch.save(snapshot, directory/'snapshot.pt')
        np.save(directory/'demo_actions.npy', actions[t:t+16], allow_pickle=False)
        ctrl = env.env.robots[0].controller
        controller = {k: np.asarray(getattr(ctrl,k), dtype=float).tolist()
                      for k in ['input_min','input_max','output_min','output_max']}
        controller['control_delta'] = bool(ctrl.use_delta)
        controller['class'] = type(ctrl).__name__
        test_scaled = np.stack([ctrl.scale_action(a[:6].copy()) for a in actions[t:t+16]])
        if not np.allclose(test_scaled, scale_controls(actions[t:t+16], controller), atol=1e-9):
            raise ValueError('Controller scale mapping differs from live controller')
        old = read(row['source_records']['geoeffect'])
        pose = _target_pose(env, ident['primary_target_instance'])
        pose_error = float(np.max(np.abs(np.asarray(pose['position_world_m'])-
                                         np.asarray(old['object_pose_before']['position_world_m']))))
        cid = env.sim.model.camera_name2id('agentview')
        nominal_pose = dict(pos=env.sim.model.cam_pos[cid].copy().tolist(), quat=env.sim.model.cam_quat[cid].copy().tolist())
        variants = [dict(view='nominal', pose=nominal_pose, config=None)] + [
            dict(view=f'variant_{i+1}', pose=camera_pose(env, config), config=config)
            for i, config in enumerate(row['camera_variants'])]
        target_id = int(env.instance_to_id[ident['primary_target_instance']])
        for variant in variants:
            env.sim.model.cam_pos[cid] = variant['pose']['pos']
            env.sim.model.cam_quat[cid] = variant['pose']['quat']
            obs = restore_simulator_snapshot(env, snapshot)
            if snapshot_state_error(env, snapshot) != 0:
                raise ValueError('Camera intervention changed physical state')
            for k in ['robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos','robot0_eye_in_hand_image']:
                if not np.array_equal(nominal[k], obs[k]): raise ValueError(f'Non-camera input changed: {k}')
            public_obs = {k: np.asarray(v) for k,v in obs.items()
                          if k in rgb_keys + ['robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos']}
            np.savez_compressed(directory/f'{variant["view"]}_obs.npz', **public_obs)
            images = get_libero_image(obs)
            for k, image in images.items(): Image.fromarray(image).save(directory/f'{variant["view"]}_{k}.png')
            mask = np.asarray(obs['agentview_segmentation_instance']).squeeze(-1) == target_id
            variant.update(target_visible_pixels=int(mask.sum()), primary_target_instance=ident['primary_target_instance'],
                           wrist_rgb_identical=True, proprio_identical=True, physical_state_error=0.)
            Image.fromarray(np.ascontiguousarray(mask[::-1,::-1]).astype(np.uint8)*255).save(directory/f'{variant["view"]}_visibility.png')
        result = dict(identity=ident, language=task.language, seed=42, cameras=['agentview','robot0_eye_in_hand'],
            restore_state_error=0., restore_rgb_equal=True, controller=controller, variants=variants,
            historical_target_pose_max_error_m=pose_error,
            note='Current model-free reconstruction; same stored observations consumed by all four models. Segmentation only audits visibility, never a model input.',
            preparation_env_steps=30+t, policy_env_steps=0, elapsed_seconds=time.monotonic()-begin)
        dump(directory/'record.json', result)
        finish(out,'state_preparations',key,status='complete',elapsed_seconds=result['elapsed_seconds'],
               preparation_env_steps=30+t, historical_target_pose_max_error_m=pose_error)
        print(key, 'prepared', round(result['elapsed_seconds'],1),'s; historical pose difference',pose_error,flush=True)
    except Exception as exc:
        finish(out,'state_preparations',key,status='failed',error=repr(exc))
        raise
    finally:
        if env is not None: env.close()


def prepare(out, phase, limit):
    plan = read(out/'plan.json')
    rows = selected(plan,phase)
    if limit is not None: rows = rows[:limit]
    for row in rows:
        key = row['identity']['identity_id']; previous = read(out/'ledger.json')['state_preparations'].get(key)
        if previous and previous['status'] == 'complete': continue

        prepare_state(out,row)


def gpu_preflight(allow_shared):
    devices = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.free','--format=csv,noheader'], text=True)
    if GPU_UUID not in devices or len(devices.strip().splitlines()) != 1:
        raise ValueError('Not the explicitly allocated single GPU')
    occupied = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader'],text=True).strip()
    if occupied and not allow_shared:
        raise RuntimeError('GPU has an existing job; sharing was not authorized. No policy loaded.')
    return dict(devices=devices, existing_compute_processes=occupied, shared_authorized=allow_shared)


def worker(out, method, phase, allow_shared):
    allocation = gpu_preflight(allow_shared)
    key = f'{phase}/{method}'; reserve(out,'worker_attempts',key)
    begin = time.monotonic()
    try:
        import torch
        from omegaconf import OmegaConf
        from hydra.utils import instantiate
        from experiments.libero import eval_libero_single as evaluator
        from gae_wam.utils.pytorch_utils import set_global_seed
        from gae_wam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
        plan=read(out/'plan.json'); config_preflight(plan['configs'])
        cfg=OmegaConf.load(plan['configs'][method]['config'])
        rows=selected(plan,phase)
        for row in rows:
            if read(out/'ledger.json')['state_preparations'].get(row['identity']['identity_id'],{}).get('status')!='complete':
                raise ValueError('All selected observations must be prepared before model loading')
        set_global_seed(42,get_worker_init_fn=False)
        torch.cuda.reset_peak_memory_stats()
        dtype=evaluator._mixed_precision_to_model_dtype(cfg.get('mixed_precision','bf16'))
        model=instantiate(evaluator._resolve_model_cfg(cfg),model_dtype=dtype,device='cuda:0')
        evaluator._load_model_checkpoint(model,str(cfg.ckpt));model=model.to('cuda:0').eval()
        if evaluator.model_uses_target3d(model) or bool(getattr(model,'geometric_effect_enabled',False)):
            raise ValueError('Deployment must not instantiate auxiliary effect heads')
        stats=load_dataset_stats_from_json(str(evaluator._resolve_dataset_stats_path(cfg)))
        processor=instantiate(cfg.data.train.processor).eval();processor.set_normalizer_from_stats(stats)
        load_seconds=time.monotonic()-begin
        h,w=map(int,cfg.data.train.video_size)
        result_dir=out/'results'/SLUG[method];result_dir.mkdir(exist_ok=True)
        for row in rows:
            identity=row['identity']['identity_id'];state_dir=out/'states'/identity; record=read(state_dir/'record.json')
            actions={}
            for variant in record['variants']:
                view=variant['view']; q=f'{identity}/{method}/{view}'
                reserve(out,'action_queries',q); started=time.monotonic()
                with np.load(state_dir/f'{view}_obs.npz',allow_pickle=False) as z: obs={k:z[k] for k in z.files}
                pred,_,future=evaluator._predict_action_chunk(obs,record['language'],model,processor,cfg,
                    action_horizon=16,input_w=w,input_h=h,model_device='cuda:0')
                torch.cuda.synchronize()
                a=np.asarray(pred,dtype=np.float32)
                if future is not None or a.shape!=(16,7) or not np.isfinite(a).all():
                    raise ValueError('Non-finite/action shape mismatch or unexpected image generation')
                path=result_dir/f'{identity}__{view}.npy';np.save(path,a,allow_pickle=False)
                finish(out,'action_queries',q,status='complete',elapsed_seconds=time.monotonic()-started,output=str(path))
                actions[view]=a
            dump(result_dir/f'{identity}.json',dict(identity=row['identity'],method=method,checkpoint=str(cfg.ckpt),
                training_seed=42,inference_seed=42,action_horizon=16,executed_prefix_metric=12,env_steps=0,
                observations=str(state_dir),actions={k:str(result_dir/f'{identity}__{k}.npy') for k in actions}))
            print(method,identity,'3 queries done',flush=True)
        versions={}
        for package in ['torch','mujoco','robosuite','transformers']:
            try:versions[package]=importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:versions[package]='unknown'
        finish(out,'worker_attempts',key,status='complete',allocation=allocation,load_seconds=load_seconds,
               elapsed_seconds=time.monotonic()-begin,peak_reserved_bytes=torch.cuda.max_memory_reserved(),packages=versions)
    except Exception as exc:
        finish(out,'worker_attempts',key,status='failed',error=repr(exc));raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['init','prepare','infer','worker'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=['pilot','remaining'],default='pilot')
    p.add_argument('--limit',type=int)
    p.add_argument('--method',choices=METHODS)
    p.add_argument('--allow-shared',action='store_true',help='Only after explicit permission to slow the existing GPU evaluation')
    args=p.parse_args();out=args.output.resolve()
    if args.mode=='init':init(out);return
    if args.mode=='prepare':
        if os.environ.get('MUJOCO_GL')!='osmesa' or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
            command=[sys.executable,str(Path(__file__).resolve()),'prepare','--output',str(out),'--phase',args.phase]
            if args.limit is not None:command+=['--limit',str(args.limit)]
            subprocess.run(command,cwd=ROOT,env=environment(out),check=True)
        else:prepare(out,args.phase,args.limit)
    elif args.mode=='worker':worker(out,args.method,args.phase,args.allow_shared)
    else:
        gpu_preflight(args.allow_shared)
        for method in METHODS:
            key=f'{args.phase}/{method}';entry=read(out/'ledger.json')['worker_attempts'].get(key)
            if entry and entry['status']=='complete':continue
            if entry:raise ValueError('Failed worker preserved; no automatic retry')
            command=[sys.executable,str(Path(__file__).resolve()),'worker','--output',str(out),'--phase',args.phase,'--method',method]
            if args.allow_shared:command+=['--allow-shared']
            path=out/'logs'/f'{args.phase}_{SLUG[method]}.log'
            with path.open('x') as stream:
                subprocess.run(command,cwd=ROOT,env=environment(out,gpu=True),stdout=stream,stderr=subprocess.STDOUT,check=True)
        print('Selected batch done. No automatic expansion; review pilot before remaining.',flush=True)


if __name__=='__main__':main()
