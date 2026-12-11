"""Bounded external effect validation on the already locked 80-state probe."""
import argparse
from argparse import Namespace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'artifacts/mechanism_probe/20260915_r2'
METHODS = ['imagewam', 'effectwam', 'grounding_only', '2d_only']


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)
    path.chmod(0o644)


def now():
    return datetime.now(timezone.utc).isoformat()


def init(out):
    if out.exists():
        raise FileExistsError(out)
    plan = read(SOURCE/'plan.json')
    ledger = read(SOURCE/'ledger.json')
    if len(plan['states']) != 80 or len(ledger['action_queries']) != 960:
        raise ValueError('Expected complete locked view probe')
    if any(v['status'] != 'complete' for v in ledger['action_queries'].values()):
        raise ValueError('Source probe incomplete')
    out.mkdir(parents=True)
    for folder in ['configs', 'ledger', 'replay', 'predictions', 'segments', 'logs', 'sources', 'cache']:
        (out/folder).mkdir()
    for method in METHODS:
        shutil.copyfile(SOURCE/'configs'/f'{method}.yaml', out/'configs'/f'{method}.yaml')
    write(out/'plan.json', dict(created_utc=now(), source=str(SOURCE), states=plan['states'],
        pilot_identity_ids=plan['pilot_identity_ids'], methods=METHODS, training_seed=42, inference_seed=42,
        horizon=16, primary_comparison='effectwam vs grounding_only',
        max_action_replays=401, max_endpoint_generations=320, max_action_equivalence_queries=4,
        max_segmentation_pairs=720, max_controller_steps=6416,
        action_source='Already completed nominal action-only probe, executable 16 x 7 arrays',
        prediction_mode='full_sample_from_noise',
        primary_2d='Fixed agentview target-centroid endpoint distances in 224-pixel coordinates; equal weights; common four-method valid support',
        primary_3d='L2 executed-minus-demo target world displacement (mm); only target bodies with free joints; independent of SAM',
        articulated='Root-body displacement is not an articulated-object metric. Excluded only from free-object GT3D; all masks and joint qpos retained.',
        validity=dict(sam_confidence=0.5, current_anchor_iou=0.5, oracle_min_pixels=10,
                      calibration_endpoint_iou=0.5, calibration_common_fraction_min=0.5),
        selection='The prior locked 80 states, two phases per original task. No new outcome-based sampling.',
        scope='New short open-loop diagnostics; not historical rollout reproduction, closed-loop success, or independent training-seed variance.',
        bootstrap=dict(samples=20000, bootstrap_seed=20260907, cluster='suite, original_task_id', stratify='suite')))
    for source in [Path(__file__), ROOT/'src/gae_wam/diagnostics/targeted_replay.py',
                   ROOT/'src/gae_wam/diagnostics/future_action.py',
                   ROOT/'scripts/analysis/segment_future_action_replay_sam3.py']:
        shutil.copyfile(source, out/'sources'/source.name)
    (out/'README.md').write_text('# External effect validation\n\n'
        'Reuses the locked 80-state view probe and its saved actions. No training. '
        'Pilot must pass snapshot, finite-output and segmentation calibration checks before expansion. '
        'All four formal seed-42 step-034720 checkpoints; Qwen512 and native action-only configuration. '
        'Endpoint images are free noise-to-image samples, not teacher-conditioned reconstructions.\n\n'
        'Centroid matching to one demonstration is a diagnostic reference, not task success. '
        'The primary camera is agentview; moving wrist views are saved but not used for primary spatial distances. '
        'Segmentation missingness and common support must accompany all visual metrics. '
        'GT3D uses free-object body displacement, not stationary cabinet-base displacement.\n')
    print('Initialized', out, flush=True)


def rows(out, phase, shard, shards):
    plan = read(out/'plan.json')
    pilot = set(plan['pilot_identity_ids'])
    selected = [r for r in plan['states'] if (r['identity']['identity_id'] in pilot) == (phase == 'pilot')]
    return selected[shard::shards]


def reserve(out, category, identity, method):
    """One exclusive file per planned operation: safe across independent workers."""
    plan = read(out/'plan.json')
    ids = {r['identity']['identity_id'] for r in plan['states']}
    if identity not in ids or method not in METHODS + ['demo', 'demo_repeat']:
        raise ValueError('Operation outside locked plan')
    allowed = {'replay': METHODS + ['demo', 'demo_repeat'], 'future': METHODS,
               'segment': METHODS + ['demo'], 'segment_execution': METHODS,
               'equivalence': METHODS}
    if category not in allowed or method not in allowed[category]:
        raise ValueError('Operation category outside locked plan')
    first = plan['pilot_identity_ids'][0]
    if (method == 'demo_repeat' or category == 'equivalence') and identity != first:
        raise ValueError('Only one locked repeat/equivalence state is authorized')
    name = out/'ledger'/f'{category}__{method}__{identity}.json'
    payload = dict(status='started', category=category, identity=identity, method=method, started_utc=now())
    with name.open('x') as f:
        json.dump(payload, f, indent=2)
    return name


def finish(path, **kwargs):
    entry = read(path)
    entry.update(finished_utc=now(), **kwargs)
    write(path, entry)


def completed(out, category, identity, method):
    path = out/'ledger'/f'{category}__{method}__{identity}.json'
    if not path.exists():
        return False
    if read(path)['status'] != 'complete':
        raise RuntimeError(f'Prior incomplete attempt; no automatic retry: {path}')
    return True


def body_metadata(env, pose):
    model = env.sim.model
    bid = model.body_name2id(pose['body_name'])
    start, count = int(model.body_jntadr[bid]), int(model.body_jntnum[bid])
    types = [int(model.jnt_type[j]) for j in range(start, start+count)] if count else []
    return dict(body_name=pose['body_name'], direct_joint_types=types,
                free_object_gt3d_eligible=0 in types)


def replay(out, selected):
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from scripts.analysis.run_future_action_targeted_replay import (
        _standard_task, _target_pose, _oracle_masks_by_view, _obs_to_model_input, _raw_combined_image)
    from experiments.libero.libero_utils import get_libero_env
    from gae_wam.diagnostics.targeted_replay import restore_simulator_snapshot, snapshot_state_error
    from gae_wam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
    from gae_wam.utils.pytorch_utils import set_global_seed
    if torch.cuda.is_available():
        raise ValueError('Replay must use CPU OSMesa with CUDA hidden')
    cfg = OmegaConf.load(out/'configs/imagewam.yaml')
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(cfg.EVALUATION.dataset_stats_path))
    h, w = map(int, cfg.data.train.video_size)
    first = read(out/'plan.json')['pilot_identity_ids'][0]
    for row in selected:
        ident = row['identity']; key = ident['identity_id']; src = SOURCE/'states'/key
        methods = ['demo'] + METHODS + (['demo_repeat'] if key == first else [])
        if all(completed(out, 'replay', key, m) for m in methods):
            continue
        begin = time.monotonic(); env = None
        try:
            set_global_seed(42, get_worker_init_fn=False)
            task, _ = _standard_task(ident)
            env, _ = get_libero_env(task, 256, 42, segmentation=True)
            env.reset()
            record = read(src/'record.json')
            cid = env.sim.model.camera_name2id('agentview')
            pose = record['variants'][0]['pose']
            env.sim.model.cam_pos[cid] = pose['pos']; env.sim.model.cam_quat[cid] = pose['quat']
            snapshot = torch.load(src/'snapshot.pt', map_location='cpu', weights_only=False)
            obs = restore_simulator_snapshot(env, snapshot)
            saved = np.load(src/'nominal_obs.npz')
            equality = {k: bool(np.array_equal(obs[k], saved[k])) for k in saved.files}
            error = snapshot_state_error(env, snapshot)
            if error != 0 or not all(equality.values()):
                raise ValueError(f'Snapshot/observation mismatch {key}: {error}, {equality}')
            target = ident['primary_target_instance']
            pose0 = _target_pose(env, target)
            masks = {'current': _oracle_masks_by_view(obs, env, target, processor)}
            dest = out/'replay'/key; dest.mkdir(exist_ok=True)
            def save_rgb(observation, label):
                image, _, _ = _obs_to_model_input(observation, cfg=cfg, processor=processor,
                    width=w, height=h, device='cpu', dtype=torch.float32)
                Image.fromarray(_raw_combined_image(image)).save(dest/f'{label}.png')
            save_rgb(obs, 'current')
            results = {}
            for method in methods:
                if completed(out, 'replay', key, method):
                    results[method] = read(dest/f'{method}.json')
                    masks[method] = np.load(dest/f'{method}_mask.npy')
                    continue
                ticket = reserve(out, 'replay', key, method); start = time.monotonic()
                try:
                    obs = restore_simulator_snapshot(env, snapshot)
                    if snapshot_state_error(env, snapshot) != 0 or not all(np.array_equal(obs[k], saved[k]) for k in saved.files):
                        raise ValueError('Branch starting state mismatch')
                    path = src/'demo_actions.npy' if method.startswith('demo') else SOURCE/'results'/method/f'{key}__nominal.npy'
                    actions = np.load(path, allow_pickle=False)
                    if actions.shape != (16, 7) or not np.isfinite(actions).all():
                        raise ValueError('Invalid saved executable actions')
                    dones = []; positions = []; qpos = []
                    for a in actions:
                        obs, _, done, _ = env.step(a.copy())
                        dones.append(bool(done))
                        positions.append(_target_pose(env, target)['position_world_m'])
                        qpos.append(np.asarray(env.sim.data.qpos).copy())
                    if not np.isfinite(positions).all() or not np.isfinite(qpos).all():
                        raise ValueError('Non-finite simulator output')
                    masks[method] = _oracle_masks_by_view(obs, env, target, processor)
                    np.save(dest/f'{method}_mask.npy', masks[method], allow_pickle=False)
                    np.savez_compressed(dest/f'{method}_trajectory.npz', target_world_m=positions, qpos=qpos, executed_actions=actions)
                    save_rgb(obs, method)
                    results[method] = dict(action_source=str(path), position_world_m=positions[-1], done_flags=dones,
                        executed_steps=16, elapsed_seconds=time.monotonic()-start)
                    write(dest/f'{method}.json', results[method])
                    finish(ticket, status='complete', env_steps=16, **results[method])
                except Exception as exc:
                    finish(ticket, status='failed', error=repr(exc)); raise
            np.savez_compressed(dest/'oracle_masks.npz', **masks)
            repeat = None
            if 'demo_repeat' in results:
                a = np.load(dest/'demo_trajectory.npz'); b = np.load(dest/'demo_repeat_trajectory.npz')
                repeat = dict(position_max_error_m=float(np.max(np.abs(a['target_world_m']-b['target_world_m']))),
                              qpos_max_error=float(np.max(np.abs(a['qpos']-b['qpos']))),
                              endpoint_rgb_equal=bool(np.array_equal(np.asarray(Image.open(dest/'demo.png')), np.asarray(Image.open(dest/'demo_repeat.png')))))
                if repeat['qpos_max_error'] > 1e-9 or not repeat['endpoint_rgb_equal']:
                    raise ValueError(f'Non-deterministic snapshot replay: {repeat}')
            write(dest/'record.json', dict(identity=ident, language=record['language'], start_pose=pose0,
                body=body_metadata(env, pose0), snapshot_source=str(src/'snapshot.pt'), observation_equality=equality,
                state_max_error=error, repeat=repeat, results=results, elapsed_seconds=time.monotonic()-begin,
                note='Fixed 16-step diagnostic even if done occurs; not a full task outcome. Independent starts; no replanning.'))
            print('REPLAY', key, round(time.monotonic()-begin, 2), flush=True)
        finally:
            if env is not None: env.close()


def future(out, selected, method, phase, shard):
    import torch
    from scripts.analysis.run_future_action_targeted_replay import _load_arm, _obs_to_model_input, _inference_kwargs
    from gae_wam.diagnostics.future_action import tensor_image_to_uint8
    from gae_wam.utils.pytorch_utils import set_global_seed
    from experiments.libero.eval_libero_single import _predict_action_chunk
    if not selected:
        return
    set_global_seed(42, get_worker_init_fn=False)
    begin = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    cfg, model, processor, _ = _load_arm(out/'configs'/f'{method}.yaml', 'cuda:0')
    if getattr(model, 'action_conditioned_edit_enabled', False):
        raise ValueError('Unexpected action-conditioned editing')
    loaded = time.monotonic()-begin
    h, w = map(int, cfg.data.train.video_size)
    first = read(out/'plan.json')['pilot_identity_ids'][0]
    for row in selected:
        key = row['identity']['identity_id']; src = SOURCE/'states'/key
        record = read(src/'record.json')
        with np.load(src/'nominal_obs.npz') as z: obs = {k:z[k] for k in z.files}
        if key == first and not completed(out, 'equivalence', key, method):
            ticket = reserve(out, 'equivalence', key, method)
            try:
                actions, _, _ = _predict_action_chunk(obs, record['language'], model, processor, cfg,
                    action_horizon=16, input_w=w, input_h=h, model_device='cuda:0')
                saved = np.load(SOURCE/'results'/method/f'{key}__nominal.npy')
                delta = float(np.max(np.abs(actions-saved)))


                if delta > 0.01: raise ValueError(f'Action re-query mismatch: {delta}')
                finish(ticket, status='complete', max_abs_error=delta, replay_uses='saved actions unchanged')
            except Exception as exc:
                finish(ticket, status='failed', error=repr(exc)); raise
        if completed(out, 'future', key, method): continue
        ticket = reserve(out, 'future', key, method); start = time.monotonic()
        try:
            image, proprio, _ = _obs_to_model_input(obs, cfg=cfg, processor=processor,
                width=w, height=h, device='cuda:0', dtype=model.torch_dtype)
            kwargs = _inference_kwargs(cfg=cfg, model_input=image, proprio=proprio, task_language=record['language'])
            for k in ['action_horizon', 'negative_prompt', 'text_cfg_scale', 'tiled']: kwargs.pop(k)
            with torch.no_grad(): result = model.infer_video_flux2(**kwargs)['image']
            torch.cuda.synchronize()
            if not torch.isfinite(result).all(): raise ValueError('Non-finite raw endpoint before clamping')
            dest = out/'predictions'/method; dest.mkdir(exist_ok=True)
            Image.fromarray(tensor_image_to_uint8(result)).save(dest/f'{key}.png')
            meta = dict(checkpoint=str(cfg.ckpt), training_seed=42, inference_seed=42, num_inference_steps=10,
                        prediction_mode='full_sample_from_noise', elapsed_seconds=time.monotonic()-start,
                        shape=list(result.shape), source_observation=str(src/'nominal_obs.npz'))
            write(dest/f'{key}.json', meta); finish(ticket, status='complete', **meta)
            print('FUTURE', method, key, round(meta['elapsed_seconds'],2), flush=True)
        except Exception as exc:
            finish(ticket, status='failed', error=repr(exc)); raise
    write(out/'logs'/f'{phase}_future_{method}_{shard}_cost.json', dict(load_seconds=loaded,
        elapsed_seconds=time.monotonic()-begin, peak_reserved_bytes=torch.cuda.max_memory_reserved(), device=torch.cuda.get_device_name()))


def segment(out, selected):
    from scripts.analysis.segment_future_action_replay_sam3 import _camera_specs, _iou, annotate_video, build_predictor
    predictor = build_predictor(Namespace(sam3_repo=Path('/data/user/mask3dimagewam/third_party/sam3'),
        sam_version='sam3', checkpoint=Path('/data/user/mask3dimagewam/checkpoints/sam3_modelscope/sam3.pt'),
        compile=False, use_fa3=False))
    prompts = read(ROOT/'configs/mask/libero_sam3_prompts_v2_3_3.json')
    targets = read(ROOT/'configs/mask/libero_oracle_target_instances.json')
    for row in selected:
        ident = row['identity']; key = ident['identity_id']; replay_dir = out/'replay'/key
        oracle = np.load(replay_dir/'oracle_masks.npz')
        current = np.asarray(Image.open(replay_dir/'current.png').convert('RGB'))[:, :224]
        specs = _camera_specs(prompts, targets, read(replay_dir/'record.json')['language'], ident['primary_target_instance'], 0)
        jobs = [('segment', m) for m in ['demo'] + METHODS] + [('segment_execution', m) for m in METHODS]
        for category, method in jobs:
            if completed(out, category, key, method): continue
            ticket = reserve(out, category, key, method); start = time.monotonic()
            try:
                pred = method != 'demo' and category == 'segment'
                path = out/'predictions'/method/f'{key}.png' if pred else replay_dir/f'{method}.png'
                endpoint = np.asarray(Image.open(path).convert('RGB'))[:, :224]
                args = Namespace(height=224, width=224, confidence_threshold=0.5, min_area_ratio=0.0002,
                    max_area_ratio=0.5, video_input_mode='direct', reference_mask=oracle['current'][0])
                with tempfile.TemporaryDirectory(prefix='mechanism_effect_sam_') as tmp:
                    Image.fromarray(current).save(Path(tmp)/'000000.png')
                    Image.fromarray(endpoint).save(Path(tmp)/'000001.png')
                    masks, valid, confidence, stats = annotate_video(predictor, Path(tmp), specs, 2, args)
                dest = out/'segments'/key; dest.mkdir(exist_ok=True)
                stem = f'{category}_{method}'
                np.savez_compressed(dest/f'{stem}.npz', current=masks[0], endpoint=masks[1], valid=valid, confidence=confidence)
                meta = dict(source=str(path), current_oracle_iou=_iou(masks[0], oracle['current'][0]),
                    endpoint_oracle_iou=None if pred else _iou(masks[1], oracle[method][0]),
                    valid=np.asarray(valid).tolist(), confidence=np.asarray(confidence).tolist(),
                    elapsed_seconds=time.monotonic()-start, prompt_stats=stats)
                write(dest/f'{stem}.json', meta); finish(ticket, status='complete', elapsed_seconds=meta['elapsed_seconds'])
                print('SEGMENT', key, stem, round(meta['elapsed_seconds'],2), flush=True)
            except Exception as exc:
                finish(ticket, status='failed', error=repr(exc)); raise


def validate(out, phase):
    selected = rows(out, phase, 0, 1)
    entries = [read(p) for p in (out/'ledger').glob('*.json')]
    counts = {c:sum(e['category']==c for e in entries) for c in ['replay','future','equivalence','segment','segment_execution']}
    plan = read(out/'plan.json')
    if counts['replay'] > 401 or counts['future'] > 320 or counts['equivalence'] > 4 or counts['segment']+counts['segment_execution'] > 720:
        raise ValueError('Budget exceeded')
    failures = [e for e in entries if e['status'] != 'complete']
    coverage = []; calibration = []
    for row in selected:
        key = row['identity']['identity_id']
        record = read(out/'replay'/key/'record.json')
        assert record['state_max_error'] == 0 and all(record['observation_equality'].values())
        oracle = np.load(out/'replay'/key/'oracle_masks.npz')
        for m in METHODS:
            if not completed(out, 'future', key, m): raise ValueError('Missing future')
        shared = all(int(oracle[m][0].sum()) >= 10 for m in ['current', 'demo'] + METHODS)
        for m in ['demo']+METHODS:
            p = out/'segments'/key/f'segment_{m}.json'; meta = read(p)
            if m != 'demo':
                shared &= all(meta['valid']) and min(meta['confidence']) >= .5 and meta['current_oracle_iou'] >= .5
            if m == 'demo':
                calibration.append(meta['endpoint_oracle_iou'])
            else:
                calibration.append(read(out/'segments'/key/f'segment_execution_{m}.json')['endpoint_oracle_iou'])
        coverage.append(bool(shared))
    calibration_pass = float(np.mean(np.array(calibration)>=.5))
    report = dict(phase=phase, states=len(selected), budget_counts=counts,
        incomplete_attempts=failures, shared_visual_valid_states=sum(coverage),
        oracle_calibration_pairs=len(calibration), oracle_calibration_iou_ge_half_fraction=calibration_pass,
        oracle_calibration_median_iou=float(np.median(calibration)),
        technical_pass=not failures and calibration_pass >= .5 and sum(coverage)/len(coverage) >= .5,
        remaining_controller_steps=6416-sum(e.get('env_steps',0) for e in entries),
        interpretation='Technical gate only, never a method-advantage gate. Coverage failures remain in the inventory.',
        training_steps=0, full_benchmark_episodes=0)
    write(out/f'{phase}_validation.json', report)
    print(json.dumps(report, indent=2), flush=True)
    if not report['technical_pass']: raise RuntimeError('Technical gate failed; do not expand')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['init','replay','future','segment','validate'])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--phase', choices=['pilot','remaining'], default='pilot')
    p.add_argument('--method', choices=METHODS)
    p.add_argument('--shard', type=int, default=0); p.add_argument('--shards', type=int, default=1)
    a = p.parse_args(); out = a.output.resolve()
    if a.stage == 'init': init(out); return
    if a.phase == 'remaining' and not read(out/'pilot_validation.json')['technical_pass']:
        raise ValueError('Pilot gate has not passed')
    selected = rows(out, a.phase, a.shard, a.shards)
    if a.stage == 'replay': replay(out, selected)
    elif a.stage == 'future': future(out, selected, a.method, a.phase, a.shard)
    elif a.stage == 'segment': segment(out, selected)
    else: validate(out, a.phase)


if __name__ == '__main__': main()
