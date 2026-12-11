"""Prepare release-derived ImageWAM/GeoEffect configs on CPU; never launch jobs."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[2]
PUBLISHED = REPO / 'configs/standalone/robotwin_fastwam_20260907/published_imagewam.yaml'
GEO_CONFIG = REPO / 'configs/standalone/robotwin_fastwam_20260907/geoeffect_v1.yaml'
DATA_RELEASE = Path('/data/user/gae_wam/ImageWAM/data/robotwin2.0-fastwam')
DATA_REVISION = 'aac262c35d02cc71b2f6ef670bd65fd9f2bb2547'
MODEL_REVISION = 'ca99fe8a80bb4d7252b733996772347ba361d4f1'
MODELS = Path('/data/user/gae_wam/ImageWAM/checkpoints')
FLUX = Path('/data/user/gae_wam/ImageWAM/third_party/flux2')


def renamed(value):
    if isinstance(value, dict):
        return {k: renamed(v) for k, v in value.items()}
    if isinstance(value, list):
        return [renamed(v) for v in value]
    if isinstance(value, str) and value.startswith('fastwam.'):
        return value.replace('fastwam.', 'imagewam.', 1).replace(
            'fastwam_processor.FastWAMProcessor', 'imagewam_processor.ImageWAMProcessor').replace(
            'create_fastwam_flux2_klein', 'create_imagewam_flux2_klein')
    return value


def configs(split='clean', data_release=DATA_RELEASE, run_parent=None):
    if split not in ('clean', 'all'):
        raise ValueError(split)
    release = Path(data_release)
    root = release / 'robotwin2.0'
    prep = release / 'prepared_imagewam_20260907'
    run_parent = Path(run_parent or f'/data/user/mask3dimagewam/runs/robotwin-fastwam-{split}-e5-seed42-16gpu-20260907-r1')
    parent = OmegaConf.to_container(OmegaConf.load(PUBLISHED), resolve=True)

    c = renamed(deepcopy(parent))
    c.update(batch_size=12, gradient_accumulation_steps=2, num_workers=4,
             output_dir=str(run_parent/'imagewam'), resume=None, target_component_resume=None,
             max_steps=None, num_epochs=5, warmup_steps=None, stop_after_steps=None,
             save_training_state=True, keep_latest_state_only=True,
             precache_arrow=False, build_lerobot_meta_cache=False, build_norm_stats=False)
    c['wandb'].update(enabled=False, name=f'robotwin_fastwam_{split}_imagewam_16gpu')
    c['tensorboard'] = dict(enabled=True, log_dir=None, flush_secs=30)
    c['hydra'] = dict(job=dict(chdir=False), run=dict(dir=str(run_parent/'imagewam'/'hydra')), output_subdir=None)
    m = c['model']
    m.update(flux2_src_path=str(FLUX),
             flux2_model_path=str(MODELS/'flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors'),
             ae_model_path=str(MODELS/'flux2/FLUX.2-dev/ae.safetensors'),
             qwen3_model_spec=str(MODELS/'qwen/Qwen3-4B'),
             action_dit_pretrained_path=str(MODELS/'action_dit_flux2_4b_robotwin_init.pt'),
             mask_enabled=False)
    selection = dict(mode='periodic_prefix', period=550, keep_first=50) if split == 'clean' else None
    for phase in ('train', 'val'):
        d = c['data'][phase]
        d.update(dataset_dirs=[str(root)], lerobot_backend='v2',
                 episode_index_filter=deepcopy(selection), val_split_level='episode',
                 qwen_text_cache_dir=str(prep/'qwen3_len128'),
                 pretrained_norm_stats=str(prep/'dataset_stats_clean_train_nonidle.json'
                                           if split == 'clean' else release/'dataset_stats.json'))

        d['nonidle_filter_path'] = str(prep/'nonidle_ranges.json') if phase == 'train' else None

    c['data']['train']['video_augmentation']['geometry_consistent_spatial'] = True
    pair = dict(imagewam=c, geoeffect=deepcopy(c))
    g = pair['geoeffect']
    g['output_dir'] = str(run_parent/'geoeffect')
    g['hydra']['run']['dir'] = str(run_parent/'geoeffect'/'hydra')
    g['wandb']['name'] = f'robotwin_fastwam_{split}_geoeffect_16gpu'
    g['geometric_effect_learning_rate'] = c['learning_rate']
    geo = OmegaConf.to_container(OmegaConf.load(GEO_CONFIG), resolve=True)
    g['model']['geometric_effect'] = geo['geometric_effect']
    for phase in ('train', 'val'):
        d = g['data'][phase]
        d['processor'].update(
            _target_='gae_wam.datasets.robotwin_fastwam.FastwamGeoEffectProcessor',
            teacher_nonidle_filter_path=d['nonidle_filter_path'],
            teacher_dataset_revision=DATA_REVISION,
            mask_sidecar_dir=str(prep/f'{split}_teacher_v1/masks'),
            geometry_sidecar_dir=str(prep/f'{split}_teacher_v1/geometry'),
            mask_required=True, geometry_required=True,
            mask_sidecar_format='packed_frames_subset_v1', sidecar_index_key='index')
    return pair


def differences(a, b, prefix=''):
    if isinstance(a, dict) and isinstance(b, dict):
        return [row for key in sorted(a.keys() | b.keys()) for row in
                differences(a.get(key), b.get(key), f'{prefix}.{key}' if prefix else key)]
    return [] if a == b else [dict(key=prefix, before=a, after=b)]


def check_pair(pair):
    rows = differences(pair['imagewam'], pair['geoeffect'])
    allowed = {'output_dir', 'hydra.run.dir', 'wandb.name', 'geometric_effect_learning_rate', 'model.geometric_effect'}
    fields = {'_target_', 'teacher_nonidle_filter_path', 'teacher_dataset_revision', 'mask_sidecar_dir', 'geometry_sidecar_dir',
              'mask_required', 'geometry_required', 'mask_sidecar_format', 'sidecar_index_key'}
    allowed |= {f'data.{phase}.processor.{field}' for phase in ('train','val') for field in fields}
    assert all(row['key'] in allowed for row in rows), rows
    expected_geo = OmegaConf.to_container(OmegaConf.load(GEO_CONFIG))['geometric_effect']
    assert pair['geoeffect']['model']['geometric_effect'] == expected_geo
    for c in pair.values():
        assert c['batch_size'] == 12 and c['gradient_accumulation_steps'] == 2
        assert 16*c['batch_size']*c['gradient_accumulation_steps'] == 384
        assert c['num_epochs'] == 5 and c['max_steps'] is None and c['warmup_steps'] is None
        assert c['seed'] == 42 and c['resume'] is None and c['target_component_resume'] is None
        assert c['model']['qwen_context_len'] == 128 and not c['model']['mask_enabled']
        assert c['model']['loss'] == dict(lambda_video=.5, lambda_action=1.)
        for phase in ('train','val'):
            d=c['data'][phase]
            assert d['qwen_context_len'] == 128 and d['context_len'] == 128
            assert d['lerobot_backend'] == 'v2' and d['num_frames'] == 17
            assert d['endpoint_frames_only'] and d['video_size'] == [288,256]
            assert d['val_split_level'] == 'episode' and d['val_set_proportion'] == .01
            if phase == 'train': assert d['nonidle_filter_path']
            else: assert d['nonidle_filter_path'] is None
    return rows


def budget(lengths, ranges, split):
    ids = list(range(len(lengths)))
    if split == 'clean':
        ids = [i for i in ids if i % 550 < 50]
    np.random.default_rng(42).shuffle(ids)
    cut = int(len(ids)*.99)
    train, val = ids[:cut], ids[cut:]

    def kept(i):
        if str(i) not in ranges:
            raise ValueError(f'Non-idle preprocessing missing episode {i}')
        return len({j for a,b in ranges[str(i)] for j in range(max(0,int(a)),min(lengths[i],int(b)))})
    ntrain, nval = sum(kept(i) for i in train), sum(lengths[i] for i in val)
    if ntrain <= 0:
        raise ValueError('No training windows after filtering')
    per_epoch = math.ceil(math.ceil(ntrain/(16*12))/2)
    return dict(selected_episodes=len(ids), train_episodes=len(train), val_episodes=len(val),
                train_windows=ntrain, val_windows=nval, optimizer_steps_per_epoch=per_epoch,
                optimizer_steps=per_epoch*5, warmup_steps=int(per_epoch*5*.05), global_batch=384)


def audit_inputs(pair, split):
    c=pair['imagewam']; d=c['data']['train']; root=Path(d['dataset_dirs'][0]); release=root.parent
    common=[]; teacher=[]; measured=None
    receipt=release/'download_verified.json'
    if not receipt.is_file():
        common.append('FastWAM download/hash verification is not complete')
    else:
        r=json.loads(receipt.read_text())
        if r.get('repo_id') != 'yuanty/robotwin2.0-fastwam' or r.get('revision') != DATA_REVISION or len(r.get('verified_files',[])) != 8:
            common.append('Wrong FastWAM release receipt')
    info_path=root/'meta/info.json'; eps_path=root/'meta/episodes.jsonl'; nonidle=Path(d['nonidle_filter_path'])
    for path in (info_path,eps_path,root/'meta/tasks.jsonl',nonidle,Path(d['pretrained_norm_stats'])):
        if not path.is_file(): common.append(f'missing {path}')
    for key in ('flux2_model_path','ae_model_path','action_dit_pretrained_path'):
        if not Path(c['model'][key]).is_file(): common.append(f'missing model input: {key}')
    if info_path.is_file() and eps_path.is_file() and nonidle.is_file():
        info=json.loads(info_path.read_text())
        if (info.get('codebase_version'),info.get('total_episodes'),info.get('total_frames')) != ('v2.1',27500,6075103):
            common.append('Extracted metadata does not match the pinned FastWAM release')
        episodes=sorted((json.loads(line) for line in eps_path.read_text().splitlines() if line.strip()),key=lambda x:x['episode_index'])
        if [e['episode_index'] for e in episodes] != list(range(27500)):
            common.append('Original episode IDs are not the expected complete release IDs')
        else:
            payload=json.loads(nonidle.read_text()); ranges=payload.get('episodes',payload)
            measured=budget([int(e['length']) for e in episodes],ranges,split)
            measured['metadata_fps']=info.get('fps')
        common.append('Real v2.1 sample/normalization and RGB-action-teacher correspondence checks still required')
    cache=Path(d['qwen_text_cache_dir'])
    if not cache.is_dir(): common.append(f'Qwen128 cache not prepared: {cache}')
    else:
        from scripts.flux2.validate_qwen3_cache import _dataset_prompts, _validate_payload
        if (root/'meta/tasks.jsonl').is_file():
            prompts=list(dict.fromkeys(_dataset_prompts(root)))
            paths=[cache/(hashlib.sha256(p.encode()).hexdigest()+'.qwen3_flux2_len128.pt') for p in prompts]
            missing=[p for p in paths if not p.is_file()]
            if missing: common.append(f'Qwen128 missing {len(missing)}/{len(paths)} prompts')
            elif paths:
                for i in np.linspace(0,len(paths)-1,min(8,len(paths)),dtype=int): _validate_payload(paths[i],128,7680)
    for key in ('mask_sidecar_dir','geometry_sidecar_dir'):
        path=Path(pair['geoeffect']['data']['train']['processor'][key])/'manifest.json'
        if not path.is_file(): teacher.append(f'missing {path}')
    teacher.append('Full selected-task teacher coverage/quality and release-frame provenance not yet certified; old v3 sidecars are not accepted')
    return dict(config_pair_passed=True, measured_budget=measured, imagewam_blockers=common,
                geoeffect_blockers=common+teacher, formal_training_started=False, gpu_used=False,
                status='PREPARED_NOT_LAUNCH_CERTIFIED')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=['clean','all'],default='clean')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--require-arm',choices=['imagewam','geoeffect'])
    a=p.parse_args()
    pair=configs(a.split); rows=check_pair(pair); result=audit_inputs(pair,a.split)
    a.output.mkdir(parents=True,exist_ok=False)
    for arm,c in pair.items(): OmegaConf.save(OmegaConf.create(c),a.output/f'{arm}.yaml')
    parent=OmegaConf.to_container(OmegaConf.load(PUBLISHED),resolve=True)
    for name,payload in [('paired_config_diff.json',rows),('published_to_local_diff.json',differences(parent,pair['imagewam'])),
                         ('readiness.json',result),('source_manifest.json',dict(
                             published_model_revision=MODEL_REVISION,dataset_revision=DATA_REVISION,
                             code_reference_commit='5d4a341ed20a95cdb08f0293f3d44778b9a9e05a',
                             published_config=str(PUBLISHED),split=a.split,
                             budget_choice='released config + appendix: 5 epochs, not an asserted equivalence to body 30k'))]:
        (a.output/name).write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(result,indent=2,ensure_ascii=False))
    if a.require_arm and result[f'{a.require_arm}_blockers']:
        raise SystemExit('BLOCKED: preparation is not launch certification; no job started')


if __name__=='__main__': main()
