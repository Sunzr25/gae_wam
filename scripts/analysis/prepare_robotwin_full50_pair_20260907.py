"""CPU-only full-50 paired-config and input readiness audit; never trains."""
import argparse
import json
import math
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf

from gae_wam.utils.config_resolvers import register_default_resolvers
from scripts.data.stage_lerobot_v3_subset import _build_plan
from scripts.geometry.export_robotwin2_official_raw import OFFICIAL_TASK_NAMES, _episode_bounds
from scripts.flux2.validate_qwen3_cache import _manifest_prompts, _validate_payload

REPO = Path(__file__).resolve().parents[2]
PREP = Path('/data/user/gae_wam/ImageWAM/data/robotwin2.0/imagewam_prepared')
SIDE_AUDIT = Path('/data/user/mask3dimagewam/maskimagewam/artifacts/robotwin_geoeffect/full50_sidecars_v1/sidecar_audit.json')


def configs(world_size=8):
    assert world_size in (8, 16)
    suffix = '_16gpu' if world_size == 16 else ''
    register_default_resolvers()
    with hydra.initialize_config_dir(config_dir=str(REPO / 'configs'), version_base='1.3'):
        return {arm: OmegaConf.to_container(hydra.compose(config_name='train',
            overrides=[f'task=robotwin_full50_{arm}{suffix}_20260907']), resolve=True)
            for arm in ('imagewam', 'geoeffect')}


def differences(a, b, prefix=''):
    if isinstance(a, dict) and isinstance(b, dict):
        return [item for k in sorted(a.keys() | b.keys())
                for item in differences(a.get(k), b.get(k), f'{prefix}.{k}' if prefix else k)]
    return [] if a == b else [dict(key=prefix, imagewam=a, geoeffect=b)]


def check_pair(pair, world_size=8):
    rows = differences(pair['imagewam'], pair['geoeffect'])
    for row in rows:
        key = row['key']
        allowed = key in ('output_dir', 'wandb.name', 'geometric_effect_learning_rate',
                          'model.geometric_effect') or any(
            key == f'data.{split}.processor.{field}' for split in ('train', 'val') for field in
            ('mask_sidecar_dir', 'geometry_sidecar_dir', 'mask_required', 'geometry_required',
             'mask_sidecar_format', 'sidecar_index_key'))
        assert allowed, f'Unmatched shared configuration: {row}'
    for c in pair.values():
        assert c['resume'] is None and c['target_component_resume'] is None
        assert c['seed'] == 42 and c['max_steps'] == 7100 and c['num_epochs'] == 5
        assert c['batch_size'] * world_size * c['gradient_accumulation_steps'] == 384
        assert c['model']['qwen_context_len'] == 512 and not c['model']['mask_enabled']
        assert c['model']['action_dit_config']['action_dim'] == 14
        assert c['model']['action_dit_pretrained_path'].endswith('action_dit_flux2_4b_robotwin_init.pt')
        for split in ('train', 'val'):
            d = c['data'][split]
            assert d['episode_index_filter'] == dict(mode='periodic_task_prefix', period=550,
                keep_first=50, task_indices=list(range(50)))
            assert d['val_split_level'] == 'episode' and d['val_set_proportion'] == .01
            assert d['qwen_context_len'] == 512 and d['num_frames'] == 17
            assert d['endpoint_frames_only'] and d['video_size'] == [288, 256]
    g = pair['geoeffect']['model']['geometric_effect']
    assert g['enabled'] and g['teacher']['enable_3d'] and g['teacher_3d']['version'] == 'v1'
    assert g['loss_weight'] == .02 and g['training']['coupling_schedule'] == 'joint'
    assert g['alignment']['edit_weight'] == g['alignment']['action_weight'] == 1
    assert g['alignment']['agreement_weight'] == .5
    assert g['alignment']['shuffled_action_weight'] == 0 and g['alignment']['detach_context']
    return rows


def sidecar_blockers(config):
    errors = []
    proc = config['data']['train']['processor']
    for key in ('mask_sidecar_dir', 'geometry_sidecar_dir'):
        manifest = Path(proc[key]) / 'manifest.json'
        if not manifest.is_file():
            errors.append(f'missing {manifest}')
        elif json.loads(manifest.read_text()).get('status') != 'complete':
            errors.append(f'incomplete {manifest}')
    if not SIDE_AUDIT.is_file():
        errors.append(f'missing {SIDE_AUDIT}')
    else:
        a = json.loads(SIDE_AUDIT.read_text())
        if (a.get('status') != 'PASS' or a.get('task_indices') != list(range(50))
                or a.get('episodes') != 2500):
            errors.append('full50 sidecar audit is not complete/PASS')
        for key, field in [('mask_sidecar_dir', 'mask_root'), ('geometry_sidecar_dir', 'geometry_root')]:
            if Path(a.get(field, '/missing')).resolve() != Path(proc[key]).resolve():
                errors.append(f'sidecar audit path mismatch: {field}')
    return errors


def audit(pair, world_size=8):
    c = pair['imagewam']; d = c['data']['train']; root = Path(d['dataset_dirs'][0])
    plan, episodes, views = _build_plan(root, 'robotwin_unified', list(range(50)), 550, 50, [])
    assert len(episodes) == 2500 and len(views) == 3
    starts, ends = _episode_bounds(root, None)
    shuffled = episodes.copy(); np.random.default_rng(42).shuffle(shuffled)
    train, val = np.array(shuffled[:2475]), np.array(shuffled[2475:])
    ntrain, nval = int((ends[train]-starts[train]).sum()), int((ends[val]-starts[val]).sum())
    assert (ntrain, nval) == (545062, 4725)
    assert math.ceil(math.ceil(ntrain / (world_size*c['batch_size'])) / c['gradient_accumulation_steps']) * 5 == 7100
    for key in ('flux2_model_path', 'ae_model_path', 'action_dit_pretrained_path'):
        p = Path(c['model'][key]); assert p.is_file() and p.stat().st_size > 0, str(p)
    assert Path(d['pretrained_norm_stats']).is_file()

    import hashlib
    prompts = list(dict.fromkeys(_manifest_prompts(PREP/'qwen_prompts_clean_len512.json', 512)))
    paths = [Path(d['qwen_text_cache_dir']) / (hashlib.sha256(p.encode()).hexdigest()+'.qwen3_flux2_len512.pt') for p in prompts]
    assert all(p.is_file() for p in paths), 'Qwen512 cache is incomplete'
    for index in np.linspace(0,len(paths)-1,16,dtype=int):
        _validate_payload(paths[index],512,7680)
    missing_raw = [name for name in OFFICIAL_TASK_NAMES
        if not (PREP/'official_raw_clean'/name/'aloha-agilex_clean_50.zip').is_file()]
    return dict(config_pair_passed=True, training_steps_executed=0, gpu_used=False,
        tasks=50, selected_episodes=2500, train_episodes=2475, val_episodes=25,
        train_windows=ntrain, val_windows=nval, optimizer_steps=7100, global_batch=384,
        world_size=world_size, micro_batch=c['batch_size'],
        gradient_accumulation_steps=c['gradient_accumulation_steps'],
        staged_dataset_files=len(plan), staged_dataset_GiB=sum(e.size_bytes for e in plan)/2**30,
        qwen_prompts=len(prompts), qwen_payloads_checked=16,
        raw_clean_archives_present=50-len(missing_raw), missing_raw_clean_tasks=missing_raw,
        imagewam_input_ready=True, geoeffect_blockers=sidecar_blockers(pair['geoeffect']),
        gpu_smoke_passed=False, inference='action-only; no mask or geometry at deployment',
        validation_limitation='Fixed global 1% episode holdout; not all 50 tasks have a validation episode. No simulator success-rate evaluation in this preparation.')


def check_16gpu_transfer(pair):
    """Reuse the measured initializer equality only for unchanged model/seed configs."""
    baseline = REPO / 'artifacts/reports/robotwin_full50_pair_20260907'
    certificate = json.loads((baseline / 'initialization.json').read_text())
    assert certificate['common_initialization_equal'] and not certificate['mismatches']
    changes = {}
    for arm, child in pair.items():
        parent = OmegaConf.to_container(OmegaConf.load(baseline / f'{arm}.yaml'), resolve=True)
        rows = differences(parent, child)
        assert {r['key'] for r in rows} == {'output_dir', 'wandb.name', 'gradient_accumulation_steps'}
        assert parent['model'] == child['model'] and parent['seed'] == child['seed']
        assert parent['mixed_precision'] == child['mixed_precision']
        assert parent['gradient_accumulation_steps'] == 6 and child['gradient_accumulation_steps'] == 3
        changes[arm] = [dict(key=r['key'], parent_8gpu=r['imagewam'], child_16gpu=r['geoeffect']) for r in rows]
    return dict(common_initialization_certificate=str(baseline / 'initialization.json'),
        common_parameter_tensors=len(certificate['records']['imagewam']['common_parameter_hashes']),
        model_seed_precision_unchanged=True, changes=changes,
        note='Reuses the CPU full-model equality audit; no new model construction. GPU count changes distributed sampling/RNG trajectories, not this initializer.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--require-arm',choices=['imagewam','geoeffect'])
    p.add_argument('--world-size',type=int,choices=[8,16],default=8);a=p.parse_args()
    pair=configs(a.world_size);diff=check_pair(pair,a.world_size);result=audit(pair,a.world_size)
    transfer=check_16gpu_transfer(pair) if a.world_size==16 else None
    a.output.mkdir(parents=True,exist_ok=True)
    for arm,c in pair.items():
        OmegaConf.save(OmegaConf.create(c),a.output/f'{arm}.yaml')
    (a.output/'config_diff.json').write_text(json.dumps(diff,indent=2))
    (a.output/'readiness.json').write_text(json.dumps(result,indent=2))
    if transfer:
        (a.output/'8gpu_to_16gpu_diff.json').write_text(json.dumps(transfer,indent=2))
    print(json.dumps(result,indent=2),flush=True)
    if a.require_arm=='geoeffect' and result['geoeffect_blockers']:
        raise SystemExit('BLOCKED: full-50 GeoEffect teacher sidecars are not ready; no training launched.')


if __name__=='__main__':main()
