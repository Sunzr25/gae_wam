"""Prepare unchanged clean-v3 GeoEffect recipe with an explicit cup-only quality waiver."""
import argparse
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from gae_wam.datasets.lerobot.partial_mask_store import validate_partial_mask_store
from scripts.data.stage_lerobot_v3_subset import _build_plan
from prepare_robotwin_v3_clean_30k_20260908 import make_config, DATA, PREP
from prepare_robotwin_fastwam_16gpu_20260907 import differences


RETRY = Path('/data/user/mask3dimagewam/runs/robotwin-empty-cup-retry-20260909-r1')
CUP_BLOCKER = 'place_empty_cup: below existing single-frame teacher floor'


def quality_decision(audit, accept_cup):
    blockers = audit.get('blockers', [])
    if audit.get('episodes') != 2500 or audit.get('task_indices') != list(range(50)):
        raise ValueError('Teacher audit does not cover all 50 tasks / 2500 clean episodes')
    if not audit.get('every_task_has_sampled_2d_and_3d'):
        raise ValueError('A task has no sampled 2D/3D supervision; not covered by cup quality waiver')
    if not audit['paired_effect_teacher']['all_values_and_weights_finite']:
        raise ValueError('Non-finite teacher; cannot waive')
    if audit['status'] == 'PASS' and not blockers:
        return dict(status='READY',quality_gate_waiver=None)
    if audit['status'] == 'BLOCKED' and blockers == [CUP_BLOCKER] and accept_cup:
        return dict(status='READY_WITH_EXPLICIT_CUP_QUALITY_WAIVER', quality_gate_waiver=dict(
            task='place_empty_cup',unmodified_original_blockers=blockers,
            authorization='2026-09-09 user requested one cup retry and training commands regardless of quality outcome',
            original_teacher_audit_status='BLOCKED',
            invalid_views_still_disabled=True,other_task_quality_gates_unchanged=True,
            teacher_and_loss_weights_unchanged=True,training_windows_not_dropped=True))
    raise ValueError('Teacher audit blocks training: '+repr(blockers)+'; cup-only acceptance must be explicit')


def make_partial_config(mask, stage, run):
    parent = make_config('geoeffect',stage,run)
    cfg = OmegaConf.create(OmegaConf.to_container(parent,resolve=True))
    for phase in ('train','val'):
        cfg.data[phase].processor.mask_sidecar_dir = str(mask)
    cfg.wandb.name = 'robotwin_v3_clean_geoeffect_partial_cup_retry_30k_8gpu_seed42_20260909'
    delta = differences(OmegaConf.to_container(parent,resolve=True),OmegaConf.to_container(cfg,resolve=True))
    assert {d['key'] for d in delta} <= {'data.train.processor.mask_sidecar_dir','data.val.processor.mask_sidecar_dir','wandb.name'}
    return cfg,delta


def prepare(stage, run, accept_cup):
    summary = json.loads((RETRY/'summary.json').read_text())
    if summary['status'] != 'retry_finished':
        raise ValueError('Bounded cup retry has not finished')
    audit = json.loads((RETRY/'teacher_audit.json').read_text())
    decision = quality_decision(audit,accept_cup)
    mask = Path(summary['mask_root'])
    assert mask.resolve() == Path(audit['mask_root']).resolve()
    mm = json.loads((mask/'manifest.json').read_text())
    accounting = validate_partial_mask_store(mask,mm,check_masks=True)
    expected = np.array([t*550+i for t in range(50) for i in range(50)])
    np.testing.assert_array_equal(np.load(mask/mm['files']['selected_episode_indices']),expected)
    cfg,delta = make_partial_config(mask,stage,run)
    for phase in ('train','val'):
        assert Path(cfg.data[phase].processor.geometry_sidecar_dir).resolve() == Path(audit['geometry_root']).resolve()
    plan,episodes,views = _build_plan(DATA,'robotwin_unified',list(range(50)),550,50,[])
    assert len(episodes) == 2500 and len(views) == 3
    for key in ('flux2_model_path','ae_model_path','action_dit_pretrained_path'):
        with Path(cfg.model[key]).open('rb') as handle: assert handle.read(1), key
    with Path(cfg.data.train.pretrained_norm_stats).open() as handle: json.load(handle)
    assert cfg.model.qwen_context_len == 128 and not cfg.model.mask_enabled
    assert cfg.seed == 42 and cfg.resume is None and cfg.max_steps == 30000
    assert cfg.batch_size*8*cfg.gradient_accumulation_steps == 384 and cfg.save_every == 5000
    report = dict(**decision, teacher_audit=str(RETRY/'teacher_audit.json'), mask_root=str(mask),
        geometry_root=audit['geometry_root'], accounting=accounting, original_quality_blockers=audit['blockers'],
        unchanged_recipe='robotwin_v3_clean_30k_8gpu_20260908', config_changes=delta,
        selected_tasks=50,selected_clean_episodes=2500,train_episodes=2475,val_episodes=25,
        global_batch=384,batch_size_per_gpu=12,gradient_accumulation_steps=4,world_size=8,
        training_seed=42,qwen_context=128,max_steps=30000,save_every=5000,
        retained_steps=list(range(5000,30001,5000)),staged_GiB=sum(p.size_bytes for p in plan)/2**30,
        gpu_training_started=False,inference='action-only; masks/geometry are training-only',
        data_scope='Official unified-v3 30FPS clean-only, same as the successful 8GPU probe and current ImageWAM run; not FastWAM v2.1')
    return cfg,report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--accept-place-empty-cup-low-coverage',action='store_true')
    a = p.parse_args()
    cfg,report = prepare(a.stage,a.run,a.accept_place_empty_cup_low_coverage)
    a.output.mkdir(parents=True,exist_ok=False)
    OmegaConf.save(cfg,a.output/'config.yaml')
    (a.output/'readiness.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.output/'parent_config_diff.json').write_text(json.dumps(report['config_changes'],indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()
