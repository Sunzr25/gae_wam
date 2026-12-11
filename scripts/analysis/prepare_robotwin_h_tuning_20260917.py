"""Prepare a small clean-only H-GPU search; no model loading or simulator calls."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[2]
PARENT = Path('/data/user/mask3dimagewam/runs/robotwin-partial-training-20260909/geoeffect-30k-8gpu-seed42-r1/config.yaml')
BUNDLE = REPO / 'artifacts/launch_bundles/robotwin_partial_training_20260909_r1/source.tar'
SIDECARS = ('mask_sidecar_dir', 'geometry_sidecar_dir', 'mask_required',
            'geometry_required', 'mask_sidecar_format', 'sidecar_index_key')
TRIALS = {
    'e0_reference': dict(method='EffectWAM', action_lr=1e-4, video_lr=1e-4, geo=.02, agreement=.5,
                         rationale='Current scientific recipe at the same short-run budget; ramp remains 100 steps.'),
    'e1_balanced': dict(method='EffectWAM', action_lr=1e-4, video_lr=3e-5, geo=.01, agreement=.5,
                        rationale='Lower visual LR; weaker and slower auxiliary supervision.'),
    'e2_weakgeo': dict(method='EffectWAM', action_lr=1e-4, video_lr=3e-5, geo=.005, agreement=.5,
                       rationale='Only global geometry weight differs from e1.'),
    'e3_weakagree': dict(method='EffectWAM', action_lr=1e-4, video_lr=3e-5, geo=.01, agreement=.25,
                         rationale='Only explicit agreement weight differs from e1.'),
    'e4_lowlr': dict(method='EffectWAM', action_lr=5e-5, video_lr=1e-5, geo=.01, agreement=.5,
                     rationale='Optional conservative backbone LR profile; head LR remains 1e-4.'),
    'i1_matched': dict(method='ImageWAM', action_lr=1e-4, video_lr=3e-5, geo=0, agreement=None,
                       rationale='ImageWAM control matched to e1/e2/e3 public optimization recipe.'),
}


def differences(a, b, prefix=''):
    if isinstance(a, dict) and isinstance(b, dict):
        return [x for key in sorted(a.keys() | b.keys())
                for x in differences(a.get(key), b.get(key), f'{prefix}.{key}'.strip('.'))]
    return [] if a == b else [dict(key=prefix, parent=a, candidate=b)]


def make_config(parent, trial, stage, run, steps=6000, scheduler_horizon=None):
    if steps not in (6000, 30000):
        raise ValueError('Use a standalone 6k screen or a fresh 30k final run')
    horizon = steps if scheduler_horizon is None else scheduler_horizon
    if (horizon, steps) not in ((6000, 6000), (30000, 6000), (30000, 30000)):
        raise ValueError('Expected legacy 6k, 30k-schedule/6k-stop, or full 30k')
    spec = TRIALS[trial]
    c = copy.deepcopy(parent)
    c.update(output_dir=str(run), seed=42, resume=None, max_steps=horizon,
             stop_after_steps=steps if steps < horizon else None, max_wall_time_seconds=None,
             batch_size=12, gradient_accumulation_steps=4,
             learning_rate=spec['action_lr'], action_learning_rate=spec['action_lr'],
             video_learning_rate=spec['video_lr'], proprio_learning_rate=spec['action_lr'],
             geometric_effect_learning_rate=1e-4,
             warmup_steps=horizon//20, save_every=0, save_training_state=False,
             keep_latest_state_only=False, eval_every=0, log_every=50)
    c['hydra'] = {'run': {'dir': str(run / 'hydra')}, 'job': {'chdir': False}}
    c['wandb']['name'] = f'robotwin_clean_h8_{trial}_{steps}steps_seed42_finalonly_20260917'
    if steps < horizon:
        c['wandb']['name'] += f'_sched{horizon}'
    for phase in ('train', 'val'):
        c['data'][phase]['dataset_dirs'] = [str(stage / 'robotwin_unified')]
        c['data'][phase]['qwen_text_cache_dir'] = str(stage / 'qwen128')
        processor = c['data'][phase]['processor']
        if spec['method'] == 'ImageWAM':
            for key in SIDECARS:
                processor.pop(key, None)
        else:
            processor['mask_sidecar_dir'] = str(stage / 'mask_sidecar')
            processor['geometry_sidecar_dir'] = str(stage / 'geometry_sidecar')
    if spec['method'] == 'ImageWAM':
        c['model'].pop('geometric_effect')
        c['geometric_effect_learning_rate'] = None
    else:
        g = c['model']['geometric_effect']
        g.update(loss_weight=spec['geo'], loss_start_step=0,
                 loss_ramp_steps=100 if trial == 'e0_reference' else horizon//20)
        g['alignment']['agreement_weight'] = spec['agreement']
    return c


def final_checkpoint_step(c):
    """Actual run endpoint; max_steps can instead denote the scheduler horizon."""
    horizon, stop = c['max_steps'], c.get('stop_after_steps')
    if (horizon, stop) not in ((6000, None), (30000, 6000), (30000, None)):
        raise ValueError('Unsupported HPO scheduler/stop combination')
    return horizon if stop is None else stop


def validate_config(c, parent, trial):
    final_checkpoint_step(c)
    assert c['warmup_steps'] == c['max_steps']//20
    assert c['max_wall_time_seconds'] is None and c['resume'] is None
    assert c['save_every'] == 0 and c['save_training_state'] is False
    assert c['keep_latest_state_only'] is False
    assert c['batch_size'] * 8 * c['gradient_accumulation_steps'] == 384
    assert c['model']['qwen_context_len'] == 128 and c['model']['mask_enabled'] is False
    assert c['model']['loss'] == parent['model']['loss']
    for phase in ('train', 'val'):
        for key in ('video_augmentation', 'pretrained_norm_stats', 'episode_filter',
                    'nonidle_filter_path', 'val_set_proportion'):
            assert c['data'][phase].get(key) == parent['data'][phase].get(key), (phase, key)
    if TRIALS[trial]['method'] == 'EffectWAM':
        g, original = c['model']['geometric_effect'], parent['model']['geometric_effect']
        assert g['loss_ramp_steps'] == (100 if trial == 'e0_reference' else c['max_steps']//20)
        for key in ('teacher', 'teacher_3d', 'training', 'geo_loss', 'view_effect',
                    'min_training_sigma', 'max_training_sigma', 'noise_weight_mode'):
            assert g[key] == original[key], key
        permitted = {'loss_weight', 'loss_ramp_steps', 'alignment.agreement_weight'}
        assert {r['key'] for r in differences(original, g)} <= permitted
    else:
        assert 'geometric_effect' not in c['model']


def prepare(trial, stage, run, output, code_root, steps=6000, scheduler_horizon=None):


    sys.path.insert(0, str(code_root / 'scripts/analysis'))
    from prepare_robotwin_partial_train_20260909 import prepare as audit_parent
    _, old_readiness = audit_parent(stage, run, True)
    parent = OmegaConf.to_container(OmegaConf.load(PARENT), resolve=True)
    c = make_config(parent, trial, stage, run, steps, scheduler_horizon)
    validate_config(c, parent, trial)
    output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(OmegaConf.create(c), output / 'config.yaml')
    (output / 'parent_config.yaml').write_text(OmegaConf.to_yaml(OmegaConf.create(parent)))
    (output / 'parent_config_diff.json').write_text(json.dumps(differences(parent, c), indent=2)+'\n')
    report = dict(trial=trial, **TRIALS[trial], ready=True, parent_config=str(PARENT),
        source_bundle=str(BUNDLE), code_root=str(code_root), data_scope='unified-v3 clean-only',
        tasks=50, clean_demos=2500, train_demos=2475, val_demos=25,
        global_batch=384, training_seed=42, max_steps=c['max_steps'],
        stop_after_steps=c['stop_after_steps'], actual_training_steps=steps,
        scheduler_horizon=c['max_steps'], warmup_steps=c['warmup_steps'],
        checkpoint_policy=dict(periodic_checkpoints=False, optimizer_state=False,
            final_weights=f'checkpoints/weights/step_{steps:06d}.pt',
            resumable=False, selected_configs_retrain_from_base=True),
        source_mask_root=old_readiness['mask_root'],
        source_geometry_root=old_readiness['geometry_root'],
        data_stage_GiB=old_readiness['staged_GiB'],
        inherited_teacher_quality_waiver=old_readiness['quality_gate_waiver'],
        gpu_smoke_performed=False, training_started=False,
        common_initialization='Frozen parent initialization code; public modules constructed before auxiliary head. Full model hash comparison not performed in CPU preflight.',
        current_sweep_is_not_a_single_factor_ablation=True)
    (output / 'readiness.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)
    return report


def completion_record(run):
    """Validate final-only output without loading model tensors."""
    c = OmegaConf.to_container(OmegaConf.load(run/'config.yaml'), resolve=True)
    step = final_checkpoint_step(c)
    expected = run/'checkpoints/weights'/f'step_{step:06d}.pt'
    assert c['resume'] is None and c['save_every'] == 0 and c['save_training_state'] is False
    assert expected.is_file() and expected.stat().st_size > 0, 'Final checkpoint missing'
    assert list((run/'checkpoints/weights').glob('*.pt')) == [expected], 'Unexpected intermediate checkpoint'
    assert not list((run/'checkpoints/state').glob('step*')), 'Unexpected optimizer state'
    return dict(trial=run.name, step=step, scheduler_horizon=c['max_steps'],
        stop_after_steps=c.get('stop_after_steps'), initialized_from_base=True,
        final_weights=str(expected), intermediate_checkpoints=False,
        optimizer_state=False, evaluation_started=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trial', choices=TRIALS, required=True)
    p.add_argument('--stage', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--code-root', type=Path, required=True)
    p.add_argument('--steps', type=int, choices=[6000, 30000], default=6000)
    p.add_argument('--scheduler-horizon', type=int, choices=[30000], default=None,
                   help='Keep the full 30k schedule while stopping at --steps; no resume')
    a = p.parse_args()
    prepare(a.trial, a.stage, a.run, a.output, a.code_root, a.steps, a.scheduler_horizon)
