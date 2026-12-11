import copy
from pathlib import Path
import sys

from omegaconf import OmegaConf
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/analysis'))
from prepare_robotwin_partial_train_20260909 import CUP_BLOCKER, quality_decision, make_partial_config, make_config


def audit():
    return dict(status='BLOCKED',episodes=2500,task_indices=list(range(50)),
        every_task_has_sampled_2d_and_3d=True,paired_effect_teacher=dict(all_values_and_weights_finite=True),
        blockers=[CUP_BLOCKER])


def test_waiver_is_explicit_and_does_not_relabel_original_audit_as_pass():
    original = audit(); before = copy.deepcopy(original)
    with pytest.raises(ValueError,match='explicit'): quality_decision(original,False)
    result = quality_decision(original,True)
    assert result['status'] == 'READY_WITH_EXPLICIT_CUP_QUALITY_WAIVER'
    assert result['quality_gate_waiver']['original_teacher_audit_status'] == 'BLOCKED'
    assert original == before


@pytest.mark.parametrize('case',['other_task','nonfinite','missing_task','missing_3d','unexplained_status'])
def test_acceptance_never_waives_integrity_or_other_task_problems(case):
    a = audit()
    if case == 'other_task': a['blockers'].append('lift_pot: below existing single-frame teacher floor')
    if case == 'nonfinite': a['paired_effect_teacher']['all_values_and_weights_finite'] = False
    if case == 'missing_task': a['task_indices'].pop()
    if case == 'missing_3d': a['every_task_has_sampled_2d_and_3d'] = False
    if case == 'unexplained_status': a['status'] = 'ERROR'
    with pytest.raises(ValueError): quality_decision(a,True)


def test_pass_needs_no_waiver():
    a = audit(); a.update(status='PASS',blockers=[])
    assert quality_decision(a,False) == dict(status='READY',quality_gate_waiver=None)


def test_all_training_hyperparameters_teacher_and_initialization_unchanged():
    stage,run,mask = Path('/tmp/stage'),Path('/tmp/run'),Path('/tmp/masks')
    parent = make_config('geoeffect',stage,run)
    cfg,delta = make_partial_config(mask,stage,run)
    assert {r['key'] for r in delta} == {'data.train.processor.mask_sidecar_dir','data.val.processor.mask_sidecar_dir','wandb.name'}
    assert OmegaConf.to_container(cfg.model,resolve=True) == OmegaConf.to_container(parent.model,resolve=True)
    assert cfg.resume is None and cfg.seed == 42
    assert cfg.max_steps == 30000 and cfg.save_every == 5000
    assert cfg.batch_size*8*cfg.gradient_accumulation_steps == 384
    assert cfg.model.qwen_context_len == 128 and not cfg.model.mask_enabled
    assert cfg.model.geometric_effect.teacher_3d.version == 'v1'
    assert cfg.model.geometric_effect.alignment.agreement_weight == .5
