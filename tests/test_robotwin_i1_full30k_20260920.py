"""CPU regression against actual I1 6k and E3 full30k saved configs."""
import json
from pathlib import Path
import subprocess

from omegaconf import OmegaConf

from scripts.analysis.prepare_robotwin_h_tuning_20260917 import (
    PARENT, SIDECARS, differences, make_config, validate_config,
)

RUNS = Path('/data/user/mask3dimagewam/runs/robotwin-h-tuning-clean-20260917')
REPO = Path(__file__).resolve().parents[1]
LAUNCH = REPO/'scripts/flux2/submit_robotwin_h_i1_full30k_8gpu_20260920.sh'
SCREEN = RUNS/'i1_matched-seed42-sched30000-stop6000-r1'


def load(path):
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True)


def full_at_recorded_paths(recorded):
    parent = load(PARENT)
    stage = Path(recorded['data']['train']['dataset_dirs'][0]).parent
    full = make_config(parent, 'i1_matched', stage,
                       Path(recorded['output_dir']), 30000, 30000)
    validate_config(full, parent, 'i1_matched')
    full.pop('hydra')  
    return full


def test_full_i1_preserves_actual_screen_recipe_and_scheduler():
    old = load(SCREEN/'config.yaml')
    full = full_at_recorded_paths(old)
    assert {d['key'] for d in differences(old, full)} == {'stop_after_steps', 'wandb.name'}
    assert full['max_steps'] == 30000 and full['stop_after_steps'] is None
    assert full['warmup_steps'] == 1500 and full['lr_scheduler_type'] == 'cosine'
    assert full['resume'] is None and full['target_component_resume'] is None
    assert full['save_every'] == 0 and not full['save_training_state']
    assert full['eval_every'] == 0 and full['mixed_precision'] == 'bf16'
    assert full['batch_size'] * 8 * full['gradient_accumulation_steps'] == 384
    assert full['action_learning_rate'] == full['proprio_learning_rate'] == 1e-4
    assert full['video_learning_rate'] == 3e-5
    assert 'geometric_effect' not in full['model']
    assert not full['model']['mask_enabled']
    assert full['model']['qwen_context_len'] == 128


def test_i1_matches_actual_full_e3_except_auxiliary_method_components():
    e3 = load(RUNS/'e3_weakagree-seed42-sched30000-stop30000-r1/config.yaml')
    full = full_at_recorded_paths(e3)
    expected = {'wandb.name', 'model.geometric_effect', 'geometric_effect_learning_rate'}
    expected.update(f'data.{phase}.processor.{key}'
                    for phase in ('train', 'val') for key in SIDECARS)
    assert {d['key'] for d in differences(e3, full)} == expected
    for phase in ('train', 'val'):
        assert not set(SIDECARS) & set(full['data'][phase]['processor'])


def test_actual_screen_has_no_optimizer_state_for_exact_resume():
    completion = json.loads((SCREEN/'completion.json').read_text())
    assert completion['step'] == 6000 and not completion['optimizer_state']
    assert load(SCREEN/'config.yaml')['save_training_state'] is False
    assert list((SCREEN/'checkpoints/state').iterdir()) == []


def test_submission_selects_full_training_and_rejects_wrong_args():
    subprocess.run(['bash', '-n', str(LAUNCH)], check=True)
    text = LAUNCH.read_text()
    assert 'train) MODE=train30k' in text
    assert 'preflight) MODE=preflight30k' in text
    assert 'i1_matched "$MODE"' in text
    assert LAUNCH.stat().st_mode & 0o111 == 0o111
    for args in [('resume',), ('preflight', 'extra')]:
        result = subprocess.run(['bash', str(LAUNCH), *args], capture_output=True)
        assert result.returncode == 2
