"""CPU checks against the configs of the actual completed E3/E1 runs."""
from pathlib import Path
import subprocess

from omegaconf import OmegaConf

from scripts.analysis.prepare_robotwin_h_tuning_20260917 import (
    PARENT, differences, make_config, validate_config,
)

RUNS = Path('/data/user/mask3dimagewam/runs/robotwin-h-tuning-clean-20260917')
REPO = Path(__file__).resolve().parents[1]
LAUNCH = REPO/'scripts/flux2/submit_robotwin_h_e3_full30k_8gpu_20260920.sh'


def load(path):
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True)


def full_at_recorded_paths(recorded):
    parent = load(PARENT)
    stage = Path(recorded['data']['train']['dataset_dirs'][0]).parent
    full = make_config(parent, 'e3_weakagree', stage,
                       Path(recorded['output_dir']), 30000, 30000)
    validate_config(full, parent, 'e3_weakagree')

    full.pop('hydra')
    return full


def test_full_e3_preserves_actual_6k_recipe_and_schedule():
    old = load(RUNS/'e3_weakagree-seed42-sched30000-stop6000-r1/config.yaml')
    full = full_at_recorded_paths(old)
    assert {d['key'] for d in differences(old, full)} == {'stop_after_steps', 'wandb.name'}
    assert full['max_steps'] == 30000 and full['stop_after_steps'] is None
    assert full['warmup_steps'] == 1500
    assert full['resume'] is None and full['target_component_resume'] is None
    assert full['save_every'] == 0 and not full['save_training_state']
    assert full['eval_every'] == 0


def test_full_e3_vs_actual_full_e1_only_changes_agreement():
    e1 = load(RUNS/'e1_balanced-seed42-sched30000-stop30000-r1/config.yaml')
    full = full_at_recorded_paths(e1)
    delta = differences(e1, full)
    assert {d['key'] for d in delta} == {
        'wandb.name', 'model.geometric_effect.alignment.agreement_weight',
    }
    g = full['model']['geometric_effect']
    assert g['loss_weight'] == .01 and g['alignment']['agreement_weight'] == .25


def test_launcher_selects_full_training_and_rejects_bad_arguments():
    subprocess.run(['bash', '-n', str(LAUNCH)], check=True)
    text = LAUNCH.read_text()
    assert 'train) MODE=train30k' in text
    assert 'preflight) MODE=preflight30k' in text
    assert 'e3_weakagree "$MODE"' in text
    for args in [('resume',), ('preflight', 'extra')]:
        result = subprocess.run(['bash', str(LAUNCH), *args], capture_output=True)
        assert result.returncode == 2
