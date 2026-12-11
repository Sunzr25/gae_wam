import json
from pathlib import Path

from hydra import compose, initialize_config_dir
import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

from scripts.data.prepare_astribot_four_task_imagewam import build_plan, episode_key, PROFILES
from gae_wam.datasets.astribot_single_task import AstribotSingleTaskDataset
from tests.test_astribot_basketball import poses

REPO = Path(__file__).resolve().parents[1]


def test_full_selection_no_cap_no_leak_and_historical_validation():
    full = json.loads((REPO / 'artifacts/astribot_four_tasks_full_v1/plan.json').read_text())
    history = {}
    for name in PROFILES:
        history[name] = {s: [json.loads(l) for l in (REPO / f'artifacts/astribot_real_masks/selection_budget_1700_v4/{name}_{s}.jsonl').read_text().splitlines() if l]
                         for s in ('train', 'validation')}
    a = build_plan(full, history)
    assert a == build_plan(full, history)
    for name, spec in a['profiles'].items():
        tr, va = ({episode_key(r) for r in spec['splits'][s]} for s in ('train', 'validation'))
        assert not tr & va
        assert len(va) == 50 and len(tr) == full['profiles'][name]['num_episodes'] - 50
        assert {episode_key(r) for r in history[name]['validation']} <= va
        assert sum(spec['frames'].values()) == full['profiles'][name]['num_frames']


@pytest.mark.parametrize('name', PROFILES)
def test_resolved_training_contract(name, monkeypatch):
    for k, v in dict(ASTRIBOT_RUN_DIR='/tmp/test-run', ASTRIBOT_PREPARED_ROOT='/tmp/test-data',
                     ASTRIBOT_MAX_STEPS='30000', ASTRIBOT_EPOCHS='10').items():
        monkeypatch.setenv(k, v)
    with initialize_config_dir(config_dir=str(REPO / 'configs'), version_base='1.3'):
        parent = compose(config_name='train', overrides=['task=astribot_basketball_imagewam_pilot'])
        cfg = compose(config_name='train', overrides=[f'task=astribot_{name}_imagewam_full'])
    assert OmegaConf.to_container(cfg.model, resolve=True) == OmegaConf.to_container(parent.model, resolve=True)
    for k in ('batch_size','gradient_accumulation_steps','mixed_precision','learning_rate',
              'action_learning_rate','video_learning_rate','proprio_learning_rate','seed',
              'weight_decay','warmup_steps','lr_scheduler_type','resume'):
        assert cfg[k] == parent[k]
    assert cfg.data.train.override_instruction is None and cfg.data.val.override_instruction is None
    assert all('/'+name+'/' in p for p in cfg.data.train.dataset_dirs)
    assert cfg.model.mask_enabled is False and cfg.model.qwen_context_len == 512
    assert cfg.save_every == 10000 and cfg.save_training_state and cfg.keep_latest_state_only


def test_per_episode_text_no_basketball_prompt_leak(tmp_path, monkeypatch):
    from gae_wam.datasets.lerobot.robot_video_dataset import RobotVideoDataset
    x = poses(20)
    stats = {k: {'default': {'global_min': x.min(0).tolist(), 'global_max': x.max(0).tolist(),
                            'global_q01': x.min(0).tolist(), 'global_q99': x.max(0).tolist()}}
             for k in ('state', 'action')}
    (tmp_path/'stats.json').write_text(json.dumps(stats))
    np.savez(tmp_path/'state.npz', state=x, command=x)
    np.save(tmp_path/'rgb.npy', np.full((20,288,320,3),127,np.uint8))
    rows = [dict(frames=20, state_action_file='state.npz', rgb_file='rgb.npy',
                 profile='penholder', task=task) for task in ('clean the pens on the table', 'put the brushes and pens into the good luck pen holder')]
    (tmp_path/'train.json').write_text(json.dumps(rows))
    seen = []
    def fake_context(self, prompt):
        seen.append(prompt)
        return torch.full((512,4), len(seen), dtype=torch.float32), torch.ones(512,dtype=torch.bool)
    monkeypatch.setattr(RobotVideoDataset, '_get_cached_qwen_context', fake_context)
    d = AstribotSingleTaskDataset(tmp_path, 'train', tmp_path/'stats.json', tmp_path, augment=False)
    first, second = d[0], d[20]
    assert 'basketball' not in first['prompt'] + second['prompt']
    assert first['prompt'] != second['prompt']
    assert len(seen) == 2 and torch.equal(d[0]['text_hidden_states'], first['text_hidden_states'])
    assert second['video'].shape == (3,2,288,320) and second['action'].shape == (16,34)
    assert (~d[39]['action_is_pad']).sum() == 1
    assert not any('mask' in k or 'teacher' in k for k in second if k != 'text_attention_mask')
