import json
from pathlib import Path

from hydra import compose, initialize_config_dir
import numpy as np
from omegaconf import OmegaConf
import pytest
import torch
from torch import nn

from gae_wam.models.backbones.cached_effect_targets import cached_effect_targets
from gae_wam.models.backbones.imagewam import ImageWAM
from scripts.data.prepare_astribot_candidate_effect_cache import merge_episode
from scripts.flux2.train_astribot_four_30k import FourTask30kTrainer, prune_weights
from tests.test_geometric_effect_imagewam_integration import _effect_sample

REPO = Path(__file__).resolve().parents[1]


def configs(profile, monkeypatch):
    for k, v in dict(ASTRIBOT_RUN_DIR='/tmp/test-run', ASTRIBOT_PREPARED_ROOT='/tmp/test-data',
                     ASTRIBOT_MAX_STEPS='30000', ASTRIBOT_EPOCHS='11').items():
        monkeypatch.setenv(k, v)
    with initialize_config_dir(config_dir=str(REPO / 'configs'), version_base='1.3'):
        return [OmegaConf.to_container(compose(config_name='train', overrides=[f'task=astribot_{profile}_{method}_30k']), resolve=True)
                for method in ('imagewam', 'geoeffect')]


@pytest.mark.parametrize('profile', ('basketball', 'fold_towel', 'penholder', 'pack_gift'))
def test_effective_configs_match_outside_teacher(profile, monkeypatch):
    iw, geo = configs(profile, monkeypatch)
    assert iw['max_steps'] == geo['max_steps'] == 30000
    assert iw['batch_size'] * 8 * iw['gradient_accumulation_steps'] == 64
    assert iw['save_every'] == iw['eval_every'] == 5000
    assert iw['model']['action_dit_pretrained_path'] is None
    assert iw['model']['qwen_context_len'] == 512 and not iw['model']['mask_enabled']
    effect = geo['model'].pop('geometric_effect')
    assert effect['teacher']['enable_3d'] and effect['teacher_3d']['version'] == 'v1'
    assert effect['alignment']['agreement_weight'] == .5 and effect['loss_weight'] == .02
    for split in ('train', 'val'):
        assert geo['data'][split].pop('teacher_cache_root').endswith('/assets/teacher_candidate_fk_v1')
        assert 'AstribotCachedEffectDataset' in geo['data'][split]['_target_']
        geo['data'][split]['_target_'] = iw['data'][split]['_target_']
    geo['wandb']['name'] = iw['wandb']['name']
    assert iw == geo


def toy_model(geometric_effect=None):

    video = nn.Module()
    video.transformer = nn.Module()
    video.transformer.img_in = nn.Linear(4, 4)
    action = nn.Linear(34, 34)
    action.action_dim = 34
    mot = nn.ModuleList([video, action])
    return ImageWAM(video, action, mot, nn.Identity(), text_dim=8, proprio_dim=34,
                    stack='flux2', qwen_context_len=512, geometric_effect_config=geometric_effect)


def test_public_parameter_initialization_matches(monkeypatch):
    _, cfg = configs('basketball', monkeypatch)
    torch.manual_seed(42)
    iw = toy_model()
    torch.manual_seed(42)
    geo = toy_model(cfg['model']['geometric_effect'])
    public = iw.state_dict()
    assert public and all(torch.equal(value, geo.state_dict()[key]) for key, value in public.items())
    assert set(geo.state_dict()) - set(public)


@pytest.mark.parametrize('valid_mode', ('all', 'partial', 'none'))
def test_cached_34d_effect_loss_and_gradients(valid_mode, monkeypatch):
    _, cfg = configs('basketball', monkeypatch)
    torch.manual_seed(42)
    model = toy_model(cfg['model']['geometric_effect'])
    model._training_step = 500
    values = torch.randn(2, 12, requires_grad=True)
    weights = torch.full((2, 12), .6, requires_grad=True)
    valid = torch.ones(2, 12, dtype=torch.bool)
    if valid_mode == 'partial':
        valid[0, :] = False
        valid[1, 3:9] = False
    elif valid_mode == 'none':
        valid[:] = False
    sample = dict(cached_effect_values=values, cached_effect_weights=weights, cached_effect_validity=valid)
    video = torch.randn(2, 6, 4, requires_grad=True)
    action = torch.randn(2, 16, 34, requires_grad=True)
    current = torch.randn(2, 6, 4, requires_grad=True)
    args = dict(pred_video=video, pred_action=action, noisy_latent=torch.randn_like(video),
                noisy_action=torch.randn_like(action), timestep_video=torch.full((2,), 500.),
                timestep_action=torch.full((2,), 500.),
                inputs={'ref_image_latents': current, 'action_is_pad': torch.zeros(2, 16, dtype=torch.bool)})
    loss, metrics = model._geometric_effect_training_loss(**args, sample=sample)
    assert torch.isfinite(loss) and metrics['geometric_effect/teacher/three_d_enabled'] == 1
    gradients = torch.autograd.grad(loss, (video, action), retain_graph=True)
    if valid_mode == 'none':
        assert loss == 0 and all(g.count_nonzero() == 0 for g in gradients)
    else:
        assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in gradients)


    target = cached_effect_targets(sample, batch_size=2, device='cpu')
    class FixedTeacher(nn.Module):
        enable_3d = True
        def forward(self, **kwargs):
            return target
    model.geometric_effect_teacher = FixedTeacher()
    online, _ = model._geometric_effect_training_loss(**args, sample=_effect_sample())
    torch.testing.assert_close(loss, online, rtol=0, atol=0)
    other = torch.autograd.grad(online, (video, action), retain_graph=True)
    for a, b in zip(gradients, other):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    loss.backward()
    assert current.grad is None and values.grad is None and weights.grad is None

    (video.square().mean() + action.square().mean()).backward()
    assert video.grad.abs().sum() > 0 and action.grad.abs().sum() > 0


@pytest.mark.parametrize('bad', (float('nan'), float('inf')))
def test_nonfinite_cache_rejected(bad):
    sample = dict(cached_effect_values=torch.zeros(1, 12), cached_effect_weights=torch.ones(1, 12),
                  cached_effect_validity=torch.ones(1, 12, dtype=torch.bool))
    sample['cached_effect_values'][0, 9] = bad
    with pytest.raises(ValueError, match='Nonfinite'):
        cached_effect_targets(sample, batch_size=1, device='cpu')


def test_real_teacher_candidate_preserved_and_frame_mismatch_rejected():
    base = Path('/data/user/mask3dimagewam/data/astribot_four_tasks_full_v1')
    selection = json.loads((REPO / 'artifacts/astribot_four_task_imagewam_20260910_r1/selection.json').read_text())
    record = next(r for rows in selection['profiles']['basketball']['splits'].values() for r in rows if r['global_episode'] == 0)
    mask_record = json.loads((base / 'masks/basketball_target/episodes.jsonl').read_text().splitlines()[0])
    with np.load(base / 'teachers/basketball_target/episode-000000.npz') as z:
        merged = merge_episode(z, record, mask_record)
        assert not z['validity'][:, 9:].any()
        assert np.array_equal(merged['validity'][:, 9:], z['candidate_validity'])
        valid = merged['validity'][:, 9:]
        assert np.array_equal(merged['values'][:, 9:][valid], z['candidate_xyz_normalized'][valid])
        wrong = dict(mask_record, global_start=mask_record['global_start'] + 1)
        with pytest.raises(ValueError, match='frame identity'):
            merge_episode(z, record, wrong)


def test_checkpoint_retention_scoped_to_new_weights(tmp_path):
    for n in (5000, 10000, 15000, 20000, 25000, 30000):
        (tmp_path / f'step_{n:06d}.pt').write_bytes(b'toy')
    (tmp_path / 'do_not_touch.pt').write_bytes(b'history')
    prune_weights(tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {'step_025000.pt', 'step_030000.pt', 'do_not_touch.pt'}


def test_offline_eval_keeps_teacher_fields():
    sample = dict(video=torch.zeros(3, 2, 32, 32), action=torch.zeros(16, 34), proprio=torch.zeros(1, 34),
                  prompt='task', action_is_pad=torch.zeros(16, dtype=torch.bool),
                  cached_effect_values=torch.zeros(12), cached_effect_weights=torch.ones(12),
                  cached_effect_validity=torch.ones(12, dtype=torch.bool))
    batched = FourTask30kTrainer._to_batched_eval_sample(sample)
    assert all(batched[k].shape == (1, 12) for k in sample if k.startswith('cached_effect_'))


def test_cached_dataset_preserves_native_samples_and_frame_lookup(tmp_path, monkeypatch):
    from gae_wam.datasets.astribot_cached_effect import AstribotCachedEffectDataset
    from gae_wam.datasets.astribot_single_task import AstribotSingleTaskDataset
    from gae_wam.datasets.lerobot.robot_video_dataset import RobotVideoDataset
    from tests.test_astribot_basketball import poses
    x = poses(20)
    stats = {k: {'default': {'global_min': x.min(0).tolist(), 'global_max': x.max(0).tolist(),
                            'global_q01': x.min(0).tolist(), 'global_q99': x.max(0).tolist()}}
             for k in ('state', 'action')}
    (tmp_path / 'stats.json').write_text(json.dumps(stats))
    np.savez(tmp_path / 'state.npz', state=x, command=x)
    np.save(tmp_path / 'rgb.npy', np.full((20, 288, 320, 3), 127, np.uint8))
    rows = [dict(frames=20, state_action_file='state.npz', rgb_file='rgb.npy',
                 profile='penholder', task='clean the pens on the table',
                 global_episode=i, root_index=0, episode_index=i, offset=i * 20) for i in range(2)]
    (tmp_path / 'train.json').write_text(json.dumps(rows))
    target = tmp_path / 'teacher'
    target.mkdir()
    (target / 'manifest.json').write_text(json.dumps(dict(admission='candidate_fk_uncalibrated_v1', profile='penholder', episodes=rows)))
    np.save(target / 'values.npy', np.arange(40 * 12, dtype=np.float32).reshape(40, 12))
    np.save(target / 'weights.npy', np.ones((40, 12), np.float32))
    np.save(target / 'validity.npy', np.ones((40, 12), bool))
    monkeypatch.setattr(RobotVideoDataset, '_get_cached_qwen_context',
                        lambda *a: (torch.zeros(512, 4), torch.ones(512, dtype=torch.bool)))
    args = (tmp_path, 'train', tmp_path / 'stats.json', tmp_path)
    iw = AstribotSingleTaskDataset(*args, is_training_set=True)
    geo = AstribotCachedEffectDataset(*args, teacher_cache_root=target, is_training_set=True)
    for index in (0, 19, 20, 39):
        torch.manual_seed(42)
        a = iw[index]
        torch.manual_seed(42)
        b = geo[index]
        for key in a:
            if torch.is_tensor(a[key]):
                assert torch.equal(a[key], b[key])
            else:
                assert a[key] == b[key]
        assert b['cached_effect_values'][0] == index * 12
    assert (~geo[39]['action_is_pad']).sum() == 1
