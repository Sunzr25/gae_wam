"""CPU checks for the initialization-only towel retrain; never launch training."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from omegaconf import OmegaConf

from scripts.analysis.prepare_astribot_towel_fluxinit_20260921 import (
    EXPECTED_MISSING, child_config, config_diff, parent, materialize,
)
from scripts.flux2.train_astribot_towel_fluxinit import TowelFluxInitTrainer, validate_config
from scripts.flux2.train_astribot_basketball import BasketballTrainer
from gae_wam.models.backbones.action_dit_flux2 import ActionDiTFlux2
from gae_wam.models.backbones.flux2_imports import ensure_flux2_importable
from gae_wam.models.backbones.imagewam import ImageWAM

PACKET = Path('/data/user/mask3dimagewam/maskimagewam/artifacts/astribot_towel_fluxinit_20260921_r1')


def config(method):
    return OmegaConf.to_container(OmegaConf.load(parent(method) / 'config.yaml'), resolve=True)


@pytest.mark.parametrize('method', ('imagewam', 'geoeffect'))
def test_only_initialization_retention_and_paths_change(method):
    old = config(method)
    new = child_config(old, method)
    for key in ('learning_rate', 'video_learning_rate', 'action_learning_rate', 'warmup_steps',
                'lr_scheduler_type', 'batch_size', 'gradient_accumulation_steps', 'seed',
                'max_steps', 'mixed_precision', 'eval_every', 'eval_num_samples'):
        assert old[key] == new[key]
    model = copy.deepcopy(new['model'])
    model['action_dit_pretrained_path'] = None
    assert model == old['model']
    assert new['save_every'] == 0 and not new['save_training_state']
    assert new['resume'] is None
    assert new == OmegaConf.to_container(OmegaConf.load(PACKET / 'configs' / f'{method}.yaml'), resolve=False)
    assert config_diff(old, new)


def test_final_only_save_guard(monkeypatch):
    calls = []
    monkeypatch.setattr(BasketballTrainer, 'save_checkpoint', lambda self, **kw: calls.append(self.global_step))
    stub = SimpleNamespace(global_step=5000, save_training_state=False)
    with pytest.raises(ValueError, match='only final'):
        TowelFluxInitTrainer.save_checkpoint(stub)

    trainer = object.__new__(TowelFluxInitTrainer)
    trainer.global_step, trainer.save_training_state = 30000, False
    trainer.save_checkpoint()
    assert calls == [30000]
    trainer.save_training_state = True
    with pytest.raises(ValueError):
        trainer.save_checkpoint()


@pytest.mark.parametrize('field,value', [('resume', '/old/state'), ('max_steps', 6000),
    ('save_every', 5000), ('save_training_state', True), ('stop_after_steps', 6000)])
def test_wrong_budget_or_resume_rejected(field, value):
    cfg = child_config(config('imagewam'), 'imagewam')
    cfg[field] = value
    with pytest.raises(ValueError):
        validate_config(OmegaConf.create(cfg))


def test_actual_action_loader_preserves_fresh_34d_io_and_rng(tmp_path):
    ensure_flux2_importable(config('imagewam')['model']['flux2_src_path'])
    small = dict(action_dim=34, hidden_dim=16, num_heads=2, attn_head_dim=8,
                 num_layers_double=1, num_layers_single=1, mlp_ratio=2)
    torch.manual_seed(42)
    old = ActionDiTFlux2(**small)
    rng = torch.get_rng_state().clone()
    transferred = {k: torch.full_like(v, .123) for k, v in old.state_dict().items()
                   if k not in EXPECTED_MISSING}
    init = tmp_path / 'foundation.pt'
    torch.save({'state_dict': transferred}, init)
    torch.manual_seed(42)
    new = ActionDiTFlux2.from_pretrained(small, str(init), device='cpu', torch_dtype=torch.float32)
    assert torch.equal(rng, torch.get_rng_state())
    for key, value in new.state_dict().items():
        assert torch.equal(value, old.state_dict()[key] if key in EXPECTED_MISSING else transferred[key])
    assert new.action_encoder.in_features == new.head.linear.out_features == 34

    def public_model(geo=None):
        video = nn.Module()
        video.transformer = nn.Module()
        video.transformer.img_in = nn.Linear(4, 4)
        action = ActionDiTFlux2.from_pretrained(small, str(init), device='cpu', torch_dtype=torch.float32)
        return ImageWAM(video, action, nn.ModuleList([video, action]), nn.Identity(),
                        text_dim=8, proprio_dim=34, stack='flux2', qwen_context_len=512,
                        geometric_effect_config=geo)
    torch.manual_seed(42)
    baseline = public_model()
    torch.manual_seed(42)
    effect = public_model(config('geoeffect')['model']['geometric_effect'])
    assert all(torch.equal(v, effect.state_dict()[k]) for k, v in baseline.state_dict().items())
    assert set(effect.state_dict()) - set(baseline.state_dict())


def test_prepared_packet_preserves_data_and_teacher():
    for method in ('imagewam', 'geoeffect'):
        for name in ('dataset_stats.json', 'train.json', 'validation.json', 'preparation_summary.json'):
            assert json.loads((PACKET / 'assets' / method / name).read_text()) == json.loads((parent(method) / 'assets' / name).read_text())
    report = json.loads((PACKET / 'initialization_validation.json').read_text())
    assert report['keys_exactly_equal'] == 114 and report['passed']
    assert set(report['missing_keys_expected_fresh_io']) == EXPECTED_MISSING
    assert not report['trained_robotwin_or_libero_weights_used']


def test_materialize_refuses_existing_run(tmp_path):
    with pytest.raises(FileExistsError):
        materialize(PACKET, 'imagewam', tmp_path)


def test_materialized_config_is_resolved_and_run_local(tmp_path, monkeypatch):
    run = tmp_path / 'new-run'
    monkeypatch.setenv('ASTRIBOT_RUN_DIR', str(run))
    monkeypatch.setenv('ASTRIBOT_PREPARED_ROOT', str(tmp_path / 'cache'))
    materialize(PACKET, 'geoeffect', run)
    cfg = OmegaConf.load(run / 'launch_config/train.yaml')
    validate_config(cfg)
    assert cfg.output_dir == str(run)
    assert cfg.data.train.teacher_cache_root == str(run / 'assets/teacher_candidate_fk_v1')
    assert '${' not in (run / 'launch_config/train.yaml').read_text()
    assert (run / 'code/scripts/flux2/train_astribot_towel_fluxinit.py').is_file()


def test_eval_retains_teacher_fields():
    sample = dict(video=torch.zeros(3, 2, 32, 32), action=torch.zeros(16, 34),
                  proprio=torch.zeros(1, 34), prompt='fold towel',
                  action_is_pad=torch.zeros(16, dtype=torch.bool),
                  cached_effect_values=torch.zeros(12), cached_effect_weights=torch.ones(12),
                  cached_effect_validity=torch.ones(12, dtype=torch.bool))
    out = TowelFluxInitTrainer._to_batched_eval_sample(sample)
    assert all(out[k].shape == (1, 12) for k in sample if k.startswith('cached_effect_'))


def test_real_towel_decode_and_both_dataset_readers(tmp_path):
    import cv2
    from scripts.data.prepare_astribot_basketball_pilot import prepare_one
    from gae_wam.datasets.astribot_single_task import AstribotSingleTaskDataset
    from gae_wam.datasets.astribot_cached_effect import AstribotCachedEffectDataset
    cv2.setNumThreads(1)
    assets = PACKET / 'assets' / 'imagewam'
    frozen = json.loads((assets / 'train.json').read_text())

    selected = [next(r for r in frozen if r['root_index'] == i) for i in (0, 1)]
    (tmp_path / 'train').mkdir()
    done = [prepare_one((r, 'train', tmp_path)) for r in selected]
    assert done == selected
    (tmp_path / 'train.json').write_text(json.dumps(done))
    kwargs = dict(prepared_root=tmp_path, split='train',
                  pretrained_norm_stats=assets / 'dataset_stats.json',
                  qwen_text_cache_dir=assets / 'qwen512',
                  qwen_context_len=512, is_training_set=True, augment=True)
    baseline = AstribotSingleTaskDataset(**kwargs)
    effect = AstribotCachedEffectDataset(**kwargs,
        teacher_cache_root=PACKET / 'assets/geoeffect/teacher_candidate_fk_v1')
    for i in (0, int(baseline.ends[0]), len(baseline)-1):
        torch.manual_seed(42)
        a = baseline[i]
        torch.manual_seed(42)
        b = effect[i]
        for key in ('video', 'action', 'proprio', 'action_is_pad', 'text_hidden_states', 'text_attention_mask'):
            assert torch.equal(a[key], b[key]), key
            assert torch.isfinite(a[key]).all(), key
        assert a['action'].shape == (16, 34)
        assert a['video'].shape == (3, 2, 288, 320)
        assert b['cached_effect_values'].shape == (12,)


@pytest.mark.parametrize('valid_mode', ('all', 'partial', 'none'))
def test_retained_effect_supervision_finite_and_gradient(valid_mode):
    video = nn.Module()
    video.transformer = nn.Module()
    video.transformer.img_in = nn.Linear(4, 4)
    action = nn.Linear(34, 34)
    action.action_dim = 34
    model = ImageWAM(video, action, nn.ModuleList([video, action]), nn.Identity(),
        text_dim=8, proprio_dim=34, stack='flux2', qwen_context_len=512,
        geometric_effect_config=config('geoeffect')['model']['geometric_effect'])
    model._training_step = 500
    valid = torch.ones(2, 12, dtype=torch.bool)
    if valid_mode == 'partial':
        valid[0] = False
        valid[1, 9:] = False
    elif valid_mode == 'none':
        valid[:] = False
    targets = torch.randn(2, 12, requires_grad=True)
    weights = torch.full((2, 12), .6, requires_grad=True)
    image = torch.randn(2, 6, 4, requires_grad=True)
    actions = torch.randn(2, 16, 34, requires_grad=True)
    current = torch.randn_like(image, requires_grad=True)
    loss, _ = model._geometric_effect_training_loss(
        sample=dict(cached_effect_values=targets, cached_effect_weights=weights, cached_effect_validity=valid),
        pred_video=image, pred_action=actions, noisy_latent=torch.randn_like(image),
        noisy_action=torch.randn_like(actions), timestep_video=torch.full((2,), 500.),
        timestep_action=torch.full((2,), 500.),
        inputs={'ref_image_latents': current, 'action_is_pad': torch.zeros(2, 16, dtype=torch.bool)})
    assert torch.isfinite(loss)
    grads = torch.autograd.grad(loss, (image, actions), retain_graph=True)
    assert all(torch.isfinite(g).all() for g in grads)
    assert all(g.abs().sum() > 0 for g in grads) if valid_mode != 'none' else loss == 0
    (loss + image.square().mean() + actions.square().mean()).backward()
    assert image.grad.abs().sum() > 0 and actions.grad.abs().sum() > 0
    assert current.grad is None and targets.grad is None and weights.grad is None
