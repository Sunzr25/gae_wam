"""CPU regression for the GT index dropped at the first 100-step validation."""
import ast
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import default_collate

import gae_wam.trainer as trainer_module
from gae_wam.trainer import Wan22Trainer
from gae_wam.models.backbones.geometric_effect_alignment import (
    GeometricEffectAlignment, GeometryEffectTargets, TargetGeometryEffectTeacher,
)
from gae_wam.models.backbones.gt_displacement_sidecar import GTDisplacementSidecar
from test_geometric_effect_imagewam_integration import _effect_only_imagewam, _effect_sample
from test_libero_gt_sidecar_20260911 import sidecar

REPO = Path(__file__).resolve().parents[1]
R1 = REPO / 'artifacts/launch_bundles/libero_gt_displacement_20260911_r1/code'
R2 = REPO / 'artifacts/launch_bundles/libero_gt_displacement_20260911_r2/code'


def old_batcher():
    tree = ast.parse((R1/'src/gae_wam/trainer.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Wan22Trainer')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_to_batched_eval_sample')
    method.decorator_list = []
    scope = {'torch': torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), '<r1-eval-batcher>', 'exec'), scope)
    return scope[method.name]


def sample():
    raw = {k: v[0].clone() for k, v in _effect_sample().items()}
    raw.update(video=torch.zeros(3, 2, 16, 32), prompt='move the target',
               action=torch.zeros(4, 3), proprio=torch.zeros(4, 3))
    return raw


def test_uses_actual_fixed_frozen_trainer():
    assert Path(trainer_module.__file__).resolve() == (R2/'src/gae_wam/trainer.py').resolve()


@pytest.mark.parametrize('index', [19, np.int64(19), torch.tensor(19), torch.tensor([19])])
def test_actual_index_batched_without_rng_or_other_field_changes(index):
    raw = sample()
    raw['gt_displacement_sample_index'] = index
    rng = torch.get_rng_state().clone()
    result = Wan22Trainer._to_batched_eval_sample(raw)
    assert torch.equal(rng, torch.get_rng_state())
    assert result['gt_displacement_sample_index'].tolist() == [19]
    assert result['gt_displacement_sample_index'].dtype == torch.int64
    legacy = old_batcher()(raw)
    assert 'gt_displacement_sample_index' not in legacy  
    assert set(result) - set(legacy) == {'gt_displacement_sample_index'}
    for key, value in legacy.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(result[key], value), key
        else:
            assert result[key] == value, key


def test_non_gt_sample_keeps_old_contract():
    raw = sample()
    result = Wan22Trainer._to_batched_eval_sample(raw)
    assert 'gt_displacement_sample_index' not in result
    assert result.keys() == old_batcher()(raw).keys()


@pytest.mark.parametrize('index', [torch.tensor([19, 20]), torch.tensor([[19]])])
def test_mismatched_index_batch_is_rejected(index):
    raw = sample()
    raw['gt_displacement_sample_index'] = index
    with pytest.raises(ValueError, match='evaluation batch'):
        Wan22Trainer._to_batched_eval_sample(raw)


def test_real_export_index_matches_training_collation_and_episode_end():
    store = GTDisplacementSidecar(REPO/'artifacts/libero_gt_displacement_full_20260911_r3')
    for index in [0, int(store.ends[0])-1, 277712]:
        raw = sample()
        raw['gt_displacement_sample_index'] = index
        eval_batch = Wan22Trainer._to_batched_eval_sample(raw)
        train_batch = default_collate([raw])
        a = store.endpoints(eval_batch['gt_displacement_sample_index'])
        b = store.endpoints(train_batch['gt_displacement_sample_index'])
        for x, y in zip(a, b):
            assert torch.equal(x, y) and torch.isfinite(x).all()
        if index in [int(store.ends[0])-1, 277712]:
            assert torch.equal(a[0], a[1])


@pytest.mark.parametrize('valid_3d', [True, False])
def test_eval_batch_to_real_imagewam_gt_loss_matches_training(tmp_path, valid_3d):
    torch.manual_seed(42)
    store, _, _ = sidecar(tmp_path)
    model = _effect_only_imagewam()
    model.geometric_effect_teacher = TargetGeometryEffectTeacher(max_views=2, enable_3d=True)
    model.geometric_effect_module = GeometricEffectAlignment(
        context_dim=4, edit_dim=4, action_dim=3, effect_dim=9, hidden_dim=16,
        edit_weight=1., action_weight=1., agreement_weight=.5, shuffled_action_weight=0.)
    fixed = GeometryEffectTargets(torch.full((1,9), .1), torch.full((1,9), .8),
                                  torch.ones(1,9,dtype=torch.bool), 6, {})
    fixed.validity[:,6:] = valid_3d
    model.geometric_effect_teacher.register_forward_hook(lambda *args: fixed)
    model.geometric_effect_config['gt_world_displacement_sidecar'] = 'toy'
    model._gt_displacement_sidecar = store
    model.eval()
    raw = sample()

    raw['gt_displacement_sample_index'] = 19
    eval_batch = Wan22Trainer._to_batched_eval_sample(raw)
    train_batch = default_collate([raw])
    video, action = torch.randn(1,6,4), torch.randn(1,4,3)
    kwargs = dict(pred_video=video, pred_action=action,
                  noisy_latent=torch.randn_like(video), noisy_action=torch.randn_like(action),
                  timestep_video=torch.full((1,),500.), timestep_action=torch.full((1,),500.),
                  inputs=dict(ref_image_latents=torch.randn(1,6,4), action_is_pad=torch.zeros(1,4,dtype=torch.bool)))
    rng = torch.get_rng_state().clone()
    with torch.no_grad():
        a, _ = model._geometric_effect_training_loss(**kwargs, sample=eval_batch)
        torch.set_rng_state(rng)
        b, _ = model._geometric_effect_training_loss(**kwargs, sample=train_batch)
        assert torch.isfinite(a) and torch.isfinite(b)
        torch.testing.assert_close(a, b, atol=1e-7, rtol=0)
        with pytest.raises(KeyError, match='gt_displacement_sample_index'):
            model._geometric_effect_training_loss(**kwargs, sample=old_batcher()(raw))


def test_r2_changes_only_eval_batcher_not_constructor_train_or_inference():
    for rel in ['src/gae_wam/models/backbones/imagewam.py',
                'src/gae_wam/datasets/lerobot/robot_video_dataset.py',
                'src/gae_wam/models/backbones/gt_displacement_sidecar.py']:
        assert (R1/rel).read_bytes() == (R2/rel).read_bytes(), rel
    old = ast.parse((R1/'src/gae_wam/trainer.py').read_text())
    new = ast.parse((R2/'src/gae_wam/trainer.py').read_text())
    for tree in [old, new]:
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Wan22Trainer')
        cls.body = [n for n in cls.body if not (isinstance(n, ast.FunctionDef) and n.name == '_to_batched_eval_sample')]
    assert ast.dump(old) == ast.dump(new)
