import ast
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from gae_wam.models.backbones.gt_displacement_sidecar import GTDisplacementSidecar
from gae_wam.models.backbones.geometric_effect_alignment import (
    GeometryEffectTargets, GeometricEffectAlignment, TargetGeometryEffectTeacher,
)


def sidecar(tmp_path):
    root, geometry = tmp_path/'gt', tmp_path/'parent'
    root.mkdir()
    geometry.mkdir()
    (root/'completion.json').write_text(json.dumps(dict(status='READY', observation_offsets=[0,16],frames=60)))
    positions = np.arange(180,dtype=np.float64).reshape(60,3)*.001
    np.save(root/'positions_world.npy',positions)
    for name, values in [('episode_starts',[0,20]), ('episode_ends',[20,60])]:
        for directory in [root,geometry]:
            np.save(directory/f'{name}.npy', np.array(values,dtype=np.int64))
    return GTDisplacementSidecar(root,geometry), root, geometry


def test_exact_endpoint_and_episode_clipping_no_rng(tmp_path):
    store, _, _ = sidecar(tmp_path)
    torch.manual_seed(42)
    rng = torch.get_rng_state().clone()
    current,end = store.endpoints(torch.tensor([0,4,19,20,59]))
    torch.testing.assert_close(current, torch.from_numpy(store.positions[[0,4,19,20,59]].copy()))
    torch.testing.assert_close(end, torch.from_numpy(store.positions[[16,19,19,36,59]].copy()))
    assert torch.equal(rng,torch.get_rng_state())


def test_geometry_index_mismatch_fails(tmp_path):
    _, root, geom = sidecar(tmp_path)
    np.save(geom/'episode_ends.npy',np.array([19,60]))
    with pytest.raises(ValueError,match='indexing differ'):
        GTDisplacementSidecar(root,geom)


@pytest.mark.parametrize('indices',[[-1],[60]])
def test_outside_dataset_does_not_drop_or_retry(tmp_path,indices):
    store,_,_ = sidecar(tmp_path)
    with pytest.raises(IndexError):
        store.endpoints(torch.tensor(indices))


def test_real_loss_assembly_matches_direct_substitution(tmp_path):
    from test_geometric_effect_imagewam_integration import _effect_only_imagewam, _effect_sample
    store,_,_ = sidecar(tmp_path)
    model = _effect_only_imagewam()
    model.geometric_effect_teacher = TargetGeometryEffectTeacher(max_views=2,enable_3d=True)
    model.geometric_effect_module = GeometricEffectAlignment(
        context_dim=4,edit_dim=4,action_dim=3,effect_dim=9,hidden_dim=16,
        edit_weight=1.,action_weight=1.,agreement_weight=.5,shuffled_action_weight=0.)
    parent_targets = GeometryEffectTargets(torch.full((2,9),.1),torch.full((2,9),.8),
                                           torch.ones(2,9,dtype=torch.bool),6,{})
    expected = store.replace(parent_targets,torch.tensor([0,20]),model.geometric_effect_teacher.xyz_scale)
    parent_targets.validity[1,6:] = False
    expected.validity[1,6:] = False
    expected.values[1,6:] = 0.


    control = copy.deepcopy(model)
    model.geometric_effect_teacher.register_forward_hook(lambda *args: parent_targets)
    control.geometric_effect_teacher.register_forward_hook(lambda *args: expected)
    model.geometric_effect_config['gt_world_displacement_sidecar'] = 'toy'
    model._gt_displacement_sidecar = store
    sample = _effect_sample()
    sample['gt_displacement_sample_index'] = torch.tensor([0,20])
    torch.manual_seed(9)
    video = torch.randn(2,6,4,requires_grad=True)
    action = torch.randn(2,4,3,requires_grad=True)
    context = torch.randn(2,6,4,requires_grad=True)
    kwargs = dict(pred_video=video,pred_action=action,noisy_latent=torch.randn_like(video),
                  noisy_action=torch.randn_like(action),timestep_video=torch.full((2,),500.),
                  timestep_action=torch.full((2,),500.),
                  inputs=dict(ref_image_latents=context, action_is_pad=torch.zeros(2,4,dtype=torch.bool)), sample=sample)
    rng = torch.get_rng_state().clone()
    a,_ = model._geometric_effect_training_loss(**kwargs)
    torch.set_rng_state(rng)
    b,_ = control._geometric_effect_training_loss(**kwargs)
    torch.testing.assert_close(a,b,atol=1e-7,rtol=0)
    grads_a = torch.autograd.grad(a,(video,action,context),allow_unused=True,retain_graph=True)
    grads_b = torch.autograd.grad(b,(video,action,context),allow_unused=True)
    for x,y in zip(grads_a[:2],grads_b[:2]):
        assert x.abs().sum()>0 and torch.isfinite(x).all()
        torch.testing.assert_close(x,y,atol=1e-7,rtol=0)
    assert grads_a[2] is grads_b[2] is None


def test_frozen_model_changes_no_constructor_or_inference_function():
    repo=Path(__file__).resolve().parents[1]
    root=repo/'artifacts/launch_bundles/libero_gt_displacement_20260911_r1/code'
    name='src/gae_wam/models/backbones/imagewam.py'
    def methods(path):
        tree=ast.parse(path.read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ImageWAM')
        return {n.name:ast.dump(n) for n in cls.body if isinstance(n,ast.FunctionDef)}
    a,b=methods(repo/name),methods(root/name)
    assert set(a)==set(b)
    assert [k for k in a if a[k]!=b[k]]==['_geometric_effect_training_loss']
