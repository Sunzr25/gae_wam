"""CPU numerical contract only; does not manufacture simulator GT labels."""
import copy

import pytest
import torch

from gae_wam.models.backbones.geometric_effect_alignment import (
    GeometricEffectAlignment, GeometryEffectTargets,
)
from gae_wam.models.backbones.gt_displacement_targets import replace_with_gt_world_displacement


def fixture():
    torch.manual_seed(42)
    parent = GeometryEffectTargets(torch.randn(3, 12, requires_grad=True),
                                   torch.rand(3, 12, requires_grad=True),
                                   torch.ones(3, 12, dtype=torch.bool), 9,
                                   {'three_d_pair_valid_fraction': torch.tensor(2/3)})
    parent.validity[2, 9:] = False
    current = torch.tensor([[1., 2., 3.], [-2., -1., .5], [0., 0., 0.]], dtype=torch.float64, requires_grad=True)
    delta = torch.tensor([[.02, -.04, .06], [-.06, .04, -.02], [0., 0., 0.]], dtype=torch.float64)
    endpoint = (current.detach() + delta).requires_grad_()
    kwargs = dict(current_position_world=current, endpoint_position_world=endpoint,
                  gt_pair_valid=torch.ones(3, dtype=torch.bool), xyz_scale=torch.tensor([.2, .2, .2]))
    return parent, kwargs


def test_only_xyz_values_change_no_rng_mutation_and_no_teacher_gradient():
    parent, kwargs = fixture()
    original = parent.values.detach().clone()
    rng = torch.get_rng_state().clone()
    gt = replace_with_gt_world_displacement(parent, **kwargs)
    assert torch.equal(rng, torch.get_rng_state())
    assert torch.equal(parent.values, original)
    assert torch.equal(gt.values[:, :9], parent.values[:, :9])
    assert torch.equal(gt.weights, parent.weights)
    assert torch.equal(gt.validity, parent.validity)
    assert gt.metrics == parent.metrics
    torch.testing.assert_close(gt.values[:2, 9:], torch.tensor([[.1, -.2, .3], [-.3, .2, -.1]]))
    assert torch.equal(gt.values[2, 9:], torch.zeros(3))
    assert not gt.values.requires_grad and not gt.weights.requires_grad


def test_world_translation_cancels_and_time_reversal_changes_sign():
    parent, kwargs = fixture()
    gt = replace_with_gt_world_displacement(parent, **kwargs)
    translated = dict(kwargs, current_position_world=kwargs['current_position_world']+10,
                      endpoint_position_world=kwargs['endpoint_position_world']+10)
    torch.testing.assert_close(replace_with_gt_world_displacement(parent, **translated).values, gt.values)
    reverse = dict(kwargs, current_position_world=kwargs['endpoint_position_world'],
                   endpoint_position_world=kwargs['current_position_world'])
    torch.testing.assert_close(replace_with_gt_world_displacement(parent, **reverse).values[:, 9:], -gt.values[:, 9:])


@pytest.mark.parametrize('bad', ['nan', 'inf', 'invalid', 'shape', 'scale_zero', 'scale_nan', 'validity_float'])
def test_refuse_bad_gt_on_parent_support_instead_of_changing_support(bad):
    parent, kwargs = fixture()
    if bad in ('nan', 'inf'):
        kwargs['current_position_world'] = kwargs['current_position_world'].detach().clone()
        kwargs['current_position_world'][0, 0] = float(bad)
    elif bad == 'invalid': kwargs['gt_pair_valid'][0] = False
    elif bad == 'shape': kwargs['endpoint_position_world'] = torch.zeros(3, 2)
    elif bad == 'scale_zero': kwargs['xyz_scale'][0] = 0
    elif bad == 'scale_nan': kwargs['xyz_scale'][1] = float('nan')
    else: kwargs['gt_pair_valid'] = kwargs['gt_pair_valid'].float()
    with pytest.raises(ValueError):
        replace_with_gt_world_displacement(parent, **kwargs)


def test_invalid_gt_outside_parent_support_keeps_2d_and_finite_values():
    parent, kwargs = fixture()
    kwargs['current_position_world'] = kwargs['current_position_world'].detach().clone()
    kwargs['current_position_world'][2] = float('nan')
    kwargs['gt_pair_valid'][2] = False
    gt = replace_with_gt_world_displacement(parent, **kwargs)
    assert torch.isfinite(gt.values).all()
    assert torch.equal(gt.values[:, :9], parent.values[:, :9])
    assert torch.equal(gt.validity, parent.validity)


@pytest.mark.parametrize('all_invalid', [False, True])
def test_existing_loss_and_gradient_contract(all_invalid):
    parent, kwargs = fixture()
    if all_invalid:
        parent.validity[:] = False
        kwargs['gt_pair_valid'][:] = False
        kwargs['current_position_world'] = torch.full((3, 3), float('nan'))
    gt = replace_with_gt_world_displacement(parent, **kwargs)
    model = GeometricEffectAlignment(context_dim=8, edit_dim=8, action_dim=7,
                                    effect_dim=12, hidden_dim=16,
                                    edit_weight=1., action_weight=1., agreement_weight=.5,
                                    shuffled_action_weight=0., detach_context=True,
                                    global_reduction_enabled=True)
    other = copy.deepcopy(model)
    context = torch.randn(3, 4, 8, requires_grad=True)
    edit = torch.randn(3, 5, 8, requires_grad=True)
    action = torch.randn(3, 16, 7, requires_grad=True)
    inputs = dict(context_tokens=context, edit_delta_tokens=edit, action_tokens=action,
                  sample_weight=torch.tensor([.5, 1., 0.]))
    a = model(**inputs, targets=parent)
    b = other(**inputs, targets=gt)
    assert torch.equal(a.edit_effect, b.edit_effect) and torch.equal(a.action_effect, b.action_effect)
    for key in ('geo_2d_edit', 'geo_2d_action', 'edit_action_agreement'):
        assert torch.equal(a.losses[key], b.losses[key])

    assert model.shuffled_action_weight == other.shuffled_action_weight == 0.
    base = .5*edit.square().mean() + action.square().mean()
    difference = .02*(b.losses['edit_teacher']-a.losses['edit_teacher']
                     + b.losses['action_teacher']-a.losses['action_teacher'])
    torch.testing.assert_close(.02*b.total_loss-.02*a.total_loss, difference, atol=1e-7, rtol=1e-5)
    loss = base + .02*b.total_loss
    assert torch.isfinite(loss)
    grads = torch.autograd.grad(loss, (edit, action, context, parent.values, parent.weights),
                                retain_graph=True, allow_unused=True)
    assert all(torch.isfinite(g).all() for g in grads[:2])
    assert all(g is None for g in grads[2:])
    if all_invalid:
        assert b.total_loss.item() == 0.
        assert all(g.abs().sum() > 0 for g in grads[:2])
    else:
        for key, branch in [('edit_teacher', edit), ('action_teacher', action)]:
            assert torch.autograd.grad(b.losses[key], branch, retain_graph=True)[0].abs().sum() > 0
