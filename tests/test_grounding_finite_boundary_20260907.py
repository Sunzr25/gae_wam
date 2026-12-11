import torch

from gae_wam.models.backbones.geometric_effect_alignment import GeometryEffectTargets
from scripts.analysis.grounding_only_finite_boundary_20260907 import finite_teacher_targets
from scripts.analysis.validate_grounding_finite_boundary_20260907 import audit


def test_nonfinite_dimensions_not_supervised_as_zero_motion():
    value=torch.tensor([[1.,float('nan'),float('inf'),-float('inf')]],requires_grad=True)
    validity=torch.tensor([[True,False,True,True]])
    target=GeometryEffectTargets(value,torch.ones_like(value),validity,1)
    fixed=finite_teacher_targets(target)
    assert fixed.validity.tolist()==[[True,False,False,False]]
    assert fixed.values.tolist()==[[1.,0.,0.,0.]]
    assert not fixed.values.requires_grad
    assert torch.isnan(target.values[0,1])


def test_finite_loss_difference_and_gradients():
    report=audit()
    assert len(report['rows'])==24
    assert max(r['loss_difference_error'] for r in report['rows'])<5e-7
    assert max(r['gradient_error'] for r in report['rows'])==0.
    assert all(r['post_init_rng_equal'] for r in report['rows'])
