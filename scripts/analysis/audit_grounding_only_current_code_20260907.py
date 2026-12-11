"""CPU numeric audit only."""
import copy
import hashlib
import json
from pathlib import Path

import torch
from gae_wam.models.backbones.geometric_effect_alignment import GeometricEffectAlignment, GeometryEffectTargets


def digest(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():h.update(name.encode());h.update(value.numpy().tobytes())
    return h.hexdigest()


def main():
    torch.set_num_threads(2);records=[]
    for mode in ['valid','partial','all_invalid','zero_noise','nonfinite_weights','already_zero']:
        torch.manual_seed(42)
        parent=GeometricEffectAlignment(context_dim=8,edit_dim=8,action_dim=4,effect_dim=12,hidden_dim=16,
                                       agreement_weight=0 if mode=='already_zero' else .5,global_reduction_enabled=True)
        parent_hash=digest(parent);after_parent=torch.get_rng_state()
        torch.manual_seed(42)
        child=GeometricEffectAlignment(context_dim=8,edit_dim=8,action_dim=4,effect_dim=12,hidden_dim=16,
                                      agreement_weight=0,global_reduction_enabled=True)
        assert digest(child)==parent_hash and torch.equal(after_parent,torch.get_rng_state())
        context=torch.randn(3,5,8,requires_grad=True);edit=torch.randn(3,4,8,requires_grad=True);action=torch.randn(3,4,4,requires_grad=True)
        values=torch.randn(3,12,requires_grad=True);weights=torch.rand(3,12,requires_grad=True)
        validity=torch.ones(3,12,dtype=torch.bool);noise=torch.tensor([0.,.5,1.])
        if mode=='partial':validity[:,::2]=False
        if mode=='all_invalid':validity[:]=False
        if mode=='zero_noise':noise[:]=0
        if mode=='nonfinite_weights':
            with torch.no_grad():weights[0,0]=float('nan');weights[1,0]=float('inf')
        targets=GeometryEffectTargets(values=values,weights=weights,validity=validity,two_d_dim=9)
        kwargs=dict(context_tokens=context,edit_delta_tokens=edit,action_tokens=action,targets=targets,sample_weight=noise)
        a=parent(**kwargs);b=child(**kwargs)
        image_loss=edit.square().mean();action_loss=action.square().mean();base=.5*image_loss+action_loss
        coefficient=.02*.37
        agreement=coefficient*parent.agreement_weight*a.losses['edit_action_agreement']
        full=base+coefficient*a.total_loss;ground=base+coefficient*b.total_loss
        numerical=float(abs((full-ground-agreement).detach()))
        assert numerical<1e-6
        for key in ['edit_teacher','action_teacher','shuffled_action_ranking']:
            torch.testing.assert_close(a.losses[key],b.losses[key],rtol=0,atol=0)

        params=[edit,action,context,values,weights]+list(child.parameters())
        cg=torch.autograd.grad(ground,params,retain_graph=True,allow_unused=True)
        reference=base+coefficient*(b.losses['edit_teacher']+b.losses['action_teacher'])
        rg=torch.autograd.grad(reference,params,retain_graph=True,allow_unused=True)
        error=max(float((x-y).abs().max()) for x,y in zip(cg,rg) if x is not None and y is not None)

        pg=torch.autograd.grad(full-agreement,[edit,action]+list(parent.parameters()),retain_graph=True,allow_unused=True)
        cross=max(float((x-y).abs().max()) for x,y in zip([cg[0],cg[1]]+list(cg[5:]),pg) if x is not None and y is not None)
        assert error<1e-6 and cross<1e-6
        assert all(x is None for x in cg[2:5])
        grounding_grads=torch.autograd.grad(b.total_loss,[edit,action],retain_graph=True)
        if mode in ['valid','partial','already_zero']:
            assert all(g.abs().sum()>0 for g in grounding_grads)
        assert torch.isfinite(ground)
        records.append(dict(mode=mode,loss_difference_error=numerical,gradient_error=error,cross_parent_gradient_error=cross,
                            parameter_sha256=parent_hash,initialization_rng_equal=True,
                            edit_ground_gradient_norm=float(grounding_grads[0].norm()),action_ground_gradient_norm=float(grounding_grads[1].norm()),
                            context_and_teacher_detached=True,native_image_action_losses_retained=True))
    for bad in [float('nan'),float('inf')]:
        bad_values=values.detach().clone();bad_values[0,0]=bad
        try:child(**dict(kwargs,targets=GeometryEffectTargets(bad_values,weights,validity,9)))
        except ValueError as e:records.append(dict(mode='nonfinite_teacher_value',outcome='raises_ValueError_not_finite_loss',message=str(e)))
        else:raise AssertionError('Expected existing teacher nonfinite guard')
    out=Path('artifacts/reports/geoeffect_grounding_paired_20260907/A_grounding_only')
    out.mkdir(parents=True,exist_ok=True)
    (out/'gradient_regression_report.json').write_text(json.dumps(dict(scope='Current-code toy audit, not verified historical 4B initialization',records=records),indent=2)+'\n')
    print(json.dumps(records,indent=2))


if __name__=='__main__':main()
