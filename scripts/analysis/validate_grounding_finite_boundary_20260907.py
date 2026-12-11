"""Certify only the isolated loss-boundary candidate, not historical 4B identity."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from gae_wam.models.backbones.geometric_effect_alignment import GeometricEffectAlignment, GeometryEffectTargets
from scripts.analysis.grounding_only_finite_boundary_20260907 import FiniteTeacherAlignment


def digest(module):
    h=hashlib.sha256()
    for k,v in module.state_dict().items():
        h.update(k.encode());h.update(v.detach().numpy().tobytes())
    return h.hexdigest()


def audit():
    torch.set_num_threads(1);rows=[]


    dims=dict(context_dim=128,edit_dim=128,action_dim=7,effect_dim=12,hidden_dim=256,
        edit_weight=1.,action_weight=1.,shuffled_action_weight=0.,huber_beta=.1,
        detach_context=True,global_reduction_enabled=True)
    for case in ['finite','partial','all_invalid','nonfinite_invalid','nonfinite_marked_valid','all_nonfinite','nonfinite_weights_noise','agreement_already_zero']:
        torch.manual_seed(42)
        legacy=GeometricEffectAlignment(**dims,agreement_weight=0. if case=='agreement_already_zero' else .5)
        reference_digest=digest(legacy);reference_rng=torch.get_rng_state()
        torch.manual_seed(42);full=FiniteTeacherAlignment(**dims,agreement_weight=legacy.agreement_weight)
        assert digest(full)==reference_digest and torch.equal(reference_rng,torch.get_rng_state())
        torch.manual_seed(42);child=FiniteTeacherAlignment(**dims,agreement_weight=0.)
        assert digest(child)==reference_digest and torch.equal(reference_rng,torch.get_rng_state())
        context=torch.randn(4,3,128,requires_grad=True);edit=torch.randn(4,3,128,requires_grad=True)
        action=torch.randn(4,16,7,requires_grad=True);value=torch.randn(4,12,requires_grad=True)
        weight=torch.rand(4,12,requires_grad=True);valid=torch.ones(4,12,dtype=torch.bool)
        noise=torch.tensor([0.,.5,1.,1.])
        with torch.no_grad():
            if case=='partial':valid[:,::2]=False
            if case=='all_invalid':valid[:]=False
            if case in ['nonfinite_invalid','nonfinite_marked_valid']:
                value[0,0]=float('nan');value[1,10]=float('inf');value[2,11]=-float('inf')
                if case=='nonfinite_invalid':valid[0,0]=valid[1,10]=valid[2,11]=False
            if case=='all_nonfinite':value[:]=float('nan')
            if case=='nonfinite_weights_noise':
                weight[0,0]=float('nan');weight[1,10]=float('inf');noise[2]=float('nan');noise[3]=float('inf')
        kwargs=dict(context_tokens=context,edit_delta_tokens=edit,action_tokens=action,
            targets=GeometryEffectTargets(value,weight,valid,9),sample_weight=noise)
        a=full(**kwargs);b=child(**kwargs)
        base=edit.square().mean()+action.square().mean()
        retained_equal=all(torch.equal(a.losses[k],b.losses[k]) for k in ['edit_teacher','action_teacher','shuffled_action_ranking'])
        assert retained_equal
        finite_error=None;finite_grad_error=None
        if bool(torch.isfinite(value).all()):
            old=legacy(**kwargs)
            finite_error=float(abs(old.total_loss-a.total_loss).detach());assert finite_error==0.
            oldgrad=torch.autograd.grad(old.total_loss,[edit,action]+list(legacy.parameters()),retain_graph=True)
            newgrad=torch.autograd.grad(a.total_loss,[edit,action]+list(full.parameters()),retain_graph=True)
            finite_grad_error=max(float((x-y).abs().max()) for x,y in zip(oldgrad,newgrad));assert finite_grad_error==0.
        for coefficient in [0.,.02*.37,.02]:
            contribution=coefficient*full.agreement_weight*a.losses['edit_action_agreement']
            parent_total=base+coefficient*a.total_loss;child_total=base+coefficient*b.total_loss
            diff=float(abs(parent_total-child_total-contribution).detach());assert diff<5e-7
            pg=torch.autograd.grad(parent_total-contribution,[edit,action]+list(full.parameters()),retain_graph=True)
            cg=torch.autograd.grad(child_total,[edit,action]+list(child.parameters()),retain_graph=True)
            grad=max(float((x-y).abs().max()) for x,y in zip(pg,cg));assert grad<1e-6
            assert torch.isfinite(child_total) and all(torch.isfinite(g).all() for g in cg)
            detached=torch.autograd.grad(child_total,[context,value,weight],allow_unused=True,retain_graph=True)
            assert all(g is None for g in detached)
            ge=torch.autograd.grad(b.losses['edit_teacher'],edit,retain_graph=True)[0]
            ga=torch.autograd.grad(b.losses['action_teacher'],action,retain_graph=True)[0]
            if case in ['finite','partial','nonfinite_marked_valid']:
                assert ge.norm()>0 and ga.norm()>0
            if case in ['all_invalid','all_nonfinite']:
                assert b.total_loss==0 and all(g.norm()>0 for g in cg[:2])
            rows.append(dict(case=case,global_coefficient=coefficient,loss_difference_error=diff,gradient_error=grad,
                finite_input_vs_unpatched_loss_error=finite_error,finite_input_vs_unpatched_gradient_error=finite_grad_error,
                common_effect_head_init_sha256=reference_digest,post_init_rng_equal=True,retained_terms_equal=retained_equal,
                teacher_context_detached=True,edit_ground_gradient_norm=float(ge.norm()),action_ground_gradient_norm=float(ga.norm())))
    return dict(status='ISOLATED_BOUNDARY_TESTS_PASS_NOT_FORMAL_TRAINING_CERTIFICATE',rows=rows,
        shared_safety_change='Nonfinite target dimensions receive validity=false; native image/action windows retained. Both reference and child use it.',
        scope='Actual-sized effect heads; fixed tensor base losses, not full ImageWAM/ActionDiT initialization or historical teacher code.',
        production_code_modified=False,training_started=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    result=audit();args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
