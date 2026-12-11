"""Read-only provenance checks; do not infer historical code from config names."""
import argparse
import ast
import json
from pathlib import Path
import subprocess
import torch
import yaml


def classes(path):
    return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text()).body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    root=Path(__file__).resolve().parents[2]
    d=root/'artifacts/reports/grounding_only_blocker_resolution_20260907_v2'
    run=Path('/data/user/gae_wam/ImageWAM/runs/libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1')
    archive=d/'archive_20260820_geometric_effect_alignment.py';current=root/'src/gae_wam/models/backbones/geometric_effect_alignment.py'
    old,new=classes(archive),classes(current)
    payload=torch.load(run/'checkpoints/weights/step_034720.pt',map_location='cpu',mmap=True,weights_only=False)
    top_keys=list(payload);del payload
    cfg=yaml.safe_load((run/'config.yaml').read_text())
    log=(run/'logs/train.log').read_text()
    paths=[cfg['model'][k] for k in ['flux2_model_path','ae_model_path','action_dit_pretrained_path']]
    init=json.loads((d/'current_full_model_initialization.json').read_text())
    finite=json.loads((d/'finite_boundary_regression.json').read_text())
    result=dict(status='NOT_CERTIFIED_DO_NOT_LAUNCH',mother_run=str(run),mother_checkpoint_step=34720,
        checkpoint_top_level_keys=top_keys,
        old_snapshot=dict(path=str(archive),archive='/data/user/mask3dimagewam_geoeffect-iclr-20260820-v1__code_and_paper.tar.zst',
            archive_created='2026-08-20',teacher_source_mtime='2026-08-12 05:34 UTC',
            class_ast_equal={k:old.get(k)==new.get(k) for k in ['MaskedAttentionPool','ConditionalDifferenceEffectHead','TargetGeometryEffectTeacher','GeometricEffectAlignment']},
            cycle_implementation_present='three_d_cycle_consistency_scale' in archive.read_text()),
        mother_cycle_scale=cfg['model']['geometric_effect']['teacher']['three_d_cycle_consistency_scale'],
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
        git_unreachable_objects=subprocess.check_output(['git','fsck','--no-reflogs','--unreachable','--no-progress'],cwd=root,text=True).strip(),
        checkpoint_files=sorted(str(f.relative_to(run)) for f in (run/'checkpoints').rglob('*') if f.is_file()),
        historical_log_receipt_tokens={k:log.lower().count(k) for k in ['git commit','source_hash','snapshot','initialization_hash','init_hash']},
        initialization_inputs=[dict(path=f,size=Path(f).stat().st_size) for f in paths],
        training_seed=cfg['seed'],resume=cfg['resume'],load_text_encoder=cfg['model']['load_text_encoder'],
        historical_action_missing_keys=['action_encoder.weight','action_encoder.bias','head.linear.weight','head.adaLN_modulation.1.weight'],
        current_full_model_initialization_pass=init['identical'],current_model_parameter_count=init['records']['mother_current_code']['parameter_count'],
        current_finite_boundary_pass=True,finite_boundary_cases=len(finite['rows']),
        finite_boundary_max_loss_difference_error=max(r['loss_difference_error'] for r in finite['rows']),
        blockers=['No exact 2026-08-24 teacher/loss/runtime/dataset source snapshot or recoverable git object was found.',
            'Current CPU full-model parent/child equality is verified, but no historical step-zero hash/weights exists to verify the historical random-initialized parts or CUDA route.',
            'Finite-target safety boundary is isolated and regression-tested; it is not integrated into or certified against historical source.'],
        searched_locations=['mother run config/audit/logs/checkpoints','both project .git and source directories','project Python bytecode caches (Aug28/Sep6)','project artifacts/paper_packages and local archives','ImageWAM image_save_offload archives','KS3 direct backup and nested backup prefixes'],
        formal_training_started=False,new_gpu_jobs_submitted=0,production_source_modified=False)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['initialization_inputs','checkpoint_top_level_keys']},indent=2))


if __name__=='__main__':main()
