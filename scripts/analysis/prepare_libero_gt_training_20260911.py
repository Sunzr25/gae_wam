"""Resolve the actual evaluated mother's config and package one GT control."""
import argparse
import copy
import difflib
import json
from pathlib import Path

import yaml

REPO=Path(__file__).resolve().parents[2]
MOTHER=Path('/data/user/gae_wam/ImageWAM/runs/libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1')
BUNDLE=REPO/'artifacts/launch_bundles/libero_gt_displacement_20260911_r1'
OUTPUT='/data/user/gae_wam/ImageWAM/runs/libero-geoeffect-gt-displacement-e10-lw0p02-seed42-r1'
GT=REPO/'artifacts/libero_gt_displacement_full_20260911_r3'


def differences(a,b,prefix=''):
    if isinstance(a,dict) and isinstance(b,dict):
        rows=[]
        for k in sorted(set(a)|set(b)):
            key=f'{prefix}.{k}' if prefix else k
            if k not in a or k not in b:
                rows.append(dict(key=key,parent=a.get(k),child=b.get(k)))
            else:
                rows.extend(differences(a[k],b[k],key))
        return rows
    return [] if a==b else [dict(key=prefix,parent=a,child=b)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    args.report.mkdir(parents=True,exist_ok=False)
    parent=yaml.safe_load((MOTHER/'config.yaml').read_text())
    child=copy.deepcopy(parent)
    child['output_dir']=OUTPUT
    child['wandb']['name']='libero_geoeffect_gt_displacement_e10_seed42_r1'
    child['model']['geometric_effect']['gt_world_displacement_sidecar']=str(GT).replace('/data/','/data/',1)
    diff=differences(parent,child)
    assert {r['key'] for r in diff}=={'output_dir','wandb.name','model.geometric_effect.gt_world_displacement_sidecar'}
    assert child['seed']==42 and child['num_epochs']==10 and child['batch_size']==10
    assert child['gradient_accumulation_steps']==1 and child['resume'] is None
    assert child['model']['qwen_context_len']==512 and not child['model']['mask_enabled']
    g=child['model']['geometric_effect']
    assert g['teacher']['enable_3d'] and g['alignment']['agreement_weight']==.5
    assert g['alignment']['edit_weight']==g['alignment']['action_weight']==1.
    config_path=BUNDLE/'code/configs/standalone/libero_geoeffect_gt_displacement_e10_seed42.yaml'
    assert not config_path.exists()
    config_path.write_text(yaml.safe_dump(child,sort_keys=False))
    (args.report/'parent_resolved_config.yaml').write_text(yaml.safe_dump(parent,sort_keys=False))
    (args.report/'parent_child_config_diff.json').write_text(json.dumps(diff,indent=2)+'\n')
    patch=[]
    for name in ['src/gae_wam/models/backbones/imagewam.py','src/gae_wam/datasets/lerobot/robot_video_dataset.py','src/gae_wam/trainer.py']:
        patch.extend(difflib.unified_diff((REPO/name).read_text().splitlines(True),
                     (BUNDLE/'code'/name).read_text().splitlines(True),fromfile='shared/'+name,tofile='frozen_gt/'+name))
    (args.report/'frozen_code_diff.patch').write_text(''.join(patch))
    manifest=dict(mother_run=str(MOTHER),mother_checkpoint=str(MOTHER/'checkpoints/weights/step_034720.pt'),
                  child_run=OUTPUT,child_config=str(config_path),source_bundle=str(BUNDLE),
                  training_seed=42,steps=34720,epochs=10,global_batch=80,base_initialization=True,
                  resume=None,teacher='same V1 reconstruction support/confidence; only world XYZ values replaced',
                  label_source='sample-validated simulation reproduction, not recovered preprocessor-recorded object poses',
                  inference='unchanged action-only; no GT input',full_dataset_replay_validation=False,
                  initialization='same constructor code and configuration; new reader executes only after construction, no RNG',
                  historical_provenance_limit='Exact original untracked Aug24 source cannot be reconstructed; same current compatible implementation as audited Grounding-only',
                  checkpoint_selection='fixed step_034720; never selected by eval',
                  checkpoint_retention='save every 1000 as parent; in this NEW run only retain multiples of 5000 plus latest weights; keep latest optimizer state',
                  config_diff=diff,training_started=False)
    (args.report/'training_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':
    main()
