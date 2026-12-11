"""CPU sidecar-only LIBERO sensitivity reference, not rollouts or training."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gae_wam.datasets.lerobot.target_geometry import TargetGeometrySidecar
from gae_wam.models.backbones.geometric_effect_alignment import TargetGeometryEffectTeacher
from scripts.analysis.audit_libero_geoeffect_teacher import task_balanced_indices, endpoint_indices
from scripts.analysis.astribot_selfcalibration_20260907 import correction, write_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    args.output.mkdir(parents=True);torch.set_num_threads(1)
    root=Path('/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2')
    mask=root/'libero_sam3_masks_v2_3_final/merged';geo=root/'libero_target_geometry_v1_pseudo'
    m=json.loads((mask/'manifest.json').read_text());g=TargetGeometrySidecar(geo)
    assert m['status']=='complete' and m['num_frames']==g.num_frames
    arrays={k:np.load(mask/v,mmap_mode='r') for k,v in m['files'].items() if v.endswith('.npy')}
    indices,tasks,n_tasks=task_balanced_indices(mask/m['files']['episodes'],sample_count=1280,seed=20260907)
    endpoints=endpoint_indices(arrays['episode_starts'],arrays['episode_ends'],indices,m['observation_offsets'][-1])
    write_json(args.output/'manifest.json',dict(mask=str(mask),geometry=str(geo),n=1280,n_tasks=n_tasks,
        sample_seed=20260907,current_indices=indices.tolist(),endpoint_indices=endpoints.tolist(),tasks=tasks,
        protocol='No RGB augmentation, no noise weighting; same teacher settings and camera-local wrist +10mm/+1deg probes as real check. Not a re-estimate of train-log coverage.'))
    teacher=TargetGeometryEffectTeacher(enable_3d=True,three_d_cycle_consistency_scale=.2,three_d_cycle_min_confidence=.1)
    all_runs={name:[] for name in ['baseline','wrist_translation_10mm','wrist_rotation_1deg']}
    target_hw=np.tile([m['height'],m['width']],(2,1));source_hw=np.asarray(g.image_sizes_hw)
    for start in range(0,len(indices),16):
        pair=np.stack([indices[start:start+16],endpoints[start:start+16]],1)
        packed=np.asarray(arrays['masks'][pair]);masks=np.unpackbits(packed,axis=-1,count=m['width'],bitorder='big')
        k=np.asarray(g.arrays['intrinsics'][pair]).copy()
        k[...,0,:]*=(target_hw[:,1]/source_hw[:,1])[None,None,:,None]
        k[...,1,:]*=(target_hw[:,0]/source_hw[:,0])[None,None,:,None]
        input={}
        for t,prefix in enumerate(['current','endpoint']):
            fields=dict(masks=masks[:,t,:,None],mask_validity=arrays['valid'][pair][:,t],
                mask_confidence=arrays['confidence'][pair][:,t],intrinsics=k[:,t],
                world_to_camera=g.arrays['world_to_camera'][pair][:,t],view_validity=g.arrays['view_valid'][pair][:,t],
                image_sizes=np.tile(target_hw[None],(len(pair),1,1)))
            for key,value in fields.items():input[prefix+'_'+key]=torch.tensor(np.asarray(value).copy(),dtype=torch.bool if 'validity' in key else torch.float32)
        for variant in all_runs:
            kwargs=dict(input)
            if variant!='baseline':
                delta=np.zeros(6);delta[3 if variant=='wrist_translation_10mm' else 1]=.01 if variant=='wrist_translation_10mm' else np.deg2rad(1)
                for prefix in ['current','endpoint']:
                    cams=torch.linalg.inv(input[prefix+'_world_to_camera'])
                    cams[:,1]=cams[:,1]@torch.tensor(correction(delta),dtype=torch.float32)
                    kwargs[prefix+'_world_to_camera']=torch.linalg.inv(cams)
            with torch.no_grad():out=teacher(**kwargs)
            assert torch.isfinite(out.values).all() and torch.isfinite(out.weights).all()
            all_runs[variant].append(dict(valid=out.validity[:,9:].all(1).numpy(),xyz=(out.values[:,9:]*.2).numpy(),
                confidence=out.weights[:,9:].mean(1).numpy()))
        if start%160==0:print('LIBERO windows checked:',min(start+16,len(indices)),flush=True)
    summary={};merged={}
    for variant,rows in all_runs.items():
        r={k:np.concatenate([row[k] for row in rows]) for k in ['valid','xyz','confidence']};merged[variant]=r
        v=r['valid'];norm=np.linalg.norm(r['xyz'],axis=1)
        summary[variant]=dict(n=len(v),valid_pairs=int(v.sum()),valid_fraction=float(v.mean()),
            displacement_m_quantiles=np.quantile(norm[v],[.5,.9,.99]).tolist(),mean_confidence_valid=float(r['confidence'][v].mean()))
        if variant!='baseline':
            b=merged['baseline'];common=v&b['valid'];change=np.linalg.norm(r['xyz'][common]-b['xyz'][common],axis=1)
            summary[variant]['sensitivity']=dict(common_valid=int(common.sum()),valid_set_changes=int((v!=b['valid']).sum()),
                change_m_quantiles=np.quantile(change,[.5,.9,.99,1.]).tolist())
    np.savez_compressed(args.output/'per_window.npz',**{f'{variant}_{key}':v for variant,rec in merged.items() for key,v in rec.items()})
    write_json(args.output/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
