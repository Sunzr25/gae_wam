"""Frozen-candidate, new-episode CPU validation."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pyarrow.parquet as pq
import torch

from scripts.analysis.astribot_selfcalibration_20260907 import (
    ROOT, MODEL, MASK_STORE, camera_poses, features_for_frames, masks_for_frames,
    match_points, residual, summarize, triangulation_summary, write_json,
)
from scripts.analysis.verify_astribot_selfcalibration_20260907 import teacher_check


def aggregate(reports):
    result = {}
    for name in reports[0]['runs']:
        valid = np.concatenate([r['runs'][name]['per_sample_valid'] for r in reports]).astype(bool)
        xyz = np.concatenate([r['runs'][name]['per_sample_xyz_m'] for r in reports])
        confidence = np.concatenate([r['runs'][name]['per_sample_confidence'] for r in reports])
        item = dict(n=len(valid), valid_pairs=int(valid.sum()), valid_fraction=float(valid.mean()),
                    finite=bool(np.isfinite(xyz).all()), mean_confidence_valid=float(confidence[valid].mean()) if valid.any() else None,
                    displacement_m_quantiles=np.quantile(np.linalg.norm(xyz[valid],axis=1),[.5,.9,.99]).tolist() if valid.any() else None)
        if name.startswith('wrist_'):
            reference_name='bounded_exploratory_not_validated_cycle_'+name.rsplit('_',1)[1]
            rv=np.concatenate([r['runs'][reference_name]['per_sample_valid'] for r in reports]).astype(bool)
            rx=np.concatenate([r['runs'][reference_name]['per_sample_xyz_m'] for r in reports])
            common=valid & rv; changes=np.linalg.norm(xyz[common]-rx[common],axis=1)
            item['sensitivity']=dict(common_valid=int(common.sum()), valid_set_changes=int((valid!=rv).sum()),
                change_m_quantiles=np.quantile(changes,[.5,.9,.99,1.]).tolist() if len(changes) else None)
        result[name]=item
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    cv2.setNumThreads(1);cv2.setRNGSeed(20260907);torch.set_num_threads(1)
    source=ROOT/'artifacts/reports/astribot_selfcalibration_20260907_v2'
    old=json.loads((source/'source_manifest.json').read_text())
    probes=json.loads((ROOT/'artifacts/reports/astribot_selfcalibration_20260907_verification_v1/bounded_probes.json').read_text())['candidates']
    eligible=[r for r in probes if r['development']['geometry']['positive_depth_fraction']>=.8]
    candidate=min(eligible,key=lambda r:r['development']['median']+r['development']['temporal']['median'])
    excluded={r['episode'] for r in old['episodes']}
    rows=[json.loads(s) for s in (ROOT/'artifacts/astribot_real_masks/selection_3000_v3/basketball_train.jsonl').read_text().splitlines()]
    pool=sorted([r for r in rows if r['episode_index'] not in excluded],key=lambda r:r['episode_index'])
    chosen=[pool[i] for i in np.linspace(0,len(pool)-1,32).astype(int)]
    manifest=dict(candidate=candidate, excluded_prior_episodes=sorted(excluded), new_episodes=[r['episode_index'] for r in chosen],
        source_root=old['source_root'], samples_per_episode=8, source_split='Original training root; unseen by calibration fit/development. No claim of independent capture batch.',
        policy='Freeze candidate and episodes before reading images. No refit, no mask changes, no labels exported. No minimum teacher-coverage admission threshold.',
        checks=['per-episode stereo residual and positive depth','teacher validity and confidence','local wrist +10mm/+1deg sensitivity','finite outputs and identity'],
        scope='Basketball capture batch only; no extrapolation to other robot/camera batches or tasks.')
    write_json(args.output/'frozen_manifest.json',manifest)
    model=mujoco.MjModel.from_xml_path(str(MODEL));data=mujoco.MjData(model)
    reports=[];all_error=[];all_positive=[];csv_rows=[]
    for r in chosen:
        ep=r['episode_index'];root=Path(r['root'])
        if str(root)!=old['source_root']:raise ValueError('Unexpected calibration batch')
        item=teacher_check(source,candidate,[dict(episode=ep,group='development')])
        item['group']='expanded_unseen_episode_validation'
        info=json.loads((root/'meta/info.json').read_text());fmt=dict(episode_index=ep,episode_chunk=ep//info.get('chunks_size',1000))
        key='joints_dict.joints_position_state'
        states=np.asarray(pq.read_table(root/info['data_path'].format(**fmt),columns=[key])[key].to_pylist())
        names=info['features'][key]['names'];frames=[s['frame'] for s in item['samples']]
        masks=masks_for_frames(MASK_STORE,ep,frames)
        features=[features_for_frames(root/info['video_path'].format(**fmt,video_key=f'images_dict.{v}.rgb'),frames,scale)
                  for v,scale in [('head',.5),('right',1.)]]
        pp=[];qq=[];ids=[];poses=[]
        for i,f in enumerate(frames):
            p,q,a=match_points(features[0][f],features[1][f],masks[f])
            pp.extend(p);qq.extend(q);ids.extend([i]*len(p));poses.append(camera_poses(model,data,states[f],names))
        item['stereo']=dict(n=len(pp),median=None,positive_depth_fraction=None)
        if pp:
            p=np.c_[pp,np.ones(len(pp))];q=np.c_[qq,np.ones(len(qq))];ids=np.array(ids);poses=np.array(poses)
            err=residual(np.array(candidate['x']),poses,ids,p,q)
            geo=triangulation_summary(np.array(candidate['x']),poses,ids,p,q)
            item['stereo']=dict(summarize(err),**geo);all_error.extend(err.tolist())
            all_positive.extend([True]*int(round(geo['positive_depth_fraction']*len(pp)))+[False]*(len(pp)-int(round(geo['positive_depth_fraction']*len(pp)))))
        write_json(args.output/f'episode_{ep:06d}.json',item);reports.append(item)
        for idx,sample in enumerate(item['samples']):
            for variant,rr in item['runs'].items():
                csv_rows.append(dict(episode=ep,frame=sample['frame'],variant=variant,valid=rr['per_sample_valid'][idx],
                    confidence=rr['per_sample_confidence'][idx],**dict(zip(['dx_m','dy_m','dz_m'],rr['per_sample_xyz_m'][idx]))))
        print(f'episode {ep}: stereo={item["stereo"]}, teacher={item["runs"]["bounded_exploratory_not_validated_cycle_0.2"]["valid_3d_pairs"]}/8',flush=True)
    summary=dict(episodes=len(reports),runs=aggregate(reports),stereo=dict(summarize(np.array(all_error)),
        positive_depth_fraction=float(np.mean(all_positive)) if all_positive else None),
        stereo_episodes=sum(r['stereo']['n']>0 for r in reports),status='REQUIRES_REVIEW_NOT_AUTOMATIC_TRAINING_APPROVAL',
        per_episode_valid=[dict(episode=r['samples'][0]['episode'],valid=r['runs']['bounded_exploratory_not_validated_cycle_0.2']['valid_3d_pairs']) for r in reports])
    write_json(args.output/'summary.json',summary)
    with (args.output/'per_window.csv').open('x') as f:
        writer=csv.DictWriter(f,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
