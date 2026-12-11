"""Bounded CPU camera-mount estimation from existing real RGB/joint recordings."""
import argparse
import csv
import json
from pathlib import Path
import time

import av
import cv2
import mujoco
import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
MODEL = Path('/data/user/projects/astribot_simulation/astribot_descriptions/mjcf/astribot_s1_mjcf/astribot_s1_with_gripper_without_texture.xml')
MASK_STORE = Path('/data/user/mask3dimagewam/data/astribot_real_masks/selected_3000_v3/basketball_train_target_v6')
K = np.array([[[748.0288/2, 0, 633.3759/2], [0,747.6880/2,355.1975/2],[0,0,1]],
              [[323.31,0,318.715],[0,323.31,181.155],[0,0,1]]])
LAGS = np.arange(-3,4)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2)+'\n')


def inv_t(t):
    out = np.broadcast_to(np.eye(4), t.shape).copy()
    out[..., :3, :3] = t[..., :3, :3].swapaxes(-1,-2)
    out[..., :3, 3] = -np.einsum('...ij,...j->...i',out[..., :3,:3],t[..., :3,3])
    return out


def correction(x):
    t = np.eye(4)
    t[:3,:3] = Rotation.from_rotvec(x[:3]).as_matrix()
    t[:3,3] = x[3:]
    return t


def skew(v):
    x,y,z = np.moveaxis(v,-1,0)
    out = np.zeros(v.shape[:-1]+(3,3))
    out[...,0,1]=-z;out[...,0,2]=y;out[...,1,0]=z
    out[...,1,2]=-x;out[...,2,0]=-y;out[...,2,1]=x
    return out


def relative_f(head, wrist, k0=None, k1=None):
    rel = inv_t(wrist) @ head

    trans = rel[...,:3,3]
    trans = trans / np.maximum(np.linalg.norm(trans,axis=-1,keepdims=True),1e-12)
    return np.linalg.inv(K[1] if k1 is None else k1).T @ skew(trans) @ rel[...,:3,:3] @ np.linalg.inv(K[0] if k0 is None else k0)


def sampson(f, p, q):
    fp = np.einsum('...ij,...j->...i',f,p)
    ftq = np.einsum('...ji,...j->...i',f,q)
    num = (q*fp).sum(-1)
    den = np.sqrt(np.maximum((fp[...,:2]**2).sum(-1)+(ftq[...,:2]**2).sum(-1),1e-20))
    return num/den


def camera_poses(model, data, state, names):
    for part, model_part, count in [('torso','torso',4),('left_arm','arm_left',7),('right_arm','arm_right',7)]:
        for i in range(count):
            data.qpos[model.joint(f'astribot_{model_part}_joint_{i+1}').qposadr[0]] = state[names.index(f'{part}_state_{i}')]
    for field,joint in [('head_state_yaw','astribot_head_joint_1'),('head_state_pitch','astribot_head_joint_2')]:
        data.qpos[model.joint(joint).qposadr[0]]=state[names.index(field)]
    mujoco.mj_forward(model,data)
    poses=[]
    for name in ['head_rgbd','left_wrist_rgbd','right_wrist_rgbd']:
        index=model.camera(name).id;t=np.eye(4)
        t[:3,:3]=data.cam_xmat[index].reshape(3,3) @ np.diag([1.,-1.,-1.])
        t[:3,3]=data.cam_xpos[index];poses.append(t)
    return np.array(poses)


def masks_for_frames(store, episode, frames):
    manifest=json.loads((store/'manifest.json').read_text())
    if manifest['status']!='complete':raise ValueError('Read only a completed mask store')
    arrays={k:np.load(store/v,mmap_mode='r') for k,v in manifest['files'].items() if v.endswith('.npy')}
    records=[json.loads(s) for s in (store/'episodes.jsonl').read_text().splitlines()]
    hit=[pos for pos,global_id in enumerate(arrays['selected_episode_indices'])
         if records[int(global_id)]['root_index']==1 and records[int(global_id)]['local_episode']==episode]
    if len(hit)!=1:raise ValueError(('mask episode mapping',episode,hit))
    start=int(arrays['selected_stored_starts'][hit[0]])
    result={}
    for frame in frames:
        packed=np.asarray(arrays['masks'][start+frame])
        masks=np.unpackbits(packed,axis=-1,count=manifest['width'],bitorder='big')

        result[frame]=[cv2.dilate(cv2.resize(masks[v],(640,360),interpolation=cv2.INTER_NEAREST),np.ones((15,15),np.uint8)) for v in [0,2]]
    return result


def features_for_frames(path, wanted, native_scale):
    sift=cv2.SIFT_create(nfeatures=6000,contrastThreshold=.02)
    result={}
    with av.open(str(path)) as container:
        stream=container.streams.video[0];stream.thread_count=1
        for frame_idx,frame in enumerate(container.decode(stream)):
            if frame_idx in wanted:
                rgb=frame.to_ndarray(format='bgr24')
                kp,desc=sift.detectAndCompute(cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY),None)
                points=np.array([k.pt for k in kp],dtype=np.float32)*native_scale
                result[frame_idx]=(points,desc,cv2.resize(rgb,(640,360)))
            if frame_idx>=max(wanted):break
    if set(result)!=set(wanted):raise ValueError('Missing decoded frame')
    return result


def match_points(head, wrist, masks):
    pa,da,_=head;pb,db,_=wrist
    if da is None or db is None:return np.empty((0,2)),np.empty((0,2)),dict(raw=0,mutual=0,non_target=0,inliers=0)
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    forward=[m for m,n in matcher.knnMatch(da,db,k=2) if m.distance<.72*n.distance]
    reverse={(m.trainIdx,m.queryIdx) for m,n in matcher.knnMatch(db,da,k=2) if m.distance<.72*n.distance}
    good=[m for m in forward if (m.queryIdx,m.trainIdx) in reverse]
    p=np.array([pa[m.queryIdx] for m in good],np.float32).reshape(-1,2)
    q=np.array([pb[m.trainIdx] for m in good],np.float32).reshape(-1,2)
    keep=np.ones(len(p),bool)
    for pts,mask in [(p,masks[0]),(q,masks[1])]:
        xy=np.rint(pts).astype(int);inside=(xy[:,0]>=5)&(xy[:,0]<635)&(xy[:,1]>=5)&(xy[:,1]<355)
        keep &= inside
        keep &= mask[np.clip(xy[:,1],0,359),np.clip(xy[:,0],0,639)]==0
    p,q=p[keep],q[keep]
    audit=dict(raw=len(forward),mutual=len(good),non_target=len(p),inliers=0)
    if len(p)<16:return p[:0],q[:0],audit
    f,inlier=cv2.findFundamentalMat(p,q,cv2.FM_RANSAC,1.5,.999)
    if f is None or f.shape!=(3,3):return p[:0],q[:0],audit
    p,q=p[inlier.ravel().astype(bool)],q[inlier.ravel().astype(bool)]

    cells={};ids=[]
    for j,xy in enumerate(p):
        cell=tuple((xy//80).astype(int));cells[cell]=cells.get(cell,0)+1
        if cells[cell]<=4:ids.append(j)
    p,q=p[ids],q[ids];audit['inliers']=len(p)
    if len(p)<12:return p[:0],q[:0],audit
    return p,q,audit


def temporal_points(first, second, mask_first, mask_second):
    pa,da,_=first;pb,db,_=second
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    if da is None or db is None:return np.empty((0,2)),np.empty((0,2))
    forward=[m for m,n in matcher.knnMatch(da,db,k=2) if m.distance<.7*n.distance]
    reverse={(m.trainIdx,m.queryIdx) for m,n in matcher.knnMatch(db,da,k=2) if m.distance<.7*n.distance}
    good=[m for m in forward if (m.queryIdx,m.trainIdx) in reverse]
    p=np.array([pa[m.queryIdx] for m in good],np.float32).reshape(-1,2)
    q=np.array([pb[m.trainIdx] for m in good],np.float32).reshape(-1,2)
    keep=np.linalg.norm(p-q,axis=1)>3.
    for pts,mask in [(p,mask_first),(q,mask_second)]:
        xy=np.rint(pts).astype(int)
        keep &= (xy[:,0]>=5)&(xy[:,0]<635)&(xy[:,1]>=5)&(xy[:,1]<245)
        keep &= mask[np.clip(xy[:,1],0,359),np.clip(xy[:,0],0,639)]==0
    p,q=p[keep],q[keep]
    if len(p)<16:return p[:0],q[:0]
    f,inliers=cv2.findFundamentalMat(p,q,cv2.FM_RANSAC,1.0,.999)
    if f is None or f.shape!=(3,3):return p[:0],q[:0]
    p,q=p[inliers.ravel().astype(bool)],q[inliers.ravel().astype(bool)]
    cells={};ids=[]
    for i,xy in enumerate(p):
        cell=tuple((xy//60).astype(int));cells[cell]=cells.get(cell,0)+1
        if cells[cell]<=3:ids.append(i)
    p,q=p[ids],q[ids]
    if len(p)<12:return p[:0],q[:0]
    return p,q


def extract(out):
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    rows=[json.loads(s) for s in (ROOT/'artifacts/astribot_real_masks/selection_3000_v3/basketball_train.jsonl').read_text().splitlines()]
    roots={r['root'] for r in rows}
    if len(roots)!=1:raise ValueError('Expected one basketball training capture root')
    ordered=sorted(rows,key=lambda r:r['episode_index'])
    chosen=[ordered[i] for i in np.linspace(0,len(ordered)-1,10).astype(int)]

    groups=['fit','development','fit','holdout','fit','fit','development','fit','holdout','fit']
    manifest=dict(source_root=list(roots)[0],model=str(MODEL),mask_store=str(MASK_STORE),
                  K_640x360=K.tolist(),joint_lags_frames=LAGS.tolist(),
                  episodes=[dict(episode=r['episode_index'],frames=r['frames'],group=g) for r,g in zip(chosen,groups)],
                  frames_per_episode=16,training_job_started=False,geometry_labels_written=False,
                  fit_target='Constant right-multiplicative camera mounting corrections to MJCF camera-to-base priors',
                  limitations=['Existing video/state frame alignment assumed; common lag screened on development only.',
                               'Fixed-base coordinate convention; no unverified chassis odometry used.',
                               'Intrinsics fixed, distortion zero; target masks only exclude fit pixels.',
                               'Fundamental-matrix consensus is not manual correspondence certification.',
                               'All splits are diagnostic subsets of original training root; official validation root not used.'])
    write_json(out/'source_manifest.json',manifest)
    model=mujoco.MjModel.from_xml_path(str(MODEL));data=mujoco.MjData(model)
    all_poses=[];all_p=[];all_q=[];all_obs=[];observations=[];audits=[]
    tp=[];tq=[];ta=[];tb=[]
    for r,group in zip(chosen,groups):
        ds=Path(r['root']);info=json.loads((ds/'meta/info.json').read_text());ep=r['episode_index']
        fmt=dict(episode_index=ep,episode_chunk=ep//info.get('chunks_size',1000))
        table=pq.read_table(ds/info['data_path'].format(**fmt),columns=['joints_dict.joints_position_state','timestamp'])
        states=np.array(table.column(0).to_pylist());names=info['features']['joints_dict.joints_position_state']['names']
        frames=np.unique(np.linspace(4,len(states)-21,16).astype(int)).tolist()
        masks=masks_for_frames(MASK_STORE,ep,frames)
        features=[]
        for view,scale in [('head',.5),('right',1.)]:
            path=ds/info['video_path'].format(**fmt,video_key=f'images_dict.{view}.rgb')
            features.append(features_for_frames(path,frames,scale))
        preview=[];frame_obs={}
        for frame in frames:
            h,w=features[0][frame],features[1][frame]
            p,q,audit=match_points(h,w,masks[frame]);audit.update(episode=ep,frame=frame,group=group);audits.append(audit)
            index=len(observations)
            frame_obs[frame]=index
            observations.append(dict(episode=ep,frame=frame,group=group,n_matches=len(p)))
            all_poses.append(np.array([camera_poses(model,data,states[frame+lag],names) for lag in LAGS]))
            all_p.extend(p);all_q.extend(q);all_obs.extend([index]*len(p))
            if len(preview)<2 and len(p)>=12:
                im=np.concatenate([h[2],w[2]],axis=1)
                for xy,uv in zip(p,q):
                    cv2.line(im,tuple(xy.astype(int)),tuple(uv.astype(int)+[640,0]),(0,200,0),1)
                cv2.putText(im,f'ep{ep} frame{frame} {group}; non-target matches={len(p)}',(10,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),1)
                preview.append(im)
        if preview:cv2.imwrite(str(out/f'correspondences_ep{ep:06d}.jpg'),np.concatenate(preview,axis=0))
        n_temporal=0;temporal_preview=[]
        for fa,fb in zip(frames[:-2],frames[2:]):
            p,q=temporal_points(features[1][fa],features[1][fb],masks[fa][1],masks[fb][1])
            tp.extend(p);tq.extend(q);ta.extend([frame_obs[fa]]*len(p));tb.extend([frame_obs[fb]]*len(p));n_temporal+=len(p)
            if len(p)>=12 and len(temporal_preview)<2:
                im=np.concatenate([features[1][fa][2],features[1][fb][2]],axis=1)
                for xy,uv in zip(p,q):cv2.line(im,tuple(xy.astype(int)),tuple(uv.astype(int)+[640,0]),(0,200,0),1)
                cv2.putText(im,f'ep{ep} wrist {fa}->{fb} {group}; temporal candidates={len(p)}',(10,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),1)
                temporal_preview.append(im)
        if temporal_preview:cv2.imwrite(str(out/f'temporal_ep{ep:06d}.jpg'),np.concatenate(temporal_preview,axis=0))
        print(f'extract episode {ep} {group}: stereo candidates={sum(a["n_matches"] for a in observations if a["episode"]==ep)}, temporal={n_temporal}',flush=True)
    np.savez_compressed(out/'correspondences.npz',poses=np.array(all_poses),p=np.c_[all_p,np.ones(len(all_p))],
                        q=np.c_[all_q,np.ones(len(all_q))],observation_index=np.array(all_obs),
                        temporal_p=np.c_[tp,np.ones(len(tp))],temporal_q=np.c_[tq,np.ones(len(tq))],
                        temporal_a=np.array(ta),temporal_b=np.array(tb))
    write_json(out/'observations.json',observations);write_json(out/'matching_audit.json',audits)
    print('Extraction done:',out,flush=True)


def residual(x, poses, obs_index, p, q, wrist=2):
    head=poses[:,0] @ correction(x[:6]);right=poses[:,wrist] @ correction(x[6:])
    return sampson(relative_f(head,right)[obs_index],p,q)


def temporal_residual(x, poses, a, b, p, q, wrist=2):
    right=poses[:,wrist] @ correction(x[6:])
    return sampson(relative_f(right[a],right[b],K[1],K[1]),p,q)


def summarize(err):
    a=np.abs(err)
    if not len(a):
        return dict(n=0,median=None,p90=None,fraction_below_1p5px=None,fraction_below_3px=None)
    return dict(n=len(a),median=float(np.median(a)),p90=float(np.percentile(a,90)),
                fraction_below_1p5px=float(np.mean(a<1.5)),fraction_below_3px=float(np.mean(a<3.)))


def triangulation_summary(x, poses, obs_index, p, q, wrist=2):
    cameras=np.stack([poses[:,0] @ correction(x[:6]),poses[:,wrist] @ correction(x[6:])],axis=1)
    positive=[];depths=[];angles=[]
    for i in np.unique(obs_index):
        ids=obs_index==i;world_to_cam=inv_t(cameras[i]);proj=K @ world_to_cam[:,:3]
        points=cv2.triangulatePoints(proj[0],proj[1],p[ids,:2].T,q[ids,:2].T)
        points=points/np.where(abs(points[3:])>1e-12,points[3:],np.nan)
        z=(world_to_cam @ points)[:,2]
        ok=np.isfinite(points).all(0)&(z>0).all(0);positive.extend(ok.tolist())
        depths.extend(z[:,ok].ravel().tolist())
        rays=points[None,:3,:]-cameras[i,:,:3,3,None]
        rays/=np.maximum(np.linalg.norm(rays,axis=1,keepdims=True),1e-12)
        angles.extend(np.degrees(np.arccos(np.clip((rays[0]*rays[1]).sum(0),-1,1)))[ok].tolist())
    return dict(positive_depth_fraction=float(np.mean(positive)),
                depth_median_m=float(np.median(depths)) if depths else None,
                parallax_median_degrees=float(np.median(angles)) if angles else None)


def fit(out):
    cache=np.load(out/'correspondences.npz');observations=json.loads((out/'observations.json').read_text())
    poses=cache['poses'];p,q,obs=cache['p'],cache['q'],cache['observation_index']
    groups=np.array([observations[i]['group'] for i in obs]);fit_rows=groups=='fit';dev_rows=groups=='development'
    tp,tq,ta,tb=[cache[k] for k in ['temporal_p','temporal_q','temporal_a','temporal_b']]
    tgroups=np.array([observations[i]['group'] for i in ta]);tf=tgroups=='fit';td=tgroups=='development'
    if sum(fit_rows)<24 or sum(dev_rows)<30 or sum(tf)<100:raise ValueError('Insufficient stereo plus temporal constraints')

    counts=np.bincount(obs,minlength=len(observations));weights=np.sqrt(20/np.maximum(counts[obs],1))
    _,inverse,tcounts=np.unique(np.c_[ta,tb],axis=0,return_inverse=True,return_counts=True)
    tweights=np.sqrt(20/tcounts[inverse])

    tweights*=np.sqrt(len(np.unique(obs[fit_rows]))/len(np.unique(inverse[tf])))
    candidates=[]
    seeds=[]
    for head_roll in [0.,np.pi]:
        for wrist_roll in [0.,np.pi]:
            x=np.zeros(12);x[2]=head_roll;x[8]=wrist_roll;seeds.append(x)
    for wrist in [2,1]:
        for seed_id,seed in enumerate(seeds):
            ps=poses[:,3]
            def loss(x):
                repro=residual(x,ps,obs[fit_rows],p[fit_rows],q[fit_rows],wrist)*weights[fit_rows]
                temporal=temporal_residual(x,ps,ta[tf],tb[tf],tp[tf],tq[tf],wrist)*tweights[tf]

                reg=np.r_[(x[:3]-seed[:3])/1.0,x[3:6]/.10,(x[6:9]-seed[6:9])/1.0,x[9:]/.10]
                return np.r_[repro,temporal,reg]
            result=least_squares(loss,seed,loss='soft_l1',f_scale=2.,max_nfev=180,x_scale='jac')
            err=residual(result.x,ps,obs,p,q,wrist)
            rec=dict(wrist_parent=wrist,seed=seed_id,lag_frames=0,x=result.x.tolist(),nfev=result.nfev,
                     fit=summarize(err[fit_rows]),development=summarize(err[dev_rows]))
            rec['development_geometry']=triangulation_summary(result.x,ps,obs[dev_rows],p[dev_rows],q[dev_rows],wrist)
            rec['development_temporal']=summarize(temporal_residual(result.x,ps,ta[td],tb[td],tp[td],tq[td],wrist))
            candidates.append(rec);print('fit',wrist,seed_id,'fit/dev medians',rec['fit']['median'],rec['development']['median'],flush=True)
    def select(records):
        positive=[r for r in records if r['development_geometry']['positive_depth_fraction']>=.8]
        return min(positive or records,key=lambda r:r['development']['median']+r['development_temporal']['median'])
    best=select(candidates)

    for lag_index in [0,2,4,6]:
        seed=np.array(best['x']);ps=poses[:,lag_index];wrist=best['wrist_parent']
        def loss(x):
            return np.r_[residual(x,ps,obs[fit_rows],p[fit_rows],q[fit_rows],wrist)*weights[fit_rows],
                         temporal_residual(x,ps,ta[tf],tb[tf],tp[tf],tq[tf],wrist)*tweights[tf],
                         x[3:6]/.10,x[9:]/.10]
        result=least_squares(loss,seed,loss='soft_l1',f_scale=2.,max_nfev=120,x_scale='jac')
        err=residual(result.x,ps,obs,p,q,wrist)
        rec=dict(wrist_parent=wrist,seed='lag_refit',lag_frames=int(LAGS[lag_index]),x=result.x.tolist(),
                 nfev=result.nfev,fit=summarize(err[fit_rows]),development=summarize(err[dev_rows]))
        rec['development_geometry']=triangulation_summary(result.x,ps,obs[dev_rows],p[dev_rows],q[dev_rows],wrist)
        rec['development_temporal']=summarize(temporal_residual(result.x,ps,ta[td],tb[td],tp[td],tq[td],wrist))
        candidates.append(rec);print('lag',LAGS[lag_index],'dev',rec['development']['median'],flush=True)
    write_json(out/'development_candidates.json',candidates)
    evaluate(out)


def evaluate(out):

    cache=np.load(out/'correspondences.npz');observations=json.loads((out/'observations.json').read_text())
    poses=cache['poses'];p,q,obs=cache['p'],cache['q'],cache['observation_index']
    tp,tq,ta,tb=[cache[k] for k in ['temporal_p','temporal_q','temporal_a','temporal_b']]
    groups=np.array([observations[i]['group'] for i in obs]);tgroups=np.array([observations[i]['group'] for i in ta])
    candidates=json.loads((out/'development_candidates.json').read_text())
    eligible=[r for r in candidates if r['development_geometry']['positive_depth_fraction']>=.8]
    best=min(eligible or candidates,key=lambda r:r['development']['median']+r['development_temporal']['median'])
    x=np.array(best['x']);lag_index=int(np.flatnonzero(LAGS==best['lag_frames'])[0]);ps=poses[:,lag_index]
    err=residual(x,ps,obs,p,q,best['wrist_parent']);baseline=residual(np.zeros(12),poses[:,3],obs,p,q,2)
    report=dict(selected=best,baseline={},estimated={},per_episode=[],
                status='CANDIDATE_DIAGNOSTIC_NOT_TRAINING_CALIBRATION',
                head_camera_local_correction=correction(x[:6]).tolist(),wrist_camera_local_correction=correction(x[6:]).tolist())
    for group in ['fit','development','holdout']:
        report['baseline'][group]=summarize(baseline[groups==group]);report['estimated'][group]=summarize(err[groups==group])
        ids=groups==group
        report['estimated'][group]['geometry']=triangulation_summary(x,ps,obs[ids],p[ids],q[ids],best['wrist_parent'])
        tids=tgroups==group
        report['estimated'][group]['temporal']=summarize(temporal_residual(x,ps,ta[tids],tb[tids],tp[tids],tq[tids],best['wrist_parent']))
        report['baseline'][group]['temporal']=summarize(temporal_residual(np.zeros(12),poses[:,3],ta[tids],tb[tids],tp[tids],tq[tids],2))
    for ep in sorted({r['episode'] for r in observations}):
        ids=np.array([observations[i]['episode']==ep for i in obs]);group=next(r['group'] for r in observations if r['episode']==ep)
        report['per_episode'].append(dict(episode=ep,group=group,baseline=summarize(baseline[ids]),estimated=summarize(err[ids])))
    write_json(out/'calibration_fit_report.json',report)
    print(json.dumps({k:report[k] for k in ['selected','baseline','estimated']},indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['extract','fit','evaluate']);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();cv2.setNumThreads(1);cv2.setRNGSeed(20260907)
    {'extract':extract,'fit':fit,'evaluate':evaluate}[args.stage](args.output)


if __name__=='__main__':main()
