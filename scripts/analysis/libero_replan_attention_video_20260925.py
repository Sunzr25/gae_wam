"""Restore recorded LIBERO observations, observe action attention, render full videos."""
from __future__ import annotations

import argparse
from bisect import bisect_right
import gc
import html
import json
import os
from pathlib import Path
import shutil
import sys
import textwrap
import time
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(Path(__file__).parent)]
SOURCE=ROOT/'artifacts/figure3_rollout_capture/20260913_locked_r2'
CASES=('B__libero_object__config0756__seed43__trial0',
       'B__libero_10__config0779__seed44__trial0')
ARMS=('imagewam','geoeffect')
LABELS={'imagewam':'ImageWAM','geoeffect':'Gae-WAM'}
CAMERAS=('agentview','robot0_eye_in_hand')
REFERENCES=[
    {'title':'DINO official attention-video implementation',
     'url':'https://github.com/facebookresearch/dino/blob/main/video_generation.py',
     'use':'Frame-to-map association and video export; do not substitute CLS self-attention for Action-to-RGB.'},
    {'title':'ImageWAM attention visualization, Figure 4',
     'url':'https://arxiv.org/html/2606.19531v1',
     'use':'Two-method, external/wrist camera layout; visual reference, not imported experiment results.'},
    {'title':'GeoProp parallel attention video',
     'url':'https://github.com/alibaba-damo-academy/GeoProp/blob/main/index.html',
     'use':'Parallel visual comparison; do not adopt its mechanism claim as ours.'},
]


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path,data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')


def inputs_dir(out,cid,arm):
    return out/'inputs'/cid/arm


def attention_dir(out,cid,arm):
    return out/'attention'/cid/arm


def timeline_query(queries,step,end):
    """Map a control step to its most recent REAL inference, never a future map."""
    if step>end:
        return None
    starts=[int(q['policy_control_step']) for q in queries]
    if not starts or starts[0]!=0 or any(b<=a for a,b in zip(starts,starts[1:])):
        raise ValueError('Missing/duplicate/out-of-order replans')
    return queries[bisect_right(starts,step)-1]


def prepare(out,source=SOURCE):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    locked={c['case_id']:c for c in read(source/'locked_candidates.json')['candidates']}
    inventory=[]
    for cid in CASES:
        case=locked[cid]
        item={k:case[k] for k in ('case_id','task','suite','config_id','config_name','axis','instruction','evaluation_seed','trial')}
        item['arms']={}
        for arm in ARMS:
            raw=source/'raw_frames'/cid/arm
            episode=read(raw/'episode.json')
            queries=read(raw/'action_queries.json')
            frames=read(raw/'frames.json')
            assert episode['exception'] is None and type(episode['success']) is bool
            assert all(q['query_index']==i for i,q in enumerate(queries))
            timeline_query(queries,0,episode['policy_control_steps'])
            frame_keys={(f['camera'],f['environment_step']) for f in frames}
            assert len(frame_keys)==len(frames)
            for cam in CAMERAS:
                assert all((cam,s) in frame_keys for s in range(episode['environment_steps']+1))
                assert (raw/cam/f"{episode['environment_steps']:06d}.png").is_file()
            with np.load(raw/'recorded_sim_states.npz') as payload:
                assert payload['states'].shape[0]==episode['environment_steps']+1
                assert np.isfinite(payload['states']).all()
            cfg=Path(case['recovery_audit'][arm]['capture_config'])
            checkpoint=case['arms'][arm]['checkpoint']
            assert Path(checkpoint).is_file()
            dest=out/'resolved_configs'/cid/arm/'historical_capture.yaml'
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(cfg,dest)
            item['arms'][arm]=dict(raw_frames=str(raw),config=str(dest),checkpoint=checkpoint,
                training_seed=42,checkpoint_step=34720,episode=episode,queries=queries,
                recovery_type='Recorded RGB + flattened states; attention absent',
                recorded_proprio=False,recorded_attention=False,
                initial_pair_checks=episode['paired_start_checks'])
        inventory.append(item)
    write_new(out/'source_manifest.json',dict(source=str(source),cases=inventory,
        selection='The two already shortlisted LIBERO cases; BBQ first for a shorter pilot. No new outcome selection.',
        references=REFERENCES,simulation_steps_allowed=0,new_rollouts_allowed=0,
        inference='Offline on restored recorded inputs; action agreement gate required before rendering.',
        rendering='Current recorded RGB alongside attention on the frozen replan INPUT image; no heatmap tracking or temporal interpolation.'))
    write_new(out/'recovery_audit.json',dict(cases=len(inventory),trajectories=4,
        query_counts={c['case_id']:{a:len(c['arms'][a]['queries']) for a in ARMS} for c in inventory},
        initial_state_and_rgb_pairing='Previously verified; trajectories diverge after the common initial state.',
        can_directly_render_attention_video=False,
        missing=['Per-replan attention','Explicit recorded proprio (recoverable candidate from simulator state)'],
        next='CPU state restoration with RGB consistency checks, then allocated GPU inference with recorded action checks.',
        robotwin='Existing MP4 lacks complete proprio/state/attention; needs separate bounded recording, not covered by this offline tool.'))
    print(json.dumps(read(out/'recovery_audit.json'),indent=2),flush=True)


def selected(out,cid):
    return next(c for c in read(out/'source_manifest.json')['cases'] if c['case_id']==cid)


def simulator_imports():
    if os.environ.get('MUJOCO_GL')!='osmesa' or os.environ.get('PYOPENGL_PLATFORM')!='osmesa':
        raise RuntimeError('State restoration requires explicit CPU OSMesa configuration')
    from omegaconf import OmegaConf
    from hydra.utils import instantiate
    import torch
    from experiments.libero import eval_libero_single as evaluator
    from gae_wam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
    return OmegaConf,instantiate,torch,evaluator,load_dataset_stats_from_json


def restore(out,cid,arm,pilot=False):
    case=selected(out,cid)
    rec=case['arms'][arm]
    dest=inputs_dir(out,cid,arm)
    if (dest/'restoration.json').exists():
        raise FileExistsError(dest/'restoration.json')
    if not pilot and not (dest/'pilot_restoration.json').is_file():
        raise RuntimeError('Run the three-query CPU restoration pilot first')
    OmegaConf,instantiate,torch,evaluator,load_stats=simulator_imports()
    torch.set_num_threads(2)
    cfg=OmegaConf.load(rec['config'])
    evaluator.set_global_seed(int(cfg.seed),get_worker_init_fn=False)
    proc=instantiate(cfg.data.train.processor).eval()
    proc.set_normalizer_from_stats(load_stats(cfg.EVALUATION.dataset_stats_path))
    task=evaluator.get_benchmark_dict()[case['suite']]().get_task(case['config_id'])
    assert task.name==case['config_name'] and task.language==case['instruction']
    env,language=evaluator.get_libero_env(task,256,int(cfg.seed))


    def forbidden_step(*args,**kwargs):
        raise RuntimeError('env.step is prohibited in recorded-state restoration')
    env.step=forbidden_step
    env.env.step=forbidden_step
    raw=Path(rec['raw_frames'])
    with np.load(raw/'recorded_sim_states.npz') as payload:
        states=payload['states'].copy()
    queries=rec['queries'][:3] if pilot else rec['queries']
    dest.mkdir(parents=True,exist_ok=True)
    rows=[]
    start=time.monotonic()
    try:
        for q in queries:
            step=int(q['environment_step'])
            obs=env.set_init_state(states[step])
            assert np.array_equal(env.get_sim_state(),states[step]),'Restored simulator state differs'
            comparisons={}
            for camera in CAMERAS:
                recorded=np.asarray(Image.open(raw/camera/f'{step:06d}.png').convert('RGB'))
                regenerated=np.asarray(obs[camera+'_image'])
                delta=np.abs(recorded.astype(np.int16)-regenerated.astype(np.int16))
                comparisons[camera]=dict(exact_equal=np.array_equal(recorded,regenerated),
                    max_abs=int(delta.max()),mean_abs=float(delta.mean()))

                obs[camera+'_image']=recorded
            if not all(v['exact_equal'] for v in comparisons.values()):
                write_new(dest/f'restore_mismatch_query{q["query_index"]:04d}.json',comparisons)
                raise RuntimeError('Recorded/restored RGB differs; do not silently accept or launch inference')
            x,proprio,imgs=evaluator._obs_to_model_input(obs,cfg=cfg,processor=proc,
                width=448,height=224,device='cpu',dtype=torch.bfloat16)
            rgb=np.concatenate([evaluator._center_crop_resize(imgs[k],width=224,height=224)
                                for k in ('image','wrist_image')],axis=1)
            path=dest/f'query_{q["query_index"]:04d}.npz'
            values=dict(rgb=rgb,model_image=x.float().numpy(),proprio=proprio.numpy(),
                raw_proprio=evaluator._extract_sim_state(obs),
                recorded_action=np.asarray(q['denormalized_chunk'],dtype=np.float32))
            if path.exists():
                with np.load(path) as old:
                    for k,v in values.items():
                        assert np.array_equal(old[k],v),'Pilot/full restored input changed'
            else:
                np.savez_compressed(path,**values)
            rows.append(dict(query_index=q['query_index'],environment_step=step,
                policy_control_step=q['policy_control_step'],rgb_checks=comparisons,input_file=str(path)))
            print(f'restore {arm} query {q["query_index"]+1}/{len(rec["queries"])}',flush=True)
    finally:
        env.close()
    write_new(dest/('pilot_restoration.json' if pilot else 'restoration.json'),
        dict(passed=True,pilot=pilot,queries=rows,elapsed_s=time.monotonic()-start,
             env_steps=0,model_inferences=0,renderer='CPU OSMesa',
             limitation='Proprio reconstructed from recorded kinematics; no historical controller/RNG-state claim. Action checks are still required.'))


def infer(out,cid,arm,allocation,pilot=False):
    grant=read(allocation)
    if (grant.get('authority') not in ('user','scheduler') or not grant.get('reference')
        or grant.get('scope')!=str(out.resolve()) or not grant.get('cuda_visible_devices')):
        raise RuntimeError('An explicit task-specific user/scheduler GPU allocation is required')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(grant['cuda_visible_devices']):
        raise RuntimeError('Process device does not match the supplied allocation')
    case=selected(out,cid)
    rec=case['arms'][arm]
    inp=inputs_dir(out,cid,arm)
    restore_report=read(inp/('pilot_restoration.json' if pilot else 'restoration.json'))
    assert restore_report['passed']
    dest=attention_dir(out,cid,arm)
    report_path=dest/('pilot_inference.json' if pilot else 'inference.json')
    if report_path.exists():
        raise FileExistsError(report_path)
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import torch
    from visualize_geoeffect_action_attention import Capture,LAYERS,observational_attention,model_config,load_text
    from gae_wam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
    from gae_wam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
    from experiments.libero import eval_libero_single as evaluator
    torch.set_num_threads(2)
    cfg=OmegaConf.load(rec['config'])
    evaluator.set_global_seed(int(cfg.seed),get_worker_init_fn=False)
    proc=instantiate(cfg.data.train.processor).eval()
    proc.set_normalizer_from_stats(load_dataset_stats_from_json(cfg.EVALUATION.dataset_stats_path))
    context,mask,cache=load_text(DEFAULT_PROMPT.format(task=case['instruction']),Path(cfg.data.train.qwen_text_cache_dir))
    start=time.monotonic()
    model=instantiate(model_config(cfg),model_dtype=torch.bfloat16,device='cuda:0')
    model.load_checkpoint(rec['checkpoint'])
    model=model.to('cuda:0').eval()
    audit=model.last_checkpoint_load_audit
    assert not audit['missing_keys'] and not audit['unexpected_keys'] and audit['proprio_encoder']=='loaded_strict'
    assert not model.geometric_effect_enabled and not model.target_module_enabled
    load_s=time.monotonic()-start
    original=observational_attention(model.mot)
    torch.cuda.reset_peak_memory_stats()
    dest.mkdir(parents=True,exist_ok=True)
    checks=[]
    queries=rec['queries'][:3] if pilot else rec['queries']
    for q in queries:
        index=q['query_index']
        path=dest/f'query_{index:04d}.npz'
        check_path=dest/f'query_{index:04d}.json'
        if path.exists() or check_path.exists():
            check=read(check_path)
            if not check['passed'] or not path.is_file():
                raise RuntimeError('Existing incomplete/failed query; no automatic retry')
            checks.append(check)
            continue
        with np.load(inp/f'query_{index:04d}.npz') as data:
            x=torch.from_numpy(data['model_image'].copy()).to('cuda:0',dtype=torch.bfloat16)
            proprio=torch.from_numpy(data['proprio'].copy())
            recorded=data['recorded_action'].copy()
        kwargs=dict(prompt=None,input_image=x,proprio=proprio,context=context,context_mask=mask,
            action_horizon=int(cfg.EVALUATION.action_horizon),num_inference_steps=int(cfg.EVALUATION.num_inference_steps),
            sigma_shift=cfg.EVALUATION.get('sigma_shift'),seed=int(cfg.seed),
            rand_device=str(cfg.EVALUATION.rand_device),text_cfg_scale=float(cfg.EVALUATION.text_cfg_scale),
            negative_prompt=str(cfg.EVALUATION.negative_prompt),tiled=bool(cfg.EVALUATION.tiled))
        normal=None
        if not checks:
            model.mot._mixed_attention=original
            with torch.no_grad(): normal=model.infer_action_flux2(**kwargs)['action']
            observational_attention(model.mot)
        cap=Capture()
        model.mot.action_attention_capture=cap
        query_start=time.monotonic()
        with torch.no_grad(): action=model.infer_action_flux2(**kwargs)['action']
        delattr(model.mot,'action_attention_capture')
        unchanged=normal is None or torch.equal(normal,action)
        actual=evaluator._denormalize_action(action,proc)[0]
        actual[...,-1]=actual[...,-1]*2-1
        actual=evaluator.invert_gripper_action(actual)
        if cfg.EVALUATION.binarize_gripper:
            actual[...,-1]=np.sign(actual[...,-1])
        err=float(np.max(np.abs(actual-recorded)))
        matched=bool(np.allclose(actual,recorded,atol=1e-5,rtol=1e-5))
        check=dict(query_index=index,policy_control_step=q['policy_control_step'],
            historical_action_max_abs_error=err,historical_action_match=matched,
            action_atol=1e-5,action_rtol=1e-5,observer_unchanged=unchanged,
            observer_test_performed=normal is not None,elapsed_s=time.monotonic()-query_start,
            passed=bool(unchanged and matched),inference_seed=int(cfg.seed))
        write_new(check_path,check)
        if not check['passed']:
            raise RuntimeError(f'Action match/observer check failed: {check}; no video claim, no automatic retry')
        rows=sorted(cap.rows,key=lambda r:(r['layer'],r['step']))
        assert len(rows)==len(LAYERS)*int(cfg.EVALUATION.num_inference_steps)
        maps=np.stack([r['map'] for r in rows]).reshape(len(LAYERS),int(cfg.EVALUATION.num_inference_steps),16,*cap.grid)
        assert cap.grid==(14,28) and np.isfinite(maps).all()
        np.savez_compressed(path,maps=maps,action=actual,
            text_proprio_mass=np.stack([r['text_proprio_mass'] for r in rows]),
            action_self_mass=np.stack([r['action_self_mass'] for r in rows]))
        checks.append(check)
        print(f'attention {arm} {index+1}/{len(rec["queries"])} action error={err:.3g}',flush=True)
    write_new(report_path,dict(passed=True,pilot=pilot,checkpoint=rec['checkpoint'],checkpoint_load_audit=audit,
        checks=checks,load_s=load_s,total_s=time.monotonic()-start,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        text_cache=cache,allocation=grant,model_graph='Action-only; no mask, teacher, effect head or future-image generation',
        provenance='Offline re-extraction on recovered recorded inputs; NOT attention stored at original execution time.'))
    model.mot._mixed_attention=original
    del model
    gc.collect()
    torch.cuda.empty_cache()


def font(size,bold=False):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf',size)


def camera_image(raw,step):
    return Image.fromarray(np.concatenate([np.asarray(Image.open(raw/c/f'{step:06d}.png').convert('RGB'))[::-1,::-1]
                                          for c in CAMERAS],axis=1))


def render(out,cid,vmax_quantile=1.0):
    import av
    from redraw_libero_attention_reference_20260924 import camera_upscale,cold_background_colormap,PowerNorm
    case=selected(out,cid)
    live_capture=read(out/'source_manifest.json').get('capture_mode')=='live_closed_loop'
    if vmax_quantile not in (1.0,.995):
        raise ValueError('Supported shared scales: exact maximum or pooled Q99.5')
    tag=cid if vmax_quantile==1.0 else cid+'__q995'
    dest=out/'videos'/tag
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(dest)
    data={}
    native=[]
    for arm in ARMS:
        report=read(attention_dir(out,cid,arm)/'inference.json')
        if live_capture:
            assert report['provenance']=='live_closed_loop_capture'
        rec=case['arms'][arm]
        assert report['passed'] and len(report['checks'])==len(rec['queries'])
        assert all(c['passed'] for c in report['checks'])
        for q in rec['queries']:
            idx=q['query_index']
            with np.load(attention_dir(out,cid,arm)/f'query_{idx:04d}.npz') as payload:
                avg=payload['maps'].astype(np.float64).mean((0,1,2))
            mass=float(avg.sum())
            assert mass>0 and np.isfinite(avg).all()
            value=avg/mass
            with np.load(inputs_dir(out,cid,arm)/f'query_{idx:04d}.npz') as payload:
                rgb=payload['rgb'].copy()
            data[arm,idx]=dict(value=value,rgb=rgb,rgb_mass=mass)
            native.append(value.ravel())
    population=np.concatenate(native)
    threshold=float(np.quantile(population,.95))
    vmax=float(np.quantile(population,vmax_quantile))
    norm=PowerNorm(.5,vmin=0,vmax=vmax,clip=True)
    cmap=cold_background_colormap(norm,threshold)
    for row in data.values():
        color=cmap(norm(camera_upscale(row['value'])))[...,:3]*255
        row['overlay']=Image.fromarray(np.round(.48*row['rgb']+.52*color).clip(0,255).astype(np.uint8))
    dest.mkdir(parents=True,exist_ok=True)
    scale=dict(quantile=95,threshold=threshold,vmax=vmax,vmax_quantile=vmax_quantile,
        saturated_native_patch_fraction=float(np.mean(population>vmax)),gamma=.5,alpha=.52,
        scope='All real replans, both methods and both cameras in this pair; fixed for the whole video',
        normalization='P(patch | all RGB); also retain original RGB attention mass',
        temporal_interpolation=False,tracking=False,per_frame_rescaling=False,
        below_threshold='Cold blue #24208d; not transparent',
        camera_interpolation='Bilinear separately within each 14x14 camera grid')
    write_new(dest/'display_settings.json',scale)
    ends={a:case['arms'][a]['episode']['policy_control_steps'] for a in ARMS}
    frequencies={case['arms'][a]['episode']['control_frequency_hz'] for a in ARMS}
    assert len(frequencies)==1 and None not in frequencies
    fps=int(next(iter(frequencies)))
    width,height=1184,836
    output=dest/'full_replan_attention.mp4'
    container=av.open(str(output),'w')
    stream=container.add_stream('libx264',rate=fps)
    stream.width,stream.height,stream.pix_fmt=width,height,'yuv420p'
    stream.options={'crf':'18','preset':'fast'}
    stream.codec_context.thread_count=2
    frames=[]
    selected_steps=set(np.linspace(0,max(ends.values()),5).round().astype(int))
    try:
        for step in range(max(ends.values())+1):
            canvas=Image.new('RGB',(width,height),'#f5f6fa')
            draw=ImageDraw.Draw(canvas)
            draw.text((16,10),'LIBERO-Plus | Full execution and replan attention',font=font(24,True),fill='#172c4d')
            draw.text((16,42),f'Control step {step} | eval seed {case["evaluation_seed"]} | playback {fps} FPS (not inference wall time)',font=font(16),fill='#40546c')
            draw.text((16,68),'RECORDED EXECUTION  |  main + wrist',font=font(17,True),fill='#172c4d')
            draw.text((608,68),'ATTENTION ON REPLAN INPUT  |  main + wrist',font=font(17,True),fill='#172c4d')
            item=dict(video_frame=step,video_time_s=step/fps,control_step=step,methods={})
            for ri,arm in enumerate(ARMS):
                top=98+ri*334
                rec=case['arms'][arm]
                ep=rec['episode']
                query=timeline_query(rec['queries'],step,ends[arm])
                draw.text((16,top),LABELS[arm],font=font(21,True),fill='#172c4d')
                if query is None:
                    for xx in (16,608):
                        draw.rectangle((xx,top+32,xx+559,top+311),fill='#232b3c')
                        draw.text((xx+28,top+100),f'Terminated at step {ends[arm]}',font=font(23),fill='white')
                        draw.text((xx+28,top+140),'Success' if ep['success'] else 'Failure',font=font(24,True),fill='white')
                    item['methods'][arm]=dict(terminated=True,last_true_control_step=ends[arm])
                    continue
                qidx=query['query_index']
                source_step=step+ep['wait_steps']
                live=camera_image(Path(rec['raw_frames']),source_step).resize((560,280),Image.Resampling.BILINEAR)
                heat=data[arm,qidx]['overlay'].resize((560,280),Image.Resampling.BILINEAR)
                canvas.paste(live,(16,top+32)); canvas.paste(heat,(608,top+32))
                for xx in (16,608):
                    draw.rectangle((xx,top+32,xx+559,top+53),fill='#17223c')
                    draw.text((xx+5,top+33),'agentview',font=font(13),fill='white')
                    draw.text((xx+285,top+33),'robot0_eye_in_hand',font=font(13),fill='white')
                age=step-query['policy_control_step']
                suffix=(' | REPLAN' if age==0 else f' | input held, age {age} steps')
                draw.text((608,top+3),f'Query {qidx+1}/{len(rec["queries"])} @ step {query["policy_control_step"]}'+suffix,
                          font=font(15),fill='#8d4318' if age==0 else '#40546c')
                if step==ends[arm]:
                    draw.text((190,top+3),'TERMINAL: '+('Success' if ep['success'] else 'Failure'),font=font(17,True),fill='#40546c')
                item['methods'][arm]=dict(terminated=False,environment_step=source_step,
                    query_index=qidx,attention_input_control_step=query['policy_control_step'],input_age_steps=age,
                    input_file=str(inputs_dir(out,cid,arm)/f'query_{qidx:04d}.npz'),
                    attention_file=str(attention_dir(out,cid,arm)/f'query_{qidx:04d}.npz'),
                    success=ep['success'] if step==ends[arm] else None)
            caption=textwrap.fill(case['instruction'],width=107)
            draw.text((16,771),caption,font=font(17),fill='#172c4d')
            origin='Attention recorded at each actual replan' if live_capture else 'Offline re-extraction checked against recorded actions'
            scale_label='Q95 threshold; upper Q99.5 clipped' if vmax_quantile<1 else 'Q95 threshold; full max range'
            draw.text((16,811),origin+' | '+scale_label+' | Not causal attribution',font=font(14),fill='#40546c')
            if step in selected_steps or step in ends.values():
                canvas.save(dest/f'preview_step{step:04d}.png')
            frame=av.VideoFrame.from_image(canvas)
            for packet in stream.encode(frame): container.mux(packet)
            frames.append(item)
        for packet in stream.encode(): container.mux(packet)
    finally:
        container.close()
    with av.open(str(output)) as video:
        decoded_count=0
        for decoded_frame in video.decode(video=0):
            assert decoded_frame.width==width and decoded_frame.height==height
            decoded_count+=1
        assert decoded_count==max(ends.values())+1
    write_new(dest/'frame_manifest.json',frames)
    write_new(dest/'validation_report.json',dict(passed=True,frames=len(frames),fps=fps,
        terminal_frames_included=True,all_replans_present=True,fixed_pair_scale=True,
        no_temporal_heatmap_interpolation=True,no_new_rollouts=not live_capture,new_gpu_inference=True,
        historical_success_unchanged=True,action_match_gate_passed=True,
        provenance='live_closed_loop_capture' if live_capture else 'offline_reextraction',
        attention_on_actual_query_input=True,manual_visual_review='pending'))
    print(f'Video ready: {output}',flush=True)


def package(out):
    videos=sorted((out/'videos').glob('*/full_replan_attention.mp4'))
    if not videos:
        raise RuntimeError('No verified attention video to package')
    lines=['<!doctype html><meta charset="utf-8"><title>Replan attention</title>',
           '<style>body{font:16px sans-serif;margin:24px;background:#eef0f7}video,img{max-width:1184px;width:100%}</style>',
           '<h1>ImageWAM / Gae-WAM：完整闭环执行与逐次 replan attention</h1>',
           '<p>左侧是连续执行；右侧是模型最近一次实际输入上的 attention，直到下一次 replan 才更新。不是把旧热图贴在移动物体上。</p>']
    for path in sorted(videos,key=lambda p:('__q995' not in p.parent.name,p.parent.name)):
        rel=path.relative_to(out).as_posix()
        title='推荐：统一 Q99.5 上限，更清楚的暖色热点' if '__q995' in path.parent.name else '参考：完整最大值色标，无高值截断'
        lines.append(f'<h2>{title}</h2><p>{html.escape(path.parent.name)}</p><video controls preload="metadata" src="{rel}"></video>')
        lines.append('<p>可在播放器中暂停；<button onclick="this.parentNode.previousElementSibling.playbackRate=0.5">0.5× 慢放</button> <button onclick="this.parentNode.previousElementSibling.playbackRate=1">1× 播放</button></p>')
        lines.append(f'<p><a href="{rel}" download>下载完整 MP4</a> · <a href="README.md">来源与解释</a></p>')
        lines.append('<h3>真实步号关键帧（点击放大）</h3>')
        for preview in sorted(path.parent.glob('preview_step*.png')):
            relative=preview.relative_to(out).as_posix()
            lines.append(f'<a href="{relative}"><img loading="lazy" style="max-width:560px;margin:8px" src="{relative}" alt="{preview.stem}"></a>')
    (out/'index.html').write_text('\n'.join(lines))
    with zipfile.ZipFile(out/'replan_attention_videos.zip','x',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((out/'videos').rglob('*')):
            if path.is_file(): archive.write(path,path.relative_to(out))
        for filename in ('index.html','source_manifest.json','recovery_audit.json','README.md',
                         'pilot_report.json','validation_report.json','budget_ledger.json','allocation.json',
                         'review_shortlist.md','historical_vs_captured.csv','preflight.json','config_path_diff.json',
                         'relabel_report.json'):
            if (out/filename).exists(): archive.write(out/filename,filename)
        archive.write(Path(__file__),'scripts/'+Path(__file__).name)
        if read(out/'source_manifest.json').get('capture_mode')=='live_closed_loop':
            for name in ('capture_libero_replan_attention_20260925.py','run_figure3_capture_pilot.py',
                         'figure3_capture_recorder.py','visualize_geoeffect_action_attention.py',
                         'redraw_libero_attention_reference_20260924.py'):


                if name=='redraw_libero_attention_reference_20260924.py':
                    archive.writestr('scripts/'+name,(ROOT/'scripts/analysis'/name).read_text().replace('EffectWAM',LABELS['geoeffect']))
                else:
                    archive.write(ROOT/'scripts/analysis'/name,'scripts/'+name)
            for config in sorted((out/'resolved_configs').rglob('*.yaml')):
                archive.write(config,config.relative_to(out))
    print(out/'replan_attention_videos.zip',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','restore','infer','render','package'))
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--case-id',choices=CASES,default=CASES[0])
    parser.add_argument('--arm',choices=ARMS)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--allocation',type=Path)
    parser.add_argument('--vmax-quantile',type=float,choices=(1.0,.995),default=1.0)
    args=parser.parse_args()
    out=args.output.resolve()
    if args.stage=='prepare': prepare(out)
    elif args.stage=='package': package(out)
    elif args.stage=='render': render(out,args.case_id,args.vmax_quantile)
    else:
        if args.arm is None: parser.error('--arm is required')
        if args.stage=='restore': restore(out,args.case_id,args.arm,args.pilot)
        else:
            if args.allocation is None: parser.error('GPU inference requires --allocation')
            infer(out,args.case_id,args.arm,args.allocation,args.pilot)


if __name__=='__main__':
    main()
