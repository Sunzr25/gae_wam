#!/usr/bin/env python3
"""CPU composition of recorded observations only; never imports a policy/env."""
from __future__ import annotations
import argparse
import csv
import html
import json
from pathlib import Path
import shutil

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.analysis.figure3_capture_recorder import CAMERAS, aligned_steps

METHODS = ('imagewam','geoeffect')
LABELS = {'imagewam':'ImageWAM','geoeffect':'EffectWAM'}


def read(path): return json.loads(Path(path).read_text())
def write(path, obj): Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def font(size):
    p=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    return ImageFont.truetype(str(p),size) if p.exists() else ImageFont.load_default()


def validate_episode(directory):
    episode=read(directory/'episode.json');frames=read(directory/'frames.json')
    actions=read(directory/'executed_actions.json'); queries=read(directory/'action_queries.json')
    if episode['exception'] or type(episode['success']) is not bool: raise ValueError('Not a valid formal episode')
    end=episode['environment_steps']
    if len(actions)!=end or [a['environment_step_after'] for a in actions]!=list(range(1,end+1)):
        raise ValueError('Action/control-step gap')
    for camera in CAMERAS:
        seq=[f for f in frames if f['camera']==camera]
        if [f['environment_step'] for f in seq] != list(range(end+1)):
            raise ValueError('Missing/duplicate observation, including terminal frame')
        for f in seq:
            p=Path(f['output'])
            if not p.is_file(): raise FileNotFoundError(p)
            if f['environment_step'] and f['sampling']!='post_env_step':raise ValueError('Wrong frame sampling')
    for a in actions:
        if a['exception']:raise ValueError('Exceptional action in valid episode')
        if a['phase']=='policy':
            q=queries[a['query_index']]
            if a['query_offset'] != a['environment_step_before']-q['environment_step']:
                raise ValueError('Chunk/control mapping mismatch')
            np.testing.assert_array_equal(a['actual_env_step_action'],q['denormalized_chunk'][a['query_offset']])
    return episode,frames


def display_frame(directory,camera,step):
    with Image.open(directory/camera/f'{step:06d}.png') as im:
        return im.convert('RGB').transpose(Image.Transpose.ROTATE_180)


def valid_roi(roi,width,height):
    if roi is None:return None
    x0,y0,x1,y1=map(int,roi)
    if not(0<=x0<x1<=width and 0<=y0<y1<=height): raise ValueError('ROI outside image')
    return [x0,y0,x1,y1]


def cell(directory,camera,step,end,wait,method,success,roi=None,width=360,crop_only=False):
    result=Image.new('RGB',(width,480 if roi is not None and not crop_only else 404),'#f7f7f7')
    d=ImageDraw.Draw(result)
    if step is None:
        d.text((12,100),'Terminated',font=font(25),fill='#333')
        d.text((12,143),f'Last real control step: {end-wait}',font=font(17),fill='#333')
        return result
    im=display_frame(directory,camera,step)
    if crop_only:
        picture=im.crop(tuple(roi));picture.thumbnail((width,width),Image.Resampling.LANCZOS)

        scale=min(width/picture.width,width/picture.height)
        picture=picture.resize((round(picture.width*scale),round(picture.height*scale)),Image.Resampling.LANCZOS)
        result.paste(picture,((width-picture.width)//2,36+(width-picture.height)//2))
    else:
        picture=im.resize((width,width),Image.Resampling.LANCZOS)
        result.paste(picture,(0,36))
    label=f'{LABELS[method]} | control {step-wait}'
    if step==end: label+=' | '+('Success' if success else 'Failure')
    d.text((8,8),label,font=font(15),fill='#222')
    if roi is not None and not crop_only:

        scale=width/im.width; box=[int(x*scale) for x in roi]
        d.rectangle((box[0],box[1]+36,box[2],box[3]+36),outline='#ffdd33',width=2)
        crop=im.crop(tuple(roi));crop.thumbnail((118,72),Image.Resampling.LANCZOS)
        result.paste(crop,(4,402))
        d.text((130,430),'Shared ROI',font=font(14),fill='#333')
    return result


def encode(path, frames, fps):
    writer=imageio.get_writer(path,format='FFMPEG',codec='libx264',fps=fps,pixelformat='yuv420p',
                             macro_block_size=1,ffmpeg_params=['-threads','1'])
    count=0
    try:
        for frame in frames:
            writer.append_data(np.asarray(frame));count+=1
    finally:writer.close()
    reader=imageio.get_reader(path)
    try:
        decoded=reader.count_frames();reader.get_data(0);reader.get_data(decoded-1)
        if decoded!=count:raise ValueError('Encoded video frame count mismatch')
    finally:reader.close()
    return dict(path=str(path),frames=count,fps=fps,first_and_last_decode_pass=True,
                video_time_mapping='video frame / playback FPS; not an inferred control frequency')


def compose(source,output,case_ids=None,roi_path=None,fps=24):
    source,output=source.resolve(),output.resolve()
    if output.exists() and any(output.iterdir()):raise FileExistsError(output)
    output.mkdir(parents=True,exist_ok=True)
    for name in ('videos','contact_sheets','raw_assets','cropped_assets','cases'):(output/name).mkdir()
    locked=read(source/'locked_candidates.json')['candidates']
    ledger=read(source/'budget_ledger.json')
    roi_map=read(roi_path) if roi_path else {}
    assets=[];video_meta=[];results=[];cards=[];pairs=[]
    for case in locked:
        cid=case['case_id']
        if case_ids and cid not in case_ids:continue
        valid={a['method']:a for a in ledger['attempts'] if a['case_id']==cid and a['status']=='valid'}
        if set(valid)!=set(METHODS):
            cards.append(f'<h2>{html.escape(cid)}</h2><p>Pending capture or technical exception; not labeled as a task failure.</p>')
            continue
        dirs={m:source/'raw_frames'/cid/m for m in METHODS}
        episodes={m:validate_episode(dirs[m])[0] for m in METHODS}
        ends=[episodes[m]['environment_steps'] for m in METHODS]
        waits=[episodes[m]['wait_steps'] for m in METHODS]
        if len(set(waits))!=1:raise ValueError('Wait-step mismatch')
        wait=waits[0]
        if any(c['errors'] for c in episodes['geoeffect']['paired_start_checks']):raise ValueError('Pair start mismatch')
        if len(episodes['geoeffect']['paired_start_checks'])!=2:raise ValueError('Both start checks required')
        results.append(dict(case_id=cid,historical_imagewam_success=case['imagewam_success'],
            historical_effectwam_success=case['geoeffect_success'],captured_imagewam_success=episodes['imagewam']['success'],
            captured_effectwam_success=episodes['geoeffect']['success'],
            historical_category_reproduced=(case['imagewam_success'],case['geoeffect_success'])==tuple(episodes[m]['success'] for m in METHODS),
            recovery_type='R3',historical_binary_provenance='unknown'))
        pairs.append(dict(case_id=cid,episodes=episodes,paired_start_pass=True))
        body=f'<h1>{html.escape(cid)}</h1><p>{html.escape(case["task"])} | {case["axis"]} | eval seed {case["evaluation_seed"]}</p>'
        body+='<p>New matched capture in the current environment, not recovered historical video. No causal/mechanistic inference.</p>'
        for camera in CAMERAS:
            sample=display_frame(dirs['imagewam'],camera,wait)
            roi=valid_roi(roi_map.get(cid,{}).get(camera),*sample.size)
            schedules={'time_aligned':aligned_steps(ends,wait,5)[1],
                'relative_progress':[np.linspace(wait,end,5).round().astype(int).tolist() for end in ends]}
            for mode, schedule in schedules.items():
                height=480 if roi is not None else 404
                sheet=Image.new('RGB',(1800,2*height+58),'white')
                display_mode='relative progress (independent control times)' if mode=='relative_progress' else mode
                title=f'{camera} | {display_mode} | eval seed {case["evaluation_seed"]} | train seed 42 / step034720'
                ImageDraw.Draw(sheet).text((10,15),title,font=font(23),fill='#222')
                for row,m in enumerate(METHODS):
                    for col,step in enumerate(schedule[row]):
                        tile=cell(dirs[m],camera,step,ends[row],wait,m,episodes[m]['success'],roi)
                        sheet.paste(tile,(360*col,58+row*height))
                        if step is not None:
                            suffix=f'{cid}__{m}__{camera}__env{step:06d}.png'
                            raw=output/'raw_assets'/suffix
                            if not raw.exists():display_frame(dirs[m],camera,step).save(raw)
                            crop_path=None
                            if roi is not None:
                                crop_path=output/'cropped_assets'/suffix
                                if not crop_path.exists():display_frame(dirs[m],camera,step).crop(tuple(roi)).save(crop_path)
                            assets.append(dict(case_id=cid,method=m,camera=camera,environment_step=step,
                                policy_control_step=step-wait,original_file=str(dirs[m]/camera/f'{step:06d}.png'),
                                display_transform='180-degree rotation, same as formal evaluator',raw_output=str(raw),
                                crop_output=str(crop_path) if crop_path else None,ROI=roi,
                                roi_coordinate_space='native-resolution display after rotation',
                                schedule=mode,role='new closed-loop observation',success_source=str(dirs[m]/'episode.json')))
                name=f'{cid}__{camera}__{mode}.png'
                sheet.save(output/'contact_sheets'/name)
                body+=f'<h2>{camera}: {display_mode}</h2><a href="../contact_sheets/{name}"><img width="100%" src="../contact_sheets/{name}"></a>'
                if mode=='relative_progress':body+='<p>Rows independently sampled at 0/25/50/75/100% of their own recorded duration; NOT aligned semantic stages or equal elapsed times.</p>'
                if roi is not None:
                    closeup=Image.new('RGB',(1800,866),'white')
                    ImageDraw.Draw(closeup).text((10,15),f'{camera} | fixed shared ROI {roi} | {display_mode}',font=font(22),fill='#222')
                    for row,m in enumerate(METHODS):
                        for col,step in enumerate(schedule[row]):
                            closeup.paste(cell(dirs[m],camera,step,ends[row],wait,m,episodes[m]['success'],roi,crop_only=True),(360*col,58+404*row))
                    roi_name=f'{cid}__{camera}__{mode}__ROI.png'
                    closeup.save(output/'contact_sheets'/roi_name)
                    body+=f'<p>Shared workspace close-up; full frames retained above. Yellow box is a viewing aid, not a predicted mask.</p><a href="../contact_sheets/{roi_name}"><img width="100%" src="../contact_sheets/{roi_name}"></a>'
            for m in METHODS:
                end=episodes[m]['environment_steps']
                name=f'{cid}__{camera}__{m}.mp4'
                def frames(m=m,end=end):
                    for step in range(end+1):
                        im=display_frame(dirs[m],camera,step)
                        view=Image.new('RGB',(im.width,im.height+32),'white');view.paste(im,(0,32))
                        msg=f'{LABELS[m]} | env {step}'
                        if step==end:msg+=' | '+('Success' if episodes[m]['success'] else 'Failure')
                        ImageDraw.Draw(view).text((4,6),msg,font=font(13),fill='black')
                        yield view
                video_meta.append(encode(output/'videos'/name,frames(),fps))
                body+=f'<p>{camera} / {LABELS[m]} <video width="320" controls src="../videos/{name}"></video></p>'
            name=f'{cid}__{camera}__synchronized.mp4'
            def synchronized():
                for step in range(max(ends)+1):
                    view=Image.new('RGB',(512,300),'white')
                    for k,m in enumerate(METHODS):
                        d=ImageDraw.Draw(view);end=ends[k]
                        if step<=end:
                            view.paste(display_frame(dirs[m],camera,step),(256*k,40))
                            label=f'{LABELS[m]} env {step}'
                            if step==end:label+=' '+('Success' if episodes[m]['success'] else 'Failure')
                            d.text((256*k+3,8),label,font=font(13),fill='black')
                        else:
                            d.text((256*k+8,90),f'{LABELS[m]} Terminated',font=font(16),fill='black')
                            d.text((256*k+8,120),f'Last real env step: {end}',font=font(13),fill='black')
                    yield view
            video_meta.append(encode(output/'videos'/name,synchronized(),fps))
            body+=f'<p>Synchronized {camera} <video width="640" controls src="../videos/{name}"></video></p>'
        body+='<h2>Unannotated selected frames / provenance</h2>'
        for asset in [a for a in assets if a['case_id']==cid]:
            body+='<a href="../raw_assets/'+Path(asset['raw_output']).name+'">'+html.escape(f'{asset["method"]} {asset["camera"]} env{asset["environment_step"]}')+'</a> · '
        (output/'cases'/f'{cid}.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:16px sans-serif;margin:24px}video{vertical-align:middle}</style>'+body)
        preview=f'{cid}__agentview__time_aligned.png'
        cards.append(f'<h2><a href="cases/{cid}.html">{html.escape(cid)}</a></h2><p>{html.escape(case["task"])}</p><a href="cases/{cid}.html"><img width="100%" src="contact_sheets/{preview}"></a>')
    write(output/'validation_report.json',dict(pairs_checked=len(pairs),pairs=pairs,video_files=len(video_meta),
        all_video_frame_counts_and_endpoint_decodes_pass=True,uniform_roi_and_display_transform=True,
        actual_manual_visual_review='pending',new_rollouts_by_composer=0,training=0,model_inference=0))
    write(output/'video_manifest.json',video_meta)
    write(output/'asset_manifest.json',assets)
    (output/'asset_manifest.jsonl').write_text(''.join(json.dumps(a,ensure_ascii=False)+'\n' for a in assets))
    write(output/'budget_snapshot.json',ledger)
    write(output/'historical_vs_captured.json',results)
    if results:
        with (output/'historical_vs_captured.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Figure 3 matched captures</title>'
        '<style>body{font:16px sans-serif;max-width:1500px;margin:24px auto}img{border:1px solid #ddd}</style>'
        '<h1>Figure 3 — actual matched closed-loop captures</h1><p>Post-hoc qualitative selection; historical and captured outcomes remain separate. '
        'A recorded failure is not a technical exception. Video FPS is playback only. All native observations are retained at the capture source.</p>'
        '<p><a href="historical_vs_captured.csv">Historical vs captured outcomes</a> · '
        '<a href="asset_manifest.json">Asset provenance</a> · <a href="video_manifest.json">Video frame/time mapping</a> · '
        '<a href="validation_report.json">Technical validation</a></p>'+''.join(cards))
    (output/'README.md').write_text('Source: '+str(source)+'\n\nNew matched closed-loop observations only, not historical videos or future predictions. '
        'Time-aligned rows use common policy control steps; relative-progress rows independently sample 0/25/50/75/100% of their own durations, not semantic stages. '
        'Terminated cells contain no repeated terminal image. RAW source observations are unmodified; display copies use the evaluator orientation. '
        'ROI is null unless an explicit shared coordinate map was supplied. Manual visual review pending.\n')
    print(json.dumps(dict(output=str(output),pairs=len(pairs),videos=len(video_meta),assets=len(assets))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--case-id',action='append')
    p.add_argument('--roi',type=Path);p.add_argument('--fps',type=int,default=24)
    args=p.parse_args();compose(args.source,args.output,args.case_id,args.roi,args.fps)
