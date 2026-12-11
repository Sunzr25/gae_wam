#!/usr/bin/env python3
"""Deterministic offline boxes and reference markers on existing Figure 3 RGB."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import html
import json
import math
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT/'artifacts/figure3_candidates/20260913_full_r3'
ARMS = ('imagewam', 'geoeffect')
KINDS = ('current', 'predicted', 'executed', 'demo')
CAMERAS = ('agentview', 'robot0_eye_in_hand')
LABELS = {'imagewam': 'ImageWAM', 'geoeffect': 'EffectWAM / GeoEffect 2D+3D'}
TITLES = {'current': '当前观测 t', 'predicted': '预测终点 t+16',
          'executed': '执行动作后的终点 t+16', 'demo': '共同示范终点 t+16'}
ORANGE = '#ed9315'
TEAL = '#00c4a4'
BLUE = '#2185ff'
YELLOW = '#f6d74b'
FOCUS = ['libero_10__task08__placement_late_effect__s1',
         'libero_spatial__task09__active_manipulation__s2',
         'libero_spatial__task02__placement_late_effect__s2',
         'libero_object__task03__active_manipulation__s2',
         'libero_spatial__task05__active_manipulation__s1']
NOTES = {
    FOCUS[0]: '看被持摩卡壶与蓝色参考十字的相对位置。改善只有几个原生像素，不是明显抓放纠错。',
    FOCUS[1]: '反向参考：看预测碗是否仍在夹爪附近。EffectWAM 预测碗抬高，但实际与示范碗在柜面。',
    FOCUS[2]: '自动高分不等于强视觉证据。看碗的位置；预测 mask 形状差异也会改变中心，不能只看数字。',
    FOCUS[3]: '两模型都未清楚表达真实终点中横倒的瓶子；预测中存在瓶身重影风险，不是完整修正案例。',
    FOCUS[4]: '历史候选的外部预测 mask 无效：不画预测目标框，不给中心距离。腕部运动也不能当世界位移。',
}


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def mask_geometry(mask, valid=True):
    mask = np.asarray(mask)
    if mask.ndim != 2 or not valid or not np.isfinite(mask).all():
        return None
    y, x = np.where(mask > 0)
    if not len(x):
        return None
    return dict(bbox=[int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1],
                centre=[float(x.mean()), float(y.mean())], area=int(len(x)))


def shared_roi(original, geometries, width=224, height=224):
    assert 0 <= original[0] < original[2] <= width
    assert 0 <= original[1] < original[3] <= height


    for g in geometries:
        if g and any((g['bbox'][0] < original[0], g['bbox'][1] < original[1],
                      g['bbox'][2] > original[2], g['bbox'][3] > original[3])):
            return [0, 0, width, height], 'paired_full_frame_fallback_to_avoid_target_clipping'
    return list(original), 'unchanged_common_current_demo_roi'


def transform(point, roi, size):
    scale = min(size/(roi[2]-roi[0]), size/(roi[3]-roi[1]))
    dx = (size-(roi[2]-roi[0])*scale)/2
    dy = (size-(roi[3]-roi[1])*scale)/2
    return ((point[0]-roi[0])*scale+dx, (point[1]-roi[1])*scale+dy)


def gap(a, b):
    return math.dist(a['centre'], b['centre']) if a and b else None


@lru_cache(None)
def font(size):
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', size)


def dashed(draw, start, end, fill, width=2, dash=8):
    length=math.dist(start,end)
    if not length:return
    for offset in range(0,math.ceil(length),dash*2):
        a=offset/length;b=min(offset+dash,length)/length
        draw.line((start[0]+(end[0]-start[0])*a,start[1]+(end[1]-start[1])*a,
                   start[0]+(end[0]-start[0])*b,start[1]+(end[1]-start[1])*b),fill=fill,width=width)


def box(draw, bounds, color, dashed_box=False):
    x0,y0,x1,y1=bounds
    if dashed_box:
        for a,b in [((x0,y0),(x1,y0)),((x1,y0),(x1,y1)),((x1,y1),(x0,y1)),((x0,y1),(x0,y0))]:
            dashed(draw,a,b,'#111111',5);dashed(draw,a,b,color,3)
    else:
        draw.rectangle(bounds,outline='#111111',width=5)
        draw.rectangle(bounds,outline=color,width=3)


def tile(rgb, roi, size, geometry, reference, kind, camera, annotated, locator_roi=None):
    cropped=rgb.crop(roi)
    scale=min(size/cropped.width,size/cropped.height)
    resized=cropped.resize((round(cropped.width*scale),round(cropped.height*scale)),Image.Resampling.LANCZOS)
    base=Image.new('RGB',(size,size),'#ffffff')
    base.paste(resized,((size-resized.width)//2,(size-resized.height)//2))
    if not annotated:return base
    draw=ImageDraw.Draw(base)
    if locator_roi:
        p0=transform(locator_roi[:2],roi,size);p1=transform(locator_roi[2:],roi,size)
        box(draw,[*p0,*p1],YELLOW,True)
    if geometry:
        p0=transform(geometry['bbox'][:2],roi,size)
        p1=transform([geometry['bbox'][2]-1,geometry['bbox'][3]-1],roi,size)
        box(draw,[*p0,*p1],ORANGE if kind=='predicted' else TEAL,kind=='predicted')
        x,y=transform(geometry['centre'],roi,size)
        draw.ellipse((x-4,y-4,x+4,y+4),fill=ORANGE if kind=='predicted' else TEAL,outline='#111111',width=1)

    if reference and camera=='agentview' and kind!='current':
        rx,ry=transform(reference['centre'],roi,size)
        dashed(draw,(0,ry),(size,ry),BLUE,2)
        if geometry and kind!='demo':
            x,y=transform(geometry['centre'],roi,size)
            draw.line((x,y,rx,ry),fill='#111111',width=4)
            draw.line((x,y,rx,ry),fill=BLUE,width=2)
        for color,width in [('#ffffff',7),(BLUE,3)]:
            draw.line((rx-10,ry,rx+10,ry),fill=color,width=width)
            draw.line((rx,ry-10,rx,ry+10),fill=color,width=width)
    return base


def load_case(rows, source):
    assert len(rows)==8
    first=rows[0];cid=first['case_id'];camera=first['camera'];view=CAMERAS.index(camera)
    original_roi=first['roi']
    assert all(r['case_id']==cid and r['camera']==camera and r['roi']==original_roi for r in rows)
    assert all(r['source_status']=='verified_record_pair' and r['training_seed']==42
               and r['evaluation_seed']==42 and r['horizon']==16 for r in rows)
    assert len({(r['method'],r['image_type']) for r in rows})==8
    panels={};records=[]
    for row in rows:
        arm,kind=row['method'],row['image_type'];run=Path(row['source_record']).parent
        maskfile=run/('sam3_masks.npz' if kind=='predicted' else 'oracle_masks.npz')
        maskkey={'executed':'executed'}.get(kind,kind)
        with np.load(maskfile,allow_pickle=False) as masks:
            validity=bool(masks['predicted_valid'][view]) if kind=='predicted' else True
            geometry=mask_geometry(masks[maskkey][view],validity)
        rgb=Image.open(source/row['raw_output']).convert('RGB')
        with Image.open(row['source_path']) as native:
            assert np.array_equal(np.asarray(rgb),np.asarray(native.convert('RGB').crop(row['camera_box'])))
        item=dict(row,mask_source=str(maskfile),mask_key=maskkey,mask_view=view,
                  mask_kind='existing_SAM_prediction_not_ground_truth' if kind=='predicted' else 'simulator_oracle_target',
                  recorded_mask_valid=validity,geometry=geometry)
        panels[(arm,kind)]=(rgb,item);records.append(item)
    for kind in ['current','demo']:
        assert np.array_equal(np.asarray(panels[('imagewam',kind)][0]),np.asarray(panels[('geoeffect',kind)][0]))
        assert panels[('imagewam',kind)][1]['geometry']==panels[('geoeffect',kind)][1]['geometry']
    roi,rule=shared_roi(original_roi,[r['geometry'] for r in records])
    reference=panels[('imagewam','demo')][1]['geometry']
    for r in records:
        r['annotation_roi']=roi;r['annotation_roi_rule']=rule
        r['reference_geometry']=reference
        r['centre_gap_to_demo_native_px']=gap(r['geometry'],reference) if camera=='agentview' and r['image_type']!='current' else None
        r['gap_definition']='Euclidean mask-centre gap in native 224x224 image pixels; NOT E_visual, E_closure, world displacement, or accuracy ground truth'
    return panels,records,roi


def render(rows, source, out):
    panels,records,roi=load_case(rows,source)
    first=rows[0];cid=first['case_id'];camera=first['camera']
    reference=panels[('imagewam','demo')][1]['geometry']
    note=NOTES.get(cid,'自动辅助标注：请同时查看不带框版本。框来自已有 mask，valid 标志不保证对象身份/轮廓正确。')
    if camera!='agentview':
        note='腕部视角仅辅助定位；相机随手臂运动，不用于判断世界位移或本例的正负改善。'
    outputs={}
    for mode in ['full','zoom']:
        kinds=KINDS if mode=='full' else KINDS[1:]
        size=384 if mode=='full' else 512
        width=32+len(kinds)*(size+16);height=224+2*(size+124)+54
        viewroi=[0,0,224,224] if mode=='full' else roi
        for annotated in [False,True]:
            canvas=Image.new('RGB',(width,height),'#f4f6f9');d=ImageDraw.Draw(canvas)
            d.text((16,10),cid,font=font(21),fill='#162638')
            d.text((16,46),f'{camera} | frame {first["demo_frame"]} → {first["demo_frame"]+16} | H=16 | train/eval seed=42/42',font=font(20),fill='#162638')
            d.text((16,78),'橙虚线：预测 SAM 框（非真值）；青实线：真实目标框；蓝＋/虚线：共同示范中心/水平参考',font=font(19),fill='#24384a')
            d.text((16,110),'短线仅提示图像中心间距，不是动作或轨迹。原始像素未移动；两方法相同缩放与裁剪。',font=font(19),fill='#24384a')
            d.text((16,142),note,font=font(18),fill='#7d4424')
            if camera!='agentview':
                d.text((16,175),'腕部相机会运动：不叠加示范位置参考线，不展示像素位移距离。',font=font(19),fill='#944529')
            else:
                d.text((16,175),'预测生成方式：full_sample_from_noise（现有代码链追踪；历史完整执行代码快照 unknown）',font=font(18),fill='#44566a')
            for row,arm in enumerate(ARMS):
                y=218+row*(size+124)
                d.text((16,y),LABELS[arm],font=font(24),fill='#142535')
                for col,kind in enumerate(kinds):
                    x=16+col*(size+16);rgb,item=panels[(arm,kind)]
                    d.text((x,y+36),TITLES[kind],font=font(21),fill='#172a3e')
                    im=tile(rgb,viewroi,size,item['geometry'],reference,kind,camera,annotated,roi if mode=='full' else None)
                    canvas.paste(im,(x,y+70))
                    if not item['geometry']:caption='目标 mask 无效：不画目标框/不提供距离'
                    elif kind=='predicted':caption='框源：已有 SAM，可能错分'
                    else:caption='框源：模拟器目标 mask'
                    d.text((x,y+size+74),caption,font=font(17),fill='#36485b')
                    dist=item['centre_gap_to_demo_native_px']
                    if dist is not None:
                        d.text((x,y+size+98),f'距示范中心 {dist:.1f} 原生 px（非 effect 指标）',font=font(17),fill='#36485b')
            d.text((16,height-36),'固定状态 16 步诊断；没有完整任务成功标签。相近示范终点不意味着其他可行终点错误。',font=font(18),fill='#34485d')
            name=f'{cid}__{camera}__{mode}_{"annotated" if annotated else "plain"}.png'
            path=out/'figures'/name;canvas.save(path)
            outputs[f'{mode}_{"annotated" if annotated else "plain"}']=str(path.relative_to(out))
    for item in records:
        dest=out/'raw'/cid/f'{item["method"]}__{item["image_type"]}__{camera}.png'
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/item['raw_output'],dest);dest.chmod(0o644)
        item['original_gallery_raw_output']=item.pop('raw_output')
        for key in ['crop_output','preview_output','zoom_preview_output','stitched_output','contact_sheet_output']:
            if key in item:item['original_gallery_'+key]=item.pop(key)
        item['raw_output']=str(dest.relative_to(out))
        item['annotation_outputs']=outputs
        item['annotation_note']=note
    return dict(case_id=cid,camera=camera,outputs=outputs,records=records,note=note,roi=roi)


STYLE='body{max-width:1680px;margin:24px auto;padding:0 16px;font:18px system-ui;color:#183047;background:#f4f6f9}img{max-width:100%}a{color:#1164ab}article{background:white;padding:18px;margin:20px 0;border:1px solid #ced9e4}button{font:inherit;padding:8px}code{overflow-wrap:anywhere}.warn{color:#a34b12}'


def page(title,body):
    return '<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(title)+'</title><style>'+STYLE+'</style><body><h1>'+html.escape(title)+'</h1>'+body+'</body></html>'


def gallery(out,rendered):
    casegroups=defaultdict(list)
    for r in rendered:casegroups[r['case_id']].append(r)
    ordered=[c for c in FOCUS if c in casegroups]+[c for c in casegroups if c not in FOCUS]
    cards=[]
    for cid in ordered:
        body='<p><a href="../index.html">返回总览</a> · <button onclick="document.querySelectorAll(\'img[data-plain]\').forEach(i=>{i.dataset.on=i.dataset.on===\'1\'?\'0\':\'1\';i.src=i.dataset.on===\'1\'?i.dataset.marked:i.dataset.plain})">显示 / 隐藏框和辅助线</button></p>'
        body+='<p class="warn">'+html.escape(casegroups[cid][0]['note'])+'</p>'
        for r in casegroups[cid]:
            body+='<h2>'+html.escape(r['camera'])+'</h2>'
            for mode in ['zoom','full']:
                marked='../'+r['outputs'][mode+'_annotated'];plain='../'+r['outputs'][mode+'_plain']
                body+=f'<p><a href="{marked}">打开标注图</a> · <a href="{plain}">打开无框对比</a></p><img data-on="1" data-plain="{plain}" data-marked="{marked}" src="{marked}">'
            body+='<details><summary>逐张无标注原图 / 来源</summary><ul>'
            for asset in r['records']:
                body+=f'<li><a href="../{asset["raw_output"]}">{asset["method"]} / {asset["image_type"]}</a><br><code>{html.escape(asset["source_path"])}</code></li>'
            body+='</ul></details>'
        (out/'cases'/f'{cid}.html').write_text(page(cid,body))
        first=casegroups[cid][0]
        cards.append(f'<article><a href="cases/{cid}.html"><h2>{html.escape(cid)}</h2><img loading="lazy" src="{first["outputs"]["zoom_annotated"]}"></a><p>{html.escape(first["note"])}</p></article>')
    body='<p>先看前两个案例。橙虚框是已有预测 SAM 标注，不是真值；青框是模拟器目标 mask；蓝十字是共同示范中心。两方法使用同一规则。</p><p class="warn">中心距离是新增的 2D 读图辅助量，不是旧 E_visual/E_closure，也不是 3D 位移。不要把小像素差异讲成明确动作纠错。</p><p>进入案例页可一键隐藏所有框，恢复原始画面。全图和配对统一放大图均保留。</p><p><a href="README.md">说明与复现</a> · <a href="annotation_manifest.jsonl">逐图标注来源</a> · <a href="validation_report.json">验证记录</a></p>'
    (out/'index.html').write_text(page('Figure 3 标注辅助浏览',body+''.join(cards)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=DEFAULT_INPUT)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--case',action='append',default=[])
    p.add_argument('--workers',type=int,choices=[1,2],default=2)
    args=p.parse_args();source=args.input.resolve();out=args.output.resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError('Refusing nonempty output: '+str(out))
    out.mkdir(parents=True,exist_ok=True)
    for d in ['figures','raw','cases','source']:(out/d).mkdir(exist_ok=True)
    groups=defaultdict(list)
    for line in (source/'asset_manifest.jsonl').read_text().splitlines():
        row=json.loads(line)
        if row['package']=='A' and (not args.case or row['case_id'] in args.case):
            groups[(row['case_id'],row['camera'])].append(row)
    if not groups:raise ValueError('No requested existing A assets')
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rendered=list(pool.map(lambda rows:render(rows,source,out),groups.values()))
    records=[a for r in rendered for a in r['records']]
    with (out/'annotation_manifest.jsonl').open('w') as f:
        for row in records:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    gallery(out,rendered)
    for name in ['source_manifest.json','selection_rules.json','candidates_A.csv','candidates_B.csv']:
        shutil.copyfile(source/name,out/'source'/name)
    mapping=defaultdict(list)
    for index,asset in enumerate(records):
        mapping[asset['raw_output']].append(index)
        for path in asset['annotation_outputs'].values():mapping[path].append(index)
    actual={str(p.relative_to(out)) for p in out.rglob('*.png')}
    assert actual==set(mapping)
    for path in actual:
        with Image.open(out/path) as im:im.verify()
    for r in rendered:
        assert len({tuple(a['annotation_roi']) for a in r['records']})==1
        for a in r['records']:
            with Image.open(out/a['raw_output']) as im,Image.open(source/a['original_gallery_raw_output']) as original:
                assert np.array_equal(np.asarray(im),np.asarray(original))
    write_json(out/'composition_manifest.json',dict(asset_manifest='annotation_manifest.jsonl',index_base=0,images=dict(mapping)))
    summary=dict(cases=len({r['case_id'] for r in rendered}),camera_cases=len(rendered),source_rgb_records=len(records),
        exported_pngs=len(actual),paired_crop_rule_identical=True,all_images_source_indexed=True,raw_pixels_unchanged=True,
        prediction_mask_invalid=sum(a['image_type']=='predicted' and a['geometry'] is None for a in records),
        no_wrist_reference_overlay=True,box_review='automatic from existing masks; selected examples require visual review',
        new_model_inference=0,new_rollouts=0,new_gpu_jobs=0,workers=args.workers)
    write_json(out/'validation_report.json',summary)
    (out/'README.md').write_text('# Figure 3 标注版\n\n打开 index.html，进入案例后可一键显示/隐藏框与辅助线。\n\n'
        '本包覆盖上一包选出的 A 案例；不另选结果。B 无正式视频，仍不生成闭环图片。\n\n'
        '- 黄虚框：配对统一 ROI；橙虚框：已有预测 SAM mask 外接框（非真值）；青实框：模拟器目标 mask。\n'
        '- 蓝十字/水平虚线：共同示范 mask 中心；短线仅连接两个图像中心，不是动作或运动轨迹。\n'
        '- 距离单位是原生 224×224 图像的 pixel，不是画布放大后的 pixel；不是旧 effect 指标或真实 3D 位移。\n'
        '- 无效 mask 不画框、不编造中心；valid 也不保证分割正确。腕部相机不显示跨帧参考或距离。\n'
        '- 两方法相同颜色规则、缩放和 ROI。若旧 ROI 截掉任一有效目标，两侧同时回退完整视野。\n'
        '- 像素不移位、不调色、不补画物体。保留无框对比与每张原图。字与框只是导航辅助。\n'
        '- 完整来源见 annotation_manifest.jsonl；所有导出 PNG 关联见 composition_manifest.json。历史代码快照 unknown。\n\n'
        '## 复现（原项目根目录）\n\n```bash\nCUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /data/user/mask3dimagewam/.target3d_venv/bin/python scripts/analysis/annotate_figure3_candidates.py --input '+str(source)+' --output artifacts/figure3_candidates/annotations_reproduce_20260913 --workers 2\n```\n\n'+json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2));print(out/'index.html')


if __name__=='__main__':main()
