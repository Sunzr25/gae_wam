"""Independent external measurements; CPU only, no effect-head self-report."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scripts.analysis.run_mechanism_effect_validation_20260916 import METHODS, read, write, rows


def centroid(mask):
    y, x = np.nonzero(np.asarray(mask, dtype=bool))
    return None if not len(x) else np.array([x.mean(), y.mean()])


def distances(current, predicted, executed, demo):
    """Equal-weight endpoint distances of target centroids; shared current cancels."""
    c, p, a, d = map(centroid, [current, predicted, executed, demo])
    if any(v is None for v in [c, p, a, d]):
        return dict(visual_px=None, action_px=None, closure_px=None, zero_effect_px=None)
    return dict(visual_px=float(np.linalg.norm(p-d)), action_px=float(np.linalg.norm(a-d)),
                closure_px=float(np.linalg.norm(p-a)), zero_effect_px=float(np.linalg.norm(c-d)))


def paired_cluster_ci(records, metric, control, samples=20000, seed=20260907):
    """Pooled state mean; same original task keeps both phases in every draw."""
    tasks = sorted({(r['suite'], r['task']) for r in records})
    lookup = {(r['identity'], r['method']):r for r in records}
    values = []
    for row in records:
        if row['method'] != 'effectwam': continue
        other = lookup[(row['identity'], control)]
        if row[metric] is not None and other[metric] is not None:
            values.append(((row['suite'], row['task']), other[metric]-row[metric]))
    if not values:
        return dict(metric=metric, control=control, n=0, gain=None, ci95=None, ci98_75=None)
    sums = np.array([sum(v for task,v in values if task==t) for t in tasks])
    counts = np.array([sum(task==t for task,v in values) for t in tasks])
    rng = np.random.default_rng(seed)
    draws = []
    for suite in sorted({t[0] for t in tasks}):
        ids = [i for i,t in enumerate(tasks) if t[0]==suite]
        draws.append(rng.choice(ids, (samples,len(ids)), replace=True))
    draws = np.concatenate(draws,axis=1)
    n = counts[draws].sum(axis=1)
    boot = sums[draws].sum(axis=1)[n>0]/n[n>0]
    return dict(metric=metric, control=control, n=int(counts.sum()), contributing_tasks=int((counts>0).sum()),
        gain=float(sums.sum()/counts.sum()), ci95=np.percentile(boot,[2.5,97.5]).tolist(),
        ci98_75=np.percentile(boot,[.625,99.375]).tolist(), empty_bootstrap_draws=int((n==0).sum()))


def csv_write(path, records):
    with path.open('x') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)


def preview(root, output, keys):
    """Fixed first locked identities, never the most favorable outcomes."""
    paths = []
    for key in keys:
        sheet = Image.new('RGB', (4*320, 4*352+45), 'white')
        draw = ImageDraw.Draw(sheet)
        draw.text((8,5), key+' | full-noise endpoint; fixed snapshot; H=16', fill='black')
        for i,m in enumerate(METHODS):
            files = [root/'replay'/key/'current.png', root/'predictions'/m/f'{key}.png',
                     root/'replay'/key/f'{m}.png', root/'replay'/key/'demo.png']
            oracle = np.load(root/'replay'/key/'oracle_masks.npz')
            sam = np.load(root/'segments'/key/f'segment_{m}.npz')
            masks = [oracle['current'][0], sam['endpoint'], oracle[m][0], oracle['demo'][0]]
            for j,(file,mask,title) in enumerate(zip(files,masks,['Current / oracle','Prediction / SAM','Execution / oracle','Demo / oracle'])):
                image = Image.open(file).convert('RGB').crop((0,0,224,224))

                binary = np.asarray(mask,dtype=bool)
                edge = binary & ~(np.roll(binary,1,0)&np.roll(binary,-1,0)&np.roll(binary,1,1)&np.roll(binary,-1,1))
                pixels=np.asarray(image).copy(); pixels[edge]=[255,180,0]
                image=Image.fromarray(pixels).resize((312,312),Image.Resampling.BILINEAR)
                x,y=j*320,i*352+45
                sheet.paste(image,(x,y+30)); draw.text((x+4,y+3),m+' '+title,fill='black')
        name=key+'.png'; sheet.save(output/name); paths.append(name)
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>External effect validation</title>'
        '<h1>Fixed first locked states: technical review, not selected winners</h1>'
        '<p>Agentview. Orange contour: target mask; oracle for real images, SAM for generated endpoint. '
        'Raw images are retained outside this review directory.</p>'
        +''.join(f'<p>{p}</p><a href="{p}"><img src="{p}" width="1100"></a>' for p in paths))


def summarize(root, phase):

    for batch in (['pilot','remaining'] if phase=='all' else [phase]):
        read(root/f'{batch}_validation.json')
    selected = read(root/'plan.json')['states'] if phase=='all' else rows(root,phase,0,1)
    output = root/f'{phase}_analysis'
    if output.exists() and any(output.iterdir()): raise FileExistsError(output)
    output.mkdir(exist_ok=True)
    records=[]; coverage=[]; calibration=[]
    for row in selected:
        ident=row['identity']; key=ident['identity_id']; directory=root/'replay'/key
        replay=read(directory/'record.json'); oracle=np.load(directory/'oracle_masks.npz')
        current=oracle['current'][0]; demo=oracle['demo'][0]
        sam={m:np.load(root/'segments'/key/f'segment_{m}.npz') for m in METHODS}
        diagnostics={m:read(root/'segments'/key/f'segment_{m}.json') for m in METHODS}

        oracle_support=all(int(oracle[m][0].sum())>=10 for m in ['current','demo']+METHODS)
        method_valid={m:bool(np.all(sam[m]['valid']) and np.min(sam[m]['confidence'])>=.5 and
                             diagnostics[m]['current_oracle_iou']>=.5) for m in METHODS}
        common=bool(oracle_support and all(method_valid.values()))
        coverage.append(dict(identity=key,oracle_support=oracle_support,common=common,**method_valid))
        for m in ['demo']+METHODS:
            category='segment' if m=='demo' else 'segment_execution'
            diag=read(root/'segments'/key/f'{category}_{m}.json')
            calibration.append(dict(identity=key,method=m,endpoint_oracle_iou=diag['endpoint_oracle_iou'],
                current_oracle_iou=diag['current_oracle_iou'],valid=all(diag['valid'])))
        before=np.array(replay['start_pose']['position_world_m'])
        demo_position=np.array(replay['results']['demo']['position_world_m'])
        free=bool(replay['body']['free_object_gt3d_eligible'])
        for m in METHODS:
            measured=distances(current,sam[m]['endpoint'],oracle[m][0],demo)
            actual=np.array(replay['results'][m]['position_world_m'])
            r=dict(identity=key,suite=ident['base_suite'],task=ident['base_task_index'],phase=ident['phase'],
                method=m,common_visual_support=common,individual_visual_valid=method_valid[m],free_object_gt3d=free,
                gt_action_mm=float(np.linalg.norm(actual-demo_position)*1000) if free else None,
                gt_zero_effect_mm=float(np.linalg.norm(demo_position-before)*1000) if free else None,
                visual_px=measured['visual_px'] if common else None,
                action_px=measured['action_px'] if common else None,
                closure_px=measured['closure_px'] if common else None,
                zero_effect_px=measured['zero_effect_px'] if common else None,
                oracle_action_px=float(np.linalg.norm(centroid(oracle[m][0])-centroid(demo))) if oracle_support else None,
                target_body=replay['body']['body_name'])
            records.append(r)
    csv_write(output/'per_state_metrics.csv', records)
    csv_write(output/'coverage.csv',coverage); csv_write(output/'segmentation_calibration.csv',calibration)
    metrics=['visual_px','action_px','closure_px','gt_action_mm']
    per_task=[]
    for suite,task in sorted({(r['suite'],r['task']) for r in records}):
        for method in METHODS:
            group=[r for r in records if (r['suite'],r['task'],r['method'])==(suite,task,method)]
            entry=dict(suite=suite,original_task_id=task,method=method,locked_states=len(group))
            for metric in metrics:
                available=[r[metric] for r in group if r[metric] is not None]
                entry[metric+'_n']=len(available)
                entry[metric+'_mean']=float(np.mean(available)) if available else None
            per_task.append(entry)
    csv_write(output/'per_task_contributions.csv',per_task)
    comparisons=[paired_cluster_ci(records,metric,control) for control in ['grounding_only','imagewam','2d_only'] for metric in metrics]
    means={}
    for m in METHODS:
        means[m]={}
        for metric in metrics+['zero_effect_px','gt_zero_effect_mm','oracle_action_px']:
            a=[r[metric] for r in records if r['method']==m and r[metric] is not None]
            means[m][metric]=float(np.mean(a)) if a else None
    joint={}
    lookup={(r['identity'],r['method']):r for r in records}
    for c in ['grounding_only','imagewam','2d_only']:
        counts=dict(both_closer=0,visual_only=0,action_only=0,neither_or_tie=0,total=0)
        for r in records:
            if r['method']!='effectwam' or r['visual_px'] is None: continue
            other=lookup[(r['identity'],c)]
            v=other['visual_px']>r['visual_px']; a=other['action_px']>r['action_px']
            counts['both_closer' if v and a else 'visual_only' if v else 'action_only' if a else 'neither_or_tie']+=1
            counts['total']+=1
        joint[c]=counts
    report=dict(states=len(selected),original_tasks=len({(r['suite'],r['task']) for r in records}),
        shared_visual_valid_states=sum(r['common'] for r in coverage),
        gt3d_states=sum(r['free_object_gt3d'] for r in records if r['method']=='effectwam'),
        segmentation_calibration_pairs=len(calibration),
        segmentation_calibration_median_iou=float(np.median([r['endpoint_oracle_iou'] for r in calibration])),
        method_means=means,paired_contrasts=comparisons,joint_improvement=joint,
        intervals='20,000 suite-stratified original-task cluster bootstrap. 95% pointwise; 98.75% Bonferroni for the four primary Grounding-only contrasts. No paired binary test on continuous errors.',
        restrictions=['One training seed, fixed final checkpoints; inference seed 42, not additional training replicates.',
            'Post-hoc mechanism diagnostic, not preregistered causal proof.',
            'All 80 locked states retained in inventory; visual estimates conditional on explicit common valid support.',
            'Target-centroid distances can change with occlusion and segmentation. Calibration does not certify generated-image identity.',
            'World-coordinate GT3D applies to free objects only, not articulated target root bodies.',
            'Demonstration is one feasible reference; smaller distance is not synonymous with task success.',
            '16-step open-loop diagnostic, not deployed 12-step replanning or a full closed-loop success test.'],
        training_steps=0)
    write(output/'report.json',report)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
    fig,axes=plt.subplots(1,4,figsize=(12,3.2),layout='constrained')
    titles=['Visual-to-demo error\nreduction (px)','Executed-to-demo error\nreduction (px)',
            'Visual-execution closure\nerror reduction (px)','Executed-to-demo GT3D\nerror reduction (mm)']
    for ax,metric,title in zip(axes,metrics,titles):
        for i,c in enumerate(['grounding_only','imagewam','2d_only']):
            result=next(r for r in comparisons if r['metric']==metric and r['control']==c)
            if result['gain'] is None: continue
            low,high=result['ci95']; ax.plot([low,high],[i,i],color='#31688e',lw=1.5)
            ax.plot(result['gain'],i,'o',color='#31688e',ms=5)
        ax.axvline(0,color='.5',ls=':',lw=.8); ax.set_yticks(range(3),['Grounding-only','ImageWAM','2D-only'])
        ax.invert_yaxis(); ax.set_title(title,fontsize=9); ax.set_xlabel('Control − EffectWAM')
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle(f'External endpoint diagnostics: {len(selected)} locked states; visual common support {report["shared_visual_valid_states"]}'+(' — PILOT' if phase!='all' else ''),fontsize=11)
    for ext in ['pdf','svg','png']:fig.savefig(output/f'external_effect_contrasts.{ext}',dpi=400)
    plt.close(fig)
    primary=[r for r in comparisons if r['control']=='grounding_only']
    lines=['# 独立对象效应检验','',f'固定状态：{len(selected)}；共同视觉有效：{report["shared_visual_valid_states"]}；自由物体 GT3D：{report["gt3d_states"]}。','',
           '以下为 Grounding-only − EffectWAM，正值表示完整方法误差较小。','',
           '| 指标 | 差值 | task-cluster 95% CI | 98.75% CI（四主比较校正） |','|---|---:|---|---|']
    for r in primary:lines.append(f'| {r["metric"]} | {r["gain"]} | {r["ci95"]} | {r["ci98_75"]} |')
    lines+=['','所有指标独立于训练 effect head。共同有效集、掩码校准和各任务贡献均保留。不能把较小 closure 单独解读成“两侧都更准确”，也不能把示范距离当任务成功率。','',
            '只有一个 training seed；不估计训练随机性。16 步开环诊断，不是闭环性能、因果认证或历史逐 rollout 复现。']
    (output/'README_zh.md').write_text('\n'.join(lines)+'\n')
    review=output/'review'; review.mkdir()
    preview(root,review,[r['identity']['identity_id'] for r in selected[:min(3,len(selected))]])
    print(json.dumps({k:report[k] for k in ['states','shared_visual_valid_states','gt3d_states','method_means']},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--phase',choices=['pilot','all'],default='pilot')
    a=p.parse_args();summarize(a.output.resolve(),a.phase)
