"""CPU-only reference-layout redraw of saved genuine LIBERO attention tensors."""
import argparse
import csv
import html
import json
from pathlib import Path
import shutil
import textwrap
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, PowerNorm, to_rgb
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT/'artifacts/reports/geoeffect_action_attention_20260909'
ARMS = ('imagewam', 'geoeffect')
METHODS = ('ImageWAM', 'EffectWAM')
PHASES = ('no_effect_approach', 'contact_onset', 'active_manipulation', 'placement_late_effect')
PHASE_NAMES = ('Approach', 'Contact onset', 'Manipulation', 'Placement')
COOLWARM_STOPS = [(0, '#163a7a'), (.42, '#326ab5'), (.58, '#a9cce8'),
                  (.65, '#f5f2e9'), (.72, '#fee6a0'), (.86, '#ec8649'), (1, '#b92632')]
WARM_STOPS = [(0, '#fff6cb'), (.65, '#ffdd80'), (.85, '#f68a42'), (1, '#c62832')]
COLD_BACKGROUND = '#24208d'


def cold_background_colormap(norm, threshold):
    """Uniform blue below cutoff; fade to a warm-only scale above cutoff."""
    levels=np.linspace(0,1,4096)
    probabilities=norm.inverse(levels)
    fade=np.sqrt(np.clip((probabilities-threshold)/(norm.vmax-threshold),0,1))
    warm=LinearSegmentedColormap.from_list('attention_warm',WARM_STOPS,N=4096)(levels)[:,:3]
    colors=(1-fade[:,None])*np.array(to_rgb(COLD_BACKGROUND))+fade[:,None]*warm
    return ListedColormap(colors,name='cold_background_warm_attention')


def camera_upscale(value):
    if value.shape != (14,28):
        raise ValueError(value.shape)
    return np.concatenate([np.asarray(Image.fromarray(value[:, x:x+14].astype(np.float32)).resize(
                           (224,224), Image.Resampling.BILINEAR)) for x in (0,14)], axis=1)


def highlight_alpha(dense, threshold):
    """Display-only fade: transparent below a shared threshold, no map edits."""
    return .78*np.clip((dense-threshold)/(.30*threshold),0,1)


def draw(out, samples, data, stem, audit_labels=False, threshold=None, palette='jet'):

    vmax=max(float(data[s['identity_id']][a].max()) for s in samples for a in ARMS)
    norm=PowerNorm(.5,vmin=0,vmax=vmax)
    cmap = (LinearSegmentedColormap.from_list('attention_coolwarm', COOLWARM_STOPS, N=256)
            if palette == 'coolwarm' else
            cold_background_colormap(norm,threshold) if palette == 'cold_background' else
            matplotlib.colormaps[palette])
    fig=plt.figure(figsize=(13,6.35 if audit_labels else 6.0),facecolor='white')
    left,right,gap=.065,.012,.008
    case_width=(1-left-right-gap)/2
    cell_height=case_width*13/2/(6.35 if audit_labels else 6.0)
    bottom=.20 if audit_labels else .155
    row_gap=.004
    caption_positions=[]
    for ci,sample in enumerate(samples):
        sid=sample['identity_id']
        x=left+ci*(case_width+gap)
        caption_positions.append(x+case_width/2)
        for ri,arm in enumerate(ARMS):
            y=bottom+(1-ri)*(cell_height+row_gap)
            ax=fig.add_axes([x,y,case_width,cell_height])
            ax.imshow(data[sid]['rgb'],interpolation='nearest')
            dense=camera_upscale(data[sid][arm])
            opacity=(.52 if palette == 'cold_background' else
                     .48 if threshold is None else highlight_alpha(dense,threshold))
            ax.imshow(dense,cmap=cmap,norm=norm,alpha=opacity,interpolation='nearest')
            ax.axvline(223.5,color='white',lw=.6,alpha=.8)
            for xx,name in ((7,'agentview'),(231,'robot0_eye_in_hand')):
                ax.text(xx,8,name,color='white',fontsize=7.5,va='top',
                        bbox=dict(facecolor='black',edgecolor='none',alpha=.22,pad=1.5))
            ax.set(xlim=(-.5,447.5),ylim=(223.5,-.5))
            ax.axis('off')
    for ri,method in enumerate(METHODS):
        y=bottom+(1-ri)*(cell_height+row_gap)+cell_height/2
        fig.text(.029,y,method,rotation=90,ha='center',va='center',fontsize=17,color='#193849',fontweight='normal')
    for sample,x in zip(samples,caption_positions):

        caption='“'+sample['language'][0].upper()+sample['language'][1:].rstrip('.')+'.”'
        fig.text(x,bottom-.023,textwrap.fill(caption,width=48),ha='center',va='top',fontsize=13,
                 fontstyle='italic',color='#275b74',linespacing=1.18)
        if audit_labels:
            phase=PHASE_NAMES[PHASES.index(sample['phase'])]
            fig.text(x,.073,f'{sample["suite"]} / task {sample["task_id"]:02d} | {phase} | ep {sample["episode"]}, frame {sample["frame"]}',
                     ha='center',va='center',fontsize=8,color='#404040')
    if audit_labels:
        cax=fig.add_axes([.40,.035,.25,.013])
        scalar=matplotlib.cm.ScalarMappable(norm=norm,cmap=cmap)
        fig.colorbar(scalar,cax=cax,orientation='horizontal',ticks=[0,vmax/4,vmax],format='%.3f')
        fig.text(.25,.041,'P(patch | all RGB)',ha='center',va='center',fontsize=8)
        fig.text(.83,.041,'Shared scale; attention ≠ causality',ha='center',va='center',fontsize=8)
    for ext in ('png','pdf','svg'):
        fig.savefig(out/f'{stem}.{ext}',dpi=240,bbox_inches='tight',pad_inches=.05,facecolor='white')
    plt.close(fig)
    return dict(figure=stem,cases=[s['identity_id'] for s in samples],
                vmin=0,vmax=vmax,gamma=.5,colormap=cmap.name,
                colormap_stops=(COOLWARM_STOPS if palette == 'coolwarm' else
                                WARM_STOPS if palette == 'cold_background' else None),
                background_color=COLD_BACKGROUND if palette == 'cold_background' else None,
                threshold_display=('Constant blue at/below threshold; blend blue to warm with sqrt(clip((p-threshold)/(vmax-threshold),0,1))'
                                   if palette == 'cold_background' else 'Transparent below threshold'),
                alpha=(.52 if palette == 'cold_background' else
                       .48 if threshold is None else '0.78 * clip((p-threshold)/(0.30*threshold),0,1)'),
                scale_scope='Both methods x both cameras x both cases in this figure',
                threshold=threshold,extra_blur=False,display_interpolation='Bilinear within each camera only',
                audit_labels=audit_labels)


def main(source,out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty output: {out}')
    manifest=json.loads((source/'source_manifest.json').read_text())
    by_id={s['identity_id']:s for s in manifest['samples']}
    old_ids=json.loads((source/'thresholded/display_settings.json').read_text())['selection']
    primary_pairs={p:[next(s for s in manifest['samples'] if (s['suite'],s['task_id'],s['phase'])==(suite,tid,p))
                      for suite,tid in (('libero_goal',1),('libero_10',6))] for p in PHASES}
    assert primary_pairs[PHASES[0]][0]['language']=='put the bowl on the stove'
    assert primary_pairs[PHASES[0]][1]['language']=='put the white mug on the plate and put the chocolate pudding to the right of the plate'
    selected={s['identity_id']:s for pair in primary_pairs.values() for s in pair}
    selected.update({sid:by_id[sid] for sid in old_ids})
    out.mkdir(parents=True,exist_ok=True)
    (out/'raw_rgb').mkdir()
    data,source_index={},[]
    with (source/'paired_attention_metrics.csv').open() as handle:
        old_metrics={r['identity_id']:r for r in csv.DictReader(handle)}
    for sid,sample in selected.items():
        inp_path=source/'inputs'/sid/'input.npz'
        with np.load(inp_path) as inp:
            rgb=inp['rgb'].copy()
        assert rgb.shape==(224,448,3)
        Image.fromarray(rgb).save(out/'raw_rgb'/f'{sid}.png')
        data[sid]={'rgb':rgb}
        for arm,method in zip(ARMS,METHODS):
            path=source/arm/f'{sid}.npz'
            with np.load(path) as payload:
                assert payload['maps'].shape==(6,10,16,14,28)
                avg=payload['maps'].astype(np.float64).mean((0,1,2))
            assert np.isfinite(avg).all() and avg.min()>=0 and avg.sum()>0
            assert abs(float(avg.sum())-float(old_metrics[sid][arm+'_rgb_mass']))<1e-12
            data[sid][arm]=avg/avg.sum()
            assert abs(data[sid][arm].sum()-1)<1e-12
            source_index.append(dict(case_id=sid,method=method,source_arm=arm,
                checkpoint=manifest['arms'][arm]['checkpoint'],training_seed=manifest['training_seed'],
                inference_noise_seed=manifest['inference_noise_seed'],evaluation_seed=None,
                suite=sample['suite'],task_id=sample['task_id'],phase=sample['phase'],
                episode=sample['episode'],frame=sample['frame'],language=sample['language'],
                attention_source=str(path),input_source=str(inp_path),rgb_mass=float(avg.sum()),
                cameras=['agentview','robot0_eye_in_hand'],raw_rgb=f'raw_rgb/{sid}.png'))

    probe=np.concatenate([np.zeros((14,14)),np.ones((14,14))],axis=1)
    dense=camera_upscale(probe)
    assert np.all(dense[:,:224]==0) and np.all(dense[:,224:]==1)
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none'})
    settings=[]

    settings.append(draw(out,primary_pairs[PHASES[0]],data,'libero_attention_reference_style'))
    settings.append(draw(out,primary_pairs[PHASES[0]],data,'libero_attention_reference_style_annotated',True))
    for phase in PHASES[1:]:
        settings.append(draw(out,primary_pairs[phase],data,f'libero_attention_{phase}',True))
    for i in range(2):
        settings.append(draw(out,[by_id[s] for s in old_ids[i*2:i*2+2]],data,f'previous_examples_page{i+1}',True))
    (out/'asset_manifest.json').write_text(json.dumps(source_index,ensure_ascii=False,indent=2)+'\n')
    metadata=dict(source_manifest=str(source/'source_manifest.json'),reference_image='/data/user/微信图片_20260924204725_147_18.png',
                  selection='Reference task identities, existing phase_slot=1 observations; main figure uses common initial/approach observations for full-scene visibility. All phases retained; no outcome/attention-gain filtering. Previous four example IDs unchanged.',
                  reference_role='Layout and continuous overlay style only; reference pixels/heatmaps are not used as experimental evidence.',
                  method_labels=dict(zip(ARMS,METHODS)),normalization='Original P(patch | all RGB), never per-camera or per-method min-max',
                  reduction='Unchanged: mean over all heads (already saved), six fixed layers, ten denoise steps and sixteen action queries',
                  figure_settings=settings)
    (out/'display_settings.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
    shutil.copyfile(source/'source_manifest.json',out/'original_source_manifest.json')
    body=['<!doctype html><meta charset="utf-8"><title>LIBERO attention redraw</title>',
          '<style>body{font:16px sans-serif;margin:24px;background:#eee}img{max-width:1350px;width:100%}section{margin:30px 0}a{margin-right:16px}</style>',
          '<h1>LIBERO attention：参考版式重绘</h1>',
          '<p>上 ImageWAM，下 EffectWAM；左右是不同任务，每个任务保留外部相机与腕部视角。仅重绘已有真实 attention，不重新推理。</p>',
          '<p><a href="README.md">说明</a><a href="asset_manifest.json">逐图来源</a></p>']
    for setting in settings:
        stem=setting['figure']
        body += [f'<section><h2>{html.escape(stem)}</h2>',
                 ' '.join(f'<a href="{stem}.{ext}">{ext.upper()}</a>' for ext in ('png','pdf','svg')),
                 f'<a href="{stem}.png"><img loading="lazy" src="{stem}.png"></a></section>']
    (out/'index.html').write_text('\n'.join(body))
    (out/'README.md').write_text('''# LIBERO attention：参考图片版式重绘

## 交付

- 主版 `libero_attention_reference_style.png/pdf/svg`：两个与参考图指令一致的任务，ImageWAM 在上、EffectWAM 在下；每格包含 `agentview` 和 `robot0_eye_in_hand`。
- `_annotated` 版增加精确任务/帧信息和共享色标；另外输出接触、搬运、放置阶段。
- `previous_examples_page1/2` 把此前四个固定示例原样重排，没有改变原示例身份。
- index.html 离线浏览；raw_rgb 是无标注 RGB；asset_manifest.json 提供每格精确 checkpoint、episode/frame、原始 attention 路径。

## 与参考图对应的修改

采用上下方法、左右任务、相机并排、连续蓝—黄—红热力覆盖、底部真实指令。移除旧图中额外的原图列、差异列和 mask 轮廓，避免画面拥挤。
参考图中的 FastWAM / ImageWAM 标签不适用于本次比较，所以保留真实方法名 ImageWAM / EffectWAM（原日志 geoeffect）。

主版任务为 libero_goal/task01 的“put the bowl on the stove”与 libero_10/task06 的“put the white mug on the plate and put the chocolate pudding to the right of the plate”。
主版使用原有 approach/初始观测，原因是共同输入中的场景与物体更完整可见，不是根据 attention 优劣选择。其余三阶段完整保留，不把正反变化删除。

## 数据与颜色真实性

- 只读取 20260909 已保存的真实 attention；本轮零新推理、零训练、零 rollout、零 GPU 作业。
- 来源仍是两个 train seed42、step034720 checkpoint，在相同示范 RGB/状态/语言/噪声上的离线 Action→RGB attention，不是闭环执行。
- 原层/head/去噪步/action query 的平均方式及全部 RGB 条件概率归一化不变；逐例 RGB attention 质量与旧 CSV 核验一致。
- 连续 jet 配色，alpha=0.48，gamma=0.5；不再做 Q90/Q95 透明阈值。不增加高斯模糊、不移动热点、不重新估计模型输出。
- 每张图的两个模型、两相机、两个案例共享同一 vmax（该图全部原生 patch 值的最大值）。不同图可能有不同 vmax，不能跨图仅按颜色深浅比较数值；精确配置见 display_settings.json。
- 不做每模型或每相机 min-max 拉伸；原生 14×28 网格仅在各相机内部双线性放大，不跨相机边界插值。
- 主版省略色条用于排版，annotated 版保留色条供核查。参考图像只作布局参考，不复制它的热区或实验结论。
- attention 不是像素级定位、成功率或因果解释；当前材料来自训练分布示范，不能独立证明跨分支机制或普遍改进。

## 复现

在项目根目录，以全新输出目录运行：

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 /data/user/mask3dimagewam/.target3d_venv/bin/python scripts/analysis/redraw_libero_attention_reference_20260924.py --output /path/to/new/output
```

脚本纯 CPU，仅需已有 numpy/Pillow/matplotlib；旧图、原始 NPZ 与统计均不修改。
''')
    validation=dict(passed=True,unique_cases=len(selected),paired_arrays=len(source_index),
                    original_rgb_masses_match=True,native_grid=[14,28],camera_seams_preserved=True,
                    all_maps_finite_and_normalized=True,main_cases=[s['identity_id'] for s in primary_pairs[PHASES[0]]],
                    figures=len(settings),new_inference=False,new_training=False,new_rollouts=False,gpu_used=False,
                    historical_files_modified=False)
    for path in out.glob('*.png'):
        with Image.open(path) as im: im.verify()
    (out/'validation_report.json').write_text(json.dumps(validation,indent=2)+'\n')
    with zipfile.ZipFile(out/'libero_attention_reference_style.zip','x',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.rglob('*')):
            if path.is_file() and path.suffix!='.zip':
                archive.write(path,path.relative_to(out))
        archive.write(Path(__file__),'scripts/'+Path(__file__).name)
    print(json.dumps(validation,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    main(args.source,args.output)
