"""Remove weak visual overlays from the existing LIBERO reference-style gallery."""
import argparse
import html
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
from PIL import Image
from redraw_libero_attention_reference_20260924 import (ROOT, ARMS, draw, highlight_alpha,
    cold_background_colormap, COLD_BACKGROUND, PowerNorm, to_rgb)


def main(previous,output,palette='jet'):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    previous_settings=json.loads((previous/'display_settings.json').read_text())
    source=Path(previous_settings['source_manifest']).parent
    manifest=json.loads((source/'source_manifest.json').read_text())
    by_id={s['identity_id']:s for s in manifest['samples']}
    thresholds=json.loads((source/'thresholded/display_settings.json').read_text())
    ids=sorted({sid for f in previous_settings['figure_settings'] for sid in f['cases']})
    data={}
    for sid in ids:
        with np.load(source/'inputs'/sid/'input.npz') as inp:
            data[sid]={'rgb':inp['rgb'].copy()}
        for arm in ARMS:
            with np.load(source/arm/f'{sid}.npz') as payload:
                avg=payload['maps'].astype(np.float64).mean((0,1,2))
            data[sid][arm]=avg/avg.sum()
            assert np.isfinite(data[sid][arm]).all()
    output.mkdir(parents=True,exist_ok=True)
    settings=[]
    native_retention=[]
    for q in (90,95):
        threshold=float(thresholds['versions'][str(q)]['attention_threshold'])

        probe=np.array([0,threshold*.99,threshold,threshold*1.3,threshold*10])
        alpha=highlight_alpha(probe,threshold)
        assert np.all(alpha[:3]==0) and np.allclose(alpha[3:],.78)
        if palette == 'cold_background':
            probe_norm=PowerNorm(.5,vmin=0,vmax=threshold*8)
            probe_cmap=cold_background_colormap(probe_norm,threshold)
            assert np.allclose(probe_cmap(probe_norm(probe[:2]))[:,:3],to_rgb(COLD_BACKGROUND))
            hottest=probe_cmap(1.)[:3]
            assert hottest[0]>hottest[2]
        for spec in previous_settings['figure_settings']:
            samples=[by_id[sid] for sid in spec['cases']]
            result=draw(output,samples,data,spec['figure']+f'_q{q}',spec['audit_labels'],threshold,palette)
            assert result['vmax']==spec['vmax'] and result['vmin']==spec['vmin']
            result['quantile']=q
            result['threshold_scope']=thresholds['threshold_population']
            settings.append(result)
        for sid in ids:
            for arm in ARMS:
                native=data[sid][arm]
                native_retention.append(dict(case_id=sid,method=arm,quantile=q,
                    native_patches_above_threshold=int((native>threshold).sum()),total_patches=392))
    for filename in ('asset_manifest.json','original_source_manifest.json'):
        shutil.copyfile(previous/filename,output/filename)
    shutil.copytree(previous/'raw_rgb',output/'raw_rgb')
    (output/'display_settings.json').write_text(json.dumps(dict(previous_gallery=str(previous),
        threshold_source=str(source/'thresholded/display_settings.json'),
        recommendation='Q95 for sparse highlights; Q90 if more context is wanted',
        normalization_unchanged=True,normalization_limits_unchanged=True,palette=palette,figures=settings,
        native_retention=native_retention),indent=2)+'\n')
    body=['<!doctype html><meta charset="utf-8"><title>LIBERO attention: sparse highlights</title>',
          '<style>body{font:16px sans-serif;background:#f4f4f4;margin:24px}img{max-width:1350px;width:100%}section{margin:28px 0}a{margin-right:16px}</style>',
          '<h1>LIBERO attention：只显示明显热点</h1>',
          '<p>Q95 更简洁，Q90 保留更多区域。相同阈值用于两方法/相机/案例；弱热区透明、边缘渐隐，RGB 原图不改变。</p>']
    if palette == 'coolwarm':
        body.append('<p>冷暖配色：较弱的可见 attention 为蓝色，强热点为浅黄—橙红。颜色只表示强度，不区分方法，也不表示正负贡献。</p>')
    if palette == 'cold_background':
        body[-1]='<p>统一冷蓝背景，attention 热点用浅黄—橙红；Q95 更简洁，Q90 保留更多区域。两方法共享阈值、颜色映射和 0.52 叠加强度。原始 RGB 另存于 raw_rgb。</p>'

    ordered=sorted(settings,key=lambda s:(not s['figure'].startswith('libero_attention_reference_style_q'),-s['quantile'],s['figure']))
    for spec in ordered:
        stem=spec['figure']
        body += [f'<section><h2>{html.escape(stem)}</h2>',
                 ' '.join(f'<a href="{stem}.{ext}">{ext.upper()}</a>' for ext in ('png','pdf','svg')),
                 f'<a href="{stem}.png"><img loading="lazy" src="{stem}.png"></a></section>']
    (output/'index.html').write_text('\n'.join(body))
    readme='''# LIBERO attention 稀疏热点版

沿用上一版全部案例、帧、上下方法布局、真实 attention 和各图共同色标；不筛掉不利案例，不更换 checkpoint。

## 显示修改

- Q90 / Q95 阈值直接复用 20260909 的审计值：分别为 0.006663924246241082 / 0.010392820234111274。
- 阈值来自全部 160 组固定观测×两方法的原生 RGB patch 条件概率，跨方法、相机、案例共享。不是对每幅图各选前 10% / 5%。
- 小于等于阈值时热区完全透明，露出未改色的 RGB。阈值到 1.3 倍阈值之间只对透明度线性渐变；更强处 alpha=0.78，避免突然截断的硬边。
- 保留所有超过阈值的区域，包括背景热点；不手工只保留目标、不按方法删除碎片、不重新归一化、不额外高斯模糊。
- 颜色仍沿用同一张上一版的 jet / gamma=0.5 / vmin/vmax，两方法和两视角共用。Q90/Q95 的数值色标相同。
- 某视角没有热点仅表示低于共享显示阈值，不代表没有 attention。阈值图不能替代完整图、原始数据或因果分析。

主推荐 `libero_attention_reference_style_q95.png`；Q90 提供更宽松的显示。两版均保留四阶段和此前示例，提供 PNG/PDF/SVG。

全部纯 CPU 重绘，零推理、零训练、零 rollout。原图、NPZ、旧图和统计未修改。

复现（项目根目录，输出目录必须为空或不存在）：

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 /data/user/mask3dimagewam/.target3d_venv/bin/python scripts/analysis/render_libero_attention_sparse_20260924.py --output /path/to/new/output
```
'''
    if palette == 'coolwarm':
        readme=readme.replace('颜色仍沿用同一张上一版的 jet / gamma=0.5 / vmin/vmax，两方法和两视角共用。Q90/Q95 的数值色标相同。',
            '配色改为深蓝→浅蓝→浅色中间带→浅黄→橙红；移除 jet 的绿色过渡。颜色仅表示 attention 强度，不代表方法、正负贡献或统计显著性。gamma=0.5 / vmin/vmax 与上一版相同，两方法和两视角共用，Q90/Q95 数值色标不变；精确颜色节点见 display_settings.json。')
        readme=readme.replace('--output /path/to/new/output','--palette coolwarm --output /path/to/new/output')
    if palette == 'cold_background':
        readme=readme.replace('小于等于阈值时热区完全透明，露出未改色的 RGB。阈值到 1.3 倍阈值之间只对透明度线性渐变；更强处 alpha=0.78，避免突然截断的硬边。',
            '小于等于阈值时统一使用冷蓝色 #24208d 覆盖。超过阈值后按 sqrt(clip((p-threshold)/(vmax-threshold),0,1)) 从冷蓝向暖色连续渐变，避免把整块热点涂成同一种黄。全图 alpha=0.52，不再将低 attention 区域透明显示。原始 RGB 单独保留。')
        readme=readme.replace('颜色仍沿用同一张上一版的 jet / gamma=0.5 / vmin/vmax，两方法和两视角共用。Q90/Q95 的数值色标相同。',
            '采用参考图式的冷背景＋暖热点：浅黄→橙→红只用于热点，蓝色作为低于阈值的背景。保留 gamma=0.5 / vmin/vmax 和原始条件概率，不重新归一化；暖色随原始数值单调变化。Q90/Q95 的阈值渐变区不同，数值归一化界限相同。所有规则同时用于两模型、两视角，精确设置见 display_settings.json。')
        readme=readme.replace('--output /path/to/new/output','--palette cold_background --output /path/to/new/output')
    (output/'README.md').write_text(readme)
    for path in output.glob('*.png'):
        with Image.open(path) as im: im.verify()
    validation=dict(passed=True,figures=len(settings),same_case_ids=True,unchanged_source_arrays=True,
                    unchanged_normalization_limits=True,palette=palette,
                    shared_thresholds=True,threshold_alpha_tests=True,
                    cold_background_tests=palette=='cold_background',
                    no_new_inference=True,no_new_training=True,no_new_rollout=True,gpu_used=False)
    (output/'validation_report.json').write_text(json.dumps(validation,indent=2)+'\n')
    with zipfile.ZipFile(output/'libero_attention_sparse.zip','x',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(output.rglob('*')):
            if path.is_file() and path.suffix!='.zip': archive.write(path,path.relative_to(output))
        for script in (Path(__file__),Path(__file__).with_name('redraw_libero_attention_reference_20260924.py')):
            archive.write(script,'scripts/'+script.name)
    print(json.dumps(validation,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--previous',type=Path,default=ROOT/'artifacts/reports/libero_attention_reference_style_20260924')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--palette',choices=('jet','coolwarm','cold_background'),default='jet')
    a=p.parse_args()
    main(a.previous,a.output,a.palette)
