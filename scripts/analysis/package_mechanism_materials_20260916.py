"""Create a read-only-source, offline-browsable mechanism evidence ZIP."""
import argparse
import csv
import io
import json
from pathlib import Path, PurePosixPath
import posixpath
import zipfile
from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
PACK = 'effectwam_mechanism_materials_20260916'
SOURCES = [
    ('01_existing_eval_analysis', ROOT/'artifacts/mechanism_analysis/20260915_paper_r2'),
    ('02_view_probe', ROOT/'artifacts/mechanism_probe/20260915_r2'),
    ('03_external_effect_validation', ROOT/'artifacts/mechanism_effect_validation/20260916_r1'),
]
SKIP_DIRS = {'cache', 'runtime_cache', '__pycache__'}

README = '''# EffectWAM 机制分析材料（截至 2026-09-16）

解压后先打开同目录 `index.html`；所有浏览图片均在包内，不需服务器或 CDN。

## 三部分材料

1. `01_existing_eval_analysis/`：已有 LIBERO / LIBERO-Plus 结果的消融、七扰动轴、
   相机交互、逐任务异质性和 eval seed 敏感性分析。含 PDF/SVG/PNG、CSV/JSON、
   中英文说明。这是事后探索性分析，不是新的因果机制实验。
2. `02_view_probe/`：40 个任务、80 个锁定状态、四个正式模型、三种相机设置，
   共 960 次已完成的 action-only 查询。含原始观测、快照、动作数组、配置和完整统计。
   最终结果请读 `all_analysis/report.json`，不是 pilot。
3. `03_external_effect_validation/`：同一组状态的自由采样预测终点与 16 步动作回放。
   含 320 张预测图、320 条模型短回放、80 条示范短回放和 1 次确定性重复检验，
   以及目标 mask、世界坐标轨迹、分割校准、逐状态/逐任务数据、日志和预算记录。
   最终结果请读 `all_analysis/README_zh.md`、`all_analysis/report.json`。

## 最新判断：不要将旧的阶段性表述当作最终结论

相机扰动测试有有限的正向信号，但不能独立证明机制。
最新对象效应验证中，完整 EffectWAM 相对 Grounding-only 的四项平均误差略高，
所有任务级 95% bootstrap 置信区间包含 0；相对另外两种模型的差值区间也包含 0。
因此目前不能声称 agreement 已被证明使预测和执行的对象效应都更准确。

视觉指标共同有效 44/80 状态（24 个原始任务）；自由物体 GT3D 指标 76/80 状态
（38 个原始任务），后者不依赖 SAM。分割校准 400 对真实图像，中位 IoU 0.882，
60.25% 的样本达到 IoU >= 0.5。无效样本和反向结果均保留，未择优删除。
短期开环诊断不等于闭环成功率；接近某条示范不等于唯一正确行为。
固定 training seed 42，不能估计独立训练随机性的方差。

## 文件与来源

- `source_index.csv`：每个收录文件的原路径、包内路径和字节数。
- `package_manifest.json`：打包范围、文件数、排除项和验证信息。
- `reproduction/`：分析、录制、统计脚本及 CPU 测试；`queue_logs/` 保留本轮两个队列日志。
- 各部分内部的旧 README、pilot 报告和 blocker 文字原样保留，属于历史阶段记录。
  例如旧文档里的“待运行”或 Mask 任务还在运行，不代表当前状态。以本说明和各
  `all_analysis`、最终 ledger / validation 为准。
- JSON/YAML/日志里的服务器绝对路径保留用于追溯，并非承诺这些路径在下载电脑存在。
  `source_index.csv` 提供已打包文件的映射；未打包的历史来源仍按原索引查找。

## 使用与复现边界

本包可离线浏览图表、原图、数据和说明；不是自带依赖的训练/仿真运行环境。
脚本完整运行仍需原仓库、对应依赖、原始评测日志/数据以及未打包的 checkpoint。
只查看材料无需运行任何脚本。不要直接执行 GPU 启动脚本；重新推理或回放需要资源授权。
快照 `.pt` 是本项目保存的 simulator snapshot，不是模型权重，只应在可信项目环境读取。

本包不含大型模型 checkpoint、模型下载、整个训练数据集、运行缓存、临时锁。
本次仅打包已有材料，未新增训练、模型推理、仿真回放或统计试验，未修改历史产物。
'''

INDEX = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>EffectWAM 机制分析完整材料 · 2026-09-16</title>
<style>body{font:16px system-ui,sans-serif;max-width:1150px;margin:30px auto;padding:0 20px;line-height:1.7;color:#222}
img{width:100%;height:auto;border:1px solid #ddd}section{margin:35px 0}.note{background:#fff4d8;padding:15px}a{color:#006b9b}</style>
<h1>EffectWAM 机制分析材料</h1>
<p><a href="README_zh.md">总说明与最新判断</a> · <a href="source_index.csv">逐文件来源索引</a> · <a href="package_manifest.json">打包清单</a></p>
<div class="note">三阶段材料均已完成。最新对象效应验证没有显示完整方法的稳定增益；
所有正向、反向和无效记录均保留。早期文档的“待运行”是历史状态，不代表当前状态。
结果为固定训练 checkpoint 的探索性诊断，不是独立训练种子的因果认证。</div>
<section><h2>1. 已有评测的消融与扰动分析</h2>
<p><a href="01_existing_eval_analysis/index.html">完整图册</a> · <a href="01_existing_eval_analysis/report_zh.md">中文报告</a> ·
<a href="01_existing_eval_analysis/captions_en.md">英文图注</a></p>
<a href="01_existing_eval_analysis/figures/mechanism_viewpoint_main.pdf"><img src="01_existing_eval_analysis/figures/mechanism_viewpoint_main.png" alt="已有评测相机扰动分析"></a></section>
<section><h2>2. 固定状态下的相机扰动动作测试</h2>
<p>80 状态 / 40 原始任务 / 960 次 action-only 查询。图中较小的漂移不是独立的性能或机制证明。</p>
<p><a href="02_view_probe/all_analysis/report.json">最终统计</a> · <a href="02_view_probe/all_analysis/per_state_metrics.csv">逐状态数据</a> ·
<a href="02_view_probe/all_analysis/paired_action_probe.pdf">PDF</a> · <a href="02_view_probe/all_analysis/paired_action_probe.svg">SVG</a></p>
<img src="02_view_probe/all_analysis/paired_action_probe.png" alt="相机扰动动作测试"></section>
<section><h2>3. 独立对象效应验证（最新）</h2>
<p>共同视觉有效 44/80；自由物体 GT3D 有效 76/80。四项平均误差相对 Grounding-only 均略高，差值置信区间均包含 0。</p>
<p><a href="03_external_effect_validation/all_analysis/README_zh.md">中文报告</a> ·
<a href="03_external_effect_validation/all_analysis/report.json">完整统计</a> ·
<a href="03_external_effect_validation/all_analysis/per_task_contributions.csv">逐任务数据</a> ·
<a href="03_external_effect_validation/all_analysis/review/index.html">技术检查原图与目标轮廓预览</a></p>
<p><a href="03_external_effect_validation/all_analysis/external_effect_contrasts.pdf">PDF</a> ·
<a href="03_external_effect_validation/all_analysis/external_effect_contrasts.svg">SVG</a></p>
<img src="03_external_effect_validation/all_analysis/external_effect_contrasts.png" alt="独立对象效应验证"></section>
<p>原始观测、预测图、执行终点、掩码、动作和轨迹在对应目录中。没有打包模型权重。无需运行代码即可浏览本页面。</p>
</html>'''


class Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.links=[]
    def handle_starttag(self, tag, attrs):
        self.links.extend(v for k,v in attrs if k in ['href','src'] and v)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',required=True,type=Path)
    args=parser.parse_args(); output=args.output_dir.resolve()
    output.mkdir(parents=True,exist_ok=False)
    files=[]; excluded=[]
    for label,source in SOURCES:
        for path in sorted(source.rglob('*')):
            if not path.is_file(): continue
            relative=path.relative_to(source)
            if any(p in SKIP_DIRS for p in relative.parts) or path.suffix in ['.lock','.pyc','.tmp']:
                excluded.append(str(path)); continue
            if path.is_symlink(): raise ValueError(f'Unexpected symlink: {path}')
            files.append((path,str(PurePosixPath(label)/relative.as_posix())))
    for folder,pattern in [('scripts/analysis','*mechanism*.py'),('scripts/analysis','*mechanism*.sh'),('tests','test_mechanism*.py')]:
        for path in sorted((ROOT/folder).glob(pattern)):
            files.append((path,str(PurePosixPath('reproduction')/folder/path.name)))
    queue=ROOT/'artifacts/gpu_queue/logs'
    for name in ['20260916T074509999721Z__mechanism-effect-validation-pilot-20260916__bbba.log',
                 '20260916T075117487138Z__mechanism-effect-validation-remaining-20260916__060f.log']:
        files.append((queue/name,'queue_logs/'+name))
    if len({dest for _,dest in files}) != len(files): raise ValueError('Duplicate archive name')
    buf=io.StringIO(); writer=csv.DictWriter(buf,fieldnames=['archive_path','source_path','bytes'])
    writer.writeheader()
    for path,dest in files:writer.writerow(dict(archive_path=dest,source_path=str(path),bytes=path.stat().st_size))
    generated={'README_zh.md':README,'index.html':INDEX,'source_index.csv':buf.getvalue()}
    names={dest for _,dest in files}|set(generated)|{'package_manifest.json'}
    bad=[]; checked=0
    htmls=[(dest,path.read_text()) for path,dest in files if path.suffix=='.html']+[('index.html',INDEX)]
    for name,content in htmls:
        parser=Links();parser.feed(content)
        for link in parser.links:
            url=urlsplit(link)
            if url.scheme or url.netloc or not url.path:continue
            target=posixpath.normpath(posixpath.join(posixpath.dirname(name),unquote(url.path)))
            checked+=1
            if target not in names:bad.append(dict(page=name,link=link,target=target))
    if bad:raise ValueError(f'Unresolved offline HTML links: {bad}')
    manifest=dict(package=PACK,source_roots=[dict(section=l,path=str(p)) for l,p in SOURCES],
        source_files=len(files),source_bytes=sum(p.stat().st_size for p,_ in files),
        excluded=excluded,exclusion_rule='Runtime caches, bytecode, temporary files and locks only. No metric/outcome-based exclusions.',
        generated_files=list(generated)+['package_manifest.json'],offline_html_links_checked=checked,
        offline_html_missing_links=bad,checkpoints_included=False,new_experiments=0,
        limitations='Original scripts retain server paths and require original project dependencies/resources for execution; offline browsing is self-contained.')
    generated['package_manifest.json']=json.dumps(manifest,indent=2,ensure_ascii=False)+'\n'
    archive=output/(PACK+'.zip')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for i,(path,dest) in enumerate(files,1):
            z.write(path,PACK+'/'+dest)
            if i%1000==0:print(f'Packed {i}/{len(files)}',flush=True)
        for dest,content in generated.items():z.writestr(PACK+'/'+dest,content.encode('utf-8'))
    with zipfile.ZipFile(archive) as z:
        broken=z.testzip()
        if broken:raise ValueError(f'ZIP integrity check failed: {broken}')
        entries=len(z.infolist())
    archive.chmod(0o644)
    result=dict(archive=str(archive),bytes=archive.stat().st_size,MiB=round(archive.stat().st_size/1024**2,2),
        entries=entries,crc_integrity='PASS',offline_html_links_checked=checked,offline_html_missing_links=0,
        source_files_modified=False,training_inference_replay_started=False)
    (output/'package_validation.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(result,indent=2,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
