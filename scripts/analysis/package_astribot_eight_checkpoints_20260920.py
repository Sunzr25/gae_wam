"""Copy the eight completed real-robot policies into one uncompressed download tar."""
import argparse
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import shutil
import tarfile
import time

import yaml

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO.parent/'runs/astribot-four-single-30k-20260910-r1'
TASKS = ('basketball', 'fold_towel', 'penholder', 'pack_gift')
METHODS = ('imagewam', 'geoeffect')
NAME = 'astribot_8_final_ckpts_20260920'


def load(path):
    return json.loads(path.read_text())


def inventory():
    files, models = {}, []

    def add(path, relative):
        if not path.is_file() or path.is_symlink():
            raise ValueError(f'Expected a regular source file: {path}')
        if relative in files:
            raise ValueError(f'Duplicate archive path: {relative}')
        st = path.stat()
        files[relative] = dict(source=str(path), bytes=st.st_size, mtime_ns=st.st_mtime_ns)

    for task in TASKS:
        paired_stats = []
        for method in METHODS:
            run = RUNS/f'{task}-{method}-s30000-seed42-r2'
            ckpt = run/'checkpoints/weights/step_030000.pt'
            done = load(run/'completed_30000.json')
            config = yaml.safe_load((run/'config.yaml').read_text())
            effect = config['model'].get('geometric_effect', {})
            if (done['step'] != 30000 or Path(done['final_weights']).resolve() != ckpt.resolve()
                    or config['seed'] != 42 or config['max_steps'] != 30000
                    or config['model']['action_dit_config']['action_dim'] != 34
                    or bool(effect.get('enabled')) != (method == 'geoeffect')):
                raise ValueError(f'Wrong final checkpoint identity: {run}')
            paired_stats.append(load(run/'assets/dataset_stats.json'))
            prefix = f'runs/{run.name}'
            selected = ['config.yaml', 'completed_30000.json',
                        'assets/dataset_stats.json', 'assets/preparation_summary.json',
                        'checkpoints/weights/step_030000.pt']
            for relative in selected:
                add(run/relative, f'{prefix}/{relative}')
            for folder in ('code/src', 'assets/qwen512'):
                sources = sorted(p for p in (run/folder).rglob('*')
                                 if p.is_file() and '__pycache__' not in p.parts
                                 and p.suffix not in ('.pyc', '.pyo'))
                if not sources:
                    raise ValueError(f'Missing deployment resources: {run/folder}')
                for path in sources:
                    add(path, f'{prefix}/{path.relative_to(run)}')
            models.append(dict(task=task, method='EffectWAM' if method == 'geoeffect' else 'ImageWAM',
                run_name=run.name, training_seed=42, step=30000, source_run=str(run),
                checkpoint=f'{prefix}/checkpoints/weights/step_030000.pt',
                checkpoint_bytes=ckpt.stat().st_size, config=f'{prefix}/config.yaml',
                stats=f'{prefix}/assets/dataset_stats.json', qwen=f'{prefix}/assets/qwen512',
                action_dim=34, action_horizon=16, qwen_context=512))
        if paired_stats[0] != paired_stats[1]:
            raise ValueError(f'Normalization differs between methods: {task}')

    for name in ('astribot_real_experiments_summary_20260918.md',
                 'astribot_imagewam_deployment_20260911.md'):
        add(REPO/'docs/experiments'/name, f'docs/{name}')
    for relative in ('scripts/deployment/astribot_imagewam_policy.py',
                     'scripts/deployment/astribot_imagewam_server.py',
                     'scripts/flux2/run_astribot_imagewam_server.sh'):
        add(REPO/relative, f'deployment_reference/{relative}')
    return files, models


def package(output):
    files, models = inventory()
    total = sum(f['bytes'] for f in files.values())
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name+'.partial')
    report_path = output.with_name(output.name+'.validation.json')
    if any(p.exists() for p in (output, partial, report_path)):
        raise FileExistsError('Refusing to overwrite an existing package/partial/report')
    if shutil.disk_usage(output.parent).free < total + 2*1024**3:
        raise OSError('Insufficient space for archive and 2 GiB headroom')
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), checkpoint_count=8,
        checkpoint_selection='All four tasks, both methods, fixed final step030000, training seed42, run r2',
        models=models, files=files, source_bytes=total, compression='none',
        model_loading=False, training_started=False, robot_connected=False,
        excludes=['intermediate checkpoints', 'optimizer state', 'datasets', 'mask/teacher caches',
                  'FLUX base weights', 'VAE weights', 'full Qwen weights', 'Python environments', 'SDK/ROS'],
        limitation='Checkpoint/resource bundle, NOT a self-contained robot runtime. Original absolute paths preserved.')
    readme = '''# 八个 Astribot 真机模型最终权重

四任务：basketball（篮球入筐）、fold_towel（叠毛巾）、penholder（收纳笔）、pack_gift（礼物装盒）。
每个任务有 ImageWAM 和 EffectWAM 两个独立模型；目录里的 geoeffect 就是 EffectWAM。
全部是 seed42、r2 正式运行、固定 step030000，未混入早期篮球 pilot/r1 或中间权重。

## 目录

每个 `runs/<task>-<method>-s30000-seed42-r2/` 包含：
- `checkpoints/weights/step_030000.pt`：原始最终权重，未转换或修改。
- `config.yaml`、`completed_30000.json`：原始配置和训练完成记录。
- `assets/dataset_stats.json`、`assets/preparation_summary.json`：本任务归一化与输入约定。
- `assets/qwen512/`：原运行文本缓存。
- `code/src/`：该运行冻结的模型/处理器源码，不包含外部依赖环境。

## 下载与解包

这是不压缩 tar，使用 `tar -xf astribot_8_final_ckpts_20260920.tar`，不要加 `-z`。
保留压缩包并完整解包需要约 150 GB 可用空间。
允许只提取所需任务，例如：
`tar -xf astribot_8_final_ckpts_20260920.tar astribot_8_final_ckpts_20260920/runs/basketball-imagewam-s30000-seed42-r2`

## 部署边界

这不是可以直接在机器人上执行的完整环境包。原始配置的服务器绝对路径保留，
在真机主机使用前须适配本地路径。当前模型工厂仍需要 FLUX base 和 VAE 资源；
这些共享大权重、flux2 等依赖源码、Python 环境、SDK/ROS 不在本包中。
固定任务指令的 Qwen512 缓存已随包携带，现有 action-only 服务不加载在线文本编码器。
不要只换 prompt 而混用其他任务的 checkpoint 或统计。

`deployment_reference/` 保存当前模型服务适配参考（含夹爪限幅、躯干横向投影），
脚本原始绝对路径未改写；`docs/` 保留训练和部署说明。
这些后处理和离线测试不等于实体机器人安全验收；首次联调仍须现场核对
观测/动作坐标系、状态来源、初始位姿、时序和急停，不自动下发动作。

本次仅复制文件打包，没有模型推理、训练、机器人连接或源文件修改。
源路径、包内相对路径及文件尺寸见 `manifest.json`。
'''
    blobs = {'README.md': readme.encode(),
             'manifest.json': (json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode()}
    expected = {f'{NAME}/{n}': len(data) for n, data in blobs.items()}
    expected.update({f'{NAME}/{n}': f['bytes'] for n, f in files.items()})
    print(json.dumps({'stage':'start','source_GB':total/1e9,'output':str(output),'checkpoints':8}),flush=True)
    started=time.monotonic(); copied=0
    with partial.open('xb') as raw, tarfile.open(fileobj=raw,mode='w',format=tarfile.PAX_FORMAT,
                                                copybufsize=16*1024*1024) as archive:
        for name,data in blobs.items():
            info=tarfile.TarInfo(f'{NAME}/{name}');info.size=len(data);info.mode=0o644
            archive.addfile(info,io.BytesIO(data))
        for name,source in files.items():
            path=Path(source['source']);before=path.stat()
            if (before.st_size,before.st_mtime_ns)!=(source['bytes'],source['mtime_ns']):
                raise RuntimeError(f'Source changed before packaging: {path}')
            info=archive.gettarinfo(str(path),arcname=f'{NAME}/{name}')
            info.uid=info.gid=0;info.uname=info.gname='';info.mode=0o755 if name.endswith('.sh') else 0o644
            with path.open('rb') as stream:archive.addfile(info,stream)
            after=path.stat()
            if (after.st_size,after.st_mtime_ns)!=(before.st_size,before.st_mtime_ns):
                raise RuntimeError(f'Source changed during packaging: {path}')
            copied+=source['bytes']
            if name.endswith('/step_030000.pt'):
                print(json.dumps({'stage':'copied_checkpoint','file':name,'copied_GB':copied/1e9,
                    'seconds':round(time.monotonic()-started,1)}),flush=True)

    with tarfile.open(partial,'r:') as archive:
        members=archive.getmembers()
        actual={m.name:m.size for m in members}
        if len(actual)!=len(members) or actual!=expected or not all(m.isfile() for m in members):
            raise ValueError('Archive member/size/type validation failed')
        if len([m for m in members if m.name.endswith('/checkpoints/weights/step_030000.pt')])!=8:
            raise ValueError('Wrong checkpoint count')
        stored=json.load(archive.extractfile(f'{NAME}/manifest.json'))
        if stored!=manifest:raise ValueError('Embedded manifest mismatch')
    if output.exists():raise FileExistsError(output)
    partial.rename(output);output.chmod(0o644)
    report=dict(ready=True,archive=str(output),archive_bytes=output.stat().st_size,
        archive_GB=output.stat().st_size/1e9,checkpoint_count=8,members=len(expected),
        sizes_and_regular_file_types_verified=True,source_size_and_mtime_unchanged=True,
        payload_hash_verification=False,seconds=round(time.monotonic()-started,1),
        training_started=False,inference_started=False,robot_connected=False)
    with report_path.open('x') as stream:json.dump(report,stream,indent=2)
    report_path.chmod(0o644)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=REPO/f'artifacts/downloads/{NAME}.tar')
    args=parser.parse_args()
    package(args.output)
