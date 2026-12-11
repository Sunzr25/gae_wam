"""Local-only gzip packaging and exactly eight downloadable volumes."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

import yaml

REPO = Path(__file__).resolve().parents[2]
RUN = REPO.parent/'runs/astribot-four-single-30k-20260910-r1/basketball-imagewam-s30000-seed42-r2'
OUTPUT = REPO/'artifacts/downloads/astribot_basketball_imagewam_30k_8parts_20260920'
ARCHIVE = 'basketball_imagewam_30k.tar.gz'


def main():
    started = time.monotonic()
    ckpt = RUN/'checkpoints/weights/step_030000.pt'
    completed = json.loads((RUN/'completed_30000.json').read_text())
    config = yaml.safe_load((RUN/'config.yaml').read_text())
    assert completed['step'] == 30000 and Path(completed['final_weights']).resolve() == ckpt.resolve()
    assert config['seed'] == 42 and not config['model'].get('geometric_effect', {}).get('enabled', False)
    source_stat = ckpt.stat()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    OUTPUT.chmod(0o755)
    print('Compressing one final basketball ImageWAM checkpoint and matching resources; no KS3 upload.', flush=True)
    selected = ['config.yaml', 'completed_30000.json',
                'checkpoints/weights/step_030000.pt', 'assets/dataset_stats.json',
                'assets/preparation_summary.json', 'assets/qwen512', 'code/src']
    subprocess.run(['tar', '--exclude=__pycache__', '--exclude=*.pyc', '--exclude=*.pyo',
                    '-I', 'gzip -1', '-cf', str(OUTPUT/ARCHIVE), '-C', str(RUN.parent),
                    *[f'{RUN.name}/{name}' for name in selected]], check=True)
    current = ckpt.stat()
    assert (current.st_size, current.st_mtime_ns) == (source_stat.st_size, source_stat.st_mtime_ns)
    archive = OUTPUT/ARCHIVE
    size = archive.stat().st_size
    print(f'Compressed archive ready: {size} bytes; splitting into 8 volumes.', flush=True)
    manifest = dict(filename=ARCHIVE, size=size, task='basketball', method='ImageWAM',
                    training_seed=42, checkpoint_step=30000, source_run=str(RUN), parts=[])
    whole = hashlib.sha256()
    with archive.open('rb') as stream:
        for i in range(8):
            target_size = size//8 + (i < size%8)
            name = f'{ARCHIVE}.part{i:02d}'
            part_hash = hashlib.sha256()
            remaining = target_size
            with (OUTPUT/name).open('xb') as out:
                while remaining:
                    block = stream.read(min(8*1024**2, remaining))
                    if not block:
                        raise ValueError('Unexpected end of archive')
                    out.write(block); whole.update(block); part_hash.update(block)
                    remaining -= len(block)
            manifest['parts'].append(dict(name=name, size=target_size, sha256=part_hash.hexdigest()))
            print(f'Part {i+1}/8 ready: {name} ({target_size} bytes)', flush=True)
        assert not stream.read(1)
    manifest['sha256'] = whole.hexdigest()
    sums = ''.join(f"{p['sha256']}  {p['name']}\n" for p in manifest['parts'])
    (OUTPUT/'SHA256SUMS').write_text(sums)

    subprocess.run(['sha256sum', '-c', 'SHA256SUMS'], cwd=OUTPUT, check=True)
    subprocess.run(['bash', '-o', 'pipefail', '-c',
                    'cat basketball_imagewam_30k.tar.gz.part0{0..7} | gzip -t'], cwd=OUTPUT, check=True)
    (OUTPUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    restore = '''#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
sha256sum -c SHA256SUMS
if [[ -e basketball-imagewam-s30000-seed42-r2 ]]; then
  echo 'Output directory already exists; extract into a fresh directory instead.' >&2
  exit 2
fi
cat basketball_imagewam_30k.tar.gz.part0{0..7} | tar --keep-old-files -xz
echo 'Ready: basketball-imagewam-s30000-seed42-r2/checkpoints/weights/step_030000.pt'
'''
    (OUTPUT/'restore.sh').write_text(restore)
    (OUTPUT/'restore.sh').chmod(0o755)
    (OUTPUT/'README.md').write_text(f'''# 篮球 ImageWAM：最终 30k 的八个压缩分卷

只包含一个模型：basketball-imagewam-s30000-seed42-r2，最终 step030000。
压缩前 checkpoint：{source_stat.st_size:,} 字节。
压缩包：{size:,} 字节，分成恰好 8 份，每份约 {size/8/1e9:.3f} GB。

将全部 `.part00` 到 `.part07`、`SHA256SUMS`、`restore.sh` 下载到同一个目录。
运行 `bash restore.sh` 即可先校验各分卷，再直接流式合并解压。
这些是同一个 gzip 压缩包的分卷，不能单独解压，缺一不可。
如果某一份校验失败，只需重新下载该份，不必重下其他七份。
保留分卷并解压建议预留 20 GB 可用空间。

结果目录：`{RUN.name}/`；checkpoint 在 `checkpoints/weights/step_030000.pt`。
同时携带原始 config.yaml、完成标记、任务归一化统计、Qwen512 cache 和冻结 code/src。
不包含中间权重、数据集、teacher、FLUX/VAE 基础权重、SDK 或 Python 运行环境。
原始绝对路径未改写：下载本包不等于完成现场部署/安全验收。

本次只在本地打包，没有上传 KS3，没有修改源文件、训练或推理。
''')
    report = dict(ready=True, output=str(OUTPUT), checkpoint_count=1, parts=8,
                  compressed_bytes=size, part_sizes=[p['size'] for p in manifest['parts']],
                  sha256_all_parts_verified=True, concatenated_gzip_integrity_passed=True,
                  source_checkpoint_size_mtime_unchanged=True, ks3_upload=False,
                  elapsed_seconds=round(time.monotonic()-started, 1))
    (OUTPUT/'validation_report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
