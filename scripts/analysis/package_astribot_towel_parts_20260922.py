"""Local download volumes for the two new towel finals; no compression/upload/GPU."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
import zipfile

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO.parent / 'runs/astribot-towel-fluxinit-30k-20260921'
OUTPUT = REPO / 'artifacts/downloads/astribot_towel_fluxinit_30k_parts_20260922'
PART_BYTES = 900 * 1024**2

RESTORE = '''#!/usr/bin/env bash
set -euo pipefail
umask 022
cd "$(dirname "${BASH_SOURCE[0]}")"
final=checkpoints/weights/step_030000.pt
partial=checkpoints/weights/step_030000.pt.partial
if [[ -e "$final" || -e "$partial" ]]; then
  echo 'Refusing overwrite: checkpoint or partial output already exists.' >&2
  exit 2
fi
# Missing/truncated/corrupted downloads stop here, before restoring any weight.
sha256sum -c SHA256SUMS
mkdir -p checkpoints/weights
cat -- step_030000.pt.part{00..09} > "$partial"
actual="$(sha256sum "$partial")"
expected="$(awk '{print $1}' CHECKPOINT_SHA256)"
if [[ "${actual%% *}" != "$expected" ]]; then
  echo 'Restored checkpoint checksum mismatch; incomplete output kept as .partial.' >&2
  exit 3
fi
mv -- "$partial" "$final"
echo "Ready: $PWD/$final"
echo 'Use matching config.yaml and assets/dataset_stats.json. Download parts were retained.'
'''


def metadata_zip(out):
    with zipfile.ZipFile(out/'restore_files.zip', 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for rel in ('restore.sh','SHA256SUMS','CHECKPOINT_SHA256','config.yaml',
                    'completed_30000.json','manifest.json','assets/dataset_stats.json'):
            archive.write(out/rel, arcname=rel)
    with zipfile.ZipFile(out/'restore_files.zip') as archive:
        assert archive.testzip() is None


def main():
    started = time.monotonic()
    sources = [(label, RUNS / f'fold_towel-{method}-s30000-seed42-r1')
               for label, method in (('imagewam', 'imagewam'), ('effectwam', 'geoeffect'))]
    required = sum((r/'checkpoints/weights/step_030000.pt').stat().st_size for _, r in sources)
    if shutil.disk_usage(OUTPUT.parent).free < required + 1024**3:
        raise RuntimeError('Insufficient space for the two download copies')
    OUTPUT.mkdir(exist_ok=False)
    reports = []
    for label, run in sources:
        src = run/'checkpoints/weights/step_030000.pt'
        completion = json.loads((run/'completed_30000.json').read_text())
        assert completion['step'] == 30000 and Path(completion['final_weights']).samefile(src)
        before = src.stat()
        out = OUTPUT/label
        out.mkdir(); (out/'assets').mkdir()
        parts = []
        whole = hashlib.sha256()
        with src.open('rb') as reader:
            for index in range((before.st_size + PART_BYTES - 1)//PART_BYTES):
                name = f'step_030000.pt.part{index:02d}'
                remaining = min(PART_BYTES, before.st_size - index*PART_BYTES)
                size = remaining; digest = hashlib.sha256()
                with (out/name).open('xb') as writer:
                    while remaining:
                        block = reader.read(min(8*1024**2, remaining))
                        if not block: raise ValueError('Unexpected checkpoint EOF')
                        writer.write(block); digest.update(block); whole.update(block)
                        remaining -= len(block)
                parts.append(dict(name=name, bytes=size, sha256=digest.hexdigest()))
                print(f'{label}: {name} ready ({size:,} bytes)', flush=True)
            assert not reader.read(1)
        after = src.stat()
        assert (before.st_size,before.st_mtime_ns) == (after.st_size,after.st_mtime_ns)
        assert len(parts) == 10
        sums = [f"{p['sha256']}  {p['name']}\n" for p in parts]
        for rel in ('config.yaml','assets/dataset_stats.json','completed_30000.json'):
            shutil.copy2(run/rel, out/rel)
            sums.append(f"{hashlib.sha256((out/rel).read_bytes()).hexdigest()}  {rel}\n")
        (out/'SHA256SUMS').write_text(''.join(sums))
        (out/'CHECKPOINT_SHA256').write_text(f'{whole.hexdigest()}  step_030000.pt\n')
        (out/'restore.sh').write_text(RESTORE); (out/'restore.sh').chmod(0o755)
        subprocess.run(['bash','-n',str(out/'restore.sh')], check=True)


        subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=out,check=True)
        report = dict(method=label,source_checkpoint=str(src),source_run=str(run),
                      checkpoint_bytes=before.st_size,checkpoint_sha256=whole.hexdigest(),
                      parts=parts,all_parts_verified=True,source_unchanged=True,
                      checkpoint_step=30000,training_seed=42)
        (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
        metadata_zip(out)
        reports.append(report)
    (OUTPUT/'README.md').write_text('''# 新叠毛巾 30k 权重：小于 1 GB 的下载分片

gae_wam/ 与 effectwam/ 分开下载、分开放置；每个模型 10 份。
前 9 份每份 900 MiB（943.7 MB），最后一份约 542 MB。
这是原始 checkpoint 的二进制切片，不是压缩包，不能单独解压。

每个模型只需下载：全部 part00–part09，以及 restore_files.zip（配套小文件）。
在同一目录解压 restore_files.zip，即获得 restore.sh、SHA256SUMS、
CHECKPOINT_SHA256、config.yaml、completed_30000.json、manifest.json、
assets/dataset_stats.json，自动保持 assets/ 子目录结构。

在各自模型目录运行：unzip restore_files.zip，然后 bash restore.sh。
脚本先校验各分片，按固定顺序合并，再校验完整权重；拒绝覆盖已有权重。
校验失败只重下失败分片，不用重下所有文件。
恢复后权重位置：checkpoints/weights/step_030000.pt。
两个模型文件同名，不要混放；各自配套 config.yaml 与 assets/dataset_stats.json。
保留分片并合并，每个模型建议预留至少 20 GB，两个模型共 40 GB。

本轮没有压缩、上传 KS3、修改原始文件或启动模型；新增本地副本约 18.1 GB。
仅含权重和配套小文件，不含基础模型、代码运行环境、SDK 或部署安全认证。
''')
    (OUTPUT/'validation_report.json').write_text(json.dumps(dict(
        checkpoint_count=2,parts_per_checkpoint=10,maximum_part_bytes=PART_BYTES,
        actual_parts_readback_verified=True,source_checkpoints_unchanged=True,
        gpu_used=False,ks3_upload=False,elapsed_seconds=round(time.monotonic()-started,1)),indent=2)+'\n')
    print(json.dumps({'ready':True,'output':str(OUTPUT),'seconds':round(time.monotonic()-started,1)},indent=2),flush=True)


if __name__ == '__main__':
    main()
