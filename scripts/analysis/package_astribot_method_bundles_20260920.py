"""Two compressed four-task bundles; CPU-only, original files untouched."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import time

from package_astribot_eight_checkpoints_20260920 import inventory, REPO

BUCKET = 'stardust'
PREFIX = 'data/user/'
LABELS = {'imagewam': 'imagewam', 'geoeffect': 'effectwam'}


def log(**value):
    print(json.dumps(value, ensure_ascii=False), flush=True)


def client():
    import boto3
    from botocore.config import Config
    settings = dict(re.findall(r'^\s*([A-Za-z][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$',
                               Path('/root/.ks3utilconfig').read_text(), re.M))
    return boto3.client('s3', endpoint_url='https://' + settings['endpoint'],
        aws_access_key_id=settings['accessKeyID'], aws_secret_access_key=settings['accessKeySecret'],
        config=Config(signature_version='s3', s3={'addressing_style': 'virtual'},
                      connect_timeout=10, read_timeout=120, retries={'max_attempts': 3}, proxies={}))


def require_absent(remote, key):
    from botocore.exceptions import ClientError
    try:
        remote.head_object(Bucket=BUCKET, Key=key)
    except ClientError as exc:
        if exc.response['ResponseMetadata']['HTTPStatusCode'] == 404:
            return
        raise
    raise FileExistsError(f'Refusing to overwrite ks3://{BUCKET}/{key}')


def package(method, output, all_files, all_models):
    label = LABELS[method]
    name = f'astribot_{label}_4_final_ckpts_20260920'
    archive = output / (name + '.tar.gz')
    partial = archive.with_name(archive.name + '.partial')
    report_path = archive.with_name(archive.name + '.validation.json')
    if any(p.exists() for p in (archive, partial, report_path)):
        raise FileExistsError(f'Refusing existing package/partial/report: {archive}')
    models = [m for m in all_models if ('-geoeffect-' in m['run_name']) == (method == 'geoeffect')]
    assert len(models) == 4 and len({m['task'] for m in models}) == 4
    prefixes = tuple('runs/' + m['run_name'] + '/' for m in models)
    files = {key: value for key, value in all_files.items()
             if key.startswith(prefixes) or key.startswith('docs/')}
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), method=label,
        checkpoint_count=4, models=models, files=files, compression='gzip level 1',
        selection='Four fixed tasks, training seed42, run r2, final step030000 only',
        source_bytes=sum(v['bytes'] for v in files.values()),
        excludes=['intermediate weights', 'optimizer state', 'datasets', 'teachers',
                  'FLUX/VAE base weights', 'SDK/ROS', 'Python environment'],
        model_code='Each run/code/src is its own frozen training implementation',
        deployment_code='Use separate astribot_model_runtime_20260920.tar.gz',
        original_configs_and_weights_modified=False)
    readme = f'''# Astribot 四任务 {label} 最终 checkpoint

包含篮球入筐 basketball、叠毛巾 fold_towel、收纳笔 penholder、礼物装盒 pack_gift。
方法：{'ImageWAM baseline' if method == 'imagewam' else 'EffectWAM 完整 2D+3D（目录名 geoeffect）'}。
全部固定 training seed42、step030000、正式 run r2；不是中间权重或续训状态。

解压：`tar -xzf {archive.name}`。
每个 `runs/<task>-<method>-s30000-seed42-r2/` 包含原始最终 .pt、config.yaml、完成标记、
任务专属统计/preparation_summary、Qwen512 cache 和冻结 code/src。
请保留原目录结构，不能混用其他任务的统计/缓存或只更换 prompt。
保留压缩包并完整解包建议预留至少 75 GB 空间。

部署仍需另一个 `astribot_model_runtime_20260920.tar.gz` 代码包，以及 FLUX 基础权重、VAE、
模型 Python 环境、vla_server、机器人侧 astribot_eval 和现场 ROS1/SDK。
原 config 绝对路径未改写；模型代码包支持仅在内存里覆盖本地 FLUX/VAE 路径。
固定指令使用随包 Qwen512 cache，不需要在线 Qwen 权重。
这些是完整推理模型权重，不含已释放的 optimizer state，不能据此承诺严格断点续训。

离线动作准确率不是实体任务成功率。已有连续运行测试仍触发 0.5s 动作时效保护，
现场状态来源、初始姿态、坐标系、控制时序和急停尚需确认；打包不等于放行机器人运动。
本次无训练、推理、机器人连接或源文件修改。
来源与文件尺寸见 manifest.json。
'''
    blobs = {'README.md': readme.encode(), 'manifest.json': (json.dumps(manifest, indent=2, ensure_ascii=False) + '\n').encode()}
    expected = {name + '/' + key: value['bytes'] for key, value in files.items()}
    expected.update({name + '/' + key: len(value) for key, value in blobs.items()})
    started = time.monotonic()
    log(method=label, stage='compress_start', source_bytes=manifest['source_bytes'])
    with partial.open('xb') as raw:
        compressor = subprocess.Popen(['gzip', '-1', '-n', '-c'], stdin=subprocess.PIPE, stdout=raw)
        try:
            with tarfile.open(fileobj=compressor.stdin, mode='w|', format=tarfile.PAX_FORMAT,
                              bufsize=1024*1024, copybufsize=8*1024*1024) as tar:
                for key, value in blobs.items():
                    info = tarfile.TarInfo(name + '/' + key)
                    info.size, info.mode = len(value), 0o644
                    tar.addfile(info, io.BytesIO(value))
                for key, value in files.items():
                    src = Path(value['source'])
                    before = src.stat()
                    if (before.st_size, before.st_mtime_ns) != (value['bytes'], value['mtime_ns']):
                        raise RuntimeError(f'Source changed: {src}')
                    info = tar.gettarinfo(str(src), arcname=name + '/' + key)
                    info.uid = info.gid = 0
                    info.uname = info.gname = ''
                    info.mode = 0o644
                    with src.open('rb') as stream:
                        tar.addfile(info, stream)
                    after = src.stat()
                    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                        raise RuntimeError(f'Source changed while reading: {src}')
                    if key.endswith('/step_030000.pt'):
                        log(method=label, stage='checkpoint_compressed', file=key,
                            compressed_bytes=partial.stat().st_size,
                            seconds=round(time.monotonic() - started, 1))
        except BaseException:
            compressor.terminate()
            raise
        finally:
            compressor.stdin.close()
            status = compressor.wait()
        if status:
            raise RuntimeError(f'gzip failed: {status}')

    log(method=label, stage='validate_gzip_and_archive', compressed_bytes=partial.stat().st_size)
    actual, checkpoints = {}, 0
    with gzip.open(partial, 'rb') as stream:
        with tarfile.open(fileobj=stream, mode='r|', bufsize=1024*1024) as tar:
            for member in tar:
                if member.name in actual or not member.isfile():
                    raise ValueError('Duplicate or non-file archive member')
                actual[member.name] = member.size
                if member.name.endswith('/manifest.json'):
                    assert json.load(tar.extractfile(member)) == manifest
                if member.name.endswith('/checkpoints/weights/step_030000.pt'):
                    checkpoints += 1
                    assert tar.extractfile(member).read(4) == b'PK\x03\x04'

        while stream.read(8*1024*1024):
            pass
    assert actual == expected and checkpoints == 4
    partial.rename(archive)
    archive.chmod(0o644)
    report = dict(archive=str(archive), bytes=archive.stat().st_size, checkpoint_count=4,
        members=len(actual), gzip_integrity_verified=True, archive_names_sizes_types_verified=True,
        source_size_mtime_unchanged=True, full_payload_hash_performed=False,
        compression_and_validation_seconds=round(time.monotonic() - started, 1))
    with report_path.open('x') as stream:
        json.dump(report, stream, indent=2)
    report_path.chmod(0o644)
    log(method=label, stage='local_ready', **report)
    return archive, report


def upload(archive, report):
    from boto3.s3.transfer import TransferConfig
    remote = client()
    key = PREFIX + archive.name
    require_absent(remote, key)
    sent, last = 0, 0
    import threading
    lock = threading.Lock()
    started = time.monotonic()

    def progress(amount):
        nonlocal sent, last
        with lock:
            sent += amount
            if time.monotonic() - last >= 30:
                log(archive=archive.name, stage='upload', uploaded_bytes=sent, total_bytes=report['bytes'])
                last = time.monotonic()

    remote.upload_file(str(archive), BUCKET, key, Callback=progress,
        ExtraArgs={'ContentType': 'application/gzip'},
        Config=TransferConfig(multipart_threshold=64*1024**2, multipart_chunksize=64*1024**2,
                              max_concurrency=2, use_threads=True))
    meta = remote.head_object(Bucket=BUCKET, Key=key)
    size = archive.stat().st_size
    assert meta['ContentLength'] == size == report['bytes']
    positions = (0, size//2, size-65536)
    with archive.open('rb') as local:
        for pos in positions:
            response = remote.get_object(Bucket=BUCKET, Key=key, Range=f'bytes={pos}-{pos+65535}')
            try:
                received = response['Body'].read()
            finally:
                response['Body'].close()
            local.seek(pos)
            assert received == local.read(65536)
    result = dict(report, ks3_uri=f'ks3://{BUCKET}/{key}', cloud_size_verified=True,
                  sampled_range_offsets=list(positions), sampled_cloud_content_matches=True,
                  upload_seconds=round(time.monotonic()-started, 1),
                  last_modified=str(meta['LastModified']), training_started=False,
                  inference_started=False, robot_connected=False)
    with archive.with_name(archive.name + '.ks3.json').open('x') as stream:
        json.dump(result, stream, indent=2)
    log(stage='uploaded_and_verified', **result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=REPO / 'artifacts/downloads')
    parser.add_argument('--upload', action='store_true', help='Explicit authorization to upload both archives')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    files, models = inventory()
    if shutil.disk_usage(args.output_dir).free < sum(f['bytes'] for f in files.values()) + 5*1024**3:
        raise OSError('Not enough local space for two archives plus headroom')
    if args.upload:
        remote = client()
        for label in LABELS.values():
            require_absent(remote, PREFIX + f'astribot_{label}_4_final_ckpts_20260920.tar.gz')

    def worker(method):
        archive, report = package(method, args.output_dir, files, models)
        return upload(archive, report) if args.upload else report

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(worker, LABELS))
    log(stage='complete', packages=results)


if __name__ == '__main__':
    main()
