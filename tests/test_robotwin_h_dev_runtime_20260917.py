"""CPU-only launcher regression."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

REPO=Path(__file__).resolve().parents[1]
RUNTIME_SH=REPO/'scripts/flux2/robotwin_h_dev_runtime_20260917.sh'


def fixture_runtime(root, version):
    (root/'lib').mkdir(parents=True)
    files={}
    for name in ('libGLX_nvidia.so.0','libEGL_nvidia.so.0','libvulkan.so.1'):
        contents=f'CPU test fixture, not an ELF library: {version}/{name}'.encode()
        (root/'lib'/name).write_bytes(contents)
        files[f'lib/{name}']=dict(sha256=hashlib.sha256(contents).hexdigest())
    for name in ('nvidia_icd.json','10_nvidia.json'):
        (root/name).write_text(json.dumps({'ICD':{'library_path':'/old/unavailable/path'}}))
    (root/'manifest.json').write_text(json.dumps(dict(format='geobind_nvidia_vulkan_userspace_runtime_v1',
        driver_version=version,files=files)))


def environment(tmp_path, version):
    repo=tmp_path/'repo'; (repo/'scripts/setup').mkdir(parents=True)
    (repo/'scripts/setup/prepare_nvidia_vulkan_runtime.py').symlink_to(REPO/'scripts/setup/prepare_nvidia_vulkan_runtime.py')
    cache=tmp_path/'cache'; cache.mkdir()
    binary=tmp_path/'bin'; binary.mkdir()
    smi=binary/'nvidia-smi'; smi.write_text('#!/bin/sh\nprintf "%s\\n" "'+version+'"\n'); smi.chmod(0o755)
    python=binary/'cpu-test-python'
    python.write_text('#!/bin/bash\nif [[ "$1" == -c && "$2" == "import torch; assert torch.cuda.device_count()==8"* ]]; then exit 0; fi\nexec '+sys.executable+' "$@"\n')
    python.chmod(0o755)
    ffmpeg=binary/'ffmpeg'; ffmpeg.write_text('#!/bin/sh\nexit 0\n'); ffmpeg.chmod(0o755)
    env=os.environ.copy()
    env.update(REPO=str(repo),CACHE=str(cache),PYTHON=str(python),PATH=str(binary)+':'+env['PATH'],
               CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
    return repo,cache,env


@pytest.mark.parametrize('version', ['550.90.07','565.57.01'])
def test_exact_driver_selection_and_private_icd(tmp_path,version):
    repo,cache,env=environment(tmp_path,version)
    old=repo/'artifacts/launch_bundles/robotwin_imagewam_full50_eval_20260910_r2_official/runtime/550.90.07'
    new=repo/'artifacts/runtime/robotwin-h-dev/565.57.01'
    fixture_runtime(old,'550.90.07'); fixture_runtime(new,'565.57.01')
    source=new if version=='565.57.01' else old
    original=(source/'nvidia_icd.json').read_text()
    result=subprocess.run(['bash','-eu','-c','source "$1"','test',str(RUNTIME_SH)],env=env,text=True,capture_output=True)
    assert result.returncode==0, result.stdout+result.stderr
    receipt=json.loads((cache/'runtime_validation.json').read_text())
    assert receipt['driver_version']==version and receipt['ready']
    assert json.loads((cache/'nvidia_icd.json').read_text())['ICD']['library_path']==str(source/'lib/libGLX_nvidia.so.0')
    assert (source/'nvidia_icd.json').read_text()==original


def test_unknown_driver_does_not_fall_back_to_550(tmp_path):
    repo,cache,env=environment(tmp_path,'999.00.01')
    old=repo/'artifacts/launch_bundles/robotwin_imagewam_full50_eval_20260910_r2_official/runtime/550.90.07'
    fixture_runtime(old,'550.90.07')
    result=subprocess.run(['bash','-eu','-c','source "$1"','test',str(RUNTIME_SH)],env=env,text=True,capture_output=True)
    assert result.returncode!=0 and 'No prepared Vulkan runtime for driver 999.00.01' in result.stderr
    assert not (cache/'nvidia_icd.json').exists()


def test_mislabelled_runtime_rejected(tmp_path):
    repo,cache,env=environment(tmp_path,'565.57.01')
    source=repo/'artifacts/runtime/robotwin-h-dev/565.57.01'
    fixture_runtime(source,'550.90.07')
    result=subprocess.run(['bash','-eu','-c','source "$1"','test',str(RUNTIME_SH)],env=env,text=True,capture_output=True)
    assert result.returncode!=0 and "active='565.57.01'" in result.stderr
    assert not (cache/'nvidia_icd.json').exists()
