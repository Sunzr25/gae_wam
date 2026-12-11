"""CPU/nvcc-only private cuRobo build for A800 (sm80) and H GPUs (sm90)."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parents[2]


SOURCE = Path('/data/user/mask3dimagewam/maskimagewam/third_party/RoboTwin/envs/curobo')
RUNTIME = REPO/'artifacts/runtime/robotwin-h-dev/curobo-sm80-sm90-r1'
EXTENSIONS = ('lbfgs_step_cu','kinematics_fused_cu','line_search_cu','tensor_step_cu','geom_cu')
ARCH_LIST = '8.0;9.0+PTX'


def binary_arches(path):
    tool='/usr/local/cuda/bin/cuobjdump'
    elf=subprocess.check_output([tool,'--list-elf',str(path)],text=True)
    ptx=subprocess.check_output([tool,'--list-ptx',str(path)],text=True)
    return dict(cubin=sorted(set(re.findall(r'\.sm_(\d+)\.cubin',elf))),
                ptx=sorted(set(re.findall(r'\.sm_(\d+)\.ptx',ptx))))


def require_runtime(runtime=RUNTIME):
    manifest=json.loads((runtime/'build_manifest.json').read_text())
    if manifest.get('status')!='complete' or manifest.get('arch_list')!=ARCH_LIST:
        raise ValueError('Incomplete or wrong cuRobo GPU-architecture bundle')
    if set(manifest['extensions'])!=set(EXTENSIONS):
        raise ValueError('Expected all five cuRobo CUDA extensions')
    for name,info in manifest['extensions'].items():
        if set(info['cubin'])!={'80','90'} or '90' not in info['ptx']:
            raise ValueError(f'Missing sm80/sm90 kernels or sm90 PTX: {name}')
        if not (runtime/info['relative_path']).is_file():
            raise FileNotFoundError(runtime/info['relative_path'])
    return manifest


def build(output):
    output=output.absolute(); output.mkdir(parents=True,exist_ok=False)
    commit=subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD'],text=True).strip()
    if commit!='d64c4b005459db10c5dd867d8b30a87d5bda9bdb':
        raise ValueError('Unexpected cuRobo source version')
    if subprocess.check_output(['git','-C',str(SOURCE),'status','--porcelain','--untracked-files=no'],text=True).strip():
        raise ValueError('cuRobo source is dirty; review before freezing the build')
    for name in ('setup.py','setup.cfg','pyproject.toml','README.md','LICENSE'):
        shutil.copyfile(SOURCE/name,output/name)
    shutil.copytree(SOURCE/'src/curobo',output/'src/curobo',
        ignore=shutil.ignore_patterns('*.so','*.pyc','__pycache__','content'))

    (output/'src/curobo/content').symlink_to(SOURCE/'src/curobo/content',target_is_directory=True)
    local=Path(tempfile.mkdtemp(prefix='robotwin-curobo-sm80-sm90-build-'))
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='',TORCH_CUDA_ARCH_LIST=ARCH_LIST,MAX_JOBS='2',
        SETUPTOOLS_SCM_PRETEND_VERSION='0.7.8',PYTHONDONTWRITEBYTECODE='1',
        OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    command=[sys.executable,'setup.py','build_ext','--inplace','--build-temp',str(local/'objects'),
             '--build-lib',str(local/'lib')]
    report=dict(status='building',source=str(SOURCE),commit=commit,arch_list=ARCH_LIST,
        command=command,local_build=str(local),cuda_visible_devices='',shared_source_modified=False,
        numerical_compiler_flags_unchanged=True,gpu_execution_tested=False,policy_evaluation_started=False)
    (output/'build_manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    with (output/'build.log').open('x') as log:
        subprocess.run(command,cwd=output,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    import torch
    report.update(torch_version=torch.__version__,torch_cuda=torch.version.cuda,
                  python_tag=sys.implementation.cache_tag,cxx11_abi=torch._C._GLIBCXX_USE_CXX11_ABI,
                  extensions={})
    for name in EXTENSIONS:
        paths=list((output/'src/curobo/curobolib').glob(name+'.*.so'))
        if len(paths)!=1: raise ValueError(f'Missing/duplicate extension: {name}')
        report['extensions'][name]=dict(relative_path=str(paths[0].relative_to(output)),**binary_arches(paths[0]))
    report['status']='complete'
    (output/'build_manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    require_runtime(output)
    for path in [output,*output.rglob('*')]:
        if not path.is_symlink(): path.chmod(0o755 if path.is_dir() else 0o644)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=RUNTIME)
    args=parser.parse_args()
    build(args.output)
