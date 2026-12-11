import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.setup.build_robotwin_h_dev_curobo_20260917 import (
    ARCH_LIST, EXTENSIONS, RUNTIME, SOURCE, binary_arches, require_runtime,
)
from scripts.analysis.robotwin_parallel_eval_queue_20260917 import run
from scripts.setup import check_robotwin_h_dev_curobo_20260917 as preflight

REPO=Path(__file__).resolve().parents[1]


def test_private_runtime_has_sm80_sm90_and_unchanged_source():
    report=require_runtime()
    assert report['numerical_compiler_flags_unchanged'] and not report['shared_source_modified']
    assert (RUNTIME/'setup.py').read_bytes()==(SOURCE/'setup.py').read_bytes()
    assert os.readlink(RUNTIME/'src/curobo/content').startswith('/data/')
    for name in EXTENSIONS:
        path=RUNTIME/report['extensions'][name]['relative_path']
        arches=binary_arches(path)
        assert arches==dict(cubin=['80','90'],ptx=['90'])
    for path in (RUNTIME/'src/curobo').rglob('*'):
        if path.is_file() and path.suffix in ('.py','.cu','.cpp','.h'):
            original=SOURCE/'src/curobo'/path.relative_to(RUNTIME/'src/curobo')
            assert path.read_bytes()==original.read_bytes(), path


def test_preflight_and_child_import_private_cuda_extensions_without_gpu():
    env=os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(RUNTIME/'src'))
    code='''
import importlib,json
from pathlib import Path
import torch,curobo
root=Path(__import__('sys').argv[1]).resolve()
assert root in Path(curobo.__file__).resolve().parents
for name in ['lbfgs_step_cu','kinematics_fused_cu','line_search_cu','tensor_step_cu','geom_cu']:
    module=importlib.import_module('curobo.curobolib.'+name)
    assert root in Path(module.__file__).resolve().parents
print('private ABI imports passed without CUDA initialization')
assert not torch.cuda.is_initialized()
'''
    result=subprocess.run([sys.executable,'-c',code,str(RUNTIME)],env=env,capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr


def test_sm80_only_manifest_rejected(tmp_path):
    value=dict(status='complete',arch_list=ARCH_LIST,extensions={name:dict(cubin=['80'],ptx=[],relative_path=name+'.so') for name in EXTENSIONS})
    (tmp_path/'build_manifest.json').write_text(json.dumps(value))
    with pytest.raises(ValueError,match='sm80/sm90'): require_runtime(tmp_path)


def test_queue_preserves_private_import_path_and_surfaces_actual_error(tmp_path,monkeypatch,capsys):
    packet=tmp_path/'packet'; (packet/'code').mkdir(parents=True)
    output=tmp_path/'queue'; output.mkdir()
    seeds=tmp_path/'seeds.json'; seeds.write_text('{}')
    code='import os,sys; print(os.environ["PYTHONPATH"]); print("RuntimeError: CPU fixture kernel image mismatch"); sys.exit(1)'
    jobs=[dict(id='random__toy',argv=[sys.executable,'-c',code],result=str(tmp_path/'no_result'),seed_manifest=str(seeds),episodes=10)]
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0')
    with pytest.raises(RuntimeError,match='Technical error'): run(packet,jobs,output,['0'],1)
    log=(output/'random__toy.log').read_text()
    assert log.startswith(str(packet/'code/third_party/RoboTwin/envs/curobo/src')+':')
    assert 'CPU fixture kernel image mismatch' in capsys.readouterr().out
    ledger=json.loads((output/'ledger.json').read_text())
    assert ledger['jobs']['random__toy']['status']=='technical_error'
    assert ledger['jobs']['random__toy']['log']==str(output/'random__toy.log')
    assert not ledger['automatic_retries'] and not Path(jobs[0]['result']).exists()


def test_planner_probe_precedes_policy_queue_in_all_three_launchers():
    common=(REPO/'scripts/flux2/run_eval_robotwin_h_dev_common_8gpu_20260917.sh').read_text()
    assert common.index('check_robotwin_h_dev_curobo_20260917.py')<common.index('robotwin_parallel_eval_queue_20260917.py')
    assert 'export PYTHONPATH="$CUROBO/src:$PYTHONPATH"' in common
    for trial in ('e0','e1','i1'):
        wrapper=(REPO/f'scripts/flux2/run_eval_robotwin_h_{trial}_dev10_8gpu_20260917.sh').read_text()
        assert 'run_eval_robotwin_h_dev_common_8gpu_20260917.sh' in wrapper


def test_identity_layout_from_actual_pinned_cpp_function_on_cpu(tmp_path):


    source=(SOURCE/'src/curobo/curobolib/cpp/kinematics_fused_kernel.cu').read_text()
    start=source.index('__device__ __forceinline__ void normalize_quaternion(float4 &q)')
    normalize=source[start:source.index('\n    /**',start)]
    start=source.index('__device__ __forceinline__ void rot_to_quat(float *t, float4 &q)')
    rotate=source[start:source.index('\n    __device__ __forceinline__ void rot_mul',start)]
    cpp=tmp_path/'identity.cpp'; binary=tmp_path/'identity'
    cpp.write_text('''
#include <cmath>
#include <cstdio>
#define __device__
#define __forceinline__ inline
struct float4 { float x,y,z,w; };
float length(float4 q) { return std::sqrt(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w); }
float4 operator*(float s, float4 q) { return {s*q.x,s*q.y,s*q.z,s*q.w}; }
float rsqrtf(float v) { return 1.0f/std::sqrt(v); }
'''+normalize+rotate+'''
int main() {
    float identity[9]={1,0,0,0,1,0,0,0,1};
    float4 q={0,0,0,0};
    rot_to_quat(identity,q);
    std::printf("%.9g %.9g %.9g %.9g\\n",q.x,q.y,q.z,q.w);
}
''')
    subprocess.run(['c++','-std=c++11',str(cpp),'-o',str(binary)],check=True,capture_output=True)
    actual=[float(value) for value in subprocess.check_output([str(binary)],text=True).split()]
    assert actual==[0.,0.,0.,1.]
    import torch
    preflight.validate_identity_quaternion(torch.tensor([actual]),0)


@pytest.mark.parametrize('quat', [[0.,0.,0.,1.],[0.,0.,0.,-1.],[1e-7,0.,0.,1.]])
def test_identity_accepts_xyzw_and_equivalent_sign(quat):
    import torch
    result=preflight.validate_identity_quaternion(torch.tensor([quat]),0)
    assert len(result)==1 and len(result[0])==4
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('quat', [
    [1.,0.,0.,0.],  # the previous incorrect WXYZ expectation
    [0.,0.,0.,0.], [0.,0.,0.,2.], [0.01,0.,0.,1.],
    [0.,0.,float('nan'),1.], [0.,0.,0.,float('inf')],
])
def test_identity_still_rejects_wrong_rotation_or_invalid_result(quat):
    import torch
    with pytest.raises(ValueError,match='GPU3: low-level order=xyzw, expected=.*actual='):
        preflight.validate_identity_quaternion(torch.tensor([quat]),3)


def test_failed_probe_saves_stage_and_values_without_claiming_ready(tmp_path,monkeypatch,capsys):
    def fail_probe(root,report):
        import torch
        report['stage']='GPU0:identity_rotation'
        preflight.validate_identity_quaternion(torch.tensor([[1.,0.,0.,0.]]),0)
    monkeypatch.setattr(preflight,'_check',fail_probe)
    output=tmp_path/'curobo_preflight.json'
    with pytest.raises(ValueError,match='order=xyzw'):
        preflight.check(tmp_path,output)
    report=json.loads(output.read_text())
    assert not report['ready'] and report['stage']=='GPU0:identity_rotation'
    assert not report['policy_loaded'] and report['rollouts_started']==0
    assert 'actual=[[1.0, 0.0, 0.0, 0.0]]' in report['error']
    assert 'FAILED stage=GPU0:identity_rotation' in capsys.readouterr().out
    previous=output.read_bytes()
    with pytest.raises(FileExistsError): preflight.check(tmp_path,output)
    assert output.read_bytes()==previous


def test_successful_probe_persists_ready_report(tmp_path,monkeypatch):
    def pass_probe(root,report):
        report.update(ready=True,stage='complete')
    monkeypatch.setattr(preflight,'_check',pass_probe)
    output=tmp_path/'curobo_preflight.json'
    preflight.check(tmp_path,output)
    report=json.loads(output.read_text())
    assert report['ready'] and report['stage']=='complete'
    assert 'error' not in report and report['seconds']>=0
