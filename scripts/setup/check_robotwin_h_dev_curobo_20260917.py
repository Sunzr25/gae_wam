"""Allocated-job startup test BEFORE policy loading; no task or rollout."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import time

from scripts.setup.build_robotwin_h_dev_curobo_20260917 import RUNTIME, EXTENSIONS, require_runtime


def validate_identity_quaternion(result, index):
    """Validate the pinned low-level CUDA entry point, NOT the public Pose API."""
    import torch
    actual=result.detach().cpu()
    expected=actual.new_tensor([[0.,0.,0.,1.]])
    if (actual.shape!=(1,4) or not torch.isfinite(actual).all()
            or not torch.allclose(actual.abs(),expected,atol=1e-6,rtol=1e-5)):
        raise ValueError(f'cuRobo identity rotation test failed on GPU{index}: '
                         f'low-level order=xyzw, expected=+/-{expected.tolist()}, '
                         f'actual={actual.tolist()}')
    return actual.tolist()


def _check(robotwin_root, report):
    report['stage']='runtime_imports'
    manifest=require_runtime()
    import torch
    import curobo
    expected=RUNTIME.resolve()
    if expected not in Path(curobo.__file__).resolve().parents:
        raise ValueError(f'Imported stale cuRobo instead of private multi-arch bundle: {curobo.__file__}')
    if torch.__version__!=manifest['torch_version'] or sys.implementation.cache_tag!=manifest['python_tag']:
        raise ValueError('cuRobo build and job PyTorch/Python versions differ')
    if torch.cuda.device_count()!=8:
        raise ValueError('Run this startup check in the assigned eight-GPU job')
    extension_paths={}
    for name in EXTENSIONS:
        module=importlib.import_module('curobo.curobolib.'+name)
        path=Path(module.__file__).resolve()
        if expected not in path.parents: raise ValueError(f'Stale extension import: {path}')
        extension_paths[name]=str(path)
    from curobo.curobolib.kinematics import rotation_matrix_to_quaternion
    from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel, CudaRobotModelConfig
    from curobo.types.base import TensorDeviceType
    from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig
    devices=report['devices']=[]
    report['extensions']=extension_paths
    for index in range(8):
        report['stage']=f'GPU{index}:identity_rotation'
        torch.cuda.set_device(index)
        device=torch.device(f'cuda:{index}')
        capability=torch.cuda.get_device_capability(index)
        if capability not in ((8,0),(9,0)):
            raise ValueError(f'Unverified CUDA architecture on GPU{index}: {capability}')
        matrix=torch.eye(3,device=device,dtype=torch.float32).unsqueeze(0)
        quat=torch.empty((1,4),device=device,dtype=torch.float32)
        result=rotation_matrix_to_quaternion(matrix,quat)
        torch.cuda.synchronize(device)
        actual=validate_identity_quaternion(result,index)
        devices.append(dict(index=index,name=torch.cuda.get_device_name(index),capability=list(capability),
                            quaternion=actual,quaternion_order='xyzw'))
        print(f'[cuRobo-preflight] GPU{index} identity passed (xyzw): {actual}',flush=True)
    torch.cuda.set_device(0)
    arm_results=report['arms']=[]
    for side in ('left','right'):
        report['stage']=f'{side}:forward_kinematics'
        print(f'[cuRobo-preflight] checking {side} FK and planner warmup',flush=True)
        config_path=robotwin_root/'assets/embodiments/aloha-agilex'/f'curobo_{side}.yml'
        config=CudaRobotModelConfig.from_robot_yaml_file(str(config_path),tensor_args=TensorDeviceType(device=torch.device('cuda:0')))
        model=CudaRobotModel(config)
        state=model.get_state(torch.zeros((1,model.get_dof()),device='cuda:0',dtype=torch.float32))
        torch.cuda.synchronize()
        if not torch.isfinite(state.ee_position).all() or not torch.isfinite(state.ee_quaternion).all():
            raise ValueError(f'Nonfinite {side} FK')
        arm_results.append(dict(side=side,ee_position=state.ee_position.cpu().tolist(),
                                ee_quaternion=state.ee_quaternion.cpu().tolist(),quaternion_order='wxyz'))


        world={'cuboid':{'preflight_box':{'dims':[0.7,2.,0.04],'pose':[0.,0.,-10.,1.,0.,0.,0.]}}}
        report['stage']=f'{side}:planner_warmup'
        planner=MotionGen(MotionGenConfig.load_from_robot_config(str(config_path),world,
            interpolation_dt=1/250,num_trajopt_seeds=1))
        planner.warmup()
        torch.cuda.synchronize()
        arm_results[-1]['planner_warmup_passed']=True
        print(f'[cuRobo-preflight] {side} FK and planner warmup passed',flush=True)
        del planner,model,state
        torch.cuda.empty_cache()
    report.update(ready=True,stage='complete')


def check(robotwin_root, output):
    started=time.monotonic()
    if output.exists(): raise FileExistsError(output)
    report=dict(ready=False,stage='starting',policy_loaded=False,rollouts_started=0,
                simulator_scene_created=False)
    try:
        _check(robotwin_root,report)
    except Exception as error:
        report['error']=f'{type(error).__name__}: {error}'
        print(f'[cuRobo-preflight] FAILED stage={report["stage"]}: {error}; report={output}',flush=True)
        raise
    finally:
        report['seconds']=time.monotonic()-started
        with output.open('x') as handle:
            handle.write(json.dumps(report,indent=2)+'\n')
    print(f'[cuRobo-preflight] all 8 GPUs + both arm FK/planner warmups passed: {output}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robotwin-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    check(args.robotwin_root,args.output)
