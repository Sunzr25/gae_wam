"""Fresh CPU deployment audit using saved predictions; never create live SDK."""
import argparse
import importlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO.parent
sys.path.insert(0, str(ROOT/'astribot_eval'))
from scripts.deployment.astribot_imagewam_policy import (
    clamp_gripper_commands, project_torso_lateral, TORSO_PLANE_NORMAL, TORSO_PLANE_OFFSET,
)
from script.imagewam_contract import sdk_commands, postprocess_interpolated_command
from tools.realtime_traj_generate import RTG


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    tests = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
        'tests/test_astribot_deployment.py', 'tests/test_astribot_open_loop_20260918.py',
        'tests/test_astribot_basketball.py', 'tests/test_astribot_final_constraints_20260918.py'],
        cwd=REPO, env=env, capture_output=True, text=True)
    (out/'tests.txt').write_text(tests.stdout+tests.stderr)
    preflights, robot_preflights, results = [], [], []
    runs = ROOT/'runs/astribot-four-single-30k-20260910-r1'
    source = REPO/'artifacts/astribot_open_loop/20260918_r2/full'
    for profile in ('basketball','fold_towel','penholder','pack_gift'):
        check = subprocess.run(['bash', str(ROOT/'astribot_eval/run_imagewam.sh'), 'preflight', profile],
                               env=env, capture_output=True, text=True)
        robot_preflights.append(dict(profile=profile,returncode=check.returncode,
                                     stdout=check.stdout,stderr=check.stderr))
        config = importlib.import_module('config.imagewam_'+profile).Args()
        for method in ('imagewam','geoeffect'):
            run = runs/f'{profile}-{method}-s30000-seed42-r2'
            command = ['bash', str(REPO/'scripts/flux2/run_astribot_imagewam_server.sh'),
                       'preflight', '--profile', profile, '--run-dir', str(run)]

            if os.geteuid() == 0:
                command = ['runuser','-u','nobody','--','env','CUDA_VISIBLE_DEVICES=',
                           'PYTHONDONTWRITEBYTECODE=1']+command
            check = subprocess.run(command, cwd=REPO, env=env, capture_output=True,text=True)
            preflights.append(dict(profile=profile,method=method,unprivileged=os.geteuid()==0,
                command=command,returncode=check.returncode,stdout=check.stdout,stderr=check.stderr))
            save(out/f'preflight_{profile}_{method}.json',preflights[-1])
            for path in sorted((source/f'{profile}_{method}').glob('*.npz')):
                with np.load(path,allow_pickle=False) as data:
                    raw = data['absolute_prediction']


                    frames = list(range(0,min(len(raw),64),8))

                    sequences = [frames, [len(raw)//2], [max(0,len(raw)-16)]]
                    report = dict(profile=profile,method=method,source=str(path),chunks=0,
                        samples=0,raw_gripper_violations=0,final_contract_failures=0,
                        raw_gripper_min=100.,raw_gripper_max=0.,max_final_torso_residual_m=0.,
                        head_limit_violations=0,other_31_dimensions_unchanged=True,failures=[])
                    for frames in sequences:
                        rtg = RTG(config)
                        base = time.perf_counter()
                        clock = SimpleNamespace(buf=bytearray(np.array([base],np.float64).tobytes()))
                        start = project_torso_lateral(clamp_gripper_commands(data['demonstrated_command'][frames[0]]))
                        for index, frame in enumerate(frames):
                            now = base+index*(8/30.)
                            clock.buf[:] = np.array([now],np.float64).tobytes()
                            actions = project_torso_lateral(clamp_gripper_commands(raw[frame]))
                            rtg.traj_generator(start.tolist(),clock,index==0,actions.tolist(),now-.25,config.speed_rate)
                            controller = pickle.loads(pickle.dumps(rtg))
                            report['chunks'] += 1
                            for dt in np.arange(0.,.201,.01):
                                report['samples'] += 1
                                value = np.asarray(controller.get_orin_value(now+float(dt)),np.float64)
                                report['raw_gripper_violations'] += int(np.any((value[[18,28]]<0)|(value[[18,28]]>100)))
                                report['raw_gripper_min'] = min(report['raw_gripper_min'],float(value[[18,28]].min()))
                                report['raw_gripper_max'] = max(report['raw_gripper_max'],float(value[[18,28]].max()))
                                try:
                                    final = postprocess_interpolated_command(value)
                                    sdk_commands(final)
                                except ValueError as exc:
                                    report['final_contract_failures'] += 1
                                    report['failures'].append(dict(frame=frame,dt=float(dt),error=str(exc)))
                                    continue
                                other = [i for i in range(34) if i not in (1,18,28)]
                                report['other_31_dimensions_unchanged'] &= bool(np.array_equal(value[other],final[other]))
                                report['max_final_torso_residual_m'] = max(report['max_final_torso_residual_m'],
                                    float(abs(final[:3]@TORSO_PLANE_NORMAL-TORSO_PLANE_OFFSET)))
                                report['head_limit_violations'] += int(np.any(np.abs(final[29:31])>np.array([1.57,1.22])))
                    results.append(report)
            print(f'CPU completed {profile}/{method}, {len(results)} trajectory/method files',flush=True)
    report = dict(complete=True,tests_returncode=tests.returncode,
        preflights=preflights,robot_preflights=robot_preflights,trajectories=len(results),
        chunks=sum(r['chunks'] for r in results),samples=sum(r['samples'] for r in results),
        raw_gripper_violations=sum(r['raw_gripper_violations'] for r in results),
        final_contract_failures=sum(r['final_contract_failures'] for r in results),
        head_limit_violations=sum(r['head_limit_violations'] for r in results),
        max_final_torso_residual_m=max(r['max_final_torso_residual_m'] for r in results),
        raw_gripper_range=[min(r['raw_gripper_min'] for r in results),max(r['raw_gripper_max'] for r in results)],
        other_31_dimensions_unchanged=all(r['other_31_dimensions_unchanged'] for r in results),
        all_server_preflights_passed=all(r['returncode']==0 for r in preflights),
        wall_seconds=time.monotonic()-started,hardware_commands_sent=0,
        limitations=['Recorded observations, not a new robot rollout.',
            'Sampled RTG stream and midpoint/end chunks, not every saved query.',
            'SDK command encoding is not full IK, WBC, collision or physical safety validation.',
            'Python 3.11 RTG tested here; robot Python 3.8 binary still needs onsite dry run.'])
    save(out/'per_trajectory.json',results)
    save(out/'report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('preflights','robot_preflights')},indent=2),flush=True)
    if (tests.returncode or not report['all_server_preflights_passed'] or report['final_contract_failures']
            or report['head_limit_violations'] or not report['other_31_dimensions_unchanged']):
        raise SystemExit(2)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    main(parser.parse_args().output)
