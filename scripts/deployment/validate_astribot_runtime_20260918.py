"""Bounded real-checkpoint GPU/localhost/RTG test; NEVER instantiate robot SDK."""
import argparse
import asyncio
import importlib
import json
import os
from pathlib import Path
import pickle
import sys
import time
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO.parent
RUNS = ROOT/'runs/astribot-four-single-30k-20260910-r1'
SOURCE = REPO/'artifacts/astribot_open_loop/20260918_r2'


def write(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)


async def exchange(policy, observation):
    """Actual loopback sockets, actual sender/receiver codec; not a fake socket."""
    import websockets
    from scripts.deployment.astribot_imagewam_server import RoleServer, load_wire
    from communication.websocket_asynchronous.web_client import WebSocketClient
    service = RoleServer(policy, load_wire(ROOT/'vla_server'), .5)
    sender = receiver = worker = None
    async with websockets.serve(service.handle, '127.0.0.1', 0, compression=None,
                                max_size=32*1024*1024, max_queue=2) as server:
        port = server.sockets[0].getsockname()[1]
        worker = asyncio.create_task(service.worker())
        sender, receiver = WebSocketClient('127.0.0.1', port), WebSocketClient('127.0.0.1', port)
        try:
            await asyncio.wait_for(receiver.connect(), 3.)
            await receiver.send_message({'role': 'receiver'})
            await asyncio.wait_for(sender.connect(), 3.)
            await sender.send_message({'role': 'sender'})
            deadline = time.monotonic()+1
            while not service.receivers or service.sender is None:
                if time.monotonic() > deadline:
                    raise TimeoutError('Role registration timed out')
                await asyncio.sleep(.001)
            obs = dict(observation, obs_timestamp=time.perf_counter())
            started = time.perf_counter()
            await sender.send_message(obs)
            response = await asyncio.wait_for(receiver.receive_message(), 3.)
            elapsed = time.perf_counter()-started
            return response, elapsed
        finally:
            await receiver.close()
            await sender.close()
            worker.cancel()
            try:
                await worker
            except asyncio.CancelledError:
                pass


def rtg_check(profile, actions, start, latency=.25):
    """Sample the actual compiled RTG."""
    from tools.realtime_traj_generate import RTG
    from script.imagewam_contract import sdk_commands, postprocess_interpolated_command, send_absolute, PARTS
    from scripts.deployment.astribot_imagewam_policy import TORSO_PLANE_NORMAL, TORSO_PLANE_OFFSET
    args = importlib.import_module('config.imagewam_'+profile).Args()
    now = time.perf_counter()
    clock = SimpleNamespace(buf=bytearray(np.array([now], np.float64).tobytes()))
    rtg = RTG(args)
    rtg.traj_generator(start.tolist(), clock, True, actions.tolist(), now-latency, args.speed_rate)
    rtg = pickle.loads(pickle.dumps(rtg))
    samples, raw_samples, failures, raw_failures = [], [], [], []

    recorder = SimpleNamespace(**{name:name for name in PARTS})
    sent = []
    recorder.set_different_type_command = lambda *a, **kw: sent.append((a, kw))
    for dt in np.arange(0., .201, .01):
        value = np.asarray(rtg.get_orin_value(now+float(dt)), np.float64)
        raw_samples.append(value)
        try:
            sdk_commands(value)
        except ValueError as exc:
            raw_failures.append(dict(dt=float(dt), reason=str(exc)))
        value_final = postprocess_interpolated_command(value)
        samples.append(value_final)
        try:
            send_absolute(recorder, value)
        except ValueError as exc:
            failures.append(dict(dt=float(dt), reason=str(exc)))
    samples, raw_samples = np.stack(samples), np.stack(raw_samples)
    return dict(samples=len(samples), control_hz=args.control_freq, speed_rate=args.speed_rate,
        failures=failures, finite=bool(np.isfinite(samples).all()), stub_commands=len(sent),
        raw_interpolation_failures=raw_failures,
        raw_gripper_range=[float(raw_samples[:,[18,28]].min()),float(raw_samples[:,[18,28]].max())],
        unchanged_other_31_dimensions=bool(np.array_equal(raw_samples[:,[i for i in range(34) if i not in (1,18,28)]],
                                                        samples[:,[i for i in range(34) if i not in (1,18,28)]])),
        gripper_min=float(samples[:,[18,28]].min()), gripper_max=float(samples[:,[18,28]].max()),
        torso_plane_residual_max_m=float(np.abs(samples[:,:3]@TORSO_PLANE_NORMAL-TORSO_PLANE_OFFSET).max()),
        scope='Compiled RTG and pickle only; not physical execution, full IK or WBC.')


def run(args):
    import yaml
    import websockets
    import msgpack
    run_dir = RUNS/f'{args.profile}-{args.method}-s30000-seed42-r2'
    config = yaml.safe_load((run_dir/'config.yaml').read_text())
    flux = Path(config['model']['flux2_src_path'])

    sys.path[:0] = [str(run_dir/'code/src'), str(flux/'src'), str(flux), str(ROOT/'astribot_eval')]
    import torch
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1:
        raise ValueError('Exactly one explicitly assigned visible GPU is required')
    from scripts.deployment.astribot_imagewam_policy import (
        read_run, preflight, load_policy, clamp_gripper_commands, project_torso_lateral,
        TORSO_PLANE_NORMAL, TORSO_PLANE_OFFSET,
    )
    from scripts.analysis.astribot_open_loop_20260918 import stream_observations
    from script.imagewam_contract import validate_response
    spec = read_run(run_dir, args.profile)
    metadata = preflight(spec)
    write(args.output/'preflight.json', metadata)
    print(f'Loading {args.profile}/{args.method}: {spec["checkpoint"]}', flush=True)
    started = time.perf_counter()
    policy = load_policy(spec, device='cuda:0')
    torch.cuda.synchronize()
    load_seconds = time.perf_counter()-started
    print(f'Model loaded in {load_seconds:.2f}s; validating localhost transport', flush=True)
    import gae_wam
    if not str(Path(gae_wam.__file__).resolve()).startswith(str(run_dir/'code/src')+'/'):
        raise ValueError('Wrong frozen implementation imported')
    manifest = json.loads((SOURCE/'manifest.json').read_text())
    records, prompts = [], set()
    for record in manifest['profiles'][args.profile]:
        if record['task'] not in prompts:
            records.append(record); prompts.add(record['task'])
    results = []
    warmup_seconds = []
    for record in records:
        stem = f'root{record["root_index"]:03d}_episode{record["episode_index"]:06d}'
        source = SOURCE/'full'/f'{args.profile}_{args.method}'/(stem+'.npz')
        metadata = json.loads(source.with_suffix('.json').read_text())
        n = record['frames']
        frames = sorted({0, n//2, max(0, n-16)})
        with np.load(source, allow_pickle=False) as data:
            for frame, images in stream_observations(metadata['videos'], frames):
                observation = dict(state=data['recorded_state'][frame], prompt=record['task'],
                                   images=images, obs_timestamp=1.)
                if not warmup_seconds:
                    for _ in range(2):
                        t0 = time.perf_counter(); policy.infer(observation)
                        torch.cuda.synchronize(); warmup_seconds.append(time.perf_counter()-t0)
                policy.seed = int(data['prediction_seed'][frame]); policy.reset()
                response, elapsed = asyncio.run(exchange(policy, observation))
                actions, _ = validate_response(response)
                expected = project_torso_lateral(clamp_gripper_commands(data['absolute_prediction'][frame]))
                max_diff = float(np.abs(actions-expected).max())


                start = project_torso_lateral(clamp_gripper_commands(data['demonstrated_command'][frame]))
                rtg = rtg_check(args.profile, actions, start, latency=elapsed)
                row = dict(source_npz=str(source), frame=frame, prompt=record['task'],
                    prediction_seed=policy.seed, image_shapes={k:list(v.shape) for k,v in images.items()},
                    local_end_to_end_seconds=elapsed, output_shape=list(actions.shape),
                    finite=bool(np.isfinite(actions).all()), gripper_range=[float(actions[:,[18,28]].min()),float(actions[:,[18,28]].max())],
                    torso_plane_residual_max_m=float(np.abs(actions[:,:3]@TORSO_PLANE_NORMAL-TORSO_PLANE_OFFSET).max()),
                    max_abs_diff_from_saved_prediction_after_same_postprocessing=max_diff, rtg=rtg)
                results.append(row)
                with (args.output/f'{stem}_frame{frame:06d}.npz').open('xb') as f:
                    np.savez_compressed(f, absolute_prediction=actions, state=observation['state'], frame=frame,
                                        prediction_seed=policy.seed)
                write(args.output/f'{stem}_frame{frame:06d}.json', row)
                print(json.dumps(row), flush=True)
    report = dict(complete=True, profile=args.profile, method=args.method, run=str(run_dir),
        checkpoint=str(spec['checkpoint']), frozen_module=gae_wam.__file__, gpu=torch.cuda.get_device_name(0),
        cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'), training_seed=config['seed'],
        websockets_version=websockets.__version__, websockets_source=websockets.__file__,
        load_seconds=load_seconds, warmup_seconds=warmup_seconds, cases=results,
        peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
        static_model_and_wire_checks_passed=True,
        rtg_checks_passed=all(not r['rtg']['failures'] for r in results),
        training_started=False, robot_connected=False, hardware_commands_sent=0,
        limitations=['Native ROS1/Python3.8 hardware SDK not instantiated.',
            'Localhost latency is not the real robot network latency.',
            'Limited fixed recorded-observation smoke, not new task success evaluation.',
            'No complete IK/collision or live WBC validation; not cleared for unattended robot execution.'])
    write(args.output/'report.json', report)
    if not report['rtg_checks_passed']:
        raise RuntimeError('Final RTG command checks failed; see report.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', required=True, choices=('basketball','fold_towel','penholder','pack_gift'))
    parser.add_argument('--method', required=True, choices=('imagewam','geoeffect'))
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        run(args)
    except Exception as exc:
        write(args.output/'failure.json', dict(error=repr(exc), training_started=False,robot_connected=False,hardware_commands_sent=0))
        raise
