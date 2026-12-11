"""Dedicated sender/receiver server."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import logging
from pathlib import Path
import sys
import time


def load_wire(vla_root):
    path = Path(vla_root) / 'src/serving/msgpack_numpy.py'
    spec = importlib.util.spec_from_file_location('imagewam_wire_codec', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RoleServer:
    def __init__(self, policy, wire, max_processing_seconds=.5):
        self.policy, self.wire = policy, wire
        self.max_processing_seconds = max_processing_seconds
        self.sender = None
        self.receivers = set()
        self.pending = None
        self.event = asyncio.Event()
        self.generation = 0
        self.reset_needed = True
        self.last_input_timestamp = float('-inf')

    def reset(self):
        self.generation += 1
        self.pending = None
        self.reset_needed = True
        self.last_input_timestamp = float('-inf')

    async def broadcast(self, response):
        payload = self.wire.packb(response)
        for ws in list(self.receivers):
            try:
                await ws.send(payload)
            except Exception:
                self.receivers.discard(ws)

    async def stop(self, reason, timestamp=0.):


        self.reset()
        await self.broadcast(dict(actions=None, obs_timestamp=timestamp, error=reason))

    async def handle(self, ws):
        role = None
        try:
            role = self.wire.unpackb(await ws.recv()).get('role')
            if role == 'receiver':
                self.receivers.add(ws)
                async for _ in ws:
                    pass
            elif role == 'sender':
                if self.sender is not None:
                    await ws.close(code=1008, reason='One active robot sender per model service')
                    return
                self.sender = ws
                self.reset()
                async for payload in ws:
                    obs = self.wire.unpackb(payload)
                    if obs.get('reset') == 1:
                        await self.stop('Robot requested episode reset')
                        continue
                    from scripts.deployment.astribot_imagewam_policy import observation
                    observation(obs, self.policy.contexts)
                    stamp = float(obs['obs_timestamp'])
                    if stamp <= self.last_input_timestamp:
                        continue
                    self.last_input_timestamp = stamp
                    self.pending = (obs, time.monotonic(), self.generation)
                    self.event.set()
            else:
                await ws.close(code=1008, reason='Expected sender or receiver role')
        except Exception as exc:
            logging.exception('ImageWAM connection error')
            if self.sender is ws:
                await self.stop(str(exc))
        finally:
            self.receivers.discard(ws)
            if self.sender is ws:
                self.sender = None
                await self.stop('Robot sender disconnected')

    async def process_one(self, executor=None):
        item, self.pending = self.pending, None
        if item is None:
            return
        obs, received, generation = item
        reset = self.reset_needed
        self.reset_needed = False
        def infer():
            if reset:
                self.policy.reset()
            return self.policy.infer(obs)
        try:
            response = await asyncio.get_running_loop().run_in_executor(executor, infer)
            if generation != self.generation:
                return
            if time.monotonic() - received > self.max_processing_seconds:
                raise TimeoutError('Observation expired during server processing')

            await self.broadcast(response)
        except Exception as exc:
            if generation == self.generation:
                await self.stop(str(exc), float(obs['obs_timestamp']))

    async def worker(self):
        with ThreadPoolExecutor(max_workers=1) as executor:
            while True:
                await self.event.wait()
                self.event.clear()
                await self.process_one(executor)


async def serve(policy, wire, host, port, max_processing_seconds):
    import websockets
    service = RoleServer(policy, wire, max_processing_seconds)
    worker = asyncio.create_task(service.worker())
    try:
        async with websockets.serve(service.handle, host, port, compression=None,
                                    max_size=32 * 1024 * 1024, max_queue=2):
            logging.info('ImageWAM action-only service listening on %s:%s', host, port)
            await asyncio.Future()
    finally:
        worker.cancel()
        try:
            await worker
        except asyncio.CancelledError:
            pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('preflight', 'serve'))
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--profile', choices=('basketball', 'fold_towel', 'penholder', 'pack_gift'), required=True)
    parser.add_argument('--checkpoint', type=Path, help='Explicit weight in this run; default fixed step030000, never latest')
    parser.add_argument('--vla-root', type=Path, default=Path(__file__).resolve().parents[3] / 'vla_server')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8016)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--flux2-src', type=Path, help='Local FLUX.2 checkout; path-only override, in memory')
    parser.add_argument('--flux2-model', type=Path, help='Local flux-2-klein-base-4b.safetensors')
    parser.add_argument('--vae-model', type=Path, help='Local FLUX.2 ae.safetensors')
    parser.add_argument('--warmup-observation', type=Path, help='Recorded observation NPZ; required before serving, never sent to a robot')
    parser.add_argument('--max-processing-seconds', type=float, default=.5)
    args = parser.parse_args(argv)


    frozen = args.run_dir.resolve() / 'code/src'
    if not (frozen / 'gae_wam/runtime.py').is_file():
        parser.error('Missing frozen run/code/src implementation')
    sys.path.insert(0, str(frozen))
    from scripts.deployment.astribot_imagewam_policy import read_run, preflight, load_policy, relocate_model_assets
    spec = read_run(args.run_dir, args.profile, args.checkpoint)
    spec = relocate_model_assets(spec, flux2_src=args.flux2_src,
                                flux2_model=args.flux2_model, vae_model=args.vae_model)
    flux = Path(spec['config']['model']['flux2_src_path'])
    sys.path[:0] = [str(flux / 'src'), str(flux)]
    wire = load_wire(args.vla_root)
    report = preflight(spec)
    report['resolved_model_assets'] = {key: spec['config']['model'][key] for key in
                                      ('flux2_src_path', 'flux2_model_path', 'ae_model_path')}
    try:
        import websockets
        report['websockets_version'] = websockets.__version__
    except ImportError:
        report['blockers'].append('Missing websockets in the server environment')
        report['ready'] = False
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    if not report['ready']:
        return 2
    if args.mode == 'preflight':
        return 0
    if not 0 < args.max_processing_seconds <= .5:
        parser.error('Processing deadline must be in (0, 0.5] seconds for this 16/30Hz deployment')
    if args.warmup_observation is None or not args.warmup_observation.is_file():
        parser.error('Serving requires --warmup-observation from prepare_astribot_deployment_observation.py')
    policy = load_policy(spec, args.device)
    from scripts.deployment.astribot_imagewam_policy import read_observation_npz
    warmup = read_observation_npz(args.warmup_observation)
    for _ in range(2):
        policy.infer(warmup)
    policy.reset()
    logging.basicConfig(level=logging.INFO)
    asyncio.run(serve(policy, wire, args.host, args.port, args.max_processing_seconds))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
