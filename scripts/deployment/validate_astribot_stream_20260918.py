"""Bounded real-model localhost cadence test, with NO physical controller."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

REPO=Path(__file__).resolve().parents[2]
ROOT=REPO.parent


async def stream(policy, observation, count=10):
    import websockets
    from scripts.deployment.astribot_imagewam_server import RoleServer, load_wire
    from communication.websocket_asynchronous.web_client import WebSocketClient
    from script.imagewam_contract import validate_response, validate_action_age
    service=RoleServer(policy,load_wire(ROOT/'vla_server'),.5)
    responses,expired_ticks,ages=[],[],[]
    latest=None
    async with websockets.serve(service.handle,'127.0.0.1',0,compression=None,max_size=32*1024*1024,max_queue=2) as server:
        port=server.sockets[0].getsockname()[1]
        sender,receiver=WebSocketClient('127.0.0.1',port),WebSocketClient('127.0.0.1',port)
        worker=asyncio.create_task(service.worker())
        tasks=[]
        try:
            await receiver.connect(); await receiver.send_message({'role':'receiver'})
            await sender.connect(); await sender.send_message({'role':'sender'})
            async def produce():
                while True:
                    started=time.perf_counter()
                    await sender.send_message(dict(observation,obs_timestamp=started))
                    await asyncio.sleep(max(0,1/30-(time.perf_counter()-started)))
            async def observe_controller_deadline():
                while True:
                    if latest is not None:
                        now=time.perf_counter()
                        ages.append(now-latest)
                        try:
                            validate_action_age(latest,now=now)
                        except ValueError:

                            expired_ticks.append(dict(time=now,age_seconds=now-latest))
                    await asyncio.sleep(.01)
            tasks=[asyncio.create_task(produce()),asyncio.create_task(observe_controller_deadline())]
            for index in range(count):
                response=await asyncio.wait_for(receiver.receive_message(),3.)
                _,stamp=validate_response(response)
                received=time.perf_counter()
                latest=stamp
                responses.append(dict(index=index,stamp=stamp,received=received,age_seconds=received-stamp))
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
            await sender.close(); await receiver.close()
            worker.cancel()
            try: await worker
            except asyncio.CancelledError: pass
    gaps=[b['received']-a['received'] for a,b in zip(responses,responses[1:])]
    return dict(responses=responses,controller_samples=len(ages),expired_controller_ticks=expired_ticks,
        max_controller_action_age_seconds=max(ages,default=0),response_gap_seconds=gaps,
        uninterrupted_under_current_05s_guard=not expired_ticks,
        protocol='Native recorded RGB repeated at nominal 30Hz; real GPU inference and localhost wire; controller age sampled at ~100Hz. NO physical control.')


def main(args):
    import yaml
    args.output.mkdir(parents=True,exist_ok=False)
    run=ROOT/'runs/astribot-four-single-30k-20260910-r1'/f'{args.profile}-{args.method}-s30000-seed42-r2'
    config=yaml.safe_load((run/'config.yaml').read_text())
    flux=Path(config['model']['flux2_src_path'])
    sys.path[:0]=[str(run/'code/src'),str(flux/'src'),str(flux),str(ROOT/'astribot_eval')]
    import torch
    torch.set_num_threads(1)
    if torch.cuda.device_count()!=1: raise ValueError('One explicitly assigned GPU required')
    from scripts.deployment.astribot_imagewam_policy import read_run,load_policy
    from scripts.analysis.astribot_open_loop_20260918 import stream_observations
    spec=read_run(run,args.profile)
    policy=load_policy(spec,device='cuda:0')
    source=REPO/'artifacts/astribot_open_loop/20260918_r2/full'/f'{args.profile}_{args.method}'
    path=sorted(source.glob('*.npz'))[0]
    meta=json.loads(path.with_suffix('.json').read_text())
    _,images=next(stream_observations(meta['videos'],[0]))
    with np.load(path,allow_pickle=False) as data:
        obs=dict(state=data['recorded_state'][0],images=images,prompt=meta['source']['task'],obs_timestamp=1.)
    for _ in range(2): policy.infer(obs)
    result=asyncio.run(stream(policy,obs))
    result.update(profile=args.profile,method=args.method,checkpoint=str(spec['checkpoint']),
                  source=str(path),hardware_commands_sent=0,training_started=False)
    with (args.output/'report.json').open('x') as f: json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2),flush=True)
    return 0 if result['uninterrupted_under_current_05s_guard'] else 2


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',default='basketball',choices=('basketball','fold_towel','penholder','pack_gift'))
    parser.add_argument('--method',required=True,choices=('imagewam','geoeffect'))
    parser.add_argument('--output',required=True,type=Path)
    raise SystemExit(main(parser.parse_args()))
