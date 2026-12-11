"""Prepare four disjoint random-only seed43 shards; never starts GPU work."""
import argparse
import csv
from datetime import datetime
import heapq
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import yaml

from scripts.analysis.prepare_robotwin_seed43_eval_20260916 import prepare as prepare_full
from scripts.analysis.prepare_robotwin_geoeffect_full50_eval_20260911 import differences
from scripts.analysis.summarize_robotwin_imagewam_full50_eval_20260910 import task_records
from scripts.setup.build_robotwin_h_dev_curobo_20260917 import RUNTIME, require_runtime

RUNS=Path('/data/user/mask3dimagewam/runs')
ROOT=RUNS/'robotwin-seed43-last30-4x8h100-20260918-r1'
SOURCES={
    'imagewam': RUNS/'robotwin-seed43-full50-eval-20260916/imagewam-eval-4eDvE9d4/evaluation',
    'effectwam': RUNS/'robotwin-seed43-full50-eval-20260916/effectwam-eval-OGpux0tC/evaluation',
}
HISTORY={
    'imagewam':RUNS/'robotwin-imagewam-full50-eval-20260910/clean30k-eval-EKjLttKm/evaluation',
    'effectwam':RUNS/'robotwin-geoeffect-full50-eval-20260911/eval-miMag5xH/evaluation',
}
RESULT_SOURCE_POLICY={
    'first20':'original_packets',
    'last30':'new_shards_only',
    'duplicate_results':'exclude_from_aggregate_no_best_of_selection',
}


def load(path):return json.loads(path.read_text())


def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')


def history_hours(packet):
    manifest=load(packet/'manifest.json')
    log=Path(manifest['result_dirs']['random'])/'manager.log'
    start={};hours={}
    for line in log.read_text().splitlines():
        match=re.search(r'^\[([^]]+)\] (launch|done) task=(\S+) phase=random',line)
        if not match:continue
        stamp,event,task=match.groups();stamp=datetime.fromisoformat(stamp)
        if event=='launch':start[task]=stamp
        else:hours[task]=(stamp-start[task]).total_seconds()/3600
    return hours


def partition(tasks,hours):
    if len(tasks)!=30 or len(set(tasks))!=30:raise ValueError('Exactly the last 30 unique tasks required')
    groups=[[],[]];loads=[0.,0.]
    for task in sorted(tasks,key=lambda t:(-max(h[t] for h in hours.values()),t)):
        i=min((i for i in range(2) if len(groups[i])<15),key=lambda i:(loads[i],i))
        groups[i].append(task);loads[i]+=max(h[task] for h in hours.values())
    return dict(zip(('a','b'),groups))


def projected_hours(tasks,hours):
    slots=[0.]*8
    for task in sorted(tasks,key=lambda t:(-hours[t],t)):
        heapq.heappush(slots,heapq.heappop(slots)+hours[task])
    return max(slots)


def restrict(manifest,packet,tasks):
    before=yaml.safe_load((packet/'random_resolved.yaml').read_text())
    args=[f'EVALUATION.task_name="{",".join(tasks)}"' if arg.startswith('EVALUATION.task_name=') else arg
          for arg in manifest['command_overrides']['random']]
    with initialize_config_dir(config_dir=str(packet/'code/configs'),version_base='1.3'):
        after=OmegaConf.to_container(compose(config_name='sim_robotwin',overrides=args),resolve=True)
    before['output_dir']=after['output_dir'] 
    diff=differences(before,after)
    if {d['path'] for d in diff}!={'EVALUATION.task_name'}:
        raise ValueError(f'Unexpected effective protocol change: {diff}')
    OmegaConf.save(OmegaConf.create(after),packet/'random_resolved.yaml')
    write(packet/'full50_to_last15_config_diff.json',diff)
    manifest.update(tasks=tasks,episodes_per_task={'random':100},expected_rollouts=1500,
        phase_task_configs={'random':'demo_randomized'},command_overrides={'random':args},
        result_dirs={'random':manifest['result_dirs']['random']},
        allocation='One separate 8xH100 platform job; one task per GPU; random only',
        shard_only=True,final_full50_summary=False)
    return manifest


def prepare_all(root):
    old={k:load(p/'manifest.json') for k,p in SOURCES.items()}
    tasks=old['imagewam']['tasks']
    if len(tasks)!=50 or old['effectwam']['tasks']!=tasks:raise ValueError('Parent task panels differ')
    selected=tasks[20:]

    for method,m in old.items():
        text=(Path(m['result_dirs']['random'])/'manager.log').read_text()
        launched=set(re.findall(r'launch task=(\S+) phase=random',text))
        if launched & set(selected):raise ValueError(f'{method}: selected tasks already launched: {launched & set(selected)}')
    hours={k:history_hours(p) for k,p in HISTORY.items()}
    groups=partition(selected,hours)
    root.mkdir(parents=True,exist_ok=False);root.chmod(0o1777)
    plan=dict(original_task_order=tasks,last30=selected,groups=groups,
        jobs={},created_utc=datetime.utcnow().isoformat()+'Z',
        original_packets={k:str(v) for k,v in SOURCES.items()},
        timing_source={k:str(v) for k,v in HISTORY.items()},
        timing_note='Historical seed42 task wall times with 8 slots; NOT measured H100 throughput.',
        evaluation_seed=43,training_seed=42,checkpoint_step=30000,
        total_new_rollouts=6000,resources='4 separate allocations x 8 H100 = 32 GPUs',
        current_jobs_modified=False,new_evaluation_started=False)
    write(root/'handoff.json',dict(dispatch_released={m:False for m in SOURCES},
        source_packets=plan['original_packets'],tasks=selected,
        note='BLOCKED: original managers can still dispatch these tasks. Do not manually bypass; '
             'release only after the user-authorized scheduler handoff and a fresh no-overlap check.'))
    runtime=require_runtime()
    for method in SOURCES:
        for group,items in groups.items():
            name=f'{method}_{group}';packet=root/name/'evaluation'
            manifest=prepare_full(method,packet,list(range(8)))
            manifest=restrict(manifest,packet,items)
            curobo=packet/'code/third_party/RoboTwin/envs/curobo'
            if not curobo.is_symlink():raise ValueError('Expected newly prepared cuRobo symlink')
            curobo.unlink();curobo.symlink_to(RUNTIME,target_is_directory=True)
            manifest.update(shard_id=name,split_root=str(root),source_packet=str(SOURCES[method]),
                runtime_change=dict(curobo_path=str(RUNTIME),source_commit=runtime['commit'],
                    arch_list=runtime['arch_list'],numerical_compiler_flags_unchanged=True),
                historical_evaluator_unchanged=True,hpo_fixed_panel_patch_applied=False,
                known_limitations=['Historical expert admission is not strictly paired across methods.',
                    'Existing seed43 simulator code retained, including the separately identified clutter-reset limitation; no mid-evaluation HPO r2 patch.',
                    'H100 timing and this allocation graphics/planner compatibility require startup checks.'])
            write(packet/'manifest.json',manifest)
            Path(manifest['result_dirs']['random']).mkdir(parents=True,exist_ok=False)
            Path(manifest['result_dirs']['random']).chmod(0o1777)
            packet.chmod(0o1777)
            plan['jobs'][name]=dict(method=method,group=group,tasks=items,task_count=15,
                rollouts=1500,packet=str(packet),historical_projected_hours=projected_hours(items,hours[method]))
    write(root/'plan.json',plan)
    return plan


def check(root,job,require_handoff=False):
    plan=load(root/'plan.json');spec=plan['jobs'][job];packet=Path(spec['packet'])
    m=load(packet/'manifest.json');cfg=yaml.safe_load((packet/'random_resolved.yaml').read_text())
    if (m['tasks']!=spec['tasks'] or len(m['tasks'])!=15 or m['evaluation_seed']!=43
            or m['training_seed']!=42 or m['source']['step']!=30000
            or m['expected_rollouts']!=1500 or set(m['command_overrides'])!={'random'}):
        raise ValueError('Shard scope drift')
    e=cfg['EVALUATION']
    if (cfg['seed']!=43 or e['task_config']!='demo_randomized' or e['eval_num_episodes']!=100
            or e['action_horizon']!=16 or e['replan_steps']!=16 or e['num_inference_steps']!=10
            or e['skip_get_obs_within_replan'] or e['eval_seed_manifest'] is not None):
        raise ValueError('Historical seed43 inference protocol changed')
    handoff=load(root/'handoff.json')
    if handoff['tasks']!=plan['last30'] or handoff['source_packets']!=plan['original_packets']:
        raise ValueError('Handoff ownership identity differs from the split plan')
    released=handoff['dispatch_released'][spec['method']] is True
    duplicate_authorized=handoff.get('duplicate_computation_authorized',False) is True
    if duplicate_authorized and handoff.get('result_source_policy')!=RESULT_SOURCE_POLICY:
        raise ValueError('Duplicate computation requires the fixed first20/last30 result-source policy')
    allowed=released or duplicate_authorized
    if require_handoff and not allowed:
        raise RuntimeError('Old seed43 manager handoff NOT complete and duplicate computation not authorized; '
                           'refusing duplicate evaluation. No GPU work started.')
    if (packet/'execution_claim.json').exists():raise FileExistsError('Shard already claimed; no implicit rerun')
    return dict(cpu_ready=True,job=job,tasks=15,rollouts=1500,seed=43,
        handoff_ready=released,duplicate_computation_authorized=duplicate_authorized,
        submission_ready=allowed,result_source_policy=handoff.get('result_source_policy'),
        packet=str(packet),gpu_work_started=False)


def summarize(packet):
    m=load(packet/'manifest.json');d=Path(m['result_dirs']['random'])
    if not (d/'failed_tasks.txt').exists() or (d/'failed_tasks.txt').read_text().strip():
        raise ValueError('Shard manager incomplete or failed')
    s=load(d/'summary.json');c=s['contract']
    expected={'checkpoint':m['source']['checkpoint'],'seed':43,'eval_num_episodes':100,
        'instruction_type':'unseen','action_horizon':16,'replan_steps':16,'num_inference_steps':10,
        'robotwin_camera_layout':'compact_288x256','eval_seed_manifest':None,
        'task_configs':{'random':'demo_randomized'}}
    if any(c[k]!=v for k,v in expected.items()) or s['phases']!=['random']:
        raise ValueError('Shard result protocol mismatch')
    rates={r['task_name']:r['random_success_rate'] for r in s['per_task']}
    if len(s['per_task'])!=15 or set(rates)!=set(m['tasks']):raise ValueError('Duplicate/missing task')
    records=[];success=0
    for task in m['tasks']:
        rows=task_records(d/task/'episode_end_states.jsonl',100)
        count=sum(r['success'] for r in rows)
        if rates[task] is None or abs(rates[task]-count/100)>1e-10:raise ValueError('Result count mismatch')
        records.append(dict(task=task,N=100,success=count,success_rate=count/100));success+=count
    output=packet/'summary_random_shard';output.mkdir(exist_ok=False)
    report=dict(shard_id=m['shard_id'],N=1500,success=success,success_rate=success/1500,
        evaluation_seed=43,checkpoint=m['source']['checkpoint'],per_task=records,
        full50_result=False,result_source_policy=RESULT_SOURCE_POLICY)
    write(output/'summary.json',report)
    with (output/'per_task.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    return report


def execute(root,job):
    authorization=check(root,job,require_handoff=True)
    spec=load(root/'plan.json')['jobs'][job];packet=Path(spec['packet']);m=load(packet/'manifest.json')
    with (packet/'execution_claim.json').open('x') as f:
        json.dump(dict(job=job,started_utc=datetime.utcnow().isoformat(),authorization=authorization),f)
    command=[sys.executable,str(packet/'code/experiments/robotwin/run_robotwin_manager.py'),*m['command_overrides']['random']]
    env=os.environ.copy()
    flux='/data/user/gae_wam/ImageWAM/third_party/flux2'
    env['PYTHONPATH']=f'{packet}/code/third_party/RoboTwin/envs/curobo/src:{packet}/code:{packet}/code/src:{flux}/src:{flux}'
    with (packet/'manager_random.log').open('x') as log:
        subprocess.run(command,cwd=packet/'code',env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    return summarize(packet)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['prepare','preflight','check-launch','run'])
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--job',choices=['imagewam_a','imagewam_b','effectwam_a','effectwam_b'])
    a=p.parse_args()
    if a.mode=='prepare':report=prepare_all(a.root)
    elif a.mode=='run':report=execute(a.root,a.job)
    else:report=check(a.root,a.job,require_handoff=a.mode=='check-launch')
    print(json.dumps(report,indent=2))
