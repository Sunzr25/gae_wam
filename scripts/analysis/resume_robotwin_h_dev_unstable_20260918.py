"""One-shot r2 recovery: preserve valid outcomes AND the observed setup error."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

from scripts.analysis.prepare_robotwin_h_tuning_eval_20260917 import prepare
from scripts.analysis.resume_robotwin_h_dev_eval_20260918 import compare_protocol
from scripts.analysis.robotwin_fixed_panel_progress_20260918 import (
    POLICY, PanelProgress, patch_packet, write_json,
)
from scripts.analysis.robotwin_parallel_eval_queue_20260917 import make_jobs, run, result_value
from scripts.analysis.summarize_robotwin_h_dev_eval_20260917 import validated_task

FAILED = 'random__dump_bin_bigbin'
RESTART = {FAILED, 'random__put_bottles_dustbin'}


def load(path):
    return json.loads(path.read_text())


def fixed_records(packet, phase, task):
    return [dict(episode_idx=r['episode_idx'], seed=r['seed'], instruction=r['instructions']['unseen'])
            for r in load(packet/'assets'/f'{phase}_seed_manifest.json')['tasks'][task]['accepted']]


def check_receipt(directory, packet, phase, records, policy):
    receipt = load(directory/'eval_seed_manifest_receipt.json')
    source = packet/'assets'/f'{phase}_seed_manifest.json'
    if (receipt['sha256'] != hashlib.sha256(source.read_bytes()).hexdigest()
            or receipt['seeds'] != [r['seed'] for r in records]
            or receipt['expert_check_replayed'] is not False
            or receipt['fixed_seed_setup_failure_policy'] != policy):
        raise ValueError('Fixed-panel receipt differs from expected scientific provenance')


def inspect_previous(work):
    packet = work/'evaluation'
    m, ledger = load(packet/'manifest.json'), load(work/'queue/ledger.json')
    jobs = {j['id']:j for j in make_jobs(packet, m)}
    recorded = ledger['jobs']
    if (any(r['status'] not in ('complete', 'technical_error') for r in recorded.values())
            or set(recorded) & set(ledger.get('not_started', []))
            or set(recorded) | set(ledger.get('not_started', [])) != set(jobs)):
        raise ValueError('Previous queue active or incomplete stopped-job ledger')
    failures = [k for k,r in recorded.items() if r['status']=='technical_error']
    if failures != [FAILED]:
        raise ValueError(f'Unexpected unreviewed failures: {failures}')
    retained = {}
    for k, record in recorded.items():
        phase, task = k.split('__', 1)
        if record['status']=='complete':
            validated_task(packet,m,phase,task,record)
            retained[k] = copy.deepcopy(record)
    failed = recorded[FAILED]
    if failed['command'][:len(jobs[FAILED]['argv'])] != jobs[FAILED]['argv']:
        raise ValueError('Failed worker command changed')
    directory = Path(m['result_dirs']['random'])/'dump_bin_bigbin'
    records = fixed_records(packet,'random','dump_bin_bigbin')
    check_receipt(directory,packet,'random',records,'fail_closed')
    panel = PanelProgress(directory,records)
    if set(panel.valid)!={0} or panel.errors or records[1]['seed']!=7100002:
        raise ValueError('Expected one completed episode followed by seed 7100002 setup failure')
    if (directory/'_result_random.txt').exists():
        raise ValueError('Failed task unexpectedly has a completed result')
    text = Path(failed['log']).read_text()
    message = 'Objects is unstable in seed(7100002), unstable objects: garbage, garbage, garbage'
    if 'envs.utils.create_actor.UnStableError: '+message not in text or 'TASK_ENV.setup_demo' not in text:
        raise ValueError('Failed log does not contain the reviewed pre-policy instability')
    technical = dict(**records[1], success=None, stage='setup_demo', exception='UnStableError',
        message=message, policy_executed=False, automatic_retry=False, source_log=failed['log'])
    return m, retained, directory, technical


def remaining_jobs(packet, manifest):
    kept = manifest['recovery_r2']['retained_jobs']
    jobs = [j for j in make_jobs(packet,manifest) if j['id'] not in kept]
    jobs.sort(key=lambda j:j['id'] not in RESTART)
    return jobs


def prepare_recovery(previous, work):
    previous,work=previous.resolve(),work.resolve()
    if work.exists():
        raise FileExistsError(work)
    old,retained,partial,technical=inspect_previous(previous)
    superseded = {k:retained.pop(k) for k in RESTART if k in retained}
    packet=work/'evaluation'; source=previous/'evaluation'
    new=prepare(Path(old['source']['config']).parent,packet,
        {p:source/'assets'/f'{p}_seed_manifest.json' for p in ('clean','random')},
        old['episodes_per_task_per_phase'])
    config_diff=compare_protocol(source,packet,old,new)
    write_json(packet/'parent_child_config_diff.json',config_diff)
    new['fixed_panel_patch']=patch_packet(packet)
    for phase,path in new['result_dirs'].items():
        directory=Path(path);directory.mkdir(parents=True,exist_ok=False);directory.chmod(0o1777)
        for key in retained:
            p,task=key.split('__',1)
            if p==phase:
                (directory/task).symlink_to(Path(old['result_dirs'][phase])/task,target_is_directory=True)
    new['recovery_r2']=dict(previous_work=str(previous),retained_jobs=retained,
        retained_valid_episodes=len(retained)*10,retained_technical_missing=0,
        new_episode_attempts=new['expected_rollouts']-len(retained)*10,
        legacy_partial_source=str(partial),historical_technical=technical,
        legacy_superseded_jobs=superseded, corrected_environment_rerun_jobs=sorted(RESTART),
        rerun_reason='Both nonzero-table-offset tasks had reset-history-dependent clutter bounds; '
                     'rerun their full random panels once under the correction, independent of success labels.',
        no_automatic_retries=True,no_seed_replacements=True)
    new['limitations'].append('Two affected random tasks use reset-local clutter bounds; their old '
        'outcomes remain legacy and are not merged. This is a corrected HPO panel, not historical scene replay.')
    new['limitations'].append('Unstable fixed setups are technical missing observations, not policy failures. '
        'No full-panel rate when any are missing; compare methods on their shared valid episode intersection.')
    write_json(packet/'manifest.json',new)
    write_json(work/'remaining_plan.json',dict(
        retained_valid_episodes=new['recovery_r2']['retained_valid_episodes'],
        retained_technical_missing=0,new_episode_attempts=new['recovery_r2']['new_episode_attempts'],
        remaining_jobs=[j['id'] for j in remaining_jobs(packet,new)],
        physics_solver_or_threshold_changed=False,clutter_reset_bug_corrected=True,
        corrected_environment_rerun_jobs=sorted(RESTART),seed_panel_changed=False,automatic_retry=False))
    work.chmod(0o1777);packet.chmod(0o1777)
    return check_recovery(work)


def check_recovery(work):
    packet=work/'evaluation';m=load(packet/'manifest.json');r=m['recovery_r2']
    if (work/'queue').exists() or (packet/'parallel_queue_claims').exists():
        raise FileExistsError('This recovery is already claimed; do not rerun valid outcomes')
    old,retained,partial,technical=inspect_previous(Path(r['previous_work']))
    superseded={k:retained.pop(k) for k in RESTART if k in retained}
    if (retained!=r['retained_jobs'] or technical!=r['historical_technical']
            or superseded!=r['legacy_superseded_jobs']):
        raise ValueError('Historical records changed')
    compare_protocol(Path(r['previous_work'])/'evaluation',packet,old,m)
    for key,record in retained.items():
        phase,task=key.split('__',1)
        directory=Path(m['result_dirs'][phase])/task
        if not directory.is_symlink() or directory.resolve()!=(Path(old['result_dirs'][phase])/task).resolve():
            raise ValueError('Wrong retained-result link')
        validated_task(packet,m,phase,task,record)
    for key in RESTART:
        phase,task=key.split('__',1)
        if (Path(m['result_dirs'][phase])/task).exists():
            raise ValueError('Corrected-environment task must start in a new result directory')
    return dict(ready=True,retained_valid_episodes=r['retained_valid_episodes'],
        retained_technical_missing=0,new_episode_attempts=r['new_episode_attempts'],
        corrected_environment_rerun_jobs=sorted(RESTART),
        output=str(work),training_started=False,evaluation_started=False,
        gpu_validation_performed=False)


def completed_job(packet,manifest,job):
    phase,task=job['phase'],job['task']
    directory=Path(manifest['result_dirs'][phase])/task
    records=fixed_records(packet,phase,task)
    check_receipt(directory,packet,phase,records,POLICY)
    report=PanelProgress(directory,records).finish(write=False)
    if report!=load(directory/'fixed_panel_summary.json'):
        raise ValueError('Summary differs from actual episode records')
    legacy=directory/f'_result_{phase}.txt'
    if report['technical_missing']:
        if legacy.exists():
            raise ValueError('Missing episodes must not emit a misleading full-panel result')
    elif abs(result_value(legacy)-report['full_panel_success_rate'])>1e-10:
        raise ValueError('Legacy result differs from valid episodes')
    return dict(status='complete_with_technical_missing' if report['technical_missing'] else 'complete',
                panel_summary=report)


def summarize(work):
    packet=work/'evaluation';m=load(packet/'manifest.json');ledger=load(work/'queue/ledger.json')
    jobs={j['id']:j for j in make_jobs(packet,m)}
    if not ledger.get('complete') or set(ledger['jobs'])!=set(jobs):
        raise ValueError('Queue not fully accounted; do not report a finished panel')
    report={}
    for phase in ('clean','random'):
        valid=success=missing=0;technical=[]
        for task in m['tasks']:
            key=f'{phase}__{task}';j=ledger['jobs'][key]
            if key in m['recovery_r2']['retained_jobs']:
                rows,_=validated_task(packet,m,phase,task,j)
                valid+=len(rows);success+=sum(r['success'] for r in rows)
            else:
                checked=completed_job(packet,m,jobs[key]);p=checked['panel_summary']
                if j['returncode']!=0 or j['status']!=checked['status']:
                    raise ValueError('Worker ledger/result status mismatch')
                valid+=p['valid'];success+=p['successes'];missing+=p['technical_missing']
                for i in p['missing_episode_indices']:
                    technical.append(dict(task=task,**fixed_records(packet,phase,task)[i]))
        planned=len(m['tasks'])*m['episodes_per_task_per_phase']
        if valid+missing!=planned:
            raise ValueError('Invalid denominator accounting')
        report[phase]=dict(planned=planned,valid=valid,technical_missing=missing,success=success,
            valid_only_success_rate=success/valid if valid else None,
            full_panel_success_rate=success/planned if not missing else None,technical_episodes=technical)
    output=packet/'summary_r2';output.mkdir(exist_ok=False)
    write_json(output/'summary.json',dict(overall=report,
        limitation='Technical missing is NOT a failure. Use shared valid identities for method comparisons; '
                   'never present a valid-only rate as the complete fixed panel.'))
    return report


def run_recovery(work,gpu_ids):
    check_recovery(work)
    packet=work/'evaluation';m=load(packet/'manifest.json')
    output=work/'queue';output.mkdir(exist_ok=False)
    run(packet,remaining_jobs(packet,m),output,gpu_ids,1,
        retained_jobs=m['recovery_r2']['retained_jobs'],
        completion_reader=lambda job:completed_job(packet,m,job))
    return summarize(work)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['prepare','check','run'])
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--previous',type=Path)
    p.add_argument('--gpu-ids',default='0,1,2,3,4,5,6,7')
    a=p.parse_args()
    if a.mode=='prepare': result=prepare_recovery(a.previous,a.work)
    elif a.mode=='check': result=check_recovery(a.work)
    else: result=run_recovery(a.work,a.gpu_ids.split(','))
    print(json.dumps(result,indent=2))
