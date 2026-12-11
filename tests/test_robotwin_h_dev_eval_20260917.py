import json
from pathlib import Path
import tarfile

import pytest
import yaml

from scripts.analysis.prepare_robotwin_h_dev_seeds_20260917 import BUNDLE, make_jobs
from scripts.analysis.prepare_robotwin_h_tuning_eval_20260917 import prepare, validate_seed_manifest
from scripts.analysis.prepare_robotwin_h_tuning_20260917 import make_config, PARENT
from scripts.analysis.robotwin_parallel_eval_queue_20260917 import make_jobs as eval_jobs
from scripts.analysis.summarize_robotwin_h_dev_eval_20260917 import collect


def seed_value(tasks, phase):
    return dict(format='robotwin_expert_eval_seed_manifest_v1',status='frozen',
        task_config='demo_clean' if phase=='clean' else 'demo_randomized',
        episodes_per_task=10,selection_reads_policy_outputs=False,
        tasks={task:dict(accepted=[dict(episode_idx=i,seed=6100000+i,
                    instructions={'unseen':f'fixture instruction {task} {i}'}) for i in range(10)]) for task in tasks})


def test_seed_queue_coverage_protocol_and_frozen_consumer(tmp_path):
    with tarfile.open(BUNDLE/'source.tar') as archive:
        limits=yaml.safe_load(archive.extractfile('third_party/RoboTwin/task_config/_eval_step_limit.yml'))
        consumer=archive.extractfile('third_party/RoboTwin/script/eval_seed_manifest.py').read().decode()
    jobs=make_jobs(tmp_path,limits)
    assert len(jobs)==len({j['id'] for j in jobs})==100
    assert jobs==make_jobs(tmp_path,limits)
    namespace={}; exec(compile(consumer,'frozen_eval_seed_manifest.py','exec'),namespace)
    for phase in ('clean','random'):
        value=seed_value(limits,phase); path=tmp_path/f'{phase}.json'
        path.write_text(json.dumps(value))
        validate_seed_manifest(path,phase,list(limits),10)
        for task in limits:
            rows,_=namespace['load_task_records'](path,task_name=task,task_config=value['task_config'],
                expected_episodes=10,instruction_type='unseen')
            assert len(rows)==10 and rows[0]['instruction']==f'fixture instruction {task} 0'
    for job in jobs:
        command=job['command']
        assert command[command.index('--episodes')+1]=='10'
        assert command[command.index('--setup-replay-checks')+1]=='0'
        assert command[command.index('--instruction-seed')+1]=='42'
        assert command[command.index('--candidate-start')+1]==('6100000' if job['phase']=='clean' else '7100000')


def test_pending_preflight_never_substitutes_old_checkpoint(tmp_path):
    run=tmp_path/'run'; run.mkdir()
    cfg=make_config(yaml.safe_load(PARENT.read_text()),'e0_reference',tmp_path/'stage',run,6000,30000)
    (run/'config.yaml').write_text(yaml.safe_dump(cfg))
    seeds={phase:tmp_path/f'{phase}.json' for phase in ('clean','random')}
    report=prepare(run,tmp_path/'pending',seeds,10,allow_pending=True)
    assert not report['ready'] and report['final_step']==6000 and len(report['blockers'])==4
    assert not report['evaluation_started']
    with pytest.raises(FileNotFoundError,match='6000-step'):
        prepare(run,tmp_path/'strict',seeds,10)
    assert not (tmp_path/'strict').exists()


def test_dev_queue_exactly_1000_rollouts_without_inference_changes(tmp_path):
    from scripts.analysis.prepare_robotwin_imagewam_full50_eval_20260910 import phase_overrides
    with tarfile.open(BUNDLE/'source.tar') as archive:
        limits=yaml.safe_load(archive.extractfile('third_party/RoboTwin/task_config/_eval_step_limit.yml'))
    m=dict(tasks=list(limits),task_step_limits=limits,result_dirs={p:str(tmp_path/p) for p in ('clean','random')})
    m['command_overrides']={p:[a.replace('eval_num_episodes=100','eval_num_episodes=10')
        for a in phase_overrides(tmp_path,Path('/fixture/step_006000.pt'),list(limits),p,list(range(8)))]
        for p in ('clean','random')}
    jobs=eval_jobs(tmp_path,m)
    assert len(jobs)==100 and sum(j['episodes'] for j in jobs)==1000
    assert all('EVALUATION.replan_steps=16' in j['argv'] for j in jobs)


@pytest.mark.parametrize('trial',['e0_reference','e1_balanced','i1_matched'])
def test_complete_cpu_packet_with_small_checkpoint_fixture(tmp_path,trial):
    import torch
    run=tmp_path/'runs'/'fixture'/trial; run.mkdir(parents=True)
    cfg=make_config(yaml.safe_load(PARENT.read_text()),trial,tmp_path/'stage',run,6000,30000)
    (run/'config.yaml').write_text(yaml.safe_dump(cfg))
    (run/'dataset_stats.json').write_text('{}')
    weights=run/'checkpoints/weights'; weights.mkdir(parents=True)
    checkpoint=weights/'step_006000.pt'
    torch.save(dict(step=6000,mot={'mixtures.action.action_encoder.weight':torch.zeros(2,14)},
        proprio_encoder={'weight':torch.zeros(2,14)},
        geometric_effect_config=cfg['model'].get('geometric_effect')),checkpoint)
    (run/'completion.json').write_text(json.dumps(dict(step=6000,scheduler_horizon=30000,final_weights=str(checkpoint))))
    with tarfile.open(BUNDLE/'source.tar') as archive:
        tasks=list(yaml.safe_load(archive.extractfile('third_party/RoboTwin/task_config/_eval_step_limit.yml')))
    seeds={p:tmp_path/f'{p}.json' for p in ('clean','random')}
    for phase,path in seeds.items(): path.write_text(json.dumps(seed_value(tasks,phase)))
    packet=tmp_path/'packet'
    manifest=prepare(run,packet,seeds,10)
    assert manifest['ready'] and manifest['source']['step']==6000 and manifest['expected_rollouts']==1000
    assert len(eval_jobs(packet,manifest))==100
    for phase in seeds:
        resolved=yaml.safe_load((packet/f'{phase}_resolved.yaml').read_text())
        assert not resolved['model'].get('geometric_effect',{}).get('enabled')
        assert not resolved['model']['mask_enabled']
        assert resolved['model']['qwen_context_len']==128
        assert resolved['EVALUATION']['action_horizon']==resolved['EVALUATION']['replan_steps']==16
        assert resolved['EVALUATION']['num_inference_steps']==10


def test_summary_accepts_exact_panel_rejects_drift_and_missing(tmp_path):
    import hashlib
    packet=tmp_path/'packet'; packet.mkdir(); (packet/'assets').mkdir()
    queue=tmp_path/'queue'; queue.mkdir()
    checkpoint='/fixture/step_006000.pt'
    manifest=dict(tasks=['toy'],episodes_per_task_per_phase=10,training_seed=42,evaluation_seed=42,
        result_dirs={p:str(packet/p) for p in ('clean','random')},source=dict(checkpoint=checkpoint),limitations=[])
    ledger=dict(complete=True,jobs={})
    for phase in ('clean','random'):
        value=seed_value(['toy'],phase); source=packet/'assets'/f'{phase}_seed_manifest.json'
        source.write_text(json.dumps(value)); root=packet/phase/'toy'; root.mkdir(parents=True)
        fixed=value['tasks']['toy']['accepted']
        rows=[dict(episode_idx=i,seed=r['seed'],instruction=r['instructions']['unseen'],success=i<6) for i,r in enumerate(fixed)]
        (root/'episode_end_states.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        (root/f'_result_{phase}.txt').write_text('0.6\n')
        (root/'eval_seed_manifest_receipt.json').write_text(json.dumps(dict(sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            seeds=[r['seed'] for r in fixed],expert_check_replayed=False,fixed_seed_setup_failure_policy='fail_closed')))
        ledger['jobs'][f'{phase}__toy']=dict(status='complete',returncode=0,command=[f'ckpt={checkpoint}'])
    (packet/'manifest.json').write_text(json.dumps(manifest)); (queue/'ledger.json').write_text(json.dumps(ledger))
    report,rows=collect(packet,queue)
    assert report['overall']['clean']==dict(N=10,success=6,success_rate=.6) and len(rows)==20
    source=packet/'clean/toy/episode_end_states.jsonl'
    original=source.read_text(); source.write_text(original.replace('fixture instruction toy 0','wrong instruction'))
    with pytest.raises(ValueError,match='panel drift'): collect(packet,queue)
    source.write_text(original)
    ledger['complete']=False; (queue/'ledger.json').write_text(json.dumps(ledger))
    with pytest.raises(ValueError,match='Incomplete'): collect(packet,queue)
