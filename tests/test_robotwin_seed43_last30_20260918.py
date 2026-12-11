import json
from pathlib import Path

import pytest
import yaml

from scripts.analysis.prepare_robotwin_seed43_last30_4x8h100_20260918 import (
    partition,projected_hours,check,summarize,RESULT_SOURCE_POLICY,
)


def test_two_disjoint_15_task_groups_are_deterministic():
    tasks=[f't{i:02}' for i in range(30)]
    hours={'imagewam':dict(zip(tasks,range(1,31))),'effectwam':dict(zip(tasks,range(31,61)))}
    groups=partition(tasks,hours)
    assert groups==partition(tasks,hours)
    assert len(groups['a'])==len(groups['b'])==15
    assert not set(groups['a'])&set(groups['b'])
    assert set(groups['a'])|set(groups['b'])==set(tasks)
    assert projected_hours(groups['a'],hours['imagewam'])>=max(hours['imagewam'][t] for t in groups['a'])
    with pytest.raises(ValueError):partition(tasks[:-1],hours)
    with pytest.raises(ValueError):partition(tasks[:-1]+[tasks[0]],hours)


@pytest.fixture
def prepared(tmp_path):
    tasks=[f't{i}' for i in range(15)]
    packet=tmp_path/'imagewam_a/evaluation';packet.mkdir(parents=True)
    result=packet/'results';result.mkdir()
    source={'imagewam':'/original/imagewam','effectwam':'/original/effectwam'}
    plan=dict(jobs={'imagewam_a':dict(packet=str(packet),method='imagewam',tasks=tasks)},
        last30=[f't{i}' for i in range(30)],original_packets=source)
    (tmp_path/'plan.json').write_text(json.dumps(plan))
    (tmp_path/'handoff.json').write_text(json.dumps(dict(dispatch_released={'imagewam':False},
        tasks=plan['last30'],source_packets=source)))
    manifest=dict(tasks=tasks,evaluation_seed=43,training_seed=42,source=dict(step=30000,checkpoint='/weights/step_030000.pt'),
        expected_rollouts=1500,command_overrides={'random':[]},result_dirs={'random':str(result)},shard_id='imagewam_a')
    (packet/'manifest.json').write_text(json.dumps(manifest))
    cfg=dict(seed=43,EVALUATION=dict(task_config='demo_randomized',eval_num_episodes=100,
        action_horizon=16,replan_steps=16,num_inference_steps=10,skip_get_obs_within_replan=False,eval_seed_manifest=None))
    (packet/'random_resolved.yaml').write_text(yaml.safe_dump(cfg))
    return tmp_path,packet,manifest


def test_preflight_does_not_release_handoff_and_eval_refuses(prepared):
    root,packet,m=prepared
    r=check(root,'imagewam_a');assert r['cpu_ready'] and not r['submission_ready']
    with pytest.raises(RuntimeError,match='handoff NOT complete'):check(root,'imagewam_a',True)
    assert not (packet/'execution_claim.json').exists()
    handoff=json.loads((root/'handoff.json').read_text());handoff['dispatch_released']['imagewam']=True
    (root/'handoff.json').write_text(json.dumps(handoff))
    assert check(root,'imagewam_a',True)['submission_ready']
    (packet/'execution_claim.json').write_text('{}')
    with pytest.raises(FileExistsError):check(root,'imagewam_a',True)


def test_changed_replan_is_not_a_scheduling_change(prepared):
    root,packet,m=prepared
    p=packet/'random_resolved.yaml';c=yaml.safe_load(p.read_text());c['EVALUATION']['replan_steps']=8
    p.write_text(yaml.safe_dump(c))
    with pytest.raises(ValueError,match='protocol changed'):check(root,'imagewam_a')


def test_explicit_duplicate_permission_does_not_claim_handoff(prepared):
    root,packet,m=prepared
    p=root/'handoff.json';h=json.loads(p.read_text())
    h.update(duplicate_computation_authorized=True,result_source_policy=RESULT_SOURCE_POLICY)
    p.write_text(json.dumps(h))
    r=check(root,'imagewam_a',True)
    assert r['submission_ready'] and r['duplicate_computation_authorized']
    assert not r['handoff_ready'] and not r['gpu_work_started']
    assert r['result_source_policy']['last30']=='new_shards_only'
    assert not (packet/'execution_claim.json').exists()
    (packet/'execution_claim.json').write_text('{}')
    with pytest.raises(FileExistsError):check(root,'imagewam_a',True)


def test_duplicate_permission_requires_fixed_result_sources(prepared):
    root,packet,m=prepared
    p=root/'handoff.json';h=json.loads(p.read_text());h['duplicate_computation_authorized']=True
    p.write_text(json.dumps(h))
    with pytest.raises(ValueError,match='result-source policy'):check(root,'imagewam_a',True)


def test_duplicate_permission_still_requires_matching_task_identity(prepared):
    root,packet,m=prepared
    p=root/'handoff.json';h=json.loads(p.read_text())
    h.update(duplicate_computation_authorized=True,result_source_policy=RESULT_SOURCE_POLICY)
    h['tasks']=h['tasks'][:-1]
    p.write_text(json.dumps(h))
    with pytest.raises(ValueError,match='identity differs'):check(root,'imagewam_a',True)


def test_summary_is_1500_not_full50(prepared):
    root,packet,m=prepared;d=Path(m['result_dirs']['random'])
    (d/'failed_tasks.txt').write_text('')
    summary=dict(phases=['random'],contract=dict(checkpoint=m['source']['checkpoint'],seed=43,
        eval_num_episodes=100,instruction_type='unseen',action_horizon=16,replan_steps=16,
        num_inference_steps=10,robotwin_camera_layout='compact_288x256',eval_seed_manifest=None,
        task_configs={'random':'demo_randomized'}),
        per_task=[dict(task_name=t,random_success_rate=.5) for t in m['tasks']])
    (d/'summary.json').write_text(json.dumps(summary))
    for t in m['tasks']:
        (d/t).mkdir()
        rows=[dict(episode_idx=i,seed=4400000+i,instruction='task instruction',success=i<50) for i in range(100)]
        (d/t/'episode_end_states.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    r=summarize(packet)
    assert r['N']==1500 and r['success']==750 and r['full50_result'] is False
    with pytest.raises(FileExistsError):summarize(packet)


def test_launch_gate_precedes_gpu_runtime():
    repo=Path(__file__).resolve().parents[1]
    source=(repo/'scripts/flux2/run_eval_robotwin_seed43_last30_common_8h100_20260918.sh').read_text()
    assert source.index('check-launch')<source.index('source "$REPO/scripts/flux2/robotwin_h_dev_runtime_20260917.sh"')
    assert source.index('if [[ "$MODE" == preflight ]]')<source.index('check-launch')
