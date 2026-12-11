"""CPU tests: no torch model, simulator imports, rendering or GPU queries."""
import ast
from collections import deque
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.analysis import robotwin_replan_pilot_20260915 as pilot
from scripts.analysis import robotwin_replan_observer_20260915 as observer


def test_exact_panel_and_budget():
    assert len(pilot.TASKS) == len(set(pilot.TASKS)) == 5
    assert len(pilot.ARMS) == 4
    assert sum(x[1] for x in pilot.PHASES.values()) * len(pilot.TASKS) * len(pilot.ARMS) == 300
    assert pilot.PHASES['random'][2] != pilot.PHASES['clean'][2]
    assert pilot.INSTRUCTION_SELECTION_SEED != 42


def test_overrides_change_exactly_one_inference_key():
    parent = ['EVALUATION.action_horizon=16', 'EVALUATION.replan_steps=16', 'EVALUATION.num_inference_steps=10', 'seed=42']
    child = pilot.update_overrides(parent, {'EVALUATION.replan_steps': 8})
    assert [x for x,y in zip(parent,child) if x!=y] == ['EVALUATION.replan_steps=16']
    assert parent[1] == 'EVALUATION.replan_steps=16'


def test_frozen_queue_keeps_predictions_but_changes_execution_length():
    path = pilot.REFERENCES['imagewam'] / 'code/experiments/robotwin/imagewam_policy/deploy_policy.py'
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name=='WorldActionRobotWinPolicy')
    methods = [copy.deepcopy(n) for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in ('_fill_action_queue','should_request_observation','step')]
    for node in methods:
        node.returns = None
        for arg in node.args.args:
            arg.annotation = None
    module = ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[]))
    ns = {'np':np}
    exec(compile(module, str(path), 'exec'), ns)
    actions = np.arange(16*14, dtype=np.float32).reshape(16,14)
    records = []
    for replan in (16,8):
        calls=[]
        policy=SimpleNamespace(replan_steps=replan,pending_actions=deque(),timing_enabled=False,step_count=0)
        policy._infer_action_chunk=lambda **kw: (calls.append(kw),actions.copy())[1]
        policy._fill_action_queue=lambda **kw: ns['_fill_action_queue'](policy,**kw)
        env=SimpleNamespace(get_instruction=lambda:'fixed instruction',take_action=lambda a,action_type: records.append((replan,a.copy(),action_type)))
        observation={'sentinel':'same input'}
        for _ in range(replan):
            ns['step'](policy,env,observation)
        assert len(calls)==1 and calls[0]['observation'] is observation
        assert policy.step_count==replan and ns['should_request_observation'](policy)
    np.testing.assert_array_equal([r[1] for r in records if r[0]==16][:8], [r[1] for r in records if r[0]==8])
    assert all(row[2]=='qpos' for row in records)


def test_instrumentation_is_only_logging_around_existing_evaluator():
    source=(pilot.REFERENCES['imagewam']/'code/third_party/RoboTwin/script/eval_policy.py').read_text()
    patched=pilot.patch_observer(source)
    class Strip(ast.NodeTransformer):
        def visit_ImportFrom(self,node):
            return None if node.module=='replan_pilot_observer' else node
        def visit_Expr(self,node):
            if isinstance(node.value,ast.Call) and getattr(node.value.func,'id',None)=='episode_begin': return None
            return node
        def visit_If(self,node):
            if len(node.body)==1 and isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Call) and getattr(node.body[0].value.func,'id',None)=='observe_start': return None
            return self.generic_visit(node)
        def visit_Assign(self,node):
            if isinstance(node.value,ast.Call) and getattr(node.value.func,'id',None)=='finish_record': return None
            return node
    assert ast.dump(Strip().visit(ast.parse(patched)))==ast.dump(ast.parse(source))
    with pytest.raises(ValueError): pilot.patch_observer('unexpected evaluator')


def test_budget_duplicate_limit_and_persistence(tmp_path):
    path=tmp_path/'budget.json'
    pilot.write_json(path,dict(policy_reserved=0,policy_limit=2,jobs={}))
    budget=pilot.Budget(path)
    budget.reserve('first',2,['python','not-executed'])
    assert pilot.load(path)['policy_reserved']==2
    with pytest.raises(RuntimeError,match='Duplicate'): budget.reserve('first',0,[])
    with pytest.raises(RuntimeError,match='budget'): budget.reserve('next',1,[])
    budget.finish('first',status='technical_error')
    assert pilot.load(path)['policy_reserved']==2


def observation():
    return {'observation':{camera:{'rgb':np.zeros((4,5,3),np.uint8)} for camera in ('head_camera','left_camera','right_camera')},
            'joint_action':{'vector':np.zeros(14,np.float32)}}


@pytest.mark.parametrize('field', ['seed','instruction','episode_idx','rgb','proprio'])
def test_mismatch_rejected(field):
    obs=observation()
    expected=observer.initial_identity(obs,seed=5,episode_idx=0,instruction='same')
    actual=copy.deepcopy(expected)
    if field=='rgb': actual['cameras']['head_camera']['sha256']='different'
    elif field=='proprio': actual['proprio']['sha256']='different'
    else: actual[field]='different'
    with pytest.raises(ValueError,match='mismatch'): observer.require_same_start(actual,expected)


def test_observer_no_rng_or_prediction_changes(tmp_path,monkeypatch):
    monkeypatch.setenv('ROBOTWIN_REPLAN_PILOT_CONTEXT',json.dumps({'episodes':2}))
    monkeypatch.delenv('ROBOTWIN_REPLAN_REFERENCE_STARTS',raising=False)
    obs=observation(); predicted=np.ones((16,14),np.float32)
    model=SimpleNamespace(_infer_action_chunk=lambda **kw:predicted,replan_steps=8,action_horizon=16,num_inference_steps=10,step_count=8)
    env=SimpleNamespace(get_instruction=lambda:'same')
    path=tmp_path/'episode_end_states.jsonl'
    np.random.seed(42); state=np.random.get_state()
    observer.episode_begin(path,0,5)
    observer.observe_start(env,obs,model,path,0,5)
    assert model._infer_action_chunk(observation=obs,instruction='same') is predicted
    record=observer.finish_record({},model)
    assert record['replan_pilot']['inference_calls']==1
    after=np.random.get_state()
    assert state[0]==after[0] and np.array_equal(state[1],after[1]) and state[2:]==after[2:]
    with pytest.raises(RuntimeError): observer.episode_begin(path,0,5)


def test_observer_mismatch_before_policy_query(tmp_path,monkeypatch):
    reference=tmp_path/'reference.jsonl'
    obs=observation()
    observer.append(reference,observer.initial_identity(obs,seed=1,episode_idx=0,instruction='same'))
    monkeypatch.setenv('ROBOTWIN_REPLAN_REFERENCE_STARTS',str(reference))
    model=SimpleNamespace(_infer_action_chunk=lambda **kw:pytest.fail('No policy inference allowed'))
    with pytest.raises(ValueError,match='mismatch'):
        observer.observe_start(SimpleNamespace(get_instruction=lambda:'wrong'),obs,model,tmp_path/'out.jsonl',0,1)


def test_prepare_refuses_existing_directory(tmp_path):
    with pytest.raises(FileExistsError): pilot.prepare(tmp_path)


def make_arm(directory,replan=8):
    directory.mkdir(parents=True)
    expected=[dict(seed=123,instructions={'unseen':'task'})]
    identity=observer.initial_identity(observation(),seed=123,episode_idx=0,instruction='task')
    observer.append(directory/'initial_observations.jsonl',identity)
    observer.append(directory/'policy_episode_starts.jsonl',dict(episode_idx=0,seed=123))
    row=dict(episode_idx=0,seed=123,instruction='task',success=False,take_action_cnt=16,step_lim=16,
             replan_pilot=dict(replan_steps=replan,action_horizon=16,num_inference_steps=10,policy_steps=16,inference_calls=16//replan))
    observer.append(directory/'episode_end_states.jsonl',row)
    (directory/'_result_random.txt').write_text('Header\n0.0\n')
    return expected,row


def test_results_pairing_counts_and_failures(tmp_path):
    directory=tmp_path/'random-imagewam-r8'/'task'
    expected,row=make_arm(directory)
    assert pilot.check_arm(directory,expected,8)[0]['success'] is False
    row['take_action_cnt']=15
    (directory/'episode_end_states.jsonl').write_text(json.dumps(row)+'\n')
    with pytest.raises(ValueError,match='Technical'): pilot.check_arm(directory,expected,8)


def test_duplicate_result_rejected(tmp_path):
    directory=tmp_path/'random-imagewam-r8'/'task'
    expected,row=make_arm(directory)
    observer.append(directory/'episode_end_states.jsonl',row)
    with pytest.raises(ValueError,match='Incomplete or duplicate'): pilot.check_arm(directory,expected,8)


def test_summary_four_arm_interaction_and_partial_not_padded(tmp_path,monkeypatch):
    task=pilot.TASKS[0]
    manifest={'sources':{m:{'checkpoint':f'/tmp/runs/{m}/trial/checkpoints/weights/step_030000.pt'} for m in pilot.REFERENCES}}
    pilot.write_json(tmp_path/'manifest.json',manifest)
    jobs={}
    shard,_=pilot.seed_paths(tmp_path,'random',task)
    shard.parent.mkdir(parents=True)
    pilot.write_json(shard,{'accepted':[dict(seed=123,instructions={'unseen':'task'})]})
    for method,replan in pilot.ARMS:
        directory=pilot.result_dir(tmp_path,manifest,method,replan,'random',task)
        _,row=make_arm(directory,replan)
        row['success']=(method=='effectwam' and replan==8)
        row['replan_pilot'].update(inference_seconds=1.0,rollout_wall_seconds=2.0)
        (directory/'episode_end_states.jsonl').write_text(json.dumps(row)+'\n')
        (directory/'_result_random.txt').write_text(f"{float(row['success'])}\n")
        jobs[f'random-{task}-{method}-r{replan}']={'status':'complete'}
    pilot.write_json(tmp_path/'budget_ledger.json',dict(policy_reserved=4,jobs=jobs))
    report=pilot.summarize(tmp_path,tmp_path/'summary')
    assert report['complete'] is False and report['completed_matched_units']==1
    assert len(report['rows'])==4
    assert report['overall'][-1]['delta_pp']==100
    jobs[f'random-{task}-effectwam-r8']['status']='technical_error'
    (tmp_path/'budget_ledger.json').write_text(json.dumps(dict(policy_reserved=4,jobs=jobs)))
    partial=pilot.summarize(tmp_path)
    assert partial['rows']==[] and partial['completed_matched_units']==0


def test_runtime_starts_rejected_before_gpu_access(tmp_path,monkeypatch):
    pilot.write_json(tmp_path/'manifest.json',{})
    pilot.write_json(tmp_path/'run_started.json',{'existing':True})
    monkeypatch.setattr(pilot.subprocess,'run',lambda *a,**kw:pytest.fail('No GPU check/launch for repeated run'))
    with pytest.raises(FileExistsError): pilot.run(tmp_path,['0'])
