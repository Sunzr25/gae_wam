import ast
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

import pytest

from scripts.analysis.robotwin_fixed_panel_progress_20260918 import PanelProgress, POLICY, patch_packet
from scripts.analysis.resume_robotwin_h_dev_unstable_20260918 import (
    prepare_recovery, check_recovery, run_recovery, fixed_records,
)
from scripts.analysis.prepare_robotwin_h_tuning_eval_20260917 import BUNDLE
from scripts.analysis import robotwin_parallel_eval_queue_20260917 as queue_module
from test_robotwin_h_dev_recovery_20260918 import previous, write_result


class UnStableError(Exception):
    pass


def records(n=4):
    return [dict(episode_idx=i,seed=7100001+i,instruction=f'instruction {i}') for i in range(n)]


def write_rows(path,rows):
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))


def valid(i,success=True):
    return dict(**records()[i],success=success)


@pytest.fixture
def patched(tmp_path):
    packet=tmp_path/'packet'
    target=packet/'code/third_party/RoboTwin/script/eval_policy.py'
    target.parent.mkdir(parents=True)
    (packet/'code/scripts/analysis').mkdir(parents=True)
    with tarfile.open(BUNDLE/'source.tar') as archive:
        target.write_bytes(archive.extractfile('third_party/RoboTwin/script/eval_policy.py').read())
        base=packet/'code/third_party/RoboTwin/envs/_base_task.py';base.parent.mkdir()
        base.write_bytes(archive.extractfile('third_party/RoboTwin/envs/_base_task.py').read())
    patch_packet(packet)
    return target


def test_real_clutter_function_no_longer_leaks_reset_history(patched):
    base=patched.parent.parent/'envs/_base_task.py'
    def bounds_probe(text):
        cls=next(n for n in ast.parse(text).body if isinstance(n,ast.ClassDef))
        fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='get_cluttered_table')
        prefix=[]
        for statement in fn.body:
            if isinstance(statement,ast.If):break
            prefix.append(statement)
        fn.body=prefix+ast.parse('return tuple(xlim), tuple(ylim), tuple(zlim)').body
        ns={};exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'bounds','exec'),ns)
        return ns['get_cluttered_table']
    with tarfile.open(BUNDLE/'source.tar') as archive:
        old=bounds_probe(archive.extractfile('third_party/RoboTwin/envs/_base_task.py').read().decode())
    fixed=bounds_probe(base.read_text());task=SimpleNamespace(table_xy_bias=[.3,0])
    first=old(task);second=old(task)
    assert second[0][0]==pytest.approx(first[0][0]+.3)
    assert fixed(task)==first
    for _ in range(20):assert fixed(task)==first
    caller_x=[-.59,.59];fixed(task,xlim=caller_x);assert caller_x==[-.59,.59]

    zero=SimpleNamespace(table_xy_bias=[0,0])
    assert fixed(zero)[0]==(-.59,.59)


def run_real_loop(patched,tmp_path,prior=False,unstable=(1,),unexpected=False,cleanup=False):
    directory=tmp_path/'results';directory.mkdir()
    if prior:
        write_rows(directory/'episode_end_states.jsonl',[valid(0)])
    setup=[];actions=[]
    class Task:
        eval_video_path=None
        render_freq=0
        def setup_demo(self,now_ep_num,seed,**kwargs):
            setup.append((now_ep_num,seed));self.seed=seed
            if now_ep_num in unstable:
                if unexpected: raise ValueError('unexpected asset problem')
                raise UnStableError('unstable objects: garbage')
            self.take_action_cnt=0;self.step_lim=1;self.eval_success=False
        def set_instruction(self,instruction): self.instruction=instruction
        def get_obs(self): return {}
        def close_env(self,**kwargs):
            if cleanup: raise RuntimeError('cleanup failed')
    def evaluate(task,model,observation):
        actions.append(task.seed);task.take_action_cnt+=1
        task.eval_success=task.seed%2==1
    def append(path,row):
        with open(path,'a') as handle: handle.write(json.dumps(row)+'\n')
    env=dict(Path=Path,PanelProgress=PanelProgress,UnStableError=UnStableError,
        eval_function_decorator=lambda policy,name:evaluate if name=='eval' else lambda model:None,
        _collect_episode_end_state=lambda task,**kw:dict(episode_idx=kw['episode_idx'],
            seed=kw['seed'],success=kw['success'],instruction=task.instruction),
        _append_episode_end_state=append)
    node=next(n for n in ast.parse(patched.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='eval_policy')
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(patched),'exec'),env)
    result=env['eval_policy']('fixture',Task(),dict(policy_name='fixture',clear_cache_freq=5,
        render_freq=0,task_config='demo_randomized',task_name='fixture',ckpt_setting='fixture',
        eval_episode_state_path=str(directory/'episode_end_states.jsonl')),SimpleNamespace(),
        7100001,test_num=4,fixed_seed_records=records())
    return directory,setup,actions,result


def test_actual_evaluator_loop_preserves_partial_and_continues_unstable(patched,tmp_path):
    directory,setup,actions,result=run_real_loop(patched,tmp_path,prior=True)
    assert setup==[(1,7100002),(2,7100003),(3,7100004)]
    assert actions==[7100003,7100004]
    panel=PanelProgress(directory,records());r=panel.finish(write=False)
    assert (r['valid'],r['technical_missing'],r['successes'])==(3,1,2)
    assert r['full_panel_success_rate'] is None and r['valid_only_success_rate']==2/3
    assert result[1]==2 and panel.valid[0]==valid(0)
    assert panel.errors[1]['success'] is None


def test_all_unstable_is_not_zero_percent_policy_failure(patched,tmp_path):
    directory,setup,actions,result=run_real_loop(patched,tmp_path,unstable=(0,1,2,3))
    r=PanelProgress(directory,records()).finish(write=False)
    assert len(setup)==4 and not actions
    assert r['valid']==0 and r['technical_missing']==4
    assert r['valid_only_success_rate'] is None and r['full_panel_success_rate'] is None


@pytest.mark.parametrize('kwargs,error', [({'unexpected':True},ValueError),({'cleanup':True},RuntimeError)])
def test_other_errors_remain_fatal(patched,tmp_path,kwargs,error):
    with pytest.raises(error): run_real_loop(patched,tmp_path,prior=True,**kwargs)


def test_duplicates_identity_and_missing_denominator_rejected(tmp_path):
    panel=PanelProgress(tmp_path,records());panel.add_valid(valid(0))
    with pytest.raises(ValueError,match='Duplicate'):panel.add_valid(valid(0))
    with pytest.raises(ValueError,match='drift'):panel.add_valid(dict(valid(1),seed=8))
    with pytest.raises(ValueError,match='Unaccounted'):panel.finish()
    with pytest.raises(ValueError,match='boolean'):panel.add_valid(dict(valid(1),success=None))


@pytest.fixture
def stopped(previous):
    packet=previous/'evaluation';manifest=json.loads((packet/'manifest.json').read_text())
    source=packet/'assets/random_seed_manifest.json'
    m=json.loads(source.read_text())
    for i,r in enumerate(m['tasks']['dump_bin_bigbin']['accepted']):r['seed']=7100001+i
    source.write_text(json.dumps(m))
    write_result(packet,manifest,'random','dump_bin_bigbin')
    directory=Path(manifest['result_dirs']['random'])/'dump_bin_bigbin'
    rows=(directory/'episode_end_states.jsonl').read_text().splitlines()
    (directory/'episode_end_states.jsonl').write_text(rows[0]+'\n')
    (directory/'_result_random.txt').unlink()
    ledger=json.loads((previous/'queue/ledger.json').read_text())
    del ledger['jobs']['random__open_laptop']
    log=previous/'queue/random__dump_bin_bigbin.log'
    log.write_text('TASK_ENV.setup_demo\nenvs.utils.create_actor.UnStableError: '
        'Objects is unstable in seed(7100002), unstable objects: garbage, garbage, garbage\n')
    planned={j['id']:j for j in queue_module.make_jobs(packet,manifest)}
    ledger['jobs']['random__dump_bin_bigbin']=dict(status='technical_error',returncode=1,
        log=str(log),command=planned['random__dump_bin_bigbin']['argv'])
    ledger['not_started']=sorted(set(planned)-set(ledger['jobs']))
    (previous/'queue/ledger.json').write_text(json.dumps(ledger))
    return previous


def test_cpu_queue_r2_preserves_valid_errors_and_continues_all_jobs(stopped,tmp_path,monkeypatch):
    work=tmp_path/'r2';report=prepare_recovery(stopped,work)
    assert report['retained_valid_episodes']==10 and report['new_episode_attempts']==990
    packet=work/'evaluation';m=json.loads((packet/'manifest.json').read_text())
    launched=[]
    class Process:
        pid=1234
        def __init__(self,command,**kwargs):
            args=dict(a.split('=',1) for a in command if '=' in a)
            task=args['EVALUATION.task_name'];phase='clean' if args['EVALUATION.task_config']=='demo_clean' else 'random'
            directory=Path(m['result_dirs'][phase])/task;directory.mkdir(parents=True,exist_ok=True)
            rs=fixed_records(packet,phase,task)
            panel=PanelProgress(directory,rs)
            for i,r in enumerate(rs):
                if panel.has(i):continue
                launched.append((phase,task,i))
                if phase=='random' and ((task=='adjust_bottle' and i==3) or (task=='dump_bin_bigbin' and i==1)):
                    panel.unstable(i,UnStableError('fixture unstable'))
                else:
                    row=dict(r,success=i%2==0);panel.add_valid(row)
                    with (directory/'episode_end_states.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            import hashlib
            (directory/'eval_seed_manifest_receipt.json').write_text(json.dumps(dict(
                sha256=hashlib.sha256((packet/'assets'/f'{phase}_seed_manifest.json').read_bytes()).hexdigest(),
                seeds=[r['seed'] for r in rs],expert_check_replayed=False,fixed_seed_setup_failure_policy=POLICY)))
            r=panel.finish()
            if not r['technical_missing']:(directory/f'_result_{phase}.txt').write_text(str(r['full_panel_success_rate']))
        def poll(self):return 0
    monkeypatch.setattr(queue_module.subprocess,'Popen',Process)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0')  
    summary=run_recovery(work,['0'])
    assert len(launched)==990 and len(set(launched))==990
    assert ('random','dump_bin_bigbin',0) in launched  
    assert ('random','dump_bin_bigbin',1) in launched
    assert summary['clean']['valid']==500
    assert summary['random']['valid']==498 and summary['random']['technical_missing']==2
    assert summary['random']['full_panel_success_rate'] is None
    with pytest.raises(FileExistsError):check_recovery(work)


def test_r2_wont_overwrite_or_modify_existing_results(stopped,tmp_path):
    source=stopped/'evaluation/manifest.json';before=source.read_bytes()
    work=tmp_path/'r2';prepare_recovery(stopped,work)
    with pytest.raises(FileExistsError):prepare_recovery(stopped,work)
    assert source.read_bytes()==before
