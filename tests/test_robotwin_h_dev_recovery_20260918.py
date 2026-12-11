import ast
import copy
import hashlib
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import transforms3d as t3d
import yaml

from scripts.analysis.robotwin_fixed_task_init_20260918 import PATCHES, patch_new_packet
from scripts.analysis.prepare_robotwin_h_tuning_eval_20260917 import BUNDLE, prepare
from scripts.analysis.prepare_robotwin_h_tuning_20260917 import PARENT, make_config
from scripts.analysis import robotwin_parallel_eval_queue_20260917 as queue_module
from scripts.analysis.resume_robotwin_h_dev_eval_20260918 import (
    inspect_previous, prepare_recovery, check_recovery, remaining_jobs, run_recovery,
)
from scripts.analysis.summarize_robotwin_h_dev_eval_20260917 import collect

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def patched_tasks(tmp_path):
    simulator = tmp_path/'simulator'
    (simulator/'envs').mkdir(parents=True)
    with tarfile.open(BUNDLE/'source.tar') as archive:
        tasks = list(yaml.safe_load(archive.extractfile('third_party/RoboTwin/task_config/_eval_step_limit.yml')))
        before = {}
        for task in tasks:
            text = archive.extractfile(f'third_party/RoboTwin/envs/{task}.py').read().decode()
            before[task] = text
            (simulator/'envs'/f'{task}.py').write_text(text)
    report, diff = patch_new_packet(simulator, tasks)
    return simulator, before, report, diff


def test_exactly_three_setup_methods_change_and_all_50_audited(patched_tasks):
    simulator, before, report, diff = patched_tasks
    assert report['static_audit_tasks'] == 50 and report['after'] == {}
    assert set(report['before']) == set(PATCHES)
    for task, original in before.items():
        updated = (simulator/'envs'/f'{task}.py').read_text()
        if task not in PATCHES:
            assert updated == original
        else:
            def non_setup(text):
                cls = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef))
                return {f.name: ast.dump(f) for f in cls.body if isinstance(f, ast.FunctionDef) and f.name != 'setup_demo'}
            assert non_setup(updated) == non_setup(original)
    assert diff.count('--- before/') == 3


def task_fixture_class(original, updated, task):


    env = dict(np=np, t3d=t3d)
    for file, name, cls_type in [('action.py', 'ArmTag', ast.ClassDef),
                                 ('transforms.py', 'get_face_prod', ast.FunctionDef)]:
        tree = ast.parse((REPO/'third_party/RoboTwin/envs/utils'/file).read_text())
        node = next(n for n in tree.body if isinstance(n, cls_type) and n.name == name)
        exec(compile(ast.Module(body=[node], type_ignores=[]), file, 'exec'), env)
    class Base:
        def _init_task_env_(self, **kwargs):
            pass
    env['Base_Task'] = Base
    cls = next(n for n in ast.parse(updated).body if isinstance(n, ast.ClassDef))
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ('setup_demo', 'check_success')]
    old = next(n for n in ast.parse(original).body if isinstance(n, ast.ClassDef))
    play = copy.deepcopy(next(n for n in old.body if isinstance(n, ast.FunctionDef) and n.name == 'play_once'))
    play.name = 'expert_metadata'
    prefix = []
    for statement in play.body:
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
            break
        prefix.append(statement)
    play.body = prefix
    cls.body.append(play)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), task, 'exec'), env)
    return env[task]


@pytest.mark.parametrize('task', list(PATCHES))
def test_real_setup_matches_expert_metadata_without_rng_or_actions(patched_tasks, task):
    simulator, before, _, _ = patched_tasks
    cls = task_fixture_class(before[task], (simulator/'envs'/f'{task}.py').read_text(), task)
    policy, expert = cls(), cls()
    for sign in (-1, 1):
        pose = SimpleNamespace(p=np.array([sign*.2, 0., 1.]), q=np.array([1.,0.,0.,0.] if sign > 0 else [0.,0.,0.,1.]))
        target = np.array([sign*.2, 0., 1., 1.,0.,0.,0.])
        actor = SimpleNamespace(get_pose=lambda:pose, get_qlimits=lambda:np.array([[0.,1.]]),
            get_qpos=lambda:np.array([.8]), get_contact_point=lambda _:target,
            get_functional_point=lambda _:target)
        for obj in (policy, expert):
            obj.object = obj.laptop = obj.scale = obj.cabinet = actor
            obj.robot = SimpleNamespace(get_left_tcp_pose=lambda:target, get_right_tcp_pose=lambda:target,
                is_left_gripper_open=lambda:True, is_right_gripper_open=lambda:True)
            obj.is_left_gripper_open = obj.is_right_gripper_open = lambda:True
        rng = np.random.get_state()
        policy.setup_demo()
        expert.expert_metadata()
        assert policy.arm_tag == expert.arm_tag
        assert policy.arm_tag == ('left' if sign > 0 else 'right') if task == 'open_laptop' else policy.arm_tag == ('right' if sign > 0 else 'left')
        after = np.random.get_state()
        assert rng[0] == after[0] and np.array_equal(rng[1], after[1]) and rng[2:] == after[2:]
        if task == 'put_object_cabinet':
            assert policy.origin_z == expert.origin_z == 1.
            pose.p[2] += .05
        assert bool(policy.check_success()) == bool(expert.check_success()) == True

        if task == 'open_laptop':
            actor.get_qpos = lambda:np.array([.1])
        else:
            pose.p[0] += 1.
        assert not policy.check_success() and not expert.check_success()


def write_result(packet, manifest, phase, task, successes=4):
    source = packet/'assets'/f'{phase}_seed_manifest.json'
    records = json.loads(source.read_text())['tasks'][task]['accepted']
    directory = Path(manifest['result_dirs'][phase])/task
    directory.mkdir(parents=True, exist_ok=True)
    rows = [dict(episode_idx=i, seed=r['seed'], instruction=r['instructions']['unseen'],
                 success=i < successes, take_action_cnt=20) for i, r in enumerate(records)]
    (directory/'episode_end_states.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (directory/f'_result_{phase}.txt').write_text(str(successes/10)+'\n')
    (directory/'eval_seed_manifest_receipt.json').write_text(json.dumps(dict(
        sha256=hashlib.sha256(source.read_bytes()).hexdigest(),seeds=[r['seed'] for r in records],
        expert_check_replayed=False,fixed_seed_setup_failure_policy='fail_closed')))


@pytest.fixture
def previous(tmp_path):
    import torch
    run = tmp_path/'runs/fixture/i1'; run.mkdir(parents=True)
    cfg = make_config(yaml.safe_load(PARENT.read_text()), 'i1_matched', tmp_path/'stage', run, 6000, 30000)
    (run/'config.yaml').write_text(yaml.safe_dump(cfg))
    (run/'dataset_stats.json').write_text('{}')
    weights = run/'checkpoints/weights'; weights.mkdir(parents=True)
    ckpt = weights/'step_006000.pt'
    torch.save(dict(step=6000, mot={'mixtures.action.action_encoder.weight':torch.zeros(2,14)},
                    proprio_encoder={'weight':torch.zeros(2,14)}), ckpt)
    (run/'completion.json').write_text(json.dumps(dict(step=6000,scheduler_horizon=30000,final_weights=str(ckpt))))
    with tarfile.open(BUNDLE/'source.tar') as archive:
        tasks = list(yaml.safe_load(archive.extractfile('third_party/RoboTwin/task_config/_eval_step_limit.yml')))
    seeds = {p:tmp_path/f'{p}.json' for p in ('clean','random')}
    for phase, file in seeds.items():
        file.write_text(json.dumps(dict(format='robotwin_expert_eval_seed_manifest_v1',status='frozen',
            task_config='demo_clean' if phase=='clean' else 'demo_randomized',episodes_per_task=10,
            selection_reads_policy_outputs=False,tasks={t:dict(accepted=[dict(episode_idx=i,seed=6100000+i,
                instructions=dict(unseen=f'fixture {t} {i}')) for i in range(10)]) for t in tasks})))
    work = tmp_path/'previous'; packet = work/'evaluation'
    manifest = prepare(run, packet, seeds, 10)
    planned = {j['id']:j for j in queue_module.make_jobs(packet, manifest)}
    (work/'queue').mkdir()
    error_log = work/'queue/random__open_laptop.log'
    error_log.write_text("AttributeError: 'open_laptop' object has no attribute 'arm_tag'\n")
    kept = 'clean__adjust_bottle'
    jobs = {kept:dict(status='complete',returncode=0,command=planned[kept]['argv'],episodes=10),
            'random__open_laptop':dict(status='technical_error',returncode=1,log=str(error_log))}
    write_result(packet,manifest,'clean','adjust_bottle')
    (work/'queue/ledger.json').write_text(json.dumps(dict(jobs=jobs,not_started=sorted(set(planned)-set(jobs)))))
    return work


def test_recovery_retains_exact_results_and_refuses_overwrite(previous, tmp_path):
    old_packet = previous/'evaluation'
    old = json.loads((old_packet/'manifest.json').read_text())
    record = Path(old['result_dirs']['clean'])/'adjust_bottle/episode_end_states.jsonl'
    original = record.read_bytes()
    work = tmp_path/'recovery'
    report = prepare_recovery(previous, work)
    assert (report['retained_episodes'],report['remaining_episodes'],report['total_episodes']) == (10,990,1000)
    manifest = json.loads((work/'evaluation/manifest.json').read_text())
    jobs = remaining_jobs(work/'evaluation', manifest, manifest['recovery']['retained_jobs'])
    assert len(jobs) == 99 and 'clean__adjust_bottle' not in {j['id'] for j in jobs}
    assert all(j['task'] in PATCHES for j in jobs[:6])
    with pytest.raises(FileExistsError): prepare_recovery(previous,work)
    assert record.read_bytes() == original


def test_active_queue_and_partial_outcomes_block_replay(previous, tmp_path):
    path = previous/'queue/ledger.json'; original = path.read_text(); ledger = json.loads(original)
    ledger['jobs']['random__open_laptop']['status'] = 'running'
    path.write_text(json.dumps(ledger))
    with pytest.raises(ValueError,match='active'): inspect_previous(previous)
    path.write_text(original)
    m = json.loads((previous/'evaluation/manifest.json').read_text())
    partial = Path(m['result_dirs']['random'])/'open_laptop/episode_end_states.jsonl'
    partial.parent.mkdir(parents=True); partial.write_text('{"success":false}\n')
    with pytest.raises(ValueError,match='has outcomes'): inspect_previous(previous)


def test_cpu_queue_mock_merges_retained_and_new_without_rerun(previous,tmp_path,monkeypatch):
    work = tmp_path/'recovery'; prepare_recovery(previous,work)
    packet = work/'evaluation'; manifest = json.loads((packet/'manifest.json').read_text())
    old_result = Path(manifest['result_dirs']['clean'])/'adjust_bottle/episode_end_states.jsonl'
    before = old_result.read_bytes(); launched = []
    class CPUFixtureProcess:
        pid = 12345
        def __init__(self, command, **kwargs):
            args = dict(v.split('=',1) for v in command if '=' in v)
            task = args['EVALUATION.task_name']; phase = 'clean' if args['EVALUATION.task_config']=='demo_clean' else 'random'
            launched.append(f'{phase}__{task}')
            write_result(packet,manifest,phase,task)
        def poll(self):
            return 0
    monkeypatch.setattr(queue_module.subprocess,'Popen',CPUFixtureProcess)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0')  
    run_recovery(work,['0'])
    assert len(launched) == len(set(launched)) == 99
    assert 'clean__adjust_bottle' not in launched and old_result.read_bytes() == before
    report, rows = collect(packet,work/'queue')
    assert len(rows) == 1000 and report['overall']['clean']['N'] == 500
    assert report['overall']['random']['N'] == 500
    with pytest.raises(FileExistsError,match='already claimed'): check_recovery(work)
