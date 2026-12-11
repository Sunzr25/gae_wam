from pathlib import Path

import pytest
import yaml

from scripts.analysis import grounding_only_eval_seeds42_43_44_20260907 as ev


@pytest.fixture(scope='module')
def specs():
    return ev.build_specs()


def test_six_cases_fixed_checkpoint_and_total(specs):
    assert len(specs) == 6
    assert sum(s['rollouts'] for s in specs) == 33090
    assert {s['checkpoint'] for s in specs} == {str(ev.CHECKPOINT)}
    assert {s['evaluation_seed'] for s in specs} == {42,43,44}
    assert all(s['training_seed'] == 42 for s in specs)
    assert len({s['result_dir'] for s in specs}) == 6
    for s in specs:
        assert (s['tasks'],s['trials_per_task']) == ((40,25) if s['benchmark']=='standard' else (10030,1))
        c=s['resolved_config']
        assert c['model']['qwen_context_len']==512
        assert not c['model'].get('mask_enabled',False)
        assert not c['model'].get('geometric_effect',{}).get('enabled',False)
        assert c['EVALUATION']['action_horizon']==16 and c['EVALUATION']['replan_steps']==12
        assert c['EVALUATION']['num_inference_steps']==10
        assert c['MULTIRUN']['num_gpus']==8 and c['MULTIRUN']['max_tasks_per_gpu']==1


@pytest.mark.parametrize('seed', ['42','43','44'])
def test_seed_selection_never_adds_parent_rollouts(specs,seed):
    sub=ev.select_specs(specs,seed,'both')
    assert len(sub)==2 and sum(s['rollouts'] for s in sub)==11030
    assert all('grounding-only' in s['checkpoint'] for s in sub)


def test_plan_is_repeatable_and_command_has_real_fingerprint(specs):
    assert ev.build_specs()==specs
    for s in specs:
        cmd=ev.command(s,Path('/tmp/test-frozen-code'),'sha256-sampled-v1:toy')
        assert 'PENDING_FINAL_CHECKPOINT' not in ' '.join(cmd)
        assert 'scripts/train.py' not in ' '.join(cmd)
        assert f'seed={s["evaluation_seed"]}' in cmd
        assert any(x.startswith('MULTIRUN.task_file=/tmp/test-frozen-code/') for x in cmd)


def test_absent_final_checkpoint_blocks(tmp_path):
    assert len(ev.checkpoint_blockers(tmp_path))==4


def prepare_run(root):
    config=yaml.safe_load((ev.REPO/'configs/standalone/libero_geoeffect_grounding_only_e10_seed42.yaml').read_text())
    (root/'config.yaml').write_text(yaml.safe_dump(config))
    stats=ev.REPO/ev.CACHE_REL/'mother_dataset_stats.json'
    (root/'dataset_stats.json').write_text(stats.read_text())
    (root/'checkpoints/weights').mkdir(parents=True)
    (root/'checkpoints/weights/step_034720.pt').write_bytes(b'toy-file-not-loaded')
    (root/'logs').mkdir()
    (root/'logs/train.log').write_text(f'Training complete: {root}/checkpoints/weights/step_034720.pt\n')
    return config


def test_completed_recipe_gate_without_loading_4b(tmp_path):
    prepare_run(tmp_path)
    assert ev.checkpoint_blockers(tmp_path)==[]


@pytest.mark.parametrize('drift',['intermediate','marker','agreement','teacher','qwen','norm'])
def test_readiness_rejects_wrong_or_unfinished_run(tmp_path,drift):
    c=prepare_run(tmp_path)
    if drift=='intermediate': (tmp_path/'checkpoints/weights/step_034720.pt').rename(tmp_path/'checkpoints/weights/step_001000.pt')
    elif drift=='marker': (tmp_path/'logs/train.log').write_text('training in progress')
    elif drift=='agreement': c['model']['geometric_effect']['alignment']['agreement_weight']=.5
    elif drift=='teacher': c['model']['geometric_effect']['teacher']['enable_3d']=False
    elif drift=='qwen': c['model']['qwen_context_len']=128
    elif drift=='norm': (tmp_path/'dataset_stats.json').write_text('{}')
    (tmp_path/'config.yaml').write_text(yaml.safe_dump(c))
    assert ev.checkpoint_blockers(tmp_path)


@pytest.mark.parametrize('benchmark',['standard','plus'])
def test_private_environment_and_benchmark_switch(specs,tmp_path,monkeypatch,benchmark):
    monkeypatch.setenv('SESSION_NAME','somebody-elses-task')
    monkeypatch.setenv('TMUX','/tmp/somebody-elses-socket,123,0')
    monkeypatch.setenv('TMUX_PANE','%3')
    monkeypatch.setenv('PYTHONPATH','/wrong/libero')
    s=next(s for s in specs if s['benchmark']==benchmark)
    env=ev.runtime_environment(s,tmp_path/'code',tmp_path/'cache')
    assert 'SESSION_NAME' not in env
    assert 'TMUX' not in env and 'TMUX_PANE' not in env
    assert '/wrong/libero' not in env['PYTHONPATH']
    assert env['WORKER_PYTHONPATH']==env['PYTHONPATH']
    assert env['TMUX_TMPDIR']==str(tmp_path/'cache/tmux')
    assert ('LIBERO-plus' in env['PYTHONPATH'])==(benchmark=='plus')
    assert env['LIBERO_BENCHMARK_PROVIDER']=='libero'
