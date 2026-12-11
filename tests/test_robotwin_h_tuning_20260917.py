import ast
import copy
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

from omegaconf import DictConfig, OmegaConf
import pytest
import torch
from torch import nn

from scripts.analysis.prepare_robotwin_h_tuning_20260917 import (
    BUNDLE, PARENT, TRIALS, differences, make_config, validate_config,
    final_checkpoint_step, completion_record,
)
from scripts.analysis.robotwin_parallel_eval_queue_20260917 import make_jobs, overrides_dict
from scripts.analysis.prepare_robotwin_h_tuning_eval_20260917 import deployment_config, validate_seed_manifest

REPO = Path(__file__).resolve().parents[1]


def parent():
    return OmegaConf.to_container(OmegaConf.load(PARENT), resolve=True)


@pytest.mark.parametrize('trial', TRIALS)
@pytest.mark.parametrize('steps', [6000,30000])
def test_configs_preserve_data_teacher_and_final_only(trial, steps):
    original = parent()
    saved = copy.deepcopy(original)
    cfg = make_config(original, trial, Path('/tmp/local'), Path('/tmp/run'), steps)
    validate_config(cfg, original, trial)
    assert original == saved
    assert cfg['model']['loss'] == {'lambda_video': .5, 'lambda_action': 1.}
    assert cfg['max_steps'] == steps and cfg['stop_after_steps'] is None
    assert cfg['warmup_steps'] == steps//20
    assert cfg['resume'] is None and cfg['target_component_resume'] is None


@pytest.mark.parametrize('trial,allowed', [
    ('e2_weakgeo', {'model.geometric_effect.loss_weight'}),
    ('e3_weakagree', {'model.geometric_effect.alignment.agreement_weight'}),
    ('e4_lowlr', {'learning_rate', 'action_learning_rate', 'proprio_learning_rate', 'video_learning_rate'}),
])
def test_scientific_differences_between_effect_arms(trial, allowed):
    base = make_config(parent(), 'e1_balanced', Path('/tmp/stage'), Path('/tmp/run'))
    child = make_config(parent(), trial, Path('/tmp/stage'), Path('/tmp/run'))
    actual = {d['key'] for d in differences(base, child)} - {'wandb.name'}
    assert actual == allowed


def frozen_method(name):
    with tarfile.open(BUNDLE) as archive:
        source = archive.extractfile('./src/gae_wam/trainer.py').read().decode()
    tree = ast.parse(source)
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    method.decorator_list = []
    namespace = {'DictConfig': DictConfig, 'torch': torch, 'os': __import__('os'),
                 'logger': SimpleNamespace(info=lambda *a: None)}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(BUNDLE), 'exec'), namespace)
    return namespace[name], source


@pytest.mark.parametrize('trial', TRIALS)
def test_actual_frozen_optimizer_groups_use_requested_lrs(trial):
    fn, _ = frozen_method('_build_optimizer_parameter_groups')
    model = nn.Module()
    for name in ('action_expert', 'video_expert', 'proprio_encoder'):
        setattr(model, name, nn.Linear(2,2))
    if TRIALS[trial]['method'] != 'ImageWAM':
        model.geometric_effect_module = nn.Linear(2,2)
    cfg = OmegaConf.create(make_config(parent(), trial, Path('/tmp/stage'), Path('/tmp/run')))
    groups = fn(model, cfg, base_learning_rate=cfg.learning_rate)
    rates = {g['name']:g['lr'] for g in groups}
    assert rates['action'] == cfg.action_learning_rate
    assert rates['video'] == cfg.video_learning_rate
    assert rates['proprio'] == cfg.proprio_learning_rate
    if TRIALS[trial]['method'] != 'ImageWAM':
        assert rates['geometric_effect'] == 1e-4
    ids = [id(p) for g in groups for p in g['params']]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))


@pytest.mark.parametrize('steps', [6000,30000])
def test_actual_frozen_final_save_does_not_write_optimizer_state(steps):
    fn, source = frozen_method('save_checkpoint')
    calls = []
    filename = f'step_{steps:06d}.pt'
    obj = SimpleNamespace(global_step=steps, save_training_state=False,
        accelerator=SimpleNamespace(wait_for_everyone=lambda:None,is_main_process=True,
            save_state=lambda **kw: pytest.fail('Optimizer state must not be saved')),
        _save_weights_checkpoint=lambda **kw: calls.append(kw) or filename)

    fn.__globals__['re'] = __import__('re')
    result = fn(obj)
    assert result == {'weights_path':filename,'state_path':None}
    assert calls == [{'step_tag':f'step_{steps:06d}'}]
    assert 'self.save_every > 0' in source
    assert 'if self.global_step >= self.max_steps:' in source


def test_independent_6k_and_30k_schedulers_reach_their_own_minimum():
    import warnings
    fn, _ = frozen_method('_build_scheduler')
    fn.__globals__.update(CosineAnnealingLR=torch.optim.lr_scheduler.CosineAnnealingLR,
        ConstantLR=torch.optim.lr_scheduler.ConstantLR, LinearLR=torch.optim.lr_scheduler.LinearLR,
        SequentialLR=torch.optim.lr_scheduler.SequentialLR)
    for steps in (6000,30000):
        optimizer = torch.optim.AdamW([nn.Parameter(torch.ones(1))], lr=1e-4)
        obj = SimpleNamespace(optimizer=optimizer,learning_rate=1e-4)
        scheduler = fn(obj, 'cosine', steps, steps//20)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for _ in range(steps):
                optimizer.step(); scheduler.step()
        assert optimizer.param_groups[0]['lr'] == pytest.approx(1e-6)


def reference():
    return json.loads((REPO/'artifacts/launch_bundles/robotwin_geoeffect_full50_eval_20260911/reference/manifest.json').read_text())


def test_queue_all_tasks_both_phases_once_and_disjoint_shards():
    m = reference()
    shards = [make_jobs(Path('/tmp/packet'), m, 4, i) for i in range(4)]
    jobs = sum(shards, [])
    assert len(jobs) == len({j['id'] for j in jobs}) == 100
    assert sum(j['episodes'] for j in jobs) == 10000
    assert {j['id'] for j in jobs} == {f'{phase}__{task}' for phase in ('clean','random') for task in m['tasks']}
    assert shards == [make_jobs(Path('/tmp/packet'), m, 4, i) for i in range(4)]


def test_queue_does_not_change_inference_or_episode_protocol():
    m = reference()
    for job in make_jobs(Path('/tmp/packet'), m):
        before = overrides_dict(m['command_overrides'][job['phase']])
        after = overrides_dict(job['argv'][2:])
        expected = {k:v for k,v in before.items() if not k.startswith('MULTIRUN.') and k != 'EVALUATION.task_name'}
        assert {k:v for k,v in after.items() if k != 'EVALUATION.task_name'} == expected
        assert after['EVALUATION.task_name'] == job['task']


def test_queue_rejects_duplicate_or_changed_protocol():
    m = reference(); m['tasks'].append(m['tasks'][0])
    with pytest.raises(ValueError, match='Duplicate tasks'):
        make_jobs(Path('/tmp/packet'), m)
    m = reference()
    m['command_overrides']['clean'].append('EVALUATION.replan_steps=8')
    with pytest.raises(ValueError, match='Duplicate override'):
        make_jobs(Path('/tmp/packet'), m)


@pytest.mark.parametrize('trial', TRIALS)
def test_deployment_supports_selected_6k_and_30k_configs_without_teacher(trial):
    for steps in (6000,30000):
        training = make_config(parent(),trial,Path('/tmp/stage'),Path('/tmp/run'),steps)
        original = copy.deepcopy(training)
        result = deployment_config(training)
        assert training == original
        assert 'geometric_effect' not in result['model']
        assert not result['model']['mask_enabled']
        assert 'mask_sidecar_dir' not in result['data']['train']['processor']
        assert result['model']['action_dit_config'] == training['model']['action_dit_config']


def test_manifest_requires_fixed_instructions_and_correct_denominator(tmp_path):
    file = tmp_path/'seeds.json'
    value = dict(format='robotwin_expert_eval_seed_manifest_v1',status='frozen',
        task_config='demo_clean',episodes_per_task=10,selection_reads_policy_outputs=False,
        tasks={'test':dict(accepted=[dict(episode_idx=i,seed=i,instructions={'unseen':'a fixed instruction'}) for i in range(10)])})
    file.write_text(json.dumps(value))
    validate_seed_manifest(file,'clean',['test'],10)
    with pytest.raises(ValueError): validate_seed_manifest(file,'random',['test'],10)
    with pytest.raises(ValueError): validate_seed_manifest(file,'clean',['test'],100)
    value['tasks']['test']['accepted'][0]['instructions']['unseen']=''
    file.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='Missing instruction'):
        validate_seed_manifest(file,'clean',['test'],10)


@pytest.mark.parametrize('trial', TRIALS)
def test_30k_schedule_6k_stop_differs_only_in_endpoint_and_label(trial):
    original = parent()
    short = make_config(original,trial,Path('/tmp/stage'),Path('/tmp/run'),6000,30000)
    full = make_config(original,trial,Path('/tmp/stage'),Path('/tmp/run'),30000,30000)
    validate_config(short,original,trial)
    validate_config(full,original,trial)
    assert {d['key'] for d in differences(full,short)} == {'stop_after_steps','wandb.name'}
    assert short['max_steps'] == 30000 and short['warmup_steps'] == 1500
    assert final_checkpoint_step(short) == 6000
    assert final_checkpoint_step(full) == 30000
    assert short['resume'] is None and short['target_component_resume'] is None
    assert short['save_every'] == 0 and not short['save_training_state']
    deployed = deployment_config(short)
    assert final_checkpoint_step(deployed) == 6000
    assert 'geometric_effect' not in deployed['model']
    if trial != 'i1_matched':
        assert short['model']['geometric_effect'] == full['model']['geometric_effect']


@pytest.mark.parametrize('trial', TRIALS)
def test_frozen_scheduler_all_groups_match_full_30k_at_every_screen_step(trial):
    import warnings
    fn, _ = frozen_method('_build_scheduler')
    fn.__globals__.update(CosineAnnealingLR=torch.optim.lr_scheduler.CosineAnnealingLR,
        ConstantLR=torch.optim.lr_scheduler.ConstantLR,LinearLR=torch.optim.lr_scheduler.LinearLR,
        SequentialLR=torch.optim.lr_scheduler.SequentialLR)
    configs = [make_config(parent(),trial,Path('/tmp/stage'),Path('/tmp/run'),s,30000)
               for s in (6000,30000)]
    pairs = []
    for cfg in configs:
        rates = [cfg[k] for k in ('action_learning_rate','video_learning_rate',
                                 'proprio_learning_rate','geometric_effect_learning_rate')
                 if cfg[k] is not None]
        optimizer = torch.optim.AdamW([dict(params=[nn.Parameter(torch.ones(1))],lr=r)
                                       for r in rates],lr=cfg['learning_rate'])
        scheduler = fn(SimpleNamespace(optimizer=optimizer,learning_rate=cfg['learning_rate']),
                       cfg['lr_scheduler_type'],cfg['max_steps'],cfg['warmup_steps'])
        pairs.append((optimizer,scheduler))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for _ in range(6000):
            for optimizer,scheduler in pairs:
                optimizer.step(); scheduler.step()
            assert [g['lr'] for g in pairs[0][0].param_groups] == [g['lr'] for g in pairs[1][0].param_groups]
    if trial == 'e1_balanced':
        rates = [g['lr'] for g in pairs[0][0].param_groups]
        assert rates[0] == pytest.approx(9.403395068e-5)
        assert rates[1] == pytest.approx(2.825236929e-5)


def test_actual_frozen_early_stop_gate_saves_at_6000_not_30000():
    _,source = frozen_method('save_checkpoint')
    tree = ast.parse(source)
    gate = next(n for n in ast.walk(tree) if isinstance(n,ast.If)
                and ast.unparse(n.test) == 'self.global_step >= self.run_stop_step')
    wrapper = ast.parse('def gate(self):\n    ckpt_info = None\n    return False\n').body[0]
    wrapper.body.insert(1,copy.deepcopy(gate))
    namespace = {'logger':SimpleNamespace(info=lambda *args:None)}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper],type_ignores=[])),
                 str(BUNDLE),'exec'),namespace)
    calls=[]
    def save():
        calls.append(obj.global_step)
        return dict(weights_path='step_006000.pt',state_path=None)
    obj=SimpleNamespace(global_step=5999,max_steps=30000,run_stop_step=6000,
                        save_checkpoint=save,accelerator=SimpleNamespace(is_main_process=True))
    assert namespace['gate'](obj) is False and calls == []
    obj.global_step=6000
    assert namespace['gate'](obj) is None and calls == [6000]


def test_completion_and_eval_choose_actual_stop_checkpoint(tmp_path):
    cfg=make_config(parent(),'e1_balanced',tmp_path/'stage',tmp_path,6000,30000)
    OmegaConf.save(OmegaConf.create(cfg),tmp_path/'config.yaml')
    weights=tmp_path/'checkpoints/weights'; weights.mkdir(parents=True)
    (weights/'step_006000.pt').write_bytes(b'CPU test fixture, not a model')
    result=completion_record(tmp_path)
    assert result['step'] == 6000 and result['scheduler_horizon'] == 30000
    assert result['stop_after_steps'] == 6000 and not result['evaluation_started']
    assert final_checkpoint_step(deployment_config(cfg)) == result['step']
    (weights/'step_005000.pt').write_bytes(b'Unwanted intermediate fixture')
    with pytest.raises(AssertionError,match='Unexpected intermediate'):
        completion_record(tmp_path)


@pytest.mark.parametrize('horizon,stop',[(6000,6000),(30000,5000),(6000,30000)])
def test_reject_unrecognized_stop_protocol(horizon,stop):
    with pytest.raises(ValueError,match='Unsupported'):
        final_checkpoint_step(dict(max_steps=horizon,stop_after_steps=stop))
