import copy
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from torch import nn
import yaml

from scripts.analysis import libero_trainseed43_eval3_20260912 as pipeline


@pytest.fixture(scope='module')
def plans():
    return json.loads((pipeline.BUNDLE/'plans.json').read_text())


@pytest.mark.parametrize('method', ['imagewam', '2d3d'])
def test_actual_parent_diff_only_seed_output_name(plans, method):
    plan = plans[method]
    parent = yaml.safe_load((pipeline.PARENTS[method]/'config.yaml').read_text())
    assert pipeline.training_config(method, parent) == plan['config']
    assert {r['key'] for r in plan['parent_child_diff']} == {'seed', 'output_dir', 'wandb.name'}
    assert parent['seed'] == 42 and plan['config']['seed'] == 43
    assert plan['config']['save_every'] == 1000
    assert plan['config']['resume'] is None
    assert plan['config']['model'] == parent['model']
    assert plan['config']['data'] == parent['data']


def test_common_init_and_hyperparameters(plans):
    a, b = [plans[m]['config'] for m in ['imagewam', '2d3d']]
    for key in ['batch_size', 'gradient_accumulation_steps', 'learning_rate', 'mixed_precision',
                'num_epochs', 'max_steps', 'lr_scheduler_type', 'warmup_steps', 'weight_decay', 'seed']:
        assert a[key] == b[key]
    for key in ['flux2_model_path', 'action_dit_pretrained_path', 'ae_model_path', 'qwen_context_len', 'loss']:
        assert a['model'][key] == b['model'][key]
    assert a['data']['train']['dataset_dirs'] == b['data']['train']['dataset_dirs']
    assert 'gt_world_displacement_sidecar' not in b['model']['geometric_effect']


@pytest.mark.parametrize('method', ['imagewam', '2d3d'])
def test_six_eval_cases_only_new_checkpoint(plans, method):
    specs = plans[method]['evaluation']
    assert [(s['benchmark'], s['evaluation_seed']) for s in specs] == [
        (benchmark, seed) for benchmark in ['standard', 'plus'] for seed in [42, 43, 44]]
    assert sum(s['rollouts'] for s in specs) == 33090
    assert len({s['result_dir'] for s in specs}) == 6
    assert {s['training_seed'] for s in specs} == {43}
    for s in specs:
        assert 'trainseed43' in s['checkpoint'] and s['checkpoint'].endswith('step_034720.pt')
        c = s['resolved_config']
        assert c['seed'] == s['evaluation_seed']
        assert c['EVALUATION']['action_horizon'] == 16
        assert c['EVALUATION']['replan_steps'] == 12
        assert c['EVALUATION']['num_inference_steps'] == 10
        assert c['model']['qwen_context_len'] == 512
        assert not c['model'].get('mask_enabled', False)
        assert not c['model'].get('geometric_effect', {}).get('enabled', False)
        assert s['reference_result'] is None


def test_methods_use_same_inference_protocol(plans):
    for a, b in zip(plans['imagewam']['evaluation'], plans['2d3d']['evaluation']):
        assert a['resolved_config']['model'] == b['resolved_config']['model']
        assert pipeline.normalized_protocol(a['resolved_config']) == pipeline.normalized_protocol(b['resolved_config'])


def test_real_constructor_toy_common_parameters_identical(plans):
    """Actual ImageWAM constructor, tiny backbones; no pretrained 4B loading."""
    from gae_wam.models.backbones.imagewam import ImageWAM
    def construct(method):
        torch.manual_seed(43)
        video = nn.Module(); video.transformer = nn.Module()
        video.transformer.img_in = nn.Linear(4, 4)
        action = nn.Linear(7, 4); action.action_dim = 7
        mot = nn.Linear(4, 4)
        return ImageWAM(video, action, mot, nn.Identity(), text_dim=4, proprio_dim=8,
                        device='cpu', stack='flux2', qwen_context_len=512,
                        geometric_effect_config=plans[method]['config']['model'].get('geometric_effect'))
    a, b = construct('imagewam'), construct('2d3d')
    pa, pb = dict(a.named_parameters()), dict(b.named_parameters())
    assert pa and set(pa) < set(pb)
    for key in pa:
        torch.testing.assert_close(pa[key], pb[key], rtol=0, atol=0)
    assert a.geometric_effect_module is None and b.geometric_effect_module is not None
    assert b.geometric_effect_teacher.enable_3d


def test_missing_final_never_launches_evaluation(plans, tmp_path, monkeypatch):
    plan = copy.deepcopy(plans['imagewam']); plan['config']['output_dir'] = str(tmp_path)
    mock = Mock(); monkeypatch.setattr(pipeline.subprocess, 'run', mock)
    with pytest.raises(FileNotFoundError): pipeline.evaluate(plan)
    mock.assert_not_called()


def test_training_failure_never_enters_eval(plans, tmp_path, monkeypatch):
    plan = copy.deepcopy(plans['imagewam']); plan['config']['output_dir'] = str(tmp_path/'new-run')
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 8)
    def fake_run(command, **kwargs):
        if command[0] == 'tar': return
        raise RuntimeError('toy training failed')
    monkeypatch.setattr(pipeline.subprocess, 'run', fake_run)
    monkeypatch.setattr(pipeline.importlib.metadata, 'version', lambda p: 'test')
    mock = Mock(); monkeypatch.setattr(pipeline, 'evaluate', mock)
    with pytest.raises(RuntimeError, match='toy training failed'): pipeline.execute(plan, 'run')
    mock.assert_not_called()
    assert not (tmp_path/'new-run/training_complete.json').exists()


def test_existing_training_directory_not_overwritten(plans, tmp_path, monkeypatch):
    plan = copy.deepcopy(plans['imagewam']); plan['config']['output_dir'] = str(tmp_path)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 8)
    mock = Mock(); monkeypatch.setattr(pipeline.subprocess, 'run', mock)
    with pytest.raises(FileExistsError): pipeline.execute(plan, 'run')
    mock.assert_not_called()


def test_eval_resume_skips_completed_cases(plans, tmp_path, monkeypatch):
    plan = copy.deepcopy(plans['imagewam']); plan['config']['output_dir'] = str(tmp_path)
    for i, spec in enumerate(plan['evaluation']):
        case = tmp_path/'evaluation'/str(i); case.mkdir(parents=True)
        spec['case_dir'] = str(case)
        (case/'completion_audit.json').write_text('{}')
        pipeline.write_json(case/'launch_manifest.json', dict(spec=spec, checkpoint_fingerprint='toy',
            evaluation_source_sha256=pipeline.sha256(pipeline.BUNDLE/'evaluation_source.tar')))
    monkeypatch.setattr(pipeline, 'check_final', lambda p: 'toy')
    audit = Mock(return_value={}); monkeypatch.setattr(pipeline, 'audit_case', audit)
    launch = Mock(); monkeypatch.setattr(pipeline.subprocess, 'run', launch)
    pipeline.evaluate(plan, resume=True)
    assert audit.call_count == 6
    launch.assert_not_called()


def test_launchers_explicit_method_and_frozen_code():
    for method in ['imagewam', '2d3d']:
        path = pipeline.REPO/'scripts/flux2'/f'run_libero_{method}_trainseed43_eval3_8gpu_20260912.sh'
        script = path.read_text()
        assert f'.py" {method} "$MODE"' in script
        assert 'libero_trainseed43_eval3_20260912_r2/code' in script
        assert 'eval-resume' in script and 'CUDA_VISIBLE_DEVICES' in script


def test_frozen_manager_and_worker_keep_exact_result_directory(plans):
    import ast
    import tarfile
    with tarfile.open(pipeline.BUNDLE/'evaluation_source.tar') as archive:
        for name in ['experiments/libero/run_libero_manager.py', 'experiments/libero/eval_libero_single.py']:
            tree = ast.parse(archive.extractfile(name).read().decode())
            nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                     and n.name in ['_resolve_ckpt_tag', '_resolve_tagged_output_dir']]
            assert len(nodes) == 2
            namespace = {'Path': Path, 'PROJECT_ROOT': Path('/tmp/toy-frozen-evaluator'),
                         'project_root': Path('/tmp/toy-frozen-evaluator')}
            exec(compile(ast.Module(body=nodes, type_ignores=[]), name, 'exec'), namespace)
            for plan in plans.values():
                for s in plan['evaluation']:
                    tag = namespace['_resolve_ckpt_tag'](Path(s['checkpoint']))
                    resolved = namespace['_resolve_tagged_output_dir'](Path(s['result_dir']), tag)
                    assert str(resolved) == s['result_dir']


@pytest.mark.parametrize('method', ['imagewam', '2d3d'])
@pytest.mark.parametrize('step', [34000, 34720])
@pytest.mark.parametrize('norm_drift', [False, True])
def test_final_checkpoint_metadata_gate(plans, tmp_path, monkeypatch, method, step, norm_drift):
    plan = copy.deepcopy(plans[method])
    run = tmp_path/'run'; run.mkdir()
    bundle = tmp_path/'bundle'; (bundle/'parents').mkdir(parents=True)
    plan['config']['output_dir'] = str(run)
    (run/'config.yaml').write_text(yaml.safe_dump(plan['config']))
    pipeline.write_json(run/'training_complete.json', dict(step=34720, training_seed=43))
    stats = {'action': {'default': {'global_min': [0], 'global_max': [1],
                                   'stepwise_min': [[0]], 'stepwise_max': [[1]]}}}
    pipeline.write_json(run/'dataset_stats.json', stats)
    pipeline.write_json(bundle/'parents'/f'{method}_dataset_stats.json', stats)
    if norm_drift:
        stats['action']['default']['global_max'] = [2]
        pipeline.write_json(run/'dataset_stats.json', stats)
    weights = run/'checkpoints/weights'; weights.mkdir(parents=True)
    torch.save(dict(step=step, mot={'toy': torch.zeros(2)},
                    proprio_encoder={'weight': torch.zeros(4, 8)},
                    geometric_effect_config=plan['config']['model'].get('geometric_effect', {})),
               weights/'step_034720.pt')
    monkeypatch.setattr(pipeline, 'BUNDLE', bundle)
    if step != 34720 or norm_drift:
        with pytest.raises(AssertionError): pipeline.check_final(plan)
    else:
        assert pipeline.check_final(plan).startswith('sha256-sampled-v1:')


def test_frozen_retention_only_removes_own_nonmilestones(tmp_path):
    from types import SimpleNamespace
    import logging
    import re
    source = (pipeline.BUNDLE/'code/src/gae_wam/trainer.py').read_text()
    block = source.split('                # Seed43 packet only:')[1].split('            self.accelerator.wait_for_everyone()')[0]
    import textwrap
    body = textwrap.dedent('\n'.join(block.splitlines()[1:]))
    own = tmp_path/'new-run-weights'; own.mkdir()
    files = ['step_001000.pt', 'step_005000.pt', 'step_010000.pt', 'step_012000.pt', 'step_034720.pt', 'notes.txt']
    for name in files: (own/name).write_bytes(b'toy')
    unrelated = tmp_path/'old-run.pt'; unrelated.write_bytes(b'keep')
    exec(body, {'Path': Path, 're': re, 'self': SimpleNamespace(weights_dir=str(own)),
                'step_tag': 'step_012000', 'logger': logging.getLogger(__name__)})
    assert {p.name for p in own.iterdir()} == set(files)-{'step_001000.pt'}
    assert unrelated.read_bytes() == b'keep'


@pytest.mark.parametrize('method', ['imagewam', '2d3d'])
def test_frozen_standalone_hydra_resolves_exactly(plans, method):
    import hydra
    from omegaconf import OmegaConf
    with hydra.initialize_config_dir(config_dir=str(pipeline.BUNDLE/'code/configs/standalone'), version_base='1.3'):
        resolved = OmegaConf.to_container(hydra.compose(config_name=plans[method]['config_name']), resolve=True)
    assert resolved == plans[method]['config']
