import ast
import copy
import importlib.util
import json
from pathlib import Path
import tarfile
from unittest.mock import Mock

import hydra
from omegaconf import OmegaConf
import pytest
import torch
from torch import nn
import yaml

from scripts.analysis.prepare_libero_trainseed44_eval3_20260912 import SOURCE, DEST, differences


@pytest.fixture(scope='module')
def pipeline():
    path = DEST/'code/scripts/analysis/libero_trainseed44_eval3_20260912.py'
    spec = importlib.util.spec_from_file_location('seed44_frozen_pipeline', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def plans():
    return json.loads((DEST/'plans.json').read_text())


@pytest.mark.parametrize('method', ['imagewam', '2d3d'])
def test_seed44_config_diff_and_resolve(plans, pipeline, method):
    old = json.loads((SOURCE/'plans.json').read_text())[method]
    new = plans[method]
    assert {r['key'] for r in differences(old['config'], new['config'])} == {'seed', 'output_dir', 'wandb.name'}
    assert old['config']['seed'] == 43 and new['config']['seed'] == 44
    assert new['config']['model'] == old['config']['model']
    assert new['config']['data'] == old['config']['data']
    mother = yaml.safe_load((DEST/'parents'/f'{method}.yaml').read_text())
    assert pipeline.training_config(method, mother) == new['config']
    with hydra.initialize_config_dir(config_dir=str(DEST/'code/configs/standalone'), version_base='1.3'):
        c = OmegaConf.to_container(hydra.compose(config_name=new['config_name']), resolve=True)
    assert c == new['config']


@pytest.mark.parametrize('method', ['imagewam', '2d3d'])
def test_eval_seeds_unchanged_but_checkpoint_is_trainseed44(plans, pipeline, method):
    old = json.loads((SOURCE/'plans.json').read_text())[method]['evaluation']
    new = plans[method]['evaluation']
    assert [(s['benchmark'], s['evaluation_seed']) for s in new] == [
        (b, seed) for b in ['standard', 'plus'] for seed in [42, 43, 44]]
    assert sum(s['rollouts'] for s in new) == 33090
    assert len({s['result_dir'] for s in new}) == 6
    for a, b in zip(old, new):
        assert b['training_seed'] == 44
        assert 'trainseed44' in b['checkpoint'] and 'trainseed43' not in json.dumps(b)
        assert b['resolved_config']['seed'] == b['evaluation_seed']
        assert f'seed={b["evaluation_seed"]}' in b['overrides']
        assert a['resolved_config']['model'] == b['resolved_config']['model']
        assert pipeline.normalized_protocol(a['resolved_config']) == pipeline.normalized_protocol(b['resolved_config'])


def test_exact_frozen_training_and_eval_code_inheritance():
    with tarfile.open(SOURCE/'training_source.tar') as archive:
        selected = [m for m in archive.getmembers() if m.isfile() and (m.name.startswith('src/')
                    or m.name.startswith('scripts/ds_configs/') or m.name.startswith('scripts/accelerate_configs/')
                    or m.name == 'scripts/train.py')]
        assert selected
        for member in selected:
            assert archive.extractfile(member).read() == (DEST/'code'/member.name).read_bytes()
    assert (SOURCE/'evaluation_source.tar').read_bytes() == (DEST/'evaluation_source.tar').read_bytes()


def test_real_constructor_common_parameters_same_at_seed44(plans):
    from gae_wam.models.backbones.imagewam import ImageWAM
    def construct(method):
        torch.manual_seed(44)
        video = nn.Module(); video.transformer = nn.Module()
        video.transformer.img_in = nn.Linear(4, 4)
        action = nn.Linear(7, 4); action.action_dim = 7
        return ImageWAM(video, action, nn.Linear(4, 4), nn.Identity(), text_dim=4, proprio_dim=8,
                        device='cpu', stack='flux2', qwen_context_len=512,
                        geometric_effect_config=plans[method]['config']['model'].get('geometric_effect'))
    a, b = construct('imagewam'), construct('2d3d')
    shared, full = dict(a.named_parameters()), dict(b.named_parameters())
    assert shared and set(shared) < set(full)
    for key in shared: torch.testing.assert_close(shared[key], full[key], rtol=0, atol=0)


def test_both_frozen_evaluators_keep_output_path(plans):
    with tarfile.open(DEST/'evaluation_source.tar') as archive:
        for name in ['experiments/libero/run_libero_manager.py', 'experiments/libero/eval_libero_single.py']:
            tree = ast.parse(archive.extractfile(name).read().decode())
            nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                     and n.name in ['_resolve_ckpt_tag', '_resolve_tagged_output_dir']]
            ns = dict(Path=Path, PROJECT_ROOT=Path('/tmp/test-eval-code'), project_root=Path('/tmp/test-eval-code'))
            exec(compile(ast.Module(body=nodes, type_ignores=[]), name, 'exec'), ns)
            for plan in plans.values():
                for s in plan['evaluation']:
                    tag = ns['_resolve_ckpt_tag'](Path(s['checkpoint']))
                    assert str(ns['_resolve_tagged_output_dir'](Path(s['result_dir']), tag)) == s['result_dir']


@pytest.mark.parametrize('recorded_seed', [43, 44])
def test_final_gate_rejects_wrong_training_seed(plans, pipeline, tmp_path, monkeypatch, recorded_seed):
    plan = copy.deepcopy(plans['imagewam']); plan['config']['output_dir'] = str(tmp_path)
    (tmp_path/'config.yaml').write_text(yaml.safe_dump(plan['config']))
    pipeline.write_json(tmp_path/'training_complete.json', dict(step=34720, training_seed=recorded_seed))
    (tmp_path/'checkpoints/weights').mkdir(parents=True)
    torch.save(dict(step=34720, mot={'toy': torch.zeros(1)}, proprio_encoder={'weight': torch.zeros(4, 8)},
                    geometric_effect_config={}), tmp_path/'checkpoints/weights/step_034720.pt')
    stats = json.loads((DEST/'parents/imagewam_dataset_stats.json').read_text())
    pipeline.write_json(tmp_path/'dataset_stats.json', stats)
    if recorded_seed == 43:
        with pytest.raises(AssertionError): pipeline.check_final(plan)
    else:
        assert pipeline.check_final(plan).startswith('sha256-sampled-v1:')


def test_training_failure_never_starts_eval(plans, pipeline, tmp_path, monkeypatch):
    plan = copy.deepcopy(plans['2d3d']); plan['config']['output_dir'] = str(tmp_path/'new')
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 8)
    monkeypatch.setattr(pipeline.importlib.metadata, 'version', lambda p: 'test')
    def fake_run(command, **kwargs):
        if command[0] == 'tar': return
        raise RuntimeError('toy failure')
    monkeypatch.setattr(pipeline.subprocess, 'run', fake_run)
    evaluate = Mock(); monkeypatch.setattr(pipeline, 'evaluate', evaluate)
    with pytest.raises(RuntimeError, match='toy failure'): pipeline.execute(plan, 'run')
    evaluate.assert_not_called()


def test_eval_resume_reuses_completed_cases(plans, pipeline, tmp_path, monkeypatch):
    plan = copy.deepcopy(plans['imagewam']); plan['config']['output_dir'] = str(tmp_path)
    for i, s in enumerate(plan['evaluation']):
        case = tmp_path/'evaluation'/str(i); case.mkdir(parents=True)
        s['case_dir'] = str(case)
        (case/'completion_audit.json').write_text('{}')
        pipeline.write_json(case/'launch_manifest.json', dict(spec=s, checkpoint_fingerprint='toy',
            evaluation_source_sha256=pipeline.sha256(DEST/'evaluation_source.tar')))
    monkeypatch.setattr(pipeline, 'check_final', lambda p: 'toy')
    audit = Mock(return_value={}); monkeypatch.setattr(pipeline, 'audit_case', audit)
    launch = Mock(); monkeypatch.setattr(pipeline.subprocess, 'run', launch)
    pipeline.evaluate(plan, resume=True)
    assert audit.call_count == 6
    launch.assert_not_called()
