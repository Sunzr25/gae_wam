import ast
import copy
from pathlib import Path
import tarfile
from unittest.mock import Mock

import pytest
import torch

from scripts.analysis import eval_libero_gt3d_seed42_20260912 as ev


@pytest.fixture(scope='module')
def specs():
    return ev.prepare()


def test_fixed_final_gt_only_seed42_both(specs):
    assert [(s['benchmark'], s['evaluation_seed']) for s in specs] == [('standard', 42), ('plus', 42)]
    assert sum(s['rollouts'] for s in specs) == 11030
    for s in specs:
        assert s['checkpoint'] == str(ev.CHECKPOINT)
        assert s['checkpoint_step'] == 34720 and s['training_seed'] == 42
        c = s['resolved_config']
        assert c['seed'] == 42 and c['model']['qwen_context_len'] == 512
        assert not c['model'].get('geometric_effect', {}).get('enabled', False)
        assert not c['model'].get('mask_enabled', False)
        assert c['EVALUATION']['action_horizon'] == 16 and c['EVALUATION']['replan_steps'] == 12
        assert c['EVALUATION']['num_inference_steps'] == 10
        assert c['EVALUATION']['dataset_stats_path'] == str(ev.RUN/'dataset_stats.json')


def test_real_frozen_manager_and_worker_preserve_result_paths(specs):
    with tarfile.open(ev.BUNDLE) as archive:
        for name in ['experiments/libero/run_libero_manager.py', 'experiments/libero/eval_libero_single.py']:
            tree = ast.parse(archive.extractfile(name).read().decode())
            nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                     and n.name in ['_resolve_ckpt_tag', '_resolve_tagged_output_dir']]
            ns = dict(Path=Path, PROJECT_ROOT=Path('/tmp/gt3d-eval-code'), project_root=Path('/tmp/gt3d-eval-code'))
            exec(compile(ast.Module(body=nodes, type_ignores=[]), name, 'exec'), ns)
            for s in specs:
                tag = ns['_resolve_ckpt_tag'](Path(s['checkpoint']))
                assert str(ns['_resolve_tagged_output_dir'](Path(s['result_dir']), tag)) == s['result_dir']


def test_normalization_bounds_not_ignored():
    value = {'action': {'default': {'global_min': [0], 'global_max': [1], 'global_mean': [.5]}}}
    changed = copy.deepcopy(value); changed['action']['default']['global_max'] = [2]
    assert ev.norm_bounds(value) != ev.norm_bounds(changed)
    changed = copy.deepcopy(value); changed['action']['default']['global_mean'] = [.4]
    assert ev.norm_bounds(value) == ev.norm_bounds(changed)


def test_missing_final_blocks(monkeypatch, tmp_path):
    monkeypatch.setattr(ev, 'RUN', tmp_path)
    with pytest.raises(FileNotFoundError): ev.prepare()


def test_existing_case_not_overwritten(specs, monkeypatch, tmp_path):
    s = copy.deepcopy(specs[0]); s['case_dir'] = str(tmp_path)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 8)
    launch = Mock(); monkeypatch.setattr(ev.subprocess, 'run', launch)
    with pytest.raises(FileExistsError): ev.run([s])
    launch.assert_not_called()
