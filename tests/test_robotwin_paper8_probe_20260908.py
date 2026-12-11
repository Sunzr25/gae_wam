import importlib.util
from pathlib import Path

import torch


def load_probe():
    path = Path(__file__).resolve().parents[1] / 'scripts/analysis/probe_robotwin_paper8_20260908.py'
    spec = importlib.util.spec_from_file_location('paper8_probe', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_synthetic_teacher_valid_and_invalid_are_finite():
    report = load_probe().check_synthetic_teacher()
    assert all(report['all_valid'][0])
    assert report['all_invalid_finite']
    assert report['real_teacher_quality'] == 'NOT_TESTED'


def test_probe_baseline_and_geoeffect_have_identical_native_inputs():
    module = load_probe()
    baseline, geo = module.synthetic_sample(False), module.synthetic_sample(True)
    for key, value in baseline.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, geo[key], rtol=0, atol=0)
        else:
            assert value == geo[key]
    assert baseline['video'].shape == (3, 2, 288, 256)
    assert baseline['text_hidden_states'].shape == (128, 7680)
    assert baseline['action'].shape == (16, 14)
    assert 'target_masks' not in baseline
