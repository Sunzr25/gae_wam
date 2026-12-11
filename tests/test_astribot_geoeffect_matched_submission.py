"""Submission regressions: mock only the job, never allocate GPUs."""
from copy import deepcopy
from pathlib import Path
import shutil
import subprocess

import pytest

from scripts.analysis.audit_astribot_geoeffect_matched_20260911 import (
    common_config, differences, source_audit,
)
from tests.test_astribot_four_30k import configs

REPO = Path(__file__).resolve().parents[1]
TASKS = ('basketball', 'fold_towel', 'penholder', 'pack_gift')
ENTRY = 'run_astribot_four_geoeffect_sequential_30k_8gpu_20260911.sh'


@pytest.mark.parametrize('mode,fail,expected_code,trained', [
    ('preflight', '', 0, []),
    ('train', '', 0, list(TASKS)),
    ('train', 'fold_towel:train', 17, ['basketball', 'fold_towel']),
    ('train', 'penholder:preflight', 17, []),
    ('resume', '', 2, []),
])
def test_geoeffect_sequence_and_failure_stop(tmp_path, monkeypatch, mode, fail, expected_code, trained):
    sequence = tmp_path / ENTRY
    shutil.copy2(REPO / 'scripts/flux2' / ENTRY, sequence)
    shutil.copy2(REPO / 'tests/fixtures/astribot_sequence/fake_single_launcher.sh',
                 tmp_path / 'run_astribot_four_single_30k_8gpu_20260910.sh')
    trace = tmp_path / 'trace.log'
    monkeypatch.setenv('SEQUENCE_TEST_TRACE', str(trace))
    monkeypatch.setenv('SEQUENCE_TEST_FAIL', fail)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    result = subprocess.run(['bash', str(sequence), mode], capture_output=True, text=True)
    assert result.returncode == expected_code, result.stderr
    rows = [line.split() for line in trace.read_text().splitlines()] if trace.exists() else []
    assert [r[0] for r in rows if r[2] == 'train'] == trained
    assert all(r[1] == 'geoeffect' for r in rows)
    expected = [] if mode == 'resume' else list(TASKS[:3] if fail.endswith(':preflight') else TASKS)
    assert [r[0] for r in rows if r[2] == 'preflight'] == expected


def test_live_training_source_and_bundle_match_actual_imagewam_run():
    audit = source_audit()
    assert audit['compared_files'] > 100
    assert audit['comparison'] == 'byte-for-byte; all equal'


@pytest.mark.parametrize('field,value', [('learning_rate', 1e-4), ('max_steps', 25000),
                                        ('seed', 43), ('gradient_accumulation_steps', 2)])
def test_alignment_audit_does_not_hide_hyperparameter_drift(monkeypatch, field, value):
    iw, geo = configs('basketball', monkeypatch)
    assert not differences(common_config(iw), common_config(geo))
    changed = deepcopy(geo)
    changed[field] = value
    assert [d['path'] for d in differences(common_config(iw), common_config(changed))] == [field]
