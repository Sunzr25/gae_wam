from pathlib import Path
import shutil
import subprocess

import pytest

REPO = Path(__file__).resolve().parents[1]
TASKS = ('basketball', 'fold_towel', 'penholder', 'pack_gift')


@pytest.mark.parametrize('mode,fail,expected_code,trained', [
    ('preflight', '', 0, []),
    ('train', '', 0, list(TASKS)),
    ('train', 'fold_towel:train', 17, ['basketball', 'fold_towel']),
    ('train', 'penholder:preflight', 17, []),
])
def test_sequence_and_failure_stop(tmp_path, monkeypatch, mode, fail, expected_code, trained):
    sequence = tmp_path / 'sequence.sh'
    shutil.copy2(REPO / 'scripts/flux2/run_astribot_four_imagewam_sequential_30k_8gpu_20260910.sh', sequence)
    shutil.copy2(REPO / 'tests/fixtures/astribot_sequence/fake_single_launcher.sh',
                 tmp_path / 'run_astribot_four_single_30k_8gpu_20260910.sh')
    trace = tmp_path / 'trace.log'
    monkeypatch.setenv('SEQUENCE_TEST_TRACE', str(trace))
    monkeypatch.setenv('SEQUENCE_TEST_FAIL', fail)

    result = subprocess.run(['bash', str(sequence), mode], capture_output=True, text=True)
    assert result.returncode == expected_code, result.stderr
    rows = [line.split() for line in trace.read_text().splitlines()]
    assert [r[0] for r in rows if r[2] == 'train'] == trained
    assert all(r[1] == 'imagewam' for r in rows)
    preflight = [r[0] for r in rows if r[2] == 'preflight']
    assert preflight == list(TASKS[:3] if fail.endswith(':preflight') else TASKS)
