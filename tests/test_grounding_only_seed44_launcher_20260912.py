"""Exercise shell argument forwarding without importing a model or simulator."""
from pathlib import Path
import subprocess

import pytest


REPO = Path(__file__).resolve().parents[1]
NAME = 'run_eval_libero_grounding_only_seed44_8gpu_20260912.sh'


@pytest.fixture
def launcher(tmp_path):
    directory = tmp_path / 'scripts/flux2'
    directory.mkdir(parents=True)
    script = directory / NAME
    script.write_text((REPO / 'scripts/flux2' / NAME).read_text())
    (directory / 'run_eval_libero_grounding_only_seeds42_43_44_8gpu.sh').write_text(
        '#!/usr/bin/env bash\nprintf "ARG:%s\\n" "$@"\n'
    )
    return script


@pytest.mark.parametrize('args,expected', [
    ([], ['preflight', '44', 'both']),
    (['preflight'], ['preflight', '44', 'both']),
    (['run'], ['run', '44', 'both', '--resume']),
])
def test_only_seed44_and_explicit_resume(launcher, args, expected):
    result = subprocess.run(['bash', str(launcher), *args], capture_output=True, text=True, check=True)
    forwarded = [line[4:] for line in result.stdout.splitlines() if line.startswith('ARG:')]
    assert forwarded == expected


@pytest.mark.parametrize('args', [['all'], ['43'], ['run', '--seed', '43']])
def test_rejects_other_seeds_and_extra_arguments(launcher, args):
    result = subprocess.run(['bash', str(launcher), *args], capture_output=True, text=True)
    assert result.returncode == 2
    assert 'ARG:' not in result.stdout
