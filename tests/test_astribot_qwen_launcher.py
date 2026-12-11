"""CPU regressions for the actual launcher; never execute a model or GPU job."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest
import torch

from gae_wam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT

REPO = Path(__file__).resolve().parents[1]
LAUNCHER_REL = 'scripts/flux2/run_astribot_four_single_30k_8gpu_20260910.sh'
LAUNCHER = REPO / LAUNCHER_REL
TEXT = LAUNCHER.read_text()
CHECK_CODE = TEXT.split("<<'QWEN_CACHE_CHECK'\n", 1)[1].split('\nQWEN_CACHE_CHECK\n', 1)[0]


def test_precompute_is_single_process_without_changing_training_environment(tmp_path):
    start = TEXT.index('LOCAL_RANK=0 RANK=0 WORLD_SIZE=1 LOCAL_WORLD_SIZE=1')
    end = TEXT.index('\n# Check the instructions', start)
    command = TEXT[start:end]

    source = ast.parse((REPO / 'scripts/flux2/precompute_flux2_qwen3_embeds.py').read_text())
    rank_function = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == '_get_rank_info')
    fake = tmp_path / 'scripts/flux2/precompute_flux2_qwen3_embeds.py'
    fake.parent.mkdir(parents=True)
    fake.write_text('import os,json\n' + ast.unparse(rank_function) + '\n'
                    'rank,size=_get_rank_info()\n'
                    'print(json.dumps(dict(rank=rank,size=size,selected=list(range(4))[rank::size],'
                    'local_world_size=os.environ["LOCAL_WORLD_SIZE"])))\n')
    env = dict(os.environ, PYTHON_BIN=sys.executable, TASK='astribot_basketball_imagewam_30k',
               LOCAL_RANK='7', RANK='7', WORLD_SIZE='8', LOCAL_WORLD_SIZE='8', CUDA_VISIBLE_DEVICES='')
    result = subprocess.run(['bash', '-eu', '-c', command + '\n'
                             'printf "%s %s %s %s\\n" "$LOCAL_RANK" "$RANK" "$WORLD_SIZE" "$LOCAL_WORLD_SIZE"'],
                            cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    child, parent = result.stdout.splitlines()
    assert json.loads(child) == dict(rank=0, size=1, selected=[0, 1, 2, 3], local_world_size='1')
    assert parent == '7 7 8 8'


def manifests(tmp_path, train, validation):
    prepared, cache = tmp_path / 'prepared', tmp_path / 'qwen512'
    prepared.mkdir()
    cache.mkdir()
    for split, tasks in [('train', train), ('validation', validation)]:
        (prepared / f'{split}.json').write_text(json.dumps([dict(task=t) for t in tasks]))
    return prepared, cache


def cached(cache, task, *, length=512, bad_value=None):
    key = hashlib.sha256(DEFAULT_PROMPT.format(task=task).encode()).hexdigest()
    hidden = torch.zeros(length, 4)
    if bad_value is not None:
        hidden[0, 0] = bad_value
    torch.save(dict(text_hidden_states=hidden, text_attention_mask=torch.ones(length, dtype=torch.bool)),
               cache / f'{key}.qwen3_flux2_len512.pt')


def check(prepared, cache, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['-', str(prepared), str(cache)])
    exec(compile(CHECK_CODE, str(LAUNCHER) + ':QWEN_CACHE_CHECK', 'exec'), {})


def test_cache_check_reads_all_actual_train_and_validation_prompts(tmp_path, monkeypatch, capsys):
    prepared, cache = manifests(tmp_path, ['pen instruction A', 'pen instruction A'], ['pen instruction B'])
    for task in ['pen instruction A', 'pen instruction B']:
        cached(cache, task)
    check(prepared, cache, monkeypatch)
    output = capsys.readouterr().out
    report = json.loads(output.split('[qwen/check] PASS ')[1])
    assert report == dict(unique_prompts=2, per_split=dict(train=1, validation=1), context_len=512)


def test_back_home_cache_does_not_satisfy_basketball(tmp_path, monkeypatch):
    instruction = 'put the toy basketball in toy basket frame'
    prepared, cache = manifests(tmp_path, [instruction], [instruction])
    cached(cache, 'back home')
    with pytest.raises(FileNotFoundError, match='fba8b53a95f85a90d0300e9a654a0bbb4acdf3f296cf36593338d1513b6988b5'):
        check(prepared, cache, monkeypatch)


def test_validation_only_missing_prompt_fails(tmp_path, monkeypatch):
    prepared, cache = manifests(tmp_path, ['train task'], ['validation task'])
    cached(cache, 'train task')
    with pytest.raises(FileNotFoundError, match='Missing Qwen text embedding cache'):
        check(prepared, cache, monkeypatch)


def test_cache_uses_training_context_length_checks(tmp_path, monkeypatch):
    prepared, cache = manifests(tmp_path, ['task'], ['task'])
    cached(cache, 'task', length=128)
    with pytest.raises(ValueError, match='qwen_context_len mismatch'):
        check(prepared, cache, monkeypatch)


@pytest.mark.parametrize('bad_value', [float('nan'), float('inf')])
def test_nonfinite_cache_fails_before_training(tmp_path, monkeypatch, bad_value):
    prepared, cache = manifests(tmp_path, ['task'], ['task'])
    cached(cache, 'task', bad_value=bad_value)
    with pytest.raises(ValueError, match='Nonfinite'):
        check(prepared, cache, monkeypatch)


def test_cache_check_failure_prevents_training_command(tmp_path):
    prepared, cache = manifests(tmp_path, ['task'], ['task'])
    marker = tmp_path / 'training_would_start'
    command = ('set -euo pipefail\n'
               'CUDA_VISIBLE_DEVICES=\'\' "$PYTHON_BIN" - "$PREPARED" "$CACHE" <<\'QWEN_CACHE_CHECK\'\n'
               + CHECK_CODE + '\nQWEN_CACHE_CHECK\n'
               'touch "$TRAIN_MARKER"\n')
    env = dict(os.environ, PYTHON_BIN=sys.executable, PREPARED=str(prepared), CACHE=str(cache),
               TRAIN_MARKER=str(marker), PYTHONPATH=f'{REPO}:{REPO}/src', PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run(['bash', '-c', command], env=env, capture_output=True, text=True)
    assert result.returncode != 0 and 'Missing Qwen text embedding cache' in result.stderr
    assert not marker.exists()
    assert TEXT.index("<<'QWEN_CACHE_CHECK'") < TEXT.index('-m accelerate.commands.launch')


def test_new_bundle_changes_launcher_only():
    bundles = REPO / 'artifacts/launch_bundles'
    old = bundles / 'astribot_four_single_30k_20260910_r1/source.tar'
    new = bundles / 'astribot_four_single_30k_20260910_r2_qwen_fix/source.tar'
    with tarfile.open(old) as before, tarfile.open(new) as after:
        left = {m.name: m for m in before.getmembers()}
        right = {m.name: m for m in after.getmembers()}
        assert left.keys() == right.keys()
        for name, member in left.items():
            if member.isfile():
                expected = LAUNCHER.read_bytes() if name == LAUNCHER_REL else before.extractfile(member).read()
                assert after.extractfile(right[name]).read() == expected, name
        assert 'astribot_four_single_30k_20260910_r2_qwen_fix/source.tar' in TEXT
