"""CPU-only tests: scope, protocol equality, no retry, no overwrite, merge routing."""
import json
from pathlib import Path
import subprocess

import pytest
import yaml

from scripts.analysis import prepare_robotwin_i1_shard4_random_recovery_20260922 as recovery

PACKET = recovery.ROOT / 'evaluation'


def test_manifest_is_random_only_and_original_clean_is_reused():
    m = recovery.load(PACKET / 'manifest.json')
    old = recovery.load(recovery.SOURCE / 'manifest.json')
    assert m['tasks'] == old['tasks'] and len(m['tasks']) == 12
    assert m['source'] == old['source']
    assert m['evaluation_seed'] == old['evaluation_seed'] == 42
    assert m['candidate_seed_start'] == old['candidate_seed_start'] == 4300000
    assert m['expected_rollouts'] == {'random': 1200, 'total': 1200}
    assert set(m['command_overrides']) == set(m['result_dirs']) == {'random'}
    assert m['recovery']['automatic_retries'] == 0
    assert m['recovery']['source']['clean_N'] == 1200
    assert m['recovery']['source']['clean_success'] == 1011
    assert m['recovery']['source']['original_random_completed_episodes'] == 0
    assert all('MULTIRUN.phases=[clean]' != x for x in m['command_overrides']['random'])


def test_config_changed_only_output_and_local_code_paths():
    old = yaml.safe_load((recovery.SOURCE / 'random_resolved.yaml').read_text())
    new = yaml.safe_load((PACKET / 'random_resolved.yaml').read_text())
    recovery.validate_config_pair(old, new, packet=PACKET)
    assert new['EVALUATION']['task_config'] == 'demo_randomized'
    assert new['EVALUATION']['eval_seed_manifest'] is None
    assert new['MULTIRUN']['gpu_ids'] == list(range(8))
    assert new['MULTIRUN']['max_tasks_per_gpu'] == 1


@pytest.mark.parametrize('field,value', [('replan_steps', 8), ('num_inference_steps', 5),
    ('eval_num_episodes', 10), ('skip_get_obs_within_replan', True)])
def test_reject_protocol_drift(field, value):
    old = yaml.safe_load((recovery.SOURCE / 'random_resolved.yaml').read_text())
    new = yaml.safe_load((PACKET / 'random_resolved.yaml').read_text())
    new['EVALUATION'][field] = value
    with pytest.raises(ValueError, match='protocol change'):
        recovery.validate_config_pair(old, new, packet=PACKET)


def test_reject_seed_change():
    old = yaml.safe_load((recovery.SOURCE / 'random_resolved.yaml').read_text())
    new = yaml.safe_load((PACKET / 'random_resolved.yaml').read_text())
    new['seed'] = 43
    with pytest.raises(ValueError):
        recovery.validate_config_pair(old, new, packet=PACKET)


def test_all_frozen_source_is_identical_and_policy_link_is_local():
    assert recovery.check_code(recovery.SOURCE, PACKET) > 100
    text = (PACKET / 'code/third_party/RoboTwin/script/eval_policy.py').read_text()
    assert '        TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)\n        if fixed_record is None:' in text


def setup_mock_run(tmp_path, monkeypatch):
    packet = tmp_path / 'evaluation'
    packet.mkdir()
    m = recovery.load(PACKET / 'manifest.json')
    (packet / 'manifest.json').write_text(json.dumps(m))
    monkeypatch.setattr(recovery, 'check', lambda root: {'ready': True, 'test_only': True})
    return packet


def test_failed_manager_launched_once_no_retry_no_clean_and_preserves_lock(tmp_path, monkeypatch):
    packet = setup_mock_run(tmp_path, monkeypatch)
    calls = []
    def fail(command, **kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(recovery.subprocess, 'run', fail)
    with pytest.raises(RuntimeError, match='no retry/seed replacement'):
        recovery.execute(tmp_path)
    assert len(calls) == 1
    assert 'MULTIRUN.phases=[random]' in calls[0]
    assert 'MULTIRUN.phases=[clean]' not in calls[0]
    assert 'seed=42' in calls[0]
    assert (packet / 'manager_random.log').exists()
    assert not (packet / 'manager_clean.log').exists()
    assert recovery.load(packet / 'attempt_status.json')['status'] == 'manager_failed'
    with pytest.raises(FileExistsError):
        recovery.execute(tmp_path)
    assert len(calls) == 1


def test_success_merges_existing_clean_without_launching_it(tmp_path, monkeypatch):
    packet = setup_mock_run(tmp_path, monkeypatch)
    calls, collected = [], []
    monkeypatch.setattr(recovery.subprocess, 'run', lambda command, **kw: calls.append(command))
    def collect(p, phase):
        collected.append((p, phase))
        return {'N': 1200, 'success': 1011 if phase == 'clean' else 123, 'per_task': []}
    monkeypatch.setattr(recovery, 'collect_shard', collect)
    report = recovery.execute(tmp_path)
    assert report['random']['success'] == 123
    assert len(calls) == 1
    assert collected == [(packet, 'random'), (recovery.SOURCE, 'clean')]
    assert recovery.load(packet / 'summary_shard4_clean_random.json')['clean']['success'] == 1011
    assert not (packet / 'manager_clean.log').exists()


def test_merge_sources_replace_exactly_shard4_random():
    mapping = recovery.load(recovery.ROOT / 'result_sources.json')['sources']
    assert len(mapping) == 8
    for key, value in mapping.items():
        shard, phase = key.split('/')
        expected = PACKET if key == 'shard4/random' else recovery.SOURCE_ROOT / shard / 'evaluation'
        assert value == str(expected)


def test_full50_aggregation_uses_recovery_without_changing_original(tmp_path, monkeypatch):
    sources = recovery.load(recovery.ROOT / 'result_sources.json')
    (tmp_path / 'result_sources.json').write_text(json.dumps(sources))
    calls = []
    def collect(p, phase):
        calls.append((p, phase))
        m = recovery.load(p / 'manifest.json')
        rows = [{'phase': phase, 'task': task, 'N': 100, 'success': 50, 'success_rate': .5} for task in m['tasks']]
        return {'N': len(rows)*100, 'success': len(rows)*50, 'per_task': rows}
    monkeypatch.setattr(recovery, 'collect_shard', collect)
    report = recovery.aggregate(tmp_path)
    assert report['overall'] == {phase: {'N': 5000, 'success': 2500, 'success_rate': .5} for phase in ('clean','random')}
    assert (PACKET, 'random') in calls and (recovery.SOURCE, 'random') not in calls
    assert (recovery.SOURCE, 'clean') in calls
    assert (tmp_path / 'summary_full50/summary.json').is_file()
