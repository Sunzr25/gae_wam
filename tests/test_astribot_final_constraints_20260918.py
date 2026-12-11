"""CPU regression of actual RTG-output constraints and connection retry."""
import asyncio
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO.parent/'astribot_eval'))
from script.imagewam_contract import postprocess_interpolated_command, sdk_commands, send_absolute, PARTS
from scripts.deployment.astribot_imagewam_policy import clamp_gripper_commands, project_torso_lateral


def test_server_and_final_constraints_identical():
    rng = np.random.default_rng(20260918)
    for _ in range(100):
        raw = rng.normal(size=34)*100
        before = raw.copy()
        result = postprocess_interpolated_command(raw)
        np.testing.assert_array_equal(result, project_torso_lateral(clamp_gripper_commands(raw)))
        np.testing.assert_array_equal(raw, before)
        other = [i for i in range(34) if i not in (1,18,28)]
        np.testing.assert_array_equal(raw[other], result[other])
        np.testing.assert_array_equal(postprocess_interpolated_command(result), result)


@pytest.mark.parametrize('dim', [1,18,28,9])
@pytest.mark.parametrize('bad', [np.nan,np.inf,-np.inf])
def test_final_constraints_reject_nonfinite(dim, bad):
    raw = np.zeros(34); raw[dim] = bad
    with pytest.raises(ValueError, match='finite'):
        postprocess_interpolated_command(raw)


def test_real_sender_reapplies_constraints_without_weakening_wire_validation():
    from types import SimpleNamespace
    raw = np.zeros(34)
    for offset in (0,9,19):
        raw[offset+3:offset+9] = np.eye(3)[:2].reshape(6)
    raw[1], raw[18], raw[28] = .01, -4.3e-7, 100.00000000000007
    with pytest.raises(ValueError, match='Gripper'):
        sdk_commands(raw)
    sent = []
    stub = SimpleNamespace(**{name:name for name in PARTS})
    stub.set_different_type_command = lambda *a, **kw: sent.append((a,kw))
    send_absolute(stub, raw)
    assert len(sent) == 1
    args, kwargs = sent[0]
    assert args[2] == sdk_commands(postprocess_interpolated_command(raw))
    assert kwargs == dict(control_way='direct', use_wbc=True)


def test_connection_refusal_does_not_raise_nonexistent_exception(monkeypatch):
    from communication.websocket_asynchronous import web_client
    count = []
    async def refuse(*a, **kw):
        count.append(1)
        raise ConnectionRefusedError('Recorded deployment failure path')
    async def cancel(delay):
        assert delay == 5
        raise asyncio.CancelledError()
    monkeypatch.setattr(web_client.websockets, 'connect', refuse)
    monkeypatch.setattr(web_client.asyncio, 'sleep', cancel)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(web_client.WebSocketClient('127.0.0.1', 1).connect())
    assert count == [1]
