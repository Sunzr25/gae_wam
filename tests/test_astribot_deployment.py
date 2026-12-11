"""No sockets/ROS/GPU: real codec + adapter + role transport + fake SDK."""
import ast
import asyncio
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from scripts.deployment.astribot_imagewam_policy import (
    AstribotImageWAMPolicy, CAMERAS, PROFILES, deployment_config, observation,
    read_run, read_observation_npz, clamp_gripper_commands, project_torso_lateral,
    TORSO_PLANE_NORMAL, TORSO_PLANE_OFFSET,
)
from scripts.deployment.astribot_imagewam_server import RoleServer, load_wire
from gae_wam.datasets.astribot_basketball import BasketballProcessor, encode_actions, compose_rgb

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


robot = load_file('imagewam_robot_contract', ROOT / 'astribot_eval/script/imagewam_contract.py')
wire = load_wire(ROOT / 'vla_server')
client_wire = load_file('robot_wire_codec', ROOT / 'astribot_eval/communication/openpi_common/msgpack_numpy.py')


def fixture(tmp_path):
    state = np.zeros(34)
    target = np.zeros((16, 34))
    for start in (0, 9, 19):
        r = Rotation.from_euler('xyz', [.1, .2, .3]).as_matrix()
        state[start:start+3] = [.2, -.1, .5]
        state[start+3:start+9] = r[:2].reshape(6)
        target[:, start:start+3] = state[start:start+3] + np.arange(16)[:, None] * .001
        target[:, start+3:start+9] = Rotation.from_euler('xyz', [.11, .21, .31]).as_matrix()[:2].reshape(6)
    state[[18, 28]] = 40
    state[31:34] = [.1, .2, .3]
    target[:, [18, 28]] = 50
    target[:, 29:31] = [.1, -.2]
    target[:, 31:34] = [.12, .22, .33]

    state = project_torso_lateral(state)
    target = project_torso_lateral(target)
    stats = {k: {'default': {'global_min': [-2.]*34, 'global_max': [102.]*34,
                             'global_q01': [-2.]*34, 'global_q99': [102.]*34}} for k in ('action', 'state')}
    path = tmp_path / 'stats.json'
    path.write_text(json.dumps(stats))
    processor = BasketballProcessor(path)
    prediction = processor.normalize(encode_actions(target, state), state[None])['action']

    class FixedOutput:
        """Injected teacher action for transport testing, NOT a trained-policy result."""
        def eval(self): return self
        def infer_action(self, **kwargs):
            self.kwargs = kwargs
            return {'action': prediction.clone()}

    model = FixedOutput()
    contexts = {PROFILES['basketball'][0]: (torch.zeros(512, 8), torch.ones(512, dtype=torch.bool))}
    policy = AstribotImageWAMPolicy(model, processor, contexts, device='cpu')
    obs = dict(state=state, prompt=PROFILES['basketball'][0], obs_timestamp=100., images={
        CAMERAS[0]: np.full((72, 128, 3), (255, 0, 0), np.uint8),
        CAMERAS[1]: np.full((36, 64, 3), (0, 255, 0), np.uint8),
        CAMERAS[2]: np.full((36, 64, 3), (0, 0, 255), np.uint8),
    })
    return policy, obs, target


def test_full_adapter_layout_normalization_absolute_and_state_anchor(tmp_path):
    policy, obs, target = fixture(tmp_path)
    original = copy.deepcopy(obs)
    response = policy.infer(obs)
    np.testing.assert_allclose(response['actions'], target, atol=2e-5)
    assert response['actions'].shape == (16, 34)
    assert response['obs_timestamp'] == 100.
    kwargs = policy.model.kwargs
    assert kwargs['proprio'].shape == (34,) and kwargs['input_image'].shape == (1, 3, 288, 320)
    assert kwargs['action_horizon'] == 16 and kwargs['num_inference_steps'] == 10
    assert kwargs['prompt'] is None and 'action' not in kwargs and 'input_mask' not in kwargs
    expected = torch.from_numpy(compose_rgb(*[obs['images'][key] for key in CAMERAS])).permute(2, 0, 1).float()* (2/255)-1
    assert torch.equal(kwargs['input_image'][0], expected)
    np.testing.assert_array_equal(original['state'], obs['state'])
    assert kwargs['seed'] == 42
    policy.infer(obs)
    assert policy.model.kwargs['seed'] == 43
    policy.reset()
    policy.infer(obs)
    assert policy.model.kwargs['seed'] == 42


def test_clamp_only_absolute_grippers_after_denormalization(tmp_path):
    policy, obs, target = fixture(tmp_path)
    target[:, 18] = np.linspace(-6.25, 107.8125, 16)
    target[:, 28] = np.linspace(107.8125, -6.25, 16)
    prediction = policy.processor.normalize(encode_actions(target, obs['state']), obs['state'][None])['action']
    policy.model.infer_action = lambda **kwargs: {'action': prediction.clone()}
    raw = policy.processor.absolute_commands(prediction, obs['state'])
    original_state = obs['state'].copy()
    response = policy.infer(obs)
    actual, _ = robot.validate_response(response, now=100.1)
    unchanged = [i for i in range(34) if i not in (1, 18, 28)]
    np.testing.assert_array_equal(actual[:, unchanged], raw[:, unchanged])
    np.testing.assert_array_equal(actual[:, 1], project_torso_lateral(raw)[:, 1])
    np.testing.assert_array_equal(actual[:, [18, 28]], np.clip(raw[:, [18, 28]], 0, 100))
    np.testing.assert_array_equal(obs['state'], original_state)
    assert raw[0, 18] < 0 and raw[-1, 18] > 100


def test_clamp_preserves_input_in_range_and_small_constant_dimension_noise():
    raw = np.arange(34, dtype=float)
    raw[18], raw[28] = -.00001, 100.00001
    before = raw.copy()
    result = clamp_gripper_commands(raw)
    np.testing.assert_array_equal(raw, before)
    assert result[18] == 0 and result[28] == 100
    np.testing.assert_array_equal(clamp_gripper_commands(result), result)


def test_torso_projection_changes_only_y_and_is_idempotent():
    raw = np.arange(16*34, dtype=float).reshape(16, 34) / 1000
    raw[:, 1] = np.linspace(-.055, .055, 16)
    before = raw.copy()
    fixed = project_torso_lateral(raw)
    unchanged = [i for i in range(34) if i != 1]
    np.testing.assert_array_equal(raw, before)
    np.testing.assert_array_equal(fixed[:, unchanged], raw[:, unchanged])
    np.testing.assert_allclose(fixed[:, :3] @ TORSO_PLANE_NORMAL, TORSO_PLANE_OFFSET, atol=1e-20)
    np.testing.assert_array_equal(project_torso_lateral(fixed), fixed)
    np.testing.assert_array_equal(fixed[:, [0, 2]], raw[:, [0, 2]])


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_torso_projection_does_not_hide_nonfinite_y(value):
    raw = np.zeros((16, 34)); raw[0, 1] = value
    with pytest.raises(ValueError, match='Invalid decoded actions'):
        project_torso_lateral(raw)


def test_torso_plane_matches_sdk_and_independent_forward_kinematics():
    import xml.etree.ElementTree as ET
    import yaml
    sdk = ROOT/'sdk_audit_20260906_OEy4w5/astribot_sdk/astribot_config/robot_config/astribot_s1'
    config = yaml.safe_load((sdk/'astribot_torso.yaml').read_text())
    joints = ET.parse(sdk/'model/astribot_torso.urdf').getroot().findall('joint')
    def transform(xyz, rpy):
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
        matrix[:3, 3] = xyz
        return matrix
    weld = config['transform']['weld_to_base_pose']
    base = transform(weld[:3], weld[3:])
    origins = [transform([float(v) for v in j.find('origin').get('xyz').split()],
                         [float(v) for v in j.find('origin').get('rpy').split()]) for j in joints]
    first = base @ origins[0]
    normal = first[:3, :3] @ np.array([0., 0., 1.])
    # Offset is taken from FK at zero joints, not copied from the projection.
    zero = base.copy()
    for origin in origins:
        zero = zero @ origin
    np.testing.assert_allclose(normal, TORSO_PLANE_NORMAL, rtol=0, atol=1e-15)
    np.testing.assert_allclose(normal @ zero[:3, 3], TORSO_PLANE_OFFSET, rtol=0, atol=1e-15)
    rng = np.random.default_rng(20260918)
    positions = []
    for _ in range(128):
        pose = base.copy()
        for j, origin in zip(joints, origins):
            pose = pose @ origin
            if j.get('type') == 'revolute':
                limit = j.find('limit')
                angle = rng.uniform(float(limit.get('lower')), float(limit.get('upper')))
                axis = np.array([float(v) for v in j.find('axis').get('xyz').split()])
                rotation = np.eye(4)
                rotation[:3, :3] = Rotation.from_rotvec(angle*axis).as_matrix()
                pose = pose @ rotation
        positions.append(pose[:3, 3])
    np.testing.assert_allclose(np.asarray(positions) @ TORSO_PLANE_NORMAL, TORSO_PLANE_OFFSET, atol=1e-15)


def test_adapter_projects_torso_after_decode_without_changing_proprio(tmp_path):
    policy, obs, target = fixture(tmp_path)
    target[:, 1] += np.linspace(-.05, .05, 16)
    prediction = policy.processor.normalize(encode_actions(target, obs['state']), obs['state'][None])['action']
    def infer_action(**kwargs):
        policy.model.kwargs = kwargs
        return {'action': prediction.clone()}
    policy.model.infer_action = infer_action

    obs['state'][1] += .002
    state_before = obs['state'].copy()
    expected_proprio = policy.processor.normalize(None, state_before[None])['state'][0]
    raw = policy.processor.absolute_commands(prediction, state_before)
    response = policy.infer(obs)
    expected = project_torso_lateral(clamp_gripper_commands(raw))
    np.testing.assert_array_equal(response['actions'], expected)
    np.testing.assert_array_equal(obs['state'], state_before)
    torch.testing.assert_close(policy.model.kwargs['proprio'], expected_proprio, rtol=0, atol=0)
    robot.validate_response(response, now=100.1)


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_clamp_does_not_hide_nonfinite_gripper(value):
    raw = np.zeros((16, 34)); raw[0, 18] = value
    with pytest.raises(ValueError, match='Invalid decoded actions'):
        clamp_gripper_commands(raw)


@pytest.mark.parametrize('bad', ('state31', 'state_nan', 'image_chw', 'float_image', 'wrong_prompt', 'timestamp_nan'))
def test_reject_mismatched_observation(tmp_path, bad):
    policy, obs, _ = fixture(tmp_path)
    if bad == 'state31': obs['state'] = obs['state'][:31]
    elif bad == 'state_nan': obs['state'][0] = np.nan
    elif bad == 'image_chw': obs['images'][CAMERAS[0]] = obs['images'][CAMERAS[0]].transpose(2, 0, 1)
    elif bad == 'float_image': obs['images'][CAMERAS[0]] = obs['images'][CAMERAS[0]].astype(float)
    elif bad == 'wrong_prompt': obs['prompt'] = 'another task'
    else: obs['obs_timestamp'] = np.nan
    with pytest.raises(ValueError): policy.infer(obs)


@pytest.mark.parametrize('shape,value', [((32, 34), 0), ((16, 31), 0), ((16, 34), np.nan), ((16, 34), np.inf), ((16, 34), 0)])
def test_bad_model_outputs_rejected(tmp_path, shape, value):
    policy, obs, _ = fixture(tmp_path)
    policy.model.infer_action = lambda **kw: {'action': torch.full(shape, value, dtype=torch.float32)}

    with pytest.raises(ValueError): policy.infer(obs)


class FakeSDK:
    def __init__(self):
        self.calls = []
        for name in robot.PARTS: setattr(self, name, name)
    def set_different_type_command(self, names, types, command_list, control_way='filter', use_wbc=False):
        self.calls.append((names, types, command_list, control_way, use_wbc))


def test_sdk_mapping_and_quaternion_replay(tmp_path):
    _, _, target = fixture(tmp_path)
    sdk = FakeSDK()
    robot.send_absolute(sdk, target[0])
    names, types, commands, way, wbc = sdk.calls[-1]
    assert names == list(robot.PARTS) and types == robot.TYPES and way == 'direct' and wbc
    assert list(map(len, commands)) == [7, 7, 1, 7, 1, 2, 3]
    for start, i in [(0, 0), (9, 1), (19, 3)]:
        np.testing.assert_allclose(Rotation.from_quat(commands[i][3:]).as_matrix(), robot.rotation_matrix(target[0, start+3:start+9]), atol=1e-10)
    robot.send_replay(sdk, np.concatenate(commands))
    assert sdk.calls[-1] == sdk.calls[-2]


def test_robot_measured_state_does_not_use_desired_wbc(tmp_path):
    sdk = FakeSDK()
    sdk.get_current_cartesian_pose = lambda names, frame: [[.2, .3, .4, 0, 0, 0, 1]] * 3
    sdk.get_current_joints_position = lambda names: [[30], [40], [.1, .2], [.3, .4, .5]]
    def forbidden(*a, **k): raise AssertionError('wrong state source')
    sdk.get_desired_wbc_pose = forbidden
    sdk.get_desired_joints_position = forbidden
    state = robot.read_state(sdk, 'measured')
    assert state.shape == (34,)
    np.testing.assert_allclose(state[[18, 28, 29, 30, 31, 32, 33]], [30, 40, .1, .2, .3, .4, .5])


@pytest.mark.parametrize('bad', ['expired', 'future', 'empty', 'wrong_shape', 'nan', 'gripper', 'rotation'])
def test_robot_refuses_bad_response(tmp_path, bad):
    _, _, target = fixture(tmp_path)
    response = dict(actions=target, obs_timestamp=100.)
    now = 100.1
    if bad == 'expired': now = 101.
    elif bad == 'future': now = 99.
    elif bad == 'empty': response['actions'] = None
    elif bad == 'wrong_shape': response['actions'] = target[:12]
    elif bad == 'nan': target[0, 0] = np.nan
    elif bad == 'gripper': target[0, 18] = -1
    elif bad == 'rotation': target[0, 3:9] = 0
    with pytest.raises(ValueError): robot.validate_response(response, now=now)


class FakeSocket:
    def __init__(self): self.queue, self.sent = asyncio.Queue(), []
    async def recv(self): return await self.queue.get()
    async def send(self, value): self.sent.append(value)
    async def close(self, **kwargs): pass
    def __aiter__(self): return self
    async def __anext__(self):
        value = await self.queue.get()
        if value is None: raise StopAsyncIteration
        return value


def test_controller_rechecks_age_after_queue_delay(tmp_path):
    _, _, target = fixture(tmp_path)
    _, stamp = robot.validate_response(dict(actions=target, obs_timestamp=100.), now=100.2)
    assert robot.validate_action_age(stamp, now=100.4) == 100.
    with pytest.raises(ValueError, match='Expired'):
        robot.validate_action_age(stamp, now=100.6)


def test_wire_roles_to_adapter_to_mock_sdk_end_to_end(tmp_path):
    policy, obs, target = fixture(tmp_path)
    async def scenario():
        server = RoleServer(policy, wire, max_processing_seconds=10.)
        sender, receiver = FakeSocket(), FakeSocket()
        for socket, role in [(sender, 'sender'), (receiver, 'receiver')]:
            socket.queue.put_nowait(client_wire.packb({'role': role}))
        a, b = asyncio.create_task(server.handle(sender)), asyncio.create_task(server.handle(receiver))
        sender.queue.put_nowait(client_wire.packb(obs))
        await server.event.wait()
        await asyncio.sleep(0)
        await server.process_one()
        response = client_wire.unpackb(receiver.sent[0])
        commands, stamp = robot.validate_response(response, now=100.1)
        np.testing.assert_allclose(commands, target, atol=2e-5)
        sdk = FakeSDK()
        for command in commands: robot.send_absolute(sdk, command)
        assert len(sdk.calls) == 16 and stamp == obs['obs_timestamp']
        sender.queue.put_nowait(None)
        await a
        assert client_wire.unpackb(receiver.sent[-1])['actions'] is None
        receiver.queue.put_nowait(None)
        await b
    asyncio.run(scenario())


def test_reset_during_inflight_inference_discards_old_actions(tmp_path):
    policy, obs, _ = fixture(tmp_path)
    started, finish = threading.Event(), threading.Event()
    infer = policy.infer
    def slow(value):
        started.set()
        assert finish.wait(5.)
        return infer(value)
    policy.infer = slow
    async def scenario():
        server = RoleServer(policy, wire, 10.)
        receiver = FakeSocket()
        server.receivers.add(receiver)
        server.pending = (obs, time.monotonic(), server.generation)
        task = asyncio.create_task(server.process_one())
        assert await asyncio.to_thread(started.wait, 5.)
        server.reset()
        finish.set()
        await task
        assert receiver.sent == []
    asyncio.run(scenario())


def test_expired_server_processing_sends_stop_not_old_action(tmp_path):
    policy, obs, _ = fixture(tmp_path)
    async def scenario():
        server, receiver = RoleServer(policy, wire, .5), FakeSocket()
        server.receivers.add(receiver)
        server.pending = (obs, time.monotonic()-1., server.generation)
        await server.process_one()
        response = client_wire.unpackb(receiver.sent[0])
        assert response['actions'] is None and 'expired' in response['error']
    asyncio.run(scenario())


def test_deployment_only_removes_training_heads_and_loads_policy_checkpoint():
    model = dict(model=dict(geometric_effect={'enabled': True}, action_dit_pretrained_path=None,
                           load_text_encoder=False, mask_enabled=False, proprio_dim=34))
    before = copy.deepcopy(model)
    deployed = deployment_config(model)
    assert 'geometric_effect' not in deployed and 'skip_dit_load_from_pretrain' not in deployed
    assert deployed['proprio_dim'] == 34 and not deployed['mask_enabled'] and model == before


def test_real_run_default_is_final_not_latest():
    run = ROOT/'runs/astribot-four-single-30k-20260910-r1/basketball-imagewam-s30000-seed42-r2'
    spec = read_run(run, 'basketball')
    assert spec['checkpoint'].name == 'step_030000.pt'
    with pytest.raises(ValueError): read_run(run, 'fold_towel')
    with pytest.raises(ValueError): read_run(run, 'basketball', '/tmp/unrelated.pt')


def test_no_implicit_robot_arm_or_legacy_global_cleanup():
    entry = ROOT/'astribot_eval/script/imagewam_robot.py'
    result = subprocess.run([sys.executable, str(entry), 'run', 'basketball'],
                            env={**__import__('os').environ, 'PYTHONPATH': str(ROOT/'astribot_eval'),
                                 'PYTHONDONTWRITEBYTECODE': '1'}, capture_output=True, text=True)
    assert result.returncode == 2 and '--arm --confirm-state-source' in result.stderr
    shell = (ROOT/'astribot_eval/run_imagewam.sh').read_text()
    assert '\npython3 script/base/clean_shm.py' not in shell

    for path in [entry, ROOT/'astribot_eval/script/imagewam_contract.py', ROOT/'astribot_eval/config/imagewam_common.py']:
        ast.parse(path.read_text(), feature_version=(3, 8))


@pytest.mark.parametrize('profile', list(PROFILES))
def test_robot_task_config_matches_training_contract(profile):
    code = "import importlib,json; a=importlib.import_module('config.imagewam_"+profile+"').Args(); print(json.dumps([a.train_freq,a.action_chunk_size,a.image_type,a.image_resize_shape,a.prompt_list,a.head_follow_flag,a.run_state_img_synchronous]))"
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT/'astribot_eval',
                            env={**__import__('os').environ, 'PYTHONDONTWRITEBYTECODE':'1'}, check=True,capture_output=True,text=True)
    freq, horizon, dtype, sizes, prompts, follow, sync = json.loads(result.stdout)
    assert (freq, horizon, dtype, follow, sync) == (30., 16, 'int', False, False)
    assert all(v is None for v in sizes.values()) and set(prompts) <= set(PROFILES[profile])


@pytest.mark.parametrize('profile', list(PROFILES))
def test_real_recorded_observation_and_actions_through_adapter(tmp_path, profile):
    import pyarrow.parquet as pq
    path = REPO / f'artifacts/deployment/astribot_imagewam_20260911/{profile}_observation.npz'
    obs = read_observation_npz(path)
    with np.load(path, allow_pickle=False) as data:
        source = Path(str(data['source_root'].item()))
        ep, frame = int(data['source_episode']), int(data['source_frame'])
    table = pq.read_table(source / f'data/chunk-{ep//1000:03d}/episode_{ep:06d}.parquet',
                          columns=['cartesian_so3_dict.cartesian_pose_command'])
    target = np.asarray(table.column(0).to_pylist())[frame:frame+16]
    assert target.shape == (16, 34)
    policy, _, _ = fixture(tmp_path)
    policy.contexts = {obs['prompt']: (torch.zeros(512, 8), torch.ones(512, dtype=torch.bool))}
    prediction = policy.processor.normalize(encode_actions(target, obs['state']), obs['state'][None])['action']
    policy.model.infer_action = lambda **kwargs: {'action': prediction}
    response = client_wire.unpackb(wire.packb(policy.infer(obs)))
    result, _ = robot.validate_response(response, now=1.1)
    np.testing.assert_allclose(result, target, atol=2e-5)
    sdk = FakeSDK()
    for row in result: robot.send_absolute(sdk, row)
    assert len(sdk.calls) == 16


def test_actual_compiled_rtg_16step_generation_and_queue_pickle():

    code = r'''
import pickle,time
from types import SimpleNamespace
import numpy as np
from config.imagewam_basketball import Args
from tools.realtime_traj_generate import RTG
from tools.util import convert_rotation_format_list
poses=[[0,0,.7,0,0,0,1],[.3,.2,.7,0,0,0,1],[40],[.3,-.2,.7,0,0,0,1],[40],[0,0],[0,0,0]]
start=convert_rotation_format_list(poses,dim_list=None,from_format='quat',to_format='so3')
actions=np.tile(start,(16,1)); actions[:,9]+=np.arange(16)*.001
now=time.perf_counter()
clock=SimpleNamespace(buf=bytearray(np.array([now],np.float64).tobytes()))
rtg=RTG(Args())
rtg.traj_generator(start,clock,True,actions.tolist(),now-.2,.25)
result=np.asarray(rtg.get_orin_value(now))
assert result.shape==(34,) and np.isfinite(result).all()
reloaded=pickle.loads(pickle.dumps(rtg))
assert np.isfinite(reloaded.get_orin_value(now)).all()
print('Actual RTG constructor/generate/sample/pickle PASS')
'''
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT/'astribot_eval',
                            env={**__import__('os').environ, 'PYTHONPATH':str(ROOT/'astribot_eval'),
                                 'PYTHONDONTWRITEBYTECODE':'1'},capture_output=True,text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'PASS' in result.stdout
