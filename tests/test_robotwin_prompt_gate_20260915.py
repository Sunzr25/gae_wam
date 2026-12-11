import ast
import copy
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.robotwin.prompt_gate_policy import (
    RULES, PromptGatedPolicy, choose_route, isolated_load_rng,
)
from scripts.analysis.robotwin_prompt_gate_eval_20260915 import (
    REFERENCES, check_routes, patch_policy, summarize,
)


@pytest.mark.parametrize('text,expected', [
    ('Click the center top button of the alarm clock.', 'imagewam'),
    ("Tap the <bell's top center> placed on the table", 'imagewam'),
    ('Use the left arm to press down on the blue stapler.', 'imagewam'),
    ('Push the stapler down with one arm.', 'imagewam'),
    ('Move the stapler to the blue mat.', 'effectwam'),
    ('Pick up the bell and place it in the basket.', 'effectwam'),
    ('Press the stapler then move it to the mat.', 'effectwam'),
    ('Open the microwave door.', 'effectwam'),
    ('Use the right arm to press the switch.', 'effectwam'),
    ('Rotate the QR code.', 'effectwam'),
    ('Press the unknown device.', 'effectwam'),
    ('Do not click the alarm clock.', 'effectwam'),
    ('Never press the bell.', 'effectwam'),
    ('', 'effectwam'),
    (None, 'effectwam'),
])
def test_prompt_intent(text, expected):
    assert choose_route(text)[0] == expected


def manifest():
    return dict(routing_rules=copy.deepcopy(RULES),
        phase_task_configs={'clean': 'demo_clean', 'random': 'demo_randomized'},
        sources={method: dict(checkpoint=f'/{method}/step_030000.pt', stats=f'/{method}/stats.json')
                 for method in ('imagewam', 'effectwam')})


class ToyPolicy:
    loaded_checkpoint_step = 30000
    action_horizon = replan_steps = 16
    num_inference_steps = 10

    def __init__(self, args):
        self.args = args
        self.reset()

    def reset(self):
        self.pending = []
        self.queries = 0

    def step(self, env, obs):
        if not self.pending:
            self.queries += 1
            self.pending = list(range(16))
        env.actions.append((self.args['ckpt_setting'], self.pending.pop(0), obs))

    def should_request_observation(self):
        return not self.pending

    def print_timing_rollout(self, **kwargs):
        return kwargs


def make_policy(tmp_path, factory=None):
    args = dict(eval_output_dir=str(tmp_path), seed=42, task_name='test_task',
                task_config='demo_clean', ckpt_setting='/effectwam/step_030000.pt',
                action_horizon=16, replan_steps=16, num_inference_steps=10)
    calls = []

    def load(args):
        calls.append(args)

        random.random(); np.random.random(); torch.rand(1)
        return ToyPolicy(args)

    return PromptGatedPolicy(factory or load, args, manifest()), calls


def test_lazy_single_policy_fixed_episode_and_native_queue(tmp_path):
    policy, loads = make_policy(tmp_path)
    assert not loads and policy.policy is None
    env = SimpleNamespace(instruction='Press the bell.', actions=[])
    env.get_instruction = lambda: env.instruction
    obs = object()
    policy.reset()
    for _ in range(20):
        policy.step(env, obs)
    assert len(loads) == 1 and loads[0]['ckpt_setting'] == '/gae_wam/step_030000.pt'
    assert loads[0]['seed'] == 42 and loads[0]['dataset_stats_path'] == '/gae_wam/stats.json'
    assert policy.policy.queries == 2
    assert [r[1] for r in env.actions] == list(range(16)) + list(range(4))
    assert all(r[2] is obs for r in env.actions)
    policy.reset()
    policy.step(env, obs)
    assert len(loads) == 1
    assert env.actions[-1][1] == 0
    policy.reset()
    env.instruction = 'Move the bell to the shelf.'
    policy.step(env, obs)
    assert len(loads) == 2 and policy.loaded_method == 'effectwam'
    rows = [json.loads(line) for line in policy.route_log.read_text().splitlines()]
    assert [r['episode_idx'] for r in rows] == [0, 1, 2]
    assert [r['method'] for r in rows] == ['imagewam', 'imagewam', 'effectwam']
    env.instruction = 'Press the bell.'
    with pytest.raises(RuntimeError, match='mid-episode'):
        policy.step(env, obs)
    assert len(loads) == 2


@pytest.mark.parametrize('raises', [False, True])
def test_load_rng_preserved_even_on_error(raises):
    def seed():
        random.seed(1024); np.random.seed(123); torch.manual_seed(75)

    def sample():
        return random.random(), np.random.random(), torch.rand(3)

    seed()
    expected = sample()
    seed()
    try:
        with isolated_load_rng(42):
            sample()
            if raises:
                raise RuntimeError('toy load failure')
    except RuntimeError:
        assert raises
    actual = sample()
    assert actual[:2] == expected[:2]
    assert torch.equal(actual[2], expected[2])


def test_same_model_load_seed_and_no_success_input(tmp_path):
    draws = []

    def factory(args):
        draws.append((random.random(), np.random.random(), torch.rand(3)))
        return ToyPolicy(args)

    policy, _ = make_policy(tmp_path, factory)
    env = SimpleNamespace(get_instruction=lambda: 'Press the bell.', actions=[])
    policy.reset(); policy.step(env, None)
    env.get_instruction = lambda: 'Open the laptop.'
    policy.reset(); policy.step(env, None)
    assert draws[0][:2] == draws[1][:2]
    assert torch.equal(draws[0][2], draws[1][2])


def test_refuse_existing_route_log_and_rule_drift(tmp_path):
    make_policy(tmp_path)
    with pytest.raises(FileExistsError):
        make_policy(tmp_path)
    wrong = manifest()
    wrong['routing_rules']['version'] = 'changed'
    with pytest.raises(ValueError, match='rules differ'):
        PromptGatedPolicy(ToyPolicy, {}, wrong)


def test_original_policy_ast_unchanged_except_factory_entry():
    source = (REFERENCES['imagewam'] / 'code/experiments/robotwin/imagewam_policy/deploy_policy.py').read_text()
    original, patched = ast.parse(source), ast.parse(patch_policy(source))
    added = patched.body.pop()
    assert isinstance(added, ast.FunctionDef) and added.name == 'get_model'
    for node in patched.body:
        if isinstance(node, ast.FunctionDef) and node.name == '_get_single_model':
            node.name = 'get_model'
    assert ast.dump(original, include_attributes=False) == ast.dump(patched, include_attributes=False)


def test_route_outcome_join_and_rejections(tmp_path):
    policy, _ = make_policy(tmp_path)
    env = SimpleNamespace(get_instruction=lambda: 'Press the bell.', actions=[])
    policy.reset(); policy.step(env, None)
    routes = [json.loads(policy.route_log.read_text())]
    rows = [dict(episode_idx=0, seed=4300001, instruction='Press the bell.',
                 success=False, take_action_cnt=400, step_lim=400)]
    check_routes(manifest(), 'clean', 'test_task', rows, routes)
    rows[0]['success'] = True  
    check_routes(manifest(), 'clean', 'test_task', rows, routes)
    with pytest.raises(ValueError, match='Missing/duplicate'):
        check_routes(manifest(), 'clean', 'test_task', rows, routes * 2)
    with pytest.raises(ValueError, match='Missing/duplicate'):
        check_routes(manifest(), 'clean', 'test_task', rows, [])
    for key, bad in [('instruction', 'Open the door.'), ('replan_steps', 8),
                     ('checkpoint', '/wrong.pt'), ('evaluation_seed', 43),
                     ('task_config', 'demo_randomized')]:
        changed = copy.deepcopy(routes); changed[0][key] = bad
        with pytest.raises(ValueError, match='mismatch'):
            check_routes(manifest(), 'clean', 'test_task', rows, changed)
    rows[0].update(success=False, take_action_cnt=1)
    with pytest.raises(ValueError, match='early termination'):
        check_routes(manifest(), 'clean', 'test_task', rows, routes)


def test_complete_summary_uses_real_outcomes_and_actual_checkpoint(tmp_path):
    packet = tmp_path / 'packet'
    result = packet / 'results/clean'
    task = result / 'test_task'
    task.mkdir(parents=True)
    policy, _ = make_policy(task)
    env = SimpleNamespace(get_instruction=lambda: 'Press the bell.', actions=[])
    policy.reset(); policy.step(env, None)
    row = dict(episode_idx=0, seed=4300001, instruction='Press the bell.', success=True,
               take_action_cnt=25, step_lim=400)
    (task / 'episode_end_states.jsonl').write_text(json.dumps(row) + '\n')
    m = manifest() | dict(method='Prompt-gated ImageWAM–EffectWAM', profile='smoke',
        tasks=['test_task'], episodes_per_task={'clean': 1},
        source=manifest()['sources']['effectwam'], result_dirs={'clean': str(result)})
    (packet / 'manifest.json').write_text(json.dumps(m))
    (result / 'failed_tasks.txt').write_text('')
    (result / 'summary.json').write_text(json.dumps(dict(phases=['clean'],
        contract=dict(eval_num_episodes=1, seed=42, checkpoint='/effectwam/step_030000.pt',
                      task_configs={'clean': 'demo_clean'}),
        per_task=[dict(task_name='test_task', clean_success_rate=1.0)])))
    report = summarize(packet, ['clean'], packet / 'summary')
    assert report['overall']['clean'] == dict(N=1, successes=1, success_percent=100.0)
    text = (packet / 'summary/routed_rollouts.csv').read_text()
    assert '/gae_wam/step_030000.pt' in text and '/effectwam/step_030000.pt' not in text
    with pytest.raises(FileExistsError):
        summarize(packet, ['clean'], packet / 'summary')
    (task / 'episode_end_states.jsonl').write_text('')
    with pytest.raises(ValueError, match='Incomplete'):
        summarize(packet, ['clean'], packet / 'incomplete')
