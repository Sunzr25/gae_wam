import json
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from scripts.analysis.prepare_robotwin_imagewam_full50_eval_20260910 import (
    REPO, PHASES, sources, task_override, phase_overrides, local_namespace)
from scripts.analysis.summarize_robotwin_imagewam_full50_eval_20260910 import task_records, collect
from scripts.analysis.package_robotwin_imagewam_full50_eval_20260910 import official_eval_source


@pytest.mark.parametrize('profile', ('official', 'clean30k'))
def test_checkpoint_bound_context_processor_and_not_latest(profile):
    s = sources(profile)
    original = yaml.safe_load(s['config'].read_text())
    task = task_override(original, '/tmp/stats.json')
    assert task['model']['qwen_context_len'] == 128
    assert task['model']['action_dit_config']['action_dim'] == 14
    assert task['model']['proprio_dim'] == 14 and task['model']['mask_enabled'] is False
    assert task['model']['load_text_encoder'] is True
    assert task['model']['action_dit_pretrained_path'] is None
    assert task['data']['train']['processor'] == local_namespace(original['data']['train']['processor'])
    assert task['data']['train']['processor']['norm_default_mode'] == 'z-score'
    assert task['data']['train']['robotwin_camera_layout'] == 'compact_288x256'
    if profile == 'clean30k':
        assert s['checkpoint'].name == 'step_030000.pt' and s['step'] == 30000


def test_full_phase_counts_and_isolated_outputs():
    tasks = list(yaml.safe_load((REPO / 'third_party/RoboTwin/task_config/_eval_step_limit.yml').read_text()))
    assert len(tasks) == len(set(tasks)) == 50
    assert PHASES == dict(clean=100, random=100)
    assert sum(len(tasks) * n for n in PHASES.values()) == 10000
    for phase, n in PHASES.items():
        args = phase_overrides(Path('/tmp/packet'), Path('/tmp/model.pt'), tasks, phase, list(range(8)))
        assert f'EVALUATION.eval_num_episodes={n}' in args
        assert f'EVALUATION.output_dir=/tmp/packet/{phase}' in args
        assert f'EVALUATION.task_config={"demo_clean" if phase == "clean" else "demo_randomized"}' in args
        assert f'MULTIRUN.phases=[{phase}]' in args
        assert 'EVALUATION.instruction_type=unseen' in args
        assert 'EVALUATION.skip_get_obs_within_replan=false' in args
        assert 'EVALUATION.eval_seed_manifest=null' in args
        assert 'MULTIRUN.max_tasks_per_gpu=1' in args


def test_actual_published_namespace_resolves():
    from hydra.utils import instantiate
    original = yaml.safe_load(sources('official')['config'].read_text())
    proc = task_override(original, '/tmp/stats.json')['data']['train']['processor']
    model = instantiate(proc).eval()
    assert model.action_output_dim == model.proprio_output_dim == 14


@pytest.mark.parametrize('error', ('missing', 'duplicate_index', 'duplicate_seed', 'bad_success'))
def test_rollout_validation_rejects_bad_records(tmp_path, error):
    rows = [dict(episode_idx=i, seed=4300000+i, success=True, instruction='task') for i in range(50)]
    if error == 'missing': rows.pop()
    if error == 'duplicate_index': rows[1]['episode_idx'] = 0
    if error == 'duplicate_seed': rows[1]['seed'] = rows[0]['seed']
    if error == 'bad_success': rows[1]['success'] = 'false'
    path = tmp_path / 'episode_end_states.jsonl'
    path.write_text('\n'.join(map(json.dumps, rows)))
    with pytest.raises(ValueError): task_records(path, 50)


def test_complete_10000_rollout_aggregation(tmp_path):
    tasks = [f'task{i}' for i in range(50)]
    manifest = dict(tasks=tasks, episodes_per_task=PHASES, evaluation_seed=42,
                    phase_task_configs=dict(clean='demo_clean', random='demo_randomized'),
                    source=dict(checkpoint='/tmp/selected.pt'), result_dirs={})
    for phase, n in PHASES.items():
        root = tmp_path / phase
        root.mkdir()
        manifest['result_dirs'][phase] = str(root)
        (root / 'failed_tasks.txt').write_text('')
        per = []
        for task in tasks:
            folder = root / task
            folder.mkdir()
            rows = [dict(episode_idx=i, seed=4300000+i, success=i % 2 == 0, instruction='do '+task) for i in range(n)]
            (folder / 'episode_end_states.jsonl').write_text('\n'.join(map(json.dumps, rows)))
            per.append(dict(task_name=task, **{phase+'_success_rate': .5}))
        (root / 'summary.json').write_text(json.dumps(dict(phases=[phase], per_task=per,
             contract=dict(eval_num_episodes=n, seed=42, checkpoint='/tmp/selected.pt',
                           task_configs={phase: manifest['phase_task_configs'][phase]}))))
    report, rows = collect(manifest, ['clean', 'random'])
    assert len(rows) == 10000
    assert report['overall']['clean'] == dict(N=5000, success=2500, success_rate=.5)
    assert report['overall']['random'] == dict(N=5000, success=2500, success_rate=.5)
    (tmp_path / 'random/failed_tasks.txt').write_text('worker error')
    with pytest.raises(ValueError): collect(manifest, ['clean', 'random'])


class UnstableForTest(Exception):
    pass


class ToyEnvironment:
    """Exercise the actual evaluator function without importing SAPIEN/CUDA."""
    def __init__(self, fail_setup=0, error=RuntimeError, policy_success=True):
        self.fail_setup, self.error = fail_setup, error
        self.policy_success = policy_success
        self.seeds, self.obs_calls = [], 0
        self.plan_success = True
        self.eval_video_path = None
        self.render_freq = 0
        self.step_lim = 3

    def setup_demo(self, *, seed, **kwargs):
        self.seeds.append(seed)
        if len(self.seeds) == self.fail_setup:
            raise self.error('intentional setup failure')
        self.take_action_cnt, self.eval_success = 0, False

    def play_once(self): return {'info': {}}
    def check_success(self): return True
    def close_env(self, **kwargs): pass
    def set_instruction(self, **kwargs): pass
    def get_obs(self):
        self.obs_calls += 1
        return 'fresh-observation'


def cpu_evaluator():
    source = official_eval_source((REPO / 'third_party/RoboTwin/script/eval_policy.py').read_text())
    fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'eval_policy')
    def step(env, model, observation):
        assert observation == 'fresh-observation'
        env.take_action_cnt += 1
        env.eval_success = env.policy_success and env.take_action_cnt == 2
    namespace = dict(
        UnStableError=UnstableForTest,
        eval_function_decorator=lambda policy, name: step if name == 'eval' else lambda model: None,
        generate_episode_descriptions=lambda *args: [{'unseen': ['instruction']}],
        np=SimpleNamespace(random=SimpleNamespace(choice=lambda values: values[0])),
        _collect_episode_end_state=lambda env, **kwargs: kwargs,
        _append_episode_end_state=lambda *args: None,
        traceback=SimpleNamespace(format_exc=lambda: 'intentional test exception'),
    )
    exec(compile(ast.Module(body=[fn], type_ignores=[]), '<private-evaluator>', 'exec'), namespace)
    return namespace['eval_policy']


def run_toy(env):


    model = SimpleNamespace(should_request_observation=lambda: False)
    return cpu_evaluator()('toy', env,
        dict(task_name='toy', policy_name='imagewam', task_config='demo_clean',
             ckpt_setting='toy', render_freq=0, clear_cache_freq=5),
        model, 4300000, test_num=1, instruction_type='unseen',
        skip_get_obs_within_replan=False)


@pytest.mark.parametrize('error', [UnstableForTest, RuntimeError])
def test_admitted_rollout_setup_error_stops_without_reseeding(error):
    env = ToyEnvironment(fail_setup=2, error=error)
    with pytest.raises(error, match='intentional setup failure'):
        run_toy(env)
    assert env.seeds == [4300000, 4300000]
    assert env.test_num == env.obs_calls == 0


def test_expert_rejection_still_advances_candidate_seed():
    env = ToyEnvironment(fail_setup=1, error=UnstableForTest)
    next_seed, successes = run_toy(env)
    assert env.seeds == [4300000, 4300001, 4300001]
    assert next_seed == 4300002 and successes == 1


@pytest.mark.parametrize('success', [False, True])
def test_every_step_observed_and_official_timeout_failure(success):
    env = ToyEnvironment(policy_success=success)
    next_seed, successes = run_toy(env)
    assert successes == int(success) and env.test_num == 1
    assert env.obs_calls == (2 if success else env.step_lim)
    assert next_seed == 4300001
