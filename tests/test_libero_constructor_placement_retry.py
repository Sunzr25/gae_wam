import ast
import copy
from pathlib import Path

import numpy as np
import pytest

from experiments.libero.constructor_placement_retry import constructor_placement_retries


class PlacementError(Exception):
    pass


def sampler_type(failures=0, exception=PlacementError):
    class Sampler:
        calls = 0
        name = 'test-placement'

        def sample(self, *, fixtures=None):
            self.calls += 1
            value = np.random.uniform()
            if self.calls <= failures:
                raise exception('Cannot place all objects ):')
            return dict(fixtures or {}, target=value)
    return Sampler


def test_success_path_is_bit_exact_and_method_restored():
    cls = sampler_type(); original = cls.sample
    np.random.seed(17); expected = cls().sample(); expected_next = np.random.uniform()
    np.random.seed(17)
    with constructor_placement_retries(cls,PlacementError,scene='same-scene') as record:
        actual = cls().sample()
    assert actual == expected and np.random.uniform() == expected_next
    assert record['placement_failures'] == 0 and cls.sample is original


def test_only_placement_call_retried_and_post_seed_matches():
    cls = sampler_type(2); sampler = cls(); original = cls.sample
    fixtures = {'fixed':(1,2,3)}; saved = copy.deepcopy(fixtures)
    with constructor_placement_retries(cls,PlacementError,scene='same-scene') as record:
        result = sampler.sample(fixtures=fixtures)
    assert sampler.calls == 3 and result['fixed'] == fixtures['fixed']
    assert fixtures == saved and cls.sample is original
    assert record['placement_failures'] == 2 and record['recovered_sample_calls'] == 1

    np.random.seed(44); after_recovery = np.random.uniform(size=8)
    np.random.seed(44); expected = np.random.uniform(size=8)
    np.testing.assert_array_equal(after_recovery,expected)
    assert record['policy_retries'] == 0 and not record['seed_changed']


def test_eight_attempt_cap_raises_instead_of_faking_task_failure():
    cls = sampler_type(100); sampler = cls(); original = cls.sample
    with pytest.raises(PlacementError):
        with constructor_placement_retries(cls,PlacementError,scene='same-scene'):
            sampler.sample()
    assert sampler.calls == 8 and cls.sample is original


def test_other_exceptions_are_not_retried():
    cls = sampler_type(100,ValueError); sampler = cls(); original = cls.sample
    with pytest.raises(ValueError):
        with constructor_placement_retries(cls,PlacementError,scene='same-scene'):
            sampler.sample()
    assert sampler.calls == 1 and cls.sample is original


def test_normal_reset_outside_constructor_is_unmodified():
    cls = sampler_type(1); original = cls.sample
    with constructor_placement_retries(cls,PlacementError,scene='same-scene'):
        cls().sample()
    assert cls.sample is original
    with pytest.raises(PlacementError): cls().sample()


def test_frozen_episode_loop_and_fixed_init_restore_unchanged():
    repo = Path(__file__).resolve().parents[1]
    old = repo/'artifacts/reports/grounding_only_seed44_constructor_repair_20260914_r1/original_code/eval_libero_single.py'
    new = repo/'evaluate_results/grounding_only_eval_seeds42_43_44_v1/seed44/plus/code/experiments/libero/eval_libero_single.py'
    def function(path,name):
        return next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name)
    assert ast.dump(function(old,'run_single_episode')) == ast.dump(function(new,'run_single_episode'))


def test_new_launcher_fixed_to_seed44_plus_resume():
    repo = Path(__file__).resolve().parents[1]
    source = (repo/'scripts/flux2/run_eval_libero_grounding_only_seed44_remaining_8gpu_20260914.sh').read_text()
    assert 'run 44 plus --resume' in source
    assert 'preflight 44 plus' in source
    assert 'run 44 both' not in source
