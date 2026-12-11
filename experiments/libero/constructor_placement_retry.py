"""Bounded recovery for constructor-only object placement failures."""
from contextlib import contextmanager
import logging


@contextmanager
def constructor_placement_retries(sampler_class, placement_error, *, scene, max_attempts=8):
    if max_attempts < 1:
        raise ValueError('max_attempts must be positive')
    original_sample = sampler_class.sample
    record = dict(scope='environment_constructor_only', max_attempts_per_sample=max_attempts,
                  placement_failures=0, recovered_sample_calls=0,
                  policy_retries=0, seed_changed=False)

    def sample_with_retry(sampler, *args, **kwargs):
        for attempt in range(1, max_attempts + 1):
            try:
                result = original_sample(sampler, *args, **kwargs)
            except placement_error:
                record['placement_failures'] += 1
                logging.warning('Constructor placement failed %s/%s: scene=%s sampler=%s; '
                                'no policy has run and no evaluation seed is changed.',
                                attempt, max_attempts, scene, getattr(sampler, 'name', 'unknown'))
                if attempt == max_attempts:
                    raise
            else:
                if attempt > 1:
                    record['recovered_sample_calls'] += 1
                return result

    sampler_class.sample = sample_with_retry
    try:
        yield record
    finally:
        sampler_class.sample = original_sample


def construct_environment(env_class, env_args):

    from robosuite.utils.errors import RandomizationError
    from robosuite.utils.placement_samplers import SequentialCompositeSampler

    with constructor_placement_retries(SequentialCompositeSampler, RandomizationError,
                                      scene=str(env_args['bddl_file_name'])) as record:
        env = env_class(**env_args)
    env._constructor_placement_recovery = dict(record)
    return env
