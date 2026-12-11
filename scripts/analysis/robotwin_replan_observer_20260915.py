"""Read-only observation/inference instrumentation for the private replan pilot."""
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np


def read_rows(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def append(path, value):
    with Path(path).open('a') as handle:
        handle.write(json.dumps(value, sort_keys=True) + '\n')


def array_identity(value):
    array = np.ascontiguousarray(value)
    if not np.isfinite(array).all():
        raise ValueError('Non-finite initial observation')
    return dict(shape=list(array.shape), dtype=str(array.dtype), sha256=hashlib.sha256(array.tobytes()).hexdigest())


def initial_identity(observation, *, seed, episode_idx, instruction):
    return dict(seed=int(seed), episode_idx=int(episode_idx), instruction=instruction,
                cameras={camera: array_identity(observation['observation'][camera]['rgb'])
                         for camera in ('head_camera', 'left_camera', 'right_camera')},
                proprio=array_identity(observation['joint_action']['vector']))


def require_same_start(actual, expected):
    if actual != expected:
        fields = [key for key in actual.keys() | expected.keys() if actual.get(key) != expected.get(key)]
        raise ValueError(f'Paired initial observation mismatch: {fields}; do not change seed or retry')


def episode_begin(end_path, episode_idx, seed):
    """Write before admitted policy setup; interrupted starts cannot be replayed."""
    output = Path(end_path).parent
    ledger = output / 'policy_episode_starts.jsonl'
    context = json.loads(os.environ['ROBOTWIN_REPLAN_PILOT_CONTEXT'])
    rows = read_rows(ledger)
    if len(rows) >= context['episodes'] or int(episode_idx) != len(rows):
        raise RuntimeError('Episode budget/duplicate-start violation; automatic retry is disabled')
    append(ledger, dict(episode_idx=int(episode_idx), seed=int(seed), started_unix=time.time()))


def observe_start(env, observation, model, end_path, episode_idx, seed):
    identity = initial_identity(observation, seed=seed, episode_idx=episode_idx,
                                instruction=env.get_instruction())
    reference = os.environ.get('ROBOTWIN_REPLAN_REFERENCE_STARTS')
    if reference:
        rows = read_rows(reference)
        if int(episode_idx) >= len(rows):
            raise ValueError('Reference start is missing; cannot certify matching')
        require_same_start(identity, rows[int(episode_idx)])
    path = Path(end_path).parent / 'initial_observations.jsonl'
    if len(read_rows(path)) != int(episode_idx):
        raise ValueError('Duplicate/missing initial observation')
    append(path, identity)
    model._replan_pilot_measurement = dict(inference_calls=0, inference_seconds=0.0, start=time.perf_counter())
    if not getattr(model, '_replan_pilot_wrapped', False):
        original = model._infer_action_chunk

        def measured(*args, **kwargs):
            started = time.perf_counter()
            result = original(*args, **kwargs)
            values = model._replan_pilot_measurement
            values['inference_calls'] += 1
            values['inference_seconds'] += time.perf_counter() - started
            return result

        model._infer_action_chunk = measured
        model._replan_pilot_wrapped = True


def finish_record(record, model):
    values = model._replan_pilot_measurement
    record['replan_pilot'] = dict(
        replan_steps=model.replan_steps, action_horizon=model.action_horizon,
        num_inference_steps=model.num_inference_steps,
        inference_calls=values['inference_calls'], inference_seconds=values['inference_seconds'],
        rollout_wall_seconds=time.perf_counter() - values['start'],
        policy_steps=model.step_count,
    )
    return record
