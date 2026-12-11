"""Observation-only Figure 3 recorder and durable, no-retry episode ledger."""
from __future__ import annotations

import ast
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import textwrap
import time

import numpy as np
from PIL import Image

CAMERAS = ('agentview', 'robot0_eye_in_hand')


def dump(path, data):
    path = Path(path)
    pending = path.with_suffix(path.suffix + '.tmp')
    with pending.open('w') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    pending.replace(path)


def initial_fingerprint(state):

    value = np.ascontiguousarray(np.asarray(state))
    h = hashlib.sha256()
    h.update(value.dtype.str.encode()); h.update(json.dumps(list(value.shape)).encode())
    h.update(value.tobytes(order='C'))
    return h.hexdigest()


def reserve_attempt(output, case_id, method, allocation):
    """Reserve before any model/env initialization."""
    output = Path(output)
    locked = json.loads((output / 'locked_candidates.json').read_text())['candidates']
    ids = [c['case_id'] for c in locked]
    if case_id not in ids or method not in ('imagewam', 'geoeffect'):
        raise ValueError('Not a locked method/instance')
    if not allocation or allocation.get('authority') not in ('user', 'scheduler') or not allocation.get('reference'):
        raise ValueError('Explicit task allocation required; GPU visibility is not allocation')
    if allocation.get('scope') != str(output.resolve()) or not allocation.get('cuda_visible_devices'):
        raise ValueError('Allocation must identify this bundle and a device')
    if len(str(allocation['cuda_visible_devices']).split(',')) != 1:
        raise ValueError('One visible device and one active policy worker only')
    if case_id != ids[0]:
        acceptance = output / 'pilot_acceptance.json'
        if not acceptance.is_file():
            raise ValueError('Pilot has not been accepted')
        approved = json.loads(acceptance.read_text())
        if not all(approved.get(k) is True for k in ('protocol_pass', 'visual_review_pass', 'resource_cost_review_pass')):
            raise ValueError('Pilot technical, visual and cost review required')

    with (output / 'budget.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = json.loads((output / 'budget_ledger.json').read_text())
        if ledger['hard_episode_limit'] != 12 or len(ledger['attempts']) >= 12:
            raise ValueError('12-attempt hard limit reached')
        if any(a['case_id'] == case_id and a['method'] == method for a in ledger['attempts']):
            raise ValueError('Already reserved/started/completed: no automatic retry')
        number = len(ledger['attempts']) + 1
        ledger['attempts'].append(dict(attempt=number, case_id=case_id, method=method,
            status='reserved', reserved_at=datetime.now(timezone.utc).isoformat(),
            recovery_type='R3', allocation=allocation, actual_episode_started=False))
        ledger.update(spent=number, remaining=12-number, allocation=allocation)
        dump(output / 'budget_ledger.json', ledger)
    return number


def update_attempt(output, number, **fields):
    output = Path(output)
    with (output / 'budget.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = json.loads((output / 'budget_ledger.json').read_text())
        ledger['attempts'][number-1].update(fields)
        dump(output / 'budget_ledger.json', ledger)


def no_retry_reset(original):
    """Remove the actual upstream retry loop, preserving normal-path postprocessing."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    function = tree.body[0]
    loops = [n for n in function.body if isinstance(n, ast.While)]
    if len(loops) != 1 or not isinstance(loops[0].body[0], ast.Try):
        raise ValueError('Upstream reset shape changed; audit before capture')
    attempt = loops[0].body[0].body[0]
    if ast.unparse(attempt) != 'obs = self.env.reset()':
        raise ValueError('Unexpected reset call; audit before capture')
    function.body[function.body.index(loops[0])] = copy.deepcopy(attempt)
    function.decorator_list = []
    namespace = dict(original.__globals__)
    exec(compile(ast.fix_missing_locations(tree), inspect.getsourcefile(original), 'exec'), namespace)
    return namespace[function.name]


class ObservationRecorder:
    def __init__(self, env, directory, expected_initial, wait_steps=30, reference=None):
        self.env = env
        self.directory = Path(directory)
        if self.directory.exists() and any(self.directory.iterdir()):
            raise FileExistsError(self.directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.expected_initial = expected_initial
        self.wait_steps = wait_steps
        self.reference = Path(reference) if reference else None
        self.steps = 0
        self.reset_count = 0
        self.initialized = False
        self.frames = []
        self.actions = []
        self.queries = []
        self.states = []
        self.pair_checks = []
        self.started = time.monotonic()
        self.write_seconds = 0.0

    def __getattr__(self, key):
        return getattr(self.env, key)

    def reset(self, *args, **kwargs):
        self.reset_count += 1
        if self.reset_count != 1:
            raise RuntimeError('No second episode reset permitted')
        return self.env.reset(*args, **kwargs)

    def set_init_state(self, state):
        if self.initialized or initial_fingerprint(state) != self.expected_initial:
            raise ValueError('Initial state mismatch or repeated initialization')
        self.initialized = True
        np.save(self.directory / 'input_initial_state.npy', np.asarray(state), allow_pickle=False)
        obs = self.env.set_init_state(state)
        self._save(obs, 'post_set_init_state')
        return obs

    def note_query(self, actions):
        self.queries.append(dict(query_index=len(self.queries), environment_step=self.steps,
                                 policy_control_step=self.steps-self.wait_steps,
                                 denormalized_chunk=np.asarray(actions).tolist()))

    def _save(self, obs, sampling):
        start = time.monotonic()
        state = np.asarray(self.env.get_sim_state()).copy() if hasattr(self.env, 'get_sim_state') else None
        self.states.append(state)
        if state is not None and not np.isfinite(state).all():
            raise ValueError('Nonfinite simulator state')
        for camera in CAMERAS:
            arr = np.asarray(obs[camera + '_image'])
            if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[-1] != 3:
                raise ValueError('Expected native RGB uint8 observation, no guessed conversion')
            target = self.directory / camera / f'{self.steps:06d}.png'
            target.parent.mkdir(exist_ok=True)
            Image.fromarray(arr.copy()).save(target)
            self.frames.append(dict(frame_index=self.steps, camera=camera, environment_step=self.steps,
                policy_control_step=self.steps-self.wait_steps if self.steps >= self.wait_steps else None,
                sampling=sampling, output=str(target), shape=list(arr.shape), native_resolution=True,
                orientation='unmodified observation; display uses evaluator 180-degree rotation',
                wrist_camera=camera=='robot0_eye_in_hand', video_time=None, video_fps=None))
        if self.steps in (0, self.wait_steps):
            np.save(self.directory / f'start_state_{self.steps:06d}.npy', state, allow_pickle=False) if state is not None else None
            if self.reference:
                errors = []
                for camera in CAMERAS:
                    other = np.asarray(Image.open(self.reference / camera / f'{self.steps:06d}.png'))
                    if not np.array_equal(other, obs[camera + '_image']):
                        errors.append(camera + '_rgb_mismatch')
                if state is None:
                    errors.append('sim_state_unknown')
                elif not np.array_equal(np.load(self.reference / f'start_state_{self.steps:06d}.npy'), state):
                    errors.append('sim_state_mismatch')
                self.pair_checks.append(dict(environment_step=self.steps, errors=errors))
                if errors:
                    raise ValueError('Paired start mismatch; stop without reseeding/retrying: ' + ','.join(errors))
        self.write_seconds += time.monotonic()-start

    def step(self, action):
        actual = np.asarray(action).copy()
        if not np.isfinite(actual).all():
            raise ValueError('Nonfinite executed action')
        row = dict(action_index=self.steps, environment_step_before=self.steps,
                   environment_step_after=self.steps+1, phase='stabilization' if self.steps < self.wait_steps else 'policy',
                   actual_env_step_action=actual.tolist(), action_dtype=str(actual.dtype),
                   query_index=len(self.queries)-1 if self.steps >= self.wait_steps else None,
                   query_offset=(self.steps-self.queries[-1]['environment_step']) if self.steps>=self.wait_steps and self.queries else None,
                   done=None, success=None, truncation=None, exception=None)
        self.actions.append(row)
        try:
            result = self.env.step(action)
            obs, reward, done, info = result
            self.steps += 1
            row.update(done=bool(done), reward=float(reward),
                       success=bool(info['success']) if isinstance(info,dict) and 'success' in info else None,
                       truncation=bool(info['TimeLimit.truncated']) if isinstance(info,dict) and 'TimeLimit.truncated' in info else None)
            self._save(obs, 'post_env_step')  
            return result
        except BaseException as exc:
            row['exception'] = f'{type(exc).__name__}: {exc}'
            raise

    def finish(self, success=None, exception=None, max_policy_steps=None):
        info = dict(actual_episode_started=self.initialized, environment_steps=self.steps,
            policy_control_steps=max(0,self.steps-self.wait_steps), wait_steps=self.wait_steps,
            success=success, success_source='formal run_single_episode return' if success is not None else None,
            exception=exception, outcome='technical_exception' if exception else 'success' if success else 'failure',
            evaluator_timeout=bool(exception is None and success is False and max_policy_steps is not None and self.steps>=max_policy_steps+self.wait_steps),
            elapsed_s=time.monotonic()-self.started, png_write_s=self.write_seconds,
            frame_count_per_camera=sum(f['camera']==CAMERAS[0] for f in self.frames),
            paired_start_checks=self.pair_checks, simulator_state_completeness='flattened simulator state only; controller/RNG state not claimed complete',
            control_frequency_hz=getattr(getattr(self.env,'env',None),'control_freq',None),
            video_playback_fps=None, raw_bytes=sum(p.stat().st_size for p in self.directory.rglob('*.png')))
        dump(self.directory/'episode.json', info)
        dump(self.directory/'frames.json', self.frames)
        dump(self.directory/'executed_actions.json', self.actions)
        dump(self.directory/'action_queries.json', self.queries)
        if self.states and all(s is not None for s in self.states):
            np.savez_compressed(self.directory/'recorded_sim_states.npz', states=np.stack(self.states))
        return info


def aligned_steps(lengths, wait_steps, slots=5):
    """None is a terminated cell, never a deceptively repeated end frame."""
    common = np.linspace(wait_steps, max(lengths), slots).round().astype(int).tolist()
    return common, [[step if step <= end else None for step in common] for end in lengths]
