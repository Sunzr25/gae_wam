"""Post-hoc, prompt-only episode router."""
from contextlib import contextmanager
import gc
import json
import os
from pathlib import Path
import random
import re
import time


RULES = {
    'version': 'fixed_contact_prompt_v1_20260915',
    'input': 'original episode instruction only; not task_id, phase, RGB or outcome',
    'target_pattern': r'\b(?:alarm[ -]?clock|clock|bell|stapler)\b',
    'contact_pattern': r'\b(?:click(?:s|ing)?|press(?:es|ing)?|tap(?:s|ping)?)\b|\bpush\b.*\bdown\b',
    'noncontact_pattern': r'\b(?:pick|grab|grasp|lift|move|carry|transfer|place|put|drop|slide|relocate|open|close|rotate|turn|toggle|shake|stack|hand\s+over)\b',
    'negation_pattern': r"\b(?:not|never|avoid|don['’]t)\b",
    'fixed_contact_method': 'imagewam',
    'otherwise_method': 'effectwam',
    'selection': 'Post-hoc development rule; identical for Clean and Random; no success-based task exceptions.',
}


def choose_route(instruction):
    text = ' '.join(instruction.casefold().split()) if isinstance(instruction, str) else ''
    if not text:
        return 'effectwam', 'unknown_instruction'
    if re.search(RULES['negation_pattern'], text):
        return 'effectwam', 'negated_or_ambiguous_instruction'
    if re.search(RULES['noncontact_pattern'], text):
        return 'effectwam', 'transport_articulation_or_mixed_intent'
    if re.search(RULES['target_pattern'], text) and re.search(RULES['contact_pattern'], text):
        return 'imagewam', 'known_target_fixed_contact_intent'
    return 'effectwam', 'default_or_ambiguous_intent'


@contextmanager
def isolated_load_rng(seed):
    """Loading happens after scene setup: do not consume that scene's RNG."""
    import numpy as np
    import torch
    py_state, np_state = random.getstate(), np.random.get_state()
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed)

            torch.random.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.manual_seed(seed)
            yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


class PromptGatedPolicy:
    def __init__(self, factory, usr_args, manifest):
        if manifest['routing_rules'] != RULES:
            raise ValueError('The prepared prompt gate and runtime rules differ')
        self.factory, self.usr_args, self.manifest = factory, dict(usr_args), manifest
        self.policy = None
        self.loaded_method = None
        self.episode_method = None
        self.instruction = None
        self.episode_idx = -1
        self.route_log = Path(usr_args['eval_output_dir']) / 'route_decisions.jsonl'

        self.route_log.parent.mkdir(parents=True, exist_ok=True)
        with self.route_log.open('x'):
            pass

    def reset(self):
        self.episode_idx += 1
        self.episode_method = self.instruction = None
        if self.policy is not None:
            self.policy.reset()

    def _select(self, instruction):
        import torch
        method, reason = choose_route(instruction)
        elapsed = 0.0
        if method != self.loaded_method:

            self.policy = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            args = dict(self.usr_args)
            source = self.manifest['sources'][method]
            args.update(ckpt_setting=source['checkpoint'], dataset_stats_path=source['stats'])
            began = time.perf_counter()
            with isolated_load_rng(int(args['seed'])):
                self.policy = self.factory(args)
            elapsed = time.perf_counter() - began
            if (self.policy.loaded_checkpoint_step, self.policy.action_horizon,
                    self.policy.replan_steps, self.policy.num_inference_steps) != (30000, 16, 16, 10):
                raise ValueError('Selected policy is not final30k / horizon16 / replan16 / denoise10')
            self.policy.reset()
            self.loaded_method = method
        self.episode_method, self.instruction = method, instruction
        record = dict(episode_idx=self.episode_idx, instruction=instruction, method=method,
            reason=reason, rule_version=RULES['version'],
            checkpoint=self.manifest['sources'][method]['checkpoint'],
            dataset_stats=self.manifest['sources'][method]['stats'],
            loaded_checkpoint_step=self.policy.loaded_checkpoint_step,
            training_seed=42, evaluation_seed=int(self.usr_args['seed']),
            task=self.usr_args['task_name'], task_config=self.usr_args['task_config'],
            action_horizon=self.policy.action_horizon, replan_steps=self.policy.replan_steps,
            num_inference_steps=self.policy.num_inference_steps,
            load_seconds=elapsed, selection_before_first_action=True)
        with self.route_log.open('a') as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')

    def step(self, task_env, observation):
        instruction = task_env.get_instruction()
        if self.episode_method is None:
            if self.episode_idx < 0:
                raise RuntimeError('Official evaluator must reset before starting an episode')
            self._select(instruction)
        elif instruction != self.instruction:
            raise RuntimeError('Instruction changed mid-episode; do not switch policy or hide it')

        return self.policy.step(task_env, observation)

    def should_request_observation(self):
        return True if self.episode_method is None else self.policy.should_request_observation()

    def print_timing_rollout(self, **kwargs):
        if self.policy is not None:
            return self.policy.print_timing_rollout(**kwargs)


def get_gated_model(factory, usr_args):
    manifest = json.loads(Path(os.environ['ROBOTWIN_PROMPT_GATE_MANIFEST']).read_text())
    return PromptGatedPolicy(factory, usr_args, manifest)
