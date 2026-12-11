"""Prepare/run a bounded, four-arm RoboTwin replan pilot, never a full eval."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import csv
import difflib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
import time

import yaml

REPO = Path(__file__).resolve().parents[2]
SHARED = Path('/data/user/mask3dimagewam/maskimagewam')
BUNDLE = SHARED / 'artifacts/launch_bundles/robotwin_imagewam_full50_eval_20260910_r2_official'
ORIGINAL_REFERENCES = {
    'imagewam': Path('/data/user/mask3dimagewam/runs/robotwin-imagewam-full50-eval-20260910/clean30k-eval-EKjLttKm/evaluation'),
    'effectwam': Path('/data/user/mask3dimagewam/runs/robotwin-geoeffect-full50-eval-20260911/eval-miMag5xH/evaluation'),
}
SNAPSHOT = SHARED / 'artifacts/launch_bundles/robotwin_replan_pilot_20260915_r1/reference'
REFERENCES = {method: SNAPSHOT / method for method in ORIGINAL_REFERENCES}
TASKS = ['click_alarmclock', 'pick_diverse_bottles', 'place_cans_plasticbox', 'open_microwave', 'handover_block']
PHASES = {'random': ('demo_randomized', 10, 8_710_000), 'clean': ('demo_clean', 5, 8_610_000)}
ARMS = [('imagewam', 16), ('effectwam', 16), ('imagewam', 8), ('effectwam', 8)]
OLD_TASK = 'robotwin_imagewam_full50_eval_20260910'
SCRIPT = 'scripts/analysis/robotwin_replan_pilot_20260915.py'
OBSERVER = 'scripts/analysis/robotwin_replan_observer_20260915.py'
MAX_POLICY_EPISODES = 300
MAX_EXPERT_CANDIDATES_PER_UNIT = 100
INSTRUCTION_SELECTION_SEED = 20260915
PINNED_FILES = ('third_party/RoboTwin/script/eval_policy.py',
                'experiments/robotwin/imagewam_policy/deploy_policy.py',
                'experiments/robotwin/eval_robotwin_single.py',
                'third_party/RoboTwin/script/eval_seed_manifest.py',
                'scripts/analysis/build_robotwin_expert_seed_manifest.py')


def snapshot_sources():
    """One-time CPU copy: avoid changing private running-evaluation permissions."""
    SNAPSHOT.mkdir(parents=True, exist_ok=False)
    copied = []
    for method, original in ORIGINAL_REFERENCES.items():
        files = ['manifest.json', 'clean_resolved.yaml', 'random_resolved.yaml',
                 f'code/configs/task/{OLD_TASK}.yaml', *[f'code/{p}' for p in PINNED_FILES]]
        for relative in files:
            source = original / relative
            destination = REFERENCES[method] / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            destination.chmod(0o644)
            if source.read_bytes() != destination.read_bytes():
                raise ValueError(f'Snapshot copy differs: {source}')
            copied.append(dict(method=method, source=str(source), snapshot=str(destination)))
    write_json(SNAPSHOT / 'provenance.json', dict(files=copied, historical_directories_modified=False,
        note='Small metadata/evaluator snapshot only; no checkpoint copies or full model hashes.'))


def load(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    with Path(path).open('x') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write('\n')


def remap(value, replacements):
    if isinstance(value, dict):
        return {k: remap(v, replacements) for k, v in value.items()}
    if isinstance(value, list):
        return [remap(v, replacements) for v in value]
    if isinstance(value, str):
        for old, new in replacements:
            value = value.replace(str(old), str(new))
    return value


def differences(a, b, path=''):
    if isinstance(a, dict) and isinstance(b, dict):
        return [r for k in sorted(a.keys() | b.keys()) for r in differences(a.get(k), b.get(k), f'{path}.{k}'.strip('.'))]
    return [] if a == b else [dict(path=path, before=a, after=b)]


def update_overrides(overrides, changes):
    result = []
    remaining = dict(changes)
    for item in overrides:
        key = item.split('=', 1)[0]
        result.append(f'{key}={remaining.pop(key)}' if key in remaining else item)
    result += [f'{key}={value}' for key, value in remaining.items()]
    return result


def tag(checkpoint):
    parts = Path(checkpoint).parts
    i = parts.index('runs')
    return '_'.join(parts[i + 1:i + 3])


def result_dir(packet, manifest, method, replan, phase, task):
    return packet / 'code/evaluate_results/robotwin' / tag(manifest['sources'][method]['checkpoint']) / f'{phase}-{method}-r{replan}' / task


def seed_paths(packet, phase, task):
    root = packet / 'seeds' / phase / task
    return root / 'shard.json', root / 'manifest.json'


def patch_observer(source):
    edits = [
        ('from eval_seed_manifest import load_task_records\n',
         'from eval_seed_manifest import load_task_records\nfrom replan_pilot_observer import episode_begin, observe_start, finish_record\n'),
        ('        TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)\n        if fixed_record is None:',
         '        episode_begin(args["eval_episode_state_path"], now_id, now_seed)\n        TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)\n        if fixed_record is None:'),
        ('            eval_func(TASK_ENV, model, observation)\n',
         '            if TASK_ENV.take_action_cnt == 0:\n                observe_start(TASK_ENV, observation, model, args["eval_episode_state_path"], now_id, now_seed)\n            eval_func(TASK_ENV, model, observation)\n'),
        ('        _append_episode_end_state(args.get("eval_episode_state_path"), end_state_record)\n',
         '        end_state_record = finish_record(end_state_record, model)\n        _append_episode_end_state(args.get("eval_episode_state_path"), end_state_record)\n'),
    ]
    for old, new in edits:
        if source.count(old) != 1:
            raise ValueError('Frozen evaluator instrumentation anchor changed; refuse automatic adaptation')
        source = source.replace(old, new)
    return source


def normalize_deployment(cfg):
    return {key: cfg[key] for key in ('mixed_precision', 'model')} | {
        'processor': cfg['data']['train']['processor'],
        'num_frames': cfg['data']['train']['num_frames'],
        'action_video_freq_ratio': cfg['data']['train']['action_video_freq_ratio'],
    }


def prepare(packet):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    if packet.exists():
        raise FileExistsError(f'Refuse overwrite: {packet}')
    references = {method: load(path / 'manifest.json') for method, path in REFERENCES.items()}
    sources = {method: value['source'] for method, value in references.items()}
    file_stats = {}
    for method, source in sources.items():
        train = yaml.safe_load(Path(source['config']).read_text())
        if source['step'] != 30000 or train['seed'] != 42 or train['max_steps'] != 30000:
            raise ValueError('Require actual final step30000, training seed42')
        for key in ('checkpoint', 'config', 'stats'):
            path = Path(source[key])
            with path.open('rb') as handle:
                handle.read(1)
            file_stats[str(path)] = dict(bytes=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
    if load(sources['imagewam']['stats']) != load(sources['effectwam']['stats']):
        raise ValueError('Normalization differs across methods')
    for relative in PINNED_FILES:
        if (REFERENCES['imagewam'] / 'code' / relative).read_bytes() != (REFERENCES['effectwam'] / 'code' / relative).read_bytes():
            raise ValueError(f'Historical evaluator sources differ: {relative}')
    packet.mkdir(parents=True)
    code = packet / 'code'
    code.mkdir()
    with tarfile.open(BUNDLE / 'source.tar') as archive:
        archive.extractall(code, filter='data')

    for relative in PINNED_FILES:
        shutil.copyfile(REFERENCES['imagewam'] / 'code' / relative, code / relative)
    for relative in (SCRIPT, OBSERVER):
        shutil.copyfile(REPO / relative, code / relative)
    simulator = code / 'third_party/RoboTwin'
    (simulator / 'assets').symlink_to(SHARED / 'third_party/RoboTwin/assets', target_is_directory=True)
    (simulator / 'envs/curobo').symlink_to(SHARED / 'third_party/RoboTwin/envs/curobo', target_is_directory=True)
    (simulator / 'policy').mkdir(exist_ok=True)
    (simulator / 'policy/imagewam_policy').symlink_to(code / 'experiments/robotwin/imagewam_policy', target_is_directory=True)
    evaluator = simulator / 'script/eval_policy.py'
    before = evaluator.read_text()
    after = patch_observer(before)
    evaluator.write_text(after)
    shutil.copyfile(REPO / OBSERVER, simulator / 'script/replan_pilot_observer.py')
    (packet / 'private_observer.diff').write_text(''.join(difflib.unified_diff(before.splitlines(True), after.splitlines(True), fromfile='formal/eval_policy.py', tofile='pilot/eval_policy.py')))
    for directory in ('assets', 'resolved_configs', 'logs', 'seeds', 'audit'):
        (packet / directory).mkdir()
    limits = yaml.safe_load((simulator / 'task_config/_eval_step_limit.yml').read_text())
    for task in TASKS:
        if task not in limits or not (simulator / f'envs/{task}.py').is_file():
            raise ValueError(f'Missing selected task: {task}')
    configs, commands, config_diffs = {}, {}, []
    allowed = {'output_dir', 'EVALUATION.output_dir', 'EVALUATION.robotwin_root',
               'EVALUATION.dataset_stats_path', 'EVALUATION.task_name', 'EVALUATION.eval_num_episodes',
               'EVALUATION.eval_seed_manifest', 'EVALUATION.replan_steps', 'data.train.pretrained_norm_stats'}
    for method, reference in references.items():
        source_packet = REFERENCES[method]
        stats = packet / 'assets' / f'{method}_dataset_stats.json'
        shutil.copyfile(sources[method]['stats'], stats)
        shutil.copyfile(sources[method]['config'], packet / 'assets' / f'{method}_training_config.yaml')
        original_packet = Path(reference['packet'])
        replacements = [(original_packet / 'assets/dataset_stats.json', stats), (original_packet, packet)]
        task_cfg = remap(yaml.safe_load((source_packet / f'code/configs/task/{OLD_TASK}.yaml').read_text()), replacements)
        task_name = f'robotwin_replan_pilot_{method}_20260915'
        (code / f'configs/task/{task_name}.yaml').write_text('# @package _global_\n' + yaml.safe_dump(task_cfg, sort_keys=False))
        for phase, (_, episodes, _) in PHASES.items():
            parent = yaml.safe_load((source_packet / f'{phase}_resolved.yaml').read_text())
            for replan in (16, 8):
                key = f'{method}_r{replan}_{phase}'
                overrides = update_overrides(remap(reference['command_overrides'][phase], replacements), {
                    'task': task_name, 'EVALUATION.task_name': TASKS[0],
                    'EVALUATION.eval_num_episodes': episodes, 'EVALUATION.replan_steps': replan,
                    'EVALUATION.eval_seed_manifest': str(seed_paths(packet, phase, TASKS[0])[1]),
                    'EVALUATION.output_dir': str(packet / f'{phase}-{method}-r{replan}'),
                    'output_dir': str(packet / 'hydra' / key),
                })
                with initialize_config_dir(config_dir=str(code / 'configs'), version_base='1.3'):
                    cfg = OmegaConf.to_container(compose(config_name='sim_robotwin', overrides=overrides), resolve=True)
                diff = differences(parent, cfg)
                unexpected = [d for d in diff if d['path'] not in allowed]
                if unexpected:
                    raise ValueError(f'Unexpected formal-to-pilot config changes: {unexpected}')
                if cfg['EVALUATION']['action_horizon'] != 16 or cfg['EVALUATION']['num_inference_steps'] != 10:
                    raise ValueError('Do not change horizon/denoising in this pilot')
                if cfg['model'].get('mask_enabled') or cfg['model'].get('geometric_effect', {}).get('enabled'):
                    raise ValueError('Deployment must be the existing action-only graph')
                configs[key] = cfg
                commands[key] = overrides
                config_diffs.append(dict(arm=key, differences=diff))
                (packet / 'resolved_configs' / f'{key}.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    reference_deployment = normalize_deployment(next(iter(configs.values())))
    for cfg in configs.values():
        if normalize_deployment(cfg) != reference_deployment:
            raise ValueError('Public model/processor graph differs across arms')

    model = reference_deployment['model']
    for key in ('flux2_model_path', 'ae_model_path'):
        with Path(model[key]).open('rb') as handle:
            handle.read(1)
    qwen = Path(model['qwen3_model_spec'])
    for name in set(load(qwen / 'model.safetensors.index.json')['weight_map'].values()):
        with (qwen / name).open('rb') as handle:
            handle.read(1)
    for relative in ('objects', 'background_texture/seen', 'background_texture/unseen', 'embodiments/aloha-agilex'):
        path = simulator / 'assets' / relative
        if not path.is_dir() or not os.access(path, os.R_OK | os.X_OK):
            raise PermissionError(path)
    pair_diffs = []
    for method in references:
        for phase in PHASES:
            a, b = configs[f'{method}_r16_{phase}'], configs[f'{method}_r8_{phase}']
            diff = differences(a, b)
            if {d['path'] for d in diff} != {'EVALUATION.replan_steps', 'EVALUATION.output_dir', 'output_dir'}:
                raise ValueError(f'Not a single-factor replan change: {diff}')
            pair_diffs.append(dict(method=method, phase=phase, differences=diff))
    write_json(packet / 'resolved_configs/config_diff.json', dict(parent_child=config_diffs, r16_vs_r8=pair_diffs))
    manifest = dict(format='robotwin_replan_pilot_v1', packet=str(packet), sources=sources,
        source_packets={k: str(v) for k, v in ORIGINAL_REFERENCES.items()},
        readable_reference_snapshot=str(SNAPSHOT), source_file_stats=file_stats,
        task_order=TASKS, task_step_limits={task: limits[task] for task in TASKS},
        phases={p: dict(task_config=c, episodes=n, candidate_start=s) for p, (c,n,s) in PHASES.items()},
        arms=ARMS, policy_episode_budget=MAX_POLICY_EPISODES,
        expert_candidate_budget=MAX_EXPERT_CANDIDATES_PER_UNIT * len(PHASES) * len(TASKS),
        max_candidates_per_unit=MAX_EXPERT_CANDIDATES_PER_UNIT,
        instruction_selection_seed=INSTRUCTION_SELECTION_SEED, policy_inference_seed=42, training_seed=42,
        commands=commands, frozen_source_bundle=str(BUNDLE / 'source.tar'),
        task_selection='Post-hoc development panel: static contact, grasp, container placement, articulated object, handoff. Not selected by new rollout outcomes.',
        seed_selection='New candidate ranges; official expert admission once per phase/task, deterministic unseen instruction, shared by all four arms; no policy-outcome filtering.',
        initial_identity='Exact native RGB of all three cameras plus proprio, episode/scene seed/instruction; checked before first policy action of subsequent arms. Not a full hidden simulator-state proof.',
        retry_policy='No automatic retries or implicit resume. Incomplete/failed jobs require inspection; never replace seeds.',
        checkpoint_selection='Fixed existing final 30k weights for both methods',
        runtime_not_tested=['GPU policy loading', 'SAPIEN rendering', 'expert seed admission', 'cross-arm initial RGB equality'],
        evaluation_started=False, training_started=False)
    write_json(packet / 'manifest.json', manifest)
    write_json(packet / 'budget_ledger.json', dict(policy_reserved=0, policy_limit=MAX_POLICY_EPISODES, jobs={}, run_started=False))
    (packet / 'README.md').write_text(
        '# RoboTwin replan development pilot\n\n'
        'ImageWAM / EffectWAM × replan 16 / 8. Horizon16, denoise10, BF16, Qwen128 unchanged.\n'
        '5 tasks × (10 Random + 5 Clean) × 4 arms = 300 policy episodes. '
        'At most 100 expert candidates per phase/task (1000 total); these are separate from policy rollouts.\n\n'
        'First random task is the 40-rollout pilot. Check starts/results before continuing. '
        'Only an explicit run starts jobs; preparation is CPU-only. No automatic retry/resume.\n\n'
        'Results are exploratory development results, not replacements for the existing full-50 table. '
        'New jointly frozen expert-admitted scenes differ from historical unpaired evaluation. '
        'Compare r8 to r16 within this panel, not to historical rates.\n\n'
        'Full simulator hidden-state equality is not certified. Exact initial RGB/proprio is checked; '
        'a mismatch stops the unit before the next policy action. Videos use the unchanged evaluator.\n')
    print(json.dumps(dict(prepared=str(packet), policy_rollouts=300, gpu_jobs_started=0), indent=2), flush=True)
    return manifest


class Budget:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.value = load(path)

    def save(self):
        temporary = self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.value, indent=2))
        temporary.replace(self.path)

    def reserve(self, key, episodes, command):
        with self.lock:
            if key in self.value['jobs']:
                raise RuntimeError(f'Duplicate job/retry refused: {key}')
            if self.value['policy_reserved'] + episodes > self.value['policy_limit']:
                raise RuntimeError('Policy episode budget exceeded')
            self.value['policy_reserved'] += episodes
            self.value['jobs'][key] = dict(status='started', reserved_episodes=episodes, command=command, started_unix=time.time())
            self.save()

    def finish(self, key, **values):
        with self.lock:
            self.value['jobs'][key].update(values)
            self.save()


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def check_arm(directory, expected, replan, reference=None):
    starts = read_rows(directory / 'initial_observations.jsonl')
    records = read_rows(directory / 'episode_end_states.jsonl')
    admitted = read_rows(directory / 'policy_episode_starts.jsonl')
    if len(records) != len(expected) or len(starts) != len(expected) or len(admitted) != len(expected):
        raise ValueError('Incomplete or duplicate episode records')
    for i, (row, start, exp) in enumerate(zip(records, starts, expected)):
        if (row['episode_idx'], row['seed'], row['instruction']) != (i, exp['seed'], exp['instructions']['unseen']):
            raise ValueError('Outcome identity differs from frozen scene/instruction')
        if (start['episode_idx'], start['seed'], start['instruction']) != (row['episode_idx'], row['seed'], row['instruction']):
            raise ValueError('Initial observation identity differs from outcome')
        if admitted[i]['episode_idx'] != i or admitted[i]['seed'] != row['seed']:
            raise ValueError('Episode-start ledger identity differs')
        if type(row['success']) is not bool:
            raise ValueError('Unknown/non-boolean outcome')
        if not row['success'] and row['take_action_cnt'] < row['step_lim']:
            raise ValueError('Technical/early termination cannot be counted as task failure')
        measurement = row['replan_pilot']
        if (measurement['replan_steps'], measurement['action_horizon'], measurement['num_inference_steps']) != (replan, 16, 10):
            raise ValueError('Runtime inference protocol drift')
        if measurement['policy_steps'] != row['take_action_cnt']:
            raise ValueError('Control-step mapping differs')
        if measurement['inference_calls'] != (measurement['policy_steps'] + replan - 1) // replan:
            raise ValueError('Actual replan frequency differs from configured execution length')
    if reference is not None and starts != read_rows(reference / 'initial_observations.jsonl'):
        raise ValueError('Initial RGB/proprio mismatch across arms')
    suffix = 'random' if 'random-' in directory.parent.name else 'clean'
    text = (directory / f'_result_{suffix}.txt').read_text().splitlines()
    rate = float(next(line for line in reversed(text) if line.strip()))
    if abs(rate - sum(row['success'] for row in records) / len(records)) > 1e-10:
        raise ValueError('Formal success summary differs from rollout records')
    return records


def job_environment(packet, gpu, key):
    env = os.environ.copy()
    for name in ('LOCAL_RANK', 'RANK', 'WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT'):
        env.pop(name, None)
    cache = packet / 'cache' / key
    for variable, subdir in {'XDG_CACHE_HOME': 'xdg', 'HF_HOME': 'hf', 'MPLCONFIGDIR': 'mpl',
                             'TORCH_EXTENSIONS_DIR': 'torch', 'TRITON_CACHE_DIR': 'triton',
                             'NUMBA_CACHE_DIR': 'numba', 'IMAGEWAM_WARP_CACHE_ROOT': 'warp'}.items():
        path = cache / subdir
        path.mkdir(parents=True, exist_ok=True)
        env[variable] = str(path)
    env.update(CUDA_VISIBLE_DEVICES=gpu, PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
               WANDB_DISABLED='true', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    flux = '/data/user/gae_wam/ImageWAM/third_party/flux2'
    env['PYTHONPATH'] = f'{packet}/code:{packet}/code/src:{flux}/src:{flux}'
    return env


def runtime_environment(packet, gpus):
    """No installs; use the same preexisting userspace renderer as formal eval."""
    driver = subprocess.check_output(['nvidia-smi', '-i', gpus[0], '--query-gpu=driver_version', '--format=csv,noheader'], text=True).strip()
    runtime = BUNDLE / 'runtime' / driver
    cache = packet / 'renderer'
    cache.mkdir()
    for name, lib in [('nvidia_icd.json', 'libGLX_nvidia.so.0'), ('10_nvidia.json', 'libEGL_nvidia.so.0')]:
        value = load(runtime / name)
        library = runtime / 'lib' / lib
        if not library.is_file():
            raise FileNotFoundError(library)
        value['ICD']['library_path'] = str(library)
        write_json(cache / name, value)
    os.environ.update(VK_ICD_FILENAMES=str(cache / 'nvidia_icd.json'),
                      __EGL_VENDOR_LIBRARY_FILENAMES=str(cache / '10_nvidia.json'),
                      SAPIEN_VULKAN_LIBRARY_PATH=str(runtime / 'lib/libvulkan.so.1'), PYOPENGL_PLATFORM='egl')
    os.environ['LD_LIBRARY_PATH'] = f'{runtime}/lib:' + os.environ.get('LD_LIBRARY_PATH', '')
    os.environ.pop('MUJOCO_GL', None)
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg is None:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    (cache / 'bin').mkdir()
    (cache / 'bin/ffmpeg').symlink_to(ffmpeg)
    os.environ['PATH'] = f'{cache}/bin:' + os.environ.get('PATH', '')
    os.environ['IMAGEIO_FFMPEG_EXE'] = ffmpeg


def run_unit(packet, manifest, budget, phase, task, gpu, stop):
    config, episodes, start = PHASES[phase]
    shard, seed_manifest = seed_paths(packet, phase, task)
    shard.parent.mkdir(parents=True)
    selector = 'scripts/analysis/build_robotwin_expert_seed_manifest.py'
    select_cmd = [sys.executable, selector, 'select', '--robotwin-root', str(packet / 'code/third_party/RoboTwin'),
        '--task-name', task, '--task-config', config, '--episodes', str(episodes), '--candidate-start', str(start),
        '--max-candidates', str(MAX_EXPERT_CANDIDATES_PER_UNIT), '--instruction-seed', str(INSTRUCTION_SELECTION_SEED), '--output', str(shard)]
    merge_cmd = [sys.executable, selector, 'merge', '--shard', str(shard), '--expected-task', task,
        '--task-config', config, '--episodes', str(episodes), '--instruction-seed', str(INSTRUCTION_SELECTION_SEED), '--output', str(seed_manifest)]
    for kind, cmd in [('expert', select_cmd), ('freeze', merge_cmd)]:
        if stop.is_set():
            return
        key = f'{phase}-{task}-{kind}'
        budget.reserve(key, 0, cmd)
        began = time.perf_counter()
        try:
            with (packet / 'logs' / f'{key}.log').open('x') as log:
                subprocess.run(cmd, cwd=packet / 'code', env=job_environment(packet, gpu, key), stdout=log, stderr=subprocess.STDOUT, check=True)
        except Exception:
            budget.finish(key, status='technical_error', elapsed_seconds=time.perf_counter() - began)
            stop.set()
            raise
        budget.finish(key, status='complete', elapsed_seconds=time.perf_counter() - began)
    expected = load(shard)['accepted']
    reference = None
    arms = ARMS if TASKS.index(task) % 2 == 0 else [ARMS[1], ARMS[0], ARMS[3], ARMS[2]]
    for method, replan in arms:
        if stop.is_set():
            return
        key = f'{phase}-{task}-{method}-r{replan}'
        directory = result_dir(packet, manifest, method, replan, phase, task)
        if directory.exists():
            raise FileExistsError(f'Do not overwrite/retry existing result: {directory}')
        overrides = update_overrides(manifest['commands'][f'{method}_r{replan}_{phase}'], {
            'EVALUATION.task_name': task, 'EVALUATION.eval_seed_manifest': str(seed_manifest),
            'gpu_id': gpu, 'output_dir': str(packet / 'hydra' / key),
        })
        command = [sys.executable, 'experiments/robotwin/eval_robotwin_single.py', *overrides]
        budget.reserve(key, episodes, command)
        env = job_environment(packet, gpu, key)
        env['ROBOTWIN_REPLAN_PILOT_CONTEXT'] = json.dumps(dict(episodes=episodes, arm=key))
        if reference is not None:
            env['ROBOTWIN_REPLAN_REFERENCE_STARTS'] = str(reference / 'initial_observations.jsonl')
        else:
            env.pop('ROBOTWIN_REPLAN_REFERENCE_STARTS', None)
        began = time.perf_counter()
        try:
            with (packet / 'logs' / f'{key}.log').open('x') as log:
                subprocess.run(command, cwd=packet / 'code', env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            records = check_arm(directory, expected, replan, reference)
        except Exception:
            budget.finish(key, status='technical_error', elapsed_seconds=time.perf_counter() - began)
            stop.set()
            raise
        budget.finish(key, status='complete', elapsed_seconds=time.perf_counter() - began,
                      episodes=len(records), successes=sum(r['success'] for r in records), result_dir=str(directory))
        if reference is None:
            reference = directory
        print(f'[complete] {key}: {sum(r["success"] for r in records)}/{len(records)}; matched starts PASS', flush=True)


def summarize(packet, output=None):
    manifest = load(packet / 'manifest.json')
    ledger = load(packet / 'budget_ledger.json')
    rows, rollouts, contrasts = [], [], []
    for phase in PHASES:
        for task in TASKS:
            available = [ledger['jobs'].get(f'{phase}-{task}-{m}-r{r}', {}).get('status') == 'complete' for m,r in ARMS]
            if not all(available):
                continue
            expected = load(seed_paths(packet, phase, task)[0])['accepted']
            reference = result_dir(packet, manifest, *ARMS[0], phase, task)
            unit = {}
            for method, replan in ARMS:
                directory = result_dir(packet, manifest, method, replan, phase, task)
                records = check_arm(directory, expected, replan, reference)
                unit[method, replan] = records
                rows.append(dict(phase=phase, task=task, method=method, replan_steps=replan, N=len(records),
                    successes=sum(r['success'] for r in records), success_percent=100 * sum(r['success'] for r in records) / len(records),
                    inference_calls=sum(r['replan_pilot']['inference_calls'] for r in records),
                    inference_seconds=sum(r['replan_pilot']['inference_seconds'] for r in records),
                    rollout_wall_seconds=sum(r['replan_pilot']['rollout_wall_seconds'] for r in records)))
                rollouts += [dict(phase=phase, task=task, method=method, replan_steps=replan, **r) for r in records]
            for method in REFERENCES:
                a, b = unit[method, 8], unit[method, 16]
                n10 = sum(x['success'] and not y['success'] for x,y in zip(a,b))
                n01 = sum(y['success'] and not x['success'] for x,y in zip(a,b))
                contrasts.append(dict(phase=phase, task=task, method=method, N=len(a),
                    r8_success=sum(r['success'] for r in a), r16_success=sum(r['success'] for r in b),
                    only_r8_success=n10, only_r16_success=n01, delta_pp=100*(n10-n01)/len(a)))
    report = dict(complete=len(rows)==40, completed_matched_units=len(rows)//4, total_units=10,
                  policy_reserved=ledger['policy_reserved'], policy_budget=300,
                  rows=rows, contrasts=contrasts, note='Exploratory development panel; no population significance claim; partial units remain in raw logs/ledger, not padded as failures.')
    overall = []
    for phase in PHASES:
        selected = [r for r in contrasts if r['phase']==phase]
        if not selected:
            continue
        rates = {}
        for method in REFERENCES:
            sub = [r for r in selected if r['method']==method]
            n = sum(r['N'] for r in sub)
            s8, s16 = sum(r['r8_success'] for r in sub), sum(r['r16_success'] for r in sub)
            rates[method] = 100*(s8-s16)/n
            overall.append(dict(phase=phase, method=method, N=n, r8_success=s8, r16_success=s16,
                                delta_pp=rates[method], only_r8_success=sum(r['only_r8_success'] for r in sub),
                                only_r16_success=sum(r['only_r16_success'] for r in sub)))
        overall.append(dict(phase=phase, contrast='EffectWAM replan gain minus ImageWAM replan gain',
                            delta_pp=rates['effectwam']-rates['imagewam']))
    report['overall'] = overall
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / 'summary.json', report)
        write_json(output / 'rollouts.json', rollouts)
        for name, table in [('per_task.csv', rows), ('replan_contrasts.csv', contrasts)]:
            if table:
                with (output / name).open('x', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(table[0]))
                    writer.writeheader(); writer.writerows(table)
        (output / 'README.md').write_text('# Replan pilot results\n\nExploratory matched development results; not a replacement for the main full-50 table.\n\n' + json.dumps(overall, indent=2) + '\n')
    return report


def run(packet, gpus, pilot_only=False):
    manifest = load(packet / 'manifest.json')
    if len(gpus) not in range(1, 9) or len(set(gpus)) != len(gpus):
        raise ValueError('Provide 1–8 distinct scheduler-allocated GPU IDs')

    with (packet / 'run_started.json').open('x') as handle:
        json.dump(dict(gpus=gpus, pilot_only=pilot_only, started_unix=time.time()), handle)
    for name, expected in manifest['source_file_stats'].items():
        stat = Path(name).stat()
        if dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns) != expected:
            raise ValueError(f'Selected checkpoint/config/statistics changed: {name}')
    env = os.environ.copy(); env['CUDA_VISIBLE_DEVICES'] = ','.join(gpus)
    subprocess.run([sys.executable, '-c', f'import torch; assert torch.cuda.device_count()=={len(gpus)}, "Allocated GPU count mismatch"'], env=env, check=True)
    runtime_environment(packet, gpus)
    budget = Budget(packet / 'budget_ledger.json')
    budget.value['run_started'] = True; budget.save()
    stop = threading.Event()
    units = [(phase, task) for phase in PHASES for task in TASKS]
    started = time.perf_counter()
    run_unit(packet, manifest, budget, *units[0], gpus[0], stop)
    pilot = summarize(packet, packet / 'pilot_report')
    if pilot['completed_matched_units'] != 1:
        raise ValueError('Pilot has no complete matched four-arm unit')
    print(f'[pilot PASS] elapsed_seconds={time.perf_counter()-started:.1f}; continue based on protocol, never winner', flush=True)
    if not pilot_only:

        for offset in range(1, len(units), len(gpus)):
            batch = units[offset:offset+len(gpus)]
            with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                futures = [pool.submit(run_unit, packet, manifest, budget, *unit, gpus[i], stop) for i,unit in enumerate(batch)]
                for future in futures:
                    try:
                        future.result()
                    except Exception:
                        stop.set()
                        raise
    report = summarize(packet, packet / 'summary')
    print(json.dumps({k: report[k] for k in ('complete','completed_matched_units','policy_reserved','overall')}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare','run','summarize'])
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--gpu-ids', help='Only IDs explicitly allocated to this job; required for run')
    parser.add_argument('--pilot-only', action='store_true')
    parser.add_argument('--output', type=Path, help='New summary directory')
    args = parser.parse_args()
    packet = args.packet.absolute()
    if args.mode == 'prepare':
        prepare(packet)
    elif args.mode == 'run':
        if not args.gpu_ids:
            parser.error('--gpu-ids is required; idle GPUs are not an allocation')
        run(packet, args.gpu_ids.split(','), args.pilot_only)
    else:
        print(json.dumps(summarize(packet, args.output), indent=2))


if __name__ == '__main__':
    main()
