"""Prepare or explicitly run the separate prompt-gated RoboTwin evaluation."""
import argparse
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

import yaml

from experiments.robotwin.prompt_gate_policy import RULES, choose_route
from scripts.analysis.robotwin_replan_pilot_20260915 import (
    BUNDLE, REFERENCES, ORIGINAL_REFERENCES, PINNED_FILES, OLD_TASK, SHARED,
    differences, job_environment, load, normalize_deployment, remap,
    runtime_environment, tag, update_overrides, write_json,
)
from scripts.analysis.summarize_robotwin_imagewam_full50_eval_20260910 import task_records

REPO = Path(__file__).resolve().parents[2]
SCRIPT = 'scripts/analysis/robotwin_prompt_gate_eval_20260915.py'
POLICY = 'experiments/robotwin/prompt_gate_policy.py'
HELPERS = ('scripts/analysis/robotwin_replan_pilot_20260915.py',
           'scripts/analysis/summarize_robotwin_imagewam_full50_eval_20260910.py')
SMOKE_TASKS = ['click_alarmclock', 'move_stapler_pad', 'open_microwave']


def patch_policy(source):
    old = 'def get_model(usr_args: Dict[str, Any]):\n'
    if source.count(old) != 1:
        raise ValueError('Frozen policy entry changed; inspect before adapting')
    return source.replace(old, 'def _get_single_model(usr_args: Dict[str, Any]):\n') + (
        '\n\n# Isolated prompt-gated experiment; original evaluator is unmodified.\n'
        'def get_model(usr_args):\n'
        '    from experiments.robotwin.prompt_gate_policy import get_gated_model\n'
        '    return get_gated_model(_get_single_model, usr_args)\n')


def audit_templates(simulator, tasks):
    """Only language coverage, never outcomes."""
    object_dirs = {'click_alarmclock': '046_alarm-clock', 'click_bell': '050_bell',
                   'press_stapler': '048_stapler', 'move_stapler_pad': '048_stapler'}
    rows = []
    for task in tasks:
        path = simulator / f'description/task_instruction/{task}.json'
        templates = load(path)['unseen']
        descriptions = ['the object']
        if task in object_dirs:
            descriptions = [f'the {text}' for p in sorted((simulator / 'description/objects_description' / object_dirs[task]).glob('*.json'))
                            for text in load(p).get('unseen', [])]
            if not descriptions:
                raise ValueError(f'Missing object descriptions: {task}')
        for template_idx, template in enumerate(templates):
            for desc in descriptions:
                text = template.replace('{A}', desc).replace('{a}', 'the left arm')
                method, reason = choose_route(text)
                rows.append(dict(task=task, template_idx=template_idx, instruction=text,
                    method=method, reason=reason, template_source=str(path),
                    limitation='Other placeholders retained; not all object/arm combinations or future paraphrases.'))
    return rows


def prepare(packet, gpus, profile):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    if packet.exists():
        raise FileExistsError(f'Refuse overwrite: {packet}')
    refs = {m: load(p / 'manifest.json') for m, p in REFERENCES.items()}
    source_original = {m: r['source'] for m, r in refs.items()}
    source_stats = {}
    for method, source in source_original.items():
        train = yaml.safe_load(Path(source['config']).read_text())
        if source['step'] != 30000 or train['seed'] != 42 or train['max_steps'] != 30000:
            raise ValueError('Use only the audited training seed42 / final30k sources')
        if method == 'effectwam':
            effect = train['model']['geometric_effect']
            if not (effect['enabled'] and effect['teacher']['enable_3d']
                    and effect['teacher_3d']['version'] == 'v1'
                    and effect['alignment']['agreement_weight'] == .5):
                raise ValueError('Require the complete V1 2D+3D source, not an ablation')
        for key in ('checkpoint', 'config', 'stats'):
            path = Path(source[key])
            with path.open('rb') as handle:
                handle.read(1)
            stat = path.stat()
            source_stats[str(path)] = dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    if load(source_original['imagewam']['stats']) != load(source_original['effectwam']['stats']):
        raise ValueError('Action/proprio normalization differs')
    for relative in PINNED_FILES:
        if (REFERENCES['imagewam'] / 'code' / relative).read_bytes() != (REFERENCES['effectwam'] / 'code' / relative).read_bytes():
            raise ValueError(f'Formal evaluated sources differ: {relative}')
    packet.mkdir(parents=True)
    code = packet / 'code'
    code.mkdir()
    with tarfile.open(BUNDLE / 'source.tar') as archive:
        archive.extractall(code, filter='data')
    for relative in PINNED_FILES:
        shutil.copyfile(REFERENCES['imagewam'] / 'code' / relative, code / relative)
    for relative in (SCRIPT, POLICY, *HELPERS):
        shutil.copyfile(REPO / relative, code / relative)
    simulator = code / 'third_party/RoboTwin'
    (simulator / 'assets').symlink_to(SHARED / 'third_party/RoboTwin/assets', target_is_directory=True)
    (simulator / 'envs/curobo').symlink_to(SHARED / 'third_party/RoboTwin/envs/curobo', target_is_directory=True)
    (simulator / 'policy').mkdir(exist_ok=True)
    (simulator / 'policy/imagewam_policy').symlink_to(code / 'experiments/robotwin/imagewam_policy', target_is_directory=True)
    policy = code / 'experiments/robotwin/imagewam_policy/deploy_policy.py'
    before = policy.read_text()
    after = patch_policy(before)
    policy.write_text(after)
    (packet / 'private_policy.diff').write_text(''.join(difflib.unified_diff(
        before.splitlines(True), after.splitlines(True), fromfile='formal/deploy_policy.py', tofile='prompt_gate/deploy_policy.py')))
    for directory in ('assets', 'resolved_configs', 'logs'):
        (packet / directory).mkdir()
    baseline = refs['effectwam']
    tasks = baseline['tasks'] if profile == 'full50' else SMOKE_TASKS
    episodes = 100 if profile == 'full50' else 1
    if len(baseline['tasks']) != 50 or len(set(baseline['tasks'])) != 50:
        raise ValueError('Formal full50 task list changed')
    if refs['imagewam']['tasks'] != baseline['tasks']:
        raise ValueError('Formal task sets/order differ')
    sources = copy.deepcopy(source_original)
    configs, commands, config_diffs = {}, {}, {}
    for method, ref in refs.items():
        stats = packet / f'assets/{method}_dataset_stats.json'
        shutil.copyfile(source_original[method]['stats'], stats)
        shutil.copyfile(source_original[method]['config'], packet / f'assets/{method}_training_config.yaml')
        sources[method]['stats'] = str(stats)
        replacements = [(Path(ref['packet']) / 'assets/dataset_stats.json', stats), (ref['packet'], packet)]
        task_cfg = remap(yaml.safe_load((REFERENCES[method] / f'code/configs/task/{OLD_TASK}.yaml').read_text()), replacements)
        task_name = f'robotwin_prompt_gate_{method}_20260915'
        (code / f'configs/task/{task_name}.yaml').write_text('# @package _global_\n' + yaml.safe_dump(task_cfg, sort_keys=False))
        for phase in ('clean', 'random'):
            parent = yaml.safe_load((REFERENCES[method] / f'{phase}_resolved.yaml').read_text())
            overrides = update_overrides(remap(ref['command_overrides'][phase], replacements), {
                'task': task_name, 'EVALUATION.task_name': f'"{",".join(tasks)}"',
                'EVALUATION.eval_num_episodes': episodes,
                'EVALUATION.output_dir': str(packet / f'prompt-gated-{phase}'),
                'output_dir': str(packet / 'hydra' / method / phase),
                'MULTIRUN.num_gpus': len(gpus), 'MULTIRUN.gpu_ids': f'[{",".join(gpus)}]',
            })
            with initialize_config_dir(config_dir=str(code / 'configs'), version_base='1.3'):
                cfg = OmegaConf.to_container(compose(config_name='sim_robotwin', overrides=overrides), resolve=True)
            diff = differences(parent, cfg)
            allowed = {'EVALUATION.robotwin_root', 'EVALUATION.output_dir', 'EVALUATION.dataset_stats_path',
                'data.train.pretrained_norm_stats', 'output_dir', 'MULTIRUN.gpu_ids', 'MULTIRUN.num_gpus'}
            if profile == 'smoke':
                allowed |= {'EVALUATION.task_name', 'EVALUATION.eval_num_episodes'}
            if any(d['path'] not in allowed for d in diff):
                raise ValueError(f'Unexpected inference protocol change: {diff}')
            if cfg['model'].get('mask_enabled') or cfg['model'].get('geometric_effect', {}).get('enabled'):
                raise ValueError('Deployment must remain action-only')
            if (cfg['EVALUATION']['replan_steps'], cfg['EVALUATION']['action_horizon'], cfg['EVALUATION']['num_inference_steps'],
                    cfg['model']['qwen_context_len'], cfg['mixed_precision']) != (16, 16, 10, 128, 'bf16'):
                raise ValueError('Unexpected deployment protocol')
            key = f'{method}_{phase}'
            configs[key], config_diffs[key] = cfg, diff
            (packet / f'resolved_configs/{key}.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
            if method == 'effectwam':
                commands[phase] = overrides
    first = next(iter(configs.values()))
    if any(normalize_deployment(c) != normalize_deployment(first) for c in configs.values()):
        raise ValueError('Public model/processor differs; cannot switch checkpoint only')
    for phase in ('clean', 'random'):
        cross = differences(configs[f'imagewam_{phase}']['EVALUATION'], configs[f'effectwam_{phase}']['EVALUATION'])
        if any(d['path'] != 'dataset_stats_path' for d in cross):
            raise ValueError(f'Method-specific inference settings differ: {cross}')
    for name in ('flux2_model_path', 'ae_model_path'):
        with Path(first['model'][name]).open('rb') as handle:
            handle.read(1)
    qwen = Path(first['model']['qwen3_model_spec'])
    for name in set(load(qwen / 'model.safetensors.index.json')['weight_map'].values()):
        with (qwen / name).open('rb') as handle:
            handle.read(1)
    for relative in ('objects', 'background_texture/seen', 'background_texture/unseen', 'embodiments/aloha-agilex'):
        if not os.access(simulator / 'assets' / relative, os.R_OK | os.X_OK):
            raise PermissionError(relative)
    template_rows = audit_templates(simulator, baseline['tasks'])
    with (packet / 'instruction_routing_audit.csv').open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(template_rows[0]))
        writer.writeheader(); writer.writerows(template_rows)
    template_summary = {task: {method: sum(r['method'] == method for r in template_rows if r['task'] == task)
                              for method in sources} for task in baseline['tasks']}
    manifest = dict(format='robotwin_prompt_gate_v1', method='Prompt-gated ImageWAM–EffectWAM',
        packet=str(packet), profile=profile, source=sources['effectwam'], sources=sources,
        source_original=source_original, source_file_stats=source_stats,
        source_packets={m: str(p) for m, p in ORIGINAL_REFERENCES.items()},
        readable_references={m: str(p) for m, p in REFERENCES.items()},
        frozen_source_bundle=str(BUNDLE / 'source.tar'), routing_rules=RULES,
        tasks=tasks, episodes_per_task={'clean': episodes, 'random': episodes},
        phase_task_configs=baseline['phase_task_configs'], training_seed=42, evaluation_seed=42,
        expected_rollouts={'clean': episodes * len(tasks), 'random': episodes * len(tasks), 'total': 2 * episodes * len(tasks)},
        command_overrides=commands, gpu_ids=gpus,
        result_dirs={p: str(code / 'evaluate_results/robotwin' / tag(sources['effectwam']['checkpoint']) / f'prompt-gated-{p}') for p in commands},
        routing_audit_counts=template_summary, parent_config_diffs=config_diffs,
        nominal_checkpoint_note='Manager ckpt is the EffectWAM container/namespace only; each route_decisions row identifies the checkpoint actually loaded.',
        paired_claim='Not certified paired with historical runs: independent official expert admission and instruction sampling; no retrospective row splicing.',
        loading_note='One resident policy, lazy first-instruction load; saved/restored Python/NumPy/Torch RNG. Explicit inference seed unchanged. Historical bitwise equivalence not claimed.',
        limitations=['Post-hoc rule and two trained checkpoints, not original single-policy EffectWAM.',
                    'Prompt rules are conservative English heuristics, not general semantic understanding.',
                    'GPU model loading / SAPIEN / route runtime not smoke-tested during CPU preparation.'],
        failure_policy=baseline['failure_policy'], evaluation_started=False, training_started=False)
    write_json(packet / 'manifest.json', manifest)
    write_json(packet / 'routing_rules.json', RULES)
    write_json(packet / 'resolved_configs/config_diff.json', config_diffs)
    print(json.dumps(dict(prepared=str(packet), profile=profile, rollouts=manifest['expected_rollouts'],
        runtime_executed=False, template_routes=template_summary), indent=2))
    return manifest


def check_routes(manifest, phase, task, rows, routes):
    if len(routes) != len(rows) or [r['episode_idx'] for r in routes] != list(range(len(rows))):
        raise ValueError('Missing/duplicate route decisions; no implicit retry')
    for row, route in zip(rows, routes):
        method, reason = choose_route(row['instruction'])
        expected = dict(episode_idx=row['episode_idx'], instruction=row['instruction'], method=method,
            reason=reason, task=task, task_config=manifest['phase_task_configs'][phase],
            rule_version=RULES['version'], checkpoint=manifest['sources'][method]['checkpoint'],
            dataset_stats=manifest['sources'][method]['stats'], loaded_checkpoint_step=30000,
            training_seed=42, evaluation_seed=42, action_horizon=16, replan_steps=16, num_inference_steps=10,
            selection_before_first_action=True)
        if any(route.get(k) != v for k, v in expected.items()):
            raise ValueError(f'Outcome/route identity or runtime protocol mismatch: {task}/{row["episode_idx"]}')
        if not row['success'] and row['take_action_cnt'] < row['step_lim']:
            raise ValueError('Technical/early termination must not be padded as failure')


def summarize(packet, phases, output):
    manifest = load(packet / 'manifest.json')
    per_task, rollouts, overall = [], [], {}
    for phase in phases:
        root = Path(manifest['result_dirs'][phase])
        if (root / 'failed_tasks.txt').read_text().strip():
            raise ValueError('Manager reports failed/incomplete tasks')
        summary = load(root / 'summary.json')
        contract = summary['contract']
        n = manifest['episodes_per_task'][phase]
        if (summary['phases'], contract['eval_num_episodes'], contract['seed'], contract['checkpoint']) != (
                [phase], n, 42, manifest['source']['checkpoint']):
            raise ValueError('Wrong manager namespace/protocol')
        if contract['task_configs'] != {phase: manifest['phase_task_configs'][phase]}:
            raise ValueError('Wrong Clean/Random configuration')
        rates = {r['task_name']: r[f'{phase}_success_rate'] for r in summary['per_task']}
        if len(summary['per_task']) != len(manifest['tasks']) or set(rates) != set(manifest['tasks']):
            raise ValueError('Missing/duplicate tasks')
        phase_success = 0
        for task in manifest['tasks']:
            rows = task_records(root / task / 'episode_end_states.jsonl', n)
            routes = [json.loads(line) for line in (root / task / 'route_decisions.jsonl').read_text().splitlines()]
            check_routes(manifest, phase, task, rows, routes)
            success = sum(r['success'] for r in rows)
            if abs(rates[task] - success / n) > 1e-10:
                raise ValueError('Raw success count disagrees with manager')
            phase_success += success
            per_task.append(dict(phase=phase, task=task, N=n, successes=success, success_percent=100 * success/n,
                imagewam_routes=sum(r['method'] == 'imagewam' for r in routes),
                effectwam_routes=sum(r['method'] == 'effectwam' for r in routes)))
            rollouts += [dict(phase=phase, scene_seed=r['seed'], success=r['success'],
                take_action_cnt=r['take_action_cnt'], step_lim=r['step_lim'], **route) for r, route in zip(rows, routes)]
        overall[phase] = dict(N=n * len(manifest['tasks']), successes=phase_success,
                             success_percent=100 * phase_success / (n * len(manifest['tasks'])))
    output.mkdir(parents=True, exist_ok=False)
    report = dict(method=manifest['method'], profile=manifest['profile'], overall=overall,
                  note='New routed-system results, not a single-model EffectWAM result or a paired historical comparison.')
    write_json(output / 'summary.json', report)
    for name, values in [('per_task.csv', per_task), ('routed_rollouts.csv', rollouts)]:
        with (output / name).open('x', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(values[0]))
            writer.writeheader(); writer.writerows(values)
    return report


def run(packet):
    manifest = load(packet / 'manifest.json')
    with (packet / 'run_started.json').open('x') as handle:
        json.dump(dict(gpus=manifest['gpu_ids'], expected_rollouts=manifest['expected_rollouts']), handle)
    for name, expected in manifest['source_file_stats'].items():
        stat = Path(name).stat()
        if dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns) != expected:
            raise ValueError(f'Pinned checkpoint/config/stats changed: {name}')
    gpus = manifest['gpu_ids']
    env = os.environ.copy(); env['CUDA_VISIBLE_DEVICES'] = ','.join(gpus)
    subprocess.run([sys.executable, '-c', f'import torch; assert torch.cuda.device_count()=={len(gpus)}, "Allocated GPU count mismatch"'], env=env, check=True)
    runtime_environment(packet, gpus)
    for phase in ('clean', 'random'):
        command = [sys.executable, 'experiments/robotwin/run_robotwin_manager.py', *manifest['command_overrides'][phase]]
        env = job_environment(packet, ','.join(gpus), f'manager-{phase}')
        env['ROBOTWIN_PROMPT_GATE_MANIFEST'] = str(packet / 'manifest.json')
        print(f'[eval] {phase}: {len(manifest["tasks"])} tasks x {manifest["episodes_per_task"][phase]}; no automatic retry', flush=True)
        with (packet / f'logs/manager_{phase}.log').open('x') as handle:
            subprocess.run(command, cwd=packet / 'code', env=env, check=True, stdout=handle, stderr=subprocess.STDOUT)
        print(json.dumps(summarize(packet, [phase], packet / f'summary_{phase}'), indent=2), flush=True)
    summarize(packet, ['clean', 'random'], packet / 'summary_clean_random')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'run', 'summarize'])
    parser.add_argument('--packet', required=True, type=Path)
    parser.add_argument('--profile', choices=['full50', 'smoke'], default='full50')
    parser.add_argument('--gpu-ids', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--phases', default='clean,random')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    packet = args.packet.absolute()
    if args.mode == 'prepare':
        gpus = args.gpu_ids.split(',')
        if len(gpus) not in range(1, 9) or len(set(gpus)) != len(gpus) or not all(g.isdigit() for g in gpus):
            parser.error('Use 1–8 distinct numeric scheduler-allocated device IDs, as required by the existing manager')
        prepare(packet, gpus, args.profile)
    elif args.mode == 'run':
        run(packet)
    else:
        phases = args.phases.split(',')
        if not args.output or phases not in (['clean'], ['random'], ['clean', 'random']):
            parser.error('Summarize requires a new --output and valid --phases')
        print(json.dumps(summarize(packet, phases, args.output), indent=2))


if __name__ == '__main__':
    main()
