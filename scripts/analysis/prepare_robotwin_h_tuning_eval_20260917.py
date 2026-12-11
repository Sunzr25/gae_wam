"""CPU preparation for final 6k/30k HPO checkpoints, with shared fixed episodes."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import tarfile

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import yaml

from scripts.analysis.prepare_robotwin_imagewam_full50_eval_20260910 import (
    BUNDLE, ROBOTWIN, TASK_CONFIG, task_override, phase_overrides, checkpoint_structure,
)
from scripts.analysis.prepare_robotwin_h_tuning_20260917 import SIDECARS, final_checkpoint_step
from scripts.setup.build_robotwin_h_dev_curobo_20260917 import RUNTIME as CUROBO_RUNTIME, require_runtime
from scripts.analysis.robotwin_fixed_task_init_20260918 import patch_new_packet


def deployment_config(training):
    c = copy.deepcopy(training)
    final_checkpoint_step(c)
    if c['max_steps'] not in (6000, 30000) or c['seed'] != 42 or c.get('resume') is not None:
        raise ValueError('Expected an independently initialized final 6k/30k seed42 run')
    effect = c['model'].pop('geometric_effect', None)
    if effect is not None:
        if not (effect.get('enabled') and effect['teacher']['enable_3d']
                and effect['teacher_3d']['version'] == 'v1'
                and effect['alignment']['agreement_weight'] > 0):
            raise ValueError('Expected the selected full V1 EffectWAM family')
    for phase in ('train','val'):
        for key in SIDECARS:
            c['data'][phase]['processor'].pop(key, None)
    return c


def validate_seed_manifest(path, phase, tasks, episodes):
    value = json.loads(Path(path).read_text())
    config = 'demo_clean' if phase == 'clean' else 'demo_randomized'
    if (value.get('format') != 'robotwin_expert_eval_seed_manifest_v1'
            or value.get('status') != 'frozen' or value.get('task_config') != config
            or value.get('episodes_per_task') != episodes
            or value.get('selection_reads_policy_outputs') is not False
            or set(value.get('tasks', {})) != set(tasks)):
        raise ValueError(f'Wrong/incomplete policy-independent {phase} manifest: {path}')
    for task in tasks:
        records = value['tasks'][task]['accepted']
        if len(records) != episodes or len({r['seed'] for r in records}) != episodes:
            raise ValueError(f'Wrong number/duplicate episodes: {phase}/{task}')
        if any(not isinstance(r.get('instructions', {}).get('unseen'), str)
               or not r['instructions']['unseen'].strip() for r in records):
            raise ValueError(f'Missing instruction: {phase}/{task}')
        if [r.get('episode_idx') for r in records] != list(range(episodes)):
            raise ValueError(f'Wrong episode order: {phase}/{task}')
    return value


def prepare(run, packet, manifests, episodes, allow_pending=False):
    run, packet = run.resolve(), packet.resolve()
    training = yaml.safe_load((run/'config.yaml').read_text())
    deployed = deployment_config(training)
    step = final_checkpoint_step(training)
    checkpoint = run/f'checkpoints/weights/step_{step:06d}.pt'
    blockers = []
    if not checkpoint.is_file():
        blockers.append(f'Await exact final {step}-step weights: {checkpoint}')
    completion = run/'completion.json'
    if not completion.is_file():
        blockers.append(f'Await completed final save: {completion}')
    else:
        completed = json.loads(completion.read_text())
        if (completed['step'] != step or completed['scheduler_horizon'] != training['max_steps']
                or Path(completed['final_weights']).resolve() != checkpoint):
            raise ValueError('Training completion record disagrees with requested checkpoint')
    for phase, path in manifests.items():
        if not Path(path).is_file():
            blockers.append(f'Await frozen {phase} seed/instruction manifest: {path}')
    if blockers:
        if not allow_pending:
            raise FileNotFoundError('\n'.join(blockers))
        packet.mkdir(parents=True, exist_ok=False)
        pending = dict(ready=False, blockers=blockers, checkpoint=str(checkpoint),
            final_step=step, scheduler_horizon=training['max_steps'],
            evaluation_started=False, training_started=False)
        (packet/'manifest.json').write_text(json.dumps(pending, indent=2)+'\n')
        return pending
    structure = checkpoint_structure(checkpoint, step)

    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    with FakeTensorMode():
        stored = torch.load(checkpoint, weights_only=True, mmap=True, map_location='cpu')
    if stored.get('geometric_effect_config') != training['model'].get('geometric_effect'):

        if training['model'].get('geometric_effect') or stored.get('geometric_effect_config'):
            raise ValueError('Checkpoint method metadata differs from actual training config')
    with tarfile.open(BUNDLE/'source.tar') as archive:
        limits = yaml.safe_load(archive.extractfile('third_party/RoboTwin/task_config/_eval_step_limit.yml'))
    tasks = list(limits)
    if len(tasks) != 50:
        raise ValueError('Expected complete 50-task panel')
    for phase in ('clean','random'):
        validate_seed_manifest(manifests[phase],phase,tasks,episodes)
    curobo_build = require_runtime()
    packet.mkdir(parents=True,exist_ok=False)
    code = packet/'code'; code.mkdir()
    with tarfile.open(BUNDLE/'source.tar') as archive:
        archive.extractall(code,filter='data')
    simulator = code/'third_party/RoboTwin'
    (simulator/'assets').symlink_to(ROBOTWIN/'assets',target_is_directory=True)
    (simulator/'envs/curobo').symlink_to(CUROBO_RUNTIME,target_is_directory=True)
    (simulator/'policy').mkdir(exist_ok=True)
    (simulator/'policy/imagewam_policy').symlink_to(code/'experiments/robotwin/imagewam_policy',target_is_directory=True)
    task_init_patch, patch_diff = patch_new_packet(simulator, tasks)
    (packet/'task_initialization.patch').write_text(patch_diff)
    assets = packet/'assets'; assets.mkdir()
    shutil.copyfile(run/'dataset_stats.json', assets/'dataset_stats.json')
    shutil.copyfile(run/'config.yaml', assets/'source_training_config.yaml')
    generated = task_override(deployed,assets/'dataset_stats.json')
    (code/f'configs/task/{TASK_CONFIG}.yaml').write_text('# @package _global_\n'+yaml.safe_dump(generated,sort_keys=False))
    commands, resolved = {}, {}
    for phase in ('clean','random'):
        seed_path = assets/f'{phase}_seed_manifest.json'
        shutil.copyfile(manifests[phase],seed_path)
        args = phase_overrides(packet,checkpoint,tasks,phase,list(range(8)))
        changes = {'EVALUATION.eval_num_episodes':str(episodes), 'EVALUATION.eval_seed_manifest':str(seed_path)}
        commands[phase] = [f'{key}={changes[key]}' if (key:=a.split('=',1)[0]) in changes else a for a in args]
        with initialize_config_dir(config_dir=str(code/'configs'),version_base='1.3'):
            cfg = compose(config_name='sim_robotwin',overrides=commands[phase])
            resolved[phase] = OmegaConf.to_container(cfg,resolve=True)
        OmegaConf.save(OmegaConf.create(resolved[phase]),packet/f'{phase}_resolved.yaml')
        assert not resolved[phase]['model'].get('geometric_effect',{}).get('enabled')
        assert not resolved[phase]['model']['mask_enabled']
    parts = checkpoint.parts; i = parts.index('runs'); tag = '_'.join(parts[i+1:i+3])
    manifest = dict(ready=True, packet=str(packet), tasks=tasks,
        task_step_limits=yaml.safe_load((simulator/'task_config/_eval_step_limit.yml').read_text()),
        source=dict(checkpoint=str(checkpoint),config=str(run/'config.yaml'),stats=str(run/'dataset_stats.json'),
            step=step,scheduler_horizon=training['max_steps'],stop_after_steps=training.get('stop_after_steps')),
        training_seed=42,evaluation_seed=42,checkpoint_check=structure,
        episodes_per_task_per_phase=episodes, expected_rollouts=50*2*episodes,
        command_overrides=commands,
        result_dirs={p:str(code/'evaluate_results/robotwin'/tag/p) for p in ('clean','random')},
        seed_manifest_sources={p:str(manifests[p]) for p in manifests},
        seed_protocol='Shared policy-independent expert-approved scene and instruction manifests; unchanged formal fixed-manifest path. Actual initial RGB/state equality still needs runtime checks.',
        source_bundle=str(BUNDLE/'source.tar'), evaluation_started=False,training_started=False,
        fixed_task_initialization=task_init_patch,
        curobo_runtime=dict(path=str(CUROBO_RUNTIME),arch_list=curobo_build['arch_list'],
                            source_commit=curobo_build['commit']),
        limitations=['GPU/Vulkan/worker concurrency untested here',
            'Development subset if episodes=10; not official full evaluation',
            'Fixed-manifest protocol differs from historical policy-dependent expert admission; do not merge into old main table'])
    (packet/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--clean-seeds',type=Path,required=True)
    p.add_argument('--random-seeds',type=Path,required=True)
    p.add_argument('--episodes',type=int,choices=[10,100],default=10)
    p.add_argument('--allow-pending',action='store_true',help='CPU preflight may report pending prerequisites; never launches evaluation')
    a = p.parse_args()
    print(json.dumps(prepare(a.run,a.output,dict(clean=a.clean_seeds,random=a.random_seeds),a.episodes,a.allow_pending),indent=2))
