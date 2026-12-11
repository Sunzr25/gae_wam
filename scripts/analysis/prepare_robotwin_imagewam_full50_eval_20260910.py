"""CPU-only preparation for official 50x100 clean + 50x100 random evaluation."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import tarfile

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import yaml

REPO = Path(__file__).resolve().parents[2]
MODEL_ROOT = Path('/data/user/gae_wam/ImageWAM/checkpoints')
FLUX = Path('/data/user/gae_wam/ImageWAM/third_party/flux2')
ROBOTWIN = REPO / 'third_party/RoboTwin'
BUNDLE = REPO / 'artifacts/launch_bundles/robotwin_imagewam_full50_eval_20260910_r2_official'
RUN_ROOT = Path('/data/user/mask3dimagewam/runs/robotwin-imagewam-full50-eval-20260910')
PHASES = {'clean': 100, 'random': 100}
TASK_CONFIG = 'robotwin_imagewam_full50_eval_20260910'
LOCAL_RUN = Path('/data/user/mask3dimagewam/runs/robotwin-v3-clean-imagewam-30k-8gpu-seed42-20260908-r1')


def sources(profile):
    if profile == 'official':
        root = MODEL_ROOT / 'imagewam_release/robotwin/flux2_klein_4b'
        return dict(checkpoint=root / 'model.pt', config=root / 'config.yaml', stats=root / 'dataset_stats.json', step=69900,
                    label='official_release_69900_not_clean_only_training')
    if profile == 'clean30k':
        return dict(checkpoint=LOCAL_RUN / 'checkpoints/weights/step_030000.pt', config=LOCAL_RUN / 'config.yaml',
                    stats=LOCAL_RUN / 'dataset_stats.json', step=30000, label='local_full50_clean_only_30000')
    raise ValueError(profile)


def local_namespace(value):
    """Published configs predate the FastWAM -> ImageWAM package rename."""
    if isinstance(value, dict):
        return {k: local_namespace(v) for k, v in value.items()}
    if isinstance(value, list):
        return [local_namespace(v) for v in value]
    if isinstance(value, str) and value.startswith('fastwam.'):
        return value.replace('fastwam.', 'imagewam.').replace('create_fastwam_', 'create_imagewam_').replace('fastwam_processor.FastWAMProcessor', 'imagewam_processor.ImageWAMProcessor')
    return value


def task_override(source, stats):
    source = local_namespace(copy.deepcopy(source))
    model = source['model']
    if model['action_dit_config']['action_dim'] != 14 or model['proprio_dim'] != 14 or model['qwen_context_len'] != 128:
        raise ValueError('This recipe requires the audited RoboTwin 14D/Qwen128 checkpoint contract')
    if model.get('mask_enabled', False) or model.get('geometric_effect', {}).get('enabled', False):
        raise ValueError('This submission is ImageWAM only')
    model.update(flux2_src_path=str(FLUX), flux2_model_path=str(MODEL_ROOT / 'flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors'),
                 ae_model_path=str(MODEL_ROOT / 'flux2/FLUX.2-dev/ae.safetensors'), qwen3_model_spec=str(MODEL_ROOT / 'qwen/Qwen3-4B'),
                 load_text_encoder=True, action_dit_pretrained_path=None, mask_enabled=False)
    data = source['data']['train']
    processor = data['processor']
    if processor['norm_default_mode'] != 'z-score' or processor['action_output_dim'] != 14 or processor['proprio_output_dim'] != 14:
        raise ValueError('Unexpected action/proprio normalization contract')
    return dict(defaults=['robotwin_flux2_klein_4b_base_clean_imagewam', '_self_'],
                mixed_precision=source['mixed_precision'], seed=42, model=model,
                data={'train': dict(processor=processor, qwen_context_len=128, qwen_text_cache_dir=None,
                                    pretrained_norm_stats=str(stats), num_frames=17,
                                    robotwin_camera_layout='compact_288x256', video_size=[288, 256]),
                      'val': dict(qwen_context_len=128, qwen_text_cache_dir=None)})


def phase_overrides(packet, checkpoint, tasks, phase, gpu_ids):
    if phase not in PHASES or len(tasks) != 50 or len(set(tasks)) != 50:
        raise ValueError('Expected all 50 tasks and a clean/random phase')
    return [f'task={TASK_CONFIG}', f'ckpt={checkpoint}', 'seed=42',
            f'EVALUATION.robotwin_root={packet}/code/third_party/RoboTwin',
            f'EVALUATION.output_dir={packet}/{phase}',
            f'EVALUATION.task_config={"demo_clean" if phase == "clean" else "demo_randomized"}',
            f'EVALUATION.dataset_stats_path={packet}/assets/dataset_stats.json',
            f'EVALUATION.task_name="{",".join(tasks)}"',
            f'EVALUATION.eval_num_episodes={PHASES[phase]}', 'EVALUATION.instruction_type=unseen',
            'EVALUATION.action_horizon=16', 'EVALUATION.replan_steps=16',
            'EVALUATION.num_inference_steps=10', 'EVALUATION.text_cfg_scale=1.0',
            'EVALUATION.skip_get_obs_within_replan=false',
            'EVALUATION.robotwin_camera_layout=compact_288x256',
            'EVALUATION.eval_seed_manifest=null', 'EVALUATION.target3d_runtime.log_diagnostics=false',
            f'MULTIRUN.phases=[{phase}]', f'MULTIRUN.num_gpus={len(gpu_ids)}',
            f'MULTIRUN.gpu_ids=[{",".join(map(str, gpu_ids))}]', 'MULTIRUN.max_tasks_per_gpu=1']


def checkpoint_structure(path, expected_step):
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    with FakeTensorMode():
        value = torch.load(path, weights_only=True, mmap=True, map_location='cpu')
    if value['step'] != expected_step or value['mot']['mixtures.action.action_encoder.weight'].shape[-1] != 14 or value['proprio_encoder']['weight'].shape[-1] != 14:
        raise ValueError('Wrong checkpoint step or action/proprio dimensions; no fallback to earlier step')
    return dict(step=value['step'], bytes=path.stat().st_size, structure_readable=True)


def prepare(profile, packet, gpu_ids):
    selected = sources(profile)
    packet = packet.resolve()
    packet.mkdir(parents=True, exist_ok=False)
    code = packet / 'code'
    code.mkdir()
    with tarfile.open(BUNDLE / 'source.tar') as archive:
        archive.extractall(code, filter='data')
    simulator = code / 'third_party/RoboTwin'
    (simulator / 'assets').symlink_to(ROBOTWIN / 'assets', target_is_directory=True)
    (simulator / 'envs/curobo').symlink_to(ROBOTWIN / 'envs/curobo', target_is_directory=True)
    (simulator / 'policy').mkdir(exist_ok=True)
    (simulator / 'policy/imagewam_policy').symlink_to(code / 'experiments/robotwin/imagewam_policy', target_is_directory=True)

    assets = packet / 'assets'
    assets.mkdir()
    shutil.copy2(selected['stats'], assets / 'dataset_stats.json')
    shutil.copy2(selected['config'], assets / 'source_training_config.yaml')
    original = yaml.safe_load(selected['config'].read_text())
    generated = task_override(original, assets / 'dataset_stats.json')
    task_file = code / f'configs/task/{TASK_CONFIG}.yaml'
    task_file.write_text('# @package _global_\n' + yaml.safe_dump(generated, sort_keys=False))
    task_limits = yaml.safe_load((simulator / 'task_config/_eval_step_limit.yml').read_text())
    tasks = list(task_limits)
    if len(tasks) != 50:
        raise ValueError('Task panel must contain exactly the full 50 tasks')
    for task in tasks:
        if not (simulator / f'envs/{task}.py').is_file():
            raise FileNotFoundError(f'Missing task code: {task}')
    for path in (ROBOTWIN / 'assets/objects', ROBOTWIN / 'assets/background_texture/seen',
                 ROBOTWIN / 'assets/background_texture/unseen', ROBOTWIN / 'assets/embodiments/aloha-agilex'):
        if not path.is_dir() or not os.access(path, os.R_OK | os.X_OK):
            raise PermissionError(f'Missing/unreadable simulator asset directory: {path}')
    for side in ('left', 'right'):
        (ROBOTWIN / f'assets/embodiments/aloha-agilex/curobo_{side}.yml').read_text()
    for key in ('flux2_model_path', 'ae_model_path'):
        with Path(generated['model'][key]).open('rb') as handle:
            handle.read(1)
    qwen = MODEL_ROOT / 'qwen/Qwen3-4B'
    index = json.loads((qwen / 'model.safetensors.index.json').read_text())
    for name in set(index['weight_map'].values()):
        with (qwen / name).open('rb') as handle:
            handle.read(1)

    from hydra.utils import instantiate
    from gae_wam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
    processor = instantiate(OmegaConf.create(generated['data']['train']['processor'])).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(assets / 'dataset_stats.json')))
    commands = {}
    with initialize_config_dir(config_dir=str(code / 'configs'), version_base='1.3'):
        for phase in PHASES:
            commands[phase] = phase_overrides(packet, selected['checkpoint'], tasks, phase, gpu_ids)
            resolved = compose(config_name='sim_robotwin', overrides=commands[phase])
            OmegaConf.save(OmegaConf.create(OmegaConf.to_container(resolved, resolve=True)), packet / f'{phase}_resolved.yaml')
    blockers = []
    if not selected['checkpoint'].is_file():
        check = dict(expected_step=selected['step'], present=False)
        blockers.append(f'Await exact final checkpoint: {selected["checkpoint"]}; never substitute step_025000')
    else:
        check = checkpoint_structure(selected['checkpoint'], selected['step'])
    ckpt_parts = selected['checkpoint'].resolve().parts
    if 'runs' in ckpt_parts:
        i = ckpt_parts.index('runs')
        tag = '_'.join(ckpt_parts[i+1:i+3])
    else:
        tag = selected['checkpoint'].stem
    result_dirs = {phase: str(code / 'evaluate_results/robotwin' / tag / phase) for phase in PHASES}
    manifest = dict(profile=profile, source={k: str(v) if isinstance(v, Path) else v for k, v in selected.items()},
                    checkpoint_check=check, evaluation_seed=42, training_seed=original['seed'],
                    tasks=tasks, task_step_limits=task_limits, episodes_per_task=PHASES,
                    expected_rollouts={'clean': 5000, 'random': 5000, 'total': 10000},
                    phase_task_configs={'clean': 'demo_clean', 'random': 'demo_randomized'},
                    qwen_context=128, action_dim=14, processor_statistics_source=str(selected['stats']),
                    inference='action-only; horizon=16, replan=16, denoise=10; bf16; no masks/teacher',
                    instruction_type='unseen', candidate_seed_start=4300000,
                    seed_protocol='Existing expert-solvable candidate filter, starting at 100000*(1+42); record actual accepted seed and instruction in every rollout. Not a frozen paired scene set.',
                    failure_policy='Official protocol: expert-check setup/planner rejection advances the candidate seed; after admission, rollout setup or policy exceptions propagate and stop the worker, without substituting a seed. Policy timeout is failure. Never pad missing records.',
                    observation_protocol='get_obs before every eval_func call; skip_get_obs_within_replan=false',
                    protocol_revision='r2_official_100_per_task_per_phase',
                    protocol_source='https://github.com/RoboTwin-Platform/RoboTwin/blob/bf44be51cf5717a5595ce59447f2cf5263d2aa95/script/eval_policy.py',
                    simulator_vendor_commit='bf44be51cf5717a5595ce59447f2cf5263d2aa95',
                    simulator_code='Private snapshot with official rollout-setup exception propagation; project logging/video/policy integration retained, not byte-identical upstream',
                    clean_random_training_note=selected['label'], command_overrides=commands, result_dirs=result_dirs,
                    ready=not blockers, blockers=blockers, gpu_smoke_performed=False,
                    untested_runtime=['CUDA/SAPIEN rendering', 'cuRobo planning', 'all-50 task asset loading', 'GPU peak memory'],
                    packet=str(packet), gpu_ids=gpu_ids)
    (packet / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in ('profile', 'expected_rollouts', 'ready', 'blockers', 'untested_runtime', 'packet')}, indent=2))
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', choices=('official', 'clean30k'), required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu-ids', default='0,1,2,3,4,5,6,7')
    a = p.parse_args()
    ids = list(map(int, a.gpu_ids.split(',')))
    if len(ids) != 8 or len(set(ids)) != 8:
        p.error('Exactly eight distinct allocated GPU IDs are required')
    result = prepare(a.profile, a.output, ids)
    if not result['ready']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
