"""Prepare action-only GeoEffect evaluation against the ACTUAL ImageWAM packet."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import tarfile

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
import yaml

from scripts.analysis.prepare_robotwin_imagewam_full50_eval_20260910 import (
    BUNDLE, REPO, ROBOTWIN, TASK_CONFIG, task_override,
)

REFERENCE = REPO / 'artifacts/launch_bundles/robotwin_geoeffect_full50_eval_20260911/reference'
TRAIN_RUN = Path('/data/user/mask3dimagewam/runs/robotwin-partial-training-20260909/geoeffect-30k-8gpu-seed42-r1')
FINAL = TRAIN_RUN / 'checkpoints/weights/step_030000.pt'
SIDECAR_KEYS = ('mask_sidecar_dir', 'geometry_sidecar_dir', 'mask_required',
                'geometry_required', 'mask_sidecar_format', 'sidecar_index_key')


def differences(a, b, path=''):
    if isinstance(a, dict) and isinstance(b, dict):
        return [row for k in sorted(a.keys() | b.keys())
                for row in differences(a.get(k), b.get(k), f'{path}.{k}'.lstrip('.'))]
    return [] if a == b else [dict(path=path, reference=a, candidate=b)]


def remap(value, replacements):
    if isinstance(value, dict):
        return {k: remap(v, replacements) for k, v in value.items()}
    if isinstance(value, list):
        return [remap(v, replacements) for v in value]
    if isinstance(value, str):
        for old, new in replacements:
            value = value.replace(str(old), str(new))
    return value


def deployment_source(training):
    result = copy.deepcopy(training)
    effect = result['model'].pop('geometric_effect', {})
    if not (effect.get('enabled') and effect.get('teacher', {}).get('enable_3d')
            and effect.get('teacher_3d', {}).get('version') == 'v1'
            and effect.get('supervision_mode', 'geometry_teacher') == 'geometry_teacher'
            and effect.get('alignment', {}).get('agreement_weight') == .5):
        raise ValueError('Expected the full V1 2D+3D method, not 2D-only/direct/grounding-only')
    if training['seed'] != 42 or training['max_steps'] != 30000:
        raise ValueError('Wrong training run protocol')

    for key in SIDECAR_KEYS:
        result['data']['train']['processor'].pop(key, None)
    return result


def inspect_checkpoint(path, step, training_effect, reference_checkpoint):
    """Inspect metadata without allocating full policy tensors or using GPUs."""
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    with FakeTensorMode():
        ckpt = torch.load(path, weights_only=True, mmap=True, map_location='cpu')
        base = torch.load(reference_checkpoint, weights_only=True, mmap=True, map_location='cpu')
    if ckpt['step'] != step or ckpt['mot']['mixtures.action.action_encoder.weight'].shape[-1] != 14:
        raise ValueError('Wrong checkpoint step/action dimension')
    if ckpt['proprio_encoder']['weight'].shape[-1] != 14:
        raise ValueError('Wrong proprio dimension')
    if ckpt.get('geometric_effect_config') != training_effect or not ckpt.get('geometric_effect_module'):
        raise ValueError('Checkpoint does not contain the selected training method')
    for name in ('mot', 'proprio_encoder'):
        a, b = ckpt[name], base[name]
        if set(a) != set(b) or any(a[k].shape != b[k].shape for k in a):
            raise ValueError(f'Public {name} weights do not match the ImageWAM deployment architecture')
    return dict(path=str(path), step=step, bytes=path.stat().st_size,
                structure_readable=True, public_weight_shapes_match=True,
                training_effect_present=True, full_tensor_numerics_checked=False)


def check_final(path, training_effect, reference_checkpoint):
    if not path.is_file():
        return dict(present=False, expected_step=30000), [f'Await exact final checkpoint: {path}; no earlier-step fallback']
    return inspect_checkpoint(path, 30000, training_effect, reference_checkpoint), []


def write_json(path, data):
    with path.open('x') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write('\n')


def prepare(packet, gpu_ids):
    reference = json.loads((REFERENCE / 'manifest.json').read_text())
    if gpu_ids != reference['gpu_ids']:
        raise ValueError('Keep the actual ImageWAM eight-slot GPU mapping')
    training = yaml.safe_load((TRAIN_RUN / 'config.yaml').read_text())

    stats = TRAIN_RUN / 'dataset_stats.json'
    if json.loads(stats.read_text()) != json.loads((REFERENCE / 'assets/dataset_stats.json').read_text()):
        raise ValueError('GeoEffect normalization differs from the actual ImageWAM evaluation')
    packet = packet.resolve()
    generated = task_override(deployment_source(training), packet / 'assets/dataset_stats.json')
    baseline_task = yaml.safe_load((REFERENCE / f'code/configs/task/{TASK_CONFIG}.yaml').read_text())
    replacements = [(reference['packet'], packet), (Path(reference['source']['config']).parent, TRAIN_RUN)]
    expected_task = remap(baseline_task, replacements)
    diff = differences(expected_task, generated)
    if diff:
        raise ValueError(f'Unexpected deployment config difference: {diff}')


    checked = 0
    with tarfile.open(BUNDLE / 'source.tar') as archive:
        for member in archive.getmembers():
            if member.isfile():
                if (REFERENCE / 'code' / member.name).read_bytes() != archive.extractfile(member).read():
                    raise ValueError(f'Frozen evaluator differs from actual baseline: {member.name}')
                checked += 1
        helper = 'scripts/analysis/prepare_robotwin_imagewam_full50_eval_20260910.py'
        if (REPO / helper).read_bytes() != (REFERENCE / 'code' / helper).read_bytes():
            raise ValueError('Imported preparation helper changed since baseline')
        packet.mkdir(parents=True, exist_ok=False)
        code = packet / 'code'
        code.mkdir()
        archive.extractall(code, filter='data')
    simulator = code / 'third_party/RoboTwin'
    (simulator / 'assets').symlink_to(ROBOTWIN / 'assets', target_is_directory=True)
    (simulator / 'envs/curobo').symlink_to(ROBOTWIN / 'envs/curobo', target_is_directory=True)
    (simulator / 'policy').mkdir(exist_ok=True)
    (simulator / 'policy/imagewam_policy').symlink_to(code / 'experiments/robotwin/imagewam_policy', target_is_directory=True)
    assets = packet / 'assets'
    assets.mkdir()
    shutil.copy2(stats, assets / 'dataset_stats.json')
    shutil.copy2(TRAIN_RUN / 'config.yaml', assets / 'source_training_config.yaml')
    (code / f'configs/task/{TASK_CONFIG}.yaml').write_text('# @package _global_\n' + yaml.safe_dump(generated, sort_keys=False))

    from gae_wam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
    processor = instantiate(OmegaConf.create(generated['data']['train']['processor'])).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(assets / 'dataset_stats.json')))
    for path in (ROBOTWIN / 'assets/objects', ROBOTWIN / 'assets/background_texture/seen',
                 ROBOTWIN / 'assets/background_texture/unseen', ROBOTWIN / 'assets/embodiments/aloha-agilex'):
        if not path.is_dir() or not os.access(path, os.R_OK | os.X_OK):
            raise PermissionError(path)
    for key in ('flux2_model_path', 'ae_model_path'):
        with Path(generated['model'][key]).open('rb') as handle:
            handle.read(1)
    qwen = Path(generated['model']['qwen3_model_spec'])
    index = json.loads((qwen / 'model.safetensors.index.json').read_text())
    for name in set(index['weight_map'].values()):
        with (qwen / name).open('rb') as handle:
            handle.read(1)
    commands, resolved_diffs, output_diffs = {}, {}, {}
    with initialize_config_dir(config_dir=str(code / 'configs'), version_base='1.3'):
        for phase in ('clean', 'random'):
            commands[phase] = remap(reference['command_overrides'][phase], replacements)
            resolved = OmegaConf.to_container(compose(config_name='sim_robotwin', overrides=commands[phase]), resolve=True)
            expected = remap(yaml.safe_load((REFERENCE / f'{phase}_resolved.yaml').read_text()), replacements)


            output_diffs[phase] = differences(expected['output_dir'], resolved['output_dir'], 'output_dir')
            expected['output_dir'] = resolved['output_dir']
            resolved_diffs[phase] = differences(expected, resolved)
            if resolved_diffs[phase]:
                raise ValueError(f'Unexpected {phase} protocol drift: {resolved_diffs[phase]}')
            OmegaConf.save(OmegaConf.create(resolved), packet / f'{phase}_resolved.yaml')
    check, blockers = check_final(FINAL, training['model']['geometric_effect'], reference['source']['checkpoint'])

    parts = FINAL.resolve().parts
    i = parts.index('runs')
    tag = '_'.join(parts[i + 1:i + 3])
    manifest = remap(copy.deepcopy(reference), replacements)
    manifest.update(profile='geoeffect-clean30k', method='2D+3D / GeoEffect V1',
        source=dict(checkpoint=str(FINAL), config=str(TRAIN_RUN / 'config.yaml'),
                    stats=str(stats), step=30000, label='geoeffect_full50_clean_only_30000'),
        checkpoint_check=check, processor_statistics_source=str(stats),
        clean_random_training_note='GeoEffect trained on the same unified-v3 clean-only selection',
        command_overrides=commands, packet=str(packet),
        result_dirs={phase: str(code / 'evaluate_results/robotwin' / tag / phase) for phase in ('clean', 'random')},
        ready=not blockers, blockers=blockers, reference_packet=reference['packet'], reference_snapshot=str(REFERENCE),
        source_bundle=str(BUNDLE / 'source.tar'), source_files_matched=checked,
        deployment_config_diff=diff, normalized_resolved_config_diff=resolved_diffs,
        allowed_timestamp_output_diff=output_diffs,
        normalization_equal_to_reference=True, training_effect_config=training['model']['geometric_effect'],
        training_only_fields_removed=dict(model=['geometric_effect'], processor=list(SIDECAR_KEYS)),
        optimization_changes=[], training_started=False, evaluation_started=False,
        paired_claim='Same protocol, not yet certified paired: compare actual admitted scene seeds and instructions after both runs.',
        checkpoint_selection='Fixed final step30000; no latest/best/earlier checkpoint selection')
    write_json(packet / 'manifest.json', manifest)
    print(json.dumps({k: manifest[k] for k in ('method', 'expected_rollouts', 'ready', 'blockers',
          'source_files_matched', 'normalized_resolved_config_diff', 'packet')}, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu-ids', default='0,1,2,3,4,5,6,7')
    args = parser.parse_args()
    result = prepare(args.output, list(map(int, args.gpu_ids.split(','))))
    if not result['ready']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
