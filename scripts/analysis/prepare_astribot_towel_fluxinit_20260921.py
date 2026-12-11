"""Freeze the completed towel runs, change only action initialization and retention."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import sys

from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[2]
PARENT_ROOT = Path('/data/user/mask3dimagewam/runs/astribot-four-single-30k-20260910-r1')
INIT = Path('/data/user/gae_wam/ImageWAM/checkpoints/action_dit_flux2_4b_robotwin_init.pt')
METHODS = ('imagewam', 'geoeffect')
EXPECTED_MISSING = {'action_encoder.weight', 'action_encoder.bias',
                    'head.linear.weight', 'head.adaLN_modulation.1.weight'}
SUPPORT = 'scripts/analysis/prepare_astribot_towel_fluxinit_20260921.py'
ENTRY = 'scripts/flux2/train_astribot_towel_fluxinit.py'


def parent(method):
    return PARENT_ROOT / f'fold_towel-{method}-s30000-seed42-r2'


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def flatten(value, prefix=''):
    out = {}
    for key, item in value.items():
        name = f'{prefix}.{key}' if prefix else key
        out.update(flatten(item, name) if isinstance(item, dict) else {name: item})
    return out


def config_diff(old, new):
    a, b = flatten(old), flatten(new)
    return {k: {'parent': a.get(k), 'child': b.get(k)}
            for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)}


def child_config(old, method):
    cfg = copy.deepcopy(old)
    cfg['output_dir'] = '${oc.env:ASTRIBOT_RUN_DIR}'
    cfg['model']['action_dit_pretrained_path'] = str(INIT)
    cfg['save_every'] = 0
    cfg['save_training_state'] = False
    cfg['wandb']['name'] = f'astribot_fold_towel_{method}_fluxinit_30k_seed42'
    for split in ('train', 'val'):
        data = cfg['data'][split]
        data['prepared_root'] = '${oc.env:ASTRIBOT_PREPARED_ROOT}'
        for key, name in [('pretrained_norm_stats', 'dataset_stats.json'),
                          ('qwen_text_cache_dir', 'qwen512'),
                          ('teacher_cache_root', 'teacher_candidate_fk_v1')]:
            if key in data:
                data[key] = '${oc.env:ASTRIBOT_RUN_DIR}/assets/' + name
    allowed = {'output_dir', 'model.action_dit_pretrained_path', 'save_every',
               'save_training_state', 'wandb.name'}
    allowed |= {f'data.{s}.{k}' for s in ('train', 'val') for k in
                ('prepared_root', 'pretrained_norm_stats', 'qwen_text_cache_dir', 'teacher_cache_root')}
    unexpected = set(config_diff(old, cfg)) - allowed
    if unexpected:
        raise ValueError(f'Unexpected scientific configuration changes: {unexpected}')
    return cfg


def identity(path):
    p = Path(path)
    st = p.stat()
    return {'path': str(p), 'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns}


def verify_init(cfg):
    """CPU/mmap comparison of ALL 114 tensors, not a filename/provenance guess."""
    import torch
    from safetensors import safe_open
    from gae_wam.models.backbones.action_dit_flux2 import ActionDiTFlux2
    from gae_wam.models.backbones.flux2_imports import ensure_flux2_importable
    from scripts.flux2.preprocess_action_dit_flux2 import _resize_tensor_to_shape
    torch.set_num_threads(1)
    model_cfg = cfg['model']
    ensure_flux2_importable(model_cfg['flux2_src_path'])
    with torch.device('meta'):
        target = ActionDiTFlux2(**model_cfg['action_dit_config']).state_dict()
    payload = torch.load(INIT, map_location='cpu', weights_only=True, mmap=True)
    state, meta = payload['state_dict'], payload['meta']
    if meta['variant'] != 'klein-base-4b' or meta['alpha_scaling'] is not True:
        raise ValueError('Not the expected official foundation conversion')
    missing, extra = set(target) - set(state), set(state) - set(target)
    if missing != EXPECTED_MISSING or extra:
        raise ValueError(f'Wrong conversion keys: missing={missing}, extra={extra}')
    copied = resized = 0
    with safe_open(model_cfg['flux2_model_path'], framework='pt', device='cpu') as source:
        for i, (key, actual) in enumerate(state.items(), 1):
            if actual.shape != target[key].shape or not torch.isfinite(actual).all():
                raise ValueError(f'Incompatible/nonfinite converted tensor: {key}')
            src = source.get_tensor(key)
            if src.shape == actual.shape:
                expected = src
                copied += 1
            else:
                expected = _resize_tensor_to_shape(src, tuple(actual.shape))
                if src.ndim >= 2 and src.shape[-1] != actual.shape[-1]:
                    expected = expected.float() * (src.shape[-1] / actual.shape[-1]) ** .5
                resized += 1
            if not torch.equal(actual, expected.to(actual.dtype)):
                raise ValueError(f'Not the official FLUX foundation conversion: {key}')
            if i % 20 == 0 or i == len(state):
                print(f'[init/CPU] exactly verified {i}/{len(state)} tensors', flush=True)
    if (copied, resized) != (meta['copied'], meta['resized']):
        raise ValueError('Conversion metadata/count mismatch')
    return {'passed': True, 'initializer': identity(INIT),
            'foundation': identity(model_cfg['flux2_model_path']), 'metadata': meta,
            'action_dim': 34, 'keys_exactly_equal': len(state), 'copied': copied, 'resized': resized,
            'missing_keys_expected_fresh_io': sorted(missing), 'unexpected_keys': [],
            'trained_robotwin_or_libero_weights_used': False, 'gpu_used': False}


def build(packet):
    if packet.exists():
        raise FileExistsError(f'Refusing to overwrite packet: {packet}')
    parents = {m: OmegaConf.to_container(OmegaConf.load(parent(m) / 'config.yaml'), resolve=True)
               for m in METHODS}

    sys.path[:0] = [str(parent('imagewam') / 'code'), str(parent('imagewam') / 'code/src')]
    report = verify_init(parents['imagewam'])
    if parents['imagewam']['model']['action_dit_config'] != parents['geoeffect']['model']['action_dit_config']:
        raise ValueError('Parent action architectures differ')
    for name in ('train.json', 'validation.json', 'dataset_stats.json'):
        if read_json(parent('imagewam') / 'assets' / name) != read_json(parent('geoeffect') / 'assets' / name):
            raise ValueError(f'Parent method data mismatch: {name}')

    import filecmp
    old_code = parent('imagewam') / 'code'
    for path in old_code.rglob('*'):
        if path.is_file() and path.suffix in ('.py', '.yaml', '.json', '.sh'):
            other = parent('geoeffect') / 'code' / path.relative_to(old_code)
            if not other.is_file() or not filecmp.cmp(path, other, shallow=False):
                raise ValueError(f'Parent executable source differs: {path}')
    packet.mkdir(parents=True)
    shutil.copytree(old_code, packet / 'code', ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.log'))
    for rel in (SUPPORT, ENTRY):
        dest = packet / 'code' / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / rel, dest)
    (packet / 'configs').mkdir()
    (packet / 'parents').mkdir()
    diffs = {}
    for method, old in parents.items():
        shutil.copytree(parent(method) / 'assets', packet / 'assets' / method)
        shutil.copy2(parent(method) / 'config.yaml', packet / 'parents' / f'{method}.yaml')
        new = child_config(old, method)
        OmegaConf.save(OmegaConf.create(new), packet / 'configs' / f'{method}.yaml')
        diffs[method] = config_diff(old, new)
    write_json(packet / 'initialization_validation.json', report)
    write_json(packet / 'parent_child_config_diff.json', diffs)
    write_json(packet / 'manifest.json', {
        'parents': {m: str(parent(m)) for m in METHODS},
        'protocol': 'single-task 30k; independent foundation training; only action initialization changes',
        'training_seed': 42, 'steps': 30000, 'global_batch': 64,
        'train_episodes': 928, 'validation_episodes': 50,
        'train_frames': 266022, 'validation_frames': 14394,
        'shared_action_initializer': str(INIT),
        'code': 'frozen parent run source; only added standalone preparator and final-only entry',
        'teacher': 'unchanged candidate_fk_uncalibrated_v1 (NOT verified calibration)',
        'retention': 'final weights only, no optimizer state, no exact resume',
        'training_started': False,
    })
    print(json.dumps({'packet': str(packet), 'prepared_only': True}, indent=2))


def check(packet, method):
    import numpy as np
    import torch
    from types import SimpleNamespace
    from scripts.data.prepare_astribot_four_task_imagewam import preflight
    from gae_wam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT, RobotVideoDataset
    report = read_json(packet / 'initialization_validation.json')
    for name in ('initializer', 'foundation'):
        if identity(report[name]['path']) != report[name]:
            raise ValueError(f'{name} changed since exact CPU conversion validation; rebuild packet')
    assets = packet / 'assets' / method
    rows = {s: read_json(assets / f'{s}.json') for s in ('train', 'validation')}
    if {s: len(v) for s, v in rows.items()} != {'train': 928, 'validation': 50}:
        raise ValueError('Wrong towel split')
    spec = read_json(packet / 'code/artifacts/astribot_four_task_imagewam_20260910_r1/selection.json')['profiles']['fold_towel']
    for split, records in spec['splits'].items():
        if len(records) != len(rows[split]):
            raise ValueError('Selection length mismatch')
        for planned, frozen in zip(records, rows[split]):
            if any(frozen.get(k) != v for k, v in planned.items()):
                raise ValueError('Selection membership/order differs from parent')
    preflight(spec)
    reader = SimpleNamespace(qwen_text_cache_dir=str(assets / 'qwen512'),
                             qwen_context_len=512, qwen_text_cache_format='qwen3_flux2')
    prompts = {DEFAULT_PROMPT.format(task=r['task']) for records in rows.values() for r in records}
    for prompt in sorted(prompts):
        hidden, mask = RobotVideoDataset._get_cached_qwen_context(reader, prompt)
        if not torch.isfinite(hidden).all() or not mask.any():
            raise ValueError('Bad frozen Qwen context')
    if method == 'geoeffect':
        teacher = assets / 'teacher_candidate_fk_v1'
        manifest = read_json(teacher / 'manifest.json')
        if manifest['profile'] != 'fold_towel' or manifest['admission'] != 'candidate_fk_uncalibrated_v1':
            raise ValueError('Wrong teacher')
        index = {r['global_episode']: r for r in manifest['episodes']}
        for records in rows.values():
            for row in records:
                if any(row[k] != index[row['global_episode']][k]
                       for k in ('root_index', 'episode_index', 'frames', 'task', 'split')):
                    raise ValueError('Teacher frame mapping mismatch')
        for key in ('values', 'weights', 'validity'):
            array = np.load(teacher / f'{key}.npy', mmap_mode='r')
            if array.shape != (280416, 12) or not np.isfinite(array).all():
                raise ValueError(f'Bad dense teacher {key}')
    return {'ready': True, 'method': method, 'qwen_prompts': len(prompts),
            'action_initializer_exact_verified': True, 'training_started': False}


def materialize(packet, method, run):

    run.mkdir()
    shutil.copytree(packet / 'code', run / 'code')
    shutil.copytree(packet / 'assets' / method, run / 'assets')
    (run / 'logs').mkdir()
    (run / 'launch_config').mkdir()
    cfg = OmegaConf.load(packet / 'configs' / f'{method}.yaml')
    if cfg.output_dir != str(run):
        raise ValueError('ASTRIBOT_RUN_DIR must equal requested run')
    OmegaConf.save(cfg, run / 'launch_config/train.yaml', resolve=True)
    for name in ('manifest.json', 'initialization_validation.json', 'parent_child_config_diff.json'):
        shutil.copy2(packet / name, run / name)


def prepare_cache(packet, method, output):
    from scripts.data.prepare_astribot_four_task_imagewam import prepare_cache as original_prepare
    spec = read_json(packet / 'code/artifacts/astribot_four_task_imagewam_20260910_r1/selection.json')['profiles']['fold_towel']
    original_prepare(spec, output, workers=4)
    for name in ('train.json', 'validation.json', 'dataset_stats.json', 'preparation_summary.json'):
        if read_json(output / name) != read_json(packet / 'assets' / method / name):
            raise ValueError(f'Fresh CPU cache differs from frozen parent: {name}')
    print('[cache] Exact parent split/order/stats match; no mask/teacher regeneration', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=('build', 'check', 'materialize', 'cache'))
    ap.add_argument('--packet', type=Path, required=True)
    ap.add_argument('--method', choices=METHODS)
    ap.add_argument('--output', type=Path)
    a = ap.parse_args()
    if a.mode == 'build':
        build(a.packet)
        return
    if not a.method:
        ap.error('--method required')
    if a.mode == 'check':
        print(json.dumps(check(a.packet, a.method), indent=2))
    elif a.output is None:
        ap.error('--output required')
    elif a.mode == 'materialize':
        materialize(a.packet, a.method, a.output)
    else:
        prepare_cache(a.packet, a.method, a.output)


if __name__ == '__main__':
    main()
