"""One formal Mask-ImageWAM LIBERO seed42 run; never evaluates or auto-resumes."""
from __future__ import annotations

import argparse
import copy
import datetime
import difflib
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

import yaml

REPO = Path('/data/user/mask3dimagewam/maskimagewam')
PARENT = Path('/data/user/gae_wam/ImageWAM/runs/libero-imagewam-paper-repro-e10-seed42-r1')
EFFECT = Path('/data/user/gae_wam/ImageWAM/runs/libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1')
BUNDLE = REPO/'artifacts/launch_bundles/libero_mask_imagewam_seed42_20260913_r1'
RUN = Path('/data/user/gae_wam/ImageWAM/runs/libero-mask-imagewam-paper-matched-e10-seed42-20260913-r1')
PYTHON = '/data/user/mask3dimagewam/.target3d_venv/bin/python'
CONFIG_NAME = 'libero_mask_imagewam_paper_matched_e10_seed42'
STEPS = 34720


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def differences(a, b, prefix=''):
    out = []
    for key in sorted(set(a) | set(b)):
        name = f'{prefix}.{key}' if prefix else key
        if isinstance(a.get(key), dict) and isinstance(b.get(key), dict):
            out.extend(differences(a[key], b[key], name))
        elif a.get(key) != b.get(key) or (key in a) != (key in b):
            out.append(dict(key=name, parent=a.get(key), child=b.get(key)))
    return out


def training_config(parent, effect):
    c = copy.deepcopy(parent)
    c['output_dir'] = str(RUN)
    c['wandb']['name'] = RUN.name
    c['model'].update(mask_enabled=True, mask_dropout_prob=.5)
    c['model']['loss']['lambda_mask'] = .5
    processor = c['data']['train']['processor']
    for key in ['mask_sidecar_dir', 'mask_required', 'mask_sidecar_format', 'mask_filename_template']:
        processor[key] = effect['data']['train']['processor'][key]
    c['data']['train']['video_augmentation']['geometry_consistent_spatial'] = True
    allowed = {'output_dir', 'wandb.name', 'model.mask_enabled', 'model.mask_dropout_prob',
               'model.loss.lambda_mask', 'data.train.video_augmentation.geometry_consistent_spatial'}
    allowed |= {f'data.train.processor.{key}' for key in
                ['mask_sidecar_dir', 'mask_required', 'mask_sidecar_format', 'mask_filename_template']}
    assert {x['key'] for x in differences(parent, c)} == allowed

    assert c['data']['train']['video_augmentation'] == effect['data']['train']['video_augmentation']
    assert c['data']['train']['dataset_dirs'] == effect['data']['train']['dataset_dirs']
    assert (c['seed'], c['batch_size'], c['gradient_accumulation_steps'], c['num_epochs']) == (42, 10, 1, 10)
    assert c['resume'] is None and c['max_steps'] is None
    assert c['learning_rate'] == 1e-4 and c['mixed_precision'] == 'bf16'
    assert c['model']['qwen_context_len'] == c['data']['train']['qwen_context_len'] == 512
    assert c['model']['loss'] == dict(lambda_video=.5, lambda_action=1., lambda_mask=.5)
    for name in ['geometric_effect', 'geometry_alignment', 'cross_view_fusion', 'target_module', 'full_state_alignment']:
        assert not c['model'].get(name, {}).get('enabled', False), name
    return c


def patch_frozen_code(code):
    """Mechanical patches to this new snapshot only; save exact diffs for review."""
    path = code/'src/gae_wam/models/backbones/flux2_video_expert.py'
    before = path.read_text()
    after = before


    for layer, old in [('expanded_img_in', 'old_img_in'), ('expanded_out', 'old_out')]:
        start = after.index(f'        {layer} = nn.Linear(\n')
        end = after.index('        )\n', start) + len('        )\n')
        block = after[start:end]
        replacement = (
            f'        rng_devices = [{old}.weight.device.index] if {old}.weight.is_cuda else []\n'
            '        # Formal Mask-ImageWAM: preserve the common initialization/noise RNG.\n'
            '        with torch.random.fork_rng(devices=rng_devices):\n'
            + ''.join('    '+line for line in block.splitlines(keepends=True)))
        after = after[:start]+replacement+after[end:]
    path.write_text(after)
    patches = ''.join(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
        fromfile='current/src/gae_wam/models/backbones/flux2_video_expert.py',
        tofile='frozen/src/gae_wam/models/backbones/flux2_video_expert.py'))
    path = code/'src/gae_wam/trainer.py'
    before = path.read_text()
    anchor = '                self._prune_old_state_checkpoints(keep_step_tag=step_tag)\n'
    assert before.count(anchor) == 1
    retention = '''                # This new Mask-ImageWAM run only: 5k milestones + final + latest.
                # Save/resume cadence stays every 1000 steps, as in the parent.
                for path in Path(self.weights_dir).iterdir():
                    match = re.fullmatch(r"step_(\\d{6})\\.pt", path.name)
                    if (match and path.stem != step_tag
                            and int(match.group(1)) % 5000 != 0
                            and int(match.group(1)) != 34720):
                        path.unlink()
                        logger.info("Pruned this Mask-ImageWAM run's intermediate weight: %s", path)
'''
    after = before.replace(anchor, anchor+retention)
    path.write_text(after)
    patches += ''.join(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
        fromfile='current/src/gae_wam/trainer.py', tofile='frozen/src/gae_wam/trainer.py'))
    (BUNDLE/'frozen_code_changes.diff').write_text(patches)


def package():
    BUNDLE.mkdir(parents=True, exist_ok=False)
    code = BUNDLE/'code'; code.mkdir()
    for name in ['src', 'configs', 'scripts', 'tests']:
        shutil.copytree(REPO/name, code/name,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.pytest_cache'))
    (BUNDLE/'parents').mkdir()
    for label, root in [('imagewam', PARENT), ('2d3d', EFFECT)]:
        shutil.copyfile(root/'config.yaml', BUNDLE/'parents'/f'{label}.yaml')
    parent = yaml.safe_load((PARENT/'config.yaml').read_text())
    effect = yaml.safe_load((EFFECT/'config.yaml').read_text())
    c = training_config(parent, effect)
    cfg = code/'configs/standalone'/f'{CONFIG_NAME}.yaml'
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(yaml.safe_dump(c, sort_keys=False))
    patch_frozen_code(code)
    write_json(BUNDLE/'parent_child_config_diff.json', differences(parent, c))
    write_json(BUNDLE/'plan.json', dict(config=c, parent_run=str(PARENT), effect_comparator=str(EFFECT),
        training_seed=42, final_step=STEPS, initialization='FLUX.2 base + LIBERO ActionDiT init; resume=null',
        mask_protocol='current RGB+mask, future RGB+mask, p(current mask dropout)=0.5; no geometric losses',
        checkpoint_rule='fixed final 34720, never selected by evaluation outcomes',
        inference_protocol='future evaluation: action-only, no oracle mask; unknown-mask sentinel',
        evaluation_started=False, training_started=False))
    with tarfile.open(BUNDLE/'source.tar', 'x') as archive:
        for path in sorted(code.rglob('*')):
            if path.is_file(): archive.add(path, arcname=str(path.relative_to(code)), recursive=False)
    write_json(BUNDLE/'manifest.json', dict(source_sha256=sha256(BUNDLE/'source.tar'),
        plan_sha256=sha256(BUNDLE/'plan.json'),
        git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
        tracked_git_status=subprocess.check_output(['git', 'status', '--short', '--untracked-files=no'], cwd=REPO, text=True),
        historical_source_limitation='Exact historical dirty tree unavailable; freeze current source and audit relevant routes.',
        frozen_changes='RNG-neutral zero/copy mask IO expansion; own-run weight retention only.'))
    print(f'PACKAGED {BUNDLE}', flush=True)


def preflight():
    manifest = json.loads((BUNDLE/'manifest.json').read_text())
    assert sha256(BUNDLE/'source.tar') == manifest['source_sha256']
    assert sha256(BUNDLE/'plan.json') == manifest['plan_sha256']
    c = json.loads((BUNDLE/'plan.json').read_text())['config']
    parent = yaml.safe_load((BUNDLE/'parents/imagewam.yaml').read_text())
    effect = yaml.safe_load((BUNDLE/'parents/2d3d.yaml').read_text())
    assert training_config(parent, effect) == c
    assert yaml.safe_load((BUNDLE/'code/configs/standalone'/f'{CONFIG_NAME}.yaml').read_text()) == c
    roots = [Path(p) for p in c['data']['train']['dataset_dirs']]
    infos = [json.loads((p/'meta/info.json').read_text()) for p in roots]
    counts = tuple(sum(x[key] for x in infos) for key in ['total_tasks', 'total_episodes', 'total_frames'])
    assert counts == (40, 1712, 277713)
    assert sum(sum(1 for _ in (p/'data').rglob('*.parquet')) for p in roots) == 1712
    assert math.ceil(counts[2]/(8*c['batch_size']))*c['num_epochs'] == STEPS
    maskroot = Path(c['data']['train']['processor']['mask_sidecar_dir'])
    masks = json.loads((maskroot/'manifest.json').read_text())
    assert masks['status'] == 'complete' and masks['num_frames'] == counts[2]
    assert masks['observation_offsets'] == [0, 16] and masks['num_cameras'] == 2
    assert [p.name for p in roots] == [x['name'] for x in masks['dataset_roots']]
    resources = [Path(c['model'][key]) for key in ['flux2_model_path', 'ae_model_path', 'action_dit_pretrained_path']]
    resources += [Path(c['model']['qwen3_model_spec'])/'config.json']
    resources += [maskroot/masks['files'][key] for key in ['masks', 'valid', 'confidence', 'episode_starts', 'episode_ends']]
    for path in resources:
        if not path.is_file() or not path.stat().st_size: raise FileNotFoundError(path)
        with path.open('rb') as stream: stream.read(1)
    cache = Path(c['data']['train']['qwen_text_cache_dir'])
    assert cache.is_dir() and os.access(cache, os.R_OK | os.X_OK)
    assert os.access(RUN.parent, os.W_OK | os.X_OK)
    assert shutil.disk_usage(RUN.parent).free > 220*1024**3, 'Need 220 GiB; no automatic cleanup.'
    print('PREFLIGHT PASS: 40 tasks / 1712 demos / 277713 frames; seed42; Qwen512; '
          'batch10 x 8 x GAS1; 34720 steps; RGB .5 / mask .5 / action1; no rollout.', flush=True)
    return c


def execute(c):
    import torch
    assert torch.cuda.device_count() == 8, 'Requires the allocated eight-GPU worker; no borrowing.'
    RUN.mkdir(exist_ok=False)
    (RUN/'code').mkdir(); (RUN/'logs').mkdir()
    subprocess.run(['tar', '--keep-old-files', '-xf', str(BUNDLE/'source.tar'), '-C', str(RUN/'code')], check=True)
    write_json(RUN/'launch_manifest.json', dict(
        time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), hostname=os.uname().nodename,
        plan=json.loads((BUNDLE/'plan.json').read_text()),
        bundle_manifest=json.loads((BUNDLE/'manifest.json').read_text()),
        versions={p: importlib.metadata.version(p) for p in ['torch', 'accelerate', 'deepspeed']},
        GPUs=[torch.cuda.get_device_name(i) for i in range(8)]))
    env = dict(os.environ)
    flux = c['model']['flux2_src_path']
    env.update(PYTHONPATH=f'{RUN}/code:{RUN}/code/src:{flux}/src:{flux}',
        PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false', WANDB_DISABLED='true',
        IMAGEWAM_LEROBOT_VIDEO_BACKEND='pyav', IMAGEWAM_MEM_TRIM_EVERY='50', IMAGEWAM_MEM_TRIM_GC='1',
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    cache = Path(tempfile.mkdtemp(prefix='libero-mask42-train-'))
    env.update(XDG_CACHE_HOME=str(cache/'xdg'), MPLCONFIGDIR=str(cache/'matplotlib'),
               TORCH_EXTENSIONS_DIR=str(cache/'torch_extensions'), TRITON_CACHE_DIR=str(cache/'triton'))
    cmd = [PYTHON, '-m', 'accelerate.commands.launch', '--config_file',
           'scripts/accelerate_configs/accelerate_zero1_ds.yaml', '--num_processes', '8',
           '--main_process_port', '29587', 'scripts/train.py', '--config-path',
           str(RUN/'code/configs/standalone'), '--config-name', CONFIG_NAME, f'hydra.run.dir={RUN}/hydra']
    write_json(RUN/'training_command.json', cmd)
    print(f'TRAIN ONLY: {RUN}/logs/train.log', flush=True)
    with (RUN/'logs/train.log').open('x') as log:
        result = subprocess.run(cmd, cwd=RUN/'code', env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        write_json(RUN/'training_failed.json', dict(exit_code=result.returncode, automatic_retry=False))
        raise SystemExit(result.returncode)
    state = json.loads((RUN/'checkpoints/state/step_034720/trainer_state.json').read_text())
    assert state['global_step'] == STEPS and state['seed'] == 42
    assert (RUN/'checkpoints/weights/step_034720.pt').is_file()
    write_json(RUN/'training_complete.json', dict(step=STEPS, training_seed=42, evaluation_started=False))
    print('TRAINING COMPLETE. No simulator evaluation launched.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['package', 'preflight', 'run'])
    args = parser.parse_args()
    if args.mode == 'package': package(); return
    c = preflight()
    if args.mode == 'run': execute(c)


if __name__ == '__main__':
    main()
