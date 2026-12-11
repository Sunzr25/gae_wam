"""CPU-only preparation for the eight-GPU, full-release RoboTwin recipe."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
from omegaconf import OmegaConf

from scripts.analysis.prepare_robotwin_fastwam_16gpu_20260907 import (
    DATA_RELEASE, DATA_REVISION, MODEL_REVISION, PUBLISHED, budget,
    check_pair, configs, differences,
)

RUN_PARENT = Path('/data/user/mask3dimagewam/runs/robotwin-effectwam-paper30k-8gpu-20260914')


def paper_configs(run=RUN_PARENT / 'r1', data_release=DATA_RELEASE):
    pair = configs('all', data_release=data_release, run_parent=Path(run).parent)
    check_pair(pair)
    for arm, c in pair.items():
        c.update(gradient_accumulation_steps=4, max_steps=30000,
                 warmup_steps=1500, save_every=5000)
        c['output_dir'] = str(run) if arm == 'geoeffect' else str(run) + '-imagewam-reference'
        c['hydra']['run']['dir'] = c['output_dir'] + '/hydra'
        c['wandb']['name'] = f'robotwin_fastwam_all_{arm}_30k_8gpu_seed42'
    return pair


def validate_pair(pair):


    g = pair['geoeffect']
    release = Path(g['data']['train']['dataset_dirs'][0]).parent
    expected = paper_configs(g['output_dir'], release)
    drift = differences(expected, pair)
    if drift:
        raise ValueError(f'Paper recipe drift: {drift}')
    return differences(pair['imagewam'], g)


def teacher_manifest_errors(path, *, num_frames=6075103, starts=None, ends=None):
    """Check source/coverage files; validity=false is allowed, not a dropped window."""
    errors = []
    if not path.is_file():
        return [f'missing teacher manifest: {path}']
    m = json.loads(path.read_text())
    source = dict(repo_id='yuanty/robotwin2.0-fastwam', revision=DATA_REVISION,
                  index_space='original_release_frame')
    if any(m.get('source_dataset', {}).get(k) != v for k, v in source.items()):
        errors.append(f'{path}: not the pinned release/original frame coordinate system')
    if m.get('status') not in ('complete', 'complete_with_exclusions'):
        errors.append(f'{path}: teacher preparation is not complete')
    if m.get('num_frames') != num_frames or m.get('num_cameras') != 3:
        errors.append(f'{path}: expected all release frames and three cameras')
    files = m.get('files', {})
    required = ({'masks', 'valid', 'confidence', 'episode_starts', 'episode_ends'}
                if path.parent.name == 'masks' else
                {'intrinsics', 'world_to_camera', 'view_valid', 'episode_starts', 'episode_ends'})
    for key in sorted(required - files.keys()):
        errors.append(f'{path}: missing files.{key}')
    for name in files.values():
        if not (path.parent / name).is_file():
            errors.append(f'missing teacher array: {path.parent / name}')
    if not errors and starts is not None:
        for key, expected in [('episode_starts', starts), ('episode_ends', ends)]:
            actual = np.load(path.parent / files[key], mmap_mode='r', allow_pickle=False)
            if not np.array_equal(actual, expected):
                errors.append(f'{path}: {key} do not match release episode lengths')
    return errors


def audit_inputs(pair):
    validate_pair(pair)
    c = pair['geoeffect']; d = c['data']['train']
    root = Path(d['dataset_dirs'][0]); release = root.parent
    blockers = []; measured = None; starts = ends = None
    receipt_path = release / 'download_verified.json'
    if not receipt_path.is_file():
        blockers.append(f'missing verified download receipt: {receipt_path}')
    else:
        receipt = json.loads(receipt_path.read_text())
        if (receipt.get('repo_id'), receipt.get('revision')) != ('yuanty/robotwin2.0-fastwam', DATA_REVISION):
            blockers.append('download receipt does not identify the pinned FastWAM release')
        if len(receipt.get('verified_files', [])) != 8:
            blockers.append('download receipt does not contain all eight archive parts')
    metadata = [root/'meta/info.json', root/'meta/episodes.jsonl', root/'meta/tasks.jsonl']
    nonidle = Path(d['nonidle_filter_path'])
    for path in metadata + [nonidle, Path(d['pretrained_norm_stats'])]:
        if not path.is_file():
            blockers.append(f'missing data/preprocessing: {path}')
    if all(p.is_file() for p in metadata):
        info = json.loads(metadata[0].read_text())
        if (info.get('codebase_version'), info.get('total_episodes'), info.get('total_frames')) != ('v2.1', 27500, 6075103):
            blockers.append('metadata is not the complete pinned v2.1 release (27500 / 6075103)')
        episodes = sorted((json.loads(s) for s in metadata[1].read_text().splitlines() if s.strip()),
                          key=lambda e: e['episode_index'])
        if [e['episode_index'] for e in episodes] != list(range(27500)):
            blockers.append('release episode IDs are incomplete or duplicated')
        else:
            lengths = [int(e['length']) for e in episodes]
            ends = np.cumsum(lengths); starts = np.r_[0, ends[:-1]]
            if int(ends[-1]) != 6075103:
                blockers.append('episode lengths do not sum to the release frame count')
            if nonidle.is_file():
                try:
                    payload = json.loads(nonidle.read_text())
                    measured = budget(lengths, payload.get('episodes', payload), 'all')
                    measured['legacy_five_epoch_steps'] = measured.pop('optimizer_steps')
                    measured.update(optimizer_steps=30000, warmup_steps=1500,
                                    metadata_fps=info.get('fps'))
                except (ValueError, KeyError, TypeError) as exc:
                    blockers.append(f'invalid non-idle preprocessing: {exc}')
    for key in ('flux2_model_path', 'ae_model_path', 'action_dit_pretrained_path'):
        if not Path(c['model'][key]).is_file():
            blockers.append(f'missing initialization input: {c["model"][key]}')
    cache = Path(d['qwen_text_cache_dir'])
    if not cache.is_dir():
        blockers.append(f'missing Qwen128 cache: {cache}')
    elif metadata[2].is_file():
        from scripts.flux2.validate_qwen3_cache import _dataset_prompts, _validate_payload
        prompts = list(dict.fromkeys(_dataset_prompts(root)))
        paths = [cache/(hashlib.sha256(p.encode()).hexdigest()+'.qwen3_flux2_len128.pt') for p in prompts]
        missing = [p for p in paths if not p.is_file()]
        if not paths or missing:
            blockers.append(f'Qwen128 prompt coverage incomplete: {len(missing)} missing / {len(paths)}')
        else:
            for i in np.linspace(0, len(paths)-1, min(8, len(paths)), dtype=int):
                try:
                    _validate_payload(paths[i], 128, 7680)
                except (KeyError, ValueError, RuntimeError) as exc:
                    blockers.append(f'invalid Qwen128 cache: {exc}')
    for key in ('mask_sidecar_dir', 'geometry_sidecar_dir'):
        path = Path(d['processor'][key])/'manifest.json'
        blockers.extend(teacher_manifest_errors(path, starts=starts, ends=ends))
    return dict(status='INPUTS_BLOCKED' if blockers else 'INPUT_MANIFEST_CHECKS_PASSED',
                blockers=blockers, config_contract_passed=True, measured_budget=measured,
                scope='CPU metadata/file checks, not a real-data tensor or 4B GPU smoke test',
                real_data_tensor_test='NOT_RUN', gpu_memory_test='NOT_RUN',
                formal_training_started=False, gpu_used=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--run', type=Path, default=RUN_PARENT/'r1')
    p.add_argument('--require-ready', action='store_true')
    p.add_argument('--freeze-code', type=Path, help='Create a NEW independent source snapshot; CPU file copy only')
    a = p.parse_args()

    a.output.mkdir(parents=True, exist_ok=False)
    pair = paper_configs(a.run)
    rows = validate_pair(pair)
    result = audit_inputs(pair)
    for arm, cfg in pair.items():
        OmegaConf.save(OmegaConf.create(cfg), a.output/f'{arm}.yaml')
    published = OmegaConf.to_container(OmegaConf.load(PUBLISHED), resolve=True)
    payloads = {
        'paired_config_diff.json': rows,
        'published_to_effectwam_diff.json': differences(published, pair['geoeffect']),
        'readiness.json': result,
        'protocol.json': dict(
            paper='https://arxiv.org/html/2606.19531v1',
            published_model_revision=MODEL_REVISION, dataset_revision=DATA_REVISION,
            budget='Paper body: 30000 optimizer steps. Appendix/released YAML: 5 epochs; NOT asserted equivalent.',
            data='Single mixed-task policy, all 2500 clean + 25000 random release episodes; 1% episode validation.',
            training_seed=42, gpus=8, micro_batch=12, accumulation=4, global_batch=384,
            effect='Existing full V1 2D+3D; no mask model input; no continuation from ImageWAM.',
            deliberate_local_differences=[
                '5000-step weight checkpoints per user; released YAML uses 2500.',
                '4 loader workers/rank instead of 24; prebuilt caches, no automatic rebuild.',
                'Local paths/class names, TensorBoard instead of online W&B.',
                'Geometrically consistent augmentation retains RGB transforms and RNG draws; adds aligned teacher transforms.',
                'Explicit v2 backend and episode split; full release normalization stats are reused.',
            ],
            inference='Action-only; teacher/effect head are training-only; evaluation is a separate job.',
            checkpoint_rule='Fixed final step030000, not selected by clean/random evaluation outcomes.',
        ),
    }
    for name, payload in payloads.items():
        (a.output/name).write_text(json.dumps(payload, ensure_ascii=False, indent=2)+'\n')
    if a.freeze_code is not None:
        repo = Path(__file__).resolve().parents[2]
        a.freeze_code.mkdir(parents=True, exist_ok=False)
        for name in ('src', 'scripts', 'configs', 'third_party/lerobot/src'):
            if (repo/name).exists():
                shutil.copytree(repo/name, a.freeze_code/name,
                                ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.pytest_cache'))
        provenance = dict(
            git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
            tracked_dirty_state=subprocess.check_output(
                ['git', 'status', '--short', '--untracked-files=no'], cwd=repo, text=True),
            identity='Frozen copy of current dirty source; not claimed identical to historical ImageWAM source.',
        )
        (a.freeze_code.parent/'source_provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if a.require_ready and result['blockers']:
        raise SystemExit(3)


if __name__ == '__main__':
    main()
