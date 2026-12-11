"""CPU audit against the ACTUAL ImageWAM r2 run; no training or source writes."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tarfile

from hydra import compose, initialize_config_dir
import numpy as np
from omegaconf import OmegaConf

from scripts.data.prepare_astribot_candidate_effect_cache import merge_episode, ready_source
from scripts.data.prepare_astribot_four_task_imagewam import PLAN, PROFILES

REPO = Path(__file__).resolve().parents[2]
BASELINE = Path('/data/user/mask3dimagewam/runs/astribot-four-single-30k-20260910-r1/basketball-imagewam-s30000-seed42-r2')
BUNDLE = REPO / 'artifacts/launch_bundles/astribot_four_single_30k_20260910_r2_qwen_fix/source.tar'


def differences(a, b, path=''):
    if isinstance(a, dict) and isinstance(b, dict):
        return [row for key in sorted(a.keys() | b.keys())
                for row in differences(a.get(key), b.get(key), f'{path}.{key}'.lstrip('.'))]
    return [] if a == b else [dict(path=path, imagewam=a, geoeffect=b)]


@contextmanager
def config_environment(run, prepared, epochs):
    values = dict(ASTRIBOT_RUN_DIR=str(run), ASTRIBOT_PREPARED_ROOT=str(prepared),
                  ASTRIBOT_MAX_STEPS='30000', ASTRIBOT_EPOCHS=str(epochs))
    old = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def resolved(profile, method):
    with initialize_config_dir(config_dir=str(REPO / 'configs'), version_base='1.3'):
        return OmegaConf.to_container(compose(config_name='train', overrides=[
            f'task=astribot_{profile}_{method}_30k']), resolve=True)


def common_config(config):
    out = deepcopy(config)
    out['model'].pop('geometric_effect', None)
    out['output_dir'] = '<RUN>'
    out['wandb']['name'] = '<EXPERIMENT>'
    for part in ('train', 'val'):
        data = out['data'][part]
        if data['_target_'].endswith('.AstribotCachedEffectDataset'):
            data['_target_'] = 'gae_wam.datasets.astribot_single_task.AstribotSingleTaskDataset'
        data.pop('teacher_cache_root', None)
        data['prepared_root'] = '<LOCAL_RGB>'
        data['pretrained_norm_stats'] = '<RUN>/assets/dataset_stats.json'
        data['qwen_text_cache_dir'] = '<RUN>/assets/qwen512'
    return out


def source_audit():
    checked = 0
    with tarfile.open(BUNDLE) as archive:
        for member in archive.getmembers():
            if not member.isfile():
                continue
            rel = Path(member.name)
            if rel.parts[0] not in ('src', 'scripts', 'configs') and rel != PLAN.relative_to(REPO):
                continue
            data = archive.extractfile(member).read()
            for root in (REPO, BASELINE / 'code'):
                if (root / rel).read_bytes() != data:
                    raise ValueError(f'Source drift relative to ImageWAM bundle: {root / rel}')
            checked += 1
    return dict(bundle=str(BUNDLE), baseline_code=str(BASELINE / 'code'),
                compared_files=checked, comparison='byte-for-byte; all equal')


def teacher_audit(profile, spec):
    source, descriptor, complete = ready_source(profile, spec)
    mask_root = Path(descriptor['mask_store'])
    mask_manifest = json.loads((mask_root / 'manifest.json').read_text())
    records = {r['global_episode']: r for r in map(json.loads,
        (mask_root / mask_manifest['files']['episodes']).read_text().splitlines())}
    counts, seen = {}, set()
    for split, rows in spec['splits'].items():
        count = dict(episodes=0, windows=0, two_d_any_valid=0, three_d_valid=0)
        for row in rows:
            episode = row['global_episode']
            if episode in seen:
                raise ValueError(f'Duplicate/split-overlapping episode: {profile}/{episode}')
            seen.add(episode)
            with np.load(source / f'episode-{episode:06d}.npz', allow_pickle=False) as data:
                merged = merge_episode(data, row, records[episode])

                assert np.array_equal(merged['validity'][:, 9:], data['candidate_validity'])
                np.testing.assert_array_equal(merged['weights'][:, 9:],
                    data['candidate_weights'] * data['candidate_validity'])
            count['episodes'] += 1
            count['windows'] += row['frames']
            count['two_d_any_valid'] += int(merged['validity'][:, :9].any(1).sum())
            count['three_d_valid'] += int(merged['validity'][:, 9:].all(1).sum())
        assert count['episodes'] == spec['episodes'][split]
        assert count['windows'] == spec['frames'][split]
        counts[split] = count
    assert len(seen) == spec['source_episodes']
    assert sum(c['windows'] for c in counts.values()) == complete['windows']
    assert sum(c['three_d_valid'] for c in counts.values()) == complete['candidate_three_d_valid']
    assert sum(c['two_d_any_valid'] for c in counts.values()) == complete['two_d_any_valid']
    assert counts['train']['three_d_valid'] > 0
    return dict(source=str(source), complete=complete, split_counts=counts,
                admission='candidate_fk_uncalibrated_v1', calibration_verified=False,
                checked_all_episodes=True, finite=True, deleted_windows=0)


def write_json(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    plan = json.loads(PLAN.read_text())
    actual = OmegaConf.to_container(OmegaConf.load(BASELINE / 'config.yaml'), resolve=True)
    report = dict(created_at=datetime.now(timezone.utc).isoformat(), uid=os.getuid(),
                  baseline_run=str(BASELINE), baseline_training_seed=actual['seed'],
                  source=source_audit(), actual_baseline_config_diff=[], profiles={},
                  gpu_used=False, training_started=False, original_exports_modified=False)
    with config_environment(BASELINE, actual['data']['train']['prepared_root'], actual['num_epochs']):
        diff = differences(actual, resolved('basketball', 'imagewam'))
        if diff:
            raise ValueError(f'Actual ImageWAM configuration differs: {diff}')


    for profile in PROFILES:
        spec = plan['profiles'][profile]
        epochs = (30000 + spec['steps_per_epoch'] - 1) // spec['steps_per_epoch']
        configs = {}
        for method in ('imagewam', 'geoeffect'):
            run = BASELINE.parent / f'{profile}-{method}-s30000-seed42-r2'
            with config_environment(run, '/tmp/astribot-matched-audit-not-created', epochs):
                configs[method] = resolved(profile, method)
            write_json(args.output / f'{profile}_{method}_resolved.json', configs[method])
        diff = differences(common_config(configs['imagewam']), common_config(configs['geoeffect']))
        if diff:
            raise ValueError(f'Unexpected common configuration changes: {profile}: {diff}')
        teacher = teacher_audit(profile, spec)
        report['profiles'][profile] = dict(common_config_diff=diff,
            allowed_config_diff=differences(configs['imagewam'], configs['geoeffect']),
            reference_kind='actual run' if profile == 'basketball' else 'submitted ImageWAM frozen configuration',
            episodes=spec['episodes'], frames=spec['frames'], epoch_ceiling=epochs, teacher=teacher)
        print(f'[audit] {profile}: configs matched; all teacher episodes checked; {teacher["split_counts"]}', flush=True)

    for split in ('train', 'validation'):
        saved = json.loads((BASELINE / 'assets' / f'{split}.json').read_text())
        selected = plan['profiles']['basketball']['splits'][split]
        keys = ('global_episode', 'root_index', 'episode_index', 'frames', 'task')
        assert [[r[k] for k in keys] for r in saved] == [[r[k] for k in keys] for r in selected]
    report['actual_basketball_split_matches'] = True
    report['passed'] = True
    write_json(args.output / 'alignment_audit.json', report)
    print(f'[audit] PASS; {args.output / "alignment_audit.json"}; no GPU used', flush=True)


if __name__ == '__main__':
    main()
