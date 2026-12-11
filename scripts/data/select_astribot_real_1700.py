"""Write bounded candidate episode lists; does not launch training or modify sources."""
import argparse
import collections
import json
import random
from pathlib import Path

from scripts.mask.generate_astribot_sam3_masks import (
    build_collection_index, discover_dataset_roots, extract_manipulated_object,
)


def balanced(rows, count, rng):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[(row['object'], row['root_index'])].append(row)
    for values in groups.values():
        rng.shuffle(values)
    keys = sorted(groups)
    rng.shuffle(keys)
    selected = []
    while len(selected) < count:
        changed = False
        for key in keys:
            if groups[key] and len(selected) < count:
                selected.append(groups[key].pop())
                changed = True
        if not changed:
            raise ValueError(f'Insufficient candidates: {len(selected)} < {count}')
    return selected


def split_by_root(rows, cfg, rng):
    counts = collections.Counter(row['root_index'] for row in rows)
    if cfg.get('validation_batches'):
        held = {row['root_index'] for row in rows
                if any(batch in Path(row['root']).parts for batch in cfg['validation_batches'])}
    elif len(counts) <= 4:
        held = {min((key for key in counts if counts[key] >= cfg['validation']),
                    key=lambda key: (counts[key], key))}
    else:
        keys = sorted(counts)
        rng.shuffle(keys)
        held = set(keys[:max(1, round(len(keys) * .2))])
    train = [row for row in rows if row['root_index'] not in held]
    validation = [row for row in rows if row['root_index'] in held]
    if len(train) < cfg['train'] or len(validation) < cfg['validation']:
        raise ValueError(f'Insufficient root-disjoint split: {len(train)} train, {len(validation)} validation')
    return train, validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('configs/data/astribot_real_1700_plan.json'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--extend-selection', type=Path, help='Keep the previous training episodes and exact validation set; only add training episodes.')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())

    args.output_dir.mkdir(parents=True, exist_ok=False)
    summary = {'status': plan['status'], 'profiles': {}, 'pending_train': 0}
    for profile, cfg in plan['profiles'].items():
        if cfg['source_root'] is None:
            summary['profiles'][profile] = {'status': 'source_missing', 'reserved_train': cfg['train'], 'reserved_validation': cfg['validation']}
            summary['pending_train'] += cfg['train']
            continue
        roots = discover_dataset_roots(Path(cfg['source_root']))
        episodes, _ = build_collection_index(roots)
        records = {(i, int(row['episode_index'])): row for i, root in enumerate(roots)
                   for row in (json.loads(line) for line in (root/'meta/episodes.jsonl').read_text().splitlines() if line.strip())}
        rows = []
        source_success = collections.Counter()
        for ep in episodes:
            record = records[(ep.root_index, ep.local_episode)]
            success = record.get('is_episode_success')
            source_success[str(success)] += 1
            if any(value in str(roots[ep.root_index]) for value in cfg.get('exclude_root_substrings', [])):
                continue
            if success is not None and success != 1:
                continue
            if cfg.get('require_success_label') and success != 1:
                continue
            obj = extract_manipulated_object(ep.task, profile)
            if obj is None:
                continue
            rows.append({'profile': profile, 'root': str(roots[ep.root_index]), 'root_index': ep.root_index,
                         'episode_index': ep.local_episode, 'global_episode': ep.global_episode,
                         'frames': ep.length, 'task': ep.task, 'object': obj,
                         'source_success': success,
                         'source_recording': record.get('objects'),
                         'success_status': 'source_label_success' if success == 1 else 'unlabelled_not_verified',
                         'quality_status': 'pending_visual_and_robot_compatibility_review'})
        if profile == 'pnp':
            counts = collections.Counter(row['object'] for row in rows)
            families = sorted(counts, key=lambda key: (-counts[key], key))[:cfg['object_families']]
            rows = [row for row in rows if row['object'] in families]
        rng = random.Random(plan['seed'])
        train_pool, val_pool = split_by_root(rows, cfg, rng)
        split_rule = 'entire_collection_roots_held_out'
        if args.extend_selection:
            def previous(split):
                return [json.loads(line) for line in (args.extend_selection/f'{profile}_{split}.jsonl').read_text().splitlines() if line.strip()]
            train = previous('train')
            validation = previous('validation')
            old_keys = {(r['root'], r['episode_index']) for r in train}
            available = {(r['root'], r['episode_index']) for r in train_pool}
            val_available = {(r['root'], r['episode_index']) for r in val_pool}
            if not old_keys.issubset(available) or not {(r['root'],r['episode_index']) for r in validation}.issubset(val_available):
                raise ValueError('Expansion must preserve the previous root split and episode eligibility.')
            if len(train)>cfg['train'] or len(validation)!=cfg['validation']:
                raise ValueError('Expansion cannot shrink training or change validation quotas.')
            added = balanced([r for r in train_pool if (r['root'],r['episode_index']) not in old_keys], cfg['train']-len(train), rng)
            train += added
            (args.output_dir/f'{profile}_added_train.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in added))
        else:
            train = balanced(train_pool, cfg['train'], rng)
            validation = balanced(val_pool, cfg['validation'], rng)
        assert not ({(r['root'], r['episode_index']) for r in train} & {(r['root'], r['episode_index']) for r in validation})
        for split, selected in [('train', train), ('validation', validation)]:
            (args.output_dir / f'{profile}_{split}.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in selected))

        pilots = {}
        for row in train + validation:
            pilots.setdefault(row['root_index'], row)
        (args.output_dir / f'{profile}_pilot.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in pilots.values()))
        if profile == 'basketball':
            (args.output_dir / 'basketball_first200.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in train[:plan['first_basketball_train_episodes']]))
        summary['profiles'][profile] = {'train': len(train), 'validation': len(validation),
            'train_frames': sum(row['frames'] for row in train), 'validation_frames': sum(row['frames'] for row in validation),
            'split_rule': split_rule, 'source_success_counts': dict(source_success),
            'train_success_counts': dict(collections.Counter(row['success_status'] for row in train)),
            'train_roots': sorted({row['root'] for row in train}), 'validation_roots': sorted({row['root'] for row in validation}),
            'objects': sorted({row['object'] for row in train})}
    summary['train_episodes'] = sum(x.get('train', 0) for x in summary['profiles'].values())
    summary['validation_episodes'] = sum(x.get('validation', 0) for x in summary['profiles'].values())
    summary['extends_selection'] = str(args.extend_selection) if args.extend_selection else None
    assert summary['train_episodes'] + summary['pending_train'] == plan['train_episode_budget']
    (args.output_dir / 'plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n')
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
