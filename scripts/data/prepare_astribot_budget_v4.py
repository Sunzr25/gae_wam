"""Freeze a smaller training pool without consulting mask quality or success outcomes."""
import collections
import json
from pathlib import Path
import random
import shutil


QUOTAS = {'basketball':500, 'pnp':800, 'test_tubes':100, 'unpack_parcel':100,
          'pen_cap':30, 'fold_towel':70, 'penholder':50, 'pack_gift':50}
SELECTION_SEED = 20260907


def balanced_subset(rows, count, seed):
    groups=collections.defaultdict(list)
    for row in rows:
        groups[row['root']].append(row)
    rng=random.Random(seed)
    keys=sorted(groups)
    for key in keys:
        groups[key].sort(key=lambda r:r['episode_index'])
        rng.shuffle(groups[key])
    rng.shuffle(keys)
    chosen=[]
    while len(chosen)<count:
        for key in keys:
            if groups[key]:
                chosen.append(groups[key].pop())
                if len(chosen)==count:
                    break
        if not any(groups.values()) and len(chosen)<count:
            raise ValueError('Insufficient source selection')
    return sorted(chosen,key=lambda r:(r['root'],r['episode_index']))


def main():
    repo=Path(__file__).resolve().parents[2]
    base=repo.parent
    source=base/'data/astribot_real_selected_sources_v3/selection'
    out=repo/'artifacts/astribot_real_masks/selection_budget_1700_v4'
    out.mkdir(parents=True,exist_ok=False)
    summary={}
    for i,(profile,count) in enumerate(QUOTAS.items()):
        rows=[json.loads(line) for line in (source/f'{profile}_train.jsonl').read_text().splitlines()]
        chosen=rows if len(rows)==count else balanced_subset(rows,count,SELECTION_SEED+i)
        validation=[json.loads(line) for line in (source/f'{profile}_validation.jsonl').read_text().splitlines()]
        assert len(chosen)==count
        assert not ({r['root'] for r in chosen}&{r['root'] for r in validation})
        (out/f'{profile}_train.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in chosen))
        shutil.copyfile(source/f'{profile}_validation.jsonl',out/f'{profile}_validation.jsonl')

        length_key=next(k for k in ('length','frames','num_frames') if k in rows[0])
        summary[profile]={'train':len(chosen),'validation':len(validation),
            'train_frames':sum(r[length_key] for r in chosen),
            'validation_frames':sum(r[length_key] for r in validation),
            'old_train':len(rows),'old_train_frames':sum(r[length_key] for r in rows),
            'train_roots':len({r['root'] for r in chosen})}
    (out/'summary.json').write_text(json.dumps({'selection_seed':SELECTION_SEED,
        'rule':'collection-root round robin, shuffled within root; no mask/outcome-dependent sampling',
        'validation':'byte-identical original manifests; no new split',
        'retained_completed_profiles':['basketball','pnp'],'profiles':summary},indent=2)+'\n')
    report=repo/'artifacts/reports/astribot_mask_budget_v4_20260907'
    report.mkdir(parents=True,exist_ok=True)
    cases=[]
    for split in ('validation','train'):
        store=base/f'data/astribot_real_masks/selected_3000_v3/test_tubes_{split}_target_v6'
        records={}
        for f in sorted((store/'prompt_stats').glob('*.jsonl')):
            for line in f.read_text().splitlines():
                try:r=json.loads(line)
                except json.JSONDecodeError:continue
                records.setdefault((r['root_index'],r['local_episode'],r['camera']),r)
        for camera,kind in [('head','low'),('left_wrist','low'),('right_wrist','low'),('head','high')]:
            candidates=[]
            for r in records.values():
                if r['camera']!=camera:continue
                for w in r['prompt_stats']:
                    if w['end']-w['start']!=160:continue
                    candidates.append((w['valid_fraction'],r,w))
            candidates.sort(key=lambda x:(x[0],x[1]['video'],x[2]['start']))
            fraction,r,w=candidates[0 if kind=='low' else -1]
            cases.append({'split':split,'camera':camera,'diagnostic_selection':kind,
                'video':r['video'],'task':r['task'],'start':w['start'],'end':w['end'],
                'legacy_window_valid_fraction':fraction,'root_index':r['root_index'],
                'local_episode':r['local_episode']})
    (report/'probe_cases.json').write_text(json.dumps({'selection':'purposive failure/control windows, not accuracy benchmark',
        'cases':cases},indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
