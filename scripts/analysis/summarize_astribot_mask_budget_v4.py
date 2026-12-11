"""Summarize paired window diagnostics and explicitly admit only a cache-only change."""
import json
from pathlib import Path
import numpy as np


def main():
    repo=Path(__file__).resolve().parents[2]
    report=repo/'artifacts/reports/astribot_mask_budget_v4_20260907'
    paths=sorted((report/'probes_r2').glob('case-*/report.json'))
    if len(paths)!=8:
        raise RuntimeError(f'Wait for all 8 paired cases: {len(paths)} complete')
    cleanup=json.loads((report/'cleanup_recheck.json').read_text())
    assert cleanup['passed'] is True
    rows=[];admitted=True
    for p in paths:
        r=json.loads(p.read_text());variants={x['variant']:x for x in r['results']}
        eq=r['reuse_equivalence']
        admitted &= eq['mask_equal'] and eq['valid_equal'] and eq['confidence_max_abs_error']==0
        rows.append({'case':p.parent.name,'camera':r['case']['camera'],'split':r['case']['split'],
            'selection':r['case']['diagnostic_selection'],
            **{v:{k:variants[v][k] for k in ['seconds','valid_fraction','attempts','removed_ids_final_attempt']} for v in variants},
            'reuse_equivalence':eq})
    times={v:sum(r[v]['seconds'] for r in rows) for v in ['legacy','reuse']}
    admission={'cache_only_admitted':bool(admitted),'semantic_changes':[],
        'cases':8,'source':'probes_r2/case-*/report.json',
        'criterion':'bit-identical masks, validity, confidence on all eight paired windows',
        'cleanup_recheck':cleanup,
        'speedup_sum_case_times':times['legacy']/times['reuse'],
        'timing_limitations':'Purposive short windows, legacy always first (warm-up/order confounding); not a whole-dataset speed guarantee.',
        'not_admitted':['visual_box','no_hotstart_diagnostic'],
        'rows':rows}
    (report/'cache_admission.json').write_text(json.dumps(admission,indent=2)+'\n')
    base='/data/user/mask3dimagewam/data/astribot_real_masks'
    bindings=[]
    roles={'basketball':['target'],'pnp':['target'],'test_tubes':['target'],
        'unpack_parcel':['target','contents'],'pen_cap':['pen_body'],
        'fold_towel':['target'],'penholder':['target'],'pack_gift':['target','container']}
    for profile,values in roles.items():
        for role in values:
            for split in ['train','validation']:
                reuse=profile in ['basketball','pnp'] or (profile=='test_tubes' and split=='validation')
                store=f'{base}/selected_3000_v3/{profile}_{split}_{role}_v6' if reuse else f'{base}/selected_budget_1700_v4/{profile}_{split}_{role}_v7'
                bindings.append({'profile':profile,'role':role,'split':split,'mask_store':store,
                    'source':'reuse_completed_v6' if reuse else 'cache_only_v7',
                    'selection':f'artifacts/astribot_real_masks/selection_budget_1700_v4/{profile}_{split}.jsonl'})
    (report/'mask_store_bindings.json').write_text(json.dumps({'bindings':bindings,
        'quality_held_roles':['unpack_parcel/tool','pen_cap/target'],
        'no_policy_training':True},indent=2)+'\n')
    selection=json.loads((repo/'artifacts/astribot_real_masks/selection_budget_1700_v4/summary.json').read_text())['profiles']


    pilot_seconds_per_frame={
        'unpack_parcel':(7255+3703)/8406,
        'pen_cap':3715/8963,
        'fold_towel':612/652,
        'penholder':593/968,
        'pack_gift':(652+527)/1525,
    }
    hours={'test_tubes':selection['test_tubes']['train_frames']/63041*28643/3600}
    for profile,rate in pilot_seconds_per_frame.items():
        frames=selection[profile]['train_frames']+selection[profile]['validation_frames']
        hours[profile]=frames*rate/8/3600
    (report/'runtime_estimate.json').write_text(json.dumps({
        'uncached_linear_remaining_hours':hours,'uncached_total_hours':sum(hours.values()),
        'planning_range_hours':[24,36],
        'assumptions':'Existing five complete stores reused; quality-held roles omitted; pilot linear frame scaling with eight balanced workers.',
        'limitations':'No measured new full-episode throughput yet. Window timing is order-confounded; no guaranteed speedup multiplier. Excludes future policy training and quality rework.'
    },indent=2)+'\n')
    print(json.dumps({k:v for k,v in admission.items() if k!='rows'},indent=2))
    if not admitted:raise RuntimeError('Cache equivalence failed: production remains blocked')


if __name__=='__main__':main()
