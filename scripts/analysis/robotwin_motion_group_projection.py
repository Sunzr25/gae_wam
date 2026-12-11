"""Read-only rollout inputs; descriptive motion-group analysis, NOT paired inference."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path


BASE = Path('/data/user/mask3dimagewam/runs')
PACKETS = {
    'imagewam': BASE/'robotwin-imagewam-full50-eval-20260910/clean30k-eval-EKjLttKm/evaluation',
    'effectwam': BASE/'robotwin-geoeffect-full50-eval-20260911/eval-miMag5xH/evaluation',
}
STATIC = {'click_alarmclock', 'click_bell', 'press_stapler'}
HINGED = {'open_laptop', 'open_microwave', 'turn_switch'}
GROUPS = ('movable_target', 'static_contact', 'fixed_base_articulated')


def motion_group(task):
    return 'static_contact' if task in STATIC else 'fixed_base_articulated' if task in HINGED else 'movable_target'


def validate_rows(rows, path):
    if len(rows) > 100:
        raise ValueError(f'Too many episodes: {path}')
    if (len({r['episode_idx'] for r in rows}) != len(rows)
            or {r['episode_idx'] for r in rows} != set(range(len(rows)))
            or len({r['seed'] for r in rows}) != len(rows)):
        raise ValueError(f'Duplicate/missing episode or seed: {path}')
    if not all(type(r['success']) is bool for r in rows):
        raise ValueError(f'Unknown/non-boolean outcome: {path}')


def capture():
    models = {}; raw = {}; manifest_tasks = None
    for name, packet in PACKETS.items():
        manifest = json.loads((packet/'manifest.json').read_text())
        if manifest_tasks is None:
            manifest_tasks = manifest['tasks']
        if manifest['tasks'] != manifest_tasks or len(set(manifest_tasks)) != 50:
            raise ValueError('Task sets differ or are not all 50 tasks')
        if manifest['episodes_per_task']['random'] != 100:
            raise ValueError('This report expects 100 episodes/task')
        models[name] = dict(manifest=str(packet/'manifest.json'), source=manifest['source'],
                            training_seed=manifest['training_seed'], evaluation_seed=manifest['evaluation_seed'])
        raw[name] = {}
        for task in manifest_tasks:
            path = Path(manifest['result_dirs']['random'])/task/'episode_end_states.jsonl'
            rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.is_file() else []
            validate_rows(rows, path)
            raw[name][task] = dict(N=len(rows), success=sum(r['success'] for r in rows), path=str(path))
    per_task = [dict(task=t, group=motion_group(t), imagewam=raw['imagewam'][t],
                     effectwam=raw['effectwam'][t]) for t in manifest_tasks]
    return dict(captured_utc=datetime.now(timezone.utc).isoformat(), models=models, per_task=per_task,
                classification='Target physics: static rigid contact / fixed-root articulation / movable target',
                classification_source=str(PACKETS['effectwam']/'code/third_party/RoboTwin/envs'),
                limitations=['Post-hoc decomposition; not preregistered.',
                             'Same task set, not strictly matched rollout seeds/instructions.',
                             'One training seed; unfinished tasks are not a random sample.',
                             'Linear scenarios are not winning probabilities or confidence intervals.'])


def closed(row):
    return row['imagewam']['N'] == row['effectwam']['N'] == 100


def aggregate(rows):
    si = sum(r['imagewam']['success'] for r in rows)
    se = sum(r['effectwam']['success'] for r in rows)
    deltas = [r['effectwam']['success']-r['imagewam']['success'] for r in rows]
    n = 100*len(rows)
    return dict(tasks=len(rows), N_per_method=n, imagewam_success=si, effectwam_success=se,
                imagewam_rate_pct=100*si/n if n else None,
                effectwam_rate_pct=100*se/n if n else None,
                net_success=se-si, delta_pp=100*(se-si)/n if n else None,
                wins=sum(d>0 for d in deltas), ties=sum(d==0 for d in deltas), losses=sum(d<0 for d in deltas),
                positive_task_delta_sum=sum(d for d in deltas if d>0),
                negative_task_delta_sum=sum(d for d in deltas if d<0))


def forecast(rows, mean_deltas, bounded=False, baseline_upper=False, relative=False):
    """Group-mean difference extrapolation; optionally respect observed outcomes."""
    total_delta = 0.; details = []
    for row in rows:
        i, e = row['imagewam'], row['effectwam']
        base = i['success'] + (100-i['N'] if baseline_upper else 0)
        delta = (e['success']-i['success'] if closed(row) else
                 base*(mean_deltas[row['group']]-1) if relative else mean_deltas[row['group']])
        estimated = base+delta
        if bounded:
            estimated = max(e['success'], min(e['success']+100-e['N'], estimated))
            delta = estimated-base
        total_delta += delta
        details.append(dict(task=row['task'], projected_net_success=delta,
                            baseline_scenario=base, projected_effect_success=estimated))
    return dict(net_success=total_delta, delta_pp=100*total_delta/(100*len(rows)), per_task=details)


def analyze(snapshot):
    rows = snapshot['per_task']; done = [r for r in rows if closed(r)]
    groups = {}; means = {}
    for group in GROUPS:
        complete = [r for r in done if r['group']==group]
        total = sum(r['group']==group for r in rows)
        if not complete:
            raise ValueError(f'Cannot estimate {group}: no completed task in this group')
        groups[group] = aggregate(complete)
        groups[group].update(total_tasks=total, remaining_tasks=total-len(complete))
        means[group] = groups[group]['net_success']/len(complete)
    common = aggregate(done)
    binary = aggregate([r for r in done if r['group'] != 'static_contact'])
    binary_mean = binary['net_success']/binary['tasks']
    binary_delta = binary_mean*sum(r['group'] != 'static_contact' for r in rows)+means['static_contact']*sum(r['group']=='static_contact' for r in rows)
    pending_dynamic = groups['movable_target']['remaining_tasks']
    fixed_remainder = sum(means[g]*groups[g]['remaining_tasks'] for g in GROUPS if g!='movable_target')
    threshold = -(common['net_success']+fixed_remainder)/pending_dynamic
    ratios = {g:groups[g]['effectwam_success']/groups[g]['imagewam_success'] for g in GROUPS}
    relative_scenarios = {}
    for bounded in (False, True):
        relative_scenarios['observed_bounds' if bounded else 'linear'] = [
            {k:v for k,v in forecast(rows,ratios,bounded=bounded,baseline_upper=upper,relative=True).items() if k!='per_task'}
            for upper in (False,True)]
    scenarios = []
    for d in [0., means['movable_target'], 1., 2., 3., 5.]:
        m = dict(means, movable_target=d)
        linear = forecast(rows, m)
        lower = forecast(rows, m, bounded=True)
        upper = forecast(rows, m, bounded=True, baseline_upper=True)
        scenarios.append(dict(remaining_dynamic_delta_per_100=d,
                              linear_net_success=linear['net_success'], linear_delta_pp=linear['delta_pp'],
                              observed_bound_net_success=[lower['net_success'],upper['net_success']],
                              observed_bound_delta_pp=[lower['delta_pp'],upper['delta_pp']]))
    return dict(captured_utc=snapshot['captured_utc'], benchmark='RoboTwin Random',
                complete_common=common, groups=groups, group_mean_net_success_per_task=means,
                simple_linear_projection=forecast(rows,means),
                observed_bounds_projection=forecast(rows,means,bounded=True),
                binary_sensitivity=dict(nonstatic_complete=binary, projected_net_success=binary_delta,
                                        projected_delta_pp=100*binary_delta/(100*len(rows))),
                relative_success_ratio_sensitivity=dict(group_effect_to_image_ratios=ratios,**relative_scenarios),
                linear_break_even=dict(needed_remaining_dynamic_net_success=threshold*pending_dynamic,
                                       remaining_dynamic_tasks=pending_dynamic,
                                       mean_gain_per_100_for_tie=threshold,
                                       if_remaining_static_and_hinged_tie_needed_dynamic_net_success=-common['net_success']),
                scenarios=scenarios, limitations=snapshot['limitations'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--snapshot', type=Path, help='Reproduce from an already captured count snapshot')
    args = parser.parse_args()
    snapshot = json.loads(args.snapshot.read_text()) if args.snapshot else capture()
    result = analyze(snapshot)
    args.output.mkdir(parents=True, exist_ok=False)
    for name,obj in [('source_snapshot.json',snapshot),('analysis.json',result)]:
        (args.output/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    with (args.output/'per_task.csv').open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=['task','group','imagewam_N','imagewam_success','effectwam_N','effectwam_success','both_complete','net_success_if_complete'])
        writer.writeheader()
        for r in snapshot['per_task']:
            writer.writerow(dict(task=r['task'],group=r['group'],imagewam_N=r['imagewam']['N'],imagewam_success=r['imagewam']['success'],
                                 effectwam_N=r['effectwam']['N'],effectwam_success=r['effectwam']['success'],both_complete=closed(r),
                                 net_success_if_complete=r['effectwam']['success']-r['imagewam']['success'] if closed(r) else ''))
    compact={k:v for k,v in result.items() if k not in ('simple_linear_projection','observed_bounds_projection')}
    compact['projections']={k:{x:v for x,v in result[k].items() if x!='per_task'} for k in ('simple_linear_projection','observed_bounds_projection')}
    print(json.dumps(compact,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
