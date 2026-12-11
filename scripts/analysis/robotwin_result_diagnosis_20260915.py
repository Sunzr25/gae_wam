"""CPU-only descriptive diagnosis of the existing clean-only RoboTwin pair."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import yaml

from scripts.analysis.robotwin_motion_group_projection import PACKETS, capture, analyze, closed
from scripts.analysis.summarize_robotwin_imagewam_full50_eval_20260910 import collect

TEACHER = Path('/data/user/mask3dimagewam/runs/robotwin-empty-cup-retry-20260909-r1/teacher_audit.json')


def differences(a, b, prefix=''):
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(a.keys() | b.keys()):
            yield from differences(a.get(key), b.get(key), f'{prefix}.{key}')
    elif a != b:
        yield dict(key=prefix, imagewam=a, effectwam=b)


def build_report(snapshot):
    motion = analyze(snapshot)
    manifests = {}; clean = {}; configs = {}; states = {}; records = {}
    for method, packet in PACKETS.items():
        m = json.loads((packet/'manifest.json').read_text()); manifests[method] = m
        c, _ = collect(m, ['clean', 'random'] if method == 'imagewam' else ['clean'])
        clean[method] = {r['task']: r['success'] for r in c['per_task'] if r['phase'] == 'clean'}
        configs[method] = yaml.safe_load(Path(m['source']['config']).read_text())
        state_path = Path(m['source']['config']).parent/'checkpoints/state/step_030000/trainer_state.json'
        states[method] = dict(path=str(state_path), state=json.loads(state_path.read_text()))
        records[method] = {}
        for phase in ['clean', 'random']:
            records[method][phase] = {}
            for row in snapshot['per_task']:
                if phase == 'random' and not closed(row): continue
                path = Path(m['result_dirs'][phase])/row['task']/'episode_end_states.jsonl'
                rr = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
                assert len(rr) == 100 and len({r['seed'] for r in rr}) == 100
                expected = clean[method][row['task']] if phase == 'clean' else row[method]['success']
                assert sum(r['success'] for r in rr) == expected
                records[method][phase][row['task']] = rr
    teacher = json.loads(TEACHER.read_text())
    per_task = []
    for r in snapshot['per_task']:
        task = r['task']; i = r['imagewam']; e = r['effectwam']
        ct = teacher['paired_effect_teacher']['tasks'][task]
        per_task.append(dict(task=task, group=r['group'], clean_imagewam=clean['imagewam'][task],
            clean_effectwam=clean['effectwam'][task], clean_net=clean['effectwam'][task]-clean['imagewam'][task],
            random_imagewam_N=i['N'], random_imagewam=i['success'], random_effectwam_N=e['N'],
            random_effectwam=e['success'], random_both_complete=closed(r),
            random_net=e['success']-i['success'] if closed(r) else None,
            teacher_2d_fraction=ct['usable_2d_fraction'], teacher_3d_fraction=ct['usable_3d_fraction'],
            random_imagewam_source=i['path'], random_effectwam_source=e['path']))
    done = [r for r in per_task if r['random_both_complete']]
    pending = [r for r in per_task if not r['random_both_complete']]
    ci = sum(clean['imagewam'].values()); ce = sum(clean['effectwam'].values())
    ri = sum(r['random_imagewam'] for r in per_task)
    done_e = sum(r['random_effectwam'] for r in done)
    remaining_i = sum(r['random_imagewam'] for r in pending)
    assert ri == 916 and ci == 4122 and ce == 4199
    assert sum(r['random_imagewam_N'] for r in per_task) == 5000
    exact_thresholds = dict(imagewam_final_random_success=ri, clean_net_success=ce-ci,
        effect_random_for_average_tie=ci+ri-ce, effect_random_for_average_strict_win=ci+ri-ce+1,
        effect_random_for_random_strict_win=ri+1, incomplete_tasks=len(pending),
        imagewam_success_on_incomplete_tasks=remaining_i,
        effect_success_on_incomplete_tasks_for_average_strict_win=ci+ri-ce+1-done_e,
        effect_success_on_incomplete_tasks_for_random_strict_win=ri+1-done_e,
        incomplete_tasks_net_for_average_tie=ci+ri-ce-done_e-remaining_i,
        incomplete_tasks_net_for_random_strict_win=ri+1-done_e-remaining_i)
    scenarios = []
    for net in [20, 0, exact_thresholds['incomplete_tasks_net_for_average_tie'], -25, -40]:
        er = done_e+remaining_i+net
        scenarios.append(dict(remaining_task_net_success_assumed=net, effect_final_random_success=er,
            effect_final_random_pct=er/50, effect_average_pct=(ce+er)/100,
            average_delta_pp=(ce+er-ci-ri)/100))
    pairing = {}
    for phase in ['clean', 'random']:
        ps = dict(tasks=len(records['imagewam'][phase]), common_scene_seed=0,
                  common_seed_and_instruction=0, failure_counts={}, failure_at_step_limit={})
        for task, ir in records['imagewam'][phase].items():
            er = records['effectwam'][phase][task]
            ix = {r['seed']: r for r in ir}; ex = {r['seed']: r for r in er}
            shared = ix.keys() & ex.keys()
            ps['common_scene_seed'] += len(shared)
            ps['common_seed_and_instruction'] += sum(ix[k]['instruction'] == ex[k]['instruction'] for k in shared)
            for method, rr in [('imagewam', ir), ('effectwam', er)]:
                failures = [r for r in rr if not r['success']]
                ps['failure_counts'][method] = ps['failure_counts'].get(method, 0)+len(failures)
                ps['failure_at_step_limit'][method] = ps['failure_at_step_limit'].get(method, 0)+sum(
                    r['take_action_cnt'] >= r['step_lim'] for r in failures)
        ps['strictly_paired'] = False
        ps['note'] = 'Even shared seed+instruction does not certify identical initial RGB/randomization history.'
        pairing[phase] = ps
    live = dict(N=sum(r['random_effectwam_N'] for r in per_task),
                success=sum(r['random_effectwam'] for r in per_task),
                complete_tasks=len(done), active_tasks=sum(0 < r['random_effectwam_N'] < 100 for r in per_task),
                not_started_tasks=sum(r['random_effectwam_N'] == 0 for r in per_task))
    report = dict(captured_utc=snapshot['captured_utc'], calculation_utc=datetime.now(timezone.utc).isoformat(),
        clean=dict(imagewam_success=ci, effectwam_success=ce, N_per_method=5000,
                   wins=sum(r['clean_net'] > 0 for r in per_task), ties=sum(r['clean_net'] == 0 for r in per_task),
                   losses=sum(r['clean_net'] < 0 for r in per_task)), effect_random_live=live,
        same_completed_tasks_clean=dict(N_per_method=100*len(done),
            imagewam_success=sum(r['clean_imagewam'] for r in done), effectwam_success=sum(r['clean_effectwam'] for r in done)),
        random_completed=motion['complete_common'], groups=motion['groups'],
        incomplete_tasks_thresholds=exact_thresholds, descriptive_scenarios=scenarios,
        group_mean_scenario={k:v for k,v in motion['simple_linear_projection'].items() if k != 'per_task'},
        pairing=pairing, training_states=states,
        training_config_diff=list(differences(configs['imagewam'], configs['effectwam'])),
        teacher=dict(source=str(TEACHER), overall=teacher['paired_effect_teacher']['overall'],
                     limitation=teacher['paired_effect_teacher']['limitation'], accounting=teacher['accounting'],
                     blockers=teacher['blockers'], every_task_sampled=teacher['every_task_has_sampled_2d_and_3d']),
        limitations=snapshot['limitations']+['No causal mechanism, training overfitting, paired p-value or winning probability inferred.'])
    return report, per_task


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    snapshot = capture(); report, rows = build_report(snapshot)
    a.output.mkdir(parents=True)
    for name, value in [('source_snapshot.json', snapshot), ('analysis.json', report)]:
        (a.output/name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    with (a.output/'per_task.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(json.dumps({k:v for k,v in report.items() if k not in ['training_states','training_config_diff']}, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
