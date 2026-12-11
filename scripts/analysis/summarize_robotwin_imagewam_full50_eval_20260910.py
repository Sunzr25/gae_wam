"""Validate every rollout and report clean/random separately, never pad failures."""
import argparse
import csv
import json
from pathlib import Path


def task_records(path, expected):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != expected:
        raise ValueError(f'Incomplete rollout count: {path}: {len(rows)} != {expected}')
    if {r['episode_idx'] for r in rows} != set(range(expected)) or len({r['seed'] for r in rows}) != expected:
        raise ValueError(f'Duplicate/missing episode ID or scene seed: {path}')
    if not all(type(r['success']) is bool and isinstance(r['instruction'], str) and r['instruction'].strip() for r in rows):
        raise ValueError(f'Invalid success/instruction record: {path}')
    return rows


def collect(manifest, phases):
    per_task, rollouts, overall = [], [], {}
    for phase in phases:
        root = Path(manifest['result_dirs'][phase])
        failed = root / 'failed_tasks.txt'
        if not failed.exists() or failed.read_text().strip():
            raise ValueError(f'Missing completion record or failed tasks: {failed}')
        summary = json.loads((root / 'summary.json').read_text())
        contract = summary['contract']
        expected = manifest['episodes_per_task'][phase]
        if summary['phases'] != [phase] or contract['eval_num_episodes'] != expected or contract['seed'] != manifest['evaluation_seed'] or contract['checkpoint'] != manifest['source']['checkpoint']:
            raise ValueError('Result protocol/checkpoint differs from the prepared evaluation')
        if contract['task_configs'] != {phase: manifest['phase_task_configs'][phase]}:
            raise ValueError('Wrong clean/random task config')
        if len(summary['per_task']) != 50 or {r['task_name'] for r in summary['per_task']} != set(manifest['tasks']):
            raise ValueError('Result does not contain all 50 tasks exactly once')
        rates = {r['task_name']: r[f'{phase}_success_rate'] for r in summary['per_task']}
        phase_success = 0
        for task in manifest['tasks']:
            rows = task_records(root / task / 'episode_end_states.jsonl', expected)
            success = sum(r['success'] for r in rows)
            if rates[task] is None or abs(rates[task] - success / expected) > 1e-10:
                raise ValueError(f'Success count disagrees with manager summary: {task}/{phase}')
            phase_success += success
            per_task.append(dict(phase=phase, task=task, N=expected, success=success, success_rate=success / expected))
            rollouts.extend(dict(phase=phase, task=task, episode_idx=r['episode_idx'], scene_seed=r['seed'],
                                 evaluation_seed=manifest['evaluation_seed'], instruction=r['instruction'],
                                 success=r['success'], take_action_cnt=r.get('take_action_cnt'),
                                 step_lim=r.get('step_lim'), video_path=r.get('video_path')) for r in rows)
        total = expected * 50
        overall[phase] = dict(N=total, success=phase_success, success_rate=phase_success / total)
    return dict(overall=overall, per_task=per_task), rollouts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--packet', required=True, type=Path)
    p.add_argument('--phases', default='clean,random')
    a = p.parse_args()
    manifest = json.loads((a.packet / 'manifest.json').read_text())
    phases = a.phases.split(',')
    if phases not in (['clean'], ['random'], ['clean', 'random']):
        p.error('phases must be clean, random, or clean,random')
    report, rows = collect(manifest, phases)
    output = a.packet / ('summary_' + '_'.join(phases))
    output.mkdir(exist_ok=False)
    (output / 'summary.json').write_text(json.dumps(report, indent=2))
    for name, items in (('per_task.csv', report['per_task']), ('rollouts.csv', rows)):
        with (output / name).open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
    print(json.dumps(report['overall'], indent=2))


if __name__ == '__main__':
    main()
