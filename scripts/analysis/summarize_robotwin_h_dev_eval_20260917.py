"""CPU validation/summary of the new fixed-panel HPO dynamic queue."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from scripts.analysis.robotwin_parallel_eval_queue_20260917 import result_value
from scripts.analysis.summarize_robotwin_imagewam_full50_eval_20260910 import task_records


def validated_task(packet, manifest, phase, task, job):
    """Same completion/provenance check for final reports and retained results."""
    episodes = manifest['episodes_per_task_per_phase']
    if job['status'] != 'complete' or job['returncode'] != 0:
        raise ValueError(f'Unfinished/failed worker: {phase}/{task}')
    if f'ckpt={manifest["source"]["checkpoint"]}' not in job['command']:
        raise ValueError('Worker checkpoint differs from the prepared packet')
    seed_file = packet/'assets'/f'{phase}_seed_manifest.json'
    fixed = json.loads(seed_file.read_text())['tasks'][task]['accepted']
    root = Path(manifest['result_dirs'][phase])/task
    rows = sorted(task_records(root/'episode_end_states.jsonl', episodes), key=lambda r:r['episode_idx'])
    expected = [(r['seed'], r['instructions']['unseen']) for r in fixed]
    if [(r['seed'], r['instruction']) for r in rows] != expected:
        raise ValueError(f'Scene/instruction panel drift: {phase}/{task}')
    receipt = json.loads((root/'eval_seed_manifest_receipt.json').read_text())
    if (receipt['sha256'] != hashlib.sha256(seed_file.read_bytes()).hexdigest()
            or receipt['seeds'] != [r['seed'] for r in fixed]
            or receipt['expert_check_replayed'] is not False
            or receipt['fixed_seed_setup_failure_policy'] != 'fail_closed'):
        raise ValueError(f'Wrong fixed-panel receipt: {phase}/{task}')
    rate = result_value(root/f'_result_{phase}.txt')
    if abs(rate-sum(r['success'] for r in rows)/episodes) > 1e-10:
        raise ValueError(f'Rollout/result count mismatch: {phase}/{task}')
    return rows, rate


def collect(packet, queue):
    manifest = json.loads((packet/'manifest.json').read_text())
    ledger = json.loads((queue/'ledger.json').read_text())
    tasks = manifest['tasks']
    keys = {f'{phase}__{task}' for phase in ('clean','random') for task in tasks}
    if not ledger.get('complete') or set(ledger['jobs']) != keys:
        raise ValueError('Incomplete dynamic evaluation queue; do not report a full-panel rate')
    per_task, rollouts, overall = [], [], {}
    episodes = manifest['episodes_per_task_per_phase']
    for phase in ('clean','random'):
        total_success = 0
        for task in tasks:
            job = ledger['jobs'][f'{phase}__{task}']
            rows, rate = validated_task(packet, manifest, phase, task, job)
            success = sum(r['success'] for r in rows)
            total_success += success
            per_task.append(dict(phase=phase,task=task,N=episodes,success=success,success_rate=rate))
            rollouts.extend(dict(phase=phase,task=task,episode_idx=r['episode_idx'],scene_seed=r['seed'],
                instruction=r['instruction'],success=r['success'],take_action_cnt=r.get('take_action_cnt'),
                evaluation_seed=manifest['evaluation_seed'],training_seed=manifest['training_seed'],
                checkpoint=manifest['source']['checkpoint']) for r in rows)
        overall[phase] = dict(N=len(tasks)*episodes,success=total_success,
                             success_rate=total_success/(len(tasks)*episodes))
    return dict(overall=overall,per_task=per_task,source=manifest['source'],
        protocol='Shared fixed scenes/instructions; development panel, not a new official main result',
        limitations=manifest['limitations']), rollouts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', required=True, type=Path)
    parser.add_argument('--queue', required=True, type=Path)
    args = parser.parse_args()
    report, rows = collect(args.packet, args.queue)
    output = args.packet/'summary'; output.mkdir(exist_ok=False)
    (output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    for name, records in [('per_task.csv',report['per_task']),('rollouts.csv',rows)]:
        with (output/name).open('w') as handle:
            writer = csv.DictWriter(handle,fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)
    print(json.dumps(report['overall'],indent=2))
