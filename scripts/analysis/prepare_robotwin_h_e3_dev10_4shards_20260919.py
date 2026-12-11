"""E3 6k, exactly the corrected E1 6k fixed-10 HPO protocol, four shards."""
import argparse
import csv
import json
from pathlib import Path
import tempfile

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import yaml

from scripts.analysis.prepare_robotwin_h_tuning_eval_20260917 import prepare as prepare_packet
from scripts.analysis.prepare_robotwin_e1_full30k_4shards_20260919 import partition
from scripts.analysis.prepare_robotwin_e3_6k_4shards_20260919 import final_gate
from scripts.analysis.prepare_robotwin_geoeffect_full50_eval_20260911 import differences
from scripts.analysis.robotwin_fixed_panel_progress_20260918 import patch_packet, PanelProgress
from scripts.analysis.robotwin_parallel_eval_queue_20260917 import make_jobs, run as run_queue
from scripts.analysis.resume_robotwin_h_dev_unstable_20260918 import completed_job, fixed_records
from scripts.setup.build_robotwin_h_dev_curobo_20260917 import require_runtime

RUNS = Path('/data/user/mask3dimagewam/runs')
TRAIN = RUNS/'robotwin-h-tuning-clean-20260917/e3_weakagree-seed42-sched30000-stop6000-r1'
REFERENCE = RUNS/'robotwin-h-dev-eval-20260917/e1-remaining-20260918-r2/evaluation'
ROOT = RUNS/'robotwin-h-dev-eval-20260917/e3-dev10-4shards-20260919-r1'
JOBS = ('shard1', 'shard2', 'shard3', 'shard4')
PHASES = ('clean', 'random')


def load(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2)
        f.write('\n')


def normalized(cfg, packet, checkpoint):
    text = json.dumps(cfg).replace(str(packet), '<PACKET>').replace(checkpoint, '<CHECKPOINT>')
    value = json.loads(text)
    value.pop('output_dir', None)  
    return value


def compare_reference(packet, manifest):
    old = load(REFERENCE/'manifest.json')
    for key in ('training_seed', 'evaluation_seed', 'tasks', 'task_step_limits',
                'episodes_per_task_per_phase', 'expected_rollouts', 'fixed_panel_patch'):
        if old[key] != manifest[key]:
            raise ValueError(f'E1 6k reference differs: {key}')
    diffs = {}
    for phase in PHASES:
        a = yaml.safe_load((REFERENCE/f'{phase}_resolved.yaml').read_text())
        b = yaml.safe_load((packet/f'{phase}_resolved.yaml').read_text())
        diffs[phase] = differences(normalized(a, REFERENCE, old['source']['checkpoint']),
                                  normalized(b, packet, manifest['source']['checkpoint']))
        if diffs[phase]:
            raise ValueError(f'E3 deployment differs from E1 6k: {diffs[phase]}')
        if (REFERENCE/f'assets/{phase}_seed_manifest.json').read_bytes() != (packet/f'assets/{phase}_seed_manifest.json').read_bytes():
            raise ValueError('Fixed scene/instruction panel differs from E1')
    if load(REFERENCE/'assets/dataset_stats.json') != load(packet/'assets/dataset_stats.json'):
        raise ValueError('Normalization differs from E1')
    for rel in ('third_party/RoboTwin/script/eval_policy.py',
                'third_party/RoboTwin/envs/_base_task.py',
                'third_party/RoboTwin/envs/open_laptop.py',
                'third_party/RoboTwin/envs/place_object_scale.py',
                'third_party/RoboTwin/envs/put_object_cabinet.py',
                'experiments/robotwin/eval_robotwin_single.py',
                'scripts/analysis/robotwin_fixed_panel_progress_20260918.py'):
        if (REFERENCE/'code'/rel).read_bytes() != (packet/'code'/rel).read_bytes():
            raise ValueError(f'Repaired evaluator differs from E1 r2: {rel}')
    return dict(reference=str(REFERENCE), effective_config_diff=diffs,
        only_changes=['checkpoint identity', 'private output/source paths', 'unused training output timestamp'],
        seed_instruction_files_identical=True, normalization_identical=True,
        repaired_evaluator_files_identical=True)


def selected_jobs(packet, manifest, plan, shard):
    flat = [t for name in JOBS for t in plan['groups'][name]]
    if len(flat) != 50 or len(set(flat)) != 50 or set(flat) != set(manifest['tasks']):
        raise ValueError('Duplicate/missing task coverage')
    items = [j for j in make_jobs(packet, manifest) if j['task'] in plan['groups'][shard]]
    if (len(items) != 2*len(plan['groups'][shard])
            or len({j['id'] for j in items}) != len(items)
            or any(j['episodes'] != 10 for j in items)):
        raise ValueError('Shard task/phase scope changed')
    return items


def prepare(root):
    final_gate(TRAIN, require=True)
    root.mkdir(parents=True, exist_ok=False)
    root.chmod(0o1777)
    packet = root/'evaluation'
    manifest = prepare_packet(TRAIN, packet,
        {p: REFERENCE/f'assets/{p}_seed_manifest.json' for p in PHASES}, 10)
    manifest['fixed_panel_patch'] = patch_packet(packet)
    manifest['four_shard_reference'] = str(REFERENCE)
    manifest['limitations'].extend([
        'Matches E1 6k corrected HPO r2; not the seed43/100-episode main-table evaluation.',
        'Unstable setup is technical missing. Compare only shared valid episode identities.',
        'E3 is a 6000-step screening checkpoint with a 30000-step LR schedule, not a full30k checkpoint.'])

    (packet/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    write(packet/'e1_6k_protocol_diff.json', compare_reference(packet, manifest))
    groups = partition(manifest['task_step_limits'])
    plan = dict(training_run=str(TRAIN), training_seed=42, evaluation_seed=42,
        checkpoint_step=6000, scheduler_horizon=30000, episodes_per_task_per_phase=10,
        expected_rollouts={'clean': 500, 'random': 500, 'total': 1000},
        groups=groups, shards={}, reference=str(REFERENCE),
        scheduling='4 independent 8-GPU allocations, 1 worker/GPU. Disjoint original tasks, both phases. Long tasks first.',
        evaluator='E1 6k fixed panel / corrected r2; no automatic retry or seed replacement',
        training_started=False, evaluation_started=False)
    for shard, tasks in groups.items():
        work = root/shard
        work.mkdir()
        work.chmod(0o1777)
        jobs = selected_jobs(packet, manifest, plan, shard)
        plan['shards'][shard] = dict(task_count=len(tasks), jobs=[j['id'] for j in jobs],
            planned_episodes=len(tasks)*20, output=str(work/'queue'))
    for directory in [packet, packet/'code', packet/'parallel_queue_claims',
                      *(Path(d) for d in manifest['result_dirs'].values())]:
        directory.mkdir(parents=True, exist_ok=True)
        directory.chmod(0o1777)
    write(root/'plan.json', plan)
    return plan


def check(root, shard):
    packet = root/'evaluation'
    m, plan = load(packet/'manifest.json'), load(root/'plan.json')
    if (m['source']['checkpoint'] != str(TRAIN/'checkpoints/weights/step_006000.pt')
            or m['source']['step'] != 6000 or m['source']['scheduler_horizon'] != 30000
            or m['source']['stop_after_steps'] != 6000 or m['evaluation_seed'] != 42):
        raise ValueError('Wrong E3 checkpoint or evaluation identity')
    final_gate(TRAIN, require=True)
    if yaml.safe_load((TRAIN/'config.yaml').read_text()) != yaml.safe_load((packet/'assets/source_training_config.yaml').read_text()):
        raise ValueError('Actual training config changed')
    compare_reference(packet, m)
    for phase in PHASES:
        with initialize_config_dir(config_dir=str(packet/'code/configs'), version_base='1.3'):
            live = OmegaConf.to_container(compose(config_name='sim_robotwin', overrides=m['command_overrides'][phase]), resolve=True)
        saved = yaml.safe_load((packet/f'{phase}_resolved.yaml').read_text())
        if normalized(live, packet, m['source']['checkpoint']) != normalized(saved, packet, m['source']['checkpoint']):
            raise ValueError('Launch overrides differ from audited resolved config')
    jobs = selected_jobs(packet, m, plan, shard)
    if (root/shard/'queue').exists() or any((packet/'parallel_queue_claims'/f'{j["id"]}.json').exists() for j in jobs):
        raise FileExistsError('Shard already started; no implicit retry or overwrite')
    require_runtime()
    for folder in (root/shard, packet/'code', packet/'parallel_queue_claims',
                   *(Path(d) for d in m['result_dirs'].values())):
        with tempfile.TemporaryDirectory(prefix='permission-probe-', dir=folder):
            pass
    for key in ('flux2_model_path', 'ae_model_path'):
        with Path(saved['model'][key]).open('rb') as f:
            f.read(1)
    qwen = Path(saved['model']['qwen3_model_spec'])
    for name in set(load(qwen/'model.safetensors.index.json')['weight_map'].values()):
        with (qwen/name).open('rb') as f:
            f.read(1)
    return dict(ready=True, shard=shard, tasks=len(plan['groups'][shard]),
        planned_rollouts=sum(j['episodes'] for j in jobs), evaluation_seed=42,
        checkpoint_step=6000, reference_protocol='E1 6k r2 fixed-10',
        cpu_only=True, gpu_runtime_validation_pending=True)


def collect(root, shard):
    packet = root/'evaluation'
    m, plan = load(packet/'manifest.json'), load(root/'plan.json')
    jobs = selected_jobs(packet, m, plan, shard)
    ledger = load(root/shard/'queue/ledger.json')
    if not ledger.get('complete') or set(ledger['jobs']) != {j['id'] for j in jobs}:
        raise ValueError('Shard queue incomplete')
    reports = {p: dict(planned=0, valid=0, technical_missing=0, success=0) for p in PHASES}
    episodes = []
    for job in jobs:
        checked = completed_job(packet, m, job)
        r = ledger['jobs'][job['id']]
        if r['returncode'] != 0 or r['status'] != checked['status']:
            raise ValueError('Worker status / original records mismatch')
        panel = checked['panel_summary']
        out = reports[job['phase']]
        for key in ('planned', 'valid', 'technical_missing'):
            out[key] += panel[key]
        out['success'] += panel['successes']
        progress = PanelProgress(Path(m['result_dirs'][job['phase']])/job['task'],
                                 fixed_records(packet, job['phase'], job['task']))
        for idx, row in sorted({**progress.valid, **progress.errors}.items()):
            episodes.append(dict(phase=job['phase'], task=job['task'], episode_idx=idx,
                scene_seed=row['seed'], instruction=row['instruction'], success=row['success'],
                technical_missing=idx in progress.errors, evaluation_seed=42,
                checkpoint=m['source']['checkpoint']))
    for report in reports.values():
        if report['valid'] + report['technical_missing'] != report['planned']:
            raise ValueError('Invalid denominator accounting')
        report['valid_only_success_rate'] = report['success']/report['valid'] if report['valid'] else None
        report['full_panel_success_rate'] = None if report['technical_missing'] else report['success']/report['planned']
    return reports, episodes


def execute(root, shard, gpu_ids):
    check(root, shard)
    packet = root/'evaluation'
    m, plan = load(packet/'manifest.json'), load(root/'plan.json')
    jobs = selected_jobs(packet, m, plan, shard)
    output = root/shard/'queue'
    output.mkdir(exist_ok=False)
    run_queue(packet, jobs, output, gpu_ids, 1,
              completion_reader=lambda job: completed_job(packet, m, job))
    report, _ = collect(root, shard)
    write(root/shard/'summary.json', report)
    return report


def aggregate(root):
    episodes = []
    for shard in JOBS:
        _, rows = collect(root, shard)
        episodes.extend(rows)
    keys = {(r['phase'], r['task'], r['episode_idx']) for r in episodes}
    if len(episodes) != 1000 or len(keys) != 1000:
        raise ValueError('Duplicate/missing fixed-panel identities')
    report = {}
    for phase in PHASES:
        rows = [r for r in episodes if r['phase'] == phase]
        if len(rows) != 500 or len({r['task'] for r in rows}) != 50:
            raise ValueError('Phase does not cover 50 x 10')
        valid = sum(not r['technical_missing'] for r in rows)
        success = sum(r['success'] is True for r in rows)
        report[phase] = dict(planned=500, valid=valid, technical_missing=500-valid, success=success,
            valid_only_success_rate=success/valid if valid else None,
            full_panel_success_rate=success/500 if valid == 500 else None)
    output = root/'summary_full_panel'
    output.mkdir(exist_ok=False)
    write(output/'summary.json', dict(overall=report,
        limitation='Development panel. With technical missing, compare only shared valid identities; no unconditional full-panel rate.'))
    with (output/'paired_identity_inputs.csv').open('x') as f:
        writer = csv.DictWriter(f, fieldnames=list(episodes[0]))
        writer.writeheader()
        writer.writerows(episodes)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'preflight', 'run', 'aggregate'])
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--shard', choices=JOBS)
    p.add_argument('--gpu-ids', default='0,1,2,3,4,5,6,7')
    a = p.parse_args()
    if a.mode == 'prepare':
        result = prepare(a.root)
    elif a.mode == 'aggregate':
        result = aggregate(a.root)
    elif not a.shard:
        p.error('--shard is required')
    elif a.mode == 'preflight':
        result = check(a.root, a.shard)
    else:
        ids = a.gpu_ids.split(',')
        if len(ids) != 8 or len(set(ids)) != 8:
            p.error('Exactly 8 distinct allocated GPU IDs are required')
        result = execute(a.root, a.shard, ids)
    print(json.dumps(result, indent=2))
