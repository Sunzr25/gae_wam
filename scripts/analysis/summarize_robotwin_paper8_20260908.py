"""Collect completed resource probes and a point-in-time download inventory."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics


def collect(run, data):
    source = json.loads((data / 'download_source_manifest.json').read_text())
    inventory = []
    for item in source['files']:
        if not item['name'].startswith('robotwin2.0.tar.gz.part-'):
            continue
        full = data / item['name']
        incomplete = list((data / '.cache/huggingface/download').glob(f"*.{item['sha256']}.incomplete"))
        present = full.stat().st_size if full.exists() else sum(p.stat().st_size for p in incomplete)
        inventory.append(dict(name=item['name'], expected_bytes=item['bytes'],
                              present_bytes=present, completed_file=full.exists()))
    result = dict(collected_utc=datetime.now(timezone.utc).isoformat(),
                  run=str(run), data_release=source['repo_id'], revision=source['revision'],
                  download_inventory=inventory,
                  downloaded_bytes=sum(x['present_bytes'] for x in inventory),
                  expected_archive_bytes=sum(x['expected_bytes'] for x in inventory),
                  full_archive_hashes_verified=(data / 'download_verified.json').exists(), methods={})
    for method in ('imagewam', 'geoeffect'):
        records = [json.loads(p.read_text()) for p in sorted((run / method).glob('rank_*.json'))]
        if not records:
            result['methods'][method] = dict(status='NO_COMPLETION_RECORD')
            continue
        main = next((r for r in records if r['rank'] == 0), {})
        timings = [r['seconds'] for r in main.get('step_intervals', []) if r['step'] > 8]
        summary = dict(status='PASS' if len(records) == 8 and all(r['status'] == 'passed' for r in records) else 'INCOMPLETE_OR_FAILED',
                       rank_records=records, world_size=len(records),
                       max_peak_allocated_gib=max(r['peak_allocated_gib'] for r in records),
                       max_peak_reserved_gib=max(r['peak_reserved_gib'] for r in records))
        if timings:
            mean = statistics.mean(timings)
            summary.update(timed_optimizer_steps=len(timings), mean_optimizer_step_seconds=mean,
                           median_optimizer_step_seconds=statistics.median(timings),
                           samples_per_second=384 / mean,
                           compute_only_30000_steps_hours=mean*30000/3600,
                           compute_only_1000_steps_hours=mean*1000/3600,
                           scenario_30000_steps_with_10_to_25_percent_overhead_hours=[mean*30000/3600*x for x in (1.1, 1.25)])
        result['methods'][method] = summary
    result['limitations'] = [
        'Synthetic repeated inputs: no real data I/O, augmentation, cache misses, or teacher-quality estimate.',
        'Dense 128-token cached context; actual compact text padding may alter compute and memory.',
        '32 optimizer steps only; first 8 excluded from timing. No long-run stability guarantee.',
        '30k scheduler horizon, original 5% warmup and GeoEffect 100-step ramp retained; probe stops during warmup/ramp.',
        'No model checkpoint, offline evaluation, or robot/simulator rollout saved or started.',
        'A800 measured directly; do not extrapolate H20 or 16-GPU speed linearly.',
        'Five-epoch duration needs actual retained train-window count after download, split and nonidle filtering.',
        '10-25% overhead is a planning scenario, not a measured end-to-end confidence interval.',
    ]
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--run', type=Path, default=Path('/data/user/mask3dimagewam/runs/robotwin-paper8-resource-probe-20260908-r1'))
    p.add_argument('--data', type=Path, default=Path('/data/user/gae_wam/ImageWAM/data/robotwin2.0-fastwam'))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    report = collect(args.run, args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    for name, method in report['methods'].items():
        print(name, json.dumps({k:v for k,v in method.items() if k != 'rank_records'}))
    print('download', report['downloaded_bytes'], '/', report['expected_archive_bytes'])
