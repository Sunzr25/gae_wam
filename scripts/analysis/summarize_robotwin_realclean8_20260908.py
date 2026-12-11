"""Summarize the actual clean-v3 timing probe, including incomplete runs."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics


def summarize(run):
    output = run/'imagewam'
    records = [json.loads(p.read_text()) for p in sorted(output.glob('rank_*.json'))]
    interval_path = output/'optimizer_intervals.jsonl'
    intervals = [json.loads(line) for line in interval_path.read_text().splitlines() if line.strip()] if interval_path.exists() else []
    steady = [r['seconds'] for r in intervals if r['step'] > 10]
    main = next((r for r in records if r['rank'] == 0), {})
    report = dict(collected_utc=datetime.now(timezone.utc).isoformat(), run=str(run),
                  status='PASS' if len(records) == 8 and all(r['status'] == 'passed' for r in records) else 'RUNNING_OR_FAILED',
                  latest_step=max([r['step'] for r in intervals], default=main.get('completed_steps', 0)),
                  source_protocol=json.loads((output/'protocol.json').read_text()),
                  ranks=records, optimizer_intervals=intervals,
                  timing_scope='Actual node-local real-data training: I/O, PyAV decode, augment, Qwen load, GPU compute, backward, optimizer; no checkpoint/evaluation',
                  teacher_scope='ImageWAM only: GeoEffect teacher not evaluated in this run',
                  excluded_first_steps=10)
    if steady:
        mean = statistics.mean(steady)
        report.update(timed_optimizer_steps=len(steady), mean_step_seconds=mean,
                      median_step_seconds=statistics.median(steady), max_step_seconds=max(steady),
                      p95_step_seconds=statistics.quantiles(steady, n=20, method='inclusive')[18] if len(steady)>1 else steady[0],
                      samples_per_second=384/mean, estimated_30000_steps_hours=mean*30000/3600,
                      estimated_7100_steps_hours=mean*7100/3600,
                      estimate_scope='Conditional on sustained measured throughput; excludes setup, periodic checkpoints/evaluation, long-run stalls',
                      latest_20_mean_seconds=statistics.mean(steady[-20:]))
    if records:
        report.update(max_peak_allocated_gib=max(r['peak_allocated_gib'] for r in records),
                      max_peak_reserved_gib=max(r['peak_reserved_gib'] for r in records),
                      training_seconds=main.get('training_seconds'), stop_reason=main.get('stop_reason'))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--run', type=Path, default=Path('/data/user/mask3dimagewam/runs/robotwin-realclean8-probe-20260908-r3'))
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    report = summarize(a.run)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in {'ranks','optimizer_intervals','source_protocol'}}, indent=2))
