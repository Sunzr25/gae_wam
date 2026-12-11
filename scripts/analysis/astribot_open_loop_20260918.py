"""Frozen final policies on real recorded observations; NEVER imports robot SDK."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from scripts.analysis.astribot_open_loop_metrics_20260918 import (
    HORIZON, PROTOCOL, errors, summarize, combine, validate_commands,
)

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO.parent/'runs/astribot-four-single-30k-20260910-r1'
DEFAULT_OUTPUT = REPO/'artifacts/astribot_open_loop/20260918_r2'
PROFILES = ('basketball', 'fold_towel', 'penholder', 'pack_gift')
METHODS = ('imagewam', 'geoeffect')
EVALUATION_SEED = 20260918


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value, exclusive=False):
    path = Path(path)
    if exclusive:
        with path.open('x') as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
    else:
        tmp = path.with_name(path.name+'.tmp')
        with tmp.open('w') as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        tmp.replace(path)


def csv_write(path, rows):
    with Path(path).open('x') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def source_paths(record):
    root, ep = Path(record['root']), record['episode_index']
    suffix = f'chunk-{ep//1000:03d}'
    return (root/f'data/{suffix}/episode_{ep:06d}.parquet',
            [root/f'videos/{suffix}/images_dict.{view}.rgb/episode_{ep:06d}.mp4'
             for view in ('head', 'left', 'right')])


def prepare(output):
    import yaml
    profiles, jobs = {}, {}
    for profile in PROFILES:
        records = None
        for method in METHODS:
            run = RUNS/f'{profile}-{method}-s30000-seed42-r2'
            current = read(run/'assets/validation.json')
            if len(current) != 50 or (records is not None and current != records):
                raise ValueError('Require identical frozen 50-trajectory validation sets')
            records = current
            config = yaml.safe_load((run/'config.yaml').read_text())
            train = read(run/'assets/train.json')
            key = lambda r: (r['root'], r['episode_index'])
            if len({key(r) for r in records}) != 50 or {key(r) for r in records} & {key(r) for r in train}:
                raise ValueError('Duplicate trajectory or validation/train overlap')
            required = [run/'checkpoints/weights/step_030000.pt', run/'assets/dataset_stats.json',
                        run/'assets/preparation_summary.json', run/'code/src/gae_wam/runtime.py']
            if not all(p.is_file() for p in required) or not (run/'assets/qwen512').is_dir():
                raise ValueError(f'Missing run resources: {run}')
            name = f'{profile}_{method}'
            jobs[name] = dict(profile=profile, method=method, run=str(run),
                              checkpoint=str(required[0]), training_seed=config['seed'],
                              checkpoint_step=30000, frames=sum(r['frames'] for r in records))
        for record in records:
            parquet, videos = source_paths(record)
            if not all(p.is_file() for p in [parquet, *videos]):
                raise ValueError(f'Missing data: {record}')
        profiles[profile] = records
    output.mkdir(parents=True, exist_ok=False)
    output.chmod(0o1777)
    manifest = dict(created_utc=now(), jobs=jobs, profiles=profiles, protocol=PROTOCOL,
        sampling='All recorded frames, stride=1, exclude padded target slots only',
        evaluation_seed=EVALUATION_SEED,
        seed_rule='evaluation_seed + cumulative frame index within this profile; identical for both methods',
        pilot='First validation trajectory, frame 0, midpoint, and max(0,N-16); no outcome selection',
        task_count=4, validation_trajectories=200, total_observations=sum(j['frames'] for j in jobs.values())//2,
        total_policy_queries=sum(j['frames'] for j in jobs.values()),
        deployment=dict(action_horizon=16, action_dim=34, num_inference_steps=10, fps=30,
            precision='bf16', image_size=[288, 320], qwen_context=512,
            cameras=['cam_high', 'cam_left_wrist', 'cam_right_wrist'],
            masks=False, teachers=False, future_video=False, sdk=False),
        limitations=['Existing validation data, not a newly held-out test set.',
            'SO3 state/command frame convention inherited from training; live measured/desired state source still needs onsite confirmation.',
            'File/frame alignment follows recorded dataset, not hardware timestamp synchronization certification.',
            'No closed-loop success, collision check, independent training-seed variance or safety certification.'])
    write(output/'manifest.json', manifest, True)
    print(json.dumps({k:manifest[k] for k in ('total_observations', 'total_policy_queries')}, indent=2))


def load_episode(record):
    import pyarrow.parquet as pq
    parquet, videos = source_paths(record)
    table = pq.read_table(parquet, columns=['cartesian_so3_dict.cartesian_pose_state',
                                           'cartesian_so3_dict.cartesian_pose_command'])
    state, command = (np.asarray(table.column(i).to_pylist(), dtype=np.float64) for i in range(2))
    if len(state) != record['frames'] or command.shape != state.shape:
        raise ValueError('Dataset frame count mismatch')
    validate_commands(state)
    validate_commands(command)
    return state, command, videos


def stream_observations(videos, frames):
    """Sequential CPU decoding; no global video expansion or seek approximation."""
    import cv2
    cv2.setNumThreads(1)
    readers = [cv2.VideoCapture(str(p)) for p in videos]
    try:
        for p, reader in zip(videos, readers):
            if not reader.isOpened() or abs(reader.get(cv2.CAP_PROP_FPS)-30.) > .01:
                raise ValueError(f'Unreadable/non-30Hz video: {p}')
        selected = set(frames)
        for frame in range(max(frames)+1):
            images = []
            for reader, p in zip(readers, videos):
                ok, bgr = reader.read()
                if not ok:
                    raise ValueError(f'Missing video frame {frame}: {p}')
                if frame in selected:
                    images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if frame in selected:
                yield frame, dict(zip(('cam_high', 'cam_left_wrist', 'cam_right_wrist'), images))
    finally:
        for reader in readers:
            reader.release()


def plot_episode(path, record, state, command, frames, prediction):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 2, figsize=(13, 9), sharex=True)
    t = np.asarray(frames)/30.
    for col, (p, g) in enumerate(((9, 18), (19, 28))):
        for row in range(4):
            dim = p+row if row < 3 else g
            scale = 100 if row < 3 else 1
            ax = axes[row, col]
            ax.plot(t, command[frames, dim]*scale, label='Demonstrated command', color='black')
            ax.plot(t, prediction[:, 0, dim]*scale, label='Predicted first command', alpha=.8)
            ax.plot(t, state[frames, dim]*scale, label='Recorded state / hold baseline', alpha=.45)
            ax.set_ylabel(('X cm', 'Y cm', 'Z cm', 'Gripper 0..100')[row]);ax.grid(alpha=.2)
        axes[0, col].set_title(('Left', 'Right')[col]+' arm')
        axes[-1, col].set_xlabel('Recorded dataset time (s)')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f'{record["profile"]}: root{record["root_index"]} episode{record["episode_index"]}\n'
                 'Fresh recorded observation at each frame; NOT an executed robot trajectory')
    fig.tight_layout();fig.savefig(path, dpi=140);plt.close(fig)


def worker(output, phase, job):
    manifest = read(output/'manifest.json');spec = manifest['jobs'][job]
    run = Path(spec['run'])

    import yaml
    config = yaml.safe_load((run/'config.yaml').read_text())
    flux = Path(config['model']['flux2_src_path'])
    sys.path[:0] = [str(run/'code/src'), str(flux/'src'), str(flux)]
    import torch
    from scripts.deployment.astribot_imagewam_policy import read_run, load_policy
    if torch.cuda.device_count() != 1:
        raise ValueError('Each worker requires one assigned visible GPU')
    directory = output/phase/job
    directory.mkdir(exist_ok=False)
    started = time.perf_counter()
    status = dict(job=job, phase=phase, started_utc=now(), state='loading', frames_done=0,
                  expected_frames=spec['frames'] if phase == 'full' else 3, robot_connected=False)
    write(directory/'progress.json', status)
    policy = load_policy(read_run(run, spec['profile']), device='cuda:0')
    torch.cuda.synchronize();load_seconds = time.perf_counter()-started
    import gae_wam
    if not str(Path(gae_wam.__file__).resolve()).startswith(str(run/'code/src')+'/'):
        raise ValueError('Policy did not import the selected frozen training source')
    identity = dict(**spec, evaluation_seed=EVALUATION_SEED, protocol=manifest['protocol'],
                    frozen_module=gae_wam.__file__, torch_version=torch.__version__,
                    gpu=torch.cuda.get_device_name(0), cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'),
                    load_seconds=load_seconds, training_started=False, robot_connected=False)
    write(directory/'identity.json', identity, True)
    records = manifest['profiles'][spec['profile']]
    model_values, hold_values, episode_rows, latencies, invalid_records = [], [], [], [], []
    offset = 0
    for episode_number, record in enumerate(records[:1] if phase == 'pilot' else records):
        state, commands, videos = load_episode(record)
        n = len(state)
        frames = sorted({0, n//2, max(0, n-16)}) if phase == 'pilot' else list(range(n))
        prediction = np.full((len(frames), HORIZON, 34), np.nan, np.float32)
        episode_latency = []
        status.update(state='evaluating', episode_number=episode_number, episode_index=record['episode_index'])
        for j, (frame, images) in enumerate(stream_observations(videos, frames)):

            policy.seed = EVALUATION_SEED + offset + frame
            policy.reset()
            obs = dict(state=state[frame], images=images, prompt=record['task'], obs_timestamp=(frame+1)/30.)
            torch.cuda.synchronize();t0 = time.perf_counter()
            try:
                result = policy.infer(obs)
                prediction[j] = result['actions']
            except ValueError as exc:

                if not any(s in str(exc) for s in ('Invalid model action tensor', 'Invalid decoded actions',
                                                   'Non-finite predicted command', 'degenerate S1 rotation',
                                                   'Collinear S1 rotation')):
                    raise
                invalid_records.append(dict(episode_number=episode_number, frame=frame, error=str(exc)))
            torch.cuda.synchronize();elapsed = time.perf_counter()-t0
            episode_latency.append(elapsed);latencies.append(elapsed)
            status['frames_done'] += 1
            if j == 0 or status['frames_done'] % 100 == 0:
                status.update(updated_utc=now(), elapsed_seconds=time.perf_counter()-started,
                              mean_inference_seconds=float(np.mean(latencies)), invalid_predictions=len(invalid_records))
                write(directory/'progress.json', status)
                print(f'[{job}] {status["frames_done"]}/{status["expected_frames"]} '
                      f'frame={frame} mean_infer={np.mean(latencies):.3f}s', flush=True)
        prediction_errors = errors(prediction, state, commands, frames)
        hold = np.broadcast_to(state[frames, None, :], prediction.shape)
        baseline_errors = errors(hold, state, commands, frames)
        model_values.append(prediction_errors);hold_values.append(baseline_errors)
        stem = f'root{record["root_index"]:03d}_episode{record["episode_index"]:06d}'
        filename = directory/(stem+'.npz')
        with filename.open('xb') as f:
            np.savez_compressed(f, frame_indices=np.asarray(frames), absolute_prediction=prediction,
                recorded_state=state, demonstrated_command=commands,
                prediction_seed=EVALUATION_SEED+offset+np.asarray(frames),
                latency_seconds=np.asarray(episode_latency), **prediction_errors)
        write(directory/(stem+'.json'), dict(source=record, parquet=str(source_paths(record)[0]),
              videos=[str(p) for p in videos], arrays=str(filename), frame_selection=frames,
              prediction_type='action-only full denoising from noise; no future GT inputs'), True)
        for label, values in ((spec['method'], prediction_errors), ('hold_current_state', baseline_errors)):
            for row in summarize(values):
                episode_rows.append(dict(profile=spec['profile'], method=label,
                    root_index=record['root_index'], episode_index=record['episode_index'], **row))
        if episode_number < 3:
            plot_episode(directory/(stem+'.png'), record, state, commands, frames, prediction)
        offset += n
        status.update(episodes_done=episode_number+1, updated_utc=now())
        write(directory/'progress.json', status)
    aggregate = []
    for label, values in ((spec['method'], model_values), ('hold_current_state', hold_values)):
        aggregate.extend(dict(profile=spec['profile'], method=label, **row) for row in summarize(combine(values)))
    csv_write(directory/'per_episode_metrics.csv', episode_rows)
    csv_write(directory/'metrics.csv', aggregate)
    report = dict(job=job, phase=phase, complete=True, frames=status['frames_done'], episodes=len(model_values),
        invalid_predictions=len(invalid_records), invalid_records=invalid_records, metrics=aggregate,
        load_seconds=load_seconds, wall_seconds=time.perf_counter()-started,
        inference_seconds_mean=float(np.mean(latencies)), inference_seconds_p95=float(np.percentile(latencies, 95)),
        peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
        robot_connected=False, rollout_started=False, training_started=False)
    write(directory/'summary.json', report, True)
    status.update(state='complete', updated_utc=now(), **{k:report[k] for k in ('wall_seconds','invalid_predictions')})
    write(directory/'progress.json', status)
    print(f'[{job}] COMPLETE frames={report["frames"]} wall={report["wall_seconds"]:.1f}s', flush=True)


def collect(output, phase):
    manifest = read(output/'manifest.json')
    reports = {job:read(output/phase/job/'summary.json') for job in manifest['jobs']}
    for job, report in reports.items():
        if not report['complete'] or report['frames'] != (manifest['jobs'][job]['frames'] if phase == 'full' else 3):
            raise ValueError('Incomplete frame coverage')
        if phase == 'pilot' and report['invalid_predictions']:
            raise ValueError('Invalid pilot predictions; do not expand automatically')

    for profile in PROFILES:
        left = output/phase/f'{profile}_imagewam';right = output/phase/f'{profile}_geoeffect'
        la, ra = sorted(left.glob('*.npz')), sorted(right.glob('*.npz'))
        if [p.name for p in la] != [p.name for p in ra]:raise ValueError('Episode identity mismatch')
        for a, b in zip(la, ra):
            with np.load(a) as x, np.load(b) as y:
                for key in ('frame_indices','prediction_seed','recorded_state','demonstrated_command','valid','moving'):
                    if not np.array_equal(x[key], y[key]):raise ValueError(f'Unmatched {key}: {a.name}')

    rows = [r for job,v in reports.items() for r in v['metrics']
            if r['method']!='hold_current_state' or manifest['jobs'][job]['method']=='imagewam']
    comparison = []
    for profile in PROFILES:
        for subset in ('all','moving','low_motion'):
            for horizon in (1,4,8,16,'all16'):
                matches = []
                for method in METHODS:
                    matches.append(next(r for r in reports[f'{profile}_{method}']['metrics']
                        if r['method']==method and r['subset']==subset and r['horizon']==horizon and r['arm']=='both'))
                a,b=matches
                hold=next(r for r in reports[f'{profile}_imagewam']['metrics']
                    if r['method']=='hold_current_state' and r['subset']==subset and r['horizon']==horizon and r['arm']=='both')
                if a['N']!=b['N']:raise ValueError('Metric denominators differ')
                row=dict(profile=profile,subset=subset,horizon=horizon,N=a['N'])
                for metric in ('position_1cm_pct','position_2cm_pct','position_5cm_pct',
                               'rotation_10deg_pct','gripper_10_pct','joint_pct'):
                    row['imagewam_'+metric]=a[metric];row['effectwam_'+metric]=b[metric]
                    row['hold_'+metric]=hold[metric]
                    row['delta_'+metric]=b[metric]-a[metric] if a[metric] is not None else None
                comparison.append(row)
    csv_write(output/phase/'comparison.csv',comparison)
    csv_write(output/phase/'all_metrics.csv',rows)
    result=dict(complete=True,phase=phase,matched_frame_seed_and_gt=True, jobs={k:{
        n:v[n] for n in ('frames','episodes','invalid_predictions','wall_seconds','load_seconds',
                        'inference_seconds_mean','inference_seconds_p95','peak_gpu_allocated_gib')} for k,v in reports.items()},
        protocol=manifest['protocol'], comparison=comparison, training_started=False,robot_connected=False)
    write(output/phase/'validation_report.json',result,True)
    import html
    page=['<html><meta charset="utf-8"><title>Astribot offline action agreement</title>',
          '<h1>Astribot open-loop action agreement</h1><p>Recorded observations; no robot execution. '
          'Threshold accuracy is not task success. Full definitions: manifest.json.</p>',
          '<p><a href="comparison.csv">Method comparison CSV</a> | <a href="all_metrics.csv">All metrics and hold baselines</a></p>']
    page.append('<h2>First-action, both-arm joint accuracy (2 cm / 10 deg / gripper 10)</h2>'
                '<table border="1" cellpadding="6"><tr><th>Task</th><th>Subset</th><th>N</th>'
                '<th>ImageWAM %</th><th>EffectWAM %</th><th>Hold %</th></tr>')
    for row in comparison:
        if row['horizon']!=1:continue
        values=[row['profile'],row['subset'],row['N'],row['imagewam_joint_pct'],
                row['effectwam_joint_pct'],row['hold_joint_pct']]
        page.append('<tr>'+''.join('<td>'+html.escape(f'{x:.2f}' if isinstance(x,float) else str(x))+'</td>' for x in values)+'</tr>')
    page.append('</table>')
    for job in manifest['jobs']:
        page.append('<h2>'+html.escape(job)+'</h2>')
        for p in sorted((output/phase/job).glob('*.png')):
            rel=p.relative_to(output/phase)
            page.append(f'<a href="{rel}"><img src="{rel}" width="900"></a>')
    (output/phase/'index.html').write_text('\n'.join(page)+'</html>')
    print(json.dumps({k:v['frames'] for k,v in reports.items()},indent=2))


def launch(output,phase):
    manifest=read(output/'manifest.json')
    if phase=='full':
        pilot=read(output/'pilot/validation_report.json')
        if not pilot['complete'] or not pilot['matched_frame_seed_and_gt']:
            raise ValueError('Pilot acceptance missing')
    ids=os.environ.get('CUDA_VISIBLE_DEVICES','0,1,2,3,4,5,6,7').split(',')
    if len(ids)!=8 or len(set(ids))!=8:raise ValueError('Assign exactly eight distinct GPUs')
    directory=output/phase;directory.mkdir(exist_ok=False)
    processes=[]
    try:
        for gpu,job in zip(ids,manifest['jobs']):
            env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=gpu
            env['PYTHONPATH']=str(REPO)
            log=(directory/(job+'.log')).open('x')
            command=[sys.executable,str(Path(__file__).resolve()),'worker','--output',str(output),'--phase',phase,'--job',job]
            proc=subprocess.Popen(command,env=env,cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
            processes.append((job,proc,log))
        failed=[]
        for job,proc,log in processes:
            code=proc.wait();log.close()
            if code:failed.append(dict(job=job,exit_code=code,log=str(directory/(job+'.log'))))
        if failed:
            write(directory/'failures.json',failed,True)
            raise RuntimeError(f'Worker failures; no automatic retry: {failed}')
    finally:

        for job,proc,log in processes:
            if proc.poll() is None:proc.terminate()
            if not log.closed:log.close()
    collect(output,phase)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('prepare','launch','worker','collect'))
    p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--phase',choices=('pilot','full'),default='pilot')
    p.add_argument('--job')
    a=p.parse_args()
    if a.mode=='prepare':prepare(a.output)
    elif a.mode=='launch':launch(a.output,a.phase)
    elif a.mode=='collect':collect(a.output,a.phase)
    else:worker(a.output,a.phase,a.job)


if __name__=='__main__':main()
