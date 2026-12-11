"""CPU-only before/after analysis of saved predictions; no policy or SDK loading."""
import argparse
import csv
from datetime import datetime, timezone
import html
import importlib.util
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from scripts.analysis.astribot_open_loop_metrics_20260918 import (
    PROTOCOL, combine, errors, rotations, summarize,
)
from scripts.deployment.astribot_imagewam_policy import clamp_gripper_commands

REPO = Path(__file__).resolve().parents[2]
PROFILES = ('basketball', 'fold_towel', 'penholder', 'pack_gift')
METHODS = ('imagewam', 'geoeffect')


def read(path):
    return json.loads(path.read_text())


def write_json(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)


def write_csv(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def static_contract_pass(prediction):
    """Vectorized finite/rotation/range part of the robot contract, all 16 slots."""
    good = np.isfinite(prediction).all(-1)
    for p in (0, 9, 19):
        good &= rotations(prediction[..., p+3:p+9])[1]
    good &= ((prediction[..., [18, 28]] >= 0) &
             (prediction[..., [18, 28]] <= 100)).all(-1)
    return good.all(-1)


def selected(rows, horizon='all16'):
    return next(r for r in rows if (r['subset'], r['horizon'], r['arm']) == ('all', horizon, 'both'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Completed full/ directory')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-episodes', type=int, help='Smoke only: first N trajectories per task/method')
    args = parser.parse_args()
    if args.max_episodes is not None and args.max_episodes < 1:
        parser.error('--max-episodes must be positive')
    source, output = args.source.resolve(), args.output.resolve()
    historical = read(source/'validation_report.json')
    if not historical['complete'] or not historical['matched_frame_seed_and_gt']:
        raise ValueError('Require a complete, paired source evaluation')
    output.mkdir(parents=True, exist_ok=False)
    contract_path = REPO.parent/'astribot_eval/script/imagewam_contract.py'
    spec = importlib.util.spec_from_file_location('offline_robot_contract', contract_path)
    contract = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(contract)
    rows, summaries, episode_rows, manifest = [], [], [], []
    scalar_checks = historical_rows_checked = 0
    for profile in PROFILES:
        left, right = (source/f'{profile}_{m}' for m in METHODS)
        files = sorted(left.glob('*.npz'))
        if [p.name for p in files] != [p.name for p in sorted(right.glob('*.npz'))]:
            raise ValueError('Unmatched trajectory files')
        for method in METHODS:
            job = source/f'{profile}_{method}'
            identity = read(job/'identity.json')
            before_values, after_values = [], []
            chunks = raw_rejected = clipped_rejected = sample_count = 0
            for f in files[:args.max_episodes]:
                path = job/f.name
                with np.load(path, allow_pickle=False) as z, np.load(right/f.name, allow_pickle=False) as pair:

                    if method == 'imagewam':
                        for key in ('frame_indices', 'prediction_seed', 'recorded_state', 'demonstrated_command'):
                            np.testing.assert_array_equal(z[key], pair[key])
                    raw = z['absolute_prediction']
                    frames, state, gt = z['frame_indices'], z['recorded_state'], z['demonstrated_command']
                    if np.any(gt[:, [18, 28]] < 0) or np.any(gt[:, [18, 28]] > 100):
                        raise ValueError('GT outside command bounds; investigate before interpreting clamp')
                    clipped = clamp_gripper_commands(raw)
                    unchanged = [i for i in range(34) if i not in (18, 28)]
                    np.testing.assert_array_equal(clipped[..., unchanged], raw[..., unchanged])
                    before, after = errors(raw, state, gt, frames), errors(clipped, state, gt, frames)
                    for key in before:
                        np.testing.assert_allclose(before[key], z[key], rtol=1e-10, atol=1e-10, equal_nan=True)
                    for key in ('position_cm', 'rotation_deg', 'valid', 'prediction_valid', 'moving'):
                        np.testing.assert_array_equal(before[key], after[key])
                    assert np.all(after['gripper_units'][after['valid']] <=
                                  before['gripper_units'][before['valid']] + 1e-10)
                    raw_ok, clipped_ok = static_contract_pass(raw), static_contract_pass(clipped)
                    chunks += len(raw)
                    raw_rejected += int((~raw_ok).sum())
                    clipped_rejected += int((~clipped_ok).sum())
                    excursion = np.abs(clipped[..., [18, 28]]-raw[..., [18, 28]]).max(axis=(1, 2))
                    indices = sorted({0, len(raw)-1, int(np.argmax(excursion))})
                    for i in indices:
                        for prediction, expected in ((raw, raw_ok[i]), (clipped, clipped_ok[i])):

                            try:
                                contract.validate_response(dict(actions=prediction[i], obs_timestamp=100.), now=100.)
                                actual = True
                            except ValueError:
                                actual = False
                            assert actual == expected, (path, i, 'vector/scalar contract mismatch')
                            scalar_checks += 1
                            sample_count += 1
                    before_values.append(before); after_values.append(after)
                    episode_rows.append(dict(profile=profile, method=method, source_npz=str(path),
                        frames=len(raw), valid_slots=int(after['valid'].sum()),
                        raw_rejected_chunks=int((~raw_ok).sum()), clipped_rejected_chunks=int((~clipped_ok).sum()),
                        max_gripper_adjustment=float(excursion.max())))
                    manifest.append(dict(source_npz=str(path), metadata=str(path.with_suffix('.json')),
                        identity=str(job/'identity.json'), profile=profile, method=method,
                        checkpoint=identity['checkpoint'], training_seed=identity['training_seed'],
                        evaluation_seed=identity['evaluation_seed'], frames=len(raw),
                        transformation='Only absolute indices 18,28 clipped to [0,100]; raw files unchanged',
                        scalar_contract_test_frames=frames[indices].tolist()))
            before_rows, after_rows = summarize(combine(before_values)), summarize(combine(after_values))
            if args.max_episodes is None:
                legacy = {(r['subset'], r['horizon'], r['arm']): r for r in read(job/'summary.json')['metrics']
                          if r['method'] == method}
                for row in before_rows:
                    old = legacy[(row['subset'], row['horizon'], row['arm'])]
                    for key, value in row.items():
                        if isinstance(value, (float, int)):
                            np.testing.assert_allclose(value, old[key], rtol=1e-10, atol=1e-9)
                        else:
                            assert value == old[key], (key, value, old[key])
                    historical_rows_checked += 1
            for stage, values in (('raw', before_rows), ('clamped', after_rows)):
                rows.extend(dict(profile=profile, method=method, postprocessing=stage, **r) for r in values)
            b, a = selected(before_rows), selected(after_rows)
            b1, a1 = selected(before_rows, 1), selected(after_rows, 1)
            row = dict(profile=profile, method=method, trajectories=len(before_values), queries=chunks,
                valid_slots=a['N'], raw_rejected_chunks=raw_rejected, clamped_rejected_chunks=clipped_rejected,
                raw_rejected_chunk_pct=100*raw_rejected/chunks, clamped_rejected_chunk_pct=100*clipped_rejected/chunks,
                raw_out_of_range_slots=b['gripper_out_of_range'], clamped_out_of_range_slots=a['gripper_out_of_range'],
                raw_gripper_mae=b['gripper_units_mean'], clamped_gripper_mae=a['gripper_units_mean'],
                raw_gripper_p95=b['gripper_units_p95'], clamped_gripper_p95=a['gripper_units_p95'],
                raw_gripper_10_pct=b['gripper_10_pct'], clamped_gripper_10_pct=a['gripper_10_pct'],
                raw_joint_pct=b['joint_pct'], clamped_joint_pct=a['joint_pct'], joint_delta_pp=a['joint_pct']-b['joint_pct'],
                raw_first_joint_pct=b1['joint_pct'], clamped_first_joint_pct=a1['joint_pct'],
                scalar_contract_checks=sample_count)
            summaries.append(row)
            print(json.dumps(row), flush=True)
    write_csv(output/'before_after_summary.csv', summaries)
    write_csv(output/'all_metrics.csv', rows)
    write_csv(output/'per_episode_checks.csv', episode_rows)
    write_json(output/'source_manifest.json', manifest)
    validation = dict(created_utc=datetime.now(timezone.utc).isoformat(), source=str(source),
        complete=True, scope='full' if args.max_episodes is None else 'smoke',
        total_queries=sum(r['queries'] for r in summaries), raw_metric_rows_reproduced=historical_rows_checked,
        scalar_contract_checks=scalar_checks, all_chunks_checked_vectorized=True,
        non_gripper_actions_unchanged=True, input_state_and_gt_unchanged=True,
        paired_frame_seed_gt_checked=True, protocol=PROTOCOL,
        clamped_rejected_chunks=sum(r['clamped_rejected_chunks'] for r in summaries),
        original_files_modified=False, new_model_inference=False, gpu_used=False,
        robot_connected=False, training_started=False,
        limitations=['Same stored model predictions; deterministic CPU postprocessing, not new inference.',
            'Existing validation trajectories, not closed-loop task success or robot safety certification.',
            'Vectorized static contract on all chunks; scalar conversion on first/last/max-adjustment chunks per trajectory.',
            'Synthetic timestamp for CPU contract checks; no live transport, latency or RTG/SDK execution test.'],
        command=shlex.join([sys.executable, '-m', 'scripts.analysis.recheck_astribot_gripper_clamp_20260918', *sys.argv[1:]]))
    write_json(output/'validation_report.json', validation)
    report = ['# 真机开环输出：夹爪限幅复测', '',
        '对已有预测的绝对夹爪值统一限幅到 [0,100]，不是重新运行模型或机器人。原始结果未覆盖。', '',
        '准确率：两个手臂同时满足位置误差 ≤2cm、旋转误差 ≤10°，两个夹爪误差 ≤10；汇总所有有效预测步。', '',
        '|任务|方法|夹爪 MAE 原始→限幅|开环准确率 原始→限幅|动作段拒绝率 原始→限幅|',
        '|---|---|---|---|---|']
    for r in summaries:
        report.append(f"|{r['profile']}|{r['method']}|{r['raw_gripper_mae']:.4f} → {r['clamped_gripper_mae']:.4f}|"
            f"{r['raw_joint_pct']:.4f}% → {r['clamped_joint_pct']:.4f}%|"
            f"{r['raw_rejected_chunk_pct']:.2f}% → {r['clamped_rejected_chunk_pct']:.2f}%|")
    report += ['', '接口检查通过不代表物理执行安全或任务成功。限幅只修正边界，不改变手臂轨迹或重新拟合模型。', '',
        f'完整预测查询数：{validation["total_queries"]}；逐标量接口检查次数：{scalar_checks}。',
        f'历史指标回归：{historical_rows_checked} 行；四任务两方法配对身份、其他动作维度和输入 GT 均保持不变。', '',
        '复现（需指定不存在的新输出目录）：', '```bash', validation['command'], '```', '',
        '明细：before_after_summary.csv、all_metrics.csv、per_episode_checks.csv、source_manifest.json、validation_report.json。']
    with (output/'README.md').open('x') as f:
        f.write('\n'.join(report)+'\n')
    with (output/'index.html').open('x') as f:
        f.write('<meta charset="utf-8"><title>Astribot gripper clamp recheck</title>'
            '<p><a href="before_after_summary.csv">Summary CSV</a> | <a href="all_metrics.csv">All metrics</a> | '
            '<a href="validation_report.json">Validation</a></p><pre>'+html.escape('\n'.join(report))+'</pre>')


if __name__ == '__main__':
    main()
