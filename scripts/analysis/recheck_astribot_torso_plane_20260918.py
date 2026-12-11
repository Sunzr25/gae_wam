"""CPU recheck of lateral-only torso projection on existing paired predictions."""
import argparse
from datetime import datetime, timezone
import html
import importlib.util
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from scripts.analysis.astribot_open_loop_metrics_20260918 import errors, combine, summarize
from scripts.analysis.recheck_astribot_gripper_clamp_20260918 import (
    PROFILES, METHODS, REPO, read, write_json, write_csv, static_contract_pass, selected,
)
from scripts.deployment.astribot_imagewam_policy import (
    clamp_gripper_commands, project_torso_lateral, TORSO_PLANE_NORMAL, TORSO_PLANE_OFFSET,
)


def plane_error(x):
    return np.abs(x[..., :3] @ TORSO_PLANE_NORMAL - TORSO_PLANE_OFFSET)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True, help='Original completed full/ directory')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-episodes', type=int, help='Smoke: first N paired trajectories per task')
    args = p.parse_args()
    if args.max_episodes is not None and args.max_episodes < 1:
        p.error('--max-episodes must be positive')
    source, output = args.source.resolve(), args.output.resolve()
    old = read(source/'validation_report.json')
    if not old['complete'] or not old['matched_frame_seed_and_gt']:
        raise ValueError('Require complete paired source results')
    output.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location('offline_contract', REPO.parent/'astribot_eval/script/imagewam_contract.py')
    contract = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(contract)
    summaries, episodes, metrics, sources = [], [], [], []
    scalar_checks = 0
    for profile in PROFILES:
        left, right = (source/f'{profile}_{method}' for method in METHODS)
        files = sorted(left.glob('*.npz'))
        if len(files) != old['jobs'][f'{profile}_imagewam']['episodes']:
            raise ValueError('Source episode coverage mismatch')
        if [f.name for f in files] != [f.name for f in sorted(right.glob('*.npz'))]:
            raise ValueError('Unpaired trajectory identities')
        for method in METHODS:
            job = source/f'{profile}_{method}'
            identity = read(job/'identity.json')
            before_residual, after_residual, adjustments, gt_residual, torso_before, torso_after = [], [], [], [], [], []
            values, queries, all_slots, invalid_chunks = [], 0, 0, 0
            residual_all_max = projected_gt_change = 0.
            for f in files[:args.max_episodes]:
                path = job/f.name
                with np.load(path, allow_pickle=False) as z:
                    state, gt, frames, valid = (z[k] for k in ('recorded_state', 'demonstrated_command', 'frame_indices', 'valid'))
                    if method == 'imagewam':
                        with np.load(right/f.name, allow_pickle=False) as other:
                            for key in ('recorded_state', 'demonstrated_command', 'frame_indices', 'prediction_seed', 'valid'):
                                np.testing.assert_array_equal(z[key], other[key])
                    before = clamp_gripper_commands(z['absolute_prediction'])
                    after = project_torso_lateral(before)
                    unchanged = [i for i in range(34) if i != 1]
                    np.testing.assert_array_equal(after[..., unchanged], before[..., unchanged])
                    np.testing.assert_array_equal(project_torso_lateral(after), after)
                    gterr = plane_error(gt)

                    if float(gterr.max()) > 1e-8:
                        raise ValueError(f'SDK plane does not match recorded GT: {path}')
                    gt_change = float(np.max(np.abs(project_torso_lateral(gt)-gt)))
                    projected_gt_change = max(projected_gt_change, gt_change)
                    b, a = plane_error(before), plane_error(after)
                    if float(a.max()) > 1e-15:
                        raise ValueError('Projection residual exceeds numerical tolerance')
                    residual_all_max = max(residual_all_max, float(a.max()))
                    before_residual.append(b[valid]); after_residual.append(a[valid]); gt_residual.append(gterr)
                    adjustments.append(np.abs(after[..., 1]-before[..., 1])[valid])
                    target_indices = np.minimum(frames[:, None]+np.arange(16), len(gt)-1)
                    target = gt[target_indices, :3]
                    torso_before.append(np.linalg.norm(before[..., :3]-target, axis=-1)[valid])
                    torso_after.append(np.linalg.norm(after[..., :3]-target, axis=-1)[valid])
                    vb, va = errors(before, state, gt, frames), errors(after, state, gt, frames)
                    for key in vb:
                        np.testing.assert_array_equal(vb[key], va[key])
                    values.append(va)
                    static_ok = static_contract_pass(after)
                    invalid_chunks += int((~static_ok).sum())
                    candidates = sorted({0, len(after)-1, int(np.argmax(b.max(axis=1)))})
                    for i in candidates:
                        contract.validate_response(dict(actions=after[i], obs_timestamp=100.), now=100.)
                        scalar_checks += 1
                    queries += len(after); all_slots += len(after)*16
                    episodes.append(dict(profile=profile, method=method, source_npz=str(path), queries=len(after),
                        valid_slots=int(valid.sum()), before_plane_max_cm=float(b[valid].max()*100),
                        after_plane_max_m=float(a.max()), projected_gt_change_max_m=gt_change,
                        before_torso_xyz_mae_cm=float(torso_before[-1].mean()*100),
                        after_torso_xyz_mae_cm=float(torso_after[-1].mean()*100)))
                    sources.append(dict(profile=profile, method=method, source_npz=str(path),
                        metadata=str(path.with_suffix('.json')), identity=str(job/'identity.json'),
                        checkpoint=identity['checkpoint'], training_seed=identity['training_seed'],
                        evaluation_seed=identity['evaluation_seed'], scalar_test_frames=frames[candidates].tolist()))
            if args.max_episodes is None and queries != old['jobs'][f'{profile}_{method}']['frames']:
                raise ValueError('Source frame coverage mismatch')
            b, a, change = (np.concatenate(v) for v in (before_residual, after_residual, adjustments))
            rows = summarize(combine(values))
            metrics.extend(dict(profile=profile, method=method, **row) for row in rows)
            row = dict(profile=profile, method=method, episodes=len(values), queries=queries,
                all_slots_including_padded_tail=all_slots, valid_slots=len(b),
                before_plane_mean_cm=float(b.mean()*100), before_plane_p95_cm=float(np.percentile(b, 95)*100),
                before_plane_max_cm=float(b.max()*100), before_plane_over_1cm_pct=float(100*np.mean(b>.01)),
                after_plane_max_m=residual_all_max, after_plane_over_1mm_slots=int((a>.001).sum()),
                adjustment_y_mean_cm=float(change.mean()*100), adjustment_y_max_cm=float(change.max()*100),
                torso_xyz_error_before_mean_cm=float(np.concatenate(torso_before).mean()*100),
                torso_xyz_error_after_mean_cm=float(np.concatenate(torso_after).mean()*100),
                GT_plane_residual_max_m=float(np.concatenate(gt_residual).max()),
                GT_projection_change_max_m=projected_gt_change,
                arm_gripper_joint_pct_before_and_after=selected(rows)['joint_pct'],
                other_33_action_dimensions_exactly_unchanged=True,
                position_rotation_gripper_metrics_exactly_unchanged=True, rejected_chunks=invalid_chunks)
            summaries.append(row)
            print(json.dumps(row), flush=True)
    write_csv(output/'summary.csv', summaries)
    write_csv(output/'per_episode.csv', episodes)
    write_csv(output/'all_metrics.csv', metrics)
    write_json(output/'source_manifest.json', sources)
    command = shlex.join([sys.executable, '-m', 'scripts.analysis.recheck_astribot_torso_plane_20260918', *sys.argv[1:]])
    validation = dict(complete=True, scope='full' if args.max_episodes is None else 'smoke',
        created_utc=datetime.now(timezone.utc).isoformat(), source=str(source),
        plane=dict(normal=TORSO_PLANE_NORMAL.tolist(), offset=TORSO_PLANE_OFFSET, frame='chassis',
            sdk_model=str(REPO.parent/'sdk_audit_20260906_OEy4w5/astribot_sdk/astribot_config/robot_config/astribot_s1/model/astribot_torso.urdf'),
            formula='y = (offset - nx*x - nz*z)/ny', modified_dimension_zero_based=1,
            fitted_to_GT=False),
        total_queries=sum(r['queries'] for r in summaries), valid_slots=sum(r['valid_slots'] for r in summaries),
        total_slots_including_tail=sum(r['all_slots_including_padded_tail'] for r in summaries),
        after_plane_residual_max_m=max(r['after_plane_max_m'] for r in summaries),
        paired_frame_seed_GT=True, other_33_dimensions_exactly_unchanged=True,
        input_observations_unchanged=True, metrics_exactly_unchanged=True,
        rejected_chunks=sum(r['rejected_chunks'] for r in summaries), scalar_contract_checks=scalar_checks,
        new_model_inference=False, gpu_used=False, robot_connected=False, training_started=False,
        historical_files_modified=False, reproduction_cwd=str(REPO), command=command,
        limitations=['Only torso lateral position is constrained; torso orientation residual is not modified.',
            'Not a full IK, joint-limit, collision, RTG or live WBC validation.',
            'Both methods use the same postprocessing; no rollout success is inferred.',
            'Existing metrics score arms/grippers, not torso; unchanged accuracy is expected, not a new gain.',
            'Applies to audited S1 chassis-frame/tool convention; live robot configuration still needs to match.'])
    write_json(output/'validation_report.json', validation)
    report = ['# 躯干横向分量约束：离线验证', '',
        '部署输出在已有夹爪限幅后，仅修正绝对指令第 1 维（从 0 编号），即躯干 y。',
        '保留预测 x、z、全部旋转、双臂、头部、底盘以及真实状态输入。不锁死躯干、不改权重或归一化。', '',
        '使用 SDK 推导的固定运动平面；没有根据评测结果拟合参数。沿 y 轴投影：',
        '`y = (d - nx*x - nz*z)/ny`', '',
        f'`n = {TORSO_PLANE_NORMAL.tolist()}`，`d = {TORSO_PLANE_OFFSET}`，单位米，坐标系 chassis。', '',
        '|任务|方法|平面偏差平均/最大（cm，修正前）|修正后最大（m）|躯干XYZ平均误差 cm（前→后）|',
        '|---|---|---|---|---|']
    for r in summaries:
        report.append(f"|{r['profile']}|{r['method']}|{r['before_plane_mean_cm']:.4f} / {r['before_plane_max_cm']:.4f}|"
            f"{r['after_plane_max_m']:.2e}|{r['torso_xyz_error_before_mean_cm']:.4f} → {r['torso_xyz_error_after_mean_cm']:.4f}|")
    report += ['', f"预测动作段 {validation['total_queries']}；有效步 {validation['valid_slots']}；静态接口拒绝数 {validation['rejected_chunks']}。",
        '其他 33 维逐元素完全不变，双臂/夹爪全部开环指标完全不变。', '', '## 限制', '']
    report += ['- '+x for x in validation['limitations']]
    report += ['', '## 复现', '', f'运行目录：`{REPO}`，需设置 `CUDA_VISIBLE_DEVICES="" PYTHONPATH=.:src`。',
        '将 --output 改为不存在的新目录：', '```bash', command, '```']
    with (output/'README.md').open('x') as f:
        f.write('\n'.join(report)+'\n')
    with (output/'index.html').open('x') as f:
        f.write('<meta charset="utf-8"><title>Astribot torso plane recheck</title>'
            '<p><a href="summary.csv">Summary CSV</a> | <a href="validation_report.json">Validation</a></p><pre>'
            +html.escape('\n'.join(report))+'</pre>')


if __name__ == '__main__':
    main()
