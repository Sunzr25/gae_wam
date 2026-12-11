"""Read-only rollout inputs; CPU-only seed44 three-way descriptive/log-paired report."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics as stdstats

import yaml

from scripts.analysis.compare_libero_plus_geoeffect_pair import _classification, _validate_inference
from scripts.analysis.compare_target3d_paired_eval import _load_expected_tasks, _load_results, _read_success_vector
from scripts.analysis.geoeffect_grounding_paired_20260907 import (
    AXES, cluster_counts, holm, paired, statistics, task_map, unique, write_csv,
)

ROOT = Path(__file__).resolve().parents[2]
SPECS = {
    'ImageWAM': ('imagewam', 'libero-imagewam-paper-repro-e10-seed42-r1', 8064),
    'DirectAlign': ('directalign', 'libero-geoeffect-direct-paper-matched-e10-lw0p02-seed42-r1', 8133),
    '2D+3D': ('2d3d', 'libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1', 8120),
}
CONTRASTS = [('DirectAlign', 'ImageWAM'), ('2D+3D', 'ImageWAM'), ('2D+3D', 'DirectAlign')]
AXIS_ZH = dict(zip(AXES, ['背景纹理', '相机视角', '语言指令', '光照条件', '物体布局', '机器人初态', '传感器噪声']))


def norm_minmax(value):
    return {k: (v if k.endswith(('_min', '_max')) else norm_minmax(v))
            for k, v in value.items() if k.endswith(('_min', '_max')) or isinstance(v, dict)}


def scopes(rows):
    yield 'overall', 'overall', rows
    for scope, field in [('axis', 'perturbation'), ('suite', 'suite'), ('difficulty', 'difficulty')]:
        for key in sorted({r[field] for r in rows}):
            yield scope, key, [r for r in rows if r[field] == key]


def success_metrics(rows):
    n = len(rows)
    success = sum(r['success'] for r in rows)
    measured = sum(r['latency_measured'] for r in rows)
    return dict(N=n, successes=success, failures=n-success, success_rate_pct=100*success/n,
        original_tasks=len({(r['suite'], r['original_task_id']) for r in rows}),
        mean_rollout_wall_seconds=stdstats.mean(r['duration_seconds'] for r in rows),
        median_rollout_wall_seconds=stdstats.median(r['duration_seconds'] for r in rows),
        latency_measured_replans=measured,
        replan_weighted_mean_ms=(sum(r['latency_mean_ms']*r['latency_measured'] for r in rows)/measured if measured else None))


def load_inputs():
    base = task_map(ROOT/'third_party/LIBERO/libero/libero/benchmark/libero_suite_task_map.py')
    labels = _classification(ROOT/'third_party/LIBERO-plus/libero/libero/benchmark/task_classification.json')
    expected = set(_load_expected_tasks(ROOT/'artifacts/libero_plus/protocol/full10030_v1/tasks.list'))
    assert len(expected) == 10030 and set(labels) == expected
    historic = json.loads((ROOT/'artifacts/reports/geoeffect_grounding_paired_20260907/B_paired_statistics/normalization_and_checkpoint_audit.json').read_text())
    arms, sources, summaries = {}, [], []
    reference_dir = reference_protocol = reference_norm = None
    for method, (tag, run_id, expected_success) in SPECS.items():
        directory = ROOT/'evaluate_results/libero_plus_fourway_eval_seed44_full10030'/run_id/f'libero-plus-fourway-eval-seed44-full10030-r1-{tag}'
        summary = json.loads((directory/'summary.json').read_text())
        manager = yaml.safe_load((directory/'manager_config.yaml').read_text())
        model = yaml.safe_load((directory/'model_overrides.yaml').read_text())
        evaluation = manager['EVALUATION']
        protocol = {k: v for k, v in evaluation.items() if k not in ['output_dir', 'dataset_stats_path', 'checkpoint_fingerprint']}
        protocol.update(evaluation_seed=manager['seed'], eval_num_inference_steps=manager['eval_num_inference_steps'])
        norm = norm_minmax(json.loads(Path(evaluation['dataset_stats_path']).read_text()))
        assert norm and model['qwen_context_len'] == 512 and not model.get('mask_enabled', False)
        if reference_dir is not None:
            _validate_inference(directory, reference_dir)
            assert protocol == reference_protocol, f'Inference protocol mismatch: {method}'
            assert norm == reference_norm, f'Used normalization differs: {method}'
        else:
            reference_dir, reference_protocol, reference_norm = directory, protocol, norm
        raw = _load_results(directory)
        assert set(raw) == expected, f'Missing/unexpected keys: {method}'
        assert not summary.get('failed_tasks')
        ckpt = Path(summary['ckpt']); run = ckpt.parents[2]
        train = yaml.safe_load((run/'config.yaml').read_text())
        assert ckpt.name == 'step_034720.pt' and train['seed'] == 42 and manager['seed'] == 44
        rows, fingerprints = [], set()
        for (suite, config_id), result in sorted(raw.items()):
            label = labels[(suite, config_id)]
            matches = [i for i, name in enumerate(base[suite])
                if label['name'].lower() == name.lower() or label['name'].lower().startswith(name.lower()+'_')]
            assert len(matches) == 1, f'Ambiguous original task: {label}'
            assert result['trial_ids'] == [0] and result['total_episodes'] == 1 and result['evaluation_seed'] == 44
            success = _read_success_vector(result, [0])[0]
            assert len(result['initial_state_fingerprints']) == 1 and result['initial_state_fingerprints'][0]
            for field in ['action_horizon', 'replan_steps', 'action_mode', 'mask_provider', 'save_rollout_video']:
                assert result[field] == evaluation[field], (method, field)
            assert result['checkpoint_fingerprint'] == evaluation['checkpoint_fingerprint']
            stored = summary['task_results'][f'{suite}_{config_id}']
            assert stored['successes'] == int(success) and stored['total_episodes'] == 1
            fingerprints.add(result['checkpoint_fingerprint'])
            latency = result.get('replan_latency', {})
            rows.append(dict(benchmark='LIBERO-Plus', method=method, suite=suite,
                original_task_id=matches[0], original_task_name=base[suite][matches[0]],
                config_id=config_id, config_name=label['name'], perturbation=label['category'],
                difficulty=label['difficulty'], evaluation_seed=44, trial=0,
                initial_state_fingerprint=result['initial_state_fingerprints'][0], instruction=result['task_description'],
                success=int(success), source_result=result['_result_path'], duration_seconds=float(result['duration']),
                latency_measured=int(latency.get('measured', 0)), latency_mean_ms=float(latency.get('mean_ms') or 0)))
        assert sum(r['success'] for r in rows) == expected_success
        assert len(rows) == 10030 and Counter(r['perturbation'] for r in rows) == AXES
        assert len({(r['suite'], r['original_task_id']) for r in rows}) == 40
        assert len(fingerprints) == 1
        assert [str(ckpt), next(iter(fingerprints))] in historic['checkpoint_constant_across_benchmarks_and_eval_seeds'][method]
        arms[method] = unique(rows)
        for scope, group, subset in scopes(rows):
            summaries.append(dict(method=method, scope=scope, group=group, **success_metrics(subset)))
        sources.append(dict(method=method, result_dir=str(directory), summary=str(directory/'summary.json'),
            training_run=str(run), training_seed=42, evaluation_seed=44, checkpoint=str(ckpt), checkpoint_step=34720,
            recorded_checkpoint_fingerprint=next(iter(fingerprints)), same_recorded_checkpoint_as_eval_seeds42_43=True,
            inference_model=model, inference_protocol=protocol, stats_path=evaluation['dataset_stats_path'],
            N=len(rows), successes=expected_success, duplicate_keys=0, missing_keys=0,
            historical_simulator_binary_and_evaluator_snapshot_verified=False))
        print(f'Loaded {method}: {expected_success}/10030; raw identities and marginal counts PASS', flush=True)
    return arms, sources, summaries


def contrast_reports(arms):
    results, contributions, all_pairs = [], [], []
    for method, control in CONTRASTS:
        rows = paired(arms[method], arms[control])
        assert all(a['difficulty'] == arms[control][k]['difficulty'] for k, a in arms[method].items())
        for scope, group, subset in scopes(rows):
            s = statistics(subset)
            assert s['N'] == sum(s[k] for k in ['n11', 'n10', 'n01', 'n00'])
            results.append(dict(method=method, control=control, scope=scope, group=group,
                **s, holm_p=None, holm_family=''))
        for row in rows:
            all_pairs.append(dict(comparison=f'{method} - {control}', **row))
        for suite, task in sorted(cluster_counts(rows)):
            task_rows = [r for r in rows if (r['suite'], r['original_task_id']) == (suite, task)]
            for axis in ['overall'] + sorted({r['perturbation'] for r in task_rows}):
                subset = task_rows if axis == 'overall' else [r for r in task_rows if r['perturbation'] == axis]
                n10 = sum(r['M'] == 1 and r['C'] == 0 for r in subset)
                n01 = sum(r['M'] == 0 and r['C'] == 1 for r in subset)
                contributions.append(dict(method=method, control=control, suite=suite, original_task_id=task,
                    original_task_name=subset[0]['original_task_name'], axis=axis, N=len(subset),
                    M_success=sum(r['M'] for r in subset), C_success=sum(r['C'] for r in subset),
                    net_delta=n10-n01, n10=n10, n01=n01))
        print(f'Computed direct log-paired contrast: {method} - {control}', flush=True)
    for scope, size in [('overall', 3), ('axis', 21)]:
        family = [r for r in results if r['scope'] == scope]
        assert len(family) == size
        for row, p in zip(family, holm([r['mcnemar_exact_p'] for r in family])):
            row.update(holm_p=p, holm_family=f'seed44 {scope}: {size} exploratory tests')
    for method, control in CONTRASTS:
        total = next(r for r in results if r['method'] == method and r['control'] == control and r['scope'] == 'overall')
        for scope in ['axis', 'suite', 'difficulty']:
            parts = [r for r in results if r['method'] == method and r['control'] == control and r['scope'] == scope]
            for key in ['N', 'M_success', 'C_success', 'n11', 'n10', 'n01', 'n00']:
                assert sum(r[key] for r in parts) == total[key], (method, control, scope, key)
    return results, contributions, all_pairs


def render(summaries, contrasts, contributions):
    lookup = {(r['method'], r['scope'], r['group']): r for r in summaries}
    lines = ['# LIBERO-Plus seed44：ImageWAM / DirectAlign / 2D+3D 细致对齐报告', '',
        '范围：仅复用三组已完成的 LIBERO-Plus seed44 原始结果；不含 Standard LIBERO、2D-only 或 FullAlign。',
        '三者 training seed=42、固定最终 step034720；evaluation seed=44，不代表三个独立训练重复。',
        '本轮没有新 rollout、模型训练或 GPU 作业，没有修改运行中的任务和历史结果。', '',
        '## 总体与分项成功率', '',
        '单元格为成功数/总数（成功率）。差值单位为百分点 pp，方向固定。', '']
    for scope, title in [('overall', '总体'), ('axis', '官方七扰动轴'), ('suite', '四个原始 suite'), ('difficulty', '官方难度')]:
        lines += [f'### {title}', '', '| 项目 | N | ImageWAM | DirectAlign | 2D+3D | Direct−Image | 2D+3D−Image | 2D+3D−Direct |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        groups = list(AXES) if scope == 'axis' else sorted({r['group'] for r in summaries if r['scope'] == scope})
        for group in groups:
            row = [lookup[m, scope, group] for m in SPECS]
            rates = [r['success_rate_pct'] for r in row]
            cells = [f"{r['successes']}/{r['N']} ({r['success_rate_pct']:.2f}%)" for r in row]
            name = AXIS_ZH.get(group, group)
            lines.append(f"| {name} | {row[0]['N']} | {' | '.join(cells)} | {rates[1]-rates[0]:+.3f} | {rates[2]-rates[0]:+.3f} | {rates[2]-rates[1]:+.3f} |")
        lines.append('')
    lines += ['## 直接配对统计', '',
        '方向 M−C；n11=双方成功，n10=仅M成功，n01=仅C成功，n00=双方失败。',
        '从原始 success/failure episode 列表逐 rollout 配对，未从边际成功率或各自vs基线的四格表反推。',
        'CI：suite分层、(suite, original_task_id)聚类，40个原始任务、20000次bootstrap、bootstrap_seed=20260907，pooled/micro差值，逐项percentile95% CI。',
        'exact McNemar 为双侧二项检验，只使用不一致对；不自动处理原始任务内相关性。',
        '解释优先看效应量、task-cluster CI，再看补充p；所有分解是post-hoc/exploratory。', '',
        '| M−C | Δ pp | 原始任务95% CI | n11 / n10 / n01 / n00 | exact p | Holm p（总体3项） |',
        '|---|---:|---:|---:|---:|---:|']
    for r in contrasts:
        if r['scope'] == 'overall':
            lines.append(f"| {r['method']}−{r['control']} | {r['delta_pp']:+.3f} | [{r['ci_low_pp']:+.3f}, {r['ci_high_pp']:+.3f}] | {r['n11']} / {r['n10']} / {r['n01']} / {r['n00']} | {r['mcnemar_exact_p']:.6g} | {r['holm_p']:.6g} |")
    lines += ['', '### 七轴的直接配对分解', '',
        '本次三种比较×七轴=21项作为一个探索性Holm family。CI是逐项95%，不是同时置信区间。', '',
        '| M−C | 扰动轴 | Δ pp | 原始任务95% CI | n10 / n01 | exact p | Holm p（21项） |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in contrasts:
        if r['scope'] == 'axis':
            lines.append(f"| {r['method']}−{r['control']} | {AXIS_ZH[r['group']]} | {r['delta_pp']:+.3f} | [{r['ci_low_pp']:+.3f}, {r['ci_high_pp']:+.3f}] | {r['n10']} / {r['n01']} | {r['mcnemar_exact_p']:.6g} | {r['holm_p']:.6g} |")
    lines += ['', '## 原始任务贡献（不删除负向任务）', '']
    for method, control in CONTRASTS:
        rows = sorted([r for r in contributions if r['method'] == method and r['control'] == control and r['axis'] == 'overall'], key=lambda r: r['net_delta'])
        signs = Counter('positive' if r['net_delta'] > 0 else 'negative' if r['net_delta'] < 0 else 'zero' for r in rows)
        lines += [f"### {method}−{control}", '',
            f"40原始任务中，净正向{signs['positive']}、负向{signs['negative']}、持平{signs['zero']}；净成功数差{sum(r['net_delta'] for r in rows):+d}。", '',
            '| 项目 | 原始任务 | N | 净成功数差 | n10 | n01 |', '|---|---|---:|---:|---:|---:|']
        for side, chosen in [('最大正向', list(reversed(rows[-5:]))), ('最大负向', rows[:5])]:
            for r in chosen:
                lines.append(f"| {side} | {r['suite']}/{r['original_task_name']} | {r['N']} | {r['net_delta']:+d} | {r['n10']} | {r['n01']} |")
        lines.append('')
    lines += ['## 日志中的耗时（仅描述，不作为公平速度benchmark）', '',
        '| 方法 | 平均rollout墙钟秒 | 中位rollout墙钟秒 | 已记录重规划次数 | 重规划加权平均ms |',
        '|---|---:|---:|---:|---:|']
    for method in SPECS:
        r = lookup[method, 'overall', 'overall']
        lines.append(f"| {method} | {r['mean_rollout_wall_seconds']:.2f} | {r['median_rollout_wall_seconds']:.2f} | {r['latency_measured_replans']} | {r['replan_weighted_mean_ms']:.2f} |")
    lines += ['',
        '重规划耗时剔除每条rollout前20次warmup，最多测100次；短rollout可能无计时记录，测量集合并非相同。',
        '不同运行日期/节点负载、成功导致提前终止、rollout长短会影响上述耗时；只有聚合均值，没有原始延迟样本，不能合成全局p95，也不能据此声称某方法更快。', '',
        '## 配对与历史协议限制', '',
        '- 三组各10030条；无重复/缺失，指令、初始状态fingerprint、扰动配置一一对应；全部映射至40原始任务。',
        '- model_overrides完全一致；存档manager推理字段一致，Qwen512、action horizon16、replan12、10 denoising steps、等待30步、mask关闭、无action ensemble。',
        '- 实际使用的min/max归一化值一致；三者日志checkpoint fingerprint分别与已有seed42/43对应方法一致（已有sampled fingerprint，不是完整SHA256）。',
        '- 原始日志没有完整保存历史模拟器二进制、每次环境配置和evaluator源码快照；不能无条件认证所有历史termination/timeout/异常重试规则完全相同。',
        '- 因此是日志身份匹配的描述性/条件性配对分析：CI/p以共同历史协议成立为前提；不是无保留的严格协议认证。',
        '- 旧脚本把10030个扰动实例作为bootstrap task，旧CI保留为legacy；本报告使用40原始task聚类，不沿用旧CI。',
        '- evaluation seed44单独分析，不混入42/43主分析，不估计独立training-seed方差；难度unlabelled的121条保留。',
        '- 总体Holm为3项，七轴Holm为21项；suite/难度的raw p与CI放在CSV/JSON，均是探索性，不能挑显著结果当预注册结论。', '',
        '复现：`CUDA_VISIBLE_DEVICES="" PYTHONPATH=. /data/user/mask3dimagewam/.target3d_venv/bin/python scripts/analysis/report_libero_plus_seed44_threeway_20260907.py --output <新的独立目录>`。',
        '详细数据：source_manifest.json、success_metrics.csv、paired_statistics.csv/json、paired_rollouts.csv、per_task_contributions.csv。', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output
    if out.exists(): raise FileExistsError(f'Preserve existing report: {out}')
    arms, sources, summaries = load_inputs()
    results, contributions, all_pairs = contrast_reports(arms)
    out.mkdir(parents=True)
    for name, rows in [('success_metrics', summaries), ('paired_statistics', results),
                       ('paired_rollouts', all_pairs), ('per_task_contributions', contributions)]:
        write_csv(out/f'{name}.csv', rows)
    (out/'paired_statistics.json').write_text(json.dumps(results, indent=2))
    (out/'source_manifest.json').write_text(json.dumps(dict(sources=sources,
        scope='LIBERO-Plus evaluation seed44 only; existing fixed checkpoints',
        bootstrap_samples=20000, bootstrap_seed=20260907, bootstrap_unit='suite-stratified original task (40)',
        selection='Final canonical raw result; reject duplicates/missing, never choose by outcome',
        historical_protocol_fully_verified=False, training_jobs_started=0, new_rollouts=0), indent=2))
    (out/'report_zh.md').write_text(render(summaries, results, contributions))
    for r in results:
        if r['scope'] == 'overall' or (r['scope'] == 'axis' and r['method'] == '2D+3D' and r['control'] == 'DirectAlign'):
            print(json.dumps(r), flush=True)
    print(f'Wrote report: {out}/report_zh.md', flush=True)


if __name__ == '__main__':
    main()
