"""CPU-only seed42 report from completed Grounding-only and 2D+3D logs."""
import argparse
from collections import Counter
import json
from pathlib import Path

from omegaconf import OmegaConf
import yaml

from scripts.analysis.compare_libero_plus_geoeffect_pair import _classification, _validate_inference
from scripts.analysis.compare_target3d_paired_eval import _load_expected_tasks, _load_results, _read_success_vector
from scripts.analysis.geoeffect_grounding_paired_20260907 import (
    AXES, cluster_counts, holm, paired, statistics, task_map, unique, write_csv,
)
from scripts.analysis.report_libero_plus_seed44_threeway_20260907 import norm_minmax

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / 'evaluate_results/grounding_only_eval_seeds42_43_44_v1/seed42'
EXPECTED = {'standard': {'Grounding-only': 980, '2D+3D': 982},
            'plus': {'Grounding-only': 8064, '2D+3D': 8152}}
AXIS_ZH = dict(zip(AXES, ['背景纹理', '相机视角', '语言指令', '光照条件', '物体布局', '机器人初态', '传感器噪声']))
SUITE_ZH = {'libero_spatial': 'Spatial', 'libero_object': 'Object', 'libero_goal': 'Goal', 'libero_10': 'Long / LIBERO-10'}
AUDIT_NOTE = ('Log-matched descriptive comparison; CI/p conditional on a common historical protocol. '
              'Historical simulator binaries, evaluator snapshots and unlogged retry handling are not fully verified.')


def resolved_protocol(manager):
    cfg = OmegaConf.create(dict(seed=manager['seed'], eval_num_inference_steps=manager['eval_num_inference_steps'],
                               EVALUATION=manager['EVALUATION']))
    resolved = OmegaConf.to_container(cfg, resolve=True)
    ignored = {'output_dir', 'dataset_stats_path', 'checkpoint_fingerprint'}
    resolved['EVALUATION'] = {k: v for k, v in resolved['EVALUATION'].items() if k not in ignored}
    return resolved


def load_inputs(evaluation_seed=42, expected=None):
    expected = EXPECTED if expected is None else expected
    cases = CASES.parent / f'seed{evaluation_seed}'
    originals = task_map(ROOT / 'third_party/LIBERO/libero/libero/benchmark/libero_suite_task_map.py')
    labels = _classification(ROOT / 'third_party/LIBERO-plus/libero/libero/benchmark/task_classification.json')
    sources, arms, completion = [], {}, {}
    for benchmark in expected:
        case = cases / benchmark
        spec = json.loads((case / 'launch_manifest.json').read_text())['spec']
        audit = json.loads((case / 'completion_audit.json').read_text())
        assert audit['complete'] and not audit['errors'] and audit['evaluation_seed'] == evaluation_seed
        completion[benchmark] = audit
        dirs = {'Grounding-only': Path(spec['result_dir']), '2D+3D': Path(spec['reference_result'])}
        _validate_inference(dirs['Grounding-only'], dirs['2D+3D'])
        expected_keys = set(_load_expected_tasks(case / 'code' / spec['task_file']))
        if benchmark == 'plus':
            assert set(labels) == expected_keys and len(expected_keys) == 10030
        else:
            assert len(expected_keys) == 40
        ref_protocol = ref_norm = None
        for method, directory in dirs.items():
            summary = json.loads((directory / 'summary.json').read_text())
            manager = yaml.safe_load((directory / 'manager_config.yaml').read_text())
            protocol = resolved_protocol(manager)
            evaluation = manager['EVALUATION']
            norm = norm_minmax(json.loads(Path(evaluation['dataset_stats_path']).read_text()))
            if ref_protocol is not None:
                assert protocol == ref_protocol, f'Inference protocol mismatch: {benchmark}/{method}'
                assert norm == ref_norm, f'Actual min/max normalization mismatch: {benchmark}/{method}'
            else:
                ref_protocol, ref_norm = protocol, norm
            raw = _load_results(directory)
            assert set(raw) == expected_keys, f'Missing/unexpected keys: {benchmark}/{method}'
            trial_ids = [0] if benchmark == 'plus' else list(range(25))
            rows, fingerprints = [], set()
            for (suite, config_id), record in sorted(raw.items()):
                assert record['trial_ids'] == trial_ids and record['total_episodes'] == len(trial_ids)
                assert record['evaluation_seed'] == manager['seed'] == evaluation_seed
                successes = _read_success_vector(record, trial_ids)
                initial = record['initial_state_fingerprints']
                assert len(initial) == len(trial_ids) and all(initial)
                for field in ('action_horizon', 'replan_steps', 'action_mode', 'mask_provider', 'save_rollout_video'):
                    assert record[field] == evaluation[field], (method, field)
                assert record['checkpoint_fingerprint'] == evaluation['checkpoint_fingerprint']
                fingerprints.add(record['checkpoint_fingerprint'])
                stored = summary['task_results'][f'{suite}_{config_id}']
                assert stored['successes'] == sum(successes) and stored['total_episodes'] == len(trial_ids)
                if benchmark == 'plus':
                    label = labels[suite, config_id]
                    matches = [i for i, name in enumerate(originals[suite]) if
                               label['name'].lower() == name.lower() or label['name'].lower().startswith(name.lower() + '_')]
                    assert len(matches) == 1, label
                    task = matches[0]
                    config_name, axis, difficulty = label['name'], label['category'], label['difficulty']
                else:
                    task = config_id
                    config_name, axis, difficulty = originals[suite][task], 'Standard', 'unlabelled'
                for i, trial in enumerate(trial_ids):
                    rows.append(dict(benchmark=benchmark, method=method, suite=suite, original_task_id=task,
                        original_task_name=originals[suite][task], config_id=config_id, config_name=config_name,
                        perturbation=axis, difficulty=difficulty, evaluation_seed=evaluation_seed, trial=trial,
                        initial_state_fingerprint=initial[i], instruction=record['task_description'],
                        success=int(successes[i]), source_result=record['_result_path']))
            assert len(fingerprints) == 1
            assert sum(r['success'] for r in rows) == expected[benchmark][method]
            assert len({(r['suite'], r['original_task_id']) for r in rows}) == 40
            assert sum(s['total_successes'] for s in summary['suite_stats'].values()) == expected[benchmark][method]
            if benchmark == 'plus':
                assert Counter(r['perturbation'] for r in rows) == AXES
            else:
                assert set(Counter(r['suite'] for r in rows).values()) == {250}
            checkpoint = Path(summary['ckpt'])
            train = yaml.safe_load((checkpoint.parents[2] / 'config.yaml').read_text())
            assert checkpoint.name == 'step_034720.pt' and train['seed'] == 42
            arms[benchmark, method] = unique(rows)
            sources.append(dict(benchmark=benchmark, method=method, evaluation_seed=evaluation_seed, training_seed=42,
                result_dir=str(directory), training_run=str(checkpoint.parents[2]), checkpoint=str(checkpoint),
                checkpoint_step=34720, recorded_checkpoint_fingerprint=next(iter(fingerprints)),
                inference_protocol=protocol, stats_path=evaluation['dataset_stats_path'],
                success=expected[benchmark][method], N=len(rows), log_identity_check='PASS', historical_protocol_fully_verified=False))
            print(f'Loaded {benchmark}/{method}: {len(rows)} rollouts; identity and marginal checks PASS', flush=True)
    return arms, sources, completion


def subdivisions(rows):
    yield 'overall', 'overall', rows
    if rows[0]['benchmark'] == 'plus':
        for axis in AXES:
            yield 'axis', axis, [r for r in rows if r['perturbation'] == axis]
        for level in sorted({r['difficulty'] for r in rows}):
            yield 'difficulty', level, [r for r in rows if r['difficulty'] == level]
    for suite in SUITE_ZH:
        yield 'suite', suite, [r for r in rows if r['suite'] == suite]


def analyze(arms, completion, evaluation_seed=42):
    results, all_pairs, contributions = [], [], []
    for benchmark in EXPECTED:
        rows = paired(arms[benchmark, '2D+3D'], arms[benchmark, 'Grounding-only'])
        for row in rows:
            key = (row['benchmark'], row['suite'], row['original_task_id'], row['config_id'], row['evaluation_seed'], row['trial'])
            row['control_source_result'] = arms[benchmark, 'Grounding-only'][key]['source_result']
        all_pairs += rows
        local = []
        for scope, group, subset in subdivisions(rows):
            stat = statistics(subset)
            local.append(dict(benchmark=benchmark, scope=scope, group=group,
                M_method='2D+3D', C_method='Grounding-only', **stat,
                M_percent=100*stat['M_success']/stat['N'], C_percent=100*stat['C_success']/stat['N'],
                holm_p=None, holm_family='', audit_status='log_matched_historical_protocol_unverified'))
        overall = local[0]
        for field in ('n11', 'n10', 'n01', 'n00'):
            assert overall[field] == completion[benchmark]['log_paired_counts'][field]
        for scope in {r['scope'] for r in local} - {'overall'}:
            for field in ('N', 'M_success', 'C_success', 'n11', 'n10', 'n01', 'n00'):
                assert sum(r[field] for r in local if r['scope'] == scope) == overall[field]
        if benchmark == 'plus':
            axes = [r for r in local if r['scope'] == 'axis']
            for row, adjusted in zip(axes, holm([r['mcnemar_exact_p'] for r in axes])):
                row.update(holm_p=adjusted, holm_family=f'seed{evaluation_seed} one comparison x seven axes; exploratory')
        results += local
        for suite, task in sorted(cluster_counts(rows)):
            task_rows = [r for r in rows if (r['suite'], r['original_task_id']) == (suite, task)]
            groups = ['overall'] + (list(AXES) if benchmark == 'plus' else [])
            for axis in groups:
                sub = task_rows if axis == 'overall' else [r for r in task_rows if r['perturbation'] == axis]
                if not sub:
                    continue
                n10 = sum(r['M'] == 1 and r['C'] == 0 for r in sub)
                n01 = sum(r['M'] == 0 and r['C'] == 1 for r in sub)
                contributions.append(dict(benchmark=benchmark, suite=suite, original_task_id=task,
                    original_task_name=sub[0]['original_task_name'], axis=axis, N=len(sub),
                    M_success=sum(r['M'] for r in sub), C_success=sum(r['C'] for r in sub),
                    net_delta=n10-n01, n10=n10, n01=n01))
    return results, all_pairs, contributions


def render(results, contributions):
    lines = ['# Grounding-only evaluation seed42 完整结果', '',
        '固定方向：M=完整2D+3D，C=Grounding-only；正差值表示完整方法更高。',
        '两方法 training seed42，各自固定最终 step034720；这里只分析 evaluation seed42，不混入seed43/44。',
        '日志初态、指令、配置身份和推理协议匹配；历史模拟器二进制、完整评测源码与未记录重试处理未完全核实。',
        '**以下是 descriptive/log-matched comparison；CI/p以共同历史协议成立为前提，不能无条件称严格配对实验。**', '',
        '统计：suite分层、(suite, original_task_id)原始任务聚类bootstrap，20,000次，bootstrap_seed=20260907；',
        'pooled/micro差值、逐项percentile95% CI。McNemar为rollout级双侧exact检验，不处理任务内相关性。',
        '本次单seed七轴按7项一族Holm校正，属于事后探索；overall和分suite/难度报告raw p，CI不是同时置信区间。', '',
        '## 主要解读', '',
        '- Plus整体：完整方法净多88个成功，+0.877pp；原始任务cluster CI为[-0.878,+2.853]pp，跨0。rollout级exact p=0.01143不能替代任务相关性处理，因此不能据该p值声称总体跨任务优势稳定。',
        '- 相机视角：净多77个成功，+4.816pp，cluster CI=[+1.576,+7.882]pp；七轴Holm p=1.518e-5。该项是当前最明确的、针对视角扰动的正向结果，不代表所有轴改善。',
        '- Plus Object套件：完整方法净少60个成功，-2.383pp，cluster CI=[-4.196,-0.737]pp，必须保留这一负向结果；套件检验为未作多重校正的探索性分解。',
        '- Plus原始40任务中16个净正、18个净负、6个持平；最大的两个正向任务分别+60和+58，说明整体净差受任务间异质性影响。相机轴自身为21个净正、9个净负、10个持平。',
        '- Standard整体仅+0.2pp，cluster CI=[-0.8,+1.2]pp，raw p=0.860；目前看不到明确差异。', '']
    for benchmark in EXPECTED:
        for scope in ('overall', 'axis', 'suite', 'difficulty'):
            selected = [r for r in results if r['benchmark'] == benchmark and r['scope'] == scope]
            if not selected:
                continue
            lines += [f'## {benchmark} / {scope}', '',
                '| 分项 | N | Grounding-only | 2D+3D | 差值pp | task-cluster 95% CI | raw p | Holm p |',
                '|---|---:|---:|---:|---:|---|---:|---:|']
            for r in selected:
                label = AXIS_ZH.get(r['group'], SUITE_ZH.get(r['group'], r['group']))
                hp = '—' if r['holm_p'] is None else f"{r['holm_p']:.6g}"
                lines.append(f"| {label} | {r['N']} | {r['C_success']} ({r['C_percent']:.2f}%) | {r['M_success']} ({r['M_percent']:.2f}%) | {r['delta_pp']:+.3f} | [{r['ci_low_pp']:+.3f}, {r['ci_high_pp']:+.3f}] | {r['mcnemar_exact_p']:.6g} | {hp} |")
            lines.append('')
    lines += ['## 日志逐条对照四格表', '', '| Benchmark | 两者成功 n11 | 仅完整方法成功 n10 | 仅Grounding-only成功 n01 | 两者失败 n00 |', '|---|---:|---:|---:|---:|']
    for r in results:
        if r['scope'] == 'overall':
            lines.append(f"| {r['benchmark']} | {r['n11']} | {r['n10']} | {r['n01']} | {r['n00']} |")
    lines += ['', '## 原始任务贡献', '']
    for benchmark in EXPECTED:
        tasks = [r for r in contributions if r['benchmark'] == benchmark and r['axis'] == 'overall']
        assert len(tasks) == 40
        signs = Counter('positive' if r['net_delta'] > 0 else 'negative' if r['net_delta'] < 0 else 'tied' for r in tasks)
        lines.append(f'- {benchmark}: 正向{signs["positive"]}，负向{signs["negative"]}，持平{signs["tied"]}；未删除任何任务。')
        for title, selected in [('最大正向', sorted(tasks, key=lambda r:r['net_delta'], reverse=True)[:5]),
                                ('最大负向', sorted(tasks, key=lambda r:r['net_delta'])[:5])]:
            lines.append(f'  - {title}：' + '; '.join(f"{r['suite']}/{r['original_task_id']} {r['original_task_name']}: {r['net_delta']:+d}" for r in selected))
    lines += ['', '## 解释限制', '',
        '- Plus主指标是全部10,030个rollout的micro成功率；终端四suite等权平均不是该主指标。',
        '- 单个training seed、固定checkpoint，不能估计独立训练seed方差；本报告不分析其它evaluation seeds。',
        '- 各轴和难度分解属于post-hoc探索；相机视角优势不能外推为所有扰动轴普遍改善。',
        '- rollout耗时受硬件/调度/失败轨迹长度影响，不当作同条件策略推理速度；此报告未作延迟优劣结论。',
        '- 本轮仅CPU分析既有日志，不新增rollout、不更改训练或评测队列。', '',
        '## 英文论文表述草稿', '',
        'At fixed final checkpoints (training seed 42), evaluation seed 42 yields 81.28% for the full 2D+3D model '
        'versus 80.40% for Grounding-only on LIBERO-Plus (+0.88 percentage points). This is a descriptive advantage: '
        'the suite-stratified original-task bootstrap interval spans zero (95% CI, -0.88 to +2.85 pp), despite '
        'a rollout-level exact McNemar p-value of 0.0114. The post-hoc camera-viewpoint contrast is more pronounced '
        '(+4.82 pp; task-cluster CI, +1.58 to +7.88 pp; seven-axis Holm-adjusted p=1.52e-5), whereas the Object suite '
        'favors Grounding-only (-2.38 pp for the full model). Thus the strongest observed benefit is targeted '
        'viewpoint robustness, not a universal improvement. This report contains one evaluation seed and no '
        'independent training-seed variance estimate. Tests use matched logged rollout identities and are '
        'conditional on a shared historical protocol, whose simulator/evaluator provenance is not fully verified.', '',
        '复现：`CUDA_VISIBLE_DEVICES="" PYTHONPATH=.:src /data/user/mask3dimagewam/.target3d_venv/bin/python scripts/analysis/report_grounding_only_seed42_20260910.py --output <新目录>`。', '']
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    out = p.parse_args().output
    if out.exists():
        raise FileExistsError(f'Preserve existing output: {out}')
    arms, sources, completion = load_inputs()
    results, pairs, contributions = analyze(arms, completion)
    out.mkdir(parents=True)
    write_csv(out / 'paired_statistics.csv', results)
    write_csv(out / 'paired_rollouts.csv', pairs)
    write_csv(out / 'per_task_contributions.csv', contributions)
    (out / 'paired_statistics.json').write_text(json.dumps(results, indent=2) + '\n')
    (out / 'source_manifest.json').write_text(json.dumps(dict(sources=sources, bootstrap_seed=20260907,
        bootstrap_samples=20000, bootstrap_cluster='suite,original_task_id; 40 overall',
        pairing_key='benchmark,suite,original_task_id,config_id,evaluation_seed,trial',
        pairing_status=AUDIT_NOTE, raw_counts_reconciled_with_completion_audits=True), indent=2) + '\n')
    (out / 'README.md').write_text(render(results, contributions))
    for row in results:
        print(json.dumps(row, ensure_ascii=False), flush=True)
    print(f'Report: {out}/README.md', flush=True)


if __name__ == '__main__':
    main()
