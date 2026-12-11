"""CPU-only aggregation of existing, completed evaluation logs; never runs rollouts."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import yaml

from scripts.analysis.compare_libero_plus_geoeffect_pair import _classification
from scripts.analysis.compare_target3d_paired_eval import _load_results, _read_success_vector

ROOT = Path(__file__).resolve().parents[2]
METHODS = {
    'ImageWAM': 'libero-imagewam-paper-repro-e10-seed42-r1',
    'DirectAlign': 'libero-geoeffect-direct-paper-matched-e10-lw0p02-seed42-r1',
    '2D-only': 'libero-geoeffect-2d-paper-matched-e10-lw0p02-seed42-r2',
    '2D+3D': 'libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1',
    'FullAlign': 'libero-full-state-align-paper-matched-e10-lw0p02-seed42-r1',
    'Grounding-only': 'libero-geoeffect-grounding-only-e10-lw0p02-seed42-r1',
}
SUITES = ['libero_spatial', 'libero_object', 'libero_goal', 'libero_10']
AXES = {'Background Textures': 1076, 'Camera Viewpoints': 1599,
        'Language Instructions': 1537, 'Light Conditions': 1142,
        'Objects Layout': 1525, 'Robot Initial States': 1550, 'Sensor Noise': 1601}


def write_csv(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def discover():
    old = list(csv.DictReader((ROOT/'artifacts/reports/libero_completed_seeds42_43_44_20260906/overall.csv').open()))
    sources = {(r['benchmark'], int(r['evaluation_seed']), r['method']): Path(r['summary']) for r in old}
    expected = {(r['benchmark'], int(r['evaluation_seed']), r['method']): int(r['successes']) for r in old}
    reverse = {v: k for k, v in METHODS.items()}
    for p in sorted((ROOT/'evaluate_results').glob('libero_*/*/*/summary.json')):
        if p.parent.parent.name not in reverse or 'fourway_eval_seed' not in p.parts[-4]:
            continue
        benchmark = 'LIBERO-Plus' if p.parts[-4].startswith('libero_plus_') else 'LIBERO'
        seed = int(yaml.safe_load((p.parent/'manager_config.yaml').read_text())['seed'])
        if seed not in (42, 43, 44):
            continue
        key = benchmark, seed, reverse[p.parent.parent.name]
        if key in sources and sources[key].resolve() != p.resolve():
            raise ValueError(f'Multiple completed sources require explicit selection: {key}')
        sources[key] = p

    for p in (ROOT/'evaluate_results/grounding_only_eval_seeds42_43_44_v1').rglob('summary.json'):
        raise ValueError(f'New Grounding-only result needs explicit inclusion: {p}')
    return sources, expected


def collect():
    sources, historic_counts = discover()
    labels = _classification(ROOT/'third_party/LIBERO-plus/libero/libero/benchmark/task_classification.json')
    overall, parts, manifests = [], [], []
    for (benchmark, seed, method), path in sorted(sources.items()):
        summary = json.loads(path.read_text())
        manager = yaml.safe_load((path.parent/'manager_config.yaml').read_text())
        model = yaml.safe_load((path.parent/'model_overrides.yaml').read_text())
        ckpt = Path(summary['ckpt'])
        train = yaml.safe_load((ckpt.parents[2]/'config.yaml').read_text())
        assert manager['seed'] == seed and train['seed'] == 42
        assert ckpt.name == 'step_034720.pt' and ckpt.parents[2].name == METHODS[method]
        assert model['qwen_context_len'] == 512 and not model.get('mask_enabled', False)
        raw = _load_results(path.parent)
        expected_keys = set(labels) if benchmark == 'LIBERO-Plus' else {(s, t) for s in SUITES for t in range(10)}
        assert set(raw) == expected_keys, (path, 'missing/unexpected tasks')
        assert set(summary['task_results']) == {f'{s}_{t}' for s, t in expected_keys}
        groups, fingerprints = defaultdict(lambda: [0, 0]), set()
        for (suite, task), result in raw.items():
            trials = [0] if benchmark == 'LIBERO-Plus' else list(range(25))
            assert result['trial_ids'] == trials and result['evaluation_seed'] == seed
            vector = _read_success_vector(result, trials)
            n, success = len(vector), sum(vector)
            assert result['total_episodes'] == n
            stored = summary['task_results'][f'{suite}_{task}']
            assert stored['successes'] == success and stored['total_episodes'] == n
            fingerprints.add(result['checkpoint_fingerprint'])
            keys = [('overall', 'overall'), ('suite', suite)]
            if benchmark == 'LIBERO-Plus':
                keys.append(('axis', labels[suite, task]['category']))
            for key in keys:
                groups[key][0] += success
                groups[key][1] += n
        assert len(fingerprints) == 1
        common = dict(benchmark=benchmark, evaluation_seed=seed, training_seed=42, method=method)
        s, n = groups['overall', 'overall']
        assert n == (10030 if benchmark == 'LIBERO-Plus' else 1000)
        if (benchmark, seed, method) in historic_counts:
            assert s == historic_counts[benchmark, seed, method], (path, 'historical count mismatch')
        for suite in SUITES:
            stats = summary['suite_stats'][suite]
            assert groups['suite', suite] == [stats['total_successes'], stats['total_trials']]
            if benchmark == 'LIBERO':
                assert stats['total_trials'] == 250
        if benchmark == 'LIBERO-Plus':
            assert {k[1]: v[1] for k, v in groups.items() if k[0] == 'axis'} == AXES
        macro_suite = sum(100*groups['suite', suite][0]/groups['suite', suite][1] for suite in SUITES)/4
        assert abs(macro_suite-summary['overall']['average_success_rate']) < 1e-9
        overall.append(dict(**common, successes=s, episodes=n, success_rate_percent=100*s/n,
                            summary_suite_macro_percent=macro_suite, summary=str(path)))
        for (scope, group), (gs, gn) in sorted(groups.items()):
            if scope != 'overall':
                parts.append(dict(**common, scope=scope, group=group, successes=gs, episodes=gn,
                                  success_rate_percent=100*gs/gn))
        manifests.append(dict(**common, summary=str(path), training_run=str(ckpt.parents[2]),
                              checkpoint=str(ckpt), checkpoint_step=34720,
                              recorded_checkpoint_fingerprint=next(iter(fingerprints)),
                              inference_config=summary['config'], qwen_context_len=model['qwen_context_len'],
                              inference_protocol=manager['EVALUATION'], raw_result_files=len(raw),
                              raw_trial_count=n, raw_successes=s))
        print(f'{benchmark} seed{seed} {method}: {s}/{n} = {100*s/n:.6f}%; raw/summary PASS', flush=True)
    for method in METHODS:
        selected = [r for r in manifests if r['method'] == method]
        assert len({(r['checkpoint'], r['recorded_checkpoint_fingerprint']) for r in selected}) <= 1
    return overall, parts, manifests


def render(overall, parts):
    lookup = {(r['benchmark'], r['evaluation_seed'], r['method']): r for r in overall}
    lines = ['# LIBERO / LIBERO-Plus：已有 seed42/43/44 结果汇总', '',
             '仅读取已有完成日志；无训练、无 rollout、无 GPU 作业、无队列或运行任务修改。',
             '所有方法 training seed=42，固定最终 step034720。42/43/44 是 evaluation seeds，不是独立训练 seeds。',
             '各方法所有纳入结果的 checkpoint 路径及日志记录的 sampled fingerprint 一致；未重新计算完整权重 hash。',
             '主指标为 pooled/micro success rate（成功数/总rollout数）。括号内为成功率。',
             '缺失项不填零、不沿用别的 seed、不用两 seed 均值冒充三 seed 均值。', '']
    for benchmark in ['LIBERO', 'LIBERO-Plus']:
        lines += [f'## {benchmark}', '', '| 方法 | seed42 | seed43 | seed44 | 三 seed 合并 / 均值 |',
                  '|---|---:|---:|---:|---:|']
        for method in METHODS:
            rows = [lookup.get((benchmark, seed, method)) for seed in (42, 43, 44)]
            cells = [f"{r['successes']}/{r['episodes']} ({r['success_rate_percent']:.3f}%)" if r else '未找到完整结果' for r in rows]
            if all(rows):
                s, n = sum(r['successes'] for r in rows), sum(r['episodes'] for r in rows)
                cells.append(f'{s}/{n} ({100*s/n:.3f}%)')
            else:
                cells.append('—')
            lines.append(f"| {method} | {' | '.join(cells)} |")
        lines.append('')
    lines += ['## 同集合差值（2D+3D − 对照，单位 pp）', '', '| Benchmark | Eval seeds | 对照 | 净成功数差 | Δ pp |', '|---|---|---|---:|---:|']
    for benchmark, seeds in [('LIBERO', [42, 43]), ('LIBERO-Plus', [42, 43]), ('LIBERO-Plus', [42, 43, 44])]:
        for control in ['ImageWAM', 'DirectAlign', '2D-only', 'FullAlign']:
            keys = [(benchmark, seed, method) for seed in seeds for method in ['2D+3D', control]]
            if not all(key in lookup for key in keys):
                continue
            delta = sum(lookup[benchmark, seed, '2D+3D']['successes']-lookup[benchmark, seed, control]['successes'] for seed in seeds)
            n = sum(lookup[benchmark, seed, '2D+3D']['episodes'] for seed in seeds)
            lines.append(f"| {benchmark} | {'+'.join(map(str, seeds))} | {control} | {delta:+d} | {100*delta/n:+.4f} |")
    lines += ['', '## 分项成功率（%）', '']
    plookup = {(r['benchmark'], r['evaluation_seed'], r['method'], r['scope'], r['group']): r for r in parts}
    for benchmark, scope, groups in [('LIBERO', 'suite', SUITES), ('LIBERO-Plus', 'axis', list(AXES))]:
        for seed in (42, 43, 44):
            present = [m for m in METHODS if (benchmark, seed, m) in lookup]
            if not present:
                continue
            lines += [f'### {benchmark} seed{seed}', '', '| 分项 | N | ' + ' | '.join(present) + ' |', '|---|---:|' + '---:|'*len(present)]
            for group in groups:
                rr = [plookup[benchmark, seed, m, scope, group] for m in present]
                lines.append(f"| {group} | {rr[0]['episodes']} | " + ' | '.join(f"{r['success_rate_percent']:.3f}" for r in rr) + ' |')
            lines.append('')
    lines += ['## 口径与限制', '',
              '- 原始每任务结果的 trial IDs、成功/失败列表、成功计数与 summary 逐项回归通过；Standard每seed1000、Plus每seed10030。',
              '- summary.json 的 average_success_rate 是四个 suite 成功率的等权平均。Plus各suite分母不同，不能拿它替代总成功数/10030。CSV同时保存该legacy宏平均供辨认；七轴宏平均也是另一种指标。',
              '- 本文仅作描述性汇总，不新增配对检验/置信区间，也不从成功率边际计数推断配对显著性。',
              '- 固定checkpoint、多evaluation seeds不能估计独立training-seed方差；不能声称三次独立训练复现。',
              '- 历史日志未完整保存每次模拟器二进制、环境和evaluator快照，本次不重新认证所有历史协议一致。',
              '- Standard seed44、Standard FullAlign seed43、FullAlign Plus seed44及Grounding-only未发现完成summary；这不等价于断言它们从未启动。',
              '- 2D+3D在Plus三seed均超过ImageWAM及2D-only，但seed44低于DirectAlign 13/10030，即−0.1296 pp；不能声称每seed都最好。', '',
              '## 复现', '',
              '```bash', 'CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \\',
              '  /data/user/mask3dimagewam/.target3d_venv/bin/python \\',
              '  scripts/analysis/summarize_libero_three_seeds_20260909.py --output /path/to/new/report', '```', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a new output directory; do not overwrite prior reports')
    overall, parts, manifest = collect()
    args.output.mkdir(parents=True)
    write_csv(args.output/'overall.csv', overall)
    write_csv(args.output/'per_suite_and_axis.csv', parts)
    (args.output/'source_manifest.json').write_text(json.dumps(dict(
        generated_utc=datetime.now(timezone.utc).isoformat(), statistic='pooled/micro',
        script=str(Path(__file__).resolve()), results=manifest), ensure_ascii=False, indent=2)+'\n')
    (args.output/'report_zh.md').write_text(render(overall, parts))
    print(f'Wrote {len(overall)} completed benchmark/seed/method rows to {args.output}', flush=True)


if __name__ == '__main__':
    main()
