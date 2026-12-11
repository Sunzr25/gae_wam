"""Export original-task x perturbation counts from existing LIBERO-Plus logs only."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.analysis.compare_target3d_paired_eval import _load_results, _read_success_vector
from scripts.analysis.summarize_libero_six_methods_20260924 import ROOT, original_tasks, plus_labels

METHODS = ('EffectWAM', 'Grounding-only')
SEEDS = (42, 43, 44)
SUITES = {'libero_spatial': 'Spatial', 'libero_object': 'Object',
          'libero_goal': 'Goal', 'libero_10': 'Long'}
AXES = {'Background Textures': 'Background', 'Camera Viewpoints': 'Camera',
        'Language Instructions': 'Language', 'Light Conditions': 'Light',
        'Objects Layout': 'Layout', 'Robot Initial States': 'Robot', 'Sensor Noise': 'Sensor'}
AXIS_N = dict(zip(AXES, (1076, 1599, 1537, 1142, 1525, 1550, 1601)))
DEFAULT_REPORT = ROOT/'artifacts/reports/libero_six_methods_complete_20260924'
FIELDS = ('method', 'eval_seed', 'original_suite', 'original_task_id', 'perturbation_type',
          'successes', 'trials', 'original_task_name', 'perturbation_type_official',
          'training_seed', 'checkpoint_step', 'source_id')


def group_key(suite, label):
    return suite, label['original_task_id'], label['category']


def aggregate(raw, labels, seed, fingerprint):
    if set(raw) != set(labels):
        raise ValueError('Missing or unexpected Plus configuration IDs')
    groups = defaultdict(lambda: [0, 0])
    for key, record in raw.items():
        if record['evaluation_seed'] != seed or record['checkpoint_fingerprint'] != fingerprint:
            raise ValueError(f'Seed/checkpoint mismatch: {key}')
        if record['trial_ids'] != [0] or record['total_episodes'] != 1:
            raise ValueError(f'Unexpected trial identity: {key}')
        for field in ('success_episodes', 'failure_episodes'):
            if len(record[field]) != len(set(record[field])):
                raise ValueError(f'Duplicate episode IDs: {key}')
        success = int(_read_success_vector(record, [0])[0])
        group = groups[group_key(key[0], labels[key])]
        group[0] += success
        group[1] += 1
    return groups


def margins(groups):
    result = defaultdict(lambda: [0, 0])
    for (suite, oid, axis), counts in groups.items():
        for key in (('overall', 'overall'), ('suite', suite), ('axis', axis),
                    ('original_task', f'{suite}/{oid:02d}'), ('axis_suite', axis+' | '+suite)):
            result[key][0] += counts[0]
            result[key][1] += counts[1]
    return result


def collect(source, labels, originals, reference):
    path = Path(source['summary'])
    raw = _load_results(path.parent)
    method, seed = source['method'], source['evaluation_seed']
    groups = aggregate(raw, labels, seed, source['recorded_checkpoint_fingerprint'])
    expected_n = Counter(group_key(s, label) for (s, _), label in labels.items())
    assert len(groups) == 280 and {k: v[1] for k, v in groups.items()} == dict(expected_n)
    summary = json.loads(path.read_text())
    assert set(summary['task_results']) == {f'{s}_{t}' for s, t in raw}
    for (suite, task), record in raw.items():
        sr = summary['task_results'][f'{suite}_{task}']
        assert (sr['successes'], sr['total_episodes']) == (record['successes'], 1)
    computed = margins(groups)
    for (scope, name), counts in computed.items():
        assert counts == reference[method, seed, scope, name], (method, seed, scope, name)
    assert computed['overall', 'overall'] == [source['successes'], 10030]
    assert {a: computed['axis', a][1] for a in AXES} == AXIS_N
    rows = []
    for suite in SUITES:
        for oid in range(10):
            for axis, short in AXES.items():
                successes, trials = groups[suite, oid, axis]
                rows.append(dict(method=method, eval_seed=seed, original_suite=SUITES[suite],
                                 original_task_id=oid, perturbation_type=short,
                                 successes=successes, trials=trials,
                                 original_task_name=originals[suite][oid],
                                 perturbation_type_official=axis, training_seed=source['training_seed'],
                                 checkpoint_step=source['checkpoint_step'], source_id=f'{method}-eval{seed}'))
    print(f'PASS {method} eval{seed}: {source["successes"]}/10030; 280 groups', flush=True)
    return rows


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export(report, output):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty directory: {output}')
    source_path = report/'source_manifest.json'
    sources = [r for r in json.loads(source_path.read_text())['results']
               if r['benchmark'] == 'LIBERO-Plus' and r['method'] in METHODS]
    assert len(sources) == 6
    assert {(r['method'], r['evaluation_seed']) for r in sources} == {(m, s) for m in METHODS for s in SEEDS}
    sources.sort(key=lambda r: (METHODS.index(r['method']), r['evaluation_seed']))
    for method in METHODS:
        selected = [r for r in sources if r['method'] == method]
        assert {r['training_seed'] for r in selected} == {42}
        assert {r['checkpoint_step'] for r in selected} == {34720}
        assert len({r['checkpoint'] for r in selected}) == 1
        assert len({r['recorded_checkpoint_fingerprint'] for r in selected}) == 1
    with (report/'all_statistics.csv').open() as handle:
        reference = {(r['method'], int(r['evaluation_seed']), r['scope'], r['group']):
                     [int(r['successes']), int(r['N'])] for r in csv.DictReader(handle)
                     if r['benchmark'] == 'LIBERO-Plus' and r['method'] in METHODS}
    originals = original_tasks()
    labels = plus_labels(originals)
    assert len(labels) == 10030
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda r: collect(r, labels, originals, reference), sources))
    rows = [row for result in results for row in result]
    keys = [tuple(row[f] for f in FIELDS[:5]) for row in rows]
    assert len(rows) == len(set(keys)) == 1680
    assert sum(r['trials'] for r in rows) == 60180
    assert all(0 <= r['successes'] <= r['trials'] for r in rows)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'records.csv', rows, FIELDS)
    (output/'records.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2)+'\n')
    mapping = [dict(original_suite=SUITES[s], original_task_id=label['original_task_id'],
                    original_task_name=originals[s][label['original_task_id']],
                    perturbation_type=AXES[label['category']], task_suite=s,
                    plus_config_id=t, plus_config_name=label['name'])
               for (s, t), label in sorted(labels.items())]
    write_csv(output/'plus_config_to_original_task.csv', mapping, tuple(mapping[0]))
    repair = ROOT/'artifacts/reports/grounding_only_seed44_constructor_repair_20260914_r1/repair_manifest.json'
    assert repair.is_file()
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                    prior_manifest=str(source_path),
                    classification=str(ROOT/'third_party/LIBERO-plus/libero/libero/benchmark/task_classification.json'),
                    original_tasks=str(ROOT/'third_party/LIBERO/libero/libero/benchmark/libero_suite_task_map.py'),
                    grounding_seed44_repair_manifest=str(repair),
                    results=[dict(r, source_id=f'{r["method"]}-eval{r["evaluation_seed"]}',
                                  raw_result_glob=str(Path(r['summary']).parent/'*/*_results.json')) for r in sources])
    (output/'source_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    validation = dict(passed=True, rows=len(rows), unique_group_keys=len(set(keys)),
                      raw_result_files=60180, total_trials=sum(r['trials'] for r in rows),
                      groups_per_method_seed=280, original_task_clusters=40,
                      raw_coverage_and_trial_ids_verified=True, duplicate_keys_rejected=True,
                      raw_seeds_and_recorded_checkpoint_fingerprints_verified=True,
                      overall_suite_task_axis_and_axis_suite_margins_match_previous_report=True,
                      new_training=False, new_inference=False, new_rollouts=False, gpu_work=False,
                      totals=[dict(method=r['method'], eval_seed=r['evaluation_seed'],
                                   successes=r['successes'], trials=r['N']) for r in sources])
    (output/'validation_report.json').write_text(json.dumps(validation, indent=2)+'\n')
    lines = ['# EffectWAM / Grounding-only：LIBERO-Plus 分组评测记录', '',
             '主文件：`records.csv`，另有同内容 `records.json`。共 1,680 行；来自已有 60,180 次 rollout，不新增评测。', '',
             '每行 = method × eval_seed × original_suite × original_task_id × perturbation_type。', '',
             '## 字段与口径', '',
             '- `method`：EffectWAM（完整 2D+3D）或 Grounding-only。',
             '- `eval_seed`：42、43、44。两种方法都固定 training seed=42、最终 checkpoint step=34,720；不是三个训练 seed。',
             '- `original_suite`：Spatial / Object / Goal / Long；Long 对应 libero_10。',
             '- `original_task_id`：**suite 内 0-based 编号 0–9**，不是 Plus 扰动配置 ID；与 suite 联合标识 40 个原始任务。`original_task_name` 给出原名。',
             '- `perturbation_type`：七轴短名称，下表给出官方名称。',
             '- `successes`、`trials`：该原始任务在该扰动轴下全部配置的成功数、实际总次数；跨难度级别汇总。每个 Plus 配置在各 eval seed 下 trial_ids=[0]。',
             '- `source_id`：连接 source_manifest.json，记录精确结果目录、训练 run、checkpoint 和已有指纹；本轮不读取权重或重新计算大权重 hash。',
             '- `plus_config_to_original_task.csv`：10,030 个 Plus 配置到原始任务/扰动轴的完整映射。', '',
             '| perturbation_type | 官方名称 | 每方法每 seed trials |', '|---|---|---:|']
    lines += [f'| {short} | {axis} | {AXIS_N[axis]} |' for axis, short in AXES.items()]
    lines += ['', '## 总数回归', '', '| method | eval_seed | successes | trials | success rate |', '|---|---:|---:|---:|---:|']
    lines += [f'| {r["method"]} | {r["evaluation_seed"]} | {r["successes"]} | {r["N"]} | {100*r["successes"]/r["N"]:.3f}% |' for r in sources]
    lines += ['', '## 来源与限制', '',
              '- 直接读取逐配置 *_results.json，未从任务边际与扰动轴边际推测交叉计数。所有组加总与此前完整报告的 overall / suite / original_task / axis / axis_suite 一致。',
              '- 本文件是分组计数，不是逐 rollout 配对四格表；不能单凭此表计算 exact McNemar 或判断哪些具体失败被另一方法修复。',
              '- Grounding-only eval44 曾中断，保留原 9,534 条，修复私有 evaluator 的环境构造后补齐剩余 496 条；不是按成功结果择优重试。详见 source_manifest 中 repair_manifest。不能声称全部历史 evaluator 代码字节完全相同。',
              '- 当前校验覆盖日志身份与计数，不新增历史 simulator 二进制或初始 RGB 一致性认证。', '',
              '## 复现（仅 CPU）', '', '在项目根目录运行，输出目录必须为空或不存在：', '', '```bash',
              'PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH=. \\',
              '  /data/user/mask3dimagewam/.target3d_venv/bin/python \\',
              '  scripts/analysis/export_libero_plus_effect_grounding_records_20260924.py \\',
              '  --output /path/to/new/output', '```', '',
              '验证见 validation_report.json；只新增独立导出文件，没有修改历史结果、训练或评测配置。', '']
    (output/'README.md').write_text('\n'.join(lines))
    print(json.dumps(validation, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=DEFAULT_REPORT)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    export(args.report, args.output)
