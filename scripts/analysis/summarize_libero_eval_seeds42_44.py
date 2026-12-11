"""Summarize the completed five-arm paper-matched evaluations, without rollouts."""
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path('/data/user/gae_wam/ImageWAM/runs')
OUT = ROOT / 'artifacts/reports/libero_completed_seeds42_43_44_20260906'
ARMS = {
    'imagewam': ('ImageWAM', 'libero-imagewam-paper-repro-e10-seed42-r1'),
    'directalign': ('DirectAlign', 'libero-geoeffect-direct-paper-matched-e10-lw0p02-seed42-r1'),
    'only2d': ('2D-only', 'libero-geoeffect-2d-paper-matched-e10-lw0p02-seed42-r2'),
    '2d3d': ('2D+3D', 'libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1'),
    'full-state-align': ('FullAlign', 'libero-full-state-align-paper-matched-e10-lw0p02-seed42-r1'),
}
SEED42 = {
    ('LIBERO', 'imagewam'): ('libero_imagewam_paper_repro_full40', 'libero-imagewam-paper-repro-e10-seed42-full40-t0-24-r1-imagewam-paper-repro'),
    ('LIBERO', 'directalign'): ('libero_geoeffect_paper_matched_full40', 'libero-geoeffect-direct-paper-e10-seed42-full40-t0-24-r1-geoeffect'),
    ('LIBERO', 'only2d'): ('libero_geoeffect_paper_matched_full40', 'libero-geoeffect-2d-paper-e10-seed42-full40-t0-24-r1-geoeffect'),
    ('LIBERO', '2d3d'): ('libero_geoeffect_paper_matched_full40', 'libero-geoeffect-paper-e10-seed42-full40-t0-24-r2-geoeffect'),
    ('LIBERO', 'full-state-align'): ('libero_full_state_alignment_paper_matched_full40', 'libero-full-state-align-paper-e10-seed42-full40-t0-24-r1-full-state-align'),
    ('LIBERO-Plus', 'imagewam'): ('libero_plus_imagewam_paper_repro_full10030', 'libero-plus-imagewam-paper-repro-e10-seed42-full10030-r1-imagewam-paper-repro'),
    ('LIBERO-Plus', 'directalign'): ('libero_plus_fourway_eval_seed42_full10030', 'libero-plus-fourway-eval-seed42-full10030-r1-directalign'),
    ('LIBERO-Plus', 'only2d'): ('libero_plus_geoeffect_paper_matched_full10030', 'libero-plus-geoeffect-2d-paper-e10-seed42-full10030-r1-geoeffect'),
    ('LIBERO-Plus', '2d3d'): ('libero_plus_geoeffect_paper_matched_full10030', 'libero-plus-geoeffect-paper-e10-seed42-full10030-r1-geoeffect'),
    ('LIBERO-Plus', 'full-state-align'): ('libero_plus_full_state_alignment_paper_matched_full10030', 'libero-plus-full-state-align-paper-e10-seed42-full10030-r1-full-state-align'),
}


def read(path):
    return json.loads(path.read_text())


def result_root(benchmark, seed, arm):
    if seed == 42:
        parent, eval_id = SEED42[benchmark, arm]
    else:
        prefix = 'libero_plus' if benchmark == 'LIBERO-Plus' else 'libero'
        suffix = 'full10030' if benchmark == 'LIBERO-Plus' else 'full40'
        parent = f'{prefix}_fourway_eval_seed{seed}_{suffix}'
        pair = f'{prefix.replace("_", "-")}-fourway-eval-seed{seed}-{suffix}'
        eval_id = f'{pair}{"" if benchmark == "LIBERO-Plus" else "-t0-24"}-r1-{arm}'
    return ROOT / 'evaluate_results' / parent / ARMS[arm][1] / eval_id


def main():
    classification = read(ROOT / 'third_party/LIBERO-plus/libero/libero/benchmark/task_classification.json')
    labels = {(suite, int(r['id'])-1): r for suite, rows in classification.items() for r in rows}
    records = {}
    for benchmark in ('LIBERO', 'LIBERO-Plus'):
        n, tasks, trials = (1000, 40, 25) if benchmark == 'LIBERO' else (10030, 10030, 1)
        for seed in (42, 43, 44):
            for arm, (name, run_id) in ARMS.items():
                root = result_root(benchmark, seed, arm)
                if not (root / 'summary.json').is_file():
                    continue
                data = read(root / 'summary.json')
                assert not data.get('failed_tasks'), root
                config = yaml.safe_load((root / 'manager_config.yaml').read_text())
                assert config['seed'] == seed, root
                assert Path(data['ckpt']).resolve() == (RUNS / run_id / 'checkpoints/weights/step_034720.pt').resolve(), root
                assert len(data['task_results']) == tasks, root
                groups = {kind: defaultdict(lambda: [0, 0]) for kind in ('suite', 'category', 'difficulty')}
                success = total = 0
                for task_key, row in data['task_results'].items():
                    suite, task_id = task_key.rsplit('_', 1)
                    s, t = int(row['successes']), int(row['total_episodes'])
                    assert t == trials and 0 <= s <= t, (root, task_key)
                    success += s
                    total += t
                    scopes = [('suite', suite)]
                    if benchmark == 'LIBERO-Plus':
                        label = labels[suite, int(task_id)]
                        scopes += [('category', label['category']), ('difficulty', str(label['difficulty_level']) if label['difficulty_level'] is not None else 'unlabelled')]
                    for kind, key in scopes:
                        groups[kind][key][0] += s
                        groups[kind][key][1] += t
                assert total == n, root
                records[benchmark, seed, arm] = dict(success=success, total=total, rate=100*success/total, groups=groups, source=str(root/'summary.json'))

    lines = ['# Seed 42 / 43 / 44 已完成评测汇总', '',
             f'快照时间：{datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}。仅收录完整 summary，并核对实际 checkpoint、manager 的 evaluation seed、任务数和 rollout 数。', '',
             '## 口径', '',
             '- 本表覆盖主线五种方法；均采用训练 seed 42 的 paper-matched 最终 step 34720。42/43/44 是测评随机种子，不是三次独立训练。',
             '- ImageWAM 统一为自行按论文设置训练的基线，不混入旧 release baseline 或 V3 试验分支。',
             '- 标准 LIBERO：40 任务 × 25 次 = 1,000 条/模型/seed；LIBERO-Plus：10,030 官方任务 × 1 次。',
             '- “—”表示没有完整结果，不表示成功率为零。FullAlign seed 42 的旧报告误用了 GeoEffect 标题，本表按 checkpoint 修正归类；不修改旧报告。',
             '- 分项从原始 summary 与官方 task_classification.json 重新汇总；不沿用旧通用报告中将 suite 后缀误当扰动轴的 object/standard 分组。', '']

    def table(headers, rows):
        lines.extend(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---']*len(headers)) + ' |'])
        lines.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)
        lines.append('')

    for benchmark in ('LIBERO-Plus', 'LIBERO'):
        lines += [f'## {benchmark} 总体成功率', '']
        table(['测评 seed'] + [v[0] for v in ARMS.values()], [
            [seed] + [f'{r["success"]}/{r["total"]} ({r["rate"]:.2f}%)' if (r := records.get((benchmark, seed, arm))) else '—' for arm in ARMS]
            for seed in (42, 43, 44)])
        lines += ['相对同 seed ImageWAM 的变化（百分点）：', '']
        table(['测评 seed'] + [ARMS[a][0] for a in list(ARMS)[1:]], [
            [seed] + [f'{records[benchmark, seed, arm]["rate"]-records[benchmark, seed, "imagewam"]["rate"]:+.2f}' if (benchmark, seed, arm) in records else '—' for arm in list(ARMS)[1:]] for seed in (42, 43, 44)])

    lines += ['## 可公平比较的描述性跨测评种子汇总', '',
              '只在每个方法都有完整结果的相同 seed 集合上比较。不得把 FullAlign 的单 seed 或其他方法的两 seed 均值，与 GeoEffect 的三 seed 均值直接排名。下列合并不提供独立训练 seed 的方差或显著性。', '']
    aggregate_rows = []
    for benchmark, seeds, arms in [('LIBERO-Plus', (42,43), tuple(ARMS)[:4]), ('LIBERO', (42,43), tuple(ARMS)[:4]), ('LIBERO-Plus', (42,43,44), ('imagewam','2d3d'))]:
        base_s = sum(records[benchmark,s,'imagewam']['success'] for s in seeds)
        total = sum(records[benchmark,s,'imagewam']['total'] for s in seeds)
        for arm in arms:
            successes = sum(records[benchmark,s,arm]['success'] for s in seeds)
            aggregate_rows.append([benchmark, '/'.join(map(str,seeds)), ARMS[arm][0], f'{successes}/{total}', f'{100*successes/total:.2f}%', f'{100*(successes-base_s)/total:+.2f}'])
    table(['Benchmark','测评 seeds','方法','成功数','成功率','vs ImageWAM（pp）'], aggregate_rows)

    lines += ['## 总体严格配对统计：方法 − ImageWAM', '',
              '复用已通过协议校验的历史配对统计；四路报告中的 ImageWAM−方法统一反转方向。CI 为各原报告的 task-bootstrap 95% CI，p 为双侧 exact McNemar，未做多重比较校正。', '']
    pair_rows, pair_sources = [], []
    for benchmark in ('LIBERO-Plus', 'LIBERO'):
        for seed in (42,43,44):
            prefix = 'libero_plus' if benchmark == 'LIBERO-Plus' else 'libero'
            multi_path = ROOT/f'artifacts/reports/{prefix}_fourway_eval_seed{seed}_paper_matched/comparison.json'
            if multi_path.exists():
                report = read(multi_path)
                assert report['status'] == 'PASS'
                pair_sources.append(str(multi_path))
                for arm in ('directalign','only2d','2d3d'):
                    p = report['pairwise'][f'imagewam_vs_{arm}']['overall']
                    assert p['on_successes'] == records[benchmark,seed,'imagewam']['success']
                    assert p['off_successes'] == records[benchmark,seed,arm]['success']
                    low, high = p['task_cluster_bootstrap_95ci_delta_pp']
                    pair_rows.append([benchmark,seed,ARMS[arm][0],f'{-p["delta_percentage_points"]:+.2f}',f'[{ -high:+.2f}, { -low:+.2f}]',f'{p["mcnemar_exact_p"]:.5g}',p['off_only_success'],p['on_only_success']])
            for arm in ('full-state-align','2d3d'):
                if (benchmark,seed,arm) not in records or (arm == '2d3d' and seed != 44):
                    continue
                suffix = ('libero_plus_full10030' if benchmark == 'LIBERO-Plus' else 'full40_t0_24') if seed == 42 else f'libero_plus_full10030_eval_seed{seed}'
                path = RUNS/ARMS[arm][1]/'evaluation'/suffix/'comparison.json'
                report = read(path)
                assert report['status'] == 'PASS'
                p = report['overall']
                assert p['on_successes'] == records[benchmark,seed,arm]['success']
                assert p['off_successes'] == records[benchmark,seed,'imagewam']['success']
                pair_sources.append(str(path))
                low, high = p['task_cluster_bootstrap_95ci_delta_pp']
                pair_rows.append([benchmark,seed,ARMS[arm][0],f'{p["delta_percentage_points"]:+.2f}',f'[{low:+.2f}, {high:+.2f}]',f'{p["mcnemar_exact_p"]:.5g}',p['on_only_success'],p['off_only_success']])
    table(['Benchmark','seed','方法','Δ pp','95% CI（pp）','p','仅方法成功','仅基线成功'],pair_rows)

    for benchmark in ('LIBERO-Plus','LIBERO'):
        for seed in (42,43,44):
            present = [a for a in ARMS if (benchmark,seed,a) in records]
            if not present:
                continue
            lines += [f'## {benchmark} seed {seed} 分项', '']
            kinds = ('category','difficulty','suite') if benchmark == 'LIBERO-Plus' else ('suite',)
            for kind in kinds:
                title = {'category':'官方七扰动轴','difficulty':'难度','suite':'Suite'}[kind]
                lines += [f'### {title}', '']
                keys = sorted(records[benchmark,seed,present[0]]['groups'][kind])
                rows=[]
                for key in keys:
                    total = records[benchmark,seed,present[0]]['groups'][kind][key][1]
                    cells=[]
                    for arm in present:
                        s,t = records[benchmark,seed,arm]['groups'][kind][key]
                        assert t == total
                        cells.append(f'{100*s/t:.2f}%')
                    rows.append([key,total]+cells)
                table([title,'条数/模型']+[ARMS[a][0] for a in present],rows)

    lines += ['## 待完成项目与结论', '',
              '- LIBERO-Plus：seed 43 FullAlign；seed 44 DirectAlign、2D-only、FullAlign 尚无完整结果。前一轮已提供这四项的串行补评测命令，本汇总不启动任务。',
              '- 标准 LIBERO：seed 43 FullAlign、seed 44 全部五路尚无完整结果；前一轮命令仅补 LIBERO-Plus，不包含这些标准评测。',
              '- LIBERO-Plus 的 2D+3D 在三个测评 seed 相对 ImageWAM 均为正向，主要重复优势是相机视角和机器人初态扰动；语言扰动三个 seed 均有回退。',
              '- 标准 LIBERO 接近饱和，现有 seed 42/43 的 2D+3D 合并仅比 ImageWAM 高 0.05 pp。FullAlign 只有 seed 42，暂不做跨 seed 稳定性结论。',
              '- 没有把三次测评当成三次独立训练，没有把不完整数据当成最终结果。', '', '## 数据来源', '']
    for (benchmark,seed,arm),r in records.items():
        lines.append(f'- [{benchmark} seed {seed} {ARMS[arm][0]}]({r["source"]})')
    lines += ['', '配对统计来源：', ''] + [f'- [{Path(p).parent.name}: {Path(p).parent.parent.name}]({p})' for p in pair_sources]
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'report_zh.md').write_text('\n'.join(lines)+'\n')
    with (OUT/'overall.csv').open('w',newline='') as handle:
        writer=csv.writer(handle)
        writer.writerow(['benchmark','evaluation_seed','training_seed','method','successes','episodes','success_rate_percent','delta_vs_imagewam_pp','summary'])
        for (benchmark,seed,arm),r in records.items():
            writer.writerow([benchmark,seed,42,ARMS[arm][0],r['success'],r['total'],r['rate'],r['rate']-records[benchmark,seed,'imagewam']['rate'],r['source']])
    print(f'Complete result sets: {len(records)}; reports: {OUT}')
    for row in aggregate_rows:
        print(row)


if __name__ == '__main__':
    main()
