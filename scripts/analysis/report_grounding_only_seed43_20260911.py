"""Completed seed43 details and seed42+43 sensitivity, using existing logs only."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from scripts.analysis.report_grounding_only_seed42_20260910 import (
    ROOT, AXIS_ZH, SUITE_ZH, AUDIT_NOTE, load_inputs, analyze, subdivisions,
)
from scripts.analysis.geoeffect_grounding_paired_20260907 import statistics, holm, write_csv

EXPECTED={'standard':{'Grounding-only':984,'2D+3D':976},
          'plus':{'Grounding-only':8118,'2D+3D':8156}}


def combined_statistics(pairs,sources):
    previous=ROOT/'artifacts/reports/grounding_only_seed42_complete_20260910'
    manifest=json.loads((previous/'source_manifest.json').read_text())
    for source in sources:
        old=next(s for s in manifest['sources'] if (s['benchmark'],s['method'])==(source['benchmark'],source['method']))
        for key in ['training_seed','checkpoint_step','recorded_checkpoint_fingerprint']:
            assert old[key]==source[key], (source['method'],key)
        assert Path(old['checkpoint']).resolve()==Path(source['checkpoint']).resolve()
    with (previous/'paired_rollouts.csv').open() as f:
        old_rows=list(csv.DictReader(f))
    for r in old_rows:
        for k in ['original_task_id','config_id','evaluation_seed','trial','M','C']:
            r[k]=int(r[k])
        assert r['evaluation_seed']==42
    all_rows=old_rows+pairs
    output=[]
    for benchmark in EXPECTED:
        selected=[r for r in all_rows if r['benchmark']==benchmark]
        local=[]
        for scope,group,subset in subdivisions(selected):
            stat=statistics(subset)
            local.append(dict(benchmark=benchmark,scope=scope,group=group,evaluation_seeds='42+43',
                              M_method='2D+3D',C_method='Grounding-only',**stat,
                              M_percent=100*stat['M_success']/stat['N'],C_percent=100*stat['C_success']/stat['N'],
                              holm_p=None))
        assert local[0]['clusters']==40
        assert local[0]['N']==(2000 if benchmark=='standard' else 20060)
        if benchmark=='plus':
            axes=[r for r in local if r['scope']=='axis']
            for r,p in zip(axes,holm([r['mcnemar_exact_p'] for r in axes])):
                r['holm_p']=p
        output.extend(local)
    return output


def table(rows):
    lines=['| 分项 | N | Grounding-only 成功数/率 | 2D+3D 成功数/率 | Δ pp | 原始任务cluster 95% CI | exact p | Holm p |',
           '|---|---:|---:|---:|---:|---|---:|---:|']
    for r in rows:
        name=AXIS_ZH.get(r['group'],SUITE_ZH.get(r['group'],r['group']))
        hp='—' if r['holm_p'] is None else f"{r['holm_p']:.6g}"
        lines.append(f"| {name} | {r['N']} | {r['C_success']} / {r['C_percent']:.2f}% | {r['M_success']} / {r['M_percent']:.2f}% | {r['delta_pp']:+.3f} | [{r['ci_low_pp']:+.3f}, {r['ci_high_pp']:+.3f}] | {r['mcnemar_exact_p']:.6g} | {hp} |")
    return lines+['']


def render(results,combined,contributions,rerun):
    overall=next(r for r in results if r['benchmark']=='plus' and r['scope']=='overall')
    camera=next(r for r in results if r['scope']=='axis' and r['group']=='Camera Viewpoints')
    lines=['# Grounding-only evaluation seed43 详细报告','',
           'M=完整2D+3D，C=Grounding-only；所有差值均为 M−C。固定同一training seed42的各自最终step034720。',
           '主要表只用evaluation seed43；另附42+43合并分析，不混seed44。',
           '日志初态、指令、perturbation与推理设置逐条一致；历史模拟器二进制/完整评测源码/未记录重试处理仍未完全核实。',
           '**统计属于log-matched、以共同历史协议成立为前提的分析，不将其无条件称为严格配对认证。**','',
           'CI：按suite分层，对40个original task有放回抽样；20,000次，bootstrap_seed=20260907，pooled/micro指标。',
           '合并seed时，同一original task仍只有一个cluster，overall为40 clusters，不是80个task×seed。',
           'McNemar为rollout级双侧exact检验，不处理同task相关性。每组七轴单独为一个探索性Holm family；未校正overall/suite/difficulty。',
           '各CI是逐项95%区间，不是同时置信区间。所有轴和负向项均保留。','',
           '## 核心数值','',
           f"- Plus：完整方法 {overall['M_percent']:.2f}% vs Grounding-only {overall['C_percent']:.2f}%，Δ={overall['delta_pp']:+.3f}pp；cluster CI=[{overall['ci_low_pp']:+.3f},{overall['ci_high_pp']:+.3f}]pp，exact p={overall['mcnemar_exact_p']:.6g}。",
           f"- 相机视角：Δ={camera['delta_pp']:+.3f}pp，cluster CI=[{camera['ci_low_pp']:+.3f},{camera['ci_high_pp']:+.3f}]pp，raw p={camera['mcnemar_exact_p']:.6g}，七轴Holm p={camera['holm_p']:.6g}。",
           '- 是否有额外agreement价值，应按效应量、task-cluster CI、跨evaluation seed方向共同解释，不能把rollout级p当作独立训练重复。','']
    for benchmark in EXPECTED:
        for scope in ['overall','axis','suite','difficulty']:
            subset=[r for r in results if r['benchmark']==benchmark and r['scope']==scope]
            if subset:
                lines += [f'## seed43 / {benchmark} / {scope}','']+table(subset)
    lines += ['## seed43 日志配对四格表','',
              '| Benchmark | n11 两者成功 | n10 仅完整方法成功 | n01 仅Grounding-only成功 | n00 两者失败 |',
              '|---|---:|---:|---:|---:|']
    for r in results:
        if r['scope']=='overall':
            lines.append(f"| {r['benchmark']} | {r['n11']} | {r['n10']} | {r['n01']} | {r['n00']} |")
    lines += ['','## seed43 原始任务贡献','']
    for benchmark in EXPECTED:
        tasks=[r for r in contributions if r['benchmark']==benchmark and r['axis']=='overall']
        signs=Counter('正向' if r['net_delta']>0 else '负向' if r['net_delta']<0 else '持平' for r in tasks)
        lines.append(f'- {benchmark}：'+', '.join(f'{k}{signs[k]}' for k in ['正向','负向','持平']))
        for label,ordered in [('最大正向',sorted(tasks,key=lambda r:-r['net_delta'])[:5]),
                              ('最大负向',sorted(tasks,key=lambda r:r['net_delta'])[:5])]:
            lines.append(f'  - {label}：'+'；'.join(f"{r['suite']}/{r['original_task_id']} {r['original_task_name']} {r['net_delta']:+d}" for r in ordered))
    lines += ['','## 42+43 合并（固定checkpoint的重复评测）','']
    for benchmark in EXPECTED:
        for scope in ['overall','axis']:
            subset=[r for r in combined if r['benchmark']==benchmark and r['scope']==scope]
            if subset:
                lines += [f'### {benchmark} / {scope}','']+table(subset)
    lines += ['## Standard 后续重跑不覆盖旧结果','',
              f"主比较沿用Grounding-only启动时固定的历史seed43 reference：976/1000。后来单独重跑也是 {rerun['successes']}/1000；两个结果各自保留，不选择较好的run，也不按相同边际数假定逐rollout完全相同。",'',
              '## 限制与复现','',
              '- Plus总体为微平均：8118/10030=80.9372%；终端四suite宏平均81.0647%不是论文主指标。',
              '- 没有独立training-seed方差估计；42/43只是固定模型的不同evaluation seeds。',
              '- 七轴/难度/任务分解均为post-hoc探索，不能声称预注册或所有扰动普遍改善。',
              '- rollout时长含任务长度、失败与调度开销，不据此比较网络推理速度。',
              '- 不新增rollout、不更换checkpoint、不改teacher或训练权重。GT修复是独立工作，未用这些统计调参。','',
              '复现：`CUDA_VISIBLE_DEVICES="" PYTHONPATH=.:src /data/user/mask3dimagewam/.target3d_venv/bin/python scripts/analysis/report_grounding_only_seed43_20260911.py --output <新目录>`。','',
              '## English paragraph','',
              f"At fixed final checkpoints (training seed 42), evaluation seed 43 yields {overall['M_percent']:.2f}% for the full 2D+3D method versus {overall['C_percent']:.2f}% for Grounding-only on LIBERO-Plus (a descriptive difference of {overall['delta_pp']:+.2f} pp). The suite-stratified original-task bootstrap interval is [{overall['ci_low_pp']:+.2f}, {overall['ci_high_pp']:+.2f}] pp, with a supplementary rollout-level exact McNemar p-value of {overall['mcnemar_exact_p']:.4g}. The post-hoc camera-viewpoint difference is {camera['delta_pp']:+.2f} pp (task-cluster CI [{camera['ci_low_pp']:+.2f}, {camera['ci_high_pp']:+.2f}] pp; seven-axis Holm-adjusted p={camera['holm_p']:.4g}). A targeted viewpoint advantage should not be interpreted as universal perturbation robustness. Multiple evaluation seeds reuse fixed checkpoints and do not estimate independent training-seed variance. Statistical tests are conditional on the shared historical protocol; logged rollout identities match, but historical simulator/evaluator provenance is not fully verified.",'']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    out=parser.parse_args().output
    if out.exists():raise FileExistsError(out)
    arms,sources,completion=load_inputs(43,EXPECTED)
    results,pairs,contributions=analyze(arms,completion,43)
    combined=combined_statistics(pairs,sources)
    rerun=json.loads((ROOT/'evaluate_results/libero_2d3d_seed43_rerun_20260909_r1/completion_audit.json').read_text())
    assert rerun['complete'] and not rerun['errors']
    out.mkdir(parents=True)
    for name,rows in [('paired_statistics',results),('paired_rollouts',pairs),
                      ('per_task_contributions',contributions),('combined42_43_statistics',combined)]:
        write_csv(out/f'{name}.csv',rows)
    (out/'paired_statistics.json').write_text(json.dumps(results,indent=2)+'\n')
    (out/'combined42_43_statistics.json').write_text(json.dumps(combined,indent=2)+'\n')
    (out/'source_manifest.json').write_text(json.dumps(dict(sources=sources,
        bootstrap_seed=20260907,bootstrap_samples=20000,clusters='suite,original_task_id; 40 overall even across seeds',
        pairing_status=AUDIT_NOTE,counts_reconciled_with_completion_audits=True,standard_rerun_kept_separately=rerun),indent=2)+'\n')
    (out/'README.md').write_text(render(results,combined,contributions,rerun))
    for r in results:
        print(json.dumps(r,ensure_ascii=False),flush=True)
    print(f'Report: {out}/README.md',flush=True)


if __name__=='__main__':
    main()
