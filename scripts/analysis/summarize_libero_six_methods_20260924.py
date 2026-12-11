"""Offline, complete six-method LIBERO report."""
import argparse
import ast
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics

import yaml

from scripts.analysis.compare_libero_plus_geoeffect_pair import _classification
from scripts.analysis.compare_target3d_paired_eval import _load_results, _read_success_vector
from scripts.analysis.summarize_libero_three_seeds_20260909 import METHODS as OLD_METHODS, SUITES, AXES

ROOT = Path(__file__).resolve().parents[2]
METHODS = {m: OLD_METHODS['2D+3D' if m == 'EffectWAM' else m] for m in
           ('ImageWAM', 'EffectWAM', 'Grounding-only', 'DirectAlign', 'FullAlign', '2D-only')}
SEEDS = (42, 43, 44)
BENCHMARKS = ('LIBERO', 'LIBERO-Plus')
AXIS_ZH = dict(zip(AXES, ('背景纹理', '相机视角', '语言指令', '光照条件', '物体布局', '机器人初态', '传感器噪声')))
SUITE_ZH = dict(zip(SUITES, ('Spatial', 'Object', 'Goal', 'Long / LIBERO-10')))
RUN_DESCRIPTION = {
    'ImageWAM': '原始ImageWAM基线；无geometric effect监督',
    'EffectWAM': '当前完整2D+3D / GeoEffect V1主方法',
    'Grounding-only': '完整2D+3D去掉explicit agreement；保留双侧geometric grounding',
    'DirectAlign': '一般直接跨分支对齐消融；不是FullAlign',
    'FullAlign': 'Full-state alignment消融；不是主方法或Grounding-only',
    '2D-only': '仅二维geometric teacher消融，正式r2',
}


def discover():
    old = json.loads((ROOT/'artifacts/reports/libero_three_seeds_20260909/source_manifest.json').read_text())['results']
    sources = {}
    expected = {}
    reverse = {run: method for method, run in METHODS.items()}
    def add(key, path):
        if key in sources and not sources[key].samefile(path):
            raise ValueError(f'Ambiguous result, no best-result selection: {key}: {sources[key]} / {path}')
        sources[key] = path
    for r in old:
        method = 'EffectWAM' if r['method'] == '2D+3D' else r['method']
        key = r['benchmark'], r['evaluation_seed'], method
        add(key, Path(r['summary']))
        expected[key] = r['raw_successes']
    for p in sorted((ROOT/'evaluate_results').glob('libero_*/*/*/summary.json')):
        if p.parent.parent.name not in reverse or 'fourway_eval_seed' not in p.parts[-4]:
            continue
        seed = int(yaml.safe_load((p.parent/'manager_config.yaml').read_text())['seed'])
        if seed in SEEDS:
            benchmark = 'LIBERO-Plus' if p.parts[-4].startswith('libero_plus_') else 'LIBERO'
            add((benchmark, seed, reverse[p.parent.parent.name]), p)
    for seed in SEEDS:
        for benchmark, short in zip(BENCHMARKS, ('standard','plus')):
            case = ROOT/f'evaluate_results/grounding_only_eval_seeds42_43_44_v1/seed{seed}/{short}'
            spec = json.loads((case/'launch_manifest.json').read_text())['spec']
            audit = json.loads((case/'completion_audit.json').read_text())
            assert audit['complete'] and not audit['errors']
            key = benchmark, seed, 'Grounding-only'
            add(key, Path(spec['result_dir'])/'summary.json')
            expected[key] = audit['successes']
    required = {(b,s,m) for b in BENCHMARKS for s in SEEDS for m in METHODS}
    assert set(sources) == required, (required-set(sources), set(sources)-required)
    return sources, expected


def original_tasks():
    path = ROOT/'third_party/LIBERO/libero/libero/benchmark/libero_suite_task_map.py'
    tree = ast.parse(path.read_text())
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and any(getattr(t,'id','') == 'libero_task_map' for t in n.targets))


def plus_labels(originals):
    labels = _classification(ROOT/'third_party/LIBERO-plus/libero/libero/benchmark/task_classification.json')
    for (suite, _), label in labels.items():
        name = label['name'].lower()
        matches = [i for i,t in enumerate(originals[suite]) if name == t.lower() or name.startswith(t.lower()+'_')]
        assert len(matches) == 1, label
        label['original_task_id'] = matches[0]
    return labels


def compact_protocol(manager, model):
    e = manager['EVALUATION']
    steps = e['num_inference_steps']
    if steps == '${eval_num_inference_steps}':
        steps = manager['eval_num_inference_steps']
    return dict(qwen_context=model['qwen_context_len'], mask_enabled=model.get('mask_enabled',False),
                action_mode=e['action_mode'], horizon=e['action_horizon'], replan=e['replan_steps'],
                denoising_steps=steps, reset_wait_steps=e['num_steps_wait'],
                binarize_gripper=e['binarize_gripper'], action_ensemble=e['use_action_ensembler'],
                future_video=e['visualize_future_video'], rollout_video=e['save_rollout_video'],
                mask_provider=e['mask_provider'], rand_device=e['rand_device'], cfg=e['text_cfg_scale'])


def collect_one(key, path, labels, historical_expected=None):
    benchmark, seed, method = key
    summary = json.loads(path.read_text())
    manager = yaml.safe_load((path.parent/'manager_config.yaml').read_text())
    model = yaml.safe_load((path.parent/'model_overrides.yaml').read_text())
    checkpoint = Path(summary['ckpt'])
    train = yaml.safe_load((checkpoint.parents[2]/'config.yaml').read_text())
    assert checkpoint.name == 'step_034720.pt' and checkpoint.parents[2].name == METHODS[method]
    assert manager['seed'] == seed and train['seed'] == 42
    assert model['qwen_context_len'] == train['model']['qwen_context_len'] == 512
    assert not model.get('mask_enabled',False) and not train['model'].get('mask_enabled',False)
    raw = _load_results(path.parent)
    keys = set(labels) if benchmark == 'LIBERO-Plus' else {(s,t) for s in SUITES for t in range(10)}
    assert set(raw) == keys
    assert set(summary['task_results']) == {f'{s}_{t}' for s,t in keys}
    groups = defaultdict(lambda: [0,0])
    fingerprints = set()
    result_protocols = set()
    trials = [0] if benchmark == 'LIBERO-Plus' else list(range(25))
    for (suite, task), record in raw.items():
        assert record['evaluation_seed'] == seed and record['trial_ids'] == trials
        assert record['total_episodes'] == len(trials)
        for field in ('success_episodes','failure_episodes'):
            assert len(record[field]) == len(set(record[field]))
        vector = _read_success_vector(record, trials)
        s,n = sum(vector),len(vector)
        sr = summary['task_results'][f'{suite}_{task}']
        assert sr['successes'] == s and sr['total_episodes'] == n
        fingerprints.add(record['checkpoint_fingerprint'])
        result_protocols.add((record['action_horizon'],record['replan_steps'],record['action_mode'],record['mask_provider']))
        oid = labels[suite,task]['original_task_id'] if benchmark == 'LIBERO-Plus' else task
        group_keys = [('overall','overall'),('suite',suite),('original_task',f'{suite}/{oid:02d}')]
        if benchmark == 'LIBERO-Plus':
            label = labels[suite,task]
            group_keys += [('axis',label['category']),('difficulty',label['difficulty']),
                           ('axis_suite',label['category']+' | '+suite),
                           ('axis_difficulty',label['category']+' | '+label['difficulty'])]
        for g in group_keys:
            groups[g][0]+=s;groups[g][1]+=n
    assert len(fingerprints) == 1
    assert result_protocols == {(16,12,'baseline','none')}
    s,n = groups['overall','overall']
    assert n == (10030 if benchmark == 'LIBERO-Plus' else 1000)
    if historical_expected is not None:
        assert s == historical_expected, (key, s, historical_expected)
    for suite in SUITES:
        ss = summary['suite_stats'][suite]
        assert groups['suite',suite] == [ss['total_successes'],ss['total_trials']]
        if benchmark == 'LIBERO': assert ss['total_trials'] == 250
    if benchmark == 'LIBERO-Plus':
        assert {g[1]: v[1] for g,v in groups.items() if g[0]=='axis'} == AXES
    macro = sum(100*groups['suite',s][0]/groups['suite',s][1] for s in SUITES)/4
    assert abs(macro-summary['overall']['average_success_rate']) < 1e-8
    for scope in {g[0] for g in groups}:
        assert sum(v[0] for g,v in groups.items() if g[0]==scope) == s
        assert sum(v[1] for g,v in groups.items() if g[0]==scope) == n
    source = dict(benchmark=benchmark,evaluation_seed=seed,method=method,training_seed=42,
                  training_run=str(checkpoint.parents[2]),checkpoint=str(checkpoint),checkpoint_step=34720,
                  recorded_checkpoint_fingerprint=next(iter(fingerprints)),summary=str(path),
                  manager_config=str(path.parent/'manager_config.yaml'),train_config=str(checkpoint.parents[2]/'config.yaml'),
                  protocol=compact_protocol(manager,model),successes=s,N=n,raw_result_files=len(raw),
                  suite_macro_percent=macro,mask_enabled=False)
    print(f'PASS {benchmark} eval{seed} {method}: {s}/{n}',flush=True)
    return key,groups,source


def cell(s,n):
    return f'{100*s/n:.3f}% ({s}/{n})'


def get_total(data,b,seeds,m,scope='overall',group='overall'):
    vals = [data[b,s,m][scope,group] for s in seeds]
    return sum(x[0] for x in vals),sum(x[1] for x in vals)


def matrix(data,b,seeds,scope,groups,label=lambda x:x):
    lines=['| 分项 | N/方法 | '+' | '.join(METHODS)+' |', '|---|---:|'+'---:|'*len(METHODS)]
    for g in groups:
        values=[get_total(data,b,seeds,m,scope,g) for m in METHODS]
        assert len({n for _,n in values}) == 1
        lines.append('| '+label(g).replace('|',' / ')+f' | {values[0][1]} | '+' | '.join(cell(*v) for v in values)+' |')
    return lines+['']


def render(data,sources,originals,rerun,repair):
    now=datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    lines=['# LIBERO / LIBERO-Plus 六方法完整实验结果汇总', '', f'生成时间：{now}。', '',
           '## 阅读口径', '',
           '- 六方法：ImageWAM、EffectWAM（完整2D+3D / GeoEffect V1）、Grounding-only、DirectAlign、FullAlign、2D-only。',
           '- 主表固定training seed=42，各自最终step034720；42/43/44指evaluation seeds，不是三次独立训练。',
           '- 36组正式结果全部完整：Standard每组40×25=1,000；Plus每组10,030×1=10,030。主表合计198,540次rollout；单列的授权重跑不重复计入。',
           '- 所有单元格均为成功率及成功数/分母；差值固定为EffectWAM−对照，单位pp（百分点）。',
           '- 主总体使用pooled/micro成功率；Plus四suite分母不同，summary中的suite宏平均不是此主指标。',
           '- 三eval seed合并=成功数之和/分母之和；本集合每seed分母相等，因此也等于三seed成功率均值。',
           '- 本文是描述性汇总，未新算p值/CI；不从边际成功数推断配对显著性。历史配对分析的CI/p不与本次三seed表混用。',
           '- 无新训练、模型推理、rollout、GPU作业；历史结果未改写。', '',
           '目录：总体 → Standard四suite → Plus七轴 → Plus四suite/难度 → 差值 → 40原始任务 → 轴交叉分解 → provenance与来源。','']
    for b in BENCHMARKS:
        lines += [f'## {b} 总体', '', '| 方法 | eval42 | eval43 | eval44 | 三seed合并 | eval-seed样本SD / pp |', '|---|---:|---:|---:|---:|---:|']
        for m in METHODS:
            vals=[get_total(data,b,[s],m) for s in SEEDS]
            sd=statistics.stdev(100*s/n for s,n in vals)
            lines.append(f'| {m} | '+' | '.join(cell(*v) for v in vals)+f' | {cell(*get_total(data,b,SEEDS,m))} | {sd:.3f} |')
        lines += ['', 'SD仅表示固定checkpoint在三个evaluation seeds间的离散程度，不代表训练重复方差。', '']
    scopes=[('LIBERO','suite',SUITES,'Standard LIBERO四个suite',lambda g:SUITE_ZH[g]),
            ('LIBERO-Plus','axis',list(AXES),'LIBERO-Plus七个官方扰动轴',lambda g:AXIS_ZH[g]+' / '+g),
            ('LIBERO-Plus','suite',SUITES,'LIBERO-Plus四个suite',lambda g:SUITE_ZH[g]),
            ('LIBERO-Plus','difficulty',sorted(g[1] for g in data['LIBERO-Plus',42,'ImageWAM'] if g[0]=='difficulty'),
             'LIBERO-Plus标注难度',lambda g:'未标注' if g=='unlabelled' else 'Level '+g)]
    for b,scope,groups,title,label in scopes:
        lines += [f'## {title}', '']
        if scope=='difficulty': lines += ['直接使用task_classification.json中的difficulty_level；缺失为“未标注”，不猜难度。不同轴的level不保证语义等距。','']
        for seeds in [(42,),(43,),(44,),SEEDS]:
            lines += ['### eval '+ '+'.join(map(str,seeds)), '']+matrix(data,b,seeds,scope,groups,label)
    lines += ['## EffectWAM相对各对照：总体差值', '', '| Benchmark | 对照 | eval42 Δpp | eval43 Δpp | eval44 Δpp | 合并Δpp | 合并净成功差 |', '|---|---|---:|---:|---:|---:|---:|']
    for b in BENCHMARKS:
        for m in METHODS:
            if m=='EffectWAM':continue
            cells=[]
            for seeds in [(42,),(43,),(44,),SEEDS]:
                es,n=get_total(data,b,seeds,'EffectWAM');cs,cn=get_total(data,b,seeds,m);assert n==cn
                cells.append(f'{100*(es-cs)/n:+.4f}')
            lines.append(f'| {b} | {m} | '+' | '.join(cells)+f' | {es-cs:+d} |')
    lines += ['', '## Plus七轴：EffectWAM−各对照（三eval seed合并）', '', '| 轴 | '+' | '.join(m for m in METHODS if m!='EffectWAM')+' |', '|---|'+'---:|'*5]
    for axis in AXES:
        vals=[]
        for m in METHODS:
            if m=='EffectWAM':continue
            es,n=get_total(data,'LIBERO-Plus',SEEDS,'EffectWAM','axis',axis);cs,_=get_total(data,'LIBERO-Plus',SEEDS,m,'axis',axis)
            vals.append(f'{100*(es-cs)/n:+.4f}')
        lines.append('| '+AXIS_ZH[axis]+' | '+' | '.join(vals)+' |')
    lines += ['', '## 全部40个原始任务明细', '',
              'Standard按25次/任务/seed；Plus按该原始任务下的全部扰动配置聚合，不把10,030个变体误称为10,030个原始任务。task ID为0-based。','']
    groups=[f'{s}/{t:02d}' for s in SUITES for t in range(10)]
    def task_label(g):
        suite,task=g.split('/')
        return g+' · '+originals[suite][int(task)].replace('_',' ')
    for b in BENCHMARKS:
        for seeds in [(42,),(43,),(44,),SEEDS]:
            lines += [f'### {b} / eval '+ '+'.join(map(str,seeds)), '']+matrix(data,b,seeds,'original_task',groups,task_label)
    for scope,title in [('axis_suite','Plus扰动轴 × suite'),('axis_difficulty','Plus扰动轴 × 标注难度')]:
        groups=sorted(g[1] for g in data['LIBERO-Plus',42,'ImageWAM'] if g[0]==scope)
        lines += [f'## {title}（三eval seed合并）','']+matrix(data,'LIBERO-Plus',SEEDS,scope,groups)
    lines += ['## 方法身份、训练checkpoint与共同推理设置', '', '| 方法 | 说明 | training run |', '|---|---|---|']
    for m in METHODS:lines.append(f'| {m} | {RUN_DESCRIPTION[m]} | `{METHODS[m]}` |')
    lines += ['', '所有checkpoint均为对应run的`checkpoints/weights/step_034720.pt`；本轮复用日志记录的sampled fingerprint，没有重新hash大型权重。','',
              '核对的共同推理设置：Qwen512、mask输入关闭、action-only baseline、action horizon16、replan12、denoising10、reset后等待30步、gripper二值化、无action ensemble、无未来视频生成、无rollout视频、rand_device=cpu、text CFG=1。原始manager路径逐组列于下文。','',
              '本轮不重新认证早期训练dirty代码的完整来源，也不把“同benchmark”夸大为历史模拟器二进制和全部evaluator源码完全相同。','',
              '### 必须保留的协议例外与重跑说明','',
              f"- Grounding-only Plus eval44：历史环境构造报错后做了仅限私有evaluator的constructor修复，保留{repair['original_results_preserved']}条既有结果，再补剩余配置；constructor最多{repair['constructor_sample_attempt_limit']}次采样。修复记录声明policy无重试、policy及固定初态代码不变。这是实现层面的例外，不能声称36组评测源码完全一致。",
              '- Grounding-only Standard eval44旧manifest曾写reference缺失；现在EffectWAM同seed结果已经存在。本报告使用实际完成结果，不沿用旧准备阶段状态。',
              '- EffectWAM Standard eval43主表保留原正式结果；授权重跑单列，不替换、不择优、不算作第四个seed。',
              '- 本地另外准备的training seed43/44目录目前为空；不把它们当作独立训练完成结果。旧V2/V3、短训、GT3D、Mask-ImageWAM不属于本次指定六方法主表。','',
              '### EffectWAM Standard eval43授权重跑','', '| 分项 | 主表原记录 | 授权重跑 |', '|---|---:|---:|']
    for scope,g in [('overall','overall')]+[('suite',s) for s in SUITES]:
        lines.append(f"| {SUITE_ZH.get(g,g)} | {cell(*data['LIBERO',43,'EffectWAM'][scope,g])} | {cell(*rerun[scope,g])} |")
    lines += ['', '相同总体成功数不保证逐rollout胜负相同；本次不据此合并样本。','',
              '## 来源索引（可追溯到所有原始任务结果）','',
              '每个summary同目录下`libero_*/*_results.json`是本轮读取的原始结果；原始trial IDs和成功/失败列表逐项核对。','']
    for m in METHODS:
        rr=[r for r in sources if r['method']==m]
        lines += [f'### {m}', '', f"- training run：`{rr[0]['training_run']}`", f"- checkpoint：`{rr[0]['checkpoint']}`",
                  f"- training config：`{rr[0]['train_config']}`", f"- recorded fingerprint：`{rr[0]['recorded_checkpoint_fingerprint']}`", '']
        for r in sorted(rr,key=lambda x:(x['benchmark'],x['evaluation_seed'])):
            path=r['summary'];lines.append(f"- {r['benchmark']} eval{r['evaluation_seed']}：[{path}]({path})；{r['successes']}/{r['N']}。")
        lines.append('')
    rerun_audit=ROOT/'evaluate_results/libero_2d3d_seed43_rerun_20260909_r1/completion_audit.json'
    lines += [f'- 授权重跑审计：`{rerun_audit}`。',
              f'- Grounding-only seed44修复来源：`{ROOT}/artifacts/reports/grounding_only_seed44_constructor_repair_20260914_r1/repair_manifest.json`。',
              f'- 七轴与难度分类：`{ROOT}/third_party/LIBERO-plus/libero/libero/benchmark/task_classification.json`。','',
              '## 完整性验证与统计限制','',
              '- 36组全部通过：每组任务键无重复/缺失；trial集合完整；成功/失败集合互斥且覆盖全部trial；原始计数与summary逐任务一致。',
              '- 各suite、axis、difficulty、original task及交叉分组加总均回到总体；Standard每suite每seed250，Plus七轴每seed分母1076/1599/1537/1142/1525/1550/1601，合计10030。',
              '- 每方法跨两个benchmark与三个eval seeds的training run及日志checkpoint fingerprint一致；不代表不同方法的权重相同。',
              '- 这是固定checkpoint多evaluation seed汇总，没有独立training-seed方差估计。',
              '- 各轴/难度/任务分析为post-hoc探索；所有负向项保留。差值不等于逐条修复失败数，也不自动意味着显著。',
              '- 六种方法是否严格配对须另做逐rollout初态、指令和版本核验；本文不声称完成该认证。',
              '- Plus的四suite宏平均、七轴宏平均、pooled/micro是不同指标；本文总体固定为micro，避免混用。','',
              '## 复现','', '```bash', 'cd /data/user/mask3dimagewam/maskimagewam',
              "CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \\",
              '  /data/user/mask3dimagewam/.target3d_venv/bin/python \\',
              '  scripts/analysis/summarize_libero_six_methods_20260924.py \\',
              '  --output artifacts/reports/libero_six_methods_reproduction', '```','',
              '输出目录必须尚不存在；CPU最多2个读取线程。MD包含完整表格，下载此单文件即可阅读。']
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    sources,expected=discover();originals=original_tasks();labels=plus_labels(originals)
    data={};manifest=[]
    jobs=sorted(sources)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(collect_one,key,sources[key],labels,expected.get(key)) for key in jobs]
        for future in futures:
            key,groups,source=future.result();data[key]=groups;manifest.append(source)
    protocols={json.dumps(r['protocol'],sort_keys=True) for r in manifest}
    assert len(protocols)==1, 'Common policy inference settings differ'
    for method in METHODS:
        selected=[r for r in manifest if r['method']==method]
        assert len({(Path(r['training_run']).name,r['recorded_checkpoint_fingerprint']) for r in selected})==1
    audit=json.loads((ROOT/'evaluate_results/libero_2d3d_seed43_rerun_20260909_r1/completion_audit.json').read_text())
    assert audit['complete'] and not audit['errors']
    _,rerun,rerun_source=collect_one(('LIBERO',43,'EffectWAM'),Path(audit['result_dir'])/'summary.json',labels,audit['successes'])
    repair=json.loads((ROOT/'artifacts/reports/grounding_only_seed44_constructor_repair_20260914_r1/repair_manifest.json').read_text())
    args.output.mkdir(parents=True)
    md=render(data,manifest,originals,rerun,repair)
    (args.output/'LIBERO_LIBERO_Plus_六方法完整结果.md').write_text(md)
    (args.output/'source_manifest.json').write_text(json.dumps(dict(results=manifest,rerun_excluded_from_main=rerun_source,
        constructor_repair=repair,classification=str(ROOT/'third_party/LIBERO-plus/libero/libero/benchmark/task_classification.json')),ensure_ascii=False,indent=2)+'\n')
    table=[]
    for (b,s,m),groups in sorted(data.items()):
        for (scope,group),(success,n) in sorted(groups.items()):
            table.append(dict(benchmark=b,evaluation_seed=s,training_seed=42,method=m,scope=scope,group=group,successes=success,N=n,percent=100*success/n))
    with (args.output/'all_statistics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    validation=dict(passed=True,main_result_groups=len(data),main_rollouts=sum(r['N'] for r in manifest),
        raw_task_result_files=sum(r['raw_result_files'] for r in manifest),rerun_rollouts_separate=1000,
        all_marginals_and_subgroups_reconciled=True,policy_inference_protocol_identical=True,
        historical_evaluator_versions_fully_identical=False,constructor_repair_disclosed=True,
        no_new_rollouts=True,no_model_inference=True,no_training=True)
    (args.output/'validation_report.json').write_text(json.dumps(validation,indent=2)+'\n')
    print(json.dumps(validation,indent=2),flush=True)
    print(args.output/'LIBERO_LIBERO_Plus_六方法完整结果.md',flush=True)


if __name__=='__main__':main()
