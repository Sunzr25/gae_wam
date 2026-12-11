"""CPU-only descriptive analysis of completed E3/I1 full30k eval-seed42 results."""
import argparse
import ast
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from robotwin_motion_group_projection import motion_group, validate_rows


BASE = Path('/data/user/mask3dimagewam/runs')
GROUPS = {
    'grasp_pose': ('抓取、抬升与朝向调整', '''adjust_bottle grab_roller lift_pot
        pick_diverse_bottles pick_dual_bottles rotate_qrcode'''.split()),
    'transport_place': ('搬运、放置与收纳（含复合操作）', '''hanging_mug move_can_pot
        move_pillbottle_pad move_playingcard_away move_stapler_pad place_a2b_left
        place_a2b_right place_bread_basket place_bread_skillet place_burger_fries
        place_can_basket place_cans_plasticbox place_container_plate place_dual_shoes
        place_empty_cup place_fan place_mouse_pad place_object_basket place_object_scale
        place_object_stand place_phone_stand place_shoe put_bottles_dustbin
        put_object_cabinet'''.split()),
    'stack_rank': ('堆叠与排序', '''blocks_ranking_rgb blocks_ranking_size
        stack_blocks_three stack_blocks_two stack_bowls_three stack_bowls_two'''.split()),
    'handover': ('显式双臂交接', ['handover_block', 'handover_mic']),
    'shake': ('摇瓶任务（成功判据仅抬升高度）', ['shake_bottle', 'shake_bottle_horizontally']),
    'pour': ('倾倒垃圾', ['dump_bin_bigbin']),
    'tool': ('工具操作／工具-目标对位', ['beat_block_hammer', 'stamp_seal', 'scan_object']),
    'contact': ('原位按压／接触', ['click_alarmclock', 'click_bell', 'press_stapler']),
    'articulated': ('关节物体开合／拨动', ['open_laptop', 'open_microwave', 'turn_switch']),
}
MOTION_LABELS = {
    'movable_target': '可搬动物体主目标（44任务；不等于所有任务都需大位移）',
    'static_contact': '原位接触（3任务）',
    'fixed_base_articulated': '固定基座关节物体（3任务）',
}
LIMITATIONS = [
    '事后任务语义分组，不是官方分类或预注册分析；类别依据冻结任务代码，而非按胜负分组。',
    '每个方法仅一个训练seed42、一个评测seed42；不能估计独立训练seed方差。',
    '相同任务及名义评测seed，但历史expert-admission并非固定配对场景；这里只做同任务描述比较，不做paired推断。',
    '保留历史evaluator已知clutter-reset限制；数值只代表本地记录的这套协议。',
    '分组互斥但真实技能可重叠：挂杯含交接、入柜含开抽屉、入篮任务可能还要求提篮；不将同一任务重复计数。',
    '成功标志来自实际check_success；摇瓶仅判瓶子高度，不能据此声称完整摇动轨迹更好。',
    '任务时限只是预设控制步预算，不是实测动作序列长度；不能以此证明长时序因果机制。',
    '净成功差是两组边际计数相减，不是已逐条证实修复的失败数；未做显著性检验。',
]


def taxonomy():
    mapping = {}
    for group, (_, tasks) in GROUPS.items():
        for task in tasks:
            if task in mapping:
                raise ValueError(f'Duplicate category: {task}')
            mapping[task] = group
    if len(mapping) != 50:
        raise ValueError('Taxonomy must cover exactly 50 tasks')
    return mapping


def packet(method, shard, phase):
    if shard == 4 and phase == 'random':
        return BASE / f'robotwin-{method}-shard4-random-recovery-20260922-r1/evaluation'
    return BASE / f'robotwin-{method}-full30k-eval-seed42-4x8gpu-20260921-r1/shard{shard}/evaluation'


def collect():
    mapping = taxonomy()
    raw, sources, evidence, limits = {}, [], {}, {}
    protocol = None
    task_code = {}
    for method in ('e3', 'i1'):
        raw[method] = {}
        ckpt = None
        for phase in ('clean', 'random'):
            raw[method][phase] = {}
            for shard in range(1, 5):
                root = packet(method, shard, phase)
                manifest = json.loads((root / 'manifest.json').read_text())
                assert manifest['training_seed'] == manifest['evaluation_seed'] == 42
                assert manifest['source']['step'] == 30000
                assert manifest['episodes_per_task'][phase] == 100
                if ckpt is None:
                    ckpt = manifest['source']['checkpoint']
                assert ckpt == manifest['source']['checkpoint']
                shared = {k: manifest[k] for k in ('inference', 'seed_protocol', 'simulator_vendor_commit', 'source_bundle')}
                if protocol is None:
                    protocol = shared
                assert protocol == shared
                result = Path(manifest['result_dirs'][phase])
                assert 'manager finished successfully' in (root / f'manager_{phase}.log').read_text()
                assert not (result / 'failed_tasks.txt').read_text().strip()
                if shard == 4 and phase == 'random':
                    assert manifest['recovery']['source']['original_random_completed_episodes'] == 0
                    old = BASE / f'robotwin-{method}-full30k-eval-seed42-4x8gpu-20260921-r1/shard4/evaluation'
                    old_result = Path(json.loads((old/'manifest.json').read_text())['result_dirs']['random'])
                    assert all(not f.read_text().strip() for f in old_result.glob('*/episode_end_states.jsonl'))
                source = dict(method=method, phase=phase, shard=shard,
                              manifest=str(root/'manifest.json'), checkpoint=ckpt,
                              training_seed=42, evaluation_seed=42, checkpoint_step=30000,
                              recovery=manifest.get('recovery'), records=[])
                assert {f.parent.name for f in result.glob('*/episode_end_states.jsonl')} == set(manifest['tasks'])
                for task in manifest['tasks']:
                    path = result / task / 'episode_end_states.jsonl'
                    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
                    validate_rows(rows, path)
                    assert len(rows) == 100 and task not in raw[method][phase]
                    assert all(isinstance(r['instruction'], str) and r['instruction'] for r in rows)
                    raw[method][phase][task] = rows
                    source['records'].append(str(path))
                    limit = manifest['task_step_limits'][task]
                    assert limits.setdefault(task, limit) == limit
                    code_path = root / 'code/third_party/RoboTwin/envs' / f'{task}.py'
                    code = code_path.read_text()
                    if task not in task_code:
                        task_code[task] = code
                        nodes = [n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.FunctionDef)
                                 and n.name in ('play_once', 'check_success')]
                        evidence[task] = dict(source=str(code_path), group=mapping[task],
                            functions={n.name: dict(line=n.lineno, text=ast.get_source_segment(code, n)) for n in nodes})
                    assert task_code[task] == code, f'Task logic differs: {method}/{phase}/{task}'
                sources.append(source)
            assert set(raw[method][phase]) == set(mapping)
    rows, identity = [], []
    for task in sorted(mapping):
        row = dict(task=task, category=mapping[task], category_zh=GROUPS[mapping[task]][0],
                   motion_group=motion_group(task), step_limit=limits[task],
                   step_budget_group=('400' if limits[task] == 400 else '500-700' if limits[task] <= 700 else '800-1700'))
        for phase in ('clean', 'random'):
            for method in ('e3', 'i1'):
                row[f'{method}_{phase}_success'] = sum(r['success'] for r in raw[method][phase][task])
            row[f'{phase}_delta_pp'] = row[f'e3_{phase}_success'] - row[f'i1_{phase}_success']
            e = raw['e3'][phase][task]; i = raw['i1'][phase][task]
            ek = [(r['seed'], r['instruction']) for r in e]
            ik = [(r['seed'], r['instruction']) for r in i]
            identity.append(dict(task=task, phase=phase, same_seed_sequence=[r['seed'] for r in e] == [r['seed'] for r in i],
                                 same_seed_instruction_sequence=ek == ik, shared_seed_instruction_pairs=len(set(ek) & set(ik))))
        row['average_delta_pp'] = (row['clean_delta_pp'] + row['random_delta_pp']) / 2
        rows.append(row)
    return rows, sources, evidence, identity, protocol


def aggregate(rows, phase):
    phases = ('clean', 'random') if phase == 'average' else (phase,)
    n = 100 * len(rows) * len(phases)
    e = sum(r[f'e3_{p}_success'] for r in rows for p in phases)
    i = sum(r[f'i1_{p}_success'] for r in rows for p in phases)
    deltas = [sum(r[f'{p}_delta_pp'] for p in phases) for r in rows]
    return dict(tasks=len(rows), N_per_method=n, e3_success=e, i1_success=i,
                e3_pct=100*e/n, i1_pct=100*i/n, delta_pp=100*(e-i)/n, net_success=e-i,
                e3_wins=sum(d>0 for d in deltas), i1_wins=sum(d<0 for d in deltas), ties=sum(d==0 for d in deltas),
                positive_task_delta_sum=sum(max(0,d) for d in deltas),
                negative_task_delta_sum=sum(min(0,d) for d in deltas),
                contribution_to_overall_pp=100*(e-i)/(5000*len(phases)))


def analyze(rows):
    result = {'overall': {p: aggregate(rows, p) for p in ('clean', 'random', 'average')}}
    for axis in ('category', 'motion_group', 'step_budget_group'):
        result[axis] = []
        groups = GROUPS if axis == 'category' else MOTION_LABELS if axis == 'motion_group' else ('400', '500-700', '800-1700')
        for group in groups:
            subset = [r for r in rows if r[axis] == group]
            for phase in ('clean', 'random', 'average'):
                result[axis].append(dict(group=group, phase=phase, **aggregate(subset, phase)))
    result['concentration'] = {}
    for phase in ('clean', 'random', 'average'):
        key = f'{phase}_delta_pp'
        ranked = sorted(rows, key=lambda r: (-r[key], r['task']))
        result['concentration'][phase] = dict(
            gains=[dict(task=r['task'], delta_pp=r[key]) for r in ranked if r[key]>0],
            losses=[dict(task=r['task'], delta_pp=r[key]) for r in reversed(ranked) if r[key]<0])
    result['sensitivity_not_main_results'] = {
        'clean_without_place_object_basket': aggregate([r for r in rows if r['task'] != 'place_object_basket'], 'clean'),
        'random_without_dump_bin_bigbin': aggregate([r for r in rows if r['task'] != 'dump_bin_bigbin'], 'random'),
    }
    result['random_floor'] = {m: sum(r[f'{m}_random_success'] <= 5 for r in rows) for m in ('e3','i1')}
    result['transition_counts'] = {c: sum((r['clean_delta_pp']>0)-(r['clean_delta_pp']<0)==a and
                                        (r['random_delta_pp']>0)-(r['random_delta_pp']<0)==b for r in rows)
        for c,a,b in [('clean_win_random_win',1,1),('clean_win_random_loss',1,-1),
                      ('clean_loss_random_win',-1,1),('clean_loss_random_loss',-1,-1)]}
    for axis in ('category', 'motion_group', 'step_budget_group'):
        for p in ('clean','random','average'):
            sub = [x for x in result[axis] if x['phase']==p]
            for k in ('tasks','N_per_method','e3_success','i1_success','net_success'):
                assert sum(x[k] for x in sub) == result['overall'][p][k], (axis,p,k)
    assert [(result['overall'][p]['e3_success'], result['overall'][p]['i1_success'])
            for p in ('clean','random')] == [(4072,4010),(651,666)]
    return result


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def report(rows, result):
    lines = ['# RoboTwin E3 / I1：完整50任务类型分析', '',
             '训练seed42，最终30k；评测seed42；每方法Clean与Random各5000次。仅离线读取既有结果。', '',
             '## 总体', '', '| 条件 | E3 | I1 | E3−I1 / pp | E3胜/负/平任务 |', '|---|---:|---:|---:|---:|']
    for p,x in result['overall'].items():
        lines.append(f"| {p} | {x['e3_pct']:.2f}% | {x['i1_pct']:.2f}% | {x['delta_pp']:+.2f} | {x['e3_wins']}/{x['i1_wins']}/{x['ties']} |")
    for axis, title, labels in [('category','任务语义类型',{k:v[0] for k,v in GROUPS.items()}),
                                 ('motion_group','历史物体运动分类（辅助）',MOTION_LABELS),
                                 ('step_budget_group','预设任务时限分组（不是实际轨迹长度）',{})]:
        lines += ['', f'## {title}', '', '| 类型 | 任务数 | Clean E3/I1 | Δ / pp | Random E3/I1 | Δ / pp | 平均Δ / pp |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        groups = list(dict.fromkeys(x['group'] for x in result[axis]))
        for g in groups:
            vals={x['phase']:x for x in result[axis] if x['group']==g};c,r,a=[vals[p] for p in ('clean','random','average')]
            lines.append(f"| {labels.get(g,g)} | {c['tasks']} | {c['e3_pct']:.2f}/{c['i1_pct']:.2f}% | {c['delta_pp']:+.2f} | {r['e3_pct']:.2f}/{r['i1_pct']:.2f}% | {r['delta_pp']:+.2f} | {a['delta_pp']:+.2f} |")
    lines += ['', '## 全部50任务（每任务每条件100次，成功数数值等于百分比）', '',
              '| 类型 | task | Clean E3/I1 | Δ / pp | Random E3/I1 | Δ / pp | 平均Δ / pp |', '|---|---|---:|---:|---:|---:|---:|']
    for group in GROUPS:
        for r in sorted((r for r in rows if r['category']==group), key=lambda r:(-r['average_delta_pp'],r['task'])):
            lines.append(f"| {GROUPS[group][0]} | {r['task']} | {r['e3_clean_success']}/{r['i1_clean_success']} | {r['clean_delta_pp']:+.0f} | {r['e3_random_success']}/{r['i1_random_success']} | {r['random_delta_pp']:+.0f} | {r['average_delta_pp']:+.1f} |")
    lines += ['', '## 分类边界与限制', ''] + ['- '+x for x in LIMITATIONS]
    lines += ['', '固定的所有50任务始终保留在主结果中。单任务剔除仅在analysis.json里作为贡献敏感性诊断，不替代主结果。', '',
              '来源详见 source_manifest.json；逐任务代码分类证据见 task_code_evidence.json；没有新评测或修改历史结果。']
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite: {args.output}')
    rows,sources,evidence,identity,protocol=collect()
    result=analyze(rows)
    args.output.mkdir(parents=True)
    objects={'analysis.json':result, 'source_manifest.json':dict(captured_utc=datetime.now(timezone.utc).isoformat(),
             protocol=protocol, packets=sources, limitations=LIMITATIONS),
             'classification.json':dict(groups=GROUPS, rules=LIMITATIONS, selection='post-hoc semantic partition; no performance threshold'),
             'task_code_evidence.json':evidence,
             'validation_report.json':dict(passed=True, input_record_files=200, rollout_records=20000,
                 all_tasks_complete=True, no_duplicate_or_missing_indices=True, source_task_code_identical=True,
                 group_sums_match_overall=True, official_counts_match=True, original_failed_shard4_outcomes=0,
                 same_seed_instruction_sequences=sum(x['same_seed_instruction_sequence'] for x in identity),
                 total_task_phase_pairs=100, strict_rollout_pairing_claimed=False,
                 gpu_jobs_started=0, rollouts_started=0, historical_outputs_modified=False)}
    for name,obj in objects.items():
        (args.output/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    write_csv(args.output/'per_task.csv',rows)
    write_csv(args.output/'identity_audit.csv',identity)
    for axis in ('category','motion_group','step_budget_group'):
        write_csv(args.output/f'{axis}_statistics.csv',result[axis])
    (args.output/'report.md').write_text(report(rows,result))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
