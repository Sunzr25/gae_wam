"""Build separate A/B reports; no training configuration substitution when provenance is missing."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/reports/geoeffect_grounding_paired_20260907'


def main():
    a=OUT/'A_grounding_only';b=OUT/'B_paired_statistics';a.mkdir(parents=True,exist_ok=True)
    source=json.loads((b/'source_manifest.json').read_text());stats=json.loads((b/'paired_statistics.json').read_text())

    for row in stats:
        row['audit_status']='log_pairing_pass_historical_protocol_unverified'
    (b/'paired_statistics.json').write_text(json.dumps(stats,indent=2)+'\n')
    with (b/'paired_statistics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(stats[0]))
        writer.writeheader();writer.writerows(stats)
    mother=next(s for s in source['sources'] if s['benchmark']=='LIBERO' and s['evaluation_seed']==42 and s['method']=='2D+3D')
    run=Path(mother['run']);cfg=yaml.safe_load((run/'config.yaml').read_text())
    checkpoint=torch.load(mother['checkpoint'],mmap=True,map_location='cpu',weights_only=False)
    assert checkpoint['step']==34720
    assert checkpoint['geometric_effect_config']==cfg['model']['geometric_effect']
    (a/'mother_resolved_config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    inspected={}
    for name in ['geometric_effect_alignment.py','imagewam.py','visual_hull_alignment.py','geometric_effect_v3.py']:
        path=ROOT/'src/gae_wam/models/backbones'/name
        inspected[str(path)]=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),historical_training_identity_verified=False)
    roots=[]
    for p in cfg['data']['train']['dataset_dirs']:
        info=json.loads((Path(p)/'meta/info.json').read_text())
        roots.append(dict(path=p,total_episodes=info['total_episodes'],total_frames=info['total_frames'],total_tasks=info.get('total_tasks')))
    assert sum(r['total_episodes'] for r in roots)==1712 and sum(r['total_frames'] for r in roots)==277713
    normalization={}
    for s in source['sources']:
        if s['benchmark']!='LIBERO' or s['evaluation_seed']!=42:continue
        baseline=json.loads((run/'dataset_stats.json').read_text());other=json.loads((Path(s['run'])/'dataset_stats.json').read_text())
        for group in ['state','action']:
            for k,v in baseline[group]['default'].items():
                if 'min' in k or 'max' in k:
                    assert np.array_equal(v,other[group]['default'][k]),(s['method'],k)
        normalization[s['method']]='Used min/max statistics exactly equal; unused means/std differ by float summation roundoff'
    identities={}
    for s in source['sources']:
        identities.setdefault(s['method'],set()).add((s['checkpoint'],s['checkpoint_fingerprint']))
    assert all(len(v)==1 for v in identities.values())
    manifest=dict(status='BLOCKED_NOT_TRAINING_READY',mother=mother,checkpoint_saved_geometric_effect_config=checkpoint['geometric_effect_config'],
        checkpoint_mask_config=checkpoint['mask_config'],resolved_config=cfg,dataset_audit=roots,
        actual_training_seed=42,evaluation_seeds=[42,43],global_batch=80,world_size=8,steps=34720,
        current_checkout_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        current_commit_not_historical_method_version=True,current_sources=inspected,
        initialization_sources=dict(flux=cfg['model']['flux2_model_path'],action=cfg['model']['action_dit_pretrained_path'],resume=cfg['resume']),
        from_base_complete_training_supported_by_launcher=True,
        historical_source_snapshot_verified=False,full_common_initial_parameter_hash_verified=False,
        optimizer_current_code=dict(type='AdamW',betas=[.9,.95],weight_decay=.01,learning_rate=.0001,scheduler='cosine',warmup_steps=1736),
        checkpoint_selection='Final epoch-10 step34720, not selected using this analysis',
        planned_only_change={'model.geometric_effect.alignment.agreement_weight':{'parent':.5,'child':0.}},
        blockers=['Training-time source snapshot/commit for untracked method/teacher code not found in inspected run/config/checkpoint.',
                  'Toy module same-seed hashes match; actual historical shared 4B initialization is not verified.',
                  'Existing nonfinite teacher values raise ValueError, violating requested finite-loss behavior for arbitrary NaN/Inf values.'],
        not_generated=['Training-ready child config','Certified parent-child resolved diff','Executable formal train/eval launchers'])
    (a/'mother_experiment_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (b/'normalization_and_checkpoint_audit.json').write_text(json.dumps(dict(normalization=normalization,
        checkpoint_constant_across_benchmarks_and_eval_seeds={k:list(v) for k,v in identities.items()}),indent=2)+'\n')
    text='''# Grounding-only：审计已完成，正式准备被阻塞

已锁定母实验为 `libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1/checkpoints/weights/step_034720.pt`。
实际训练 seed=42；两种 benchmark 的 evaluation seeds=42/43 使用同一 checkpoint。已评测 fingerprint 见 JSON。
run/config.yaml 与 checkpoint 内 geometric_effect_config 逐项完全一致；launcher 明确 raw FLUX2 + LIBERO ActionDiT、resume=null、10 epoch、global batch80。
Fast-WAM 预处理数据四根现场汇总 1712 demonstrations、277713 frames；未改数据。Qwen model/data context=512，cache 为 len512；残留 data.train.context_len=128 是非 Qwen 路径字段，当前 qwen3_flux2 路径使用 qwen_context_len。

## 为什么不交付“可正式启动”的配置

用户明确要求无法确定历史 teacher/loss 代码版本时停止修改。母实验源码未提交，当前 checkout 的 HEAD 是基础项目提交，不能证明 8 月24日训练时的未跟踪源码；当前代码含后加 V2/V3 分支。checkpoint 配置能锁定参数及 conditional_difference_rms_v1 结构，不能证明历史 forward 实现。没有用同名 YAML 冒充源码证据，也没有生成可误启动的训练配置或命令。

此外，已验证当前 teacher values 含 NaN/Inf 时会抛 ValueError，即使相应维度 invalid，也不是“返回有限总 loss”。confidence/noise 的 NaN/Inf 会转成零。为维持单因素，没有修改母方法异常处理。

## 当前代码的单因素审计

候选变更仅 model.geometric_effect.alignment.agreement_weight: 0.5 → 0.0。保留模块实例化和 forward 调用，不改变 RNG 调用路径，不改 teacher，不改 alignment.mode/geo_loss.mode。
两侧 grounding 权重仍为 1.0；外层 geometric_effect.loss_weight=0.02，loss_start_step=0、ramp100；noise band[0.05,0.9]、uniform_in_band。
agreement 是 1/2[Huber(edit, detach(action)) + Huber(action, detach(edit))]，不是对两侧同时回传的一次未 detach 距离。每项各自用相同有效性/置信度/noise weights 做全局加权平均，没有按启用 loss 数量重平均。
实际总损失差为 effective_global_weight × 0.5 × weighted_agreement；ramp 后 nominal coefficient=0.01（仍含有效性/置信度/noise 的内部归一化）。
shuffled_action_ranking forward 对 batch>1 仍计算，但母实验权重=0；没有实际启用的 ranking 优化项。双侧共同 teacher grounding 仍存在，不能说删掉所有跨分支约束。

## CPU 结果及适用范围

固定 seed 的 toy effect heads 公共参数 SHA256 及初始化后 RNG 状态完全一致；有效/部分无效/全无效/noise全零/非有限weights/agreement原为零均测试。总损失差误差最大 <4.8e-8；对应公共参数和输入梯度差为0。edit/action grounding 梯度非零，context/teacher detach 保持；全无效时只让几何项为零，toy image/action 基础监督保留。
这里基础 image/action 使用固定 toy 张量；不是4B真实 image/action 路径回归。没有启动4B实例、没有给历史公共主干初始权重一致性背书。empty valid dimension 指所有维度 invalid；0长度特征张量不属于模型支持接口。
动作推理已评测配置是 plain ImageWAM、mask_enabled=false、effect heads禁用；只变训练 loss coefficient 不应改变推理图，但完整子实验验证因上述阻塞尚未放行。

## 未来固定计划（非可执行训练命令）

恢复母实验代码快照后：8 GPU，per-rank batch10，accum1，bf16，seed42，AdamW 1e-4、cosine、10 epoch/34720步；完整基础初始化。新独立输出名建议 `libero-geoeffect-grounding-only-e10-seed42-r1`，不能覆盖母实验或从 ImageWAM 续训。
中断恢复只接受这个新 run 的完整 optimizer/scheduler/RNG/sampler state，不以其他 policy weights 代替 resume。最终 checkpoint 固定step34720。
评测预算固定 Standard seed42/43 各1000、Plus seed42/43 各10030；沿母实验 plain inference。不得根据部分结果换 seed/step。
在历史版本/初始化公平性阻塞解除前，training command、evaluation command、child resolved config 均明确暂缓，不能标“准备完成”。
'''
    (a/'mother_experiment_manifest.md').write_text(text)
    (a/'risk_blocker_report.md').write_text('# 未完成项\n\n'+ '\n'.join('- '+x for x in manifest['blockers'])+'\n\n已生成数值审计，但不生成正式配置/启动命令；需要母实验历史源码或用户批准放宽到当前兼容实现。未改任何生产源码。\n')
    (a/'loss_code_mapping.md').write_text('''# 当前代码位置（不是历史源码证明）

- `src/gae_wam/models/backbones/geometric_effect_alignment.py:714`：模块及构造函数，agreement_weight只存标量，不控制模块创建。
- 同文件 `:952`：teacher值有限性检查与 detach；confidence/validity/noise gating。
- `:993`：双向 stop-gradient Huber agreement，0.5平均。
- `:1069`：独立 shuffled-action ranking，母实验 coefficient=0。
- `:1122`：四项线性加权装配，没有按开启项数重平均。
- `src/gae_wam/models/backbones/distributed_reduction.py:40`：全局有效权重归一化及全空权重可微零。
- `src/gae_wam/models/backbones/imagewam.py:8211`：predicted clean endpoint/action effect路径；`:8243` 外层schedule，`:8758` 外层乘数。
- `src/gae_wam/runtime.py:1124`：当前实现模型创建前seed；不能替代母实验历史源证明。

候选差异仅 agreement_weight 0.5→0。严格 parent-child resolved diff 暂不签发：母实验历史 forward 代码身份未锁定。
''')
    audit='''# Rollout pairing audit

## PASS：日志身份和记录层配对

- 从各方法原始 `suite/gpu*_task*_results.json` 读取success_episodes/failure_episodes，不从边际成功率推四格表。
- canonical key=(benchmark,suite,original_task_id,perturbation_config_id,evaluation_seed,trial_id)，不含method；额外逐项要求 initial_state_fingerprint、instruction、axis、config_name 完全一致。
- 每臂无重复、无丢失；trial IDs严格0..24（Standard）或0（Plus）。所有给定成功数及七轴分母完全回归。
- Plus官方分类name与Standard原始task name作唯一完整前缀匹配，10030/10030唯一映射到40原始任务。两个eval seed在同一(suite,original_task_id) cluster中，没有把task×seed变成80簇。
- 每组model_overrides完全相等；存档manager的动作模式、horizon、replan、inference steps、等待步数、随机设备、mask关闭及runtime配置相等。被实际使用的min/max归一化值逐元素相同；未使用mean/std仅有浮点累加差异。
- 每方法所有raw results checkpoint_fingerprint一致，跨两个benchmark和eval seed也相同；这是日志已有sha256-sampled-v1，不宣称完整文件SHA256。
- 使用既有最终canonical result。现有result_registry.py按(完成文件mtime_ns,路径)取最早有效结果，非成功优先；本轮不执行归档、去重迁移或恢复评测，遇到活动目录重复则报错。

## 未满足严格历史协议证明：不能无条件称“严格paired analysis”

原始结果未保存每次rollout的模拟器二进制版本、完整环境配置fingerprint和当时eval源码快照；当前代码和协议manifest不能追溯证明历史环境完全相同。
当前代码timeout预算为三套400、libero_10为700，加30等待步；success/failure episode列表完整分割。未能由存档逐条核实历史termination/exception规则源码，也不能排除未记录的早期失败尝试。
因此主要结论只能称 descriptive/log-matched contrasts；本目录四格表是实际日志配对，CI/p是以共同历史协议成立为前提的条件性、探索性统计，严格协议验收仍HOLD。不能把该限制藏成“配对已全部通过”。

## Bootstrap 与多重性

旧 Plus `_bootstrap_task_delta` 用10030扰动实例当task（旧结果保留，legacy/sensitivity，不沿用）。本轮suite分层、原始40任务有放回抽样，micro/pooled成功率差，20000次，bootstrap_seed=20260907；每项percentile95% CI，不是simultaneous CI。
exact two-sided McNemar=Binomial(n10+n01,0.5)，无discordance时p=1；不处理task内相关性。
Plus合并overall两检验Holm一族；合并七轴14检验Holm另一族。分seed和Standard报告raw p。七轴已经看过，全部post-hoc/exploratory，不是预注册。
'''
    (b/'pairing_audit.md').write_text(audit)
    def table(rows):
        lines=['| Benchmark / 对照 / seeds / 项目 | Δ pp | 原始任务95% CI | n11 / n10 / n01 / n00 | exact p | Holm p |',
               '|---|---:|---|---|---:|---:|']
        for r in rows:
            lines.append(f"| {r['benchmark']} / {r['comparison']} / {r['evaluation_seeds']} / {r['axis']} | {r['delta_pp']:+.3f} | [{r['ci_low_pp']:.3f}, {r['ci_high_pp']:.3f}] | {r['n11']} / {r['n10']} / {r['n01']} / {r['n00']} | {r['mcnemar_exact_p']:.5g} | {r['holm_p'] if r['holm_p'] is not None else '—'} |")
        return '\n'.join(lines)
    report='''# 完整2D+3D对DirectAlign及2D-only：已有日志直接对比

**严格历史协议验收未完成。**日志身份配对通过；历史模拟器版本和termination实现未完整存档。因此以下主要解释为描述性差异，CI及p仅为日志配对且共同历史协议成立条件下的探索性分析，不能无条件宣称严格配对显著性。

## 核心结论

固定各方法training-seed42、最终step34720 checkpoint，重复evaluation seeds42/43。
Plus overall对DirectAlign +0.404pp，任务CI[-0.385,1.200]；对2D-only +0.678pp，任务CI[-0.500,1.925]。两项在两个eval seed均正，但task-cluster层面总体优势尚不确定。
对2D-only的rollout exact p=0.00529、overall Holm p=0.01057，与跨零task CI不同，不能挑有利的p替代cluster解释。
Standard合并仅+0.20/+0.25pp，CI均跨零，且分seed方向不一致。
相机轴合并对DirectAlign +3.471pp，CI[0.402,6.529]；对2D-only +5.378pp，CI[1.275,9.389]。日志层的targeted camera优势清楚，但这不是所有扰动普遍提高，也不消除历史协议证据限制。

## 每seed与合并总体（N见CSV，Standard1000/2000，Plus10030/20060）

'''+table([r for r in stats if r['axis']=='overall'])+'\n\n## 官方七轴：全部保留，包括负向项\n\n'+table([r for r in stats if r['benchmark']=='LIBERO-Plus' and r['axis']!='overall'])+'\n\n## Standard各suite\n\n'+table([r for r in stats if r['benchmark']=='LIBERO' and r['axis']!='overall'])
    contribution=list(csv.DictReader((b/'per_task_contributions.csv').open()))
    report+='\n\n## 原始任务贡献集中度（不剔除任何任务）\n\n'
    for control in ['DirectAlign','2D-only']:
        rows=[r for r in contribution if r['benchmark']=='LIBERO-Plus' and r['comparison']=='2D+3D - '+control and r['evaluation_seeds']=='42+43' and r['axis']=='overall']
        top=sorted(rows,key=lambda r:int(r['net_delta']),reverse=True)[:5]
        report+=f"- 对{control}：40个任务中正向{sum(int(r['net_delta'])>0 for r in rows)}、负向{sum(int(r['net_delta'])<0 for r in rows)}、零{sum(int(r['net_delta'])==0 for r in rows)}。前5个正向任务净贡献合计{sum(int(r['net_delta']) for r in top)}，总体净差{sum(int(r['net_delta']) for r in rows)}；正负抵消，不将其表述为占比。\n"
        report+='  '+ '; '.join(f"{r['suite']}/{r['original_task_id']}: {int(r['net_delta']):+d}" for r in top)+'\n'
    report+='''

## 局限与复现

同一training seed，不提供独立训练seed方差估计。per-task CSV覆盖每seed/合并和扰动分解；未因负向task而筛选。Task A尚未运行，不能据这些结果调整其权重或给Grounding-only写结论。
脚本 `scripts/analysis/geoeffect_grounding_paired_20260907.py`，CPU运行，--output需指定新目录避免覆盖。统计tests见 `tests/test_geoeffect_grounding_paired_20260907.py`（5 tests覆盖交换符号/p不变、相同列/无discordance、duplicate、missing、分项加和及跨seed40簇）。
'''
    (b/'report_zh.md').write_text(report)
    (b/'paper_paragraph_en.md').write_text('''At fixed checkpoints trained with seed 42, evaluation seeds 42 and 43 show descriptive LIBERO-Plus gains of 0.404 and 0.678 percentage points for 2D+3D over DirectAlign and 2D-only, respectively. Log-matched analyses using 20,000 suite-stratified original-task cluster bootstrap replicates yield pointwise 95% intervals of [-0.385, 1.200] and [-0.500, 1.925] pp. Thus, overall gains remain uncertain at the task-cluster level, despite a supplementary exact rollout-level paired test against 2D-only (Holm-adjusted p=0.0106), which does not account for within-task dependence. Camera-viewpoint contrasts are more targeted: +3.471 pp [0.402, 6.529] and +5.378 pp [1.275, 9.389], with exploratory 14-test-family Holm-adjusted exact p-values of 8.07e-6 and 5.57e-12. These post-hoc results do not imply uniform improvement across perturbations or estimate independent training-seed variance. Initial-state fingerprints, instructions, task identities, and recorded inference settings match; however, historical simulator binaries and evaluator-source snapshots are not fully attested, so paired inferential results remain conditional on a shared historical evaluation protocol rather than an unqualified strict-pairing claim.
''')
    print('Reports written:',OUT)


if __name__=='__main__':main()
