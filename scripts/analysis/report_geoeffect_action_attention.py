#!/usr/bin/env python3
"""CPU-only paired statistics and plots for saved genuine Action->RGB attention."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm, TwoSlopeNorm
import numpy as np

from visualize_geoeffect_action_attention import ARMS, DEFAULT_OUT, LAYERS, PHASES, write_json

PHASE_NAMES = ("Approach", "Contact onset", "Manipulation", "Placement")
METRICS = ("rgb_mass", "target_given_valid_rgb", "target_total_mass", "agentview_mass", "wrist_mass", "text_proprio_mass", "action_self_mass", "rgb_entropy")


def mask_patches(inp):
    mask = inp["mask"].astype(float).copy()
    valid = np.zeros_like(mask)
    for v, ok in enumerate(inp["mask_valid"]):
        valid[:, v*224:(v+1)*224] = bool(ok)
    mask *= valid
    def pool(value):
        return value.reshape(14, 16, 28, 16).mean((1, 3))
    return pool(mask), pool(valid), mask


def region_fraction(maps, target, valid):
    den = (maps * valid).sum((-2, -1))
    return np.divide((maps * target).sum((-2, -1)), den, out=np.full(den.shape, np.nan), where=den > 0)


def summarize(payload, target, valid):
    maps = payload["maps"].astype(np.float64)
    avg = maps.mean((0, 1, 2))
    conditional = avg / avg.sum()
    target_fraction = float(region_fraction(avg, target, valid))
    target_mass = float((avg * target).sum()) if valid.any() else np.nan
    metrics = {
        "rgb_mass": float(avg.sum()),
        "target_given_valid_rgb": target_fraction,
        "target_total_mass": target_mass,
        "agentview_mass": float(avg[:, :14].sum()),
        "wrist_mass": float(avg[:, 14:].sum()),
        "text_proprio_mass": float(payload["text_proprio_mass"].mean()),
        "action_self_mass": float(payload["action_self_mass"].mean()),
        "rgb_entropy": float(-(conditional * np.log(np.maximum(conditional, 1e-30))).sum() / np.log(conditional.size)),
    }
    assert abs(metrics["rgb_mass"] + metrics["text_proprio_mass"] + metrics["action_self_mass"] - 1) < 2e-6
    return metrics, avg, region_fraction(maps.mean(axis=1), target, valid)


def cluster_ci(rows, metric, n=20000):

    grouped = {}
    for row in rows:
        key = (row["suite"], row["task_id"])
        grouped.setdefault(key, []).append(row[f"delta_{metric}"])
    grouped = {k: np.asarray(v, float) for k, v in grouped.items()}

    rng = np.random.default_rng(20260909)
    sums, counts = np.zeros(n), np.zeros(n)
    for suite in sorted({k[0] for k in grouped}):
        tasks = [v for k, v in sorted(grouped.items()) if k[0] == suite]
        s = np.asarray([np.nansum(v) for v in tasks])
        c = np.asarray([np.isfinite(v).sum() for v in tasks])
        picks = rng.integers(len(tasks), size=(n, len(tasks)))
        sums += s[picks].sum(1)
        counts += c[picks].sum(1)
    means = sums[counts > 0] / counts[counts > 0]
    return np.quantile(means, [.025, .975]).tolist() if len(means) else [None, None]


def statistics(rows):
    output = {}
    for name, subset in [("overall", rows), ("both_views_valid", [r for r in rows if r["valid_views"] == 2])] + [(phase, [r for r in rows if r["phase"] == phase]) for phase in PHASES]:
        output[name] = {}
        for metric in METRICS:
            paired = [r for r in subset if np.isfinite(r[f"delta_{metric}"])]
            if not paired:
                continue
            output[name][metric] = {
                "n": len(paired), "tasks": len({(r["suite"], r["task_id"]) for r in paired}),
                "imagewam": float(np.mean([r[f"imagewam_{metric}"] for r in paired])),
                "geoeffect": float(np.mean([r[f"geoeffect_{metric}"] for r in paired])),
                "delta": float(np.mean([r[f"delta_{metric}"] for r in paired])),
                "task_cluster_ci95": cluster_ci(subset, metric),
                "positive": sum(r[f"delta_{metric}"] > 0 for r in paired),
                "negative": sum(r[f"delta_{metric}"] < 0 for r in paired),
            }
    return output


def figures(out, manifest, rows, displays, layer_query):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    selected = []
    for suite, phase in zip(("libero_spatial", "libero_object", "libero_goal", "libero_10"), PHASES):
        selected.append(next(s for s in manifest["samples"] if s["suite"] == suite and s["task_id"] == 0 and s["phase"] == phase))
    def montage(samples, filename):
        fig, axes = plt.subplots(len(samples), 4, figsize=(20, 3.1*len(samples)), squeeze=False)
        maps = [displays[s["identity_id"]][arm] for s in samples for arm in ARMS]
        vmax = max(float(m.max()) for m in maps)
        dmax = max(float(np.abs(displays[s["identity_id"]]["geoeffect"]-displays[s["identity_id"]]["imagewam"]).max()) for s in samples)
        norm = PowerNorm(.5, vmin=0, vmax=vmax)
        dnorm = TwoSlopeNorm(vmin=-max(dmax, 1e-9), vcenter=0, vmax=max(dmax, 1e-9))
        for ri, sample in enumerate(samples):
            sid = sample["identity_id"]
            entry = displays[sid]
            row = next(r for r in rows if r["identity_id"] == sid)
            rgb, mask = entry["rgb"], entry["mask"]
            extent = (-.5, 447.5, 223.5, -.5)
            for ci, ax in enumerate(axes[ri]):
                ax.imshow(rgb)
                if ci in (1, 2):
                    arm = ARMS[ci-1]
                    im = ax.imshow(entry[arm], extent=extent, cmap="magma", norm=norm, alpha=.63, interpolation="bilinear")
                    value = row[f"{arm}_target_given_valid_rgb"]
                    roi = f"{value:.1%}" if np.isfinite(value) else "mask invalid"
                    ax.set_title(f"{'ImageWAM' if arm=='imagewam' else 'GeoEffect'}: target {roi}\nRGB attention mass {row[f'{arm}_rgb_mass']:.1%}")
                elif ci == 3:
                    diff = entry["geoeffect"] - entry["imagewam"]
                    dim = ax.imshow(diff, extent=extent, cmap="coolwarm", norm=dnorm, alpha=.7, interpolation="bilinear")
                    ax.set_title("GeoEffect - ImageWAM\nRed: more; blue: less")
                else:
                    ax.set_title(f"{sample['suite']} / task {sample['task_id']:02d}\n{PHASE_NAMES[PHASES.index(sample['phase'])]}")
                if mask.any() and not mask.all():
                    ax.contour(mask, levels=[.5], colors=["#35ed9e"], linewidths=.65)
                ax.axvline(223.5, color="white", lw=.7)
                ax.set_xlim(-.5,447.5); ax.set_ylim(223.5,-.5); ax.axis("off")
            axes[ri,0].text(0, -.05, sample["language"], transform=axes[ri,0].transAxes, fontsize=7.5, wrap=True, va="top")
        fig.suptitle("Formal ImageWAM vs GeoEffect V1 | Action-to-RGB attention", fontsize=17, y=.99)
        fig.text(.5,.02,"Same observation / state / noise; green = valid offline SAM3 target mask (not model input).\nMaps conditioned on all RGB tokens; shared sqrt color scale. Original 14 x 28 token grid, bilinear display only.\nSix fixed layers x ten denoising steps x sixteen action queries; all heads averaged. Attention is not causal attribution.",ha="center",fontsize=9)
        fig.subplots_adjust(left=.01,right=.99,top=.92,bottom=.18,hspace=.38,wspace=.06)
        cbax=fig.add_axes([.28,.115,.28,.012]);fig.colorbar(im,cax=cbax,orientation="horizontal",label="P(RGB patch | RGB attention)")
        cbax=fig.add_axes([.68,.115,.22,.012]);fig.colorbar(dim,cax=cbax,orientation="horizontal",label="Signed change in conditional patch probability")
        fig.savefig(out/filename,dpi=170,bbox_inches="tight");plt.close(fig)
    montage(selected,"attention_comparison.png")
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        samples = [next(s for s in manifest["samples"] if s["suite"]==suite and s["task_id"]==0 and s["phase"]==p) for p in PHASES]
        montage(samples,f"attention_{suite}_task00_phases.png")

    fig,axes=plt.subplots(1,2,figsize=(12,4.4))
    colors=("#009E73","#E69F00","#0072B2","#CC79A7")
    for phase,color,label in zip(PHASES,colors,PHASE_NAMES):
        subset=[r for r in rows if r["phase"]==phase and np.isfinite(r["delta_target_given_valid_rgb"])]
        axes[0].scatter([r["imagewam_target_given_valid_rgb"]*100 for r in subset],[r["geoeffect_target_given_valid_rgb"]*100 for r in subset],s=22,alpha=.7,color=color,label=label)
    lim=max(axes[0].get_xlim()[1],axes[0].get_ylim()[1]);axes[0].plot([0,lim],[0,lim],"k--",lw=.8)
    axes[0].set(xlabel="ImageWAM target attention (%)",ylabel="GeoEffect target attention (%)",title="All fixed observations with valid target labels")
    axes[0].legend(fontsize=8)
    groups=[("All phases",rows)]+[(label,[r for r in rows if r["phase"]==phase]) for label,phase in zip(PHASE_NAMES,PHASES)]
    for i,(label,subset) in enumerate(groups):
        vals=np.array([r["delta_target_given_valid_rgb"] for r in subset]);mean=float(np.nanmean(vals))*100
        low,high=np.array(cluster_ci(subset,"target_given_valid_rgb"))*100
        axes[1].plot([low,high],[i,i],color="#267b99",lw=2);axes[1].scatter([mean],[i],color="#267b99")
    axes[1].axvline(0,color="black",lw=.8);axes[1].set_yticks(range(len(groups)),[g[0] for g in groups]);axes[1].invert_yaxis()
    axes[1].set(xlabel="GeoEffect - ImageWAM (percentage points)",title="Original-task clustered 95% intervals")
    fig.suptitle("Target attention conditional on mask-valid RGB views; not task success")
    fig.tight_layout();fig.savefig(out/"attention_statistics.png",dpi=180);plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(15,4.2))
    maps={arm:np.nanmean(np.stack(layer_query[arm]),axis=0)*100 for arm in ARMS}
    vmax=max(m.max() for m in maps.values())
    for ax,arm in zip(axes[:2],ARMS):
        im=ax.imshow(maps[arm],aspect="auto",vmin=0,vmax=vmax,cmap="magma");ax.set_title(arm)
        fig.colorbar(im,ax=ax,label="Target attention (%)")
    diff=maps["geoeffect"]-maps["imagewam"];v=max(float(abs(diff).max()),1e-9)
    im=axes[2].imshow(diff,aspect="auto",vmin=-v,vmax=v,cmap="coolwarm");axes[2].set_title("GeoEffect - ImageWAM");fig.colorbar(im,ax=axes[2],label="Change (pp)")
    for ax in axes:
        ax.set_yticks(range(len(LAYERS)),LAYERS);ax.set_xticks([0,3,7,11,15],[1,4,8,12,16]);ax.set(xlabel="Action-query position in 16-step chunk",ylabel="MoT layer (zero indexed)")
    fig.suptitle("Target attention by layer and action query | Mean over denoising steps and valid observations")
    fig.tight_layout();fig.savefig(out/"attention_layer_action_position.png",dpi=180);plt.close(fig)


def report(out):
    manifest=json.loads((out/"source_manifest.json").read_text())
    rows=[];displays={};layer_query={arm:[] for arm in ARMS}
    for s in manifest["samples"]:
        sid=s["identity_id"];inp=np.load(out/"inputs"/sid/"input.npz")
        target,valid,mask=mask_patches(inp)
        row={k:s[k] for k in ("identity_id","suite","task_id","phase","episode","frame")}
        row["valid_views"]=int(inp["mask_valid"].sum())
        row["target_area_fraction_valid_views"]=float(target.sum()/valid.sum()) if valid.any() else np.nan
        display={"rgb":inp["rgb"],"mask":mask}
        actions={}
        for arm in ARMS:
            with np.load(out/arm/f"{sid}.npz") as payload:
                m,avg,lq=summarize(payload,target,valid)
                actions[arm]=payload["action"]
            row.update({f"{arm}_{k}":v for k,v in m.items()});display[arm]=avg/avg.sum();layer_query[arm].append(lq)
        for metric in METRICS:
            row[f"delta_{metric}"]=row[f"geoeffect_{metric}"]-row[f"imagewam_{metric}"]
        row["action_mean_abs_difference"]=float(np.abs(actions["geoeffect"]-actions["imagewam"]).mean())
        rows.append(row);displays[sid]=display
    with (out/"paired_attention_metrics.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    stats=statistics(rows)
    write_json(out/"attention_statistics.json",stats)
    figures(out,manifest,rows,displays,layer_query)
    audits={arm:json.loads((out/arm/"inference_audit.json").read_text()) for arm in ARMS}
    a=stats["overall"]
    labels={"rgb_mass":"全部 RGB attention","target_given_valid_rgb":"有效视角内目标 attention 占比","target_total_mass":"目标占全部 token 的 attention","agentview_mass":"外部相机 attention","wrist_mass":"腕部相机 attention","text_proprio_mass":"语言/本体状态 token attention","action_self_mass":"action 自注意力"}
    lines=["# 当前 GeoEffect V1：Action→RGB attention 分析", "", "## 范围与协议", "", "- 两个正式 step 34,720 checkpoint，training seed 均为 42。不是旧 Target3D V5。", "- 40 个原始 LIBERO 任务 × 四个阶段 × phase_slot=1，共 160 个固定示范观测；不按模型输出或成功率选样本。", "- 使用原始示范视频与同一帧的 proprio，不混用模拟器 replay RGB；没有运行新模拟器或训练。示范数据属于训练分布，不是新的 held-out 泛化测试。", "- 相同 RGB、指令、归一化状态、Qwen512 cache、CPU 初始噪声 seed=42；16-step action，10 次去噪，BF16。", "- 抓取 MoT 第 0/4/9/14/19/24 层（0 起算），对所有 24 个头取平均，保存每层/每去噪步/每 action query 的真实 softmax 概率。", "- 原 SDPA 输出保持不变；attention 为旁路 FP32 QK softmax，不把显式 softmax 实现替换进 action 路径。", "- 两模型各四阶段首例共 8 次整段 action 等价检查，最大绝对误差："+str(max(c["max_abs_action_error"] for audit in audits.values() for c in audit["equivalence_checks"]))+"。", "- 两个 checkpoint 的 MoT 参数 missing/unexpected 均为 0，proprio encoder 严格加载。", "- 历史 normalizer 的 mean/std 有浮点末位差异，但当前实际使用 min/max；本次 160 个输入的归一化 proprio 逐元素完全相同。", "", "## 目标区域定义", "", "使用已有 SAM3 teacher mask，仅在推理后计算区域占比。它不是 oracle 真值，也不作为模型输入。对无效视角不计算目标区域指标；原 attention/action 仍保留。若只有一个视角有效，目标占比的分母仅使用这个有效视角的 RGB attention。", "", f"可计算目标指标：{a['target_given_valid_rgb']['n']}/160 个观测；两视角均有效 {sum(r['valid_views']==2 for r in rows)} 个，单视角有效 {sum(r['valid_views']==1 for r in rows)} 个，全无效 {sum(r['valid_views']==0 for r in rows)} 个。", "", "数值在原生 14×28 token 网格计算：mask 用 16×16 patch 内像素面积比例，不通过热力图插值增加精度。图中双线性插值只是显示，不能解释为像素级定位。", "", "## 总体配对结果", "", "| 指标 | ImageWAM | GeoEffect | 差值（pp） | 原始 task-cluster 95% CI（pp） |", "|---|---:|---:|---:|---:|"]
    for metric,label in labels.items():
        r=a[metric];lo,hi=r["task_cluster_ci95"]
        lines.append(f"| {label} | {r['imagewam']*100:.3f}% | {r['geoeffect']*100:.3f}% | {r['delta']*100:+.3f} | [{lo*100:+.3f}, {hi*100:+.3f}] |")
    lines += ["", "CI：以 (suite, original_task_id) 为 cluster，suite 内有放回抽样，20,000 次 percentile bootstrap，bootstrap_seed=20260909；各指标单独区间，不是 simultaneous CI。四个阶段不当作独立任务。分析为 exploratory，不做注意力指标显著性筛选。", "", "## 分阶段目标关注度", "", "| 阶段 | N | ImageWAM | GeoEffect | 差值 pp | 95% CI pp |", "|---|---:|---:|---:|---:|---:|"]
    for phase,label in zip(PHASES,PHASE_NAMES):
        r=stats[phase]["target_given_valid_rgb"];lo,hi=r["task_cluster_ci95"]
        lines.append(f"| {label} | {r['n']} | {r['imagewam']*100:.3f}% | {r['geoeffect']*100:.3f}% | {r['delta']*100:+.3f} | [{lo*100:+.3f}, {hi*100:+.3f}] |")
    lines += ["", "## 图与解读边界", "", "- [四阶段 attention 对比](attention_comparison.png)：固定各 suite 的 task00，依次展示四阶段。选择与结果无关；正负差异均保留。", "- [全体样本统计](attention_statistics.png)。", "- [逐层 × action 位置](attention_layer_action_position.png)。", "- 另有四个 suite/task00 的完整四阶段图，文件名 attention_*_task00_phases.png。", "", "图中的热力图以全部 RGB attention 归一化，色条在同一张图内两模型共享；标题另外给出实际 RGB attention 总质量。绿色轮廓为有效 SAM3 mask。标题目标占比在有效视角内计算，单视角有效时与整幅图的条件分母不同。", "", "当前方法通过训练期几何 grounding/agreement 改变参数，不在部署时额外添加一条 3D attention。注意力更集中不是动作更正确的充分证据，也不能从热力图断言因果。单层注意力也不是全网络 attribution：RGB token 在被 action 读取前已混合上下文，平均 head 会掩盖专门化。", "", "这两个独立完整训练 checkpoint 的差异反映整个训练方案；不能单独归因 explicit agreement。没有独立 training-seed 方差估计，也没有对这些离线 action 做新的闭环执行；不将其解释为 LIBERO-Plus 相机扰动的成功率证据。", "", "## 资源与复现", "", f"本机单张 A800；两次离线推理峰值 allocated 显存（GiB）：{ {arm:round(v['peak_allocated_gib'],2) for arm,v in audits.items()} }。没有向平台提交任务，也没有修改/停止八卡评测。", "", "```bash", "cd /data/user/mask3dimagewam/maskimagewam", "PYTHONPATH=.:src /data/user/mask3dimagewam/.target3d_venv/bin/python scripts/analysis/visualize_geoeffect_action_attention.py self-test", "# 重新生成时用新的 --output-dir，避免覆盖本次原始输出", "# prepare -> infer --arm imagewam -> infer --arm geoeffect", "PYTHONPATH=.:src /data/user/mask3dimagewam/.target3d_venv/bin/python scripts/analysis/report_geoeffect_action_attention.py", "```", ""]
    main=a["target_given_valid_rgb"];both=stats["both_views_valid"]["target_given_valid_rgb"]
    lo,hi=both["task_cluster_ci95"]
    interpretation=["", "## 本次观察到的变化", "",
        f"1. 在这些固定示范观测上，目标区域 attention 占比平均增加 {main['delta']*100:.3f} pp；{main['positive']}/{main['n']} 个观测上升，{main['negative']}/{main['n']} 个下降。不能说所有样本改善。",
        "2. 总 RGB attention 基本不变，而目标占全部 token 的原始 attention 质量也增加；所以目标占比变化不只是画图时重新归一化导致。",
        f"3. 仅保留两视角 mask 均有效的 {both['n']} 个观测作敏感性检查：{both['imagewam']*100:.3f}% → {both['geoeffect']*100:.3f}%，差值 {both['delta']*100:+.3f} pp，task-cluster CI [{lo*100:+.3f}, {hi*100:+.3f}] pp，方向一致。此子集的目标原始 attention 质量 CI 仍含零，不能把所有相关指标都说成显著。",
        "4. 目标关注度增加主要出现在接近与接触阶段；搬运阶段有正向均值但区间含零；放置阶段均值几乎不变。四阶段拆分为 exploratory。固定展示图里的长任务放置例子较大提升不代表放置阶段普遍提升。",
        f"5. 全局 RGB 空间分布归一化熵反而略升（{a['rgb_entropy']['imagewam']:.5f} → {a['rgb_entropy']['geoeffect']:.5f}），因此准确说法是‘目标区域得到更多权重’，不是‘整个 attention 更尖锐、更集中’。",
        "6. 这提供了一种与任务目标有关的 attention 重分配迹象，但不证明 action 更准确、更平滑或更安全。需要与独立已有闭环结果分开解释；若要因果归因，还需另行设计遮挡/替换等干预，本次未执行。", ""]
    (out/"REPORT_ZH.md").write_text("\n".join(lines+interpretation))
    print(json.dumps(stats["overall"],indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output-dir",type=Path,default=DEFAULT_OUT)
    report(parser.parse_args().output_dir)
