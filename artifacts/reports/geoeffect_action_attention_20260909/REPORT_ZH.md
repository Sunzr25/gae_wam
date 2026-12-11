# 当前 GeoEffect V1：Action→RGB attention 分析

## 范围与协议

- 两个正式 step 34,720 checkpoint，training seed 均为 42。不是旧 Target3D V5。
- 40 个原始 LIBERO 任务 × 四个阶段 × phase_slot=1，共 160 个固定示范观测；不按模型输出或成功率选样本。
- 使用原始示范视频与同一帧的 proprio，不混用模拟器 replay RGB；没有运行新模拟器或训练。示范数据属于训练分布，不是新的 held-out 泛化测试。
- 相同 RGB、指令、归一化状态、Qwen512 cache、CPU 初始噪声 seed=42；16-step action，10 次去噪，BF16。
- 抓取 MoT 第 0/4/9/14/19/24 层（0 起算），对所有 24 个头取平均，保存每层/每去噪步/每 action query 的真实 softmax 概率。
- 原 SDPA 输出保持不变；attention 为旁路 FP32 QK softmax，不把显式 softmax 实现替换进 action 路径。
- 两模型各四阶段首例共 8 次整段 action 等价检查，最大绝对误差：0.0。
- 两个 checkpoint 的 MoT 参数 missing/unexpected 均为 0，proprio encoder 严格加载。
- 历史 normalizer 的 mean/std 有浮点末位差异，但当前实际使用 min/max；本次 160 个输入的归一化 proprio 逐元素完全相同。

## 目标区域定义

使用已有 SAM3 teacher mask，仅在推理后计算区域占比。它不是 oracle 真值，也不作为模型输入。对无效视角不计算目标区域指标；原 attention/action 仍保留。若只有一个视角有效，目标占比的分母仅使用这个有效视角的 RGB attention。

可计算目标指标：159/160 个观测；两视角均有效 104 个，单视角有效 55 个，全无效 1 个。

数值在原生 14×28 token 网格计算：mask 用 16×16 patch 内像素面积比例，不通过热力图插值增加精度。图中双线性插值只是显示，不能解释为像素级定位。

## 总体配对结果

| 指标 | ImageWAM | GeoEffect | 差值（pp） | 原始 task-cluster 95% CI（pp） |
|---|---:|---:|---:|---:|
| 全部 RGB attention | 36.428% | 36.377% | -0.051 | [-0.249, +0.147] |
| 有效视角内目标 attention 占比 | 10.763% | 11.521% | +0.758 | [+0.266, +1.266] |
| 目标占全部 token 的 attention | 3.529% | 3.719% | +0.190 | [+0.027, +0.365] |
| 外部相机 attention | 12.634% | 12.547% | -0.086 | [-0.277, +0.103] |
| 腕部相机 attention | 23.794% | 23.830% | +0.035 | [-0.228, +0.294] |
| 语言/本体状态 token attention | 41.220% | 41.217% | -0.003 | [-0.214, +0.217] |
| action 自注意力 | 22.352% | 22.406% | +0.054 | [-0.033, +0.142] |

CI：以 (suite, original_task_id) 为 cluster，suite 内有放回抽样，20,000 次 percentile bootstrap，bootstrap_seed=20260909；各指标单独区间，不是 simultaneous CI。四个阶段不当作独立任务。分析为 exploratory，不做注意力指标显著性筛选。

## 分阶段目标关注度

| 阶段 | N | ImageWAM | GeoEffect | 差值 pp | 95% CI pp |
|---|---:|---:|---:|---:|---:|
| Approach | 39 | 5.920% | 7.105% | +1.186 | [+0.589, +1.782] |
| Contact onset | 40 | 11.738% | 12.696% | +0.958 | [+0.090, +1.849] |
| Manipulation | 40 | 12.964% | 13.847% | +0.883 | [-0.224, +1.974] |
| Placement | 40 | 12.310% | 12.326% | +0.016 | [-0.786, +0.805] |

## 图与解读边界

- 四阶段 attention 对比（`attention_comparison.png`）：固定各 suite 的 task00，依次展示四阶段。选择与结果无关；正负差异均保留。
- 全体样本统计（`attention_statistics.png`）。
- 逐层 × action 位置（`attention_layer_action_position.png`）。
- 另有四个 suite/task00 的完整四阶段图，文件名 attention_*_task00_phases.png。

图中的热力图以全部 RGB attention 归一化，色条在同一张图内两模型共享；标题另外给出实际 RGB attention 总质量。绿色轮廓为有效 SAM3 mask。标题目标占比在有效视角内计算，单视角有效时与整幅图的条件分母不同。

当前方法通过训练期几何 grounding/agreement 改变参数，不在部署时额外添加一条 3D attention。注意力更集中不是动作更正确的充分证据，也不能从热力图断言因果。单层注意力也不是全网络 attribution：RGB token 在被 action 读取前已混合上下文，平均 head 会掩盖专门化。

这两个独立完整训练 checkpoint 的差异反映整个训练方案；不能单独归因 explicit agreement。没有独立 training-seed 方差估计，也没有对这些离线 action 做新的闭环执行；不将其解释为 LIBERO-Plus 相机扰动的成功率证据。

## 资源与复现

本机单张 A800；两次离线推理峰值 allocated 显存（GiB）：{'imagewam': 9.82, 'geoeffect': 9.82}。没有向平台提交任务，也没有修改/停止八卡评测。

```bash
cd /data/user/mask3dimagewam/maskimagewam
PYTHONPATH=.:src /data/user/mask3dimagewam/.target3d_venv/bin/python scripts/analysis/visualize_geoeffect_action_attention.py self-test
# 重新生成时用新的 --output-dir，避免覆盖本次原始输出
# prepare -> infer --arm imagewam -> infer --arm geoeffect
PYTHONPATH=.:src /data/user/mask3dimagewam/.target3d_venv/bin/python scripts/analysis/report_geoeffect_action_attention.py
```


## 本次观察到的变化

1. 在这些固定示范观测上，目标区域 attention 占比平均增加 0.758 pp；91/159 个观测上升，68/159 个下降。不能说所有样本改善。
2. 总 RGB attention 基本不变，而目标占全部 token 的原始 attention 质量也增加；所以目标占比变化不只是画图时重新归一化导致。
3. 仅保留两视角 mask 均有效的 104 个观测作敏感性检查：13.147% → 13.832%，差值 +0.685 pp，task-cluster CI [+0.063, +1.333] pp，方向一致。此子集的目标原始 attention 质量 CI 仍含零，不能把所有相关指标都说成显著。
4. 目标关注度增加主要出现在接近与接触阶段；搬运阶段有正向均值但区间含零；放置阶段均值几乎不变。四阶段拆分为 exploratory。固定展示图里的长任务放置例子较大提升不代表放置阶段普遍提升。
5. 全局 RGB 空间分布归一化熵反而略升（0.88918 → 0.89161），因此准确说法是‘目标区域得到更多权重’，不是‘整个 attention 更尖锐、更集中’。
6. 这提供了一种与任务目标有关的 attention 重分配迹象，但不证明 action 更准确、更平滑或更安全。需要与独立已有闭环结果分开解释；若要因果归因，还需另行设计遮挡/替换等干预，本次未执行。
