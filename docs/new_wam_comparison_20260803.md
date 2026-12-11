# 2026-08 新工作对比：WAM4D、X-WAM、RepWAM 与 Target3D-ImageWAM

> 调研日期：2026-08-03  
> 目的：判断三篇同期工作对 Target3D-ImageWAM 的创新性影响，并提炼可执行设计  
> 论文状态：三篇均为 2026 年 arXiv 预印本，应作为 concurrent work 引用

主要来源：

- [WAM4D: Fast 4D World Action Model via Spatial Register Tokens](https://arxiv.org/html/2606.14048v3)
- [X-WAM: Unified 4D World Action Modeling from Video Priors with Asynchronous Denoising](https://arxiv.org/html/2604.26694)
- [RepWAM: World Action Modeling with Representation Visual-Action Tokenizers](https://arxiv.org/html/2606.13674v2)

## 1. 执行结论

三篇论文不会使本项目失去研究空间，但会改变可辩护的主线：

1. “训练时使用深度/几何监督、动作推理时去掉几何分支”已被 WAM4D 和 X-WAM
   明确实现，不能再作为核心创新；
2. “把 WAM 从 2D 提升到 4D”也已高度拥挤，不能用作宽泛标题或主 claim；
3. RepWAM 证明仅有像素重建 latent 可能缺少动作所需的语义结构，这与当前
   Target3D 的主要失败——几何自洽但目标语义未必正确——直接对应；
4. 本项目仍有清晰区分：它不重建全场景，而是生成少量 language-selected、
   calibrated、target-specific 3D reference/token，并让它们直接进入 Action Expert；
5. 真正可形成新主线的部分是 **selective/reliability-aware geometric action
   conditioning**：每次 replan 不仅产生 3D 状态，还判断这个状态是否语义正确、
   是否应当影响动作，并在不可靠时安全退回 ImageWAM。

建议的新论文问题是：

> Dense auxiliary geometry can regularize a WAM, but can a policy expose a compact,
> target-specific 3D state to its Action Expert and selectively use it only when the
> inferred geometry is trustworthy?

对应中文：

> 稠密几何辅助任务能够改善 WAM 表征，但策略能否把紧凑、目标特定的 3D 状态直接
> 提供给 Action Expert，并且只在该状态可信时使用它？

## 2. 统一对比

| 维度 | WAM4D | X-WAM | RepWAM | 我们当前/计划方法 |
|---|---|---|---|---|
| 核心问题 | 用 training-only spatial registers 蒸馏 4D 几何 | 联合生成未来 RGB-D、state、action，并异步解码 | 重做语义 visual-action tokenizer | 目标级稀疏 3D 如何可靠地直接改善动作 |
| 3D/空间表示 | 每个未来帧的 dense register grid，默认三视角共 960 tokens | 多视角未来 RGB-D，再反投影为点云 | 无显式 3D；语义 visual latent + latent action | 8 个 world-space references + 8 个 target descriptors |
| 是否目标中心化 | 否，覆盖整幅三视角 mosaic | 否，预测完整未来场景 | 否，完整视频语义 latent | 是，只建模语言指定目标，不 mask 机械臂/夹爪 |
| 几何如何影响动作 | 间接：depth loss 更新共享 history features；action 被禁止读取 registers | 间接：depth branch 单向读取 main branch，main 不读取 depth | visual/action 在共享语义 latent 中联合建模 | 直接：target K/V + FiLM residual 进入 Action Expert |
| 推理是否保留显式几何状态 | 否；register、depth block、DA3 head 全删除 | 可关闭 depth branch 先输出动作，也可继续生成 RGB-D | 不适用 | 是；每次 replan 从 RGB+K/T 生成稀疏 target 3D，但不运行深度模型 |
| 训练几何监督 | future depth；RoboTwin simulator depth，真机 DA3 pseudo-depth | inverse depth；大规模数据用 Video Depth Anything，仿真 fine-tune 用 replay depth | 冻结视觉 foundation model 的 semantic feature alignment | target SAM mask、跨视角投影、K/T、一致性、弱 relative pseudo-depth |
| 可靠性/失败回退 | 无 per-decision geometry reliability | 无 per-decision geometry reliability | 无几何 reliability | q_geo 已实现；q_sem + safe-bypass 是 v3 核心 |
| 变量视角 | 固定三视角 mosaic（head + two wrists） | learnable view embedding；腕相机位姿由 EEF pose 推导 | 不以跨视角几何为核心 | 统一 2/3-view，view-valid、camera dropout、missing-view fallback |
| 计算路线 | 训练增加 register+DA3；推理删除它们 | 复制最后 10 个 DiT blocks；动作 10 步、视频 50 步 | 重新训练 tokenizer 和 1.3B/5B WAM，规模很大 | 复用 ImageWAM features；稀疏 8-token path，RG 本身 +0.421 ms/replan |
| 与我们的重叠风险 | **最高**：training-only geometry + lightweight WAM inference | 高：4D WAM、pseudo-depth、低延迟动作 | 中等直接重叠，高度相关于“语义 token 是否正确” | 区分必须落在 target-specific、direct-to-action、reliability-aware |

跨论文 latency 数字使用不同骨干、分辨率、步数和 GPU，不能直接排名。WAM4D 在单张
A800 上报告 525 ms/chunk；X-WAM ablation 在 RTX 3090 上报告 1033 ms/action；本项目
应继续使用同 checkpoint、同 action steps、同 A800 的内部对照。

## 3. 逐篇分析

### 3.1 WAM4D：最大的创新性碰撞，也是最有价值的对照

#### 它具体做了什么

WAM4D 在 LingBot-VA/Wan2.2 causal MoT 上增加 spatial register branch。三视角图像
被拼成 mosaic，每个 future depth frame 使用一个 register grid；8 个未来帧共 960
register tokens。Registers 在中间层查询 **history video tokens**，再通过 Depth
Anything V3 head 预测未来深度。

它刻意设置 causal mixture attention：

- future action 只能看 history video、history action 和自身 noisy action；
- action 不能看 future video 或 spatial registers；
- registers 只能看 history video 和 registers；
- 推理时 register、depth blocks、geometric head 全部删除。

因此 WAM4D 的本质是：**用几何作为训练期 readout，迫使通用 history visual feature
带有空间知识；动作只间接获得这种表征改善。**

#### 对我们创新性的影响

它直接覆盖了以下旧表述：

- training-only geometry for WAM；
- inference-time no depth reconstruction；
- pretrained geometric teacher improves action；
- lightweight 4D WAM。

这些只能成为 related work，不能再单独构成主贡献。

但 WAM4D 没有覆盖：

- language-selected target-only sparse state；
- calibrated world-space reference 与 semantic/action token 的显式拆分；
- inference-time 仍可被干预和诊断的 3D state；
- 3D token 直接进入 Action Expert；
- 每次决策的 geometry/semantic reliability 与 safe bypass。

尤其值得注意：WAM4D 的 bidirectional register ablation 允许 main stream 读取
register，控制成功率比相同 fixed-head 的默认 middle unidirectional 版本更高
（76.6% vs 75.2%），但作者因额外计算和较差几何指标没有采用。这反而支持我们的
研究问题：**直接几何到动作可能更有效，但需要用稀疏 target tokens 和 reliability
routing 控制计算与负迁移。**

#### 可参考的点

1. **严格 causal visibility。** 训练期 mask/depth/teacher token 不能成为 action 的
   非因果捷径。未来若恢复 future Target3D，只能让 action 读取模型因果预测的状态，
   不能读取 ground-truth future teacher feature。
2. **中层 readout/injection。** WAM4D 的 middle layers 12/14/16/18 在几何与控制间
   最平衡。我们的 v3-adapt 应先保持 v2 接口隔离变量；之后可做 all-layer vs 4 个
   middle action layers，可能同时减少 latency。
3. **强 teacher prior 比随机 head 重要。** 其十任务 clean ablation 中，无 depth 为
   71.7%，random-init head 70.0%，fixed pretrained 75.2%，trainable-pretrained
   80.1%。我们不应从头训练大 depth decoder，但可以用冻结 semantic/geometric
   foundation teacher 加一个小的可训练 projector/readout。
4. **Aux-only baseline。** 论文必须增加“训练期 geometry readout、推理无 target
   injection”的内部 baseline，区分通用表征正则化与 direct target conditioning。

#### 不建议照搬

- 不加入 960 个 future registers；这既与它重叠，也违背低时延和 target-specific
  设计；
- 不把完整 future depth reconstruction 作为我们的主任务；
- 不因它使用 DA3 就在线调用 DA3。其真机 depth 也是离线生成，部署分支被删除。

### 3.2 X-WAM：密集 4D 生成路线，与我们的反方向对照

#### 它具体做了什么

X-WAM 从 Wan2.2-TI2V-5B 出发，联合预测未来 multi-view RGB、depth、state 和 action。
它复制最后 10 个 DiT blocks 构成 depth branch；depth branch 单向 cross-attend main
branch，而 main branch 不读取 depth tokens。Depth 以 pseudo-RGB 方式进入同一 VAE
latent，并以 inverse-depth MSE 训练。

Asynchronous Noise Sampling（ANS）令动作使用较少 denoising steps，未来视频继续
完成更多步骤。训练时约束 video timestep 不小于 action timestep，使训练噪声分布匹配
异步推理。其大规模预训练约 5,874 小时、256 张 H20，benchmark fine-tune 还使用
32 张 H20。

#### 对我们的影响

X-WAM 占据了“统一 4D generation/reconstruction/action”和“显式 RGB-D WAM”的路线，
但它不是 target-centric，也没有显式可靠性。Depth 对 action 仍主要是共享 trunk 的
辅助监督，不是一个 action 可选择使用的目标状态。

它也说明单纯声称“多视角 RGB-D 提升 policy”不够新；我们必须证明的是：完整场景深度
不是必要条件，少量目标 3D state 对动作足够，并且可靠性决定何时使用它。

#### 可参考的点

1. **动态腕相机位姿。** X-WAM 用预测/给定 EEF pose 与固定 hand-eye calibration
   推导 wrist pose。这与我们的 sidecar K/T 合同一致，可在论文中明确，不必假设腕相机
   静止。
2. **分离 action latency 与生成 latency。** 报告动作何时可用，而不是把后续可视化
   解码全部算入 control latency。
3. **训练分布必须匹配推理路径。** v3 的 target-off、shuffled 和 reliability dropout
   必须在训练中真实出现，不能只在测试时突然关闭 Target3D。

#### 当前不值得移植 ANS

ImageWAM 推理已经把 observation/edit prefix 预填为 KV cache，video timestep 固定为
0，随后只循环 denoise action tokens。它已经避免等待完整 future-video denoising，
因此 X-WAM 的 10-step action / 50-step video ANS 不能直接带来相同收益。除非后续重新
引入昂贵 future rendering，否则 ANS 不是本月 P0。

### 3.3 RepWAM：不做 3D，但直接指出我们的语义瓶颈

#### 它具体做了什么

RepWAM 认为 reconstruction-oriented VAE latent 偏向像素外观，缺少 instruction-
following 和 action grounding 所需语义。它重新训练 RepViTok：

- visual autoencoder 同时做像素 reconstruction 和冻结 visual foundation model 的
  feature alignment；
- IDM 把相邻 semantic visual states 压缩成低维 latent action；
- FDM 把 latent action 解码为 token transport matrix + residual，以重建下一状态；
- 先在 visual/latent-action 空间预训练，再适配 continuous robot action。

同一 1.3B WAM 中，RepViTok 相比 WAN2.2 VAE 将 RoboTwin Easy/Hard 从 78.0/76.0
提高到 86.6/83.1。其 latent-action ablation 中，直接 joint prediction 比不用 latent
action 更差，而两阶段 latent-action pretraining 最好，说明“随便附加一个辅助头”可能
造成表征冲突。

#### 对我们的影响

RepWAM 不与稀疏 3D 直接重叠，但它强化了当前实验诊断：我们的 q_geo 能判断射线是否
自洽，却不能判断三角化的是否是正确目标。Target tokens 仍来自 FLUX reconstruction/
editing features，可能缺少稳定的 target semantics。

#### 可参考的点

1. **Target-level semantic feature distillation。** 不更换整个 FLUX VAE，而是用已有
   target mask 离线提取一个冻结 DINO/SigLIP/Perception-Encoder 的 target-pooled
   feature，训练小 projector 使 pooled Target3D token 对齐该 feature。
2. **语义 reliability。** q_sem 不只读几何统计，还读 target token 与 semantic
   teacher prototype 的一致性；最终保持保守组合 `q_final=q_geo*q_sem`。
3. **动作相关的状态变化监督。** Future3D 尚不应恢复，但之后可用当前/下一帧 target
   token 的 forward/backward consistency 表示目标变化，而不是重新预测完整 future
   RGB-D。
4. **避免一开始完全 joint。** 可在同一个 2k adaptation job 内先短暂 warm up
   semantic projector/reliability head，再逐步 ramp safe-bypass 和 action counterfactual
   loss；这不是重训一个新 tokenizer，也不是复刻 RepWAM 的大规模两阶段流程。

#### 不建议照搬

- 不替换 FLUX VAE 或从头训练 1.3B/5B WAM；RepWAM 使用 Panda-70M、约 100G+
  300G tokens 和 64/128 张 H20，超出本项目一个月验证范围；
- 不立即增加 latent-action tokenizer；它会同时改变 backbone、representation 和
  action interface，无法归因当前 3D idea。

## 4. 对论文故事的调整

### 4.1 不再建议的主线

以下表述已过于接近 WAM4D/X-WAM：

- “training-only 3D supervision for efficient WAM”；
- “4D-aware ImageWAM without depth at inference”；
- “将几何 foundation prior 蒸馏进 WAM”；
- “不需要在线 dense reconstruction”。

这些可以写成系统属性或效率优势，但不能作为唯一创新。

### 4.2 建议的新主线

建议将原 Story B 降为部署设定，将下列主线置于中心：

> **Reliability-aware target-centric 3D action conditioning.** Existing 4D WAMs
> either regularize generic visual features with auxiliary geometry or explicitly
> synthesize dense RGB-D futures. We instead expose a compact target-specific 3D
> state directly to the Action Expert and learn when that state should be trusted,
> preserving useful geometry while safely bypassing unreliable estimates.

对应四个贡献层次：

1. **Target-specific state，而非 generic dense geometry。** 8 个 target references/
   descriptors，仅对应语言目标；
2. **Direct action interface，而非仅辅助监督。** Target K/V/FiLM 直接改变 action，
   并能通过 off/correct/shuffled intervention 检验；
3. **Selective use，而非默认所有 geometry 都有益。** post-normalization q_geo 与
   learned q_sem 控制最终注入，并训练 safe bypass；
4. **Deployment-light but explicit state。** 推理无 SAM/depth/dense reconstruction，
   但保留可解释、可诊断的稀疏 3D state，而非把几何 branch 完全删除。

当前 v2-RG hard-set 的 `off/v2/RG = 80.0/87.5/90.0%` 为这一故事提供初步方向证据：
geometry 有用，且 reliability routing 没有损失 v2 success；但 40 个 paired episodes
不足以声明显著提升，learned semantic reliability 仍是必要环节。

推荐候选标题方向：

> Trust the Right Geometry: Reliability-Aware Target-Centric 3D Conditioning for
> World Action Models

## 5. 可执行修改建议

### P0：直接并入 v3-adapt

#### 5.1 Semantic target teacher sidecar

复用现有 SAM v2.3.3 mask，不重新生成 mask：

1. 对 RGB 运行冻结的轻量 semantic foundation encoder；
2. 在 target mask 内 pool feature，每个目标/相机只存一个 fp16 vector；
3. 多视角 teacher vector 做 robust mean，并保存 view-valid/support；
4. 用小 projector 对齐 pooled Target3D token：

```text
L_sem = 1 - cosine(P(pool(z_target)), stopgrad(f_teacher_target))
```

这是对 RepWAM semantic alignment 的局部、target-only、低成本改写，不替换 FLUX VAE。

#### 5.2 Learned semantic reliability

输入保持推理可得：target token、q_geo、cross-view agreement、reprojection error、
temporal drift、trust-region ratio、view-valid pattern。Training label 继续由已有
mask/geometry teacher 生成，并加入 semantic support：

```text
y_sem = teacher_valid
        * exp(-(reference_error / sigma)^2)
        * cross_view_mask_support
        * semantic_alignment_support

q_final = q_geo * q_sem
```

几何失败不能被 q_sem 重新提高；语义失败则能压低几何上看似正常的 reference。

#### 5.3 Safe-bypass counterfactual

在相同 observation、action noise 和 timestep 下：

```text
low y_sem:
    L_bypass = ||a_pred(target) - stopgrad(a_pred(off))||^2

high y_sem:
    L_rank = max(0, L_action(correct) - L_action(shuffled) + margin)
```

每卡只对一个子样本做 counterfactual，避免显存翻倍。训练中显式出现 target-off/
shuffled 路径，呼应 X-WAM“训练分布匹配推理路径”的经验。

#### 5.4 Training schedule

不重做大规模两阶段训练。建议在同一个 v3-adapt 2k job 中：

- 前 200--500 steps：warm up semantic projector + reliability head，主 backbone
  冻结或对新 loss 使用 detach；
- 后续 steps：渐进 ramp `L_sem/L_bypass/L_rank`，联合微调现有 target/action path；
- 从 v2 step-8k 初始化，先回答新机制是否能适配；正式公平模型仍从公共 ImageWAM
  checkpoint 重训。

### P1：必须新增的对比与消融

1. **Aux-only geometry baseline**：训练时深度/几何 readout 更新 ImageWAM visual
   features，但 action 不读取 Target3D；对应 WAM4D 路线；
2. **Target direct vs aux-only**：证明收益来自 action-specific state，而不是任何
   depth auxiliary loss；
3. **off / target-2D / target-3D**：继续保持查询数、接口、训练预算一致；
4. **q_geo / q_sem / q_geo×q_sem**：报告 AUROC、ECE、reliability-bin success 和
   negative-transfer rate；
5. **correct / shuffled / off intervention**：高可靠时 correct 应显著优于 shuffled；
   低可靠时 target action 应接近 off；
6. **all layers / middle four layers**：参考 WAM4D middle-register 结果，测试能否
   降低 target attention latency而不损失效果；
7. **2-view/3-view/camera-drop/calibration-noise**：这是相对固定 dense mosaic 方案的
   重要能力证据；
8. **RoboTwin 2.0**：使用相同训练数据和预算的内部 ImageWAM/2D/3D control；不要把
   本项目有限训练直接与 X-WAM 的 5,874 小时预训练数字做无条件排名。

### 当前不做

- 不引入完整 future RGB-D branch；
- 不增加数百个 spatial registers；
- 不替换 FLUX VAE；
- 不引入 latent-action tokenizer；
- 不因这些论文而立即恢复 Future3D；
- 不把 ANS 当作当前主要加速方向，因为 ImageWAM 推理已经 cache observation prefix
  并只迭代 action denoising。

## 6. 最终风险判断

| 论文 | 对旧故事威胁 | 对新故事威胁 | 结论 |
|---|---|---|---|
| WAM4D | Critical | Medium | 必须重点对比；用 direct target state + reliability 区分 |
| X-WAM | High | Low--Medium | 作为 dense explicit 4D 对照，强调我们不做完整 RGB-D rollout |
| RepWAM | Medium | Medium | 不抢 3D，但提示 semantic representation 是必须补的核心 |

如果 v3 最终只能证明“加一个 training-only geometry loss 有帮助”，创新性将被 WAM4D
严重压缩。如果能证明以下链条，工作仍具有清晰空间：

```text
target-specific sparse 3D
    > matched target-2D / aux-only geometry

correct target
    > shuffled target

learned reliability routing
    reduces off-only negative transfer
    while retaining high-confidence 3D gains

all without online mask/depth/dense reconstruction
```

因此三篇新工作带来的正确动作不是放弃 3D，而是把“有没有 3D”升级为：

> **Action Expert 应该得到哪一个目标的什么 3D 状态，以及什么时候不该相信它。**
