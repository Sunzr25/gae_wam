# GeoEffect-ImageWAM：完整方法、训练流程与实验判据

> 文档版本：2026-08-19  
> 实现状态：GeoEffect V1 已完成并通过真实 batch 的 forward/backward；RoboTwin 五任务
> 2D/3D mechanism screen 与 step-2500 paired evaluation 已完成；五任务长训因 held-out
> overfitting 判定 NO-GO。预注册 15-task、五 data-epoch 的 ImageWAM/Mask/GeoEffect 正式比较
> 正在运行，最终 policy 与 2D/3D attribution 结论尚未产生。  
> 文档目的：统一说明当前真正实现的方法、它与旧 Target3D/GeoAlign 的区别、3D 在论文中的
> 合理角色，以及什么实验结果才足以支持相应结论。

## 1. 一句话概括

GeoEffect-ImageWAM 不在推理时把 3D token 强制送入 action expert，而是在训练时构造一个稀疏的
目标物体几何变化变量，同时约束模型预测的 endpoint image edit 和 action chunk，使二者描述
同一个物理后果。

核心命题是：

> 对 image-based world/action model 而言，任务相关的相对几何变化，比绝对 3D 状态更适合作为
> 图像编辑与动作预测之间的共同监督空间。

这里的 3D 是 training-only supervision，不是部署传感器输入、独立重建网络或 action K/V token。

## 2. 为什么从 Target3D 转向 GeoEffect

### 2.1 ImageWAM 原本缺少什么

ImageWAM 同时学习两个输出：

- 把当前多视角图像编辑成任务 endpoint 图像；
- 预测从当前状态出发的一段 action chunk。

原生训练目标包含 RGB flow loss 和 action imitation/flow loss。Mask-ImageWAM 再加入目标 mask
编辑损失。但这些目标没有显式要求：

```text
endpoint 中物体发生的变化
            ==
action chunk 实际应造成的物体变化
```

共享 backbone 并不自动等价于共享物理语义。模型可以分别拟合“图像长什么样”和“动作通常怎么
走”，却没有形成可验证的跨分支对应关系。

### 2.2 旧 Target3D 的问题

旧 Target3D 路径构造少量绝对 3D reference/token，并把它们注入 action expert 或用于动作
residual。这个设计有三个风险：

1. 改变强 ImageWAM baseline 的推理分布，action expert 可能被不稳定几何扰动；
2. 绝对位置容易携带相机、场景和数据集 shortcut，而不一定表达动作后果；
3. 只要 action loss 可以绕过新增 token，联合训练就可能弱化其作用；强制使用又可能损害原能力。

RoboTwin 500-step screen 中，旧 Target3D 得到 `20/25`，低于 ImageWAM/Mask-ImageWAM 的
`21/25`。这不足以证明所有显式 3D route 都无效，但说明“增加 3D token 就会提升”不是可靠主线。

### 2.3 GeoAlign 还缺少什么

GeoAlign 使用 training-only 3D teacher 约束图像中间特征，部署图不增加 3D 分支，因此比显式
3D route 安全。但它监督的是 representation 是否含有几何信息，没有直接要求最终 action
prediction 使用这部分信息。模型可能把辅助几何保存在中间特征中，同时 action expert 继续依赖
原有 shortcut。

GeoEffect 因此把监督位置继续向输出侧移动：直接从模型当前预测的 clean endpoint 和 clean
action 中读出几何后果并施加损失。

## 3. 问题定义

对一个训练窗口，记：

\[
\mathcal{D}_t = \{I_t^v, M_t^v, K_t^v, T_t^v, q_t, \ell,
a_{t:t+H-1}, I_{t+H}^v, M_{t+H}^v\}_{v=1}^{V}.
\]

其中：

- \(I_t^v, I_{t+H}^v\)：第 \(v\) 个相机的当前和 endpoint RGB；
- \(M_t^v, M_{t+H}^v\)：只覆盖任务目标物体的当前和 endpoint mask；
- \(K,T\)：相机内参和 `world_to_camera` 外参；
- \(q_t\)：proprioception；
- \(\ell\)：语言指令；
- \(a_{t:t+H-1}\)：长度为 \(H\) 的 expert action chunk；当前实验中 \(H=16\)。

GeoEffect 要学习的不是完整动力学模型，而是一个低维结果变量：

\[
g^* = [\Delta m_1,\ldots,\Delta m_{V_{max}},\Delta p^{3D}],
\]

使模型预测的 image edit 和 action chunk 都能恢复出同一个 \(g^*\)。

## 4. 整体模型

### 4.1 训练图

```text
当前多视角 RGB ── mosaic/VAE ── current latent/context ───────────────┐
语言 + proprio ────────────────────────────────────────────────────────┤
                                                                       ▼
加噪 endpoint RGB+mask latent ── ImageWAM/MoT ── predicted edit flow
                                                       │
                                                       ▼
                                             predicted clean endpoint
                                                       │
                                      subtract current image latent
                                                       │
                                                       ▼
                                              Edit Effect Head ── g_edit

加噪 expert action chunk ─────────── action expert ─ predicted action flow
                                                       │
                                                       ▼
                                              predicted clean action
                                                       │
                                                       ▼
                                            Action Effect Head ── g_action

current/endpoint target masks + per-view K/T
                         │
                         ▼
        analytic 2D moments + optional visual hull
                         │
                         ▼
                    teacher g* + confidence

             g_edit ─┐
                     ├── GeoEffect loss ──→ edit/action 主干参数
           g_action ─┘
```

原始 RGB、mask、action 三个训练目标全部保留。GeoEffect 是第四个辅助目标，不替换 ImageWAM
的 endpoint 或 action 建模。

### 4.2 多视角图像如何进入主干

ImageWAM 的多视角 RGB 先按确定布局拼为一张 mosaic，再由共享 VAE/MoT 处理；不是每个视角
分别运行一套 4B backbone。RoboTwin 当前使用三视角 compact T-layout：

```text
┌──────────────────────────┐
│        head 192×256      │
├─────────────┬────────────┤
│ left 96×128 │right 96×128│
└─────────────┴────────────┘  = 288×256
```

GeoEffect teacher 不在 mosaic 上猜相机几何。数据处理层同时保留每个相机独立的 mask、`K`、
`T`、图像尺寸和 validity，因此视角身份和投影关系仍然明确。

### 4.3 Mask-ImageWAM 基础

当前 GeoEffect 建立在 Mask-ImageWAM 上：

- 当前 RGB 与当前 target mask 经过共享 VAE 后在 latent 通道维组合；
- endpoint RGB 与 endpoint target mask 构成联合编辑目标；
- 当前 mask 以 `p=0.5` 做整样本 dropout，drop 后使用 unknown-mask sentinel；
- 原始 loss 权重为 RGB `0.5`、mask `0.5`、action `1.0`。

mask 只表示任务目标对象，不要求给机械臂、夹爪和整个场景分割。

标准闭环评测使用 `mask_provider=none`。也就是说，模型训练时学习 target mask prediction，但
标准推理时不调用 SAM/SAM3，也不需要在线真值 mask。dataset/oracle mask 仅作为诊断上界。

## 5. Training-only GeoEffect teacher

teacher 是解析模块，不需要额外训练，不读取传感器深度，也不读取 simulator object pose。

### 5.1 每视角 2D effect

对每个有效 mask，计算归一化质心和面积：

\[
m_v(M) = [\bar u_v, \bar v_v, \log \alpha_v],
\]

其中 \(\bar u,\bar v\in[-1,1]\)，\(\alpha\) 是目标像素占整幅图像的比例。对应的相对变化为：

\[
\Delta m_v = m_v(M_{t+H}^v)-m_v(M_t^v)
           = [\Delta u_v,\Delta v_v,\Delta\log\alpha_v].
\]

这三个量分别近似描述目标在该相机中的水平移动、垂直移动和尺度/深度变化。

每个维度携带 validity 和 confidence。当前或 endpoint mask 无效、目标面积过小或视角无效时，
该视角权重置零，而不是伪造一个零位移标签。

### 5.2 相对 3D effect

在至少两个有效视角上，teacher 分别对当前时刻和 endpoint 时刻运行 mask visual hull：

1. 从目标 mask 中选择若干前景射线；
2. 沿射线在预注册深度范围内采样候选点；
3. 将候选点投影到其他相机；
4. 只保留受到跨视角目标 mask 支持的点；
5. 最多保留 8 个稀疏世界坐标点，并按 validity/confidence 计算加权 centroid。

设两个时刻的有效 centroid 为 \(c_t\) 和 \(c_{t+H}\)，则：

\[
\Delta p^{3D}
= \operatorname{diag}(s_x,s_y,s_z)^{-1}(c_{t+H}-c_t).
\]

当前 `xyz_scale=[0.20,0.20,0.20]` 米，只是把数值归一化到适合 loss 的尺度；它不是位移上限，
也不表示我们默认物体会移动 20 cm。

3D confidence 综合当前/endpoint hull 的有效点数量和点置信度。任一时刻无法形成可靠 hull 时，
三个 3D 维度全部失效并获得零权重。teacher 因此是 fail-closed 的。

这一步不是完整 3D reconstruction：我们不恢复 dense mesh、纹理或物理参数，只估计足以表达
目标相对位移的稀疏几何中心。

### 5.3 固定宽度接口

当前设置 `V_max=3`，所以：

\[
g^*=[3\text{ views}\times(\Delta u,\Delta v,\Delta\log A),
(\Delta x,\Delta y,\Delta z)]\in\mathbb{R}^{12}.
\]

两相机数据仍使用 12 维接口，缺失的第三视角显式 padding 为 invalid；不会复制第二视角或静默
截断。这样 2/3 相机可以共享同一模型合同。

在 2D-only 对照中，head 宽度仍为 12，仅最后三个 xyz 槽位的 teacher weight 为零。因此
GeoEffect-2D 与 GeoEffect-2D+3D 的结构和参数宽度一致，差异只来自 3D 监督。

## 6. 从模型输出恢复 clean endpoint/action

ImageWAM 采用 flow matching。对 clean target \(x_0\)、噪声 \(\epsilon\) 和噪声水平
\(\sigma\)：

\[
x_\sigma=(1-\sigma)x_0+\sigma\epsilon,
\qquad v^*=\epsilon-x_0.
\]

因此模型预测速度 \(\hat v\) 隐含的 clean prediction 是：

\[
\hat x_0=x_\sigma-\sigma\hat v.
\]

GeoEffect 在每个训练 step 中分别计算：

\[
\hat z_{end}=z_{end,\sigma}-\sigma_{edit}\hat v_{edit},
\]

\[
\hat a=a_\sigma-\sigma_{action}\hat v_{action},
\]

以及预测图像编辑量：

\[
\Delta\hat z_{edit}=\hat z_{end}-\operatorname{sg}(z_{current}).
\]

这里使用的是模型真正预测的 endpoint/action，而不是真值 endpoint/action，也不是任意中间
hidden state。因此 effect loss 的梯度能直接到达生成分支和 action expert。

只在 `sigma_edit` 和 `sigma_action` 同时位于 `[0.05,0.90]` 时启用该样本，避免极端噪声下
clean estimate 方差过大。当前权重在有效 band 内均匀分配。

## 7. Edit/Action Effect Heads

### 7.1 两个小 head 读取什么

- Edit Effect Head：读取当前图像 context 和 `predicted endpoint - current latent`；
- Action Effect Head：读取当前图像 context 和 predicted clean action chunk；
- 两者输出相同的 12 维 effect，分别记作 \(g_{edit}\) 和 \(g_{action}\)。

当前 context 默认 detach。这样辅助 loss 不会通过扭曲当前视觉表示走捷径，主要梯度进入模型
预测的 edit/action 及其对应网络参数。

### 7.2 防止忽略 edit/action 的结构约束

普通 head 可能仅根据任务文本或当前图像猜出“这个任务通常向右移动”，完全忽略 action 或 edit。
当前 head 使用 conditional difference：

\[
g(c,y)=f(c,y)-f(c,0).
\]

其中 \(c\) 是当前视觉 context，\(y\) 是 edit 或 action。如果网络忽略 \(y\)，两项严格相同，
输出必为零，无法拟合非零 teacher。

每个分支先用 masked attention pooling 汇聚可变长度 token，再经过 `LayerNorm + Linear + SiLU`
和宽度为 256 的 MLP。由于 LayerNorm 会削弱整体幅值信息，head 额外保留 condition 的
`log-RMS` 路径，使“大动作/大编辑”和“小动作/小编辑”仍然可区分。

### 7.3 为什么丢弃 head 后 action 仍会受益

Effect Head 不是推理组件，但训练时：

```text
L_action_effect
  → Action Effect Head
  → predicted clean action
  → action flow prediction
  → action expert parameters
```

因此 action expert 的参数已经受到几何后果约束。推理时不需要再次输出 \(g\)，类似训练时使用
辅助分类头或蒸馏 teacher，部署时只保留主干。

## 8. 损失函数

所有 effect 误差使用带置信权重的 Smooth-L1/Huber loss，`beta=0.1`。记 teacher 权重为 \(w\)，
则：

\[
L_{edit}=\frac{\sum_i w_i\rho(g_{edit,i}-g_i^*)}{\sum_iw_i},
\]

\[
L_{action}=\frac{\sum_i w_i\rho(g_{action,i}-g_i^*)}{\sum_iw_i},
\]

\[
L_{agree}=\frac{\sum_i w_i\rho(g_{edit,i}-g_{action,i})}{\sum_iw_i}.
\]

实现中 agreement 对两个方向分别 stop-gradient 后取平均，使两个分支都获得稳定梯度。多卡训练
使用 DDP global weighted mean，避免各 rank 有效 teacher 数量不同而改变监督强度。

当前 effect objective 为：

\[
L_{effect}=L_{edit}+L_{action}+0.5L_{agree}.
\]

完整目标为：

\[
L=0.5L_{RGB}+0.5L_{mask}+1.0L_{act}
+\lambda_{effect}r(k)L_{effect},
\]

其中 `lambda_effect=0.02`，`r(k)` 在前 100 step 从 0 线性增加到 1。

实现会计算 correct action 与 batch 内 shuffled action 的 teacher error gap，用于检查 Action Head
是否真正依赖对应 action。当前 `shuffled_action_weight=0`，所以 ranking 只记录诊断值，不影响
主实验；在负样本合同校准前不贸然加入额外优化目标。

## 9. 训练与推理完整流程

### 9.1 训练

1. 读取当前/endpoint 多视角 RGB、target masks、相机标定、language、proprio 和 expert action；
2. 按 ImageWAM 布局构造当前和 endpoint mosaic；
3. 形成 RGB+mask joint latent，并对 endpoint latent/action 加噪；
4. 共享 MoT 同时预测 endpoint flow 和 action flow；
5. 计算原始 RGB、mask、action loss；
6. 用真值 current/endpoint target masks 与 K/T 解析生成 \(g^*\)；
7. 从预测 flow 恢复 clean endpoint/action；
8. 两个 Effect Head 分别预测 \(g_{edit}\) 和 \(g_{action}\)；
9. 计算带 validity/confidence 的 GeoEffect loss；
10. 联合一次反向传播和 optimizer update。

当前实现是单阶段联合训练，不要求先训练 ImageWAM、再冻结后训练 GeoEffect。正式实验的三路
模型都从同一个 released RoboTwin ImageWAM 4B checkpoint 初始化，而不是从 500-step 短实验
checkpoint warm start。

当前正式合同为了保持 K/T、mask 和图像几何一致，仅使用 photometric augmentation，不做 crop
或 rotation。这是现阶段的实验选择，不是方法上禁止几何增强；未来若同步更新图像、mask、K 和
投影关系，可以加入几何增强。

### 9.2 标准推理

```text
当前多视角 RGB + language + proprio + unknown-mask sentinel
                              │
                              ▼
                原 Mask-ImageWAM/ImageWAM MoT
                              │
                              ▼
                      iterative action denoising
                              │
                              ▼
                         action chunk
```

标准推理不需要：

- endpoint/future RGB 或 mask；
- SAM/SAM3 或在线真值 mask；
- 相机 K/T、深度或 visual hull；
- GeoEffect teacher；
- Edit/Action Effect Heads；
- Target3D token 或额外 3D K/V cache。

action-only 部署不会先生成 endpoint image/mask，再根据生成结果执行动作。endpoint edit 与
action 在训练时被共同约束；推理时 action expert仍直接从当前 observation prefix 生成动作。

因此 GeoEffect 相对 matched Mask-ImageWAM 的新增推理时延理论上为零。相对纯 ImageWAM，
Mask-ImageWAM 的 joint latent/projection 本身可能有少量结构开销，但不包含额外分割大模型。

## 10. 3D 在这项工作中的准确角色

### 10.1 3D 不是更多输入模态

GeoEffect 的 3D label 是：

```text
current target geometry → endpoint target geometry 的相对变化
```

它不是：

- 当前场景的完整 point cloud；
- 一组要送入 action expert 的 deformable reference；
- 未来 3D token sequence；
- 真实深度或真机额外传感器；
- 严格接触动力学和物理 rollout。

### 10.2 为什么 3D 可能比只有 2D 更有价值

同一次世界坐标位移会在不同相机产生不同的 2D displacement。仅监督每个视角的
`du/dv/dlogA`，模型仍可能分别拟合相机特定规律。共享 \((dx,dy,dz)\) 提供一个跨视角不变的
共同结果变量，并能在图像 latent 和机器人 action 两个不同表示域之间充当桥梁。

但这只是可证伪假设。若 2D-only 与 2D+3D 在严格对齐实验中相同，就只能声称 effect binding
可能有效，不能声称 3D 必要。

### 10.3 与“4D WAM”的边界

GeoEffect 不建模连续 4D 场景，不输出完整时空轨迹。它选择了更轻的目标：只用 endpoint 相对
几何后果给 image/action 两个输出建立联系。若实验表明这已经能改善 policy，就说明对于当前
问题，“稀疏 3D consequence supervision”可能比部署时完整 4D representation 更经济；但不能
据此泛化地否定 4D 对接触、遮挡、连续运动或长时序任务的价值。

## 11. 与现有几个版本的区别

| 方法 | 新增监督/结构 | 3D 作用位置 | 是否改 action forward | 推理需 3D | 主要风险 |
|---|---|---|---:|---:|---|
| ImageWAM | RGB endpoint + action | 无 | 否 | 否 | edit/action 可各自拟合 |
| Mask-ImageWAM | target mask prediction | 联合视觉生成 | 间接 | 否 | mask 语义未必进入 action |
| Target3D | absolute 3D refs/tokens | action K/V 或 residual | 是 | 通常是 | 扰动强 baseline、可被绕过 |
| GeoAlign | training-only feature alignment | 中间视觉 hidden | 否 | 否 | action 未必使用几何 |
| **GeoEffect** | edit/action 的共同 effect | 最终预测侧辅助损失 | 不改推理图 | 否 | teacher 近似、effect 可能过粗 |

GeoEffect 的主要创新不应表述成 `Mask + ImageWAM + 3D`，而应表述成：

> 用 training-only、task-centric、relative 3D consequence space，显式绑定 world edit 与
> action prediction，同时保护原始部署图。

## 12. 关于 future prediction 与多模态未来

当前 GeoEffect 使用 demonstration 中选定的 `t+H` endpoint 作为这条训练轨迹的结果，不预测多套
future hypothesis。它解决的是：

```text
给定这一条真实训练轨迹，预测的 edit 和 action 是否描述同一后果？
```

它没有解决：

```text
同一当前状态下，是否存在多个都合理但不同的未来？
```

旧 Future3D token 即使包含多个 spatial slot，也仍可能只回归一种 endpoint state；slot 数量不
等于 future mode 数量。只有当 matched sham-replan 数据证明相同当前状态存在显著不同且都合理
的 endpoint effect 时，才有理由扩展为 \(K\) 个 effect hypotheses，并使用 mixture/set loss 与
action-conditioned selection。该 V2 目前尚未实现，不应写成现模型能力。

## 13. 已完成的 500-step 机制验证

### 13.1 闭环结果

当前 screen 为 5 个任务、每任务 5 episodes，共 25 条轨迹：

| 模型 | Mean success | 成功数 |
|---|---:|---:|
| ImageWAM | 0.84 | 21/25 |
| Mask-ImageWAM | 0.84 | 21/25 |
| Target3D V5.4 | 0.80 | 20/25 |
| GeoAlign | 0.76 | 19/25 |
| GeoEffect-2D | 0.80 | 20/25 |
| **GeoEffect-2D+3D** | **0.84** | **21/25** |

GeoEffect-3D 相比 matched 2D control 多成功一条 `handover_block`，但与 ImageWAM 和
Mask-ImageWAM 持平。由于一条轨迹就对应总体 4 个百分点，这只能算正向机制信号，不能视为
统计显著提升。

### 13.2 teacher 与训练信号

在 3D 模型 step 500 的最后一个 10-step 日志窗口：

- 2D pair valid fraction：`0.7104`；
- 3D pair valid fraction：`0.7771`；
- 3D pair mean confidence：`0.5207`；
- overall teacher valid fraction：`0.7271`；
- weighted GeoEffect loss：`0.0031`；
- 总 loss：约 `0.6050`；
- 无 NaN、梯度爆炸或 NCCL 训练失败。

相同结构的 2D-only control overall teacher valid fraction 为 `0.5328`。这里的提升主要因为 xyz
槽位从无效变为有效，并不单独证明 3D 标签更准确或 policy 必然更好。

### 13.3 endpoint 图像指标

在同一批 32 个 held-out 样本的 mask-free endpoint audit 中：

| 指标 | Mask-ImageWAM | GeoEffect-3D |
|---|---:|---:|
| RGB PSNR | 30.1117 | 30.1424 |
| RGB SSIM | 0.95419 | 0.95428 |
| Future-mask Dice | 0.90223 | 0.90174 |
| Cross-view residual L1 | 0.03874 | 0.03883 |

差异极小。当前只能说 GeoEffect 没有明显损害生成能力，不能宣称已经提高图像编辑一致性。

## 14. 当前正式实验

五任务 step-2500 frozen-seed paired evaluation 已得到 ImageWAM `80/100`、GeoEffect
`87/100`，paired delta `+7 pp`；exact McNemar `p=0.0654`，task-stratified 95% CI
`[-1,+16] pp`。这是正向但 underpowered 的 development signal。五任务继续训练到更长
checkpoint 后，held-out action 与 endpoint 同时恶化，因此 30k 配方已经 NO-GO，不能再把
“更多 steps”当作补足 benchmark 的方式。

当前正式实验改为预注册的 RoboTwin 15-task clean-adaptation panel：

1. clean-adapted ImageWAM；
2. Mask-ImageWAM；
3. GeoEffect-2D+3D；
4. 后续 architecture-matched GeoEffect-2D attribution control；
5. untouched released ImageWAM retention diagnostic。

共同合同为：

- 15 tasks × 50 official clean demonstrations，共 750 episodes / 199,153 frames；
- episode-level 10% validation，180,033 train windows；
- 相同 released RoboTwin ImageWAM 4B 初始化、split、seed 42、global batch 384；
- 五个 data epochs，即 469 optimizer steps/epoch、2345 total steps；
- 相同 scheduler、photometric augmentation 与 checkpoint selection；
- clean/random 各 20 个 policy-independent frozen seeds/task 作为 development gate；
- 标准推理三路均不调用 SAM、depth、K/T 或 GeoEffect teacher/head。

Primary comparison 是 `GeoEffect-3D - Mask-ImageWAM`；3D attribution 是
`GeoEffect-3D - GeoEffect-2D`。只有两项都正向，才能声称 world-frame 3D supervision 有额外
policy 价值。当前 15-task 结果尚未完成，不应提前写成论文结论。

## 15. 论文结论的分级判据

### Level 0：工程可用

- teacher、loss、gradient 有限；
- 不增加 GeoEffect 推理模块；
- 不明显损害 endpoint quality 或 closed-loop success。

500-step screen 初步通过这一层。

### Level 1：effect binding 有效

需要 GeoEffect 稳定优于 Mask-ImageWAM，且提升出现在共同 seeds/episodes，而不是评测缺失或
随机轨迹差异上。

### Level 2：3D supervision 有额外价值

需要 2D+3D 在相同结构、预算和 seed 下稳定优于 2D-only。否则论文主张必须收缩为
“geometric-effect binding”，3D 只能作为中性或任务相关的消融。

### Level 3：模型真正学习 geometry-action response

除了 clean success，还应在 matched physical intervention 上验证：

\[
\Delta geometry\rightarrow\Delta model\ action
\]

是否与 expert action response 同方向。这比单纯看 clean benchmark 更能区分模型是否读取了
task-relevant geometry，而不是只获得一般正则化收益。

## 16. 已知局限与风险

1. **teacher 是近似几何。** Visual hull centroid 不等于精确物体 pose，遮挡、细长物体和 mask
   偏差会影响结果；confidence 只能减弱而不能消除误差。
2. **effect 表达较粗。** 质心、尺度和位移不能表达旋转、姿态、接触点、力、摩擦及复杂关节物体
   状态；`open_microwave` 等接触保持任务可能不会因此改善。
3. **训练使用 endpoint mask。** 这是合法的训练监督，但必须明确它不是推理输入，也不能把结果
   描述成无标签 3D 学习。
4. **action-effect 非唯一。** 多条动作轨迹可能产生相同 endpoint effect；当前目标约束后果，不
   强迫动作路径唯一，这正是有意设计，但也意味着它不会监督所有轨迹细节。
5. **短实验统计量太小。** 25 episodes 的一条轨迹差异不能支持论文结论。
6. **高 baseline ceiling。** 5 个 screen 任务中 4 个接近满分，真正增益可能只能在更难任务、
   domain shift 或 intervention evaluation 中显现。
7. **GeoEffect 与 Mask 绑定。** Full 模型同时具有 mask prediction 和 effect supervision；必须用
   Mask baseline 与 2D-only 对照拆开贡献。
8. **尚未建模多模态未来。** 当前每条 demonstration 监督一个 endpoint consequence。

## 17. 根据实验结果的后续决策

### 若 GeoEffect 明显优于 Mask baseline

1. 补 30k 2D-only control；
2. 扩展多 seed 和更难 RoboTwin tasks；
3. 运行 matched intervention sensitivity；
4. 做 mask-free/oracle、2/3 views 和 teacher confidence 消融；
5. 再判断是否需要多模态 effect hypotheses。

### 若 GeoEffect 与 Mask baseline 持平

- 不能声称 policy 提升；
- 检查 action-effect correct-vs-shuffled gap、分任务 teacher coverage 和难例；
- 判断 effect 是否只改善了表示/一致性而没有改变动作；
- 只有诊断支持时才考虑启用 calibrated ranking、提高 action-side 权重或扩展 effect 表达。

### 若 GeoEffect 明显更差

- 首先区分 teacher 噪声、优化冲突和任务 effect 表达不足；
- 不应只靠盲目增大/减小 `lambda_effect` 寻找好看结果；
- 保留 Mask-ImageWAM 作为安全主线，并将 3D 结果作为设计边界。

## 18. 当前实现索引

- 核心 teacher 与 Effect Heads：
  [`src/gae_wam/models/backbones/geometric_effect_alignment.py`](../src/gae_wam/models/backbones/geometric_effect_alignment.py)
- ImageWAM 训练接入与 clean prediction：
  [`src/gae_wam/models/backbones/imagewam.py`](../src/gae_wam/models/backbones/imagewam.py)
- 3D 模型配置：
  [`configs/model/mask_geoeffect_imagewam_flux2_klein_4b.yaml`](../configs/model/mask_geoeffect_imagewam_flux2_klein_4b.yaml)
- 2D matched control：
  [`configs/model/mask_geoeffect_2d_imagewam_flux2_klein_4b.yaml`](../configs/model/mask_geoeffect_2d_imagewam_flux2_klein_4b.yaml)
- 30k 三路冻结合同：
  [`configs/eval/robotwin_geoeffect_threeway_long_v1.json`](../configs/eval/robotwin_geoeffect_threeway_long_v1.json)
- 单元/集成测试：
  [`tests/test_geometric_effect_alignment.py`](../tests/test_geometric_effect_alignment.py)、
  [`tests/test_geometric_effect_imagewam_integration.py`](../tests/test_geometric_effect_imagewam_integration.py)、
  [`tests/test_geometric_effect_configs.py`](../tests/test_geometric_effect_configs.py)

## 19. 最适合当前版本的论文故事

建议用以下逻辑组织，而不是把方法描述成模块堆叠：

1. Image-based WAM 联合产生 world edit 与 action，但缺少共同后果约束；
2. 显式推理期 3D token 可能破坏强 baseline，training-only feature alignment 又离 action 太远；
3. 目标物体的相对 geometric effect 是图像域和动作域都可对应的共同变量；
4. GeoEffect 从模型真实的 clean endpoint/action prediction 读出 effect，使用解析的稀疏 2D/3D
   teacher 联合约束二者；
5. teacher 与 heads 只在训练中存在，因此保持标准 mask-free action inference；
6. 通过 Mask baseline、2D-only、2D+3D、旧显式 Target3D 以及 matched intervention 构成可证伪
   的证据链。

最保守、准确的当前表述是：

> GeoEffect 已经把“3D 是否能帮助 ImageWAM”从一个容易被绕过的输入拼接问题，改写为一个
> 可测量的跨输出物理一致性问题。500-step 结果说明该设计能够保住强 baseline，并出现相对
> 2D control 的弱正向信号；是否真正提升 policy 仍取决于完整训练和配对评测。
