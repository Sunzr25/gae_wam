# 16 步 Object-consequence diagnostic 复核

日期：2026-09-22。范围：已有 20260916_r1 产物、配置、训练日志、冻结诊断源码和当前兼容实现。未加载 policy checkpoint、未新推理、未回放、未训练、未修改历史报告或运行任务。

## 结论

暂未发现方法串位、动作文件错配、16 步终点错误或统计公式算错。旧总体负向点估计保留。测试测量的真实物体 closure 不是训练 agreement 的同一个量，不能从“加了 agreement”推出外部 closure 必然下降。

确认的限制：训练通过可学习代理 head 对齐；训练的一步去噪与自由采样不同；部分任务的训练 union target 和诊断单实例不一致；action effect head 不区分动作顺序；生成图 mask 仍有测量不确定性。它们说明解释边界，并未证明哪一项导致了负向结果，不能当作删除负向结果的依据。

## 已有产物的全量 CPU 复算

来源：`artifacts/mechanism_effect_validation/20260916_r1/`，输入来自 `artifacts/mechanism_probe/20260915_r2/`。

| 检查 | 结果 |
|---|---|
| 80 个 identity / horizon / snapshot / 原始 observation equality 记录 | 80/80 一致；horizon=16 |
| 4 模型及示范的已执行动作数组与记录的源文件逐元素比较 | 400/400 一致，均为 16×7 |
| 轨迹末位置与所记终点、executed_steps | 400/400 一致 |
| 预测图与动作侧 checkpoint / inference seed / 原始 observation 文件身份 | 320/320 一致；formal step034720、seed42、Qwen512 |
| 保存的首次确定性重复检查 | qpos / target position 差 0，endpoint RGB 相同 |
| 从保存 masks、世界坐标重新算逐状态距离及各模型均值 | 与 CSV/JSON 最大绝对差 0 |
| 当前重建状态与早期锁定状态所记目标起点位置差 | 全部 0 mm |
| 示范短回放位移长度与早期 selection signal 的差 | 最大约 0.440 mm；不是全部轨迹逐位历史复现认证 |
| 原有 CPU 回归测试 | 4 passed，0.70 s |

这不是重新运行模拟器来认证旧记录；本轮只检查保存的证据。`/intern` 与 `/data` 是两个可访问路径，字符串不同不等于不同文件，本轮用 samefile 核对 observation 身份。

代码检查：RGB 和 oracle mask 同样旋转 180 度、同样裁剪坐标；224×448 横拼图左半幅是 agentview，右半幅是 wrist，指标只取固定 agentview。预测图 sidecar 均为 full_sample_from_noise；实际代码未提供 future GT。动作沿正式 evaluator 反归一化、夹爪符号转换及二值化后保存，回放不再转换一次。

人工打开了 `libero_10__task05__active_manipulation__s1` 两模型预测与执行的四张原图：书本可见位置确有差异；不能将该项直接认定为数值算错。没有人工认证所有生成图目标 mask。

## 训练 agreement 与外部 closure 的区别

母 run：`/data/user/gae_wam/ImageWAM/runs/libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1/`。

训练兼容实现中的关系：

```
predicted clean endpoint = noisy future latent − sigma_video * predicted video flow
predicted clean action   = noisy expert action − sigma_action * predicted action flow
g_edit   = edit_head(current latent, clean endpoint − current latent)
g_action = action_head(current latent, clean action)
agreement = 0.5 * [Huber(g_edit, stopgrad(g_action))
                 + Huber(g_action, stopgrad(g_edit))]
```

母配置 agreement_weight=0.5、global loss_weight=0.02，ramp 后 nominal coefficient=0.01；两侧 teacher grounding 权重均为 1。有效维度、confidence 和 sigma band [0.05, 0.9] 决定加权支持集。当前 context detach、shuffled_action_weight=0，mask_enabled=false。它不是把动作送入可微模拟器后监督真实终点。

历史训练日志 step34720 实际记录：agreement=0.0354，edit_teacher=0.0251，action_teacher=0.0535，geo_total=0.0962，global weight=0.02；三项满足约 0.0251+0.0535+0.5×0.0354=0.0963（日志四位舍入）。所以没有证据表明 agreement 被忘记加入。按舍入日志估算其 scalar contribution 约 0.000354；这不是梯度占比。

外部诊断则是：

```
I_future = video-only free sampling(current image, language, proprio)
a_exec   = formal action-only sampling + execution conversion
I_exec   = simulator(snapshot, a_exec[0:16]).RGB
closure  = L2(centroid(SAM(I_future)), centroid(oracle_mask(I_exec)))
```

预测图没有接收这条实际动作作为条件；两条推理路径独立调用。相同 seed 仅保证可复现，不构成联合条件采样。训练时两条去噪路径各自含有加噪后的示范未来/动作，测试则从纯噪声开始多步采样。没有训练中的 simulator rollout 闭环损失，也没有在推理时优化两者真实距离。

训练 effect 是多视角归一化质心/面积变化加 reconstructed 3D；图里的 closure 只测一个相机的单目标像素质心欧氏距离。只取对应维度、单位缩放并不能弥补代理 head 与实际物理执行的差别。

来源位置：`src/gae_wam/models/backbones/imagewam.py` 的 `_geometric_effect_training_loss`、`infer_video_flux2`、`infer_action_flux2`；`geometric_effect_alignment.py` 的两个 head 和 `forward`；`scripts/analysis/summarize_mechanism_effect_validation_20260916.py::distances`。

## 确认的表示及测量局限

### Action effect head 对时间排列不敏感

`ConditionalDifferenceEffectHead` 对 [B,H,A] 原始预测 clean action 做 `MaskedAttentionPool`，该 head 内没有时间位置编码。任意同步置换 tokens/validity 不改变池化结果。因此先夹后抬、先抬后夹等顺序不同的相同动作集合，理论上得到相同的辅助 effect。

CPU 隔离测试从源 AST 提取原始类，随机初始化 128/7/12/256 尺寸 head，使用保存的 16×7 动作数组并倒序。数组确实改变，但输出最大差仅 **2.7755575615628914e-17**（float64）。未加载 checkpoint、未调用策略。当前这两个类与 20260820 备份 AST 相同。

这不代表 ActionDiT 本身无时序信息，也不证明此次差值由它造成；它证明辅助 action head 并不是有时间顺序的动力学执行器。

### 部分训练目标是 union，诊断只选一个实例

母训练实际 mask store 为 `.../libero_sam3_masks_v2_3_final/merged/`。其 manifest 声明 target union，prompt_map 例如同时包含 alphabet_soup 和 tomato_sauce；诊断只取锁定的 primary_target_instance。80 个状态中有 20 个来自多目标映射，共同视觉有效集里是 16/44。

这不是误读其他目标文件，但意味着诊断不是逐维复算母 teacher 定义。不能把这个差异当作全面解释：在剩余单目标共同有效 28 个状态中，closure 仍为 ImageWAM 3.466 px、EffectWAM 3.970 px、Grounding-only 3.631 px。多目标 16 个状态为 4.971、5.279、4.932 px。此拆分仅为事后敏感性检查，未替换主结果。

### 分割校准不足以认证生成图

共同视觉有效集 44/80、24 个任务；GT3D 76/80、38 个任务。真实执行图的 SAM-vs-oracle 校准，在这 44 个状态中：

| 方法 | IoU≥0.5 | 质心误差均值 / 中位数 / P95（px） |
|---|---:|---|
| ImageWAM | 43/44 | 0.562 / 0.238 / 2.077 |
| EffectWAM | 44/44 | 0.451 / 0.244 / 1.622 |
| Grounding-only | 43/44 | 0.600 / 0.295 / 1.743 |
| 2D-only | 44/44 | 0.491 / 0.268 / 1.836 |

0.34–0.43 px 的总体 closure 差与上述测量误差量级接近，但真实图校准不能给生成图定误差上界，不能据此直接扣除误差或宣称负向结果是 SAM 造成。执行端 closure 使用 oracle，不是两端都使用 SAM。GT3D 完全不依赖 SAM，仍未显示完整方法相对消融的稳定优势。

## 阶段异质性（描述性，未择优替换总体）

| 阶段 | 状态数 | ImageWAM closure | Grounding-only closure | EffectWAM closure |
|---|---:|---:|---:|---:|
| contact_onset | 22 | 4.045 px | 3.288 px | 3.445 px |
| active_manipulation | 22 | 3.982 px | 4.920 px | 5.448 px |
| 全部共同有效 | 44 | 4.013 px | 4.104 px | 4.446 px |

EffectWAM 相对 ImageWAM 是 19 个状态 closure 更低、25 个更高，不是所有状态都输。相对 Grounding-only 两阶段均值都更高。不能凭以上拆分宣称阶段显著性或选择只报告 contact_onset。

## Provenance 仍需明确

诊断保留了 checkpoint 身份、resolved config、记录与部分源码。母训练 20260824 全量源码未被完整恢复；Grounding-only 冻结包 README 明确是当前兼容实现而不是恢复的历史源码。当前 head AST 与更早备份吻合、母训练日志确有相应 loss，是支持性证据，但不能写成母训练完整历史源码逐位认证。

## 下一步，不在本轮执行

最有信息的验证是固定同一批样本，分别测：训练式一步去噪的 head agreement、自由采样后的 head agreement、以及外部真实执行 closure；并保留生成图 mask 人工质检。这样才能区分训练代理未学好、采样分布迁移、代理到物理后果的失真。比较对象和预算需先固定，不能为了得到正向结果调整阈值、换状态或换指标。

本轮没有通过改指标或删样本使旧负向结果变正。没有启动 GPU 作业或改动 trainer/evaluator/checkpoint/teacher。
