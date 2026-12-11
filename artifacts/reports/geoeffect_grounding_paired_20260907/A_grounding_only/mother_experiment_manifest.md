# Grounding-only：审计已完成，正式准备被阻塞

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
