# Target3D-v2-RG held-out hard-set 评测分析

> 完成时间：2026-08-03 UTC  
> Run ID：`target3d-v2-rg-hard-20260802_233732`  
> 用途：层 A/B 机制 go/no-go，不作为最终 LIBERO headline

## 1. 协议

- 同一 Target3D-v2 step-8k checkpoint；
- 8 个预注册 hard tasks，绝对 trials 3--7；
- off、原 v2、post-normalization reliability-gated v2-RG 各 40 episodes；
- 三路 seed 和 initial-state fingerprints 完全相同；
- resolved model config 只允许 `target_module.enabled` 与
  `target_reliability_gate_enabled` 两个预注册开关不同；
- 三路失败任务均为 0，自动协议检查 `PASS`。

## 2. 闭环结果

| 模式 | 成功 | 成功率 |
|---|---:|---:|
| ImageWAM / Target3D-off | 32/40 | 80.0% |
| Target3D-v2 | 35/40 | 87.5% |
| Target3D-v2-RG | 36/40 | 90.0% |

配对比较：

- RG vs v2：`+2.5 pp`；35 both-success、1 RG-only、0 v2-only、4 both-fail；
  McNemar exact `p=1.0`，task-cluster bootstrap 95% CI `[0.0,+7.5] pp`；
- RG vs off：`+10.0 pp`；29 both-success、7 RG-only、3 off-only、1 both-fail；
  McNemar exact `p=0.34375`，95% CI `[-5.0,+27.5] pp`；
- v2 vs off：`+7.5 pp`；McNemar exact `p=0.54883`，95% CI
  `[-10.0,+25.0] pp`。

RG 唯一相对 v2 的变化是 `libero_goal/3 trial 4`：off 与 RG 成功，v2 失败。
因此当前证据支持“门控没有破坏原 v2，并出现一个安全回退收益”，但不支持统计显著
优于 v2 的表述。

## 3. 每任务成功数

| 任务 | off | v2 | RG |
|---|---:|---:|---:|
| libero_10/4 | 5/5 | 4/5 | 4/5 |
| libero_10/8 | 4/5 | 5/5 | 5/5 |
| libero_10/9 | 4/5 | 4/5 | 4/5 |
| libero_goal/3 | 5/5 | 4/5 | 5/5 |
| libero_goal/9 | 2/5 | 5/5 | 5/5 |
| libero_spatial/4 | 5/5 | 4/5 | 4/5 |
| libero_spatial/5 | 3/5 | 4/5 | 4/5 |
| libero_object/0 | 4/5 | 5/5 | 5/5 |

suite 级 RG vs off 为 Goal `+30 pp`、Object `+20 pp`、LIBERO-10 `0 pp`、
Spatial `0 pp`。收益不只来自一个 trial，但 hard-set 是有意选择的压力任务，不能用来
估计完整 40-task benchmark 的无偏平均增益。

## 4. 门控是否真实生效

RG 共记录 842 次 replan：

- reliability mean gain：`0.65745`；
- strong suppression fraction：`35.04%`；
- KV RMS：gain 前 `0.49969`，gain 后 `0.32921`；
- FiLM RMS：gain 前 `2.13803`，gain 后 `1.41150`；
- triangulation fallback：`31.59%`。

KV/FiLM 的实际缩放比例与 gain 一致，证明 reliability 位于 normalization 之后，
没有再次被 RMS 对齐抵消。离线同观测反事实中，可信几何严格复现 v2 动作，fallback
严格复现 off 动作。

## 5. 尚未解决的问题

按 RG episode mean gain 做描述性分组时，3 个 gain `<0.34` 的 episode 都是
`off success / v2 fail / RG fail`。它们虽然分别抑制约 71%、88%、76% 的 replan，
但剩余注入或早期动作分叉仍足以导致失败。该分组是轨迹生成后的诊断，不能作为因果
统计，不过它明确说明单一 geometry threshold 还不是完整的 safe bypass。

另有一个三路共同失败的 `libero_10/9 trial 4`，RG mean gain 约 0.915；几何高置信
不等于目标语义或动作本身正确，这正是 semantic reliability head 要解决的问题。

## 6. 延迟

- 受控同观测微基准：RG 相对 v2 `+0.421 ms/replan`；
- 正式闭环日志：off/v2/RG 为 `336.16/385.43/399.52 ms/replan`。

闭环值包含不同轨迹、成功时刻、replan 状态与集群运行噪声，不能把 RG-v2 的
`14.09 ms` 全部归因于一个逐样本乘法。门控本身的预注册 `<2 ms` 条件以受控微基准
判定为通过；后续 v3 仍需在同观测 benchmark 中重新测量。

## 7. 决策

层 A/B 机制 go/no-go 通过：保留 post-normalization geometry gate，并进入层 C。
下一版本加入 training-only teacher 监督的 semantic reliability head，以及低可靠
target-on 对齐 target-off 的 safe-bypass loss；推理继续只用 RGB、语言、K/T 和
proprio。Future3D 继续暂缓，直到 current Target3D 的语义正确性和安全回退通过。

原始证据：

```text
evaluate_results/target3d_v2_reliability/target3d_libero_target3d-v2-libero-seed42/
  target3d-v2-rg-hard-20260802_233732-comparison.json
  target3d-v2-rg-hard-20260802_233732-comparison.md
```
