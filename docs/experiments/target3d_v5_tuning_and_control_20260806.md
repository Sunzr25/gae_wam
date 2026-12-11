# Target3D-v5 定向调参与严格对照执行单

## 目标

当前 V5 在同 checkpoint 的 40 个 hard episodes 上，routed 相对 Target3D-off 为
`+2.5 pp`，相对 ungated 为 `+5.0 pp`；但 routed 平均只保留约 `22.8%` 的 3D 注入，
`77.75%` replan 被完全抑制。这个结果支持 reliability routing 的必要性，但样本太少，
且 same-checkpoint off 不是独立训练 baseline。

因此本轮只解决两个问题：

1. 当前 route 是否过于保守；
2. 在完全相同训练预算下，V5 是否优于不含 Target3D 的 ImageWAM。

不同时搜索学习率、loss weight、token 数、注入强度和 augmentation。一次改太多变量既昂贵，
也无法解释结果。

## A. 无需重训练的 reliability 阈值 validation

固定 V5 step-30k checkpoint、8 个 hard tasks、absolute trials 13--17、seed 42 和相同
初始状态。复用已有 off 与默认 route，只新增：

| 名称 | low/high | 目的 |
|---|---:|---|
| aggressive | 0.20 / 0.55 | 让中等质量 3D 更早、更强进入 Action Expert |
| default | 0.25 / 0.60 | 当前正式 V5；直接复用已有结果 |
| conservative | 0.30 / 0.65 | 判断收益是否只是更强旁路造成 |

提交命令：

```bash
cd /data/user/mask3dimagewam/maskimagewam
NUM_GPUS=8 bash scripts/flux2/run_eval_target3d_v5_reliability_sweep_libero.sh
```

若作业中断，可只补单路，之后独立汇总：

```bash
SWEEP_ID=<第一次作业打印的 sweep id> SWEEP_ACTION=aggressive \
  NUM_GPUS=8 bash scripts/flux2/run_eval_target3d_v5_reliability_sweep_libero.sh

SWEEP_ID=<同一个 sweep id> SWEEP_ACTION=conservative \
  NUM_GPUS=8 bash scripts/flux2/run_eval_target3d_v5_reliability_sweep_libero.sh

SWEEP_ID=<同一个 sweep id> SWEEP_ACTION=compare \
  bash scripts/flux2/run_eval_target3d_v5_reliability_sweep_libero.sh
```

选择规则在看结果前固定如下：

- 所有协议审计必须 PASS；
- 若 candidate 相对 default 少成功，不采用；
- aggressive 只有在相对 default 净增加至少 2 个 paired successes（40 episodes 上
  `>= +5 pp`），且相对 off 不下降时才替换默认阈值；
- 若与 default 的总成功只差 0--1 个 episode，保留 default，避免在 40 个已查看样本上
  追逐噪声；
- 阈值一旦选定，trials 13--17 只记作 validation。锁定配置后使用新的 absolute trials
  做确认，不能把本次最大值作为最终论文数字。

这两路各 40 episodes；根据上一轮每个 mode 约 9--12 分钟的最长 worker duration，8 卡
串行执行预计约 20--30 分钟，远低于重新训练。

## B. V5 严格 matched ImageWAM control

新 control 与 V5 的训练合同逐项相同：

- 同一批 LIBERO episodes、endpoint observations、mask/geometry-capable data path；
- batch `6/GPU × 8 = 48`，30k steps，warmup 500，seed 42；
- action/video/proprio LR 为 `5e-5/1e-5/5e-5`；
- 相同 Qwen cache、norm stats、photometric augmentation、FLUX.2 权重和 action init；
- 从原始初始化开始，不 resume 旧 `matched-base-libero-seed42`；
- 唯一方法差异是没有 Target3D 参数、K/V/FiLM 和 Target3D 辅助损失。

提交命令：

```bash
cd /data/user/mask3dimagewam/maskimagewam
TARGET3D_EXECUTE=true bash scripts/flux2/run_target3d_v5_matched_base_libero.sh
```

预计训练时间与 V5 的 17 小时 56 分接近，base 分支稍轻，但仍按约 18 小时排队和预留镜像。
完成后必须让 V5（锁定 route）和 control 跑相同 tasks、absolute trials、seed 和 simulator
设置。单独比较历史 97.4% baseline 不满足这个合同。

## C. 结果回来后如何决定训练超参

不预先进行大规模搜索，而按诊断分支：

- strict control 与 V5 都低于旧 ImageWAM：优先处理双方共享的优化/增强问题；不是先加大
  Target3D loss；
- strict control 明显高于 V5：检查训练干扰，只做一个 Target3D-specific 单变量试验，
  首选注入强度或 target LR，而不是同时改 token 数和全部 loss；
- V5 稳定高于 strict control，但两者绝对值都略低：idea 已被验证，再为最终性能引入双方
  共享的 geometry-consistent crop；
- V5 与 control 基本相同：扩大新 trials 后再判断；40 episodes 的一个成功差不能驱动一次
  18 小时重训。

## D. Geometry-consistent augmentation（暂不进入首轮）

已实现的实验配置是：

- `data=libero_target3d_pair_geometry_aug`
- `data=robotwin_target3d_geometry_aug`

它只做轻微 `scale=[0.96,1.0]` 的 axis-aligned crop。每个相机独立采样、同一相机跨时间共享，
并同步更新 RGB、mask、伪深度与 `K' = A K`。camera extrinsics 不变；rotation 因插值中心和
投影约定尚未完成审计，当前会主动报错。

如果 B 表明双方都受关闭 spatial augmentation 影响，先进行 500-step 数值 smoke 和数据
可视化审计，再决定是否各自重训 V5/control。不能只给 V5 开 crop、却拿无 crop control
作最终方法对比。

## 已完成验证

- reliability sweep shell preflight：通过；
- strict control 8-GPU plan/preflight：通过；
- V5/control Hydra exact-contract test：通过；
- crop 后像素投影/K 变换、RGB-mask-depth 时间对齐测试：通过；
- 全部项目测试：`211 passed, 4 subtests passed`。
