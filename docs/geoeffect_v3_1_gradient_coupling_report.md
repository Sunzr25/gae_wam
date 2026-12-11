# GeoEffect V3.1 Gradient-Coupling Staged Training 实现报告

状态：代码预实现与轻量验证完成；未启动正式训练、teacher 生成或 rollout。

## 1. 为什么 V3 hard-off staging 可能欠训练

V3 的 `shared_prefix_staged` 同时推迟了 effect-head learning 和 GeoEffect
对共享表示的 grounding：前 20% 完全关闭，随后 20% 才把 loss weight 从 0
线性升到目标值。对 LIBERO paper-matched 的 34,720-step、5% warmup、cosine
schedule 做逐 optimizer-step 积分后，结果为：

| schedule | nominal exposure / V1 | LR-weighted head exposure / V1 | LR-weighted backbone exposure / V1 |
|---|---:|---:|---:|
| V1 from-start | 100.0% | 100.0% | 100.0% |
| V3 hard-off staged | 70.10% | 48.61% | 48.61% |
| V3.1 gradient-coupling staged | 100.14% | 100.01% | 75.46% |

V3.1 相对 V1 的 0.14% nominal 差异来自 V1 原有的前 100-step loss ramp；
V3.1 按设计从 step 0 直接使用原始 `lambda_geo_max=0.02`。因此 V3.1 恢复了
effect heads 的完整高-LR学习预算，同时仍有意保护早期 backbone。

## 2. 核心公式和三阶段 schedule

实现位于 `src/gae_wam/models/backbones/geometric_effect_v3.py`：

```text
h_geo = stopgrad(h) + alpha(t) * (h - stopgrad(h))
```

前向始终有 `h_geo == h`；反向对上游表示的 Jacobian 为 `alpha(t)`。effect
head 位于该张量下游，所以 head 参数始终收到完整 GeoEffect 梯度。

默认 schedule：

```text
0–10%   lambda_geo=0.02, alpha_backbone=0
10–20%  lambda_geo=0.02, alpha_backbone linear 0 -> 1
20–100% lambda_geo=0.02, alpha_backbone=1
```

ImageWAM 的 image/action loss、peak LR `1e-4`、warmup、cosine decay、总步数均未
改变，也没有 restart optimizer 或 scheduler。

## 3. Shared Prefix 的新定义与复用

V3.1 prefix 不再是 ImageWAM-only，而是：

```text
ImageWAM main objectives
+ GeoEffect heads-only teacher learning
+ alpha_backbone=0
```

34,720 steps 下 prefix boundary 为 step 3,472，命名为：

```text
geoeffect_v3_1_heads_prefix_step003472
```

checkpoint kind 为 `geoeffect_v3_1_heads_prefix`。保存内容包括 model、optimizer、
scheduler、global step、epoch/batch offset、Accelerate RNG state 和累计 exposure。

两个分支从同一个完整 state 恢复：

- Method：进入 alpha 0→1 ramp，之后 full joint training。
- Matched control：`control_after_shared_prefix=true`，边界以后不再计算
  GeoEffect；不能用 `loss_weight=0` 从 step 0 启动，否则 prefix heads 不一致。

两分支保留相同 scheduler horizon、world size、batch/accumulation、seed、dataset
和 optimizer group topology，且总训练 budget 相同。

## 4. GeoEffect objective 保持不变

首轮 V3.1 默认仍为 Full Grounded Alignment：

```text
D(g_edit, g*) + D(g_action, g*) + lambda_pair D(g_edit, g_action)
```

固定项：

- `teacher_3d.version=v1`
- 当前 2D teacher
- `loss_weight=0.02`
- 当前 2D/3D weighting
- `alignment.mode=none`（避免额外重复 agreement）
- `gradient_routing.mode=full`
- `orientation=false`
- `image_loss.handoff=false`
- mask-free policy input/output

Fast V3、shared-anchor、semantic distillation、PCGrad 等均未启用。

## 5. RNG、optimizer 与主路径隔离审计

- Effect heads 和当前 V1 teacher 没有 dropout 或随机采样；轻量测试确认 effect
  forward 不消费 global PyTorch RNG。
- GeoEffect heads 保持独立 optimizer parameter group；V3.1 不修改该组 LR。
- `alpha=0` 时 GeoEffect 对 backbone 的 autograd gradient 为零；image/action
  main loss 对 backbone 的梯度不随 alpha 改变。
- tiny AdamW 多步测试中，ImageWAM-only 与 heads-only 的 backbone 参数逐元素完全
  相同，heads-only 分支的 effect heads 正常更新。

一个需要明确保留的风险：正式 DeepSpeed recipe 使用全模型 global-norm clipping。
即使 GeoEffect 对 backbone 的直接梯度为零，effect-head gradient 仍会进入全局 norm，
在 clip 激活时可能极轻微改变 main-gradient 的共同缩放系数。这不是表示路径泄漏，
而是 optimizer-level 间接耦合。当前实现没有为了消除它而引入第二 optimizer 或
multiple-backward，因为那会显著扩大本轮变量并违背优先采用 stop-gradient
interpolation 的约束。Method/control 的共同 prefix 仍严格一致；在获准正式实验后，
应先用现有 backward-only diagnostic 量化 head-group norm 相对 main norm 的占比，
再决定该残余是否超出 numerical tolerance。

## 6. 新增配置

Model configs：

- `configs/model/geoeffect_v3_1_gradient_coupling_imagewam_flux2_klein_4b.yaml`
- `configs/model/geoeffect_v3_1_gradient_coupling_control_imagewam_flux2_klein_4b.yaml`

Task configs：

- `configs/task/libero_flux2_klein_4b_geoeffect_v3_1_gradient_coupling_imagewam.yaml`
- `configs/task/libero_flux2_klein_4b_geoeffect_v3_1_gradient_coupling_control_imagewam.yaml`

新增字段：

```yaml
geometric_effect:
  training:
    geo_schedule: gradient_coupling_staged
    stage1_ratio: 0.10
    coupling_ramp_ratio: 0.10
    save_shared_prefix_checkpoint: true
    control_after_shared_prefix: false  # method; control uses true
```

旧 `from_start` 和 `shared_prefix_staged` 的字段及语义不变。

## 7. Exposure diagnostics

每个成功 optimizer step 记录/累计：

```text
geometric_effect/geo_loss_weight
geometric_effect/geo_backbone_coupling_alpha
geometric_effect/global_lr
geometric_effect/effect_head_lr
geometric_effect/geo_nominal_exposure
geometric_effect/geo_lr_weighted_head_exposure
geometric_effect/geo_lr_weighted_backbone_exposure
```

累计值进入 trainer state，resume 后继续累计而不是清零。`global_lr` 取 shared
backbone 的 `other`（fallback `video`）optimizer group；head exposure 取
`geometric_effect` group LR。

离线比较脚本：

```text
scripts/analysis/compare_libero_geoeffect_v31_training.py
```

脚本统一报告 V1/V3/V3.1 的 final teacher errors、2D/3D errors、shuffled gap、
edit-action disagreement、3D coverage/weight 以及三种 exposure。V3.1 使用 trainer
精确累计值；历史 V1/V3 使用 logged-step integral，并明确标记来源。

## 8. V1/V2/V3 compatibility

- `geo_schedule=from_start` 仍走原 V1 的 `loss_start_step/loss_ramp_steps`。
- V3 `shared_prefix_staged` 的 multiplier、20% prefix 名称和 checkpoint kind 不变。
- V2 shared-anchor、alignment modes、Fast V2 均未改动。
- V3 `effect_heads_only` 保持原来的直接 detach 行为；V3.1 的 alpha=0 只在
  `gradient_routing.mode=full` 下使用显式 interpolation。
- inference 函数没有加入任何 V3.1 分支、参数或 module。

## 9. 轻量测试结果

覆盖项：

- alpha=0/0.5/1 的 upstream gradient 比例；
- effect-head gradient 对 alpha 不变；
- forward invariance；
- main-loss gradient independence；
- V3.1 Stage-I effect heads 更新、backbone GeoEffect gradient 为零；
- Stage-I backbone 多步 optimizer trajectory equivalence（pre-global-clip）；
- RNG 不被 effect-head forward 消耗；
- 10%/10% schedule 边界和 matched-control 行为；
- 新 prefix 完整 checkpoint/exposure resume；
- V1 numerical regression；
- V2/V3 config 和 schedule regression；
- V3.1 Hydra config composition；
- comparison parser/exposure integration；
- inference graph 无变化；
- 没有 V3.1 launcher 自动加入任务队列。

最终合并验证命令及结果：

```text
pytest tests/test_geoeffect_v2.py \
       tests/test_geoeffect_v3.py \
       tests/test_compare_libero_geoeffect_v31_training.py \
       tests/test_trainer_checkpoint_policy.py \
       tests/test_libero_geoeffect_paper_matched_contract.py \
       tests/test_libero_geoeffect_direct_alignment_contract.py
52 passed
```

## 10. 尚未运行的正式实验

未执行：

- V3.1 3,472-step shared prefix；
- matched ImageWAM continuation；
- V3.1 method continuation；
- LIBERO / LIBERO-Plus rollout；
- Fast V3 teacher 或任何全量 teacher generation；
- RoboTwin；
- 8-GPU job/占卡队列提交。

当前 V3 的 20% hard-off prefix 不能复用：其 boundary 不同，且 effect heads 在
prefix 内未训练。

## 11. 获准后的推荐正式命令协议（未执行）

下面仅记录协议；执行时应复用现有 V3 launcher 中已审计的数据/model/common
overrides，并把 task/config/tag 换成 V3.1。

```bash
# Phase 1: shared 10% heads-only prefix
TASK=libero_flux2_klein_4b_geoeffect_v3_1_gradient_coupling_imagewam \
bash scripts/flux2/train_flux2_klein_imagewam.sh 8 \
  stop_after_shared_prefix=true \
  resume=null \
  output_dir=/path/to/v31_shared_prefix

# Phase 2A: matched control from exactly the same full state
TASK=libero_flux2_klein_4b_geoeffect_v3_1_gradient_coupling_control_imagewam \
bash scripts/flux2/train_flux2_klein_imagewam.sh 8 \
  stop_after_shared_prefix=false \
  resume=/path/to/v31_shared_prefix/checkpoints/state/geoeffect_v3_1_heads_prefix_step003472 \
  output_dir=/path/to/v31_matched_control

# Phase 2B: V3.1 method from exactly the same full state
TASK=libero_flux2_klein_4b_geoeffect_v3_1_gradient_coupling_imagewam \
bash scripts/flux2/train_flux2_klein_imagewam.sh 8 \
  stop_after_shared_prefix=false \
  resume=/path/to/v31_shared_prefix/checkpoints/state/geoeffect_v3_1_heads_prefix_step003472 \
  output_dir=/path/to/v31_method
```

这三条是配置级协议，不是本轮已经提交的 production launcher。正式授权后应先做
resolved-config/preflight，再生成一条平台可提交命令。

## 12. 推荐正式评估顺序

授权后只比较同一 prefix 的 control 与 V3.1：

1. Standard LIBERO；
2. LIBERO-Plus overall；
3. Camera Viewpoints；
4. Language Instructions；
5. Light Conditions；
6. Object Layout；
7. Difficulty 3 / 5；
8. V1/V3/V3.1 effect-learning 与 exposure 对照。

该实验先回答 schedule 混淆变量，不与 Fast V3 或其它机制同时变化。

## 13. 当前结论

V3.1 已在代码层面实现“effect learning 从 step 0 开始、backbone grounding
分阶段介入”。它恢复了约 100% 的 V1 LR-weighted head exposure，同时将 backbone
exposure 控制在约 75.5%，因此能够把“effect heads 欠训练”与“早期 geometry
coupling 的语义影响”分开检验。

```text
GEOEFFECT_V3_1_READY
GRADIENT_COUPLING_STAGING_READY
V1_V2_V3_COMPATIBLE
NO_FORMAL_EXPERIMENT_STARTED
WAITING_FOR_USER_APPROVAL
```
