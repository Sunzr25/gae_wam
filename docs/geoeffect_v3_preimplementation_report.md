# GeoEffect V3 预实现报告

状态：**V3 代码、配置和轻量验证完成；未启动任何正式实验。**

本轮严格执行：

```text
Implement V3
-> Lightweight validation
-> Generate report
-> STOP
```

没有启动 Stage-I 正式训练、任何分支训练、LIBERO、LIBERO-Plus、
RoboTwin rollout 或全量 teacher 生成，也没有把 V3 加入 GPU 队列。

## 1. V3 相比 V1/V2 的变化

| 方面 | V1 | V2 预实现 | V3 预实现 |
|---|---|---|---|
| GeoEffect 介入时间 | 从训练早期介入 | 保留原路径 | 20% shared prefix 后线性 ramp |
| 默认 loss | 两路 GT grounding + pair | shared anchor 可选 | 显式 `full_grounded_alignment` |
| 3D teacher | 双 centroid reconstruction | relative translation Fast V2 | Fast V2 + informativeness weighting |
| gradient routing | full | alignment stop-gradient | `full` / `effect_heads_only` |
| inference | 无新增模块 | 无新增模块 | 无新增模块 |

V3 没有删除 V1/V2 的任何模式。旧 config 仍分别解析为 `current/v1` 和
`shared_anchor/fast_v2`。

## 2. 修改文件

| 文件 | V3 修改 |
|---|---|
| `src/gae_wam/models/backbones/geometric_effect_v3.py` | shared-prefix schedule、checkpoint spec、3D informativeness、gradient routing、Fast V3 teacher |
| `src/gae_wam/models/backbones/geometric_effect_alignment.py` | `full_grounded_alignment` 及 V3 诊断日志 |
| `src/gae_wam/models/backbones/geometric_effect_v2.py` | loss-mode 常量兼容 V3；Fast V2 实现保持不变 |
| `src/gae_wam/models/backbones/imagewam.py` | V3 config 解析、schedule、Fast V3、routing、Stage-I zero path |
| `src/gae_wam/trainer.py` | shared-prefix 完整 state 保存、恢复契约和 branch gate |
| `configs/train.yaml` | opt-in `stop_after_shared_prefix=false` |
| `configs/model/geoeffect_v3_preimplementation_*.yaml` | V3 主配置和三种 branch 配置 |
| `configs/data/libero_geoeffect_v3_preimplementation_pair.yaml` | 显式复用现有 V2 temporal masks/K/T 输入 |
| `tests/test_geoeffect_v3.py` | V3 schedule、loss、geometry、routing、checkpoint、config、inference 回归 |

## 3. Shared-Prefix Staged Training

V3 不是 post-training。训练轨迹为：

```text
theta_0
  |
  | Stage I: L_image + L_action
  v
theta_stage1  (完整 resumable state)
  |                         |
  | Branch A                | Branch B
  | ImageWAM continuation   | GeoEffect V3 ramp + joint refinement
  v                         v
matched control             GeoEffect V3
```

默认：

```yaml
training:
  geo_schedule: shared_prefix_staged
  stage1_ratio: 0.20
  geo_ramp_ratio: 0.20
```

对总步数 `T=34720`：

- Stage I：step `[0, 6944)`，`lambda_geo=0`；
- Stage II：从 global step 6944 开始，在 6944 个 step 内线性从 0 ramp 到
  `lambda_geo_max`；
- Stage III：从 global step 13888 起保持 `lambda_geo_max`，直到 34720；
- Stage I + II + III 总计仍为 34720，不增加训练 budget。

Stage I 的 zero path 会直接跳过 mask/calibration 检查、analytic teacher 和两个
effect head 的前向。这保证 Stage I 的实际 objective 是纯
`L_image + L_action`，不是“计算 GeoEffect 再乘零”。V1/V2 的默认
`from_start` 路径仍使用原先完全相同的 step-based ramp。

## 4. Stage-I checkpoint 生成与复用

V3 model 暴露精确的 shared-prefix boundary。到达边界后 Trainer 保存：

```text
geoeffect_v3_shared_prefix_step006944
```

其中包含：

- model state（包括尚未更新的 effect heads）；
- optimizer state；
- LR scheduler state；
- AMP/GradScaler state（存在时由 Accelerate state 管理）；
- global step、epoch、batch-in-epoch；
- framework RNG state；
- dataloader/sampler resume offset；
- scheduler horizon 与 optimizer group LR 元数据。

`stop_after_shared_prefix=true` 是一个 opt-in gate：它保持完整 scheduler horizon，
但在该 shared-prefix state 处正常退出。默认是 `false`，本轮没有运行它。

恢复 shared-prefix checkpoint 时会检查：

- scheduler horizon 不变；
- scheduler last epoch 不变；
- optimizer group LR 不变；
- world size、per-rank batch、gradient accumulation 不变；
- seed、dataset size 不变。

因此分支不能通过重建 optimizer 或更换总步数偷换 schedule。

## 5. 公平的 baseline / V3 branches

预实现了四个 opt-in model config：

```text
geoeffect_v3_preimplementation_imagewam_flux2_klein_4b
geoeffect_v3_preimplementation_control_imagewam_flux2_klein_4b
geoeffect_v3_preimplementation_shared_anchor_imagewam_flux2_klein_4b
geoeffect_v3_preimplementation_heads_only_imagewam_flux2_klein_4b
```

Branch A control 仍实例化完全相同的 effect-head architecture 和 optimizer groups，
只是 `geometric_effect.loss_weight=0`。Branch B 从同一个 full state 恢复并开启
V3 schedule。这样双方拥有：

- 相同 initialization 和前 20% 参数轨迹；
- 相同 optimizer/scheduler/global step；
- 相同 RNG 和 sampler offset；
- 相同剩余训练步数；
- 相同模型参数拓扑。

Stage I 只需训练一次。所有后续 ablation 可以复用同一个 checkpoint。

## 6. V3 GeoEffect loss

默认：

```yaml
geo_loss:
  mode: full_grounded_alignment
alignment:
  mode: none
```

目标为：

```text
L_geo = D(g_edit, g*)
      + D(g_action, g*)
      + lambda_pair * D(g_edit, g_action)
```

`lambda_pair` 继续使用 V1 的 `alignment.agreement_weight`，没有新增或修改权重。
这里 `alignment.mode=none` 的含义是“不额外启动 V2 alignment”；pair term 已由
`full_grounded_alignment` 管理且只计算一次。如果给该 loss 再指定另一种显式
alignment，代码会拒绝歧义配置，防止 agreement double count。

仍保留：

```text
current                  # 严格 V1
shared_anchor            # V2 ablation
full_grounded_alignment  # V3 显式主目标
```

这保留了干净的 nested comparison：DirectAlign 只有 pair term，V3 在同一 pair
结构上增加 explicit GT effect grounding。

## 7. 2D main effect 与 3D physical anchor

2D 保持 `[du, dv, dlogA]`，仍是 dense observable object effect。没有加入
orientation 或 rotation。

3D 保持 `[dx, dy, dz]`，承担 sparse view-invariant physical anchoring。没有
SE(3)、6DoF 或 benchmark-specific `lambda_3d`。2D/3D 仍通过各自 validity 和
confidence 自然形成不同有效权重，不强制 50/50。

## 8. Fast 3D Teacher V3

Fast V3 继承并直接调用 Fast V2：

- quality-aware anchor；
- 24 interior + 8 boundary rays；
- 64 coarse + 48 fine depth；
- temporal fallback `t±2`；
- current sparse support `X_t`；
- endpoint mask relative-translation fitting；
- mask/reprojection/sharpness/view confidence。

主路径仍是：

```text
delta* = argmin_delta sum_v D(project_v(X_t + delta), endpoint_mask_v)
```

没有退回 current/endpoint centroid 分别重建后相减，也没有新 depth、segmentation、
tracking 或 inference model。

## 9. 3D informativeness

Fast V3 在 Fast V2 的 validity 和 teacher confidence 后增加：

```text
C_info = clip(||delta_xyz|| / motion_scale, 0, 1)
w_3d = validity * teacher_confidence * C_info
```

默认 `motion_scale=null`，解析为现有统一 `xyz_scale` 的均值（当前配置为
0.20 m），不是 LIBERO/RoboTwin 各自调参。Fast V2 confidence 本身已经包含
`C_sharp`，因此第一版没有在 `C_info` 中再次乘 sharpness，避免重复惩罚同一
不确定性来源。

新增诊断：

```text
effective_weight_2d
effective_weight_3d
effective_3d_anchor_weight
3d_valid_ratio
3d_teacher_confidence_mean
3d_informativeness_mean
geo_2d_edit
geo_2d_action
geo_3d_edit
geo_3d_action
```

这些指标可以区分 coverage、teacher confidence、motion signal 与 effect-head
prediction error。

## 10. Semantic-preserving gradient routing

支持的配置接口：

```yaml
gradient_routing:
  mode: full | effect_heads_only | late_blocks
```

### full

严格复现当前行为。GeoEffect 通过 predicted edit/action 反向进入原可训练网络。

### effect_heads_only

只对 GeoEffect 分支的 context/edit/action 输入做 detach。因此：

```text
grad_geo(backbone) = 0
grad_geo(effect_heads) != 0
grad_image+action(backbone) != 0
```

这不是冻结 backbone：同一 forward 中的 image/action 主 loss 仍正常训练它。

### late_blocks

接口被显式保留，但当前选择它会明确报 `NotImplementedError`。module hierarchy
审计发现 FLUX.2 MoT 在完整联合 block stack 后才产生 clean endpoint/action；现有
图上没有一个同时满足“只允许 GeoEffect 进入 late blocks”且不改变主 loss 的安全
显式边界。第一版没有使用参数名模糊匹配或 backward 后删梯度来伪造该模式。

这符合 V3 要求中的 optional 条件：本轮优先保证 `full` 和
`effect_heads_only` 完全正确。若后续结果确实要求 late-block routing，需要先将
MoT forward 显式切成有类型的 early/late interface，再实现该模式。

## 11. V1/V2 compatibility

验证结果：

- V1 fixed-seed loss 数值逐项不变；
- V1 state_dict key 行为不变；
- V2 `shared_anchor + fast_v2` config 仍可 compose；
- V2 loss/alignment/temporal/geometry smoke tests全部通过；
- V1/V2 默认均解析为 `geo_schedule=from_start` 和 routing=`full`；
- 新 Fast V3 类只在 `teacher_3d.version=fast_v3` 时实例化；
- V3 没有 task config 或 shell launcher 引用；
- custom checkpoint tag 不会被原 `step_XXXXXX` pruning 误删；
- V1/V2 checkpoint loading 没有新增 persistent model buffer。

## 12. 轻量测试结果

本轮选定回归集共 **50 tests passed**，包括：

1. V1 numerical regression；
2. V2 config/smoke regression；
3. shared-prefix schedule 三段边界；
4. Stage-I 无 teacher payload 的 zero path；
5. `full_grounded_alignment` pair term 只出现一次；
6. shared-prefix full-state save/resume；
7. model、optimizer、scheduler、LR、global step、RNG、sampler offset 恢复；
8. 两个纯 ImageWAM control branch 的第一步完全一致；
9. control `lambda_geo=0` 与 V3 branch 的唯一 auxiliary objective 差异；
10. invalid / near-zero / clear-motion informativeness；
11. Fast V3 `+x/-x/+y/-y/+z/-z` relative-translation regression；
12. `full` 和 `effect_heads_only` 梯度路径；
13. main loss 在 heads-only 模式仍进入 backbone；
14. V3 Hydra 主配置与三种 branch config；
15. inference methods 没有 GeoEffect V3 module；
16. scripts/task queues 没有 V3 activation。

同时完成 Python compile，无 NaN/Inf 或 config parse failure。

## 13. 尚未运行的正式实验

明确没有运行：

- Stage-I shared-prefix 正式训练；
- matched ImageWAM continuation；
- V3 full/shared-anchor/heads-only branch；
- Fast V3 全量 teacher；
- LIBERO 或 LIBERO-Plus rollout；
- RoboTwin rollout；
- stage ratio、ramp ratio 或 motion scale 搜索；
- late-block routing；
- 任何 8-GPU/queue job。

## 14. 预计训练节省量

设 shared prefix 比例为 `s=0.2`、分支数为 `N`：

```text
独立训练成本       = N * T
shared-prefix 成本 = s*T + N*(1-s)*T
节省               = (N-1)*s*T
```

例如：

- 两分支：`2T -> 1.8T`，总计节省 10%；
- 四分支：`4T -> 3.4T`，总计节省 15%；
- `T=34720`、四分支时，少运行 20,832 个重复 Stage-I optimizer steps。

这是减少完全相同前缀的重复计算，不是减少任一方法的总训练 horizon。

## 15. 潜在风险

- Staging 和 routing 目前只通过机制测试，能否恢复 language/object robustness
  必须由正式 LIBERO-Plus paired rollout 判断。
- 默认 0.20 m informativeness scale 继承统一 normalization，可能对很小但真实的
  object motion 降权过强；正式实验前应先看 coverage-confidence-motion 曲线，而
  不是直接按 benchmark 调阈值。
- Fast V3 保留 Fast V2 translation-search 训练开销；inference 无开销，但正式训练
  吞吐尚未测量。
- shared-prefix checkpoint 包含完整 distributed optimizer state，磁盘占用与普通
  resumable checkpoint 相同。
- effect heads 在 Stage I 没有 gradient，Adam state 会在 Stage II 首次有 gradient
  时惰性建立；两个分支在 boundary 的模型/optimizer topology 仍相同。
- `late_blocks` 尚未激活；如果 heads-only 过弱而 full 仍损伤 semantics，可能需要
  后续显式重构 MoT 的 typed late interface。

## 16. 正式授权后的推荐实验顺序（只写预案，不执行）

### Experiment A：Staging

只生成一次 Stage-I full state，然后比较：

```text
ImageWAM shared-prefix continuation
vs.
V3 full-grounded staged continuation (routing=full, teacher fixed)
```

先回答 staging 能否保留 camera/spatial gain 并减少 language/object degradation。

### Experiment B：Gradient routing

仍从完全相同的 Stage-I checkpoint 比较：

```text
full
vs.
effect_heads_only
```

teacher 和 loss 不变，只归因 GeoEffect 对 shared representation 的反向塑形。

### Experiment C：Fast 3D

训练 formulation 确定后再比较：

```text
V1 teacher
vs.
Fast V3 teacher
```

重点报告 Camera Viewpoints、Light Conditions、Difficulty 3/5，以及完整
coverage-confidence-informativeness tradeoff。

第一次正式实验不得同时修改 staging、routing 和 teacher，否则无法归因。

## 17. 预计未来显式运行方式（未执行）

未来得到授权后，Stage I 可通过显式选择 V3 model/data 并设置：

```text
stop_after_shared_prefix=true
```

之后 Branch A/B 都将 `resume` 指向同一个：

```text
.../checkpoints/state/geoeffect_v3_shared_prefix_step006944
```

Branch A 选择 control model config，Branch B 选择 V3 main config。当前没有为这些
步骤创建 shell launcher，也没有自动提交入口。

---

```text
GEOEFFECT_V3_READY
SHARED_PREFIX_STAGING_READY
V1_V2_COMPATIBLE
NO_FORMAL_EXPERIMENT_STARTED
WAITING_FOR_USER_APPROVAL
```
