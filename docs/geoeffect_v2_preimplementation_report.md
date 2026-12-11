# GeoEffect V2 预实现报告

状态：**代码预实现与轻量验证完成；未启动任何正式实验。**

本次修改遵循：

```text
Implement V2 -> Code-level validation -> STOP
```

当前 LIBERO / LIBERO-Plus V1 仍是是否启用 V2 的唯一决策依据。V2
没有加入现有任务队列，也没有生成正式训练入口。

## 1. 修改文件

| 文件 | 修改内容 |
|---|---|
| `src/gae_wam/models/backbones/geometric_effect_alignment.py` | Shared-anchor loss、四种 alignment、可靠性 EMA、拆分日志 |
| `src/gae_wam/models/backbones/geometric_effect_v2.py` | staged coupling、Fast 3D Teacher、relative translation、confidence、temporal fallback |
| `src/gae_wam/models/backbones/imagewam.py` | V2 配置解析、teacher 选择、loss 接入、阶段解析、时序 label 接入 |
| `src/gae_wam/trainer.py` | 向模型提供有限训练总步数，供 opt-in staged schedule 使用 |
| `src/gae_wam/datasets/lerobot/target_geometry.py` | 从现有逐帧 geometry sidecar 读取 `t±r` 几何 |
| `src/gae_wam/datasets/lerobot/processors/imagewam_processor.py` | 从现有 packed mask store 读取 `t±r` masks |
| `src/gae_wam/datasets/lerobot/transforms/image.py` | RGB、原始 mask、时序 mask、K 共用相同空间增强 |
| `src/gae_wam/datasets/lerobot/robot_video_dataset.py` | 将时序候选保持为独立 candidate 轴传给训练 loss |
| `configs/model/geoeffect_imagewam_flux2_klein_4b.yaml` | 显式写出 V1 compatibility 默认值 |
| `configs/model/geoeffect_v2_preimplementation_imagewam_flux2_klein_4b.yaml` | V2 opt-in 模型配置；当前无 task/launcher 引用 |
| `configs/data/libero_geoeffect_v2_preimplementation_pair.yaml` | V2 opt-in 时序读取配置 |
| `tests/test_geoeffect_v2.py` | V1 回归、计算图、几何、时序、配置与单步前反向测试 |

## 2. V1 compatibility

V1 默认解析为：

```yaml
geo_loss:
  mode: current
teacher_3d:
  version: v1
alignment:
  mode: current_symmetric
training:
  coupling_schedule: joint
view_effect:
  orientation: false
image_loss:
  handoff: false
```

兼容性结论：

- 原 V1 teacher、effect head 宽度、loss 权重与 forward 路径未删除。
- `current + current_symmetric + joint` 保持原三项 loss 行为。
- reliability EMA buffer 为 `persistent=False`，不会给旧 checkpoint 增加
  missing/unexpected state key。
- 旧 V1 checkpoint 可继续 `strict=True` 加载。
- 原 mask/geometry sidecar 格式和字段语义未修改。
- 时序读取默认 `mask_temporal_radius=0`，不会改变 V1 dataset I/O。
- 当前 V1 task、训练脚本、评测脚本和 GPU 队列没有引用 V2 配置。

固定随机种子的 V1 数值回归结果与修改前完全一致：

```text
total                         0.6243088841438293
edit_teacher                  0.3130785822868347
action_teacher                0.30662357807159424
edit_action_agreement         0.009213492274284363
shuffled_action_ranking       0.06631312519311905
edit_action_abs_disagreement  0.032040417194366455
two_d_weight_sum              5.099999904632568
three_d_weight_sum            5.099999904632568
state_dict_sum                30.58746337890625
```

## 3. 新增配置

V2 只有显式选择下面两个 config 才会激活：

```text
model=geoeffect_v2_preimplementation_imagewam_flux2_klein_4b
data=libero_geoeffect_v2_preimplementation_pair
```

关键开关：

```yaml
geometric_effect:
  geo_loss:
    mode: shared_anchor
  teacher_3d:
    version: fast_v2
    coarse_bins: 64
    fine_bins: 48
    anchor_mode: quality_geometry
    interior_rays: 24
    boundary_rays: 8
    temporal_fallback: true
    temporal_radius: 2
  alignment:
    mode: none
    reliability_ema_decay: 0.95
  training:
    coupling_schedule: joint
    stage1_ratio: 0.2
    stage2_ratio: 0.3
    stage3_ratio: 0.5
  view_effect:
    orientation: false
  image_loss:
    handoff: false
```

`orientation` 和 `handoff` 当前只是接口。设为 `true` 会明确报
`NotImplementedError`，不会悄悄改变 effect dimension 或 image loss。

## 4. Shared-Anchor GeoEffect Loss

`geo_loss.mode=shared_anchor` 的基础目标是：

```text
g_edit   -> g*
g_action -> g*
```

即：

```text
L_geo = L_edit_to_teacher + L_action_to_teacher
```

当 alignment 没有显式开启时，`D(g_edit, g_action)` 不进入优化图；该项仍
以 diagnostic 计算。`shuffled_action_weight` 沿用既有可选接口，V1/V2
默认都是 0。

新增独立日志：

```text
geo_edit_to_teacher
geo_action_to_teacher
geo_2d_edit
geo_3d_edit
geo_2d_action
geo_3d_action
effective_weight_2d
effective_weight_3d
edit_action_disagreement_monitor
```

2D/3D 均继续使用 teacher validity、mask confidence 与 sample weight；没有
强制 50/50，也没有新增 benchmark-specific 3D 权重。

## 5. Alignment modes

实现了四种 opt-in 模式：

- `none`：只有两个 branch 各自对 shared teacher 的 grounding。
- `symmetric`：双向 consistency，显式复现 V1 coupling。
- `edit_to_action`：`D(sg(g_edit), g_action)`，consistency gradient 只进入
  action side。
- `reliability_gated`：比较 edit/action teacher error 的 EMA；较可靠的一侧
  stop-gradient 后指导另一侧。

没有 learned confidence head。EMA 默认 decay 为 0.95。为了保持 V1 checkpoint
严格兼容，EMA 不写入 state_dict；因此未来若正式使用 reliability-gated 并从
checkpoint 恢复，EMA 会用恢复后的第一个 batch 重新 warm up。这是当前实现的
已知取舍。

## 6. Staged coupling

`training.coupling_schedule=staged` 时按训练总进度解析：

1. Stage I：independent grounding，alignment=`none`；
2. Stage II：`edit_to_action`；
3. Stage III：`reliability_gated`。

比例默认 `0.2 / 0.3 / 0.5`，但本次没有运行 staged 训练，也没有搜索比例。
默认仍为 `joint`。

## 7. Fast 3D Teacher V2

Fast V2 完全使用已有 SAM3 masks、mask confidence、K、T 和逐帧 sidecar，
不引入新网络。

### 7.1 Current support

- anchor score：`mask_confidence * sqrt(mask_area) * baseline_geometry`；
- 不再固定使用 first valid view；
- ray sampling：24 个 spatially-uniform interior rays + 8 个 boundary rays；
- depth：64-level coarse search，再围绕最佳深度做 48-level local refinement；
- 没有将全局 depth candidates 暴力提升到 512/1024。

### 7.2 Temporal fallback

- current 使用 `t±2`，endpoint 使用 `t+H±2`；
- 原始 offset=0 只要可靠就始终优先；
- 原帧不可靠时按 mask confidence 和 offset decay 选择邻帧；
- candidate 是时间轴，不会被当作额外 camera；
- 不运行 SAM、不 tracking、不生成新 sidecar；
- 记录 current/endpoint signed offset 和 absolute offset。

### 7.3 Relative translation

Fast V2 只对 current masks 构建一次稀疏 3D support `X_t`，然后直接搜索：

```text
argmin_delta sum_v D_v(project_v(X_t + delta), endpoint_mask_v)
```

目标为 endpoint mask distance-transform error，加 `0.2 * center error`。
搜索使用 axis-wise coarse grid + best-neighborhood refinement；若 sample 显式提供
`geoeffect_v1_translation`，可作为 initialization，否则为 zero。

搜索范围支持从一个显式提供的小型 displacement-statistics JSON 读取；仓库新增
pure helper 统计已存在的 `N x 3` deltas，但不会自动扫描数据或写文件。

### 7.4 Validity 与 confidence

Validity 改为：

```text
current 3D support valid
AND
at least two endpoint views constrain translation
AND
endpoint reprojection error passes threshold
```

不再要求 endpoint 独立 visual hull 成功。confidence 为：

```text
(C_mask * C_reproj * C_sharp * C_view) ** 0.25
```

temporal fallback 另乘轻度 offset penalty。没有 covariance、per-axis
uncertainty、learned confidence 或 Mahalanobis loss。

3D effect 仍只有 `[dx, dy, dz]`。没有 rotation、SE(3)、6DoF 或 differentiable
renderer。

## 8. 轻量验证结果

已完成：

- Python compile；
- V1 fixed-seed numerical regression；
- V1 strict checkpoint key regression；
- `current` / `shared_anchor` loss graph；
- shared-anchor 下 action gradient 对 edit prediction 独立；
- `edit_to_action` stop-gradient；
- symmetric 与 reliability-gated gradient direction；
- joint / staged 三阶段解析；
- `+x/-x/+y/-y/+z/-z` synthetic relative translation；
- 原 endpoint invalid、邻帧 valid 的 temporal fallback；
- episode boundary clamp；
- packed masks 与 geometry 候选 frame alignment；
- temporal masks/K 与 RGB 使用同一 crop/rotation；
- V2 Hydra model/data config composition；
- 完整 GeoEffect loss 的极小 CPU forward/backward smoke。

相关选定回归集全部通过，且无 NaN/Inf。未运行长任务。

## 9. 明确未运行的实验

本次没有：

- GeoEffect V2 正式训练；
- staged coupling 正式训练；
- V2 LIBERO rollout；
- V2 LIBERO-Plus rollout；
- 全量 Fast V2 teacher/sidecar 生成；
- translation range 全数据统计；
- V2 超参数搜索；
- orientation 或 image-loss handoff 实验；
- 自动选择任何 V2 模式。

## 10. 预计正式运行方式（未执行）

授权后，正式任务应由现有 paper-matched task 显式覆盖 V2 model/data group：

```text
task=libero_flux2_klein_4b_base_imagewam
model=geoeffect_v2_preimplementation_imagewam_flux2_klein_4b
data=libero_geoeffect_v2_preimplementation_pair
data.train.processor.mask_sidecar_dir=<existing-full-packed-mask-store>
data.train.processor.geometry_sidecar_dir=<existing-geometry-sidecar>
```

本次刻意没有创建可提交的 8-GPU V2 launcher，也没有把该组合写入占卡队列。
若 LIBERO-Plus 结果触发 V2，再根据用户明确选择的模块生成 paper-matched task 和
一行提交脚本。

## 11. 潜在风险

- relative translation 对相机 baseline 很小、mask 很小或多视角轮廓高度对称的
  样本仍可能欠约束，尤其是 z；`C_sharp/C_view` 会降权，但不能保证消除误标签。
- temporal fallback 假设 `±2` 内目标身份未改变；它不是 tracking。
- full-frame packed mask store 才能提供邻帧；subset store 缺邻帧时会明确拒绝，
  不会偷偷复制或跳过 label。
- coarse-to-fine hull 与 translation search 增加训练侧算力；policy inference graph
  完全不变，但实际训练吞吐尚未 benchmark。
- shared-anchor 去掉 direct pairwise 后可能减少跨 branch coupling；它依赖 shared
  teacher 足够可靠。这正是后续要由 LIBERO-Plus 决定是否值得尝试的点。
- reliability EMA 为 V1 checkpoint compatibility 而不持久化；V2 resume 时需要短暂
  re-warm。
- Fast V2 仍然只估 translation，不覆盖 rotation-heavy 任务。

## 12. LIBERO-Plus 后的选择建议（仅预案，不执行）

### V1 在 LIBERO-Plus 明显提升

```text
KEEP_V1
```

不为了复杂化而切换 V2。

### V1 在 Plus 基本无提升，但没有能力损坏

优先只测试：

```text
shared_anchor + Fast 3D Teacher V2
```

保持 joint、alignment=none，先隔离 loss/teacher 改动。

### V1 在 Plus 明显下降，或 scratch instability 明显

优先测试：

```text
shared_anchor + staged coupling + edit_to_action
```

Stage III 的 reliability-gated 只在前两阶段稳定后启用。

### 后续 2D-only ≈ 2D+3D

先判断 3D 是否对 rotation-heavy / view-shift 子集有独立贡献，再决定是否值得运行
Fast V2；不要仅为了提高 3D coverage 而保留它。

### GeoEffect ≈ DirectAlign

优先检查 shared-anchor，以及 effect supervision 是否真正进入 action
representation；不要自动增加更多 loss。

以上分支均未执行。最终选择必须等待 LIBERO-Plus V1 结果和用户明确授权。
