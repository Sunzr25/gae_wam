# GT 3D displacement 消融准备（2026-09-11）

## 结论

这个实验应作为 **GT-3D displacement / privileged-label control**：保持当前 2D+3D 方法的两侧 grounding 和 explicit agreement，只将 3D 标签换成同一目标、同一训练窗口的 world-coordinate GT displacement。它不是 Grounding-only，也不是把 GT position/token 输入策略。

本轮先按 LIBERO 主表准备。已完成当前公式/数据审计、独立替换函数和 CPU 回归；**尚未接入生产训练入口，没有生成可正式启动的训练配置**。原因是本地正式训练数据没有目标物体位置，且 raw demo → Fast-WAM episode/frame 的映射尚未拿到。没有启动训练、评测、模拟器或 GPU 作业，没有改动运行中的任务。

## 1. 为什么做、能回答什么

当前 `TargetGeometryEffectTeacher` 的 3D 标签确实为：

\[
y^{3D}_{\rm recon}=\big(c_{\rm recon}(t+H)-c_{\rm recon}(t)\big)/s,
\qquad s=(0.2,0.2,0.2)\ {m m}.
\]

新标签：

\[
y^{3D}_{\rm GT}=\big(p_{\rm GT}(t+H)-p_{\rm GT}(t)\big)/s.
\]

代码位置：`src/gae_wam/models/backbones/geometric_effect_alignment.py`，`TargetGeometryEffectTeacher.forward` 中 `_weighted_centroid`、cycle gating 和 `values_3d`。完整 loss 在 `GeometricEffectAlignment.forward`；模型调用在 `ImageWAM._geometric_effect_training_loss`。

选择重建 teacher 的可解释动机是：不要求训练数据额外记录引擎内部的目标状态，可沿用图像、mask 和相机几何；这些输入也更接近真机数据能提供的监督。**这不等于主方法“完全不使用仿真信息”**：LIBERO 相机几何本身就使用了仿真标定信息。准确说法是“不依赖目标物体的 privileged simulator pose annotation”。

GT 控制检验的是更换这种 privileged 3D 标签后，下游策略表现与原 teacher 的差距。不能预先声称重建更好，也不能把 GT 当作数学保证的成功率上界。若接近，说明当前任务下重建可能已提供足够监督；若 GT 更好，报告差距与可获得性折中；若 GT 更差，先审查坐标、语义、尺度和映射，不能仅凭此断言真值不如重建。

## 2. 只做一个主消融：matched support

本轮方案只换最后三个标签值，保留原 reconstruction 的：

- 2D `du, dv, dlog(area)`、2D/3D validity 和 confidence。
- cycle eligibility/confidence、padding、noise band/weighting、loss normalization。
- edit/action 两侧 head、输入、detach、两侧 grounding 和 agreement。
- 数据、增强、公共初始化流程、seed、优化器及总预算。

即先正常产生 reconstruction teacher，再在其有效 3D 维度替换为 GT 位移。cycle 的投影/置信度仍按 reconstruction 计算，**不重新用 GT 算 gate**；否则不是只换数值来源。

这回答的是“相同监督位置和权重下，重建数值与 GT 数值的差异”。它不回答“若完全不用重建，并对所有 GT 可用窗口监督，会怎样”。后者会改变监督覆盖、confidence 和归一化，属于另一项 full-oracle 控制，不混入本实验，也不自动增加实验。

如果 reconstruction-valid 的窗口缺失 GT，导出/接入检查必须报错：不能自动丢掉窗口、悄悄退回 reconstruction 或填成有效零位移。原本 3D 无效的窗口继续保留原 image/action 和有效的 2D 监督。

母实验 ranking 系数为 0；保留这个设置及 forward 路径。原始 ranking diagnostic 使用 target distance，标签改变后可能改变数值，但优化贡献仍为 0。agreement 系数仍为 0.5，**没有关闭 align**。

## 3. 实际母实验与固定条件

母 run：`/data/user/gae_wam/ImageWAM/runs/libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1`；主表最终 checkpoint 为 `step_034720.pt`。本轮从实际 `config.yaml` 读取，不用 Grounding-only 配置当母配置。

| 项目 | 保持值 |
|---|---|
| 训练数据 | Fast-WAM MuJoCo3.3.2 四套，40 tasks / 1,712 demos / 277,713 frames |
| training seed | 42 |
| 初始化 | 相同原始 FLUX2、AE 与 LIBERO ActionDiT init；不是训练好的 ImageWAM |
| 预算 | 10 epochs / 最终 34,720 step，global batch 80，accumulation 1 |
| 学习率 / 调度 / 精度 | 1e-4 / cosine / bf16 |
| Qwen / mask | Qwen512；mask_enabled=false，mask 只用于 teacher |
| base image / action loss | 0.5 / 1.0 |
| edit / action grounding | 1.0 / 1.0 |
| agreement / ranking | 0.5 / 0.0 |
| 外层 effect loss | 0.02，ramp100 |
| 窗口 | 17 个观测定义、endpoint-only 图像，H=16，stride=1 |

现有历史源码/初始化 provenance 限制沿用之前报告，不因为这个新函数通过 toy 测试就声明已复原 8 月24日所有历史代码。正式接入时需要固定所用实现，并区分与历史 checkpoint 比较和同版本重训比较；本轮没有重复实例化完整 4B 模型或宣称完整初始参数认证通过。

## 4. 数据检查：不是“模拟器有物体”就有训练帧 GT

已读取全部 **1,712 个实际 Parquet 的 metadata/schema**，而非只看 `info.json`。四套都只有：

```text
observation.state
observation.states.ee_state
observation.states.joint_state
observation.states.gripper_state
action, timestamp, frame_index, episode_index, index, task_index
```

没有目标物体 world pose、完整 MuJoCo state 或逐帧 object pose。与现有 mask 的 episode 长度、任务指令对应检查通过。计数逐项为 Spatial 434/53,229，Object 457/67,309，Goal 433/52,895，LIBERO-10 388/104,280（episodes/frames）。

本地 `imagewam` 和 `mask3dimagewam` 两个项目下可见 HDF5/H5 搜索未找到 LIBERO 原始 demonstrations。**没有声称整个 KPFS 或上游都不存在**，也未下载新数据。

所需来源可以是下面任一条：

1. 与这批 Fast-WAM 轨迹逐帧对齐的 object-pose sidecar。
2. 原始 recorded object poses，加上原始 demo/frame → 当前发布版 episode/frame 的可靠映射。
3. 原始 recorded full simulator states 和对应模型，加上同样的帧映射；未来用保存状态做静态 state restoration / forward kinematics 提取 GT，而不是重新执行动作生成新轨迹。

仅有 task 初始位置、机器人 EE 位置、动作序列或 evaluation rollout 都不够。接触、滑移和物体运动不能从机械臂末端轨迹唯一确定。重新回放动作若产生不同轨迹，得到的就不是这些训练 RGB 帧的真值。

**no-op/frame 对应问题**：H=16 指当前训练发布版的 16 帧间隔。若上游删除了帧，必须分别将 t 和 t+16 映射到原始记录，不能假设原始帧也刚好差16，不能仅按 episode 序号或长度对齐。

## 5. 目标身份/点定义审计

已找到原有 `configs/mask/libero_oracle_target_instances.json`（40 条任务候选），但它是 oracle mask 的实例名映射，**不是已经审阅过的 GT label 映射**。与正式 SAM3 `prompt_map.json` 对照发现：

- 10 个任务涉及多目标/多实例，例如两个 moka pots、soup + cream cheese。
- 6 个任务的 mask 包含抽屉、把手、门或旋钮等部件；与多目标任务有重叠，不能相加成16个不同任务。
- 例如 `open the middle drawer` 的实际 mask target 是 `drawer_handle`，旧 oracle 候选却是 `wooden_cabinet_1`。直接取固定柜体根节点会将真实抽屉运动标成零。

LIBERO 本地源码 `bddl_base_domain.py::_create_obj_sensors` 的 `<obj>_pos` 直接读取 `sim.data.body_xpos[obj_body_id[obj]]`，确实是 world frame 的 body origin；不是自动等同于 mask 质心、物体质心或活动子部件的位置。

必须固定每个任务的 point definition：body origin / 指定 body/site / 已声明的物体局部固定参考点；活动部件使用正确 link/site。多目标需明确固定目标集合和事先指定的聚合规则，不能随当前可见性挑物体，也不能任取第一个目标。当前没有自动选择聚合规则，映射清单保留 UNRESOLVED。

重建的可见区域质心与固定 material point 并非同一物理量：纯旋转/遮挡可改变前者而不改变后者。若采用物体 body-origin displacement，应如实称为目标物体位移控制，不能称为“仅消除了相同物理点的重建误差”。旋钮转动但所选中心平移为零也可能是正确 GT，不应为了让信号非零而事后换点。

## 6. 已实现与尚未实现

新增 `src/gae_wam/models/backbones/gt_displacement_targets.py::replace_with_gt_world_displacement`：

```python
targets = replace_with_gt_world_displacement(
    reconstructed_targets,
    current_position_world=p_world_t,       # [B,3], metre
    endpoint_position_world=p_world_tH,     # [B,3], same point(s), same world
    gt_pair_valid=pair_valid,               # bool [B]
    xyz_scale=parent_teacher.xyz_scale,
)
```

无新参数，无 RNG 消耗，GT 不参与梯度；返回同结构 `GeometryEffectTargets`，只更改最后三个值。原始 targets 不被原地修改；其余 values、weights、validity 和 support diagnostics 保留。缺失/非有限 GT 在原有效 support 上报错；原无效 support 可缺失 GT，保持有限零值且不变成有效标签。

**这个函数当前未接入 `ImageWAM._geometric_effect_training_loss`、dataset 或生产 YAML**，不会自动启用，也不能仅改一个未定义的 YAML 键就启动。获得真实数据映射后，接入位置应位于原 teacher 构建完成后、noise/loss 装配前，同时让 dataset 使用实际采样帧提供 GT 两端；必须复测 padding、增强和帧对应。

新增测试 `tests/test_gt_displacement_targets.py` 共12项，与原 teacher/head 的12项回归合计 **24 passed in 2.07s**。验证：

- 分量/单位/符号、world 平移抵消、时序反转。
- 2D values、validity、confidence、RNG 不变，输入不被修改。
- 已有真实 effect loss 中 2D grounding 和 agreement 完全相等。
- 总 loss 差只来自两侧 teacher grounding；teacher/context detach、两侧有效梯度保留。
- 全无效时几何项为零、base image/action toy 监督继续回传。
- 缺失 GT、NaN/Inf、shape/scale 错误；不通过改变 support 掩盖数据缺失。

这是 CPU 数学/模块测试，不是 GT 数据已经可用、完整4B训练集成通过或效果已经验证。

## 7. 后续评价与论文口径（未运行）

GT 只在训练期监督两侧 effect heads；推理与当前主方法完全相同，不输入物体真值。完成 source mapping 和正式训练后固定评最后一步34720，不按中途成绩换 checkpoint。建议沿现有主表的 evaluation seeds42/43/44，Standard 每seed1000、Plus每seed10030；这些不是三次独立 training seeds。

与当前 reconstruction 方法直接按 rollout key 配对，报告 effect size、original-task clustered CI、分seed方向和 exact paired test。完整报告 Plus 七轴，不先验声称相机轴更好。

同时在共同有效窗口上报告 GT/reconstruction 位移的欧氏误差、分轴误差、位移幅度和按任务分解；方向余弦只对声明阈值以上的非零位移计算。静止窗口/低运动窗口比例应保留，不将只在大运动样本算出的结果当作总体。

论文可用的实验设计表述（尚无结果）：

> We propose a privileged-label control that replaces only the reconstructed world-frame displacement targets with simulator-recorded target displacement, while retaining the same 2D supervision, reconstruction-derived support and confidence, loss weights, and action-only inference protocol. This isolates the displacement-label source under matched supervision support, rather than the effect of expanding oracle-label coverage. Correspondence to the recorded training frames and the target-point definition must be established before running this control.

## 8. 交付与复现

- `artifacts/reports/libero_gt_displacement_20260911/source_audit.json`：逐套实际 schema、计数与阻塞项。
- 同目录 `task_mapping_review.csv`：40任务 SAM3 target 与候选实例、子部件/多目标标记。
- 同目录 `experiment_plan.yaml`：**设计文件，非可执行训练配置**。
- 同目录 `cpu_tests.xml`：CPU 回归结果。

```bash
cd /data/user/mask3dimagewam/maskimagewam
env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.:src \
  /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest -q \
  tests/test_gt_displacement_targets.py tests/test_geometric_effect_alignment.py \
  -p no:cacheprovider
```

重新审计可调用 `scripts/analysis/audit_libero_gt_displacement_20260911.py --output NEW_DIRECTORY`；它拒绝覆盖原报告。下一步需要取得这批训练帧对应的 GT 来源并确认目标定义，之后才能制作 sidecar 和正式训练入口。
