# RoboTwin 2.0 Target3D 主 benchmark 执行说明

> 更新：2026-08-07 UTC  
> 结论：代码与在线推理适配已就绪；模拟器原生 target-only mask 的采集、同轨迹
> 回放、RGB 对齐门控和 sidecar 导出已实现。当前环境的 SAPIEN/Vulkan 已通过，
> 但 RoboTwin 117 个 object bundles 只存在 1 个，尚未完成真实渲染 pilot；正式
> clean-50 mask/geometry sidecar 未生成，
> 所以长训练仍应由数据门控阻止。

## 1. 公平实验口径

Target3D 与 matched ImageWAM 必须使用同一口径：

| 项目 | 两路共同设置 |
|---|---|
| 训练数据 | 50 tasks × 前 50 clean episodes = 2,500 episodes |
| RGB | head + left wrist + right wrist |
| 观测 | 当前帧与 16-step 终点帧 |
| action horizon | 16 |
| T-layout | compact 288×256 |
| 训练预算 | 30k steps，8×A800 |
| batch | 6/GPU，gradient accumulation 8，8 GPUs，global batch 384 |
| 初始化 | 同一 RoboTwin 4B action-expert init |
| augmentation | 相同 photometric augmentation；两路均关闭 crop/rotation |

唯一结构差异是 Target3D 是否启用。旧 Target3D 的 32-step、384×320 配置已停用，
不能与 16-step ImageWAM baseline 混合比较。

## 2. 离线与在线输入

统一 LeRobot 数据含 6,075,103 frames、27,500 episodes 和三路 480×640 RGB，但不含
相机标定。官方 raw HDF5 clean archives 含精确的逐帧：

```text
observation/{head_camera,left_camera,right_camera}/intrinsic_cv  [F,3,3]
observation/{head_camera,left_camera,right_camera}/extrinsic_cv  [F,3,4]
endpose/{left_endpose,right_endpose}                              [F,7]
```

几何 exporter 将它们对齐到原始 LeRobot global frame index，输出
`target_geometry_v1`，并把左右 end-effector XYZ 作为双臂 metric anchors。它不读取
或生成 sensor depth。

在线评测从当前 `get_obs()` 读取相同的 K/T 与左右 endpose。正式推理只使用 RGB、语言、
K/T 和 proprio/end-effector anchors；不调用 SAM3，不输入 mask，也不输入 depth。

## 3. mask 的角色与稀疏存储

RoboTwin 的首选 teacher 是模拟器原生 actor segmentation，而不是 SAM3。新增的显式
50-task 映射只联合任务中被操作的目标 actor；robot、arm、gripper、table 和 receptacle
不会进入 mask。双瓶、双鞋、三块积木等任务取多个目标 actor 的并集；可动结构取其
articulation links 的并集。原始 SAPIEN ID 使用 `uint32`，不再经过旧版颜色图的
`uint8` 截断。

SAM3 保留为无 simulator ID 时的 fallback 以及后续 sim-to-real 对齐消融。两种 mask
都只作为训练 teacher；正式推理不调用分割模型。clean-50 只占全部 episode 的 9.1%，
因此使用
`packed_frames_subset_v1`：mask 连续存储，但通过 `source_frame_indices` 映射回原始
LeRobot global index，避免为 25,000 个未训练 randomized episodes 分配空数组。

训练样本经过 clean filter 后本地 index 会压缩，所以 RoboTwin processor 明确使用行内
原始 `index` 查 sidecar；LIBERO 仍沿用本地 `idx`。这两种索引不能互换。

单 episode pilot 的实测：

- head valid 100%；
- left wrist valid 87.77%；
- right wrist valid 0%，因为该相机始终看不到瓶子；
- 至少两个可见 mask 的 frame fraction 为 87.77%；
- 可视化确认 head/left 只覆盖瓶子，没有覆盖机械臂或夹爪。

因此方法按“可见视角子集”构造 visual-hull teacher：至少两个可靠 mask 才提供 3D teacher；
单视角/不可见视角不伪造 mask，并由 semantic reliability 与 safe bypass 处理。

审计图：

```text
artifacts/robotwin2_mask_pilot/adjust_bottle_ep0_grid.png
```

原生 mask 不能随意重新渲染后贴到旧 RGB。正式路径从官方 clean archive 只提取
`seed.txt` 和 `_traj_data`，按原轨迹重新采集 RGB+mask；导出前在每个 episode/camera
的首、中、末帧与官方 RGB 比较，默认要求最大 MAE 不超过 2、PSNR 不低于 35 dB。
不满足时 exporter 直接失败，不写入错误监督。

## 4. 数据制作顺序

### 4.1 先跑原生 mask 单任务闭环

必须在已安装 SAPIEN、`assets/objects` 和 `assets/embodiments` 的 RoboTwin
采集/评测镜像中运行。`adjust_bottle` 对应 task index 0：

```bash
TASK_INDEX=0 GPU_ID=0 ROBOTWIN_PYTHON=python \
  bash scripts/mask/run_robotwin2_native_mask_task.sh
```

默认 `NATIVE_MASK_PILOT=true`，该入口只回放 episode 0，并按顺序执行：提取官方
seed/trajectory → 同轨迹采集三相机 RGB 与 target mask → 强制 RGB 对齐审计 →
写入单 episode pilot store → 输出完整性 audit 和三相机 overlay。它不会预分配
2,500-episode full store。
若本地没有官方 archive，可显式设置 `DOWNLOAD_MISSING=true`；默认不自动下载数百 MB
文件，避免再次挤占共享盘。

真实 pilot 必须检查：三相机 overlay、目标/容器分离、多目标并集、至少双视角帧比例和
RGB 对齐日志。当前工作机的 preflight 已按预期停在缺少 assets，未产生伪结果。

### 4.2 扩展原生 mask 到 50 tasks × 50 episodes

pilot 通过后设置 `NATIVE_MASK_PILOT=false`，再对 `TASK_INDEX=0..49` 提交同一入口：

```bash
NATIVE_MASK_PILOT=false TASK_INDEX=0 GPU_ID=0 \
  bash scripts/mask/run_robotwin2_native_mask_task.sh
```

每个任务导出完成后 mask 已进入约
1-bit/pixel 的 packed store；回放 HDF5 暂时保留供人工审计，确认 sidecar 后再分任务
清理，可把峰值空间控制在单任务规模。最终执行：

```bash
python scripts/mask/audit_robotwin2_mask_store.py \
  --mask-store "$NATIVE_MASK_STORE" --require-complete
```

### 4.3 SAM3 fallback：先跑 50-task pilot（每个 task 一个 episode）

```bash
bash scripts/mask/run_robotwin2_sam3_clean_8gpu.sh
```

默认输出：

```text
.../imagewam_prepared/robotwin_sam3_masks_pilot50_v1
```

审计每个 task 的 head/wrist 可见率、至少双视角 frame fraction，并人工抽查典型的单物体、
双物体、堆叠、开门和交接任务。pilot 未通过时只改 prompt/选择策略，不启动完整生成。

### 4.4 生成全部 2,500 个 clean episode SAM3 mask

```bash
ONE_EPISODE_PER_TASK=false bash scripts/mask/run_robotwin2_sam3_clean_8gpu.sh
```

八个 worker 按 task 分片，同一 ZIP 只由一个 GPU 处理，避免并发下载和 HDF5 争用。默认
保留 raw clean archives，供几何 exporter 复用。

### 4.5 导出 clean geometry

```bash
bash scripts/geometry/run_robotwin2_geometry_clean.sh
```

默认输出：

```text
.../imagewam_prepared/robotwin_target_geometry_clean_v1
```

geometry 与 mask 的 `episode_coverage`、logical frame count、camera order、observation
offsets `[0,16]` 必须完全一致，否则训练 preflight 直接失败。

## 5. 训练

Target3D：

```bash
bash scripts/flux2/run_target3d_j2_robotwin.sh
```

Matched ImageWAM：

```bash
bash scripts/flux2/run_robotwin_matched_base_8gpu.sh
```

建议同一 seed 的两路都跑；如果队列一次只能放一个 job，先提交 Target3D 做 100-step
smoke，确认 loss/显存/吞吐，再完整并行或顺序运行两路 30k。默认关闭 WandB 与
TensorBoard，训练标量写入持久化 launcher log，避免再次因可选日志写满共享盘而中断。

## 6. 评测矩阵

Target3D：

```bash
EXP_PATH=/path/to/run EVAL_TRAIN_STEP=30000 \
  bash scripts/flux2/run_eval_target3d_robotwin.sh
```

Matched ImageWAM：

```bash
EXP_PATH=/path/to/run EVAL_TRAIN_STEP=30000 \
  bash scripts/flux2/run_eval_matched_base_robotwin.sh
```

两路都评 clean/random phase。先用 `TASK_NAMES=task_a,task_b` 和少量 episode 做 smoke，
再扩展 50 tasks。正式表至少包含：

1. Target3D vs matched ImageWAM；
2. 同一 Target3D checkpoint 的 target-on vs target-off；
3. 单相机 drop（两路 RGB 使用相同 drop）；
4. Target3D 外参/内参扰动与 reliability/bypass 统计；
5. replan latency、额外 Target3D latency 和成功率。

## 7. 当前门控状态

GeoBind 重构后的基础设施门禁另有一份独立、机器可读的 Day-10 报告。最小资产集包含
117 个 objects、background textures，以及四个 intervention pilot 与五个 replay audit
任务的并集（共八个 clean archives）。下载使用固定 HF revision、可恢复 cache、SHA-256
receipt 和 missing-only extraction，不覆盖共享盘上的既有文件：

```bash
bash scripts/setup/run_prepare_robotwin2_day10_assets.sh
bash scripts/setup/run_robotwin2_day10_gate.sh --gate priority
```

完整 50-task clean archives 使用：

```bash
ROBOTWIN_DOWNLOAD_SCOPE=all-clean \
  bash scripts/setup/run_prepare_robotwin2_day10_assets.sh
bash scripts/setup/run_robotwin2_day10_gate.sh --gate day10
```

实时文件分别位于：

```text
artifacts/downloads/robotwin2_day10_minimum.log
artifacts/downloads/robotwin2_day10_download_state.json
artifacts/downloads/robotwin2_day10_receipts.json
artifacts/downloads/robotwin2_day10_asset_extraction.json
artifacts/readiness/robotwin2_day10_gate_latest.json
```

| 项目 | 状态 |
|---|---|
| 三相机 compact ImageWAM 对齐 | ✅ 配置组成已验证 |
| 双臂 metric anchors | ✅ 离线/在线适配与测试已完成 |
| sparse sidecar global-index 映射 | ✅ 已修复并测试 |
| 单 episode SAM3 pilot | ✅ 通过，至少双视角 87.77% |
| 原生 actor ID / target-only 50-task mapping | ✅ 已实现，50/50 静态覆盖 |
| 官方 seed/trajectory 同轨迹回放准备 | ✅ 已实现，缺字段时 fail closed |
| replay RGB 对齐门控与 packed exporter | ✅ 已实现，离线测试通过 |
| SAPIEN/Vulkan 与 h5py | ✅ 当前环境只读探测通过 |
| RoboTwin 完整 assets | ⛔ 117 个 object bundles 仅存在 1 个 |
| 原生 mask 真实渲染 pilot | ⛔ 等完整 assets；五个代表任务均未生成 |
| 50-task mask pilot | 🟡 原生 pilot 通过后提交；SAM3 为 fallback |
| 2,500 clean masks | ⛔ 等 pilot 门控 |
| clean geometry sidecar | 🟡 exporter/入口已完成，数据未生成 |
| Target3D 30k | ⛔ 等两类正式 sidecar |
| matched ImageWAM 30k | 🟡 可先跑，但建议与 Target3D 同 seed/预算成对提交 |
| online clean/random eval | 🟡 入口与 K/T/endpose 适配完成，等 checkpoint |

最新机器可读报告位于 `artifacts/readiness/robotwin2_target3d_latest.json`。训练入口
默认要求 training gate 通过，不能用 preflight 或空目录冒充可训练状态。原生 exporter
已用合成 official archive + replay HDF5 完成端到端 packed-sidecar 测试。
