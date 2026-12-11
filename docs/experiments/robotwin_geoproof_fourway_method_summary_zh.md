# RoboTwin GeoProof 四路方法总结

> 文档状态：方法与实验合同按 2026-08-11 的实际代码和配置整理。结果状态快照截至
> 2026-08-11 06:42 UTC：RoboTwin teacher 审计已经通过，正式四路作业正在第一路
> ImageWAM 的 `130/500` step；尚无四路 endpoint 或闭环结果。本文不会把未完成实验写成
> 正向结论。

## 1. 这次四路实验究竟在比较什么

GeoProof 的核心问题不是“哪一种 3D 重建最准确”，而是：在严格对齐的短程 RoboTwin
实验中，目标 mask 和高覆盖三视角几何分别通过什么接口进入 ImageWAM，能否改善图像建模
或动作策略。

四个分支为：

1. **ImageWAM**：纯 RGB 基线；
2. **Mask-ImageWAM**：在 ImageWAM 的生成模态中联合建模目标 mask；
3. **Target3D-ImageWAM V5.4**：显式构造少量 Target3D token/reference，并通过受保护的
   几何差分 residual 修正原始动作；
4. **GeoAlign-ImageWAM**：只在训练时用 3D teacher 约束中间图像特征，部署时不增加 3D
   分支。

共同数据流和四路分叉如下：

```text
RoboTwin official-clean trajectory（每个样本 t → t+16）
│
├── 当前三视角 RGB ──┐
├── 未来三视角 RGB   │      head 192×256
├── language          ├──→ compact T-mosaic 288×256
├── proprio (14D)     │      left/right wrist 各 96×128
└── expert action ×16 ┘
               │
               ├──────────────────────────────────────────────┐
               │                                              │
               │ 训练专用 sidecars                            │
               │  target-only native masks + exact 3-view K/T │
               │                      │                       │
               │                      └─→ any-pair visual hull│
               │                           ≤8 sparse 3D points │
               │                                              │
       released RoboTwin ImageWAM 4B 初始化                   │
               │                                              │
   ┌───────────┼────────────────────┬─────────────────────────┤
   │           │                    │                         │
   ▼           ▼                    ▼                         ▼
ImageWAM   Mask-ImageWAM     Target3D V5.4               GeoAlign
RGB/action  + mask joint      + current Target3D          + mask joint
flow loss   latent/loss       + bounded geometry          + training-only
                               contrast residual           feature alignment
   │           │                    │                         │
   └───────────┴────────────────────┴─────────────────────────┘
                               │
                  matched endpoint + closed-loop screen
```

一个重要边界是：**action-only 推理不会先生成未来 RGB 或未来 mask，再据此产生动作。**
ImageWAM 在训练时联合学习 future RGB flow 和 action flow；部署时 action expert 使用当前观测
prefix 的缓存直接迭代去噪 action。Future RGB/mask/Target3D 是训练目标或辅助模态，不是真实
未来观测输入。

## 2. 共同的数据和 3D teacher

### 2.1 多视角 RGB 如何输入

三路 RGB 并不是交给三个独立 backbone。数据层先按固定 T-layout 拼成一张图：

```text
┌──────────────────────────┐
│        head 192×256      │
├─────────────┬────────────┤
│ left 96×128 │right 96×128│
└─────────────┴────────────┘  = 288×256
```

FLUX.2/ImageWAM 读取这张 mosaic。几何路径同时保留每个相机独立的 mask、内参、外参、图像
尺寸和有效位，因此拼接不会抹掉相机身份。实现见
[robotwin_omnigen2.yaml](../../configs/data/robotwin_omnigen2.yaml)、
[robot_video_dataset.py](../../src/gae_wam/datasets/lerobot/robot_video_dataset.py) 和
[target_geometry.py](../../src/gae_wam/datasets/lerobot/target_geometry.py)。

### 2.2 3D teacher 如何形成

teacher 来自同一条 official-clean trajectory 的离线 simulator replay：

- mask 是 simulator-native actor segmentation，只保留任务中被操作的目标对象；不包含机械臂、
  夹爪或普通 receptacle；
- `K` 和 `T` 是官方原始逐帧标定，外参约定为 `world_to_camera`；
- 不读取 sensor depth，也不读取 simulator object pose；
- 在某个目标 mask 内选射线并沿深度采样，将候选 3D 点投影到其他相机；只保留至少一个相机对
  同时支持的候选，再选择最多 8 个有效点；
- 少于两路有效观测时，该行不伪造高质量几何，而是作为无效/低覆盖样本处理。

因此 teacher 是**由 mask 与标定解析构造的训练伪标签**，不是额外训练的 3D 网络，也不是模型
部署时的输入。Target3D 和 GeoAlign 读取相同的 native mask/K/T sidecar 与同一 any-pair
visual-hull 数据合同；它们如何使用这些点不同，并不意味着每个内部采样超参数完全相同。

冻结协议见
[robotwin_geoproof_fourway_v1.json](../../configs/eval/robotwin_geoproof_fourway_v1.json)，
teacher 实现和特征投影见
[visual_hull_alignment.py](../../src/gae_wam/models/backbones/visual_hull_alignment.py)。

## 3. 方法一：ImageWAM baseline

### 出发点

ImageWAM 是所有增量的共同基线，用来回答：在不提供 mask 和几何的情况下，原始的
RGB world/action model 在完全相同的 RoboTwin 数据和优化预算下能做到什么。

### 训练流程

- 输入条件：当前 T-mosaic RGB、language、14D proprio；
- 监督目标：`t+16` 的 RGB endpoint 和中间 16 步 14D expert action；
- 损失：RGB flow loss 权重 `0.5`，action flow loss 权重 `1.0`；
- 没有 mask latent、Target3D 模块或几何辅助损失。

Future RGB 的作用是训练 ImageWAM 的视觉世界建模表示。它不是 action label，也不会在
action-only 部署时先被完整生成。

### Action expert 实际读取什么

action expert 保留原始 ImageWAM 路径：当前 RGB、文本和 proprio 形成 video prefix/cache，
action token 在原 MoT 中读取这个缓存并逐步去噪。不存在额外 3D K/V、FiLM 或 residual。

### 推理合同与时延

- 需要：当前 RGB、language、proprio；
- 不需要：SAM、mask、depth、真值 mask、相机 K/T、3D teacher；
- 时延：四路比较的基准值。

任务配置见
[robotwin_flux2_klein_4b_matched_clean_imagewam.yaml](../../configs/task/robotwin_flux2_klein_4b_matched_clean_imagewam.yaml)。

## 4. 方法二：Mask-ImageWAM

### 出发点

Mask-ImageWAM 借鉴 MaskWAM 的核心思想：除了 future RGB/action，还要求共享模型显式建模
task-relevant object mask。假设是，目标级语义和空间支撑可以让世界模型把容量集中在真正影响
操作的对象上。

### 训练输入、监督和新增结构

- 当前 RGB 和当前 target mask 分别通过同一个 FLUX.2 autoencoder；两者在 latent **通道维**
  拼接，而不是把 mask 画到 RGB 上，也不是单独外挂一个 segmentation backbone；
- 当前 mask 以 `p=0.5` 做整样本 dropout，drop 后使用 unknown-mask sentinel，避免模型只能在
  始终有真值 mask 时工作；
- 未来 RGB 与未来 target mask 同样组成联合生成 latent；
- 总损失权重为 RGB `0.5`、mask `0.5`、action `1.0`；
- mask-only 随机流与 RGB/action 随机流隔离，避免仅因扩大 latent 就改变 matched baseline 的
  diffusion/action noise。

mask 是目标对象监督，不是机械臂/夹爪的全场景 segmentation。实现见
[mask_imagewam_flux2_klein_4b.yaml](../../configs/model/mask_imagewam_flux2_klein_4b.yaml) 和
[imagewam.py](../../src/gae_wam/models/backbones/imagewam.py) 中
`_encode_flux2_joint_tokens`、`_get_flux2_training_masks` 与 `_sample_flux2_training_noise`。

### Action expert 实际读取什么

它仍然是原始 ImageWAM action expert，没有独立的“mask K/V cache”。当当前 mask 可用时，
action token 读取由 RGB+mask joint latent 构成的当前 video prefix；mask-free 条件下，该通道是
unknown sentinel。Future mask 通过训练共享 video/MoT 表示产生影响，但 action-only 推理**不会**
先预测一张 future mask 再执行动作。

### 推理合同与时延

正式 GeoProof 闭环设置 `mask_provider=none`、`mask_sidecar_dir=null`、`mask_required=false`：

- 需要：当前 RGB、language、proprio；
- 不需要：SAM、在线 mask、真值 mask、depth、K/T、3D teacher；
- 可选的 dataset-mask/oracle 仅用于诊断“当前 mask 若完美可用时的上限”，不能当部署结果；
- 相比 RGB baseline，会多一次 mask-sentinel 的 VAE 编码和扩大后的输入/输出投影，但不运行
  SAM 或额外 foundation model；预期额外时延较小，正式数值仍应实测，不能写成严格零。

任务与数据配置见
[robotwin_flux2_klein_4b_mask_clean_imagewam.yaml](../../configs/task/robotwin_flux2_klein_4b_mask_clean_imagewam.yaml)
和 [robotwin_mask_clean.yaml](../../configs/data/robotwin_mask_clean.yaml)。

## 5. 方法三：Target3D-ImageWAM V5.4

### 出发点

Target3D V5.4 尝试给动作一个显式、目标中心的 metric-3D 条件，同时保留 ImageWAM 已有的
视觉/action 能力。它不是用 3D token 替换 ImageWAM，而是在原始 action 结果旁增加一个受保护、
幅值很小的几何修正。

### 当前 Target3D 如何形成

当前 RGB prefix 的多视角特征被重新拆成各相机 feature map。目标模块结合图像特征和文本产生：

- `8 × 256` 的 current Target3D tokens；
- 最多 8 个 current 3D references（世界坐标 XYZ）；
- visibility、uncertainty 和 geometry/semantic reliability；
- RoboTwin 的左右末端执行器世界坐标作为双 agent anchors。

训练时，native masks + K/T 构造的多点 visual-hull set 监督 coarse centroid 和无序 final
reference set；最终 reference 使用双向 Chamfer 与确定性 balanced matching，避免把同一个点复制
到 8 个 slot。`total_trust_radius=0.05 m` 是 refinement 的安全上限，不要求每个 object 或
reference 实际移动 5 cm。

### Future Target3D 扮演什么角色

V5.4 继承了 joint Target3D training stream：它从 current tokens/reference 与文本预测一个
结构化 future Target3D state，并用 future mask、future K/T 和 future visual hull 产生辅助损失。
但本配方明确设置：

```text
target_action_mode = current
joint_stream_runtime_enabled = false
target_kv_enabled = false
target_film_enabled = false
```

因此 future Target3D **不进入 action expert，也不在部署时运行**。它是训练辅助任务，不是真实
未来观测泄漏。

### Action expert 实际读取什么

动作由两部分组成：

```text
base_action = 原始 ImageWAM action stream(base RGB/text/proprio cache)

geometry_delta = f(detached base hidden,
                   same target semantic tokens + agent-relative XYZ)
               - f(detached base hidden,
                   same target semantic tokens)

final_action = base_action + reliability_gate × capped(geometry_delta)
```

V5.4 的关键是 `geometry_delta` 在**同一语义条件**下只对显式 XYZ 增量做差，因此不能仅靠
target semantic token 产生 residual。坐标相减、几何 increment 和 residual 差分使用受保护的
FP32 路径；residual 的每样本 RMS 最多为 detached base-action RMS 的 `5%`。配置还要求
triangulated/history-valid reference，workspace fallback 不得冒充有效 3D action supervision。

同时必须注意：

- 原始 ImageWAM action stream 始终存在；
- Target3D 没有替换原始 video K/V；
- 本配方关闭旧 Target3D K/V 与 FiLM 注入；
- V5.4 的 action condition 被 detach，action residual loss 不通过该接口任意拖动 3D
  reference；目标模块主要由几何/未来辅助监督学习。

具体 residual 实现在
[target_action_residual.py](../../src/gae_wam/models/backbones/target_action_residual.py)，配置见
[target3d_v54_geometry_contrast_robotwin_imagewam_flux2_klein_4b.yaml](../../configs/model/target3d_v54_geometry_contrast_robotwin_imagewam_flux2_klein_4b.yaml)。

### 推理合同与时延

- 需要：当前 RGB、language、proprio、当前三相机 K/T、当前左右末端执行器位置；
- 不需要：SAM、真值/预测 mask、sensor/predicted depth、visual-hull teacher、future K/T、
  future RGB 或 future Target3D；
- 当前 Target3D 从缓存的当前图像特征构造一次；小 residual expert 在每个 action denoise step
  被调用；
- 因而它是四路中唯一有明确额外 3D 部署计算的分支。它不做稠密 3D 重建，预计远小于再运行
  一个大型视觉模型，但不能在 profile 前宣称“无时延”。

任务入口见
[robotwin_flux2_klein_4b_target3d_v54_geometry_contrast_imagewam.yaml](../../configs/task/robotwin_flux2_klein_4b_target3d_v54_geometry_contrast_imagewam.yaml)，
future 辅助流见
[joint_target3d_stream.py](../../src/gae_wam/models/backbones/joint_target3d_stream.py)。

## 6. 方法四：GeoAlign-ImageWAM

### 出发点

GeoAlign 改变了 3D 的使用位置：不强制 action expert 读取结构化 3D，而是在 ImageWAM 本来就
负责 future image modeling 的中间视觉表示上施加 3D 一致性。希望 3D 作为训练约束改善共享
视觉表征，同时部署保持 Mask-ImageWAM 的接口和规模。

### 训练输入、监督和新增模块

GeoAlign 以 Mask-ImageWAM 为基底，额外执行：

1. 捕获 FLUX.2 `single block 9` 的 **future/noisy target-token interval**；
2. 将 T-mosaic hidden state 拆回 head/left/right feature maps，本实验重采样到每视角
   `12×16`；
3. 用 future target masks 与 future K/T 构造最多 8 个 visual-hull points；
4. 将同一 3D 点投影到各相机，在对应位置双线性采样中间特征；
5. 把 3D 点转换到 camera-0 坐标并生成固定 Fourier XYZ code；小 projector 让采样特征在
   方向和尺度上匹配该 stop-gradient code；
6. 同一 3D 点在不同相机采样到的特征再做 correspondence loss。

可概括为：

```text
L = 0.5 L_RGB + 0.5 L_mask + 1.0 L_action
    + λ(step) [1.0 L_angular + 0.05 L_scale + 0.25 L_cross-view]

λ(step): 前 100 steps 从 0 线性升到 0.02
```

监督直接发生在 feature space，不需要把 3D 重新渲染成一张图，也不训练 dense reconstruction。
高噪声 future state 被过滤（`max_training_sigma=0.90`），有效点损失在 DDP ranks 上按真实
valid mass 归一。

实现与配置见
[geometry_alignment.py](../../src/gae_wam/models/backbones/geometry_alignment.py)、
[mask_geoalign_imagewam_flux2_klein_4b.yaml](../../configs/model/mask_geoalign_imagewam_flux2_klein_4b.yaml)
和 [imagewam.py](../../src/gae_wam/models/backbones/imagewam.py) 中
`_geometry_alignment_training_loss`。

### Action expert 实际读取什么

action expert 读取的仍是 Mask-ImageWAM 原始 MoT action stream。没有 Target3D token K/V、
没有几何 residual，也没有在 action 前生成 3D。几何 loss 只能通过更新共享 ImageWAM/FLUX
参数间接改变动作表示。

### 推理合同与时延

- 正式 mask-free 闭环只需要当前 RGB、language、proprio；
- 不需要 SAM、mask、depth、K/T、3D teacher、projector 或 ControlNet；
- 推理不请求 block-9 feature capture，不构造 visual hull，也不执行 projector；
- 因此部署计算图基本等同于 Mask-ImageWAM，额外 3D 推理时延为零；checkpoint 内未使用的
  projector 也可在部署导出时剥离。

GeoAlign 是 **training-only loss**，不是 ControlNet、额外图像条件分支或在线 3D 模型。

## 7. 四路严格横向对比

| 项目 | ImageWAM | Mask-ImageWAM | Target3D V5.4 | GeoAlign-ImageWAM |
|---|---|---|---|---|
| 方法目的 | RGB/action 基线 | 显式目标语义建模 | 显式 metric-3D 修正动作 | 用 3D 塑造视觉特征 |
| 当前 RGB | 是 | 是 | 是 | 是 |
| 训练时 current mask | 否 | 是，50% dropout | 仅作几何 teacher；不作 runtime prompt | 是，50% dropout |
| 训练时 future mask | 否 | joint mask target | future Target3D 辅助 teacher | joint mask target + GeoAlign teacher |
| 训练时 K/T | 否 | 否 | current/future 几何监督 | future feature supervision |
| 3D teacher | 无 | 无 | visual-hull reference set | visual-hull sampling/correspondence |
| 新增模型 | 无 | joint mask latent I/O | Target3D module + future auxiliary stream + residual expert | 小 feature projector（仅训练） |
| Action expert 读取 | 原 RGB/text/proprio cache | RGB+mask joint prefix（mask-free 时 sentinel） | 原 action stream **加** current Target3D geometry-contrast residual | 原 Mask-ImageWAM action stream |
| 原 ImageWAM action stream | 保留 | 保留 | **保留，未被替换** | 保留 |
| Future RGB 角色 | 训练视觉目标 | 训练视觉目标 | 训练视觉目标 | 训练视觉目标和被对齐的 hidden interval |
| Future mask 角色 | 无 | 联合生成监督 | future Target3D 辅助标签 | 联合生成监督 + 3D teacher mask |
| Future Target3D 进入动作 | 无 | 无 | **否** | 无此模态 |
| 正式推理需在线 mask/SAM | 否 | 否 | 否 | 否 |
| 正式推理需 depth | 否 | 否 | 否 | 否 |
| 正式推理需 K/T | 否 | 否 | **需要当前 K/T** | 否 |
| 推理额外成本 | 基准 | 小：mask sentinel 编码/扩大 I/O | 中小但非零：current 3D + 每步 residual | 与 Mask 基本相同；3D 额外为零 |
| 当前证据定位 | 对照 | LIBERO 有待复验的正向 signal | 历史完整机制，LIBERO 未过科学 gate | LIBERO 当前版本为负，RoboTwin 验证高覆盖是否改变结果 |

## 8. 四个常被混淆的概念

| 概念 | 本质 | 由什么产生 | 是否是学习参数/表示 | 是否部署需要 |
|---|---|---|---|---|
| **3D teacher** | 训练伪标签：最多 8 个 mask-supported 世界点及有效性/置信度 | 离线/训练时由多视角 target mask + K/T 解析构造 | 否 | 否 |
| **3D reference** | 每个 Target3D slot 的显式世界坐标 XYZ；也是 deformable sampling/refinement 的位置状态 | Target3D 模块从当前图像、相机射线和历史先验初始化并细化；训练时对 teacher set | 坐标本身不是 embedding，但由学习模块预测/细化 | 仅 Target3D V5.4 需要当前 reference |
| **3D token** | 每个目标 slot 的 256D 学习特征，编码目标外观、语义、可见性及与 reference 相关的信息 | 当前 RGB feature + text + reference-aware sampling/refinement | 是 | 仅 Target3D V5.4 residual 读取 current token |
| **GeoAlign feature supervision** | 在 teacher 投影位置采样 FLUX 中间特征，对齐固定 XYZ code 和跨视角对应 | future/noisy hidden + training-only teacher projector | projector 可学习；没有部署 3D token/reference 输出 | 否 |

简而言之：teacher 是答案来源，reference 是显式 XYZ 状态，token 是围绕这些位置形成的学习
特征，GeoAlign 则只是在已有图像 hidden 上施加训练约束。把四者都叫“3D token”会导致对
输入、监督和部署成本的错误判断。

## 9. 公平对比合同

四路正式合同固定为：

| 合同项 | 固定值 |
|---|---|
| 初始化 | released RoboTwin FLUX.2 Klein 4B ImageWAM checkpoint |
| 数据 | RoboTwin official-clean unified dataset |
| Tasks | `adjust_bottle`, `beat_block_hammer`, `handover_block`, `open_microwave`, `scan_object` |
| Episodes | 每任务 50，共 250 |
| 切分 | episode-level，val proportion `0.1` |
| 实际窗口数 | train `52,796` / val `6,954`（当前展开审计） |
| Seed | `42` |
| Optimizer steps | `500` |
| GPU | 8；四路依次各使用全部 8 卡训练 |
| Micro batch / GPU | `6` |
| Gradient accumulation | `8` |
| Effective global batch | `6×8×8=384` |
| LR | main/action/proprio `5e-5`，video `1e-5`，新增模块 `1e-4` |
| Warmup | `25` steps |
| Augmentation | photometric-only；禁止 crop/rotation，避免破坏 mask/K/T 对齐 |
| Checkpoint | 每路只保留 step-500 weights；`save_training_state=false` |

训练脚本会审计四路 resolved config；共同字段不得漂移。Target3D 与 GeoAlign 的 mask/K/T
teacher source 相同，ImageWAM 在 endpoint audit 中可以读取 mask sidecar 作为评分标签，但
这不会开启其 mask 模型。统一入口见
[run_robotwin_geoproof_fourway_8gpu.sh](../../scripts/flux2/run_robotwin_geoproof_fourway_8gpu.sh)
和
[run_robotwin_geoproof_end_to_end_8gpu.sh](../../scripts/flux2/run_robotwin_geoproof_end_to_end_8gpu.sh)。

### 统一评测

1. **Endpoint audit**：32 个 geometry-eligible held-out endpoints，报告 RGB、目标区域、mask、
   跨视角指标；主结果为 mask-free，dataset current mask 只作 oracle 诊断。
2. **Closed-loop screen**：同五任务，每任务 5 episodes，seed 42，action horizon/replan 都为
   16，10 个 inference steps；四路各用 2 GPU 并行。

闭环只是低成本 mechanism screen，不是 RoboTwin 完整 benchmark 统计结论。评测实现见
[evaluate_mask_imagewam_endpoint.py](../../scripts/analysis/evaluate_mask_imagewam_endpoint.py)。

## 10. 每个比较可以回答什么

- **Mask − ImageWAM**：联合目标 mask 模态是否在不调用在线 SAM 的情况下，改善 ImageWAM
  的目标建模和 policy；
- **Target3D V5.4 − Mask**：在相同目标语义数据基础上，显式 current XYZ + action residual
  是否带来额外 policy 收益，额外部署成本是否值得；
- **GeoAlign − Mask**：3D 是否可以只作为 training-only representation regularizer 产生净收益；
- **GeoAlign − Target3D**：在共同高质量 teacher 来源下，“塑造共享视觉表示”和“显式修正
  action”哪种接口更稳；但两者辅助目标不同，不能把差值解释成单一变量；
- **GeoAlign − ImageWAM**：Mask+GeoAlign 的组合总效应，不能单独归因给 3D；
- **mask-free − oracle-mask**：当前 mask 可用性是不是瓶颈；oracle 不是部署主结果；
- **endpoint − closed loop**：更好的 future edit/一致性是否真正转化为 action success。图像
  指标改善本身不等于 policy 改善。

## 11. 已有证据、当前 RoboTwin 状态和不能声称的结论

### 11.1 已有 LIBERO 证据

这些是先前的 matched short experiment，不能直接当作 RoboTwin 结果：

- Mask-ImageWAM 相对 RGB 在 16 个 mask-free endpoints 上呈正向 signal：跨视角 prediction-
  residual disagreement 下降 `6.48%`，target-region RGB MAE 下降 `7.45%`，PSNR/SSIM 小幅
  提升；但 paired bootstrap 区间跨 0，尚不是稳健统计结论。
- 当前 absolute-Fourier GeoAlign 相对 matched Mask 在 LIBERO 上反而使跨视角残差恶化
  `2.24%`，target MAE 恶化 `1.01%`。projector 的 readout 能拟合 teacher，但没有把共享
  feature 塑造成更一致的表示；监督覆盖稀疏是重要嫌疑。
- Target3D V5.4 的 8-GPU 1k LIBERO smoke 数值和几何合同通过，但科学 gate 为 `NO_GO`：
  action advantage、reference-only shuffled gap 和覆盖率均未达门槛。固定 batch 证明机制可
  优化，`off/current/ungated` 的两条闭环 trial 又全部同分；两者都不能冒充 policy 增益。

完整历史证据见 [PROGRESS.md](../../PROGRESS.md) 和
[target3d_v54_root_cause_20260809.md](target3d_v54_root_cause_20260809.md)。

### 11.2 当前 RoboTwin teacher 审计

已完成并通过的只是数据/teacher gate：

- 5 tasks × 50 episodes = `250/250` episodes；
- `59,750` stored frames；
- 至少两视角有效 mask 的 frame fraction 为 `0.96733`；三视角同时有效为 `0.39493`；
- task-balanced 2,048-frame teacher audit：row validity `0.85547`；
- 平均有效点 `5.6641/8`，有效行均值 `6.6210/8`；
- 门槛分别为 row validity `>=0.50`、mean points `>=4.0/8`；
- 不含 sensor depth 或 simulator object pose。

这证明 RoboTwin 三视角 native-mask teacher 的**覆盖率**显著高于 LIBERO 参考值 `0.3008`；
它不证明每个 visual-hull 点都是唯一精确的物体表面点，也不证明任何模型已经提升。

审计产物位于：

```text
/data/user/gae_wam/ImageWAM/runs/robotwin_geoproof/
robotwin-geoproof-fourway-s500-seed42-r1/sidecar_preflight.json
```

### 11.3 尚未得到的 RoboTwin 结果

截至本文快照：

- 首次训练因固定 LeRobot source 未加入 `PYTHONPATH` 而在 step 0 前失败；该问题已修复，未产生
  错误 checkpoint；
- `train_only` 重提已经进入第一路 ImageWAM，最新日志为 `130/500`；loss 有限，尚未生成
  step-500 weights；
- Mask、Target3D、GeoAlign 三路训练尚未完成；
- 四路 endpoint comparison 与 closed-loop comparison 尚不存在。

所以现在可以说“teacher 质量 gate 通过、正式对比正在运行”，不能说“RoboTwin 上 3D 已经
有效”“三视角已经让 Target3D 超过 baseline”或“3D 足以替代 4D”。

## 12. GeoBind 与本流水线的关系

GeoBind matched intervention 暂停，已存在的成功 groups、candidate denominator 和 failure
receipts 保留。GeoBind 研究的是：

```text
physical relation intervention  →  expert action response
```

本四路 GeoProof 研究的是同一 clean dataset 上 mask/3D 如何进入 ImageWAM。它不采集
base/sham/M-shift/G-shift，不修改 expert，也不使用 GeoBind action-delta label。两条线不能在
结果表或数据合同中混为一谈。

