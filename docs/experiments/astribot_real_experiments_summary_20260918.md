# Astribot 真机数据实验总览：任务、数据路径、训练设置与模型

整理日期：2026-09-18。状态核查截至 09:02 UTC（北京时间 17:02）。

本文记录的是**基于星尘真实采集数据完成的策略训练**，不等于已经在实体机器人上完成闭环测试。依据为实际 run 的 resolved config、数据清单、teacher manifest、完成标记与离线评估 JSON；早期方案文档仅作背景，不用其过时的“未训练/未完成”状态替代当前产物。

## 1. 当前实验范围与结论

- 四个任务：篮球入筐、叠毛巾、收纳笔、礼物装盒。
- 每任务分别训练 ImageWAM 与 EffectWAM，后者在代码/run 中命名为 `geoeffect`。共 **8 个独立模型**，不是一个四任务混合模型。
- 全部为 training seed 42、30,000 optimizer steps，8 个 `completed_30000.json` 与最终权重均存在。
- 各任务分别从相同基础预训练资源初始化，不从已训 ImageWAM 或其他任务策略续训。这里“独立训练”不表示所有网络都随机初始化。
- 两种方法都不输入、不预测 mask；EffectWAM 使用训练期 2D+3D geometric teacher。
- 真机 3D teacher 是**未完成外参标定验收的 FK 近似几何先验**，不是 simulator GT 或已标定世界坐标真值。
- 已有固定 64 窗口离线验证；2026-09-18 的八模型 GPU 开环 pilot 已通过，全量逐帧开环评估正在运行。本文没有可据以报告四任务实体机器人闭环成功率的记录。

## 2. 路径约定与证据入口

以下三个根目录均为实际路径。后文出现 `REPO/...`、`DATA/...`、`RUN_ROOT/...` 时，拼接对应绝对路径即可；这些是文档简写，不要求设置环境变量。

| 简写 | 绝对路径 | 用途 |
|---|---|---|
| REPO | `/data/user/mask3dimagewam/maskimagewam` | 代码、配置、审计和文档 |
| DATA | `/data/user/mask3dimagewam/data/astribot_four_tasks_full_v1` | 持久化数据、mask、teacher |
| RUN_ROOT | `/data/user/mask3dimagewam/runs/astribot-four-single-30k-20260910-r1` | 八个实际完成的训练 run |

冻结数据选择清单：

`/data/user/mask3dimagewam/maskimagewam/artifacts/astribot_four_task_imagewam_20260910_r1/selection.json`

每个实际 run 的证据文件：

| run 内相对路径 | 内容 |
|---|---|
| `config.yaml` | 实际解析后的训练参数、初始化资源、数据/teacher 路径 |
| `code/` | 该次运行冻结的代码；追溯实际实现时优先于当前工作区 |
| `assets/train.json`、`assets/validation.json` | 每条轨迹的原始 root、暂存 root、episode、帧数、指令及 split |
| `assets/preparation_summary.json` | 原生 RGB/action 数据准备摘要 |
| `assets/dataset_stats.json` | 本任务 train-only 归一化统计 |
| `assets/qwen512/` | 本任务指令的 Qwen512 cache |
| `assets/teacher_candidate_fk_v1/manifest.json` | 仅 GeoEffect：实际接入的 teacher 来源与有效性统计 |
| `completed_30000.json` | 30k 完成标记及最终权重位置 |
| `eval/action_only_step_030000.json` | 最终固定 64 窗口的离线动作评估 |
| `logs/`、`tensorboard/` | 实际训练日志与曲线 |

注意：GeoEffect 的 `preparation_summary.json` 仍有 `teacher_used: false`，它只描述共用 RGB/action 预处理步骤，**不能据此认定 GeoEffect 未使用 teacher**。实际数据类为 `AstribotCachedEffectDataset`，且配置启用几何监督并指定上述 teacher cache；应联合这些证据判断。

## 3. 四任务说明及数据规模

下表任务说明按数据指令解释，不补造尚未现场确定的成功判定或限时规则。

| 任务 / profile | 示范目标与原始指令 | 全部轨迹 | Train / Val | Train 帧 | Val 帧 |
|---|---|---:|---:|---:|---:|
| 篮球入筐 / `basketball` | 将玩具篮球放入玩具篮筐；`put the toy basketball in toy basket frame` | 898 | 848 / 50 | 182,952 | 11,187 |
| 叠毛巾 / `fold_towel` | 折叠毛巾；`fold towel` | 978 | 928 / 50 | 266,022 | 14,394 |
| 收纳笔 / `penholder` | 清理桌面笔/画笔并收纳至笔筒；保留 `clean the pens on the table` 和 `put the brushes and pens into the good luck pen holder` 两种原指令 | 799 | 749 / 50 | 301,732 | 18,349 |
| 礼物装盒 / `pack_gift` | 将礼物装进礼盒；`Pack the gift to gift box` | 1,060 | 1,010 / 50 | 335,836 | 17,029 |
| 合计 | 四任务独立训练 | **3,735** | **3,535 / 200** | **1,086,542** | **60,959** |

总帧数 1,147,501。这里“全量”指这四任务已冻结的 11 个采集根的全部轨迹，不是整个星尘数据库，也不是每任务抽 400 条。验证轨迹不参与训练梯度更新。原始数据缺少完整逐条成功认证，不能称为全部人工验收成功的示范。

### 3.1 原始采集目录 → 个人盘暂存目录

下表 `root-xxx` 的完整目标路径为 `DATA/sources/<profile>/root-xxx`。例如篮球 root-000 为 `/data/user/mask3dimagewam/data/astribot_four_tasks_full_v1/sources/basketball/root-000`。

| profile | 暂存 root | 原始目录（完整路径） | Train / Val 轨迹 |
|---|---|---|---:|
| basketball | root-000 | `/data/user/lumo1-sft/big_basketball/20251020_big_basketball_1_s1_10` | 297 / 50 |
| basketball | root-001 | `/data/user/lumo1-sft/big_basketball/20251020_big_basketball_s1_10` | 551 / 0 |
| fold_towel | root-000 | `/data/user/lumo1-sft/fold_towel/20251020_Folding_towel_s1_26` | 313 / 25 |
| fold_towel | root-001 | `/data/user/lumo1-sft/fold_towel/20251021_Folding_towel_s1_30` | 615 / 25 |
| penholder | root-000 | `/data/user/lumo1-sft/penholder/20250915_Grab_pen_holder_s1_26` | 185 / 15 |
| penholder | root-001 | `/data/user/lumo1-sft/penholder/20250917_Insert_pen_s1_5` | 385 / 15 |
| penholder | root-002 | `/data/user/lumo1-sft/penholder/20250919_Insert_pen_s1_5` | 179 / 20 |
| pack_gift | root-000 | `/data/user/lumo1-sft/pack_gift/20251022_Takeout_box_New_s1_10` | 438 / 10 |
| pack_gift | root-001 | `/data/user/lumo1-sft/pack_gift/20251023_Takeout_box_New_s1_30` | 370 / 10 |
| pack_gift | root-002 | `/data/user/lumo1-sft/pack_gift/20251024_Takeout_box_New_s1_10` | 5 / 20 |
| pack_gift | root-003 | `/data/user/lumo1-sft/pack_gift/20251027_Takeout_box_s1_30` | 197 / 10 |

原始目录来自实际 run 清单的 `original_root` 字段；跨平台访问仍取决于挂载与原目录权限。读取训练/验证数据应优先使用清单中持久化的 `root`，不要重新扫描原库后另行划分。

### 3.2 数据文件与划分方式

每个暂存 root 内：

```text
data/chunk-000/episode_000000.parquet
videos/chunk-000/images_dict.head.rgb/episode_000000.mp4
videos/chunk-000/images_dict.left.rgb/episode_000000.mp4
videos/chunk-000/images_dict.right.rgb/episode_000000.mp4
```

以上为命名示例，真实 episode 编号由 manifest 指定；chunk 为 `episode_index // 1000`。三个相机分别是头部、左腕、右腕，不能与 LIBERO 外部相机名称混用。

- State 列：`cartesian_so3_dict.cartesian_pose_state`。
- GT command 列：`cartesian_so3_dict.cartesian_pose_command`。
- 原生视频：头部 1280×720、腕部 640×360；数据动作频率 30 Hz。
- 每任务留 50 条完整轨迹，保留历史 validation 身份并确定性补足；selection seed 为 **20260910**，不同于 training seed 42。
- 是 episode-disjoint，不是按帧随机划分，也不是所有采集批次/场景完全隔离。比例随任务规模变化，并非统一 10%。
- 同任务两方法的 `train.json`、`validation.json`、`dataset_stats.json` 本次逐项 JSON 比较完全相同。
- 每帧作为训练起点；动作窗口不跨轨迹，末尾 padding 不参与动作 loss；teacher 无效不删除原生训练窗口。
- `config.yaml` 的 `prepared_root=/tmp/astribot-30k-...` 是当时节点本地预解码缓存，不是可迁移的数据根。复用实验要依据持久化清单和 source 文件重新准备，不应依赖旧 `/tmp`。

## 4. 两种方法共同的实际训练设置

| 项目 | 实际设置 |
|---|---|
| 训练组织 | 每任务、每方法各一个独立 run；顺序 bash 仅负责调度，不传递前一任务权重 |
| 预算 | 30,000 optimizer steps，cosine 总预算 30k；不是 30 epochs |
| GPU / batch | 单任务单机 8 GPU；每卡 batch 8；gradient accumulation 1；global batch 64 |
| Training seed | 42 |
| 精度 / 分布式 | bf16，DeepSpeed ZeRO1 |
| 优化器 | AdamW，betas=(0.9, 0.95)，weight decay=0.01 |
| 学习率 | ActionDiT / proprio=5e-5；video=1e-5；base=5e-5；GeoEffect head 继承 base |
| 调度 / 裁剪 | cosine，warmup 500 steps；梯度 norm clip=1.0 |
| 初始化 | FLUX.2-klein-base-4B + VAE；34D ActionDiT、proprio encoder 按 seed42 初始化；`action_dit_pretrained_path=null` |
| 续训 | `resume=null`；不加载先前篮球、LIBERO 或已训练 ImageWAM policy |
| LoRA | 禁用 |
| 文本 | Qwen3-4B，context=512；预缓存，训练不在线加载 text encoder |
| 输入图像 | 头部/左腕/右腕 RGB；T-layout 高288×宽320 |
| State / action | 34D，horizon=16；训练动作频率30 Hz |
| 归一化 | 仅本任务训练集有效相对动作的 q01/q99，使用同一个 observed state 还原整段 chunk |
| 数据增强 | 50% 概率 ColorJitter(0.15,0.15,0.15,0.02)；无额外空间随机 crop/flip；验证无增强 |
| DataLoader | 每进程 workers=4，prefetch_factor=2，persistent_workers=true |
| 原生 loss | image/video 系数0.5，action系数1.0 |
| mask | `mask_enabled=false`，无 mask 输入或 mask 预测 |
| 保存 / 验证 | 每5,000步；验证每rank 8个、共64个固定 held-out windows，10步 action-only denoising |
| 日志 | 每10步记录；TensorBoard开启，W&B关闭 |
| checkpoint 选择 | 固定最终 step030000，不按验证分数另挑 best |

实际基础资源路径：

```text
/data/user/gae_wam/ImageWAM/checkpoints/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors
/data/user/gae_wam/ImageWAM/checkpoints/flux2/FLUX.2-dev/ae.safetensors
/data/user/gae_wam/ImageWAM/checkpoints/qwen/Qwen3-4B
```

ActionDiT 配置：action_dim=34、hidden_dim=1024、num_heads=24、attn_head_dim=128、double layers=5、single layers=20、mlp_ratio=4、max_action_horizon=64、gradient checkpointing=true。**max_action_horizon=64 是结构上限，实际监督/推理 chunk 是16。** 视频和动作 scheduler 的 train/infer shift 均为5，num_train_timesteps=1000。

配置中的 `num_epochs` 分别为篮球11、毛巾8、笔7、礼物6，是覆盖30k步的循环上限；真正停止条件是 max_steps=30000。根据各任务 steps_per_epoch=2859/4157/4715/5248，30k约对应10.49/7.22/6.36/5.72个数据轮次，不能写成各任务相同epoch。

### 4.1 34D 状态/动作约定

| 区间（Python切片） | 部件 |
|---|---|
| `[0:9]` | torso：位置3D + 旋转6D |
| `[9:18]` | 左臂：位置3D + 旋转6D |
| `[18]` | 左夹爪 |
| `[19:28]` | 右臂：位置3D + 旋转6D |
| `[28]` | 右夹爪 |
| `[29:31]` | head |
| `[31:34]` | chassis |

6D rotation 取旋转矩阵前两**行**，不是前两列。平移、旋转及底盘按训练 processor 使用相对当前 state 的约定；夹爪和头部保留绝对量定义。16个预测 command 对应 `t ... t+15`；训练未来 RGB / geometric effect endpoint 为 `min(t+16, episode_length-1)`，两种索引不能混写。

### 4.2 与其他参考协议的关系

采用“按任务独立训练”的组织思路，但不是完整照搬 pi0/pi05/Lumo 设置。当前 global batch64，而已有参考记录常为256；动作维度、chunk、图像布局、初始化和学习率调度也不同。不能说所有超参数均与参考实现或某一论文完全一致。

历史依据与限制见 [四任务协议溯源](astribot_four_single_imagewam_20260910.md)：其中 Mycroft 篮球实际运行日志为 `/data/mycroft/baseline/openpi/logs/basketball_32/log-0.1.log`，Lumo 独立已完成篮球训练记录位于 `/data/zihengkang/Qwen2.5-VLA-lumo-dev/lumo/`。这些作为协议参考，不是本项目八个模型的训练记录或实体机器人评测结果。

## 5. EffectWAM：额外监督与 mask / teacher 路径

ImageWAM 不读取 geometric teacher。EffectWAM 保留完全相同的原生 image/action 任务，同时启用既有 GeoEffect V1 双侧 grounding 与 explicit agreement，不是 Grounding-only。

```text
L = 0.5 L_image + 1.0 L_action
  + 0.02 × ramp_100(step)
    × (1.0 L_edit_ground + 1.0 L_action_ground + 0.5 L_agreement)
```

辅助项实际包含 sigma∈[0.05,0.90] gating、validity、confidence 与 global weighted mean；上式不是省略权重后的裸均值。

- effect=12D：三个视角各 `du,dv,dlog(area)`，共9D，加3D displacement。
- `teacher_3d.version=v1`，`teacher.enable_3d=true`，`xyz_scale=[0.2,0.2,0.2]`。
- alignment=`current_symmetric`，architecture=`conditional_difference_rms_v1`，hidden_dim=256，Huber beta=0.1。
- edit/action grounding 权重各1，agreement权重0.5；shuffled_action_weight=0。
- joint training；current context detach、teacher detach；没有额外 staged adaptation。
- noise_weight_mode=`uniform_in_band`；loss_start_step=0、ramp=100。
- teacher 某维无效时，只关闭对应几何辅助监督；image/action 窗口照常训练。

### 5.1 路径及目标语义

| 任务 | mask 路径（DATA 下） | teacher 原始导出路径（DATA 下） | 当前训练角色 |
|---|---|---|---|
| 篮球 | `masks/basketball_target` | `teachers/basketball_target` | 篮球，不含篮筐 |
| 毛巾 | `masks/fold_towel_target` | `teachers/fold_towel_target` | 毛巾 |
| 笔 | `masks/penholder_target` | `teachers/penholder_target` | 笔/画笔 union，不含笔筒 |
| 礼物 | `masks/pack_gift_target` | `teachers/pack_gift_target` | 礼物 target；额外 container role 不加入当前 head |

例如篮球 teacher 完整路径为：

`/data/user/mask3dimagewam/data/astribot_four_tasks_full_v1/teachers/basketball_target`

每个 GeoEffect run 实际训练读取该 run 的 `assets/teacher_candidate_fk_v1/{manifest.json,values.npy,weights.npy,validity.npy}`。适配器为 `REPO/scripts/data/prepare_astribot_candidate_effect_cache.py`。原始 mask 生成沿用 SAM3 v7 cache-only 流程；三视角均导出，笔 mask 为288×512，其余上述 target 为144×256。

### 5.2 3D 的真实来源与有效比例

3D admission=`candidate_fk_uncalibrated_v1`，由真机内参、仿真相机安装先验、记录关节状态的 FK 构造。参考模型：

`/data/user/projects/astribot_simulation/astribot_descriptions/mjcf/astribot_s1_mjcf/astribot_s1_with_gripper_without_texture.xml`

参考系是 base-fixed FK；`calibration_verified=false`。原始导出的 `three_d_training_admission=HOLD` 没有被覆盖；后续训练接入明确将原始二维 values/weights/validity 的前9维与 `candidate_xyz_normalized/candidate_weights/candidate_validity` 拼成12D训练缓存。因此：**实际训练确实使用候选3D，但不代表标定验收通过。**

| 任务 | Train起点 | 2D任一维有效 | 候选3D有效 |
|---|---:|---:|---:|
| 篮球 | 182,952 | 167,307（91.45%） | 12,119（6.62%） |
| 毛巾 | 266,022 | 259,985（97.73%） | 59,699（22.44%） |
| 笔 | 301,732 | 295,189（97.83%） | 55,150（18.28%） |
| 礼物 | 335,836 | 220,085（65.53%） | 38,573（11.49%） |

以上直接来自四个实际缓存 manifest 的 `split_counts.train`，不是总体或验证集比例。四个 target source manifest 均记录 completed=true、输出有限、轨迹数齐全；**文件齐全与几何值有效是两个概念**。3D validity/confidence 不是位移准确性认证；毛巾形变、笔 union、多物体遮挡还会引入语义限制。

配置与初始化对齐的历史 CPU 审计：

`REPO/artifacts/reports/astribot_geoeffect_matched_20260911/cpu_audit/alignment_audit.json`

该审计检查公共配置、数据、构造顺序及 toy experts 下公共参数初始化一致；不把它表述为八个完整4B初始权重均做过全量hash认证。本次未读取大型checkpoint内容来重新计算hash。

## 6. 实际 run 与最终 checkpoint

以下链接为完整实际 run；每个最终权重均为该目录下 `checkpoints/weights/step_030000.pt`，配置为 `config.yaml`。

| 任务 | ImageWAM run | EffectWAM run |
|---|---|---|
| 篮球 | [basketball-imagewam-s30000-seed42-r2](/data/user/mask3dimagewam/runs/astribot-four-single-30k-20260910-r1/basketball-imagewam-s30000-seed42-r2) | [basketball-geoeffect-s30000-seed42-r2](/data/user/mask3dimagewam/runs/astribot-four-single-30k-20260910-r1/basketball-geoeffect-s30000-seed42-r2) |
| 毛巾 | [fold_towel-imagewam-s30000-seed42-r2](/data/user/mask3dimagewam/runs/astribot-four-single-30k-20260910-r1/fold_towel-imagewam-s30000-seed42-r2) | [fold_towel-geoeffect-s30000-seed42-r2](/data/user/mask3dimagewam/runs/astribot-four-single-30k-20260910-r1/fold_towel-geoeffect-s30000-seed42-r2) |
| 笔 | [penholder-imagewam-s30000-seed42-r2](/data/user/mask3dimagewam/runs/astribot-four-single-30k-20260910-r1/penholder-imagewam-s30000-seed42-r2) | [penholder-geoeffect-s30000-seed42-r2](/data/user/mask3dimagewam/runs/astribot-four-single-30k-20260910-r1/penholder-geoeffect-s30000-seed42-r2) |
| 礼物 | [pack_gift-imagewam-s30000-seed42-r2](/data/user/mask3dimagewam/runs/astribot-four-single-30k-20260910-r1/pack_gift-imagewam-s30000-seed42-r2) | [pack_gift-geoeffect-s30000-seed42-r2](/data/user/mask3dimagewam/runs/astribot-four-single-30k-20260910-r1/pack_gift-geoeffect-s30000-seed42-r2) |

例如完整篮球 EffectWAM 最终权重：

`/data/user/mask3dimagewam/runs/astribot-four-single-30k-20260910-r1/basketball-geoeffect-s30000-seed42-r2/checkpoints/weights/step_030000.pt`

本次检查八个 run 均只留25k和30k两份 weights；每份约9.04 GB十进制。`checkpoints/state/` 均已按原训练保留规则释放，完成标记为 `completed_run_resumable=false`。最终 weights 可部署/评估，**不含可精确恢复原优化器进度的完整state**。本次整理没有删除任何文件。

父目录名称中的 `...20260910-r1` 是工作区分组，不表示加载失败的篮球 r1 模型；实际八个完成 run 的末尾是 `r2`。不要与早期400条/1700预算、篮球pilot、10/30 epoch方案或其他模拟器实验混淆。

冻结训练源包：

`REPO/artifacts/launch_bundles/astribot_four_single_30k_20260910_r2_qwen_fix/source.tar`

实际执行入口为冻结 `code/scripts/flux2/train_astribot_four_30k.py`，其复用 `BasketballTrainer`；名字有 basketball 不表示其他任务用了篮球数据或prompt。


## 7. 真机部署链路与尚需现场确认的内容

三个协作目录：

| 路径 | 职责 |
|---|---|
| `/data/user/mask3dimagewam/astribot_eval` | 相机/state采集、任务配置、实时控制和SDK命令适配 |
| `/data/user/mask3dimagewam/vla_server` | 模型服务通信入口 |
| `/data/user/mask3dimagewam/sdk_audit_20260906_OEy4w5/astribot_sdk` | 已解压SDK审计材料；不是已安装验收好的机器人运行环境 |

主仓库模型入口：`scripts/deployment/astribot_imagewam_policy.py`、`scripts/deployment/astribot_imagewam_server.py`、`scripts/flux2/run_astribot_imagewam_server.sh`。服务侧适配入口：`vla_server/scripts/infer/serve_imagewam.py`。机器人侧：`astribot_eval/config/imagewam_{common,basketball,fold_towel,penholder,pack_gift}.py`、`script/imagewam_contract.py`、`script/imagewam_robot.py`、`run_imagewam.sh`。

ImageWAM / EffectWAM 部署使用同一action-only链路，仅换所选任务的run；不运行effect teacher/head、mask、未来图像生成或3D reconstruction。不能只换prompt而沿用另一个任务的权重和归一化统计。

模型侧Python3.11与机器人SDK/ROS1 Noetic侧Python3.8分环境运行。跨机器携带至少：run的`config.yaml`、`code/src`、最终权重、`assets/dataset_stats.json`、`assets/preparation_summary.json`、`assets/qwen512`以及代码所引用的模型资源/依赖。详细步骤见 [部署说明](astribot_imagewam_deployment_20260911.md)；该旧文档中的“尚未生成最终ckpt/尚未GPU加载”截至本文已更新为“8个最终ckpt存在且通过离线GPU加载”，但实体机器人验收仍未被离线测试替代。

现场仍需确认：

1. 原采集state究竟为measured还是desired_wbc，坐标系、单位、夹爪方向、相机RGB及三视角顺序。
2. 三相机与state的真实时间同步、相机/网络/模型/控制端总延迟，不能用离线0.25秒查询耗时替代整链路测量。
3. 本任务经过人工审阅的25D初始关节位姿、工作空间与实体机器人急停；不能自动把任意训练首帧当安全复位姿态。
4. 控制侧100Hz插值与训练30Hz动作的时间约定；当前低速联调配置与action-age门槛需实机验收。
5. 先不下发动作检查观测和输出，再由现场操作者监督小范围联调。代码有显式解锁与状态来源确认门槛；离线验证通过不等于可无人值守运行。

## 8. 本次核对范围与参考文档

本次只读核对八个run的配置、完成标记、权重文件存在性、train/val/stats一致性、四个teacher缓存manifest、最终64窗口评估JSON以及正在运行的开环进度；新增本文，未训练、未新建推理任务、未连接机器人、未修改或停止任何现有作业，未删除文件。

进一步追溯：

- [固定30k训练协议](astribot_four_single_30k_20260910.md)
- [EffectWAM对齐审计、loss与teacher接入](astribot_four_geoeffect_matched_20260911.md)
- [四任务全量mask/teacher准备](astribot_four_tasks_full_assets_20260909.md)
- [Qwen缓存r2修复](astribot_four_imagewam_qwen_cache_fix_20260910.md)
- [部署接口与安全门槛](astribot_imagewam_deployment_20260911.md)
- [全量逐帧开环评估](astribot_open_loop_accuracy_20260918.md)

旧文档描述的是各自撰写日期的进度；参数/产物冲突时，以实际run冻结配置、清单与结果为准，不将早期proposal、CPU smoke、GPU开环和实体闭环结果混为一谈。
