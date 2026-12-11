# RoboTwin 2.0：ImageWAM 发布设置与 GeoEffect 16 卡准备

日期：2026-09-07。范围：FLUX.2 klein-base-4B；只准备代码、配置和 CPU 测试。
状态：PREPARED_NOT_LAUNCH_CERTIFIED。没有提交/启动训练、Qwen GPU 预计算、mask、模拟器评测；没有修改其他任务。

## 1. 证据优先级与不能混同的协议

1. [ImageWAM 发布 checkpoint 配置](https://huggingface.co/yuyangalin/ImageWAM-FLUX.2-4B-RoboTwin/blob/ca99fe8a80bb4d7252b733996772347ba361d4f1/config.yaml)：对应保存的 run `robotwin_flux2_klein_4b_base_fastwam/2026-05-30_20-37-40`。
   本轮读取远端固定 revision，与本地下载的 config.yaml 逐字节一致；独立快照见 `configs/standalone/robotwin_fastwam_20260907/published_imagewam.yaml`。
2. [论文正文及附录](https://arxiv.org/html/2606.19531v1)：正文写多任务混合 clean 2,500 + randomized 25,000、30k steps；附录 §5.2 写 RoboTwin 5 epochs。
3. [官方启动脚本](https://github.com/yuyangalin/ImageWAM/blob/5d4a341ed20a95cdb08f0293f3d44778b9a9e05a/scripts/flux2/run_train_flux2_klein_imagewam.sh)：默认完整数据，Qwen128；clean 开关为另一数据协议。

不能说“30k = 5 epochs”。本次采用**发布 resolved config + 附录的 5 epochs**作为可执行参考；待 non-idle 后实际窗口数可读再算 optimizer steps。历史 run 的最终 step、当年的具体 nonidle JSON 和代码快照仍未由发布 config 单独证明。

本次保留两套独立准备配置，不代表要启动两套实验：

- `all`：完整 FastWAM 发布包，匹配主模型的数据选择，使用发布的 dataset_stats.json。
- `clean`：沿用用户此前的 C2R 计划，50 任务只取 clean；**不是论文主表的完整数据复现**。归一化必须只由 clean 训练分区计算，不使用含 random 数据的发布统计，也不沿用旧 unified-v3 的统计。

用户尚未重新选择时，命令打印器默认 `clean`；本轮不会据此开始训练。

## 2. 已锁定的训练设置

| 项目 | 发布 ImageWAM | 本次 16 卡匹配准备 |
|---|---|---|
| 模型 | FLUX.2 klein-base-4B + ActionDiT | 相同公共模型；GeoEffect 增加训练期辅助头 |
| 初始化 | FLUX 基础权重 + `action_dit_flux2_4b_robotwin_init.pt`，resume=null | 相同基础文件、training seed 42；不从已训 ImageWAM 或 InternData policy 续训 |
| 数据 | `yuanty/robotwin2.0-fastwam`，LeRobot v2.1 | 独立目录；revision `aac262c35d02cc71b2f6ef670bd65fd9f2bb2547` |
| 全量规模 | 27,500 episodes，6,075,103 frames | 下载完成后核对解压元数据；不从旧 v3 数量推断内容一致 |
| 图像/动作 | 三相机 compact T-layout，288×256；当前/未来两帧；16 步、14 维动作及 proprio | 相同 |
| 文本 | Qwen3-4B，context=128，离线缓存，load_text_encoder=false | **128，不复用 LIBERO/旧 RoboTwin 的 512 缓存** |
| 图像/action loss | 0.5 / 1.0 | 相同 |
| GPU/batch | 8 H20；发布 config 为 micro 12 × accumulation 4 → global 384 | **每个方法独占 16 卡，micro 12 × accumulation 2 → global 384** |
| 优化器 | AdamW，betas=(0.9,0.95)，LR=1e-4，WD=.01，clip=1 | 相同；GeoEffect 头 LR=1e-4 |
| 调度 | cosine，5% warmup，最低 LR=1e-6 | 相同；max_steps=null，warmup_steps=null，由实际窗口数计算 |
| 训练预算 | num_epochs=5 | 相同，不沿用 7,100 或硬写 30,000 |
| 精度/分布式 | bf16，ZeRO-1 | 相同；16 卡通信/显存尚未 smoke |
| 验证分区 | 1% episode holdout，seed 42（当前官方 loader 默认） | 相同；不是 simulator 测评，且不保证每任务均有 held-out episode |
| non-idle | 保存 config：train 过滤、val 不过滤 | 保持保存 config；当前官方启动器将 val 也过滤，与保存 config 有差异，未混用 |
| 增强 | p=.5；color/noise；crop .95–1；rotate ±5° | 保留；同步变换 mask/K，两臂 RGB 与 RNG 回归一致 |
| 保存/离线验证 | save_every=2500，eval_every=500，离线 denoise=10 | 保留；以事先确定的最终训练步 checkpoint 为主要比较，不按模拟器结果挑 checkpoint |

附录表 10 的“每卡有效 batch 48、三步累积”与发布 config 的 `12×4` 分解不一致，但 global batch 都可为 384。这里明确采用保存配置分解，再将总卡数从 8 改为 16；不声称逐更新随机轨迹与八卡完全一致。

资源/工程差异显式记录：每 rank workers 从 24 降为 4；关闭启动期共享 Arrow/meta/norm 缓存构建，使用私有可写 HF_DATASETS_CACHE；W&B 关闭、TensorBoard 开启。训练样本、优化目标不因这些资源开关被刻意改变。两臂共同设置完全一致。

## 3. GeoEffect 保持什么、实际新增什么

完整现有 V1 2D+3D 主方法，快照 `configs/standalone/robotwin_fastwam_20260907/geoeffect_v1.yaml`：

- loss_weight=.02；edit_ground=1、action_ground=1、explicit agreement=.5。
- shuffled_action_weight=0（保留既有设置，不是本轮临时关闭）。
- current_symmetric；conditional_difference_rms_v1；hidden_dim=256。
- teacher_3d=v1、enable_3d=true、max_views=3、min_views=2；xyz_scale=[.2,.2,.2]。
- detach_context=true；global weighted mean；联合训练；从 step0 开始、100-step ramp；sigma .05–.90、uniform_in_band。
- mask_enabled=false：mask 只供训练 teacher，不进策略输入，不预测 mask；推理仍为 action-only deployment。
- teacher 维度无效由现有 validity/confidence 屏蔽辅助监督，不因 teacher 无效删除 RGB/action 训练窗口。

公共初始化的路径/seed/流程已经配齐；历史 Qwen512 初始化 hash 证书不冒充本次 Qwen128 的实际 hash 验证。本轮没有构建完整 4B 模型；真实公共参数初始化校验和 GPU smoke 留在启动验收阶段。

### non-idle 帧索引适配

原 loader 在保留时间线上取 future +16；旧 packed mask 和几何读取器在原始帧号上直接 +16。若中间剔除了 idle 区间，两者会错位。

新独立 `FastwamGeoEffectProcessor` 只用于这套配置：按官方 non-idle 映射定位真实原始 future frame，然后借用原读取器读取对应 mask/K/T；在 episode 尾部同样 clamp。验证集 non-idle=null 时保持原始 +16。没有改动共享 loader、原 processor、mask 生成器或历史配置。

新 teacher 的两个 manifest 均必须携带 `source_dataset`：

```json
{"repo_id":"yuanty/robotwin2.0-fastwam","revision":"aac262c35d02cc71b2f6ef670bd65fd9f2bb2547","index_space":"original_release_frame"}
```

该字段必须由真实生成/映射审计写入，**不能给旧 v3 teacher 补几个字段就当作已匹配**。还需核对 episode/frame/RGB 对应和覆盖率，保留原始完整 episode bounds。

## 4. 已做测试与仍未完成的验收

CPU 回归覆盖：两臂有效配置差异白名单；micro/global batch；禁止旧 7,100/续训配置；clean 与 all 分区/统计路径；真实 LeRobot 查询函数与 teacher 的 non-idle endpoint 一致；原始 episode 尾部 padding；mask/K/T 同帧且不改写底层 store；旧 v3 provenance 拒绝；crop+rotation 两路径 RGB 和 RNG 完全相同；既有 3D teacher finite loss 和双支梯度回归。

最终结果：**43 passed in 20.53s**，全部 CUDA_VISIBLE_DEVICES=''。测试文件为 `test_robotwin_fastwam_20260907.py`、`test_geometry_aligned_augmentation.py`、`test_geometric_effect_alignment.py`、`test_geometric_effect_imagewam_integration.py`；命令打印器及打印出的命令均通过 bash -n。此结果不是全模型训练/真实数据/模拟器结果。

尚未完成，不能称可直接正式提交：

1. 79.1 GB 发布包下载、校验、解压及元数据核对。
2. 官方 non-idle JSON。本轮确认当前本地 `compute_robotwin_nonidle_ranges.py` 与上述固定官方代码 commit 逐字节相同；未运行全量数据预处理。
3. Qwen128 完整缓存；clean 方案需 clean-train-only 非空统计。
4. 新发布数据坐标下的全选定任务 mask/3D sidecars；必须重新证明帧映射和覆盖/质量，不复用旧 v3 index。
5. 真实样本端到端校验、最终窗口计数、初始化检查、16 卡吞吐/显存/通信 smoke。

准备脚本中的 readiness 是当前事实清单，不是完整 launch certificate；`--require-arm` 在缺上述条件时退出失败。本轮只交付训练准备，不生成假的 PASS 文件。

## 5. 文件和命令

最终独立配置及 diff：`artifacts/reports/robotwin_fastwam_16gpu_20260907/final/{clean,all}/`。
其中包含 imagewam.yaml、geoeffect.yaml、paired_config_diff.json、published_to_local_diff.json、source_manifest.json、readiness.json。

重新生成到**新的**报告目录（CPU，不训练）：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src \
  /data/user/mask3dimagewam/.target3d_venv/bin/python \
  scripts/analysis/prepare_robotwin_fastwam_16gpu_20260907.py \
  --split clean --output /absolute/path/to/new-report
```

仅打印未来正式命令（不会执行）：

```bash
bash scripts/flux2/print_robotwin_fastwam_16gpu_20260907.sh imagewam clean
bash scripts/flux2/print_robotwin_fastwam_16gpu_20260907.sh geoeffect clean
# 若选择完整发布数据协议，将 clean 改为 all；不是额外实验指令。
```

两机各8卡时，每台运行一份同方法命令，NODE_RANK=0/1、同一 MASTER_ADDR/RUN_DIR；不能每台各训一个方法，也不能 8+8 分给两臂。RUN_DIR 必须是新的、提交用户可写的共享路径。代码在正式提交时冻结成私有快照；不要让未来训练直接跟随其他 agent 的工作区变更。

未来离线缓存命令可直接对准备好的 imagewam.yaml 调用现有 `scripts/flux2/precompute_flux2_qwen3_embeds.py --config-path ... --config-name imagewam`；它会使用其中的 Qwen128。缓存预计算也是 GPU 工作，本轮未执行。

resume=null 表示从共同基础完整训练；中断恢复必须明确指定该 run 自己的完整 optimizer/scheduler/RNG state，不能拿任意 policy weights 冒充 resume。不会自动串联第二方法、评测或其他 seed。
