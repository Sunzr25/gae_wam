# 星尘四任务 × 两方法：固定 30,000 step 提交入口

2026-09-11 更新：四任务 target teacher 现已全部完成并通过全量 CPU 审计；下文收纳笔/礼物 teacher 待完成的描述是 9 月 10 日历史状态。GeoEffect 与实际 ImageWAM r2 配置、冻结训练代码对齐结果及新顺序 bash 见 [最新 2D+3D 提交说明](astribot_four_geoeffect_matched_20260911.md)。

2026-09-10。仅准备和 CPU 检查；本轮没有启动训练、模拟器评测或机器人控制，没有更改占卡队列，也没有修改原始 mask/teacher 导出文件。

启动修复更新：首个 basketball r1 因单进程 Qwen 预计算受 rank 环境影响、缓存缺失而在首个 batch 前退出。
现已修复为子进程独立 rank，并增加实际 train/validation 指令缓存检查。失败目录保留；重提四任务请使用下方 `ASTRIBOT_RUN_TAG=r2`。
训练配置与原包不变，详见 `astribot_four_imagewam_qwen_cache_fix_20260910.md`。

## 固定训练协议

每个任务独立训练 ImageWAM 和 GeoEffect 2D+3D，共八个模型。每条命令需要独立的单机 8 卡 allocation；16 卡可分成两组各 8 卡同时运行两条，不能把八条一起塞入同一组卡。

- 每个模型 **30,000 optimizer steps，不是 30 epochs**。训练器按 max_steps 停止，cosine scheduler horizon 同为 30,000。
- 每卡 batch 8 × 8 卡 × accumulation 1 = global batch 64；bf16、DeepSpeed ZeRO1；seed 42。
- action/proprio LR 5e-5，visual LR 1e-5，GeoEffect head LR 继承 5e-5；cosine、warmup 500、weight decay .01、gradient clip 1。
- 原生 image loss .5、action loss 1；Qwen512；S1 34D SO3 action，16-step horizon、30Hz，RGB T-layout 288×320。
- FLUX.2-klein-base-4B 相同基础权重；新建相同 seed 的 34D ActionDiT 和 proprio encoder；不从已训好的 ImageWAM policy 继续训练。
- mask_enabled=false，无 mask 输入和 mask 预测；保留现有 ColorJitter，无 crop/flip 等空间增强。
- 每 5,000 step 保存和固定窗口离线验证。滚动保留最近两份 weights（最后为 25k、30k），训练中只保留最新完整 optimizer/scheduler state；成功完成 30k 后释放**该新 run**的 state。完成后的 final weights 可以部署，但不能据此精确续训。历史 run 不受影响。
- 每任务 50 条整轨迹验证，其余全部 train；训练集单独拟合 q01/q99 normalization，两个方法同 split。

| 任务 / profile | 总轨迹 | Train / Val | Train frames | 30k 对应近似训练遍数 |
|---|---:|---:|---:|---:|
| 篮球入筐 / basketball | 898 | 848 / 50 | 182,952 | 10.49 |
| 叠毛巾 / fold_towel | 978 | 928 / 50 | 266,022 | 7.22 |
| 收纳笔 / penholder | 799 | 749 / 50 | 301,732 | 6.36 |
| 礼物装盒 / pack_gift | 1,060 | 1,010 / 50 | 335,836 | 5.72 |

没有 400 条 cap，全部 3,735 条中 3,535 train / 200 val。数据无逐条成功认证，不能称为“全部成功轨迹”。每条原始指令保留，收纳笔保留两种原始指令。冻结选择：`artifacts/astribot_four_task_imagewam_20260910_r1/selection.json`。

此方案不是“所有参数都与同事完全一致”：π0.5 参考实现的实际 global batch 为 256 等，详见 `astribot_four_single_imagewam_20260910.md`。本方案 batch64 和分组 LR 来自此前 ImageWAM 真机速度/显存方案，用户在讨论后选择了固定 30k 预算。

## 平台命令

四个 ImageWAM 也可合并为**一个单机 8 卡平台作业，顺序执行**：

```bash
ASTRIBOT_RUN_TAG=r2 bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_imagewam_sequential_30k_8gpu_20260910.sh
```

顺序为 basketball → fold_towel → penholder → pack_gift，每项仍是 30,000 step / global batch 64，先全部 CPU preflight 再依次训练，任一失败立即停止后续任务。末尾加 `preflight` 只检查，不训练。此入口不包含 GeoEffect。权限与官方 checkpoint 检查见 `astribot_four_imagewam_sequence_and_release_ckpt_20260910.md`。

以下每行是一个独立的 8 卡作业；工作目录不受限制。

```bash
# ImageWAM：四个任务均不依赖 teacher，可先提交
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_single_30k_8gpu_20260910.sh basketball imagewam train
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_single_30k_8gpu_20260910.sh fold_towel imagewam train
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_single_30k_8gpu_20260910.sh penholder imagewam train
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_single_30k_8gpu_20260910.sh pack_gift imagewam train

# GeoEffect 2D+3D：篮球和毛巾已完成 teacher CPU 接线检查；另两项待 teacher 完成
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_single_30k_8gpu_20260910.sh basketball geoeffect train
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_single_30k_8gpu_20260910.sh fold_towel geoeffect train
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_single_30k_8gpu_20260910.sh penholder geoeffect train
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_single_30k_8gpu_20260910.sh pack_gift geoeffect train
```

把最后的 `train` 改为 `preflight` 可在 CPU 先检查；未齐 teacher 明确退出，不会在 GPU 上等待，也不会自动降为 2D-only。不要使用旧的 `...imagewam_8gpu_20260910.sh TASK 30 train`：旧入口的 30 表示 epochs。

## GeoEffect teacher 的实际含义

本次明确使用 **candidate_fk_uncalibrated_v1**：真机内参 + 仿真相机安装位姿 + 逐帧实测关节 FK 得到的近似几何先验，不是经过真机外参验收的标定真值。没有在本轮做新自标定、mask 重算或 teacher 重算。

原始导出保持 `three_d_training_admission=HOLD` 不变。新 CPU adapter 在本 run 的 `assets/teacher_candidate_fk_v1/` 创建独立缓存，显式拼接原导出 `values/weights/validity[:, :9]` 与 `candidate_xyz_normalized/candidate_weights/candidate_validity`。因此确实会优化 3D，而不是误读原来全零的训练 3D 槽。原有 confidence / validity 原样保留，仅将无效维度的值和权重置零；不增加新的质量阈值，不丢弃训练窗口。缓存 admission manifest 明确记载未标定。

只使用各任务 target role；礼物装盒的 container role 不额外加入 effect 向量，保持 12D effect head。

损失沿现有 V1 主方法装配：global coefficient .02，100-step ramp，edit/action grounding 各 1，explicit agreement .5，shuffled-action 0，current_symmetric、current context detach、joint training、sigma [.05,.90] 内 uniform weighting。与旧 online teacher 共用后续 clean endpoint/action 重建、validity gating、confidence reduction、gradient routing 和 loss 装配。没有修改 action-only inference graph。

本轮全量读取已完成两个任务的 NPZ，核对 episode/root/frame/endpoint 身份、shape、有限性、confidence：

| Task | Train 2D 任一有效 / windows | Train 3D 有效 / windows | Val 3D 有效 / windows |
|---|---:|---:|---:|
| basketball | 167,307 / 182,952 | 12,119 / 182,952（6.62%） | 524 / 11,187 |
| fold_towel | 259,985 / 266,022 | 59,699 / 266,022（22.44%） | 3,537 / 14,394 |

收纳笔、礼物装盒未生成 complete.json，故尚未通过数据就绪检查。代码和命令已准备，但不能报告为这两个任务已能训练 2D+3D。

## 输出、权限、资源与 resume

- 新 run parent：`/data/user/mask3dimagewam/runs/astribot-four-single-30k-20260910-r1/`；仅此新目录设为 0777，供平台 UID 创建子目录。
- 每次输出 `${PROFILE}-${METHOD}-s30000-seed42-r1/`。包含独立 `code/`、`logs/`、`assets/`、`config.yaml`、`checkpoints/`、`eval/`。
- 冻结源包：`artifacts/launch_bundles/astribot_four_single_30k_20260910_r2_qwen_fix/source.tar`。从原 r1 包仅替换启动脚本，其余文件逐字节相同；原包保留。训练解压到本 run，不依赖此后工作区改动。
- 原数据和 teacher 只读；RGB 解码放本机 `/tmp/astribot-30k-...` 随机新目录，约需 50 / 72 / 82 / 91 GiB 每任务，不写共享 mask 缓存。可用 `ASTRIBOT_CACHE_BASE=/节点本地大盘` 改位置；两组并行需要两份本地容量。缓存不自动清理，便于排错。
- Qwen cache 和统计量写本 run 的 assets；扩展编译缓存写本地 task cache，不往只读 HOME 写。
- 两个作业若同节点需分配互不重叠的 `CUDA_VISIBLE_DEVICES`，并设置不同 `MASTER_PORT`（默认 29583）。同节点运行两份 GPU0–7 命令会冲突。
- shell syntax、`nobody`（UID65534）下篮球 ImageWAM 和毛巾 GeoEffect CPU preflight 均通过。没有代替用户实际分配 GPU；未做 4B GPU smoke，不能保证任意平台镜像/资源组合无 OOM。
- train 拒绝覆盖已有目录，不隐式 resume。失败后有完整 state 时，按原 task/method、原 run tag 续训：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_single_30k_8gpu_20260910.sh basketball imagewam resume \
  /data/user/mask3dimagewam/runs/astribot-four-single-30k-20260910-r1/basketball-imagewam-s30000-seed42-r1/checkpoints/state/step_005000
```

必须填写实际存在的最新 state。resume 用本 run 冻结代码，保持 30k scheduler horizon，并核对重新准备的数据/归一化与本 run 原始记录一致。没有完整 state 的准备阶段失败可用新的 `ASTRIBOT_RUN_TAG=r2` 重开，不覆盖失败输出。正常完成 30k 后 state 已释放，不支持继续扩预算。

## CPU 验证与时间边界

31 项回归测试通过：八个 resolved 配置对齐、实际 ImageWAM 构造器搭配 toy experts 的公共参数初始化逐项相等、34D action 与 edit 梯度均保留、teacher/context detach、缓存与原装配路径 loss/gradient 逐位一致、全/部分/无效 teacher、NaN/Inf 显式拒绝、真实缓存帧身份检查、dataset 原生样本/增强与尾部 padding 一致、验证 sample 保留 teacher、权重滚动保留范围。没有加载完整 4B 模型验证初始参数，公共权重公平性依据相同创建顺序/相同基础权重及上述 CPU 构造器测试。

```bash
cd /data/user/mask3dimagewam/maskimagewam
env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src \
  /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest -q \
  tests/test_astribot_four_30k.py tests/test_astribot_basketball.py \
  tests/test_astribot_four_task_imagewam.py tests/test_geometric_effect_imagewam_integration.py -p no:cacheprovider
```

已有篮球 ImageWAM 16,620-step 完成记录约 8h23m，wall 1.816s/step；30k 外推约 15.1h 净训练，预留保存/验证/准备后约 16–18h。GeoEffect 真机缓存路径未实测 GPU 时间，20–23h/任务只是预算估计。16 卡两组并行、teacher 及时完成时，五天内八模型有机会；不能保证，尤其不能以 8 卡单组资源作五天承诺。30k 不构成已拟合或闭环成功保证，离线验证固定 64 windows 不等于全部验证轨迹或真机成功率。
