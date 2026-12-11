# 星尘四任务 2D+3D：与实际 ImageWAM 30k 训练对齐

2026-09-11。本轮仅新增顺序提交入口、可复现 CPU 审计及测试；没有启动训练、评测、机器人控制或修改占卡队列，没有修改正在运行的 ImageWAM。

## 对齐结论与依据

公共有效配置差异为零；只启用既有 GeoEffect V1 2D+3D 辅助监督及其数据读取。

实际 ImageWAM 基准 run：
`/data/user/mask3dimagewam/runs/astribot-four-single-30k-20260910-r1/basketball-imagewam-s30000-seed42-r2/`。
审计其真实 `config.yaml`、`assets/train.json`、`assets/validation.json` 与 `code/`，不是参考上一次 400 条混合数据训练。

- 篮球实际 resolved config 与本次解析出的 ImageWAM 配置逐项一致，实际写入的 train/val episode 顺序、身份、帧数和指令与冻结 selection 一致。
- 当前执行源包、实际篮球 run 的冻结代码、对应工作区文件，共 **859 个文件逐字节一致**。无需修改模型或训练器，也无需重打训练源包。
- 其他三个任务以同一个已提交 ImageWAM 顺序作业中的冻结 task config 和 selection 为参照；不声称它们已有完成的训练结果。
- 四任务各自的 ImageWAM/GeoEffect resolved config 均已保存。排除实验名、独立输出路径、teacher 数据适配器和 `model.geometric_effect` 后，差异为空。

完整证据：`artifacts/reports/astribot_geoeffect_matched_20260911/cpu_audit/alignment_audit.json`。

## 完全保持的公共训练协议

| 项目 | ImageWAM 与 2D+3D 共同设置 |
|---|---|
| 训练组织 | 四任务各自从基础初始化独立训练；不混合、不串接任务权重 |
| 预算 | 每任务 30,000 optimizer steps；不是 30 epochs |
| 资源 / batch | 单机 8 GPU；每卡 8；accumulation 1；global batch 64 |
| 精度 / 优化器 | bf16、DeepSpeed ZeRO1、AdamW，betas=(0.9,0.95) |
| LR | action / proprio 5e-5；video 1e-5；base 5e-5 |
| 调度 | cosine，warmup 500；weight decay .01；gradient clip 1 |
| 初始化 | 相同 FLUX.2-klein-base-4B / VAE；seed42 新建 34D ActionDiT 和 proprio encoder |
| 续训 | `resume=null`，不加载已训 ImageWAM、LIBERO policy 或官方机器人 policy checkpoint |
| 原生监督 | image loss .5、action loss 1，均完整保留 |
| 输入 | 当前三视角 RGB T-layout 288×320；Qwen512；34D state/action |
| 动作协议 | 原 SO3 行向量编码、相同相对动作与 q01/q99；horizon16，30Hz |
| 数据 / 增强 | 相同 selection、样本顺序及采样器；原指令；训练集 ColorJitter(.15,.15,.15,.02)，无空间 crop/flip |
| 归一化 | 同一程序，仅用相同 train split 计算统计量；各 run 独立保存 |
| mask | `mask_enabled=false`；无 mask 输入/预测，仅 teacher 用 mask |
| 保存 / 离线验证 | 每 5,000 step；相同固定 64 个 held-out windows，action-only 推理 |
| 保留策略 | 最近两份 weights；训练中保留最新完整 state；成功完成 30k 后释放该 run 的 state |

GeoEffect 新增 effect head 的 LR 继承 base 5e-5。保存频率为 5k，但**不永久保留所有 5k checkpoint**；正常完成后保留 25k、30k weights，与 ImageWAM 一样。
离线 `val_loss` 对 GeoEffect 包含额外监督，不应直接将两方法总 val loss 当作同一指标；action MSE/位置/姿态等采用相同验证输入与推理规则。离线验证不等于真机闭环成功率。

## 全量数据与 teacher

全部 3,735 条，其中 3,535 train / 200 validation；每任务固定 50 条整轨迹验证，不重新划分，不因 teacher 无效删样本。

| 任务 | Train / Val 轨迹 | Train frames | Train 2D 任一有效 | Train 3D 有效 |
|---|---:|---:|---:|---:|
| 篮球入筐 | 848 / 50 | 182,952 | 167,307（91.45%） | 12,119（6.62%） |
| 叠毛巾 | 928 / 50 | 266,022 | 259,985（97.73%） | 59,699（22.44%） |
| 收纳笔 | 749 / 50 | 301,732 | 295,189（97.83%） | 55,150（18.28%） |
| 礼物装盒 | 1,010 / 50 | 335,836 | 220,085（65.53%） | 38,573（11.49%） |

在 UID65534 下全量读取四任务所有 teacher NPZ，通过源 episode/root/frame/endpoint/指令身份、有限性、confidence、validity 检查。没有重生成 mask 或 teacher。

3D 接入保持已有 `candidate_fk_uncalibrated_v1`：真机内参 + 仿真相机安装先验 + 实测关节 FK。它是**未标定近似几何先验，不是已验收的真机标定真值**。
原导出 `three_d_training_admission=HOLD` 保留不动；启动时 CPU adapter 向本 run 的新缓存拼入实际 `candidate_xyz_normalized/candidate_weights/candidate_validity`，不会误读原导出中全零的训练 3D 槽，也不会自动降为 2D-only。

每任务只使用 target role，包括礼物装盒；已完成的额外 container role 不加入当前 effect head，以保持原方法结构。effect=三视角 9D 二维变化 + 3D 位移，共 12D。

新增监督沿既有 V1 配置，不是 Grounding-only：

```text
L = .5 * L_image + 1 * L_action
  + .02 * ramp_100(step) * (L_edit_ground + L_action_ground + .5 * L_agreement)
```

上式中的辅助项沿实际 sigma [.05,.90] gating、validity/confidence/global weighted mean 计算；不是忽略权重的裸均值。
保留 current_symmetric agreement、context detach、teacher detach、joint training；shuffled-action 权重仍为 0。
teacher 无效只屏蔽对应辅助维度，所有 image/action 原生训练窗口继续保留。action-only 部署不调用几何 teacher/head。

## 提交命令

一个单机 8 卡平台作业，依次训练：篮球 → 叠毛巾 → 收纳笔 → 礼物装盒。
每项独立初始化，每项 30k；先四项 CPU preflight，任一失败不继续后续训练。

```bash
ASTRIBOT_RUN_TAG=r2 bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_geoeffect_sequential_30k_8gpu_20260911.sh
```

只检查、不训练：

```bash
ASTRIBOT_RUN_TAG=r2 bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_geoeffect_sequential_30k_8gpu_20260911.sh preflight
```

单独提交某个任务或接续尚未启动的后续任务，仍使用同一底层入口：

```bash
ASTRIBOT_RUN_TAG=r2 bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_single_30k_8gpu_20260910.sh basketball geoeffect train
ASTRIBOT_RUN_TAG=r2 bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_single_30k_8gpu_20260910.sh fold_towel geoeffect train
ASTRIBOT_RUN_TAG=r2 bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_single_30k_8gpu_20260910.sh penholder geoeffect train
ASTRIBOT_RUN_TAG=r2 bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_single_30k_8gpu_20260910.sh pack_gift geoeffect train
```

每行需自己的 8 卡 allocation，不要与同节点 ImageWAM 使用同一组 GPU；若同节点各有独立八卡，还应设置不同 MASTER_PORT。

输出：`/data/user/mask3dimagewam/runs/astribot-four-single-30k-20260910-r1/<profile>-geoeffect-s30000-seed42-r2/`。
其中父目录名字的 r1 是已有工作区分组名，不表示复用失败 ImageWAM r1 checkpoint。

冻结训练源包继续使用 `artifacts/launch_bundles/astribot_four_single_30k_20260910_r2_qwen_fix/source.tar`，已包含单进程 Qwen rank 修复及实际 train/val prompts 校验。
所有 weights/state/logs/Qwen/teacher adapter 输出写本 run；RGB 解码放独立本机缓存，最大任务约需 91 GiB，建议本地至少 100 GiB 可用。四任务顺序产生的缓存不自动删除，需要预留累计约 295 GiB（建议至少 320 GiB）。可用 `ASTRIBOT_CACHE_BASE` 指向足够大的节点本地盘。

`train` 拒绝覆盖，序列不会跳过旧 run 或自动续训。中断后仅使用该方法/任务/r2 run 最新真实存在的完整 `checkpoints/state/step_*`，将单任务入口的 `train` 改为 `resume <完整state目录>`；不要换为 ImageWAM state。完成 30k 后 state 被释放，不支持精确继续扩步数。

## 测试与限制

- **54 项 CPU 测试通过**：公共配置、真实构造器配 toy experts 的公共参数初始化逐项相等、34D image/action 辅助梯度、teacher/context detach、online/cached 相同 targets 的 loss/gradient 相等、无效 teacher 保留原生监督、NaN/Inf 拒绝、dataset 原生样本和增强/尾部 padding 不变、checkpoint 保留范围、Qwen rank/cache、顺序执行及失败停止。
- 模型构造前使用相同 seed42；公共网络先构造、effect head 后构造；trainer 随后重置相同 rank 的数据 RNG，避免额外 head 初始化改变后续采样起点。未加载两个完整 4B 模型做参数比较，初始化结论依据源代码与 CPU 构造器回归。
- 非 root UID65534、继承 WORLD_SIZE=8 下，新四任务序列 CPU preflight 全部通过；完整 teacher 审计也在 UID65534 下通过。
- bash 入口 0755，可直接通过 `bash` 提交；没有更改历史 run 或共享源数据权限。
- 本轮未做 4B GPU smoke/正式训练，不能据 CPU 测试保证任意平台硬件无 OOM；没有更改 batch/LR 来规避尚未发生的问题。

回归结果：`artifacts/reports/astribot_geoeffect_matched_20260911/cpu_tests.xml`。
权限输出：同目录 `nonroot_preflight.log`、`nonroot_dependencies.log`。

复现完整 CPU 审计（输出必须是不存在的新目录）：

```bash
cd /data/user/mask3dimagewam/maskimagewam
env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src \
  /data/user/mask3dimagewam/.target3d_venv/bin/python \
  scripts/analysis/audit_astribot_geoeffect_matched_20260911.py \
  --output /tmp/astribot-geoeffect-matched-audit-20260911-rerun
```
