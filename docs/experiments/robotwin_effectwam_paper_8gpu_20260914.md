# RoboTwin EffectWAM：8 卡论文主数据协议，2026-09-14

本轮仅准备代码、冻结源码、生成配置并执行 CPU 检查；不启动训练、Qwen 推理、teacher 生成或评测。

## 协议选择与来源

依据 [ImageWAM 正文 §4.1 与附录 §5.2](https://arxiv.org/html/2606.19531v1)、
[发布配置固定 revision](https://huggingface.co/yuyangalin/ImageWAM-FLUX.2-4B-RoboTwin/blob/ca99fe8a80bb4d7252b733996772347ba361d4f1/config.yaml)。
本地发布配置快照是 `configs/standalone/robotwin_fastwam_20260907/published_imagewam.yaml`，此前 9 月 9 日已逐字节核对远端。

正文是 **50 个任务混合训练，2,500 clean + 25,000 random，30k optimizer steps**。
附录与发布 YAML 是 **5 epochs**，两者不保证等价；本入口固定采用正文 30k，不能称为逐项完全复现发布 YAML。
采用已有发布配置中的 micro-batch 12 / accumulation 4；附录表格另写 accumulation 3，但两者的有效每卡 batch 都为 48。
当前正在评测的 clean-only checkpoint 不属于这次 full clean+random 协议，也不会被本入口续训或覆盖。

| 项目 | 本入口 |
|---|---|
| 资源 | 单机 8 张 80GB 级 GPU；论文使用 H20 |
| 全局 batch | 8 × 12 × 4 = 384 |
| 训练 seed / 初始化 | 42；FLUX.2-klein-base-4B + RoboTwin ActionDiT initialization，resume=null |
| 总预算 | 固定 30,000 optimizer steps；配置保留 num_epochs=5，但 trainer 的 max_steps 优先 |
| 优化器 | 当前 trainer 的 AdamW，betas=(0.9,0.95)，weight_decay=0.01 |
| LR / scheduler | 1e-4，cosine，warmup 1,500，min LR=1e-6，clip=1 |
| 精度 / 分片 | bf16，DeepSpeed ZeRO-1，无 optimizer/parameter offload |
| 语言 | Qwen3-4B，context=128，预计算缓存；不是 LIBERO 的 512 |
| 视觉 / 动作 | 3 相机 T-layout 288×256，t/t+16 两端点，16-action chunk，14D state/action |
| 原生损失 | image=0.5，action=1.0 |
| 数据源 | yuanty/robotwin2.0-fastwam，revision aac262c35d02cc71b2f6ef670bd65fd9f2bb2547 |
| 数据划分 | 全 27,500 条参与固定 episode 划分，1% validation（275），27,225 train；不挑 clean 子集 |
| 数据预处理 | 发布全量 dataset_stats.json；训练 non-idle 过滤，validation 不过滤；保留 padding 行为 |
| checkpoint | 按用户之前要求每 5,000 步存 weights，最终固定 step030000；只保留最新 optimizer state |
| 离线 validation | 保留发布配置 eval_every=500，不启动 simulator rollout |

EffectWAM 使用既有完整 V1 2D+3D：global loss_weight=0.02，edit/action grounding 权重各 1，agreement=0.5，shuffled-action=0。
保留 detach_context、noise weighting、teacher validity/confidence 和 100-step effect ramp。
mask_enabled=false：mask 不输入模型、不预测 mask，只为训练 teacher 服务。推理仍为 action-only。
无效 teacher 只屏蔽对应 effect supervision，不删除 RGB/action 训练窗口。

训练期 non-idle 会将原始帧串成保留帧时间线：未来端点不一定是原始 frame+16。
复用已测试的 `FastwamGeoEffectProcessor`，teacher 取与 RGB/action loader 相同的保留帧端点；
必须是发布数据 original_release_frame 索引。旧 unified-v3 的 clean teacher 不能直接移植或仅改 manifest 冒充。

## 明示的本地差异

- 正文 30k 优先于发布 YAML 的 5 epochs。
- 按用户要求 checkpoint 间隔 5,000，而发布 YAML 是 2,500；保留最新 state，节省磁盘。
- DataLoader 4 workers/rank，发布为 24；影响 I/O 与具体随机采样实现，不声称逐位复现原训练。
- 数据/cache 预先准备，不在训练入口自动重建；本地路径、类名和 TensorBoard 日志替换发布环境设置。
- RGB augmentation 参数保留，teacher 同步应用对应几何变换；已有 CPU 测试检查 RGB 数值及 RNG 消耗一致。
- 新增的是 EffectWAM V1 的训练期 effect head/loss/teacher adapter，配对参考 ImageWAM 不启动。

完整差异在 `artifacts/reports/robotwin_effectwam_paper_8gpu_20260914/prepared/`：
`paired_config_diff.json`、`published_to_effectwam_diff.json`、`protocol.json`。

## 当前输入阻塞（不是已可开始训练）

截至本轮检查，下载 receipt 记录 8/8 个压缩分片已于 9 月 8 日校验完成。
但指定 release 目录未发现解压后的 `robotwin2.0/meta/{info.json,episodes.jsonl,tasks.jsonl}`；
未发现 full release 的 nonidle_ranges、Qwen128 cache、all_teacher_v1 masks/geometry。
发布 dataset_stats 和基础初始化文件已存在。
因此当前 preflight 应返回 **exit 3 / INPUTS_BLOCKED**，不是权限错误，也不会触及 GPU。

后续需要先补齐：

1. 将已下载分片解压到独立 release 目录并核验 v2.1 / 27,500 episodes / 6,075,103 frames；检查磁盘余量，不覆盖旧数据。
2. 使用既有 `scripts/data/compute_robotwin_nonidle_ranges.py` 生成该 release 的 non-idle 索引，不复用旧 v3 索引。
3. 为实际全部指令准备 Qwen128 cache。此步骤需要另行安排 GPU，不在当前提交入口隐式执行。
4. 准备同一 release 原始帧坐标下的全量 masks/geometry，复用官方 mask 信息须先建立真实 episode/frame 对应；当前 clean-only teacher 不等价。
5. 对真实数据张量、增强后 teacher 端点及 finite-loss 做样本验收，再安排短 GPU 测速/OOM 检查。

当前 CPU preflight 检查路径、版本、manifest、episode 边界、缓存覆盖；不冒充真实数据张量/4B smoke 已通过。
历史八卡 A800 synthetic probe 的约 60GB allocated 仅作资源参考，不是 full release I/O 时间保证。

## 提交方式与权限

先检查（本轮实际执行此命令，不申请 GPU）：

```bash
cd /data/user/mask3dimagewam/maskimagewam
bash scripts/flux2/run_robotwin_effectwam_paper_8gpu.sh preflight
```

输入补齐并验收后，平台分配单机八卡时提交：

```bash
cd /data/user/mask3dimagewam/maskimagewam
bash scripts/flux2/run_robotwin_effectwam_paper_8gpu.sh run
```

默认输出：`/data/user/mask3dimagewam/runs/robotwin-effectwam-paper30k-8gpu-20260914/r1`。
入口默认仅 preflight；`run` 才可能训练，且先通过 CPU 输入检查。
默认 run 父目录是本轮新建、供平台 UID 写入的独立目录；不修改历史 run 权限。
临时检查写 `/tmp` 的当前 UID 目录。入口 bash 为 755，源码/配置可读。
自定义 RUN_DIR 时须提供已存在且有写权限的父目录。
不自动恢复：已有 RUN_DIR 直接拒绝。中断后需要显式审核该 run 最新完整 state 的训练配置、step、scheduler，再准备同协议 resume，不从 weights-only 或其他模型续训。
不会连带启动 ImageWAM、clean/random 评测或第二个 training seed。

## CPU 复现

```bash
cd /data/user/mask3dimagewam/maskimagewam
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/src" \
  /data/user/mask3dimagewam/.target3d_venv/bin/python \
  scripts/analysis/prepare_robotwin_effectwam_paper_20260914.py \
  --output /tmp/robotwin-effectwam-paper-new-report
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/src" \
  /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_robotwin_effectwam_paper_20260914.py tests/test_robotwin_fastwam_20260907.py \
  tests/test_geometry_aligned_augmentation.py tests/test_geometric_effect_alignment.py \
  tests/test_geometric_effect_imagewam_integration.py
```

报告输出目录必须不存在；禁止覆盖。

本轮实际结果：**51 passed in 24.75s**；`bash -n` 与冻结训练入口 `--cfg job` 均通过。
UID/GID 65534 实测 preflight 正常执行，因上述 7 项缺失输入按设计返回 exit 3，没有权限错误；
入口可读/可执行，新建独立 run 父目录可写。详细记录见报告目录 `validation_report.json`。
未进行真实数据张量读取、完整 4B GPU smoke 或任何训练/评测，因此不声明全量输入或 OOM 验收完成。
