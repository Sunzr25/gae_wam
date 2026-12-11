# LIBERO training seed43：两个独立训练 + 三 eval seed 入口

## 提交命令

每条申请独立的 8 GPU allocation。无参数时执行训练，训练成功后自动评测，不提交或借用其他队列。

ImageWAM：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_libero_imagewam_trainseed43_eval3_8gpu_20260912.sh
```

2D+3D / GeoEffect V1：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_libero_2d3d_trainseed43_eval3_8gpu_20260912.sh
```

在任一命令末尾加 `preflight`，只做 CPU 预检查，不训练、不加载 GPU 模型、不调用模拟器。

## 固定训练协议与来源

实际母 run：

- ImageWAM：`libero-imagewam-paper-repro-e10-seed42-r1`。
- 2D+3D：`libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1`。

配置直接读取上述已完成 run 的 `config.yaml`，不是根据实验名重新猜 YAML。每条 parent/child 有效配置 diff 严格只有 `seed: 42 -> 43`、`output_dir`、`wandb.name`。副本和完整 diff 保存在冻结包的 `parents/`、`plans.json`。

| 设置 | 两条实验共同条件 |
|---|---|
| training seed | 43 |
| 数据 | Fast-WAM MuJoCo3.3.2 预处理 LIBERO，40 tasks、1712 demonstrations、277713 frames；4 roots 不变 |
| 初始化 | 同一原始 FLUX.2-klein-base-4B + LIBERO ActionDiT init；分别完整训练，resume=null |
| 预算 | 10 epochs / 34720 optimizer steps；不是 30000 steps |
| Batch | 10/GPU × 8 GPU，accumulation=1，global batch=80 |
| 优化器 | AdamW、ZeRO-1；LR=1e-4、cosine、原 warmup 规则、weight decay=.01 |
| 精度 | bf16 |
| Qwen | model/data qwen_context_len=512，同一 len512 cache |
| 原生 loss | lambda_video=.5，lambda_action=1 |
| mask 输入/预测 | 关闭 |
| 训练期诊断 | eval_every=100、eval_num_samples=8，不是机器人 rollout |
| 保存时点 | 原 save_every=1000 保留，不改优化步数/验证时点 |

2D+3D 保留原 reconstructed V1 teacher、pseudo geometry、原 mask sidecar、confidence/validity、noise weighting、detach、双侧 grounding。loss_weight=.02，edit/action weights=1/1、agreement=.5、ranking=0、原 100-step ramp。**没有接入 GT displacement、Grounding-only、FullAlign、V2/V3 或训练好的 ImageWAM policy。**

两方法之间原有差异仍保留：ImageWAM 无 geometric teacher；GeoEffect 有 teacher/effect heads 和 geometry_consistent_spatial=true。没有为新 seed 修改增强或监督权重。

旧数据配置中的通用 `context_len=128` 原样保留；实际 FLUX2/Qwen 路径消费的是 `qwen_context_len=512`，没有改成旧 Qwen128 实验。

## 冻结代码、初始化与限制

使用冻结包：

`artifacts/launch_bundles/libero_trainseed43_eval3_20260912_r2/`

两个训练使用相同的当前代码快照。training_source.tar、evaluation_source.tar、plans.json 的 SHA256 均由入口消费校验。评测复用已用于 Grounding-only/后续 LIBERO 评测的冻结 evaluator；不依赖工作区后续变更。

实际 ImageWAM 构造函数在小型 CPU 替身主干上验证：相同 seed43 的 ImageWAM/GeoEffect 公共参数逐项完全相等，GeoEffect 模块仍存在。正式路径保留 runtime 在模型构造前设置 cfg.seed 的流程，以及同一基础初始化文件；没有额外 shared-prefix/adaptation 阶段。未加载完整 4B 模型测初始 hash，也未声称复原了历史 seed42 的初始随机参数。

**历史 provenance 限制仍在：**早期母 run 的 dirty 工作区完整源码没有保存；当前包是可追踪的当前实现，不是找回了当时所有源码。因此不能声称新旧训练的源码逐字节相同。

## 磁盘与权限

入口为 755；用非 root UID65534 执行两条 CPU preflight 均通过。专用新输出父目录为 1777，各 run 在真正启动时由提交账号创建，代码/日志/结果归该账号。没有改旧 run 的所有权或权限。

唯一新增的训练代码管理逻辑是本新 run 的权重保留：仍每 1000 步写 checkpoint，但仅长期保留每 5000 步、最终34720和最新权重；仍只保留最新 optimizer state。实现 patch 位于 `training_code_retention.diff`，作用域只在新 run 自己的 weights_dir，不清理其他任务。此逻辑不修改 loss、初始化、学习率或保存时点。

启动每条新训练要求至少 220 GiB 可用空间；并行两条至少应按约 440 GiB 的训练预留考虑，评测视频和其他正在运行任务还会继续占用空间。检查时约剩477 GiB，不能保证其他任务写入后的余量；不自动删除旧数据。

## 评测协议与顺序

所有评测固定使用各自**新 training seed43 run 的最终 step_034720.pt**，先检查训练成功退出、final state/global_step、checkpoint metadata、归一化和 run 配置。不选择中间 checkpoint。

| 顺序 | benchmark | evaluation seed | rollout 数 |
|---|---|---:|---:|
| 1–3 | Standard LIBERO | 42、43、44 | 每 seed 40×25=1000，共3000 |
| 4–6 | LIBERO-Plus | 42、43、44 | 每 seed 10030，共30090 |

每方法共 **33090 rollouts**；两条合计66180。training seed43 与 evaluation seeds42/43/44 分开记录，不能混作三个独立训练 seed。

推理保持 action-only、Qwen512、action horizon16、replan12、denoising10、原 initial-state/timeout/视频协议。不会评旧 seed42 checkpoint，不会复用旧模型成功率。所有结果进入新 run 的独立 evaluation 目录。

## 输出、异常与续评

共同父目录：`/data/user/gae_wam/ImageWAM/runs/libero-trainseed43-20260912/`

- ImageWAM：`libero-imagewam-e10-trainseed43-r1/`。
- GeoEffect：`libero-geoeffect-e10-lw0p02-trainseed43-r1/`。

每个 run：

- `logs/train.log`：训练日志。
- `checkpoints/weights/step_034720.pt`：最终评测权重。
- `training_complete.json`：成功退出且最终 state 对应34720步的记录；评测仍再检查 checkpoint。
- `evaluation/seed{42,43,44}/{standard,plus}/launcher.log`：分 case 日志。
- `evaluation/seed{42,43,44}/{standard,plus}/completion_audit.json`：完整结果审计。
- `evaluation/all_seeds_summary.json` 与 `.csv`：六项完整结果汇总。

训练报错立即停止，不进入评测；不自动从头重跑或覆盖已有 run。若训练中断，需要显式核对恢复状态后另行准备续训。

若训练已完成，仅评测被中断：确认旧进程已退出，沿用同一提交账号，在同一个入口末尾加 `eval-resume`。它不训练；检查同一配置/指纹，重新审计完整 case 并跳过，未完整 case 按已有 canonical result registry 接续，不挑成功的重试。

## CPU 检查

对应测试：`tests/test_libero_trainseed43_eval3_20260912.py`，并运行现有 geometric-effect integration/alignment、LIBERO result registry 回归。覆盖母/子配置、共同初始化、六 case/新 checkpoint、最终权重门禁、训练失败不评测、已有 run 拒绝覆盖、完成 case 续评跳过、冻结 manager/worker 输出路径、权重保留、Hydra resolved config。

最终结果：**50 passed（7.73s）**；两个最终 r2 入口再次以 UID65534 CPU preflight 通过，bash 语法和 diff whitespace 检查通过。归一化门禁使用真实 stats 中的 global_min/global_max、stepwise_min/stepwise_max，漂移回归测试会拒绝错误值。

本次准备没有启动任何训练、GPU 作业或模拟器 rollout，没有停止或修改其他运行任务。早期开发包 r1 未被提交；正式两个入口固定指向 r2。
