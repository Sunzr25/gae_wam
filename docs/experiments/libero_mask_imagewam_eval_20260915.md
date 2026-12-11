# Mask-ImageWAM 正式最终 checkpoint 评测（2026-09-15）

训练 run：`/data/user/gae_wam/ImageWAM/runs/libero-mask-imagewam-paper-matched-e10-seed42-20260913-r1`。
固定 checkpoint：`checkpoints/weights/step_034720.pt`；training seed=42。
`training_complete.json`、trainer state 和 checkpoint metadata 均核实为 34,720 步完成。

每个 evaluation seed 独立完成 Standard LIBERO 40×25=1,000，再完成 LIBERO-Plus 10,030×1=10,030。
seed42 使用用户本次分配的本地一张 A80080GB；seed43/44 各使用平台分配的单节点八卡，不能把两个八卡脚本同时提交到同一个八卡 allocation。

## 提交

seed43（只准备，没有自动启动）：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_libero_mask_imagewam_seed43_8gpu.sh run
```

seed44（只准备，没有自动启动）：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_libero_mask_imagewam_seed44_8gpu.sh run
```

只读 CPU 预检：把末尾 `run` 换成 `preflight`（默认也是 preflight）。
明确确认旧进程和它的评测 worker 已退出后，才可用 `resume`；完成的 benchmark 会核验后复用，未完成部分由正式 evaluator 的有效结果索引续跑。首次 `run` 拒绝覆盖已有 seed 目录。不自动重试失败，不更换 checkpoint。

本机 seed42 已由 agent 按用户要求调用下列脚本，不要重复提交：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_libero_mask_imagewam_seed42_1gpu.sh run
```

启动 PID/命令/日志见输出根目录 `seed42_submission.json` 和 `seed42_submission.log`。

## 协议与源代码

输出根目录：`/data/user/mask3dimagewam/maskimagewam/evaluate_results/libero_mask_imagewam_eval_20260915_r1/`。
六份 resolved config、plan 和冻结代码位于 `artifacts/launch_bundles/libero_mask_imagewam_eval_20260915_r1/`。

母评测协议来自已审计的正式 2D+3D 的缓存 manager/model 配置；Standard seed44 的模板来源为 seed43 的协议，evaluation seed 明确设置为44，不复用其结果。
Qwen512、BF16、10 inference steps、action horizon16、replan12、30稳定步、初始化/终止/失败规则均保留。新实验每个 seed 的线程/任务调度顺序不作为配对依据。

唯一方法结构变动是匹配 Mask-ImageWAM 的 `mask_enabled=true`、`mask_dropout_prob=0.5`、`loss.lambda_mask=0.5`。
推理为 action-only、`mask_provider=none`：不输入 oracle mask；`input_mask=None` 在训练冻结代码中转换为全 -1 的 mask RGB，经 VAE 编码后作为缺省 mask latent。这不是零 latent；不生成未来图像或未来 mask，不运行 teacher/effect head。
评测使用训练 run 的冻结 `code/src`（逐 Python 文件比对一致），evaluator 沿用既有冻结版本，未改 trainer/evaluator 主逻辑。

检查权重只读取 FakeTensor 元数据及采样 fingerprint（供每条结果和续跑核验）；没有完整 hash 大型模型权重。

## 权限与验证

三个 bash 均为755；完整绝对路径可直接提交，不依赖平台当前目录。
新输出根目录1777，支持不同 UID 创建各自 seed 子目录；已有实验不改权限。
私有 robosuite overlay 只关闭其固定 `/tmp/robosuite.log` 的 debug 文件输出；console WARN 保留并进入本次 worker 日志。逐项验证所有其他 macro/仿真参数与已安装 robosuite1.4.0 相同，不修改共享 site-packages 或全局 `/tmp` 文件。
每个 benchmark 有独立 cache/tmux 路径。

CPU 测试：10 passed（packet身份/范围、action-only/no-oracle、训练源代码一致、缺省mask、扩展权重、RNG测试）。
seed43、44 均通过 UID/GID65534 非 root 预检；私有 robosuite 也通过非 root CPU import 检查（没有创建仿真环境）。bash语法检查通过。

本轮仅启动用户批准的 Mask-ImageWAM seed42 评测；没有启动训练、seed43/44 或修改其他实验。
