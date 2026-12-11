# RoboTwin I1 ImageWAM：完整 30k，8 GPU

平台单个作业分配 8 张 H100 80GB（启动器要求 8 张至少 80GB 级显存卡）。提交命令必须整行复制：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/submit_robotwin_h_i1_full30k_8gpu_20260920.sh
```

只做 CPU 准备检查、不启动训练：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/submit_robotwin_h_i1_full30k_8gpu_20260920.sh preflight
```

## 实际运行证据与对齐

母配置为实际 I1 6k run：
`/data/user/mask3dimagewam/runs/robotwin-h-tuning-clean-20260917/i1_matched-seed42-sched30000-stop6000-r1/config.yaml`。

复用已经运行过 I1/E3 的配置生成器与冻结训练代码
`artifacts/launch_bundles/robotwin_partial_training_20260909_r1/source.tar`，不修改共享 trainer 或启动器。
在相同 job-local 路径下比较，新配置相对实际 I1 6k 只改 `stop_after_steps: 6000 -> null` 和实验名称。
`max_steps=30000`、cosine horizon=30000、warmup=1500 原来就相同。

与当前 E3 full30k 实际配置比较，除输出名称及各作业本地路径外，差别只有：
移除 geometric_effect 模块、其专用学习率及 mask/geometry teacher sidecar 配置。
两者的基础权重路径、主干学习率、原生 image/action loss、数据划分与增强、batch、精度及训练预算一致。
这不是修改 E3 的单因素 agreement 消融，而是匹配的 ImageWAM 基线。

## 训练设置

- clean-only，50 tasks / 2,500 demonstrations；2,475 train / 25 validation，不混 random。
- seed=42；30,000 optimizer steps，从共同基础初始化重新完整训练。
- global batch=384：12/GPU × 8 GPUs × gradient accumulation 4。
- BF16；AdamW，weight decay=0.01；沿用实际 I1 的其余优化器设置。
- action/proprio LR=1e-4，video LR=3e-5；cosine horizon=30000，warmup=1500。
- image loss weight=0.5，action loss weight=1.0。
- Qwen context=128（RoboTwin 协议），mask input/prediction disabled，无 geometric teacher 训练监督。
- 只保存最终 `checkpoints/weights/step_030000.pt`；不保存中间 checkpoint 或 optimizer state。
- 不串联评测。

基础初始化文件沿用：

- `/data/user/gae_wam/ImageWAM/checkpoints/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors`
- `/data/user/gae_wam/ImageWAM/checkpoints/flux2/FLUX.2-dev/ae.safetensors`
- `/data/user/gae_wam/ImageWAM/checkpoints/action_dit_flux2_4b_robotwin_init.pt`

## 输出、续训与资源

输出目录：
`/data/user/mask3dimagewam/runs/robotwin-h-tuning-clean-20260917/i1_matched-seed42-sched30000-stop30000-r1`

启动器拒绝覆盖已有目录，也不会隐式续训。旧 I1 6k 的 completion.json 记录 `optimizer_state=false`，
其 `checkpoints/state` 为空，因此不能做等价的 optimizer/scheduler 续训；本版本不读取旧 6k policy 权重。
最终权重约 9GB；启动时要求共享输出盘剩余超过 20GiB，节点 `/tmp` 需要数据 staging 加 20GiB 余量，
具体 staging 容量由 preflight/readiness.json 实测。

CPU preflight 沿用共用准备器，会读取历史 parent teacher 审计信息，但 I1 正式数据 staging 不复制 teacher，
训练配置不含 geometric_effect，也不会生成 teacher。

## 验证

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.:src /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest -q -p no:cacheprovider tests/test_robotwin_i1_full30k_20260920.py tests/test_robotwin_h_tuning_20260917.py
runuser -u nobody -- bash scripts/flux2/submit_robotwin_h_i1_full30k_8gpu_20260920.sh preflight
```

准备阶段不启动 GPU、模型推理、训练、仿真或评测，不修改任何正在运行的 E3 实验。

本轮实际检查结果：

- 55 项 CPU 回归测试通过，包含实际 I1/E3 resolved config 对比、冻结代码中的优化器分组、
  学习率调度及最终保存行为。
- 非 root 用户 `nobody` 完整 preflight 通过；新提交脚本权限为 755，shell 语法检查通过。
- readiness 文件：
  `/data/user/mask3dimagewam/runs/robotwin-h-tuning-clean-20260917/i1_matched-sched30000-stop30000-preflight-bCEXHYxE/prepared/readiness.json`。
- 数据 staging 实测 14.77GiB；启动器因此要求节点临时盘至少约 34.77GiB 可用。
- 没有做 GPU smoke；正式节点上的 GPU 数量、显存、临时盘及输出盘空间由启动器在训练前检查。
