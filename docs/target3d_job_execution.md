# Target-Centric 3D 作业执行说明

这些脚本只负责 allocation 内的 preflight 和命令编排，不调用 `sbatch`、
`srun` 或任何集群提交接口。默认只打印命令；只有显式设置
`TARGET3D_EXECUTE=true` 才会启动训练或评估。

## 必需环境

训练脚本会读取 `.env.local`，但以下值必须指向本工作树实际使用的资产：

```bash
export DATA_ROOT=/path/to/data
export OUTPUT_ROOT=/path/to/runs
export FLUX2_SRC=/path/to/flux2/source
export FLUX2_MODEL_PATH=/path/to/flux2-klein-4b.safetensors
export FLUX2_AE_MODEL_PATH=/path/to/ae.safetensors
export FLUX2_QWEN3_MODEL_SPEC=/path/to/Qwen3-4B
export ACTION_INIT=/path/to/action_dit_flux2_4b_libero_init.pt
export QWEN_CACHE_DIR=/path/to/qwen3_cache_len512
export MASK_SIDECAR_DIR=/path/to/packed_target_masks
export GEOMETRY_SIDECAR_DIR=/path/to/target_geometry_v1
export PRETRAINED_NORM_STATS=/path/to/dataset_stats.json  # optional
```

RoboTwin 还需要 `ROBOTWIN_ROOT` 和 `NONIDLE_FILTER_PATH`。LIBERO 四个
dataset 路径可以分别用 `LIBERO_SPATIAL_DIR`、`LIBERO_OBJECT_DIR`、
`LIBERO_GOAL_DIR`、`LIBERO_10_DIR` 覆盖。

Preflight 会检查：

- 模型、Action Expert 初始化、数据和缓存路径；
- Qwen3 cache 文件数；
- mask/geometry manifest 的格式、完成状态、相机数、帧数和 observation
  offsets；
- manifest 中每个数组是否存在；
- `REQUIRE_PSEUDO_DEPTH=true` 时检查 pseudo-depth weak-prior 文件；
- 可选的 `PRETRAINED_NORM_STATS` 是否存在；
- resume 路径；
- 可见 GPU 数。计划模式下 GPU 数不匹配只报警，执行模式下直接失败。

## 典型调用

先在登录节点或 allocation 中只检查并打印：

```bash
bash scripts/flux2/run_target3d_smoke.sh
bash scripts/flux2/run_target3d_j1_libero.sh
bash scripts/flux2/run_target3d_j2_robotwin.sh
bash scripts/flux2/run_target3d_j3_ablations.sh
```

进入正确 allocation 并激活训练环境后，显式启动：

```bash
TARGET3D_EXECUTE=true bash scripts/flux2/run_target3d_smoke.sh
TARGET3D_EXECUTE=true bash scripts/flux2/run_target3d_warmup.sh
TARGET3D_EXECUTE=true bash scripts/flux2/run_target3d_j1_libero.sh
```

Smoke/warmup 在 LIBERO 上会默认复用已完成 100-step warmup 的统计量：

```text
/data/user/gae_wam/ImageWAM/runs/target3d/libero/
  warmup100-libero-target3d-no-pseudo-20260728/dataset_stats.json
```

可以用 `PRETRAINED_NORM_STATS=/another/dataset_stats.json` 覆盖，或显式设为
`PRETRAINED_NORM_STATS=none` 重新计算。复用统计量只跳过归一化统计扫描，不会
加载 warmup 模型权重或改变 seed。

当前 LIBERO 完整训练包已经包含两相机 intrinsics、world-to-camera、
view-valid 和训练期 pseudo-depth：

```text
/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2/
  libero_target_geometry_v1_pseudo
```

原始 geometry-only sidecar 未被修改。独立 no-pseudo smoke/warmup 仍可运行：

```bash
TASK=libero_flux2_klein_4b_target3d_no_pseudo_imagewam \
REQUIRE_PSEUDO_DEPTH=false \
bash scripts/flux2/run_target3d_smoke.sh
```

J1 是 full target3d，J3 也包含 full target3d arms，因此两者强制
`REQUIRE_PSEUDO_DEPTH=true`；传入 false 会立即失败。现有 100-step
no-pseudo warmup和完整 pseudo-depth smoke 均已完成，但不能替代 J1
正式训练。

完整状态续训或 weights-only 初始化都使用 Trainer 已支持的 `resume`：

```bash
RESUME=/path/to/checkpoints/state/step_12000 \
TARGET3D_EXECUTE=true \
bash scripts/flux2/run_target3d_j1_libero.sh
```

J3 在一个八卡 allocation 中启动八个独立单卡进程。每个实验有不同的
GPU、seed、master port、输出目录和 `launcher.log`。任一进程失败都只被
报告，不自动重启或重新提交。

J4 默认评估；也可以执行唯一一次显式 retry：

```bash
J4_ACTION=eval SUITE=libero \
CKPT_PATH=/path/to/step_30000.pt \
DATASET_STATS_PATH=/path/to/dataset_stats.json \
TARGET3D_EXECUTE=true \
bash scripts/flux2/run_target3d_j4_retry_eval.sh

J4_ACTION=retry SUITE=robotwin RETRY_ATTEMPT=1 \
RESUME=/path/to/interrupted/state \
TARGET3D_EXECUTE=true \
bash scripts/flux2/run_target3d_j4_retry_eval.sh
```

脚本不实现队列重提。排队、wall-time 和 allocation 资源仍由外部调度脚本
管理，避免仓库内逻辑在失败时无限重提。

## 静态与合成 preflight 测试

```bash
bash -n scripts/flux2/target3d_job_common.sh \
  scripts/flux2/run_target3d_smoke.sh \
  scripts/flux2/run_target3d_warmup.sh \
  scripts/flux2/run_target3d_j1_libero.sh \
  scripts/flux2/run_target3d_j2_robotwin.sh \
  scripts/flux2/run_target3d_j3_ablations.sh \
  scripts/flux2/run_target3d_j4_retry_eval.sh

bash scripts/flux2/test_target3d_job_preflight.sh
```

完整实验定义见
`docs/experiments/target3d_experiment_matrix.yaml`。

## Readiness audit

真实资产审计不加载模型，也不会启动训练：

```bash
python scripts/flux2/audit_target3d_readiness.py \
  --run-launcher-preflight \
  --output /tmp/target3d_readiness.json

python scripts/flux2/test_target3d_readiness_audit.py
```

训练 preflight 会优先使用 `PREFLIGHT_PYTHON`，其次使用 `PYTHON_BIN`。
解释器不存在、训练依赖不完整或 Accelerate CLI 不可用时会直接给出修复提示。
显式传入的环境变量优先于 `.env.local`。当前真实环境快照保存在
`docs/experiments/target3d_readiness_20260728.json`；它只表示审计时刻的
本地资产与可见 GPU，队列状态仍是外部信息。

## 可复现的专用训练环境

Target3D 环境复用 base interpreter 已验证的 CUDA
`torch==2.6.0+cu126`，不得在专用 venv 中重装 torch 或 torchvision。
默认命令只审计，不修改任何 package：

```bash
bash scripts/setup/setup_target3d_env.sh
python scripts/setup/test_target3d_env_contract.py
```

在专用 venv 不存在或确实需要按 lock 补齐 package 时，才显式执行：

```bash
TARGET3D_SETUP_INSTALL=true \
bash scripts/setup/setup_target3d_env.sh
```

该流程使用 `--system-site-packages` 创建 venv，并通过 `--no-deps` 安装
`requirements-target3d-no-torch.lock`；脚本会在安装前拒绝任何包含
torch/torchvision 的 lock，也不会删除或覆盖已有非 venv 路径。
LIBERO 使用工作区内独立的 `LIBERO_CONFIG_PATH`，避免 import 时交互写入
`~/.libero`。

审计通过后使用：

```bash
export PYTHON_BIN=/data/user/mask3dimagewam/.target3d_venv/bin/python
```

`train_zero1.sh` 和 `train_zero2.sh` 均通过
`${PYTHON_BIN} -m accelerate.commands.launch` 启动，避免误用 base Python。
