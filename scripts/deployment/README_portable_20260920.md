# Astribot ImageWAM / EffectWAM 模型侧代码补充包

这是 **vla_server、astribot_eval、ROS1/SDK 之外的模型侧补充代码**。
两种方法共用此包；指定各自、各任务的训练 run。此包不启动机器人。

## 包含什么

- 原模型 policy adapter、WebSocket sender/receiver 服务和可移动路径启动入口。
- 实际使用的 FLUX.2 源码及原许可证。
- 四任务真实记录观测 NPZ，供服务离线预热，不是模型输出或初始关节姿态。
- 当前可成功导入的 Python 3.11 环境版本清单、CPU 导入检查、路径迁移回归测试。
- 原部署说明作为历史参考。**本 README 的可移动路径命令优先于历史文档的服务器绝对路径。**

主模型 `imagewam` 源码使用刚才 checkpoint 包中该 run 的 `code/src`。
本包不再复制另一个 checkout 的主模型实现，也不会改写原 `config.yaml`。
三项 CLI 参数只在内存里修改 FLUX 源码、基础权重和 VAE 路径。
mask、teacher、effect head 不进入 action-only 推理；不需要 SAM 或 3D 重建环境。

## 仍需要另外具备的文件/环境

1. 已下载并还原的任务 run：`config.yaml`、`checkpoints/weights/step_030000.pt`、
   `assets/{dataset_stats.json,preparation_summary.json,qwen512/}`、`code/src/`。
2. `flux-2-klein-base-4b.safetensors` 和 FLUX.2 `ae.safetensors`。
   **本代码包和之前篮球 checkpoint 分卷都不包含这两份权重。**
   原加载流程先构建基础模块，再恢复训练权重；本次未改这一路径。
   大小和服务器来源见 `external_assets.json`；不得拿 FLUX.1 或其他 VAE 替换。
3. 已有 vla_server：至少 `src/serving/msgpack_numpy.py` 可读取。
   本包直接调用专用 ImageWAM 服务，不需要走 vla_server 原 pi0 AutoModel。
4. GPU 模型环境 Python 3.11，独立于 ROS1/Noetic 的 Python 3.8。
   NVIDIA 驱动/GPU 必须兼容所选 PyTorch CUDA 版本；实际机器人主机显存和时延尚待当地验证。
5. 机器人侧保留已有 `astribot_eval` 的 ImageWAM 专用入口/四任务配置、ROS1、已安装 SDK，
   不是只用原 pi0 的入口。此包不复制、不覆盖它们。

## 安装依赖（在模型环境中人工执行；打包时没有安装）

`environment_observed.json` 记录了打包机器上实际可导入的环境。
PyTorch 是 `2.6.0+cu126` / torchvision `0.21.0+cu126`，不是项目通用 pyproject 里的版本。
建议使用独立 Python 3.11 环境；不要在 ROS1 的 Python 环境里安装。

```bash
python3.11 -m venv .venv-imagewam
source .venv-imagewam/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r astribot_model_runtime_20260920/requirements-runtime.txt
```

这是版本复现入口，不是已打包完整 wheel/conda 环境；安装需要网络或当地 wheel 缓存。
本轮未在干净环境重装验证。不要执行原仓库 `pip install -e .` 或 FLUX 的完整依赖安装，
它们的通用训练版本约束会替换这里已核对的 PyTorch。
FLUX 源码通过路径导入，无需安装其 CLI/OpenAI 客户端或文本编码器权重。

## 解压与 CPU 检查

以下假设相关文件都在一个工作目录下；自行替换 `/path/to/local/weights/`。
运行前先激活模型环境。

```bash
tar -xzf astribot_model_runtime_20260920.tar.gz
DEPLOY_ROOT="$PWD/astribot_model_runtime_20260920"
DEPLOY_RUN="$PWD/basketball-imagewam-s30000-seed42-r2"
DEPLOY_VLA="$PWD/vla_server"
DEPLOY_BASE="/path/to/local/weights/flux-2-klein-base-4b.safetensors"
DEPLOY_VAE="/path/to/local/weights/ae.safetensors"

python "$DEPLOY_ROOT/scripts/deployment/check_astribot_portable_imports.py" \
  --run-dir "$DEPLOY_RUN" --flux2-src "$DEPLOY_ROOT/third_party/flux2" --vla-root "$DEPLOY_VLA"

bash "$DEPLOY_ROOT/start_server.sh" preflight \
  --run-dir "$DEPLOY_RUN" --profile basketball --vla-root "$DEPLOY_VLA" \
  --flux2-model "$DEPLOY_BASE" --vae-model "$DEPLOY_VAE"
```

预检不加载完整模型、不占 GPU、不绑定网络端口、不实例化机器人 SDK。
它检查冻结代码、指定 checkpoint 元数据、归一化统计、Qwen512 cache 和本地权重路径。
完成 CPU 预检不等于 GPU 推理或真机闭环已通过。

## 启动模型服务（现场确认 GPU 分配后人工执行）

```bash
CUDA_VISIBLE_DEVICES=0 bash "$DEPLOY_ROOT/start_server.sh" serve \
  --run-dir "$DEPLOY_RUN" --profile basketball --vla-root "$DEPLOY_VLA" \
  --flux2-model "$DEPLOY_BASE" --vae-model "$DEPLOY_VAE" \
  --host 0.0.0.0 --port 8016 \
  --warmup-observation "$DEPLOY_ROOT/observations/basketball_observation.npz"
```

默认 `preflight`；必须显式 `serve` 才会加载模型和开端口。
`IMAGEWAM_PYTHON=/path/to/python` 可指定模型解释器；默认使用当前环境的 `python3`。
此服务仅用于可信机器人局域网，无 TLS/鉴权，不要暴露公网。
服务器启动后机器人端需使用已有 `astribot_eval/run_imagewam.sh`，不是原 pi0 入口。
`--profile` 可选 `basketball`、`fold_towel`、`penholder`、`pack_gift`；必须同时选择对应任务 run 和预热 NPZ。
EffectWAM 使用同任务 `*-geoeffect-s30000-seed42-r2` run，其他步骤相同。
不在线加载 Qwen，不允许给单任务模型随意换 prompt。

## 控制边界

保持现有 34D 观测、16×34 动作、30Hz 训练约定、10 步去噪和每任务 q01/q99 统计。
后处理保持夹爪 `[18,28]` 限幅 `[0,100]`、躯干 y 平面投影，不清零躯干输入。
服务超过 0.5 秒拒绝过期输出；不为了慢 GPU 放宽阈值。
机器人端还必须是已有最新的 `imagewam_contract.py`，其中 RTG 插值后会再次处理输出约束。
记录 NPZ 只做模型预热，不能用来给机器人复位。
状态来源 measured/desired、现场初始姿态、相机同步、坐标/单位、IK/碰撞及急停仍需现场确认。
本次只交付代码与 CPU 验证，没有启动训练、新模型推理、机器人动作或 KS3 上传。
